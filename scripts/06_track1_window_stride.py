"""
Step 7B (Track 1): Sliding-Window Stride Sweep (Throughput vs. Continuity)
==========================================================================
Sweeps sliding-window stride dt in {0.15, 0.30, 0.50, 0.75, 1.50} s
(15, 30, 50, 75, 150 frames at 100 Hz) on the continuous 5.0-second (500-frame)
treadmill walking trial `example_mot_complete_kinematics.mot`.

Compares TWO solver settings across all 5 strides (3 seeds each):
  1. Paper default:      50-step DDIM (dt=0.15 s is the paper's 10x overlap baseline)
  2. Track 1 winner:     15-step DPM-Solver++(2M)

Shows the COMBINED real-time speedup (faster solver x larger window stride) and
quantifies seam discontinuities (Knee RMSE, Max Frame Jump, Jerk RMS, and GRF
consistency vs. the 50-DDIM dt=0.15 s reference).
"""
import importlib.util
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXP_ROOT)
import utils

# Reuse the two standalone ODE samplers from 05_track1_solvers.py (no duplicate code!)
spec = importlib.util.spec_from_file_location(
    "track1_solvers", os.path.join(EXP_ROOT, "scripts", "05_track1_solvers.py")
)
solvers_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solvers_mod)


# =============================================================================
# 1. RUN ONE 5-SECOND TRIAL AT A GIVEN (SOLVER, N_STEPS, STRIDE_FRAMES)
# =============================================================================

def run_sliding_window_trial(gd, opt, skel, refinement_model, diffusion_model,
                             norm_pose, rot_mat, pos_vec, height_m, weight_kg,
                             treadmill_speed, masked_cols, solver_name, n_steps, stride_frames):
    """
    Slice the 500-frame trial into overlapping 150-frame windows spaced by `stride_frames`,
    run diffusion inpainting + force refinement, stitch overlapping windows via median,
    and time the full GPU inference for the entire 5-second trial.
    """
    solver_fn = solvers_mod.SOLVER_REGISTRY[solver_name]

    # Hide bilateral knee angles + velocities (in memory only)
    col_loc_to_unmask = list(opt.kinematic_diffusion_col_loc)
    for col in masked_cols:
        idx = opt.model_states_column_names.index(col)
        if idx in col_loc_to_unmask:
            col_loc_to_unmask.remove(idx)

    # Step 1: Slice 500 frames into full 150-frame windows at 0, stride, 2*stride, ... + [350:500]
    state_true, masks, s_list, e_list = utils.build_clean_windows(
        norm_pose, opt, col_loc_to_unmask, stride=stride_frames
    )
    n_windows = state_true.shape[0]

    # Step 2: Run GPU inference across all windows and measure total wall-clock time
    cond = torch.ones([6])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Stage 1: Diffusion inpainting (all windows in one GPU batch)
    constraint = {"mask": masks, "value": state_true.clone(), "cond": cond}
    samples = solver_fn(diffusion_model.diffusion, state_true.shape, constraint, n_steps)
    state_inpainted = state_true * masks + (1.0 - masks) * samples.to(state_true.device)

    # Stage 2: Force Refinement Transformer
    masks_for_ref = torch.zeros_like(masks)
    masks_for_ref[:, :, opt.kinematic_diffusion_col_loc] = 1.0
    state_pred = refinement_model.eval_loop(opt, state_inpainted, masks_for_ref, num_of_generation_per_window=1)[0]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_gpu_ms = (time.perf_counter() - t0) * 1000.0

    # Step 3: Stitch overlapping windows by frame-wise median (`np.nanmedian`)
    L = norm_pose.shape[0]
    results_pred, _ = gd.convert_overlapped_list_to_array(L, state_pred, s_list, e_list)

    # Step 4: Convert model coordinates back to OpenSim units (radians, Newtons)
    results_pred = gd.inverse_convert_addb_state_to_model_input(
        torch.from_numpy(results_pred).unsqueeze(0),
        opt.model_states_column_names, treadmill_speed, opt.joints_3d,
        opt.osim_dof_columns, pos_vec, torch.tensor([height_m]),
    )[0].numpy()
    results_pred = gd.inverse_norm_cops(skel, results_pred, opt, weight_kg, height_m)
    results_pred = gd.inverse_align_moving_direction(results_pred, opt.osim_dof_columns, rot_mat)
    results_pred[:, -12:-9] *= weight_kg
    results_pred[:, -6:-3] *= weight_kg

    pred_df = pd.DataFrame(results_pred, columns=opt.osim_dof_columns)
    return pred_df, n_windows, total_gpu_ms


# =============================================================================
# 2. CONTINUITY & ACCURACY METRICS FOR A 5-SECOND STITCHED TRIAL
# =============================================================================

def compute_stride_metrics(pred_df, ik_gt_df, in_deg_gt, ref_grf_df, weight_kg):
    """Measure Knee RMSE, Max Single-Frame Jump, Jerk RMS, and GRF drift vs. 0.15 s ref."""
    L = min(len(pred_df), len(ik_gt_df))
    bw_n = weight_kg * 9.81

    knee_rmses, max_jumps, jerks, vel_viols = [], [], [], []
    for col in ["knee_angle_r", "knee_angle_l"]:
        p_deg = np.rad2deg(pred_df[col].values[:L])
        g_raw = ik_gt_df[col].values[:L]
        g_deg = g_raw if in_deg_gt else np.rad2deg(g_raw)

        knee_rmses.append(float(np.sqrt(np.mean((p_deg - g_deg) ** 2))))
        diffs = np.abs(np.diff(p_deg))
        max_jumps.append(float(np.max(diffs)))
        vel_viols.append(float(np.mean(diffs * 100.0 > 2000.0) * 100.0))
        jerk = np.diff(p_deg, n=3) * (100.0 ** 3)
        jerks.append(float(np.sqrt(np.mean(jerk ** 2))))

    grf_drift_bw = np.nan
    if ref_grf_df is not None:
        r_diff = np.mean(np.abs(pred_df["calcn_r_force_vy"].values[:L] - ref_grf_df["calcn_r_force_vy"].values[:L]))
        l_diff = np.mean(np.abs(pred_df["calcn_l_force_vy"].values[:L] - ref_grf_df["calcn_l_force_vy"].values[:L]))
        grf_drift_bw = float(0.5 * (r_diff + l_diff) / bw_n * 100.0)

    return {
        "knee_rmse_deg": float(np.mean(knee_rmses)),
        "max_frame_jump_deg": float(np.max(max_jumps)),
        "jerk_rms": float(np.mean(jerks)),
        "vel_viol_pct": float(np.mean(vel_viols)),
        "vgrf_drift_vs_ref_bw": grf_drift_bw,
    }


# =============================================================================
# 3. 3-PANEL STRIDE TRADE-OFF FIGURE
# =============================================================================

def plot_stride_tradeoff(summary_rows, fig_path):
    df = pd.DataFrame(summary_rows)
    _fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    styles = {
        "ddim_50": {"color": "#1f77b4", "marker": "o", "label": "50-Step DDIM (Paper Default)"},
        "dpm_15": {"color": "#d62728", "marker": "s", "label": "15-Step DPM-Solver++ (Track 1)"},
    }

    for tag, st in styles.items():
        sub = df[df["config_tag"] == tag].sort_values("stride_s")
        axes[0].plot(sub["stride_s"], sub["total_gpu_ms_mean"], color=st["color"], marker=st["marker"], lw=2, label=st["label"])
        axes[1].errorbar(sub["stride_s"], sub["knee_rmse_mean"], yerr=sub["knee_rmse_sd"],
                         color=st["color"], marker=st["marker"], lw=2, capsize=3, label=st["label"])
        axes[2].plot(sub["stride_s"], sub["max_frame_jump_mean"], color=st["color"], marker=st["marker"], lw=2, label=st["label"])

    axes[0].set_xlabel("Sliding-Window Stride Δt (s)")
    axes[0].set_ylabel("Total GPU Time for 5.0 s Walk (ms)")
    axes[0].set_title("Throughput: Total Compute vs. Stride")
    axes[0].set_xticks([0.15, 0.30, 0.50, 0.75, 1.50])
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].axhline(5.0, color="black", ls=":", lw=1.3, label="Clinical Limit (5.0°)")
    axes[1].set_xlabel("Sliding-Window Stride Δt (s)")
    axes[1].set_ylabel("Bilateral Knee RMSE (deg)")
    axes[1].set_title("Accuracy vs. Window Overlap")
    axes[1].set_xticks([0.15, 0.30, 0.50, 0.75, 1.50])
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel("Sliding-Window Stride Δt (s)")
    axes[2].set_ylabel("Max Single-Frame Knee Jump (deg)")
    axes[2].set_title("Seam Continuity: Boundary Jump vs. Stride")
    axes[2].set_xticks([0.15, 0.30, 0.50, 0.75, 1.50])
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)


# =============================================================================
# 4. MAIN SWEEP
# =============================================================================

def main():
    cfg = utils.load_config()
    example_dir = cfg["paths"]["example_dir"]
    metrics_dir = cfg["paths"]["metrics_dir"]
    figures_dir = cfg["paths"]["figures_dir"]

    os.chdir(example_dir)
    gd = utils.load_gait_dynamics_module(example_dir)

    opt = gd.parse_opt()
    opt.subject_data_path = example_dir
    opt.geometry_folder = os.path.join(example_dir, "Geometry") + "/"
    opt.checkpoint_bl = os.path.join(example_dir, "GaitDynamicsRefinement.pt")
    opt.checkpoint = os.path.join(example_dir, "GaitDynamicsDiffusion.pt")
    gd.opt = opt

    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    refinement_model = gd.BaselineModel(opt, gd.TransformerEncoderArchitecture)
    diffusion_model = gd.MotionModel(opt)

    # Load continuous 5.0 s (500-frame) treadmill trial
    mot_path = os.path.join(example_dir, "example_mot_complete_kinematics.mot")
    osim_path = os.path.join(example_dir, "example_opensim_model.osim")
    height_m, weight_kg, treadmill_speed = 1.84, 71.4, 1.15

    ik_df, in_deg = utils.read_mot(mot_path)
    skel = gd.nimble.biomechanics.OpenSimParser.parseOsim(osim_path, opt.geometry_folder).skeleton
    norm_pose, rot_mat, pos_vec = utils.preprocess_trial_to_model_tensor(
        gd, opt, refinement_model.normalizer, ik_df, in_deg, height_m, treadmill_speed
    )
    print(f"Loaded continuous treadmill trial: {len(ik_df)} frames ({len(ik_df)/100:.2f} s @ 100 Hz)")

    masked_cols = cfg["evaluation"]["masked_knee_cols"]
    strides = [15, 30, 50, 75, 150]  # 0.15, 0.30, 0.50, 0.75, 1.50 s
    seeds = cfg["track1"]["seeds"]   # [0, 1, 2]
    configs = [
        ("ddim_50", "ddim", 50),
        ("dpm_15", "dpm_solver_pp_2m", 15),
    ]

    # Warmup GPU once before timing
    utils.set_all_seeds(0)
    _ = run_sliding_window_trial(
        gd, opt, skel, refinement_model, diffusion_model,
        norm_pose, rot_mat, pos_vec, height_m, weight_kg, treadmill_speed,
        masked_cols, "ddim", 50, 150,
    )

    ref_grf_df = None
    all_rows, summary_rows = [], []

    for tag, solver_name, n_steps in configs:
        for stride_frames in strides:
            stride_s = stride_frames / 100.0
            run_metrics, run_times = [], []
            n_win = 0
            for seed in seeds:
                utils.set_all_seeds(seed)
                pred_df, n_win, gpu_ms = run_sliding_window_trial(
                    gd, opt, skel, refinement_model, diffusion_model,
                    norm_pose, rot_mat, pos_vec, height_m, weight_kg, treadmill_speed,
                    masked_cols, solver_name, n_steps, stride_frames,
                )
                # Store seed=0 of paper default (50-DDIM, dt=0.15 s) as GRF consistency reference
                if tag == "ddim_50" and stride_frames == 15 and seed == 0:
                    ref_grf_df = pred_df.copy()

                m = compute_stride_metrics(pred_df, ik_df, in_deg, ref_grf_df, weight_kg)
                run_times.append(gpu_ms)
                run_metrics.append(m)
                all_rows.append({
                    "config_tag": tag, "solver": solver_name, "n_steps": n_steps,
                    "stride_frames": stride_frames, "stride_s": stride_s,
                    "n_windows": n_win, "seed": seed, "total_gpu_ms": round(gpu_ms, 2),
                    **m,
                })

            mdf = pd.DataFrame(run_metrics)
            mean_ms = float(np.mean(run_times))
            srow = {
                "config_tag": tag,
                "solver": solver_name,
                "n_steps": n_steps,
                "stride_frames": stride_frames,
                "stride_s": stride_s,
                "overlap_pct": round((1.0 - stride_frames / 150.0) * 100.0, 1),
                "n_windows": n_win,
                "total_gpu_ms_mean": round(mean_ms, 2),
                "total_gpu_ms_sd": round(float(np.std(run_times)), 2),
                "real_time_factor": round(5000.0 / mean_ms, 1),
                "knee_rmse_mean": round(float(mdf["knee_rmse_deg"].mean()), 3),
                "knee_rmse_sd": round(float(mdf["knee_rmse_deg"].std()), 3),
                "max_frame_jump_mean": round(float(mdf["max_frame_jump_deg"].mean()), 3),
                "jerk_rms_mean": round(float(mdf["jerk_rms"].mean()), 1),
                "vgrf_drift_vs_ref_bw": round(float(mdf["vgrf_drift_vs_ref_bw"].mean()), 3),
            }
            summary_rows.append(srow)
            print(
                f"[{tag:7s} | dt={stride_s:4.2f}s ({srow['overlap_pct']:4.1f}% ovlp, {n_win:2d} wins)] "
                f"time={mean_ms:6.1f} ms ({srow['real_time_factor']:5.1f}x RT) | "
                f"knee={srow['knee_rmse_mean']:4.2f}° | max_jump={srow['max_frame_jump_mean']:4.2f}° | "
                f"jerk={srow['jerk_rms_mean']/1e4:5.1f}e4 | grf_drift={srow['vgrf_drift_vs_ref_bw']:4.2f}% BW"
            )

    csv_path = os.path.join(metrics_dir, "step7b_window_stride.csv")
    json_path = os.path.join(metrics_dir, "step7b_window_stride_summary.json")
    fig_path = os.path.join(figures_dir, "step7b_window_stride_tradeoff.png")

    pd.DataFrame(all_rows).to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump({
            "trial": "example_mot_complete_kinematics.mot (500 frames, 5.0 s, 1.15 m/s treadmill)",
            "seeds": seeds,
            "summary": summary_rows,
        }, f, indent=2)

    plot_stride_tradeoff(summary_rows, fig_path)
    print(f"\nSaved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved plot: {fig_path}")


if __name__ == "__main__":
    main()
