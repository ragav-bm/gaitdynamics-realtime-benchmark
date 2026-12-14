"""Single-trial 50-step DDIM baseline verification on Uhlrich et al. (2023) subject2/walking1.

Inputs:
    datasets/original/uhlrich2023/subject2/ (walking1 IK, 2000 Hz GRF, scaled .osim) and pretrained checkpoints.
Outputs:
    results/metrics/step6_metrics.json, results/figures/step6_subject2_walking1_baseline.png.
"""
import copy
import json
import os
import sys
import time
import types

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXP_ROOT)
import utils

CFG = utils.load_config()
REPO_DIR = CFG["paths"]["upstream_repo"]
EXAMPLE_DIR = CFG["paths"]["example_dir"]
UHLRICH_DIR = CFG["paths"]["raw_uhlrich_dir"]
METRICS_DIR = CFG["paths"]["metrics_dir"]
FIGURES_DIR = CFG["paths"]["figures_dir"]
OUT_DIR = METRICS_DIR


def load_gait_dynamics_module():
    """Import gait_dynamics.py definitions without running its CLI prompt."""
    gd_path = os.path.join(EXAMPLE_DIR, "gait_dynamics.py")
    with open(gd_path, "r") as f:
        src = f.read()
    marker = "\nopt = usr_inputs()"
    assert marker in src, "Expected usr_inputs() entrypoint marker in gait_dynamics.py"
    src_lib = src.split(marker)[0]

    mod = types.ModuleType("gd_lib")
    mod.__file__ = gd_path
    exec(compile(src_lib, gd_path, "exec"), mod.__dict__)  # noqa: S102

    # Pretrained checkpoints pickle Normalizer & MinMaxScaler under __main__
    main_mod = sys.modules["__main__"]
    main_mod.Normalizer = mod.Normalizer
    main_mod.MinMaxScaler = mod.MinMaxScaler
    return mod


def read_mot(path):
    """Read an OpenSim .mot file and return (header_lines, dataframe)."""
    with open(path, "r", errors="replace") as f:
        header_lines = []
        for idx, line in enumerate(f, 1):
            header_lines.append(line)
            if "endheader" in line:
                end_line = idx
                break
    df = pd.read_csv(path, sep="\t", skiprows=end_line)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return header_lines, df


def write_masked_mot(src_path, dst_path, drop_cols):
    """Write a copy of an OpenSim .mot file with specified joint columns removed."""
    header_lines, df = read_mot(src_path)
    df_masked = df.drop(columns=[c for c in drop_cols if c in df.columns])
    new_header = []
    for line in header_lines:
        if line.strip().startswith("nColumns="):
            new_header.append(f"nColumns={len(df_masked.columns)}\n")
        else:
            new_header.append(line)
    with open(dst_path, "w") as f:
        f.writelines(new_header)
        df_masked.to_csv(f, sep="\t", index=False, float_format="%.8f")


def run_trial(gd, opt_base, refinement_model, diffusion_model, mot_path, osim_path, height_m, weight_kg, treadmill_speed=0.0):
    """Run default GaitDynamics inference (optional 50-step DDIM + force refinement) and measure GPU latency."""
    opt = copy.deepcopy(opt_base)
    opt.file_paths = [mot_path]
    opt.subject_osim_model = osim_path
    opt.height_m = height_m
    opt.weight_kg = weight_kg
    opt.treadmill_speed = treadmill_speed
    gd.opt = opt  # used inside MotionDataset.get_overlapping_wins & DiffusionFilling

    gd.fix_seed()
    dataset = gd.MotionDataset(opt, normalizer=refinement_model.normalizer)
    assert len(dataset.trials) == 1, f"Expected 1 loaded trial, got {len(dataset.trials)}"

    windows, s_list, e_list = dataset.get_overlapping_wins(opt.kinematic_diffusion_col_loc, 150, 0, 1)
    assert len(windows) >= 1, "No windows generated"

    # Diffusion inpainting (if any kinematics missing)
    t_diff_ms = 0.0
    if len(windows[0].missing_col) > 0:
        filling_method = gd.DiffusionFilling()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        windows_reconstructed = filling_method.fill_param(windows, diffusion_model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_diff_ms = (time.perf_counter() - t0) * 1000.0
    else:
        windows_reconstructed = windows

    # Force refinement
    state_pred_list = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    for i_win in range(0, len(windows), opt.batch_size_inference):
        state_true = torch.stack([win.pose for win in windows_reconstructed[i_win:i_win + opt.batch_size_inference]])
        masks = torch.stack([win.mask for win in windows_reconstructed[i_win:i_win + opt.batch_size_inference]])
        state_pred_list_batch = refinement_model.eval_loop(opt, state_true, masks, num_of_generation_per_window=1)[0]
        state_pred_list.append(state_pred_list_batch)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_ref_ms = (time.perf_counter() - t1) * 1000.0

    state_pred = torch.cat(state_pred_list, dim=0)
    trial_len = dataset.trials[0].converted_pose.shape[0]
    results_pred, _ = gd.convert_overlapped_list_to_array(trial_len, state_pred, s_list, e_list)

    height_m_tensor = torch.tensor([windows[0].height_m])
    results_pred = gd.inverse_convert_addb_state_to_model_input(
        torch.from_numpy(results_pred).unsqueeze(0),
        opt.model_states_column_names,
        opt.treadmill_speed,
        opt.joints_3d,
        opt.osim_dof_columns,
        dataset.trials[0].pos_vec_for_pos_alignment,
        height_m_tensor,
    )[0].numpy()
    results_pred = gd.inverse_norm_cops(dataset.skel, results_pred, opt, windows[0].weight_kg, windows[0].height_m)
    results_pred = gd.inverse_align_moving_direction(results_pred, opt.osim_dof_columns, dataset.rot_mat_trials[0])

    results_pred[:, -12:-9] = results_pred[:, -12:-9] * opt.weight_kg
    results_pred[:, -6:-3] = results_pred[:, -6:-3] * opt.weight_kg
    pred_df = pd.DataFrame(results_pred, columns=opt.osim_dof_columns)
    pred_df["time"] = dataset.time_column[0].values[:len(pred_df)]

    return pred_df, {
        "n_windows": len(windows),
        "n_frames": trial_len,
        "missing_cols": windows[0].missing_col,
        "diffusion_latency_ms": round(t_diff_ms, 2),
        "refinement_latency_ms": round(t_ref_ms, 2),
        "total_latency_ms": round(t_diff_ms + t_ref_ms, 2),
    }


def evaluate_against_gt(pred_df, ik_gt_df, grf_gt_df, weight_kg):
    """Compare predicted kinematics and 3D GRFs against optical mocap and 2000 Hz force plates."""
    bw_n = weight_kg * 9.81
    t_pred = pred_df["time"].values
    valid_mask = ~np.isnan(pred_df["calcn_r_force_vy"].values)
    t_eval = t_pred[valid_mask]

    # Interpolate 2000 Hz measured GRF to 100 Hz IK timestamps
    t_grf = grf_gt_df["time"].values
    metrics = {"n_eval_frames": int(valid_mask.sum()), "bw_N": round(bw_n, 2)}

    gt_interp = {}
    for side, p_prefix, g_prefix in [("r", "calcn_r_force", "R_ground_force"), ("l", "calcn_l_force", "L_ground_force")]:
        for axis in ["vx", "vy", "vz"]:
            gt_vals = np.interp(t_eval, t_grf, grf_gt_df[f"{g_prefix}_{axis}"].values)
            pred_vals = pred_df[f"{p_prefix}_{axis}"].values[valid_mask]
            gt_interp[f"{side}_{axis}_gt_bw"] = gt_vals / bw_n * 100.0
            gt_interp[f"{side}_{axis}_pred_bw"] = pred_vals / bw_n * 100.0
            mae_bw = float(np.mean(np.abs(pred_vals - gt_vals)) / bw_n * 100.0)
            corr = float(np.corrcoef(pred_vals, gt_vals)[0, 1]) if np.std(gt_vals) > 1e-6 else float("nan")
            metrics[f"{side}_{axis}_mae_pct_bw"] = round(mae_bw, 3)
            metrics[f"{side}_{axis}_corr"] = round(corr, 4)

        # Stance-only & swing-phase leakage on vertical GRF (vy)
        gt_vy = np.interp(t_eval, t_grf, grf_gt_df[f"{g_prefix}_vy"].values)
        pred_vy = pred_df[f"{p_prefix}_vy"].values[valid_mask]
        stance = gt_vy > 20.0
        swing = ~stance
        metrics[f"{side}_vy_stance_mae_pct_bw"] = round(float(np.mean(np.abs(pred_vy[stance] - gt_vy[stance])) / bw_n * 100.0), 3) if stance.any() else None
        metrics[f"{side}_vy_peak_err_pct_bw"] = round(float(abs(np.max(pred_vy) - np.max(gt_vy)) / bw_n * 100.0), 3)
        metrics[f"{side}_vy_swing_leak_pct_bw"] = round(float(np.mean(np.abs(pred_vy[swing])) / bw_n * 100.0), 3) if swing.any() else None

    metrics["mean_vy_mae_pct_bw"] = round((metrics["r_vy_mae_pct_bw"] + metrics["l_vy_mae_pct_bw"]) / 2.0, 3)
    metrics["mean_vy_peak_err_pct_bw"] = round((metrics["r_vy_peak_err_pct_bw"] + metrics["l_vy_peak_err_pct_bw"]) / 2.0, 3)

    # Knee angle RMSE (pred_df stores radians -> convert to degrees; ik_gt_df is inDegrees=yes)
    for col in ["knee_angle_r", "knee_angle_l"]:
        pred_deg = np.rad2deg(pred_df[col].values[valid_mask])
        gt_deg = ik_gt_df[col].values[:len(pred_df)][valid_mask]
        rmse = float(np.sqrt(np.mean((pred_deg - gt_deg) ** 2)))
        metrics[f"{col}_rmse_deg"] = round(rmse, 3)
        gt_interp[f"{col}_gt_deg"] = gt_deg
        gt_interp[f"{col}_pred_deg"] = pred_deg

    gt_interp["time"] = t_eval
    return metrics, gt_interp


def main():
    """Run complete and masked-knee baseline checks on subject2/walking1 and save plot + metrics."""
    os.chdir(EXAMPLE_DIR)  # ensures Geometry/ and checkpoint paths resolve identically
    gd = load_gait_dynamics_module()

    opt = gd.parse_opt()
    opt.subject_data_path = EXAMPLE_DIR
    opt.geometry_folder = os.path.join(EXAMPLE_DIR, "Geometry") + "/"
    opt.checkpoint_bl = os.path.join(EXAMPLE_DIR, "GaitDynamicsRefinement.pt")
    opt.checkpoint = os.path.join(EXAMPLE_DIR, "GaitDynamicsDiffusion.pt")

    print(f"Device: {gd.device} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("Loading GaitDynamicsRefinement.pt and GaitDynamicsDiffusion.pt...")
    refinement_model = gd.BaselineModel(opt, gd.TransformerEncoderArchitecture)
    diffusion_model = gd.MotionModel(opt)

    subject = "subject2"
    trial = "walking1"
    height_m = 1.96
    weight_kg = 79.2  # force-plate verified mass (consts.py)

    ik_path = os.path.join(UHLRICH_DIR, subject, "OpenSimData", "Mocap", "IK", f"{trial}.mot")
    osim_path = os.path.join(UHLRICH_DIR, subject, "OpenSimData", "Mocap", "Model", "LaiArnoldModified2017_poly_withArms_weldHand_scaled.osim")
    grf_path = os.path.join(UHLRICH_DIR, subject, "ForceData", f"{trial}_forces.mot")

    _, ik_gt_df = read_mot(ik_path)
    _, grf_gt_df = read_mot(grf_path)

    # Save temporary file with knee columns removed
    masked_ik_path = os.path.join(OUT_DIR, f"{subject}_{trial}_masked_knees.mot")
    write_masked_mot(ik_path, masked_ik_path, ["knee_angle_r", "knee_angle_l"])

    # Warmup pass + Run A (Complete Kinematics)
    print("\n--- Run A: Complete Kinematics (Refinement Model Only) ---")
    pred_complete, timing_complete = run_trial(gd, opt, refinement_model, diffusion_model, ik_path, osim_path, height_m, weight_kg, 0.0)
    metrics_complete, curves_complete = evaluate_against_gt(pred_complete, ik_gt_df, grf_gt_df, weight_kg)
    print("Timing:", timing_complete)
    print("Metrics:", json.dumps(metrics_complete, indent=2))

    # Run B (Masked Bilateral Knees -> 50-Step DDIM Diffusion + Refinement)
    print("\n--- Run B: Masked Bilateral Knees (50-Step DDIM + Refinement) ---")
    pred_masked, timing_masked = run_trial(gd, opt, refinement_model, diffusion_model, masked_ik_path, osim_path, height_m, weight_kg, 0.0)
    metrics_masked, curves_masked = evaluate_against_gt(pred_masked, ik_gt_df, grf_gt_df, weight_kg)
    print("Timing:", timing_masked)
    print("Metrics:", json.dumps(metrics_masked, indent=2))

    # Save metrics JSON
    results = {
        "subject": subject,
        "trial": trial,
        "height_m": height_m,
        "weight_kg": weight_kg,
        "treadmill_speed_ms": 0.0,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "complete_kinematics": {"timing": timing_complete, "metrics": metrics_complete},
        "masked_knees_50ddim": {"timing": timing_masked, "metrics": metrics_masked},
    }
    json_path = os.path.join(OUT_DIR, "step6_metrics.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # Generate 3-panel verification figure
    _fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    t = curves_masked["time"]

    # Panel 1: Bilateral Knee Angle Inpainting
    axes[0].plot(t, curves_masked["knee_angle_r_gt_deg"], "k-", lw=2, label="Right Knee GT (Mocap)")
    axes[0].plot(t, curves_masked["knee_angle_r_pred_deg"], "r--", lw=1.8, label=f"Right Knee Inpainted (RMSE={metrics_masked['knee_angle_r_rmse_deg']:.2f}°)")
    axes[0].plot(t, curves_masked["knee_angle_l_gt_deg"], "b-", lw=1.5, alpha=0.7, label="Left Knee GT (Mocap)")
    axes[0].plot(t, curves_masked["knee_angle_l_pred_deg"], "c--", lw=1.5, label=f"Left Knee Inpainted (RMSE={metrics_masked['knee_angle_l_rmse_deg']:.2f}°)")
    axes[0].set_ylabel("Knee Flexion (deg)")
    axes[0].set_title(f"Step 6 Baseline Verification — Uhlrich 2023 {subject}/{trial} (50 DDIM steps, m={weight_kg} kg)")
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Right Vertical GRF (% BW)
    axes[1].plot(t, curves_complete["r_vy_gt_bw"], "k-", lw=2, label="Measured Force Plate (2000→100 Hz)")
    axes[1].plot(t, curves_complete["r_vy_pred_bw"], "g--", lw=1.8, label=f"Complete Kin. Pred (MAE={metrics_complete['r_vy_mae_pct_bw']:.2f}% BW)")
    axes[1].plot(t, curves_masked["r_vy_pred_bw"], "r:", lw=2.0, label=f"Masked-Knee 50-DDIM Pred (MAE={metrics_masked['r_vy_mae_pct_bw']:.2f}% BW)")
    axes[1].set_ylabel("Right Vertical GRF (% BW)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Left Vertical GRF (% BW)
    axes[2].plot(t, curves_complete["l_vy_gt_bw"], "k-", lw=2, label="Measured Force Plate (2000→100 Hz)")
    axes[2].plot(t, curves_complete["l_vy_pred_bw"], "g--", lw=1.8, label=f"Complete Kin. Pred (MAE={metrics_complete['l_vy_mae_pct_bw']:.2f}% BW)")
    axes[2].plot(t, curves_masked["l_vy_pred_bw"], "r:", lw=2.0, label=f"Masked-Knee 50-DDIM Pred (MAE={metrics_masked['l_vy_mae_pct_bw']:.2f}% BW)")
    axes[2].set_ylabel("Left Vertical GRF (% BW)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(FIGURES_DIR, "step6_subject2_walking1_baseline.png")
    plt.savefig(fig_path, dpi=150)
    print(f"\nSaved metrics to: {json_path}")
    print(f"Saved plot to:    {fig_path}")


if __name__ == "__main__":
    main()
