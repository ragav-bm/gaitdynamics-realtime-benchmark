"""Track 1A: Compare DDIM and 2nd-order DPM-Solver++(2M) across step counts N in {50, 25, 15, 10, 5, 2, 1}.

Inputs:
    config.yaml, datasets/modified/uhlrich2023_clean/ (60 unseen gait trials), pretrained checkpoints.
Outputs:
    results/metrics/step7_track1_per_trial.csv, results/metrics/step7_track1_summary.json,
    results/figures/step7_pareto_speed_vs_accuracy.png.
"""
import itertools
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


@torch.no_grad()
def inpaint_ddim_n_steps(diffusion, shape, constraint, n_steps: int):
    """DDIM inpainting with configurable step count."""
    batch = shape[0]
    device = diffusion.betas.device
    total_timesteps = diffusion.n_timestep

    times = torch.linspace(-1, total_timesteps - 1, steps=n_steps + 1)
    times = list(reversed(times.int().tolist()))
    time_pairs = list(itertools.pairwise(times))

    x = torch.randn(shape, device=device)
    cond = constraint["cond"].to(device)
    mask = constraint["mask"].to(device)
    value = constraint["value"].to(device)

    for t_cur, t_next in time_pairs:
        time_cond = torch.full((batch,), t_cur, device=device, dtype=torch.long)
        pred_noise, x_start, *_ = diffusion.model_predictions(
            x, cond, time_cond, clip_x_start=diffusion.clip_denoised
        )

        if t_next < 0:
            return x_start

        alpha_next = diffusion.alphas_cumprod[t_next]
        c = (1.0 - alpha_next).clamp(min=0.0).sqrt()
        x = x_start * alpha_next.sqrt() + c * pred_noise

        # Replace unmasked channels with noisy ground truth at t_next
        timesteps_next = torch.full((batch,), t_next, device=device, dtype=torch.long)
        value_noisy = diffusion.q_sample(value, timesteps_next) if (t_cur > 0) else x
        x = value_noisy * mask + (1.0 - mask) * x

    return x


@torch.no_grad()
def inpaint_dpm_solver_pp_2m(diffusion, shape, constraint, n_steps: int):
    """2nd-order multistep DPM-Solver++(2M) for x0-prediction (Lu et al., 2022)."""
    batch = shape[0]
    device = diffusion.betas.device
    total_timesteps = diffusion.n_timestep

    times = torch.linspace(-1, total_timesteps - 1, steps=n_steps + 1)
    times = list(reversed(times.int().tolist()))
    time_pairs = list(itertools.pairwise(times))

    # Log-SNR schedule: alpha = sqrt(alpha_bar), sigma = sqrt(1 - alpha_bar), lambda = log(alpha / sigma)
    alpha_bar = diffusion.alphas_cumprod.clamp(min=1e-8, max=1.0 - 1e-8)
    alphas = alpha_bar.sqrt()
    sigmas = (1.0 - alpha_bar).sqrt()
    lambdas = torch.log(alphas) - torch.log(sigmas)

    x = torch.randn(shape, device=device)
    cond = constraint["cond"].to(device)
    mask = constraint["mask"].to(device)
    value = constraint["value"].to(device)

    prev_x0 = None
    prev_t = None

    for step_idx, (t_cur, t_next) in enumerate(time_pairs):
        time_cond = torch.full((batch,), t_cur, device=device, dtype=torch.long)
        _, x0_cur, *_ = diffusion.model_predictions(
            x, cond, time_cond, clip_x_start=diffusion.clip_denoised
        )

        if t_next < 0:
            return x0_cur

        lam_cur = lambdas[t_cur]
        lam_next = lambdas[t_next]
        h_i = lam_next - lam_cur  # Log-SNR step size (> 0 along reverse path)

        # 1st step reduces to DDIM; remaining steps reuse prev_x0 for 2nd-order curvature (no extra NFE)
        if prev_x0 is None or step_idx == 0:
            D_i = x0_cur
        else:
            h_prev = lam_cur - lambdas[prev_t]
            r_i = h_prev / h_i.clamp(min=1e-6)
            D_i = (1.0 + 0.5 / r_i) * x0_cur - (0.5 / r_i) * prev_x0

        # Exponential integrator update (Lu et al., 2022, Algorithm 2)
        sigma_ratio = sigmas[t_next] / sigmas[t_cur]
        x = sigma_ratio * x - alphas[t_next] * (torch.exp(-h_i) - 1.0) * D_i

        prev_x0 = x0_cur
        prev_t = t_cur

        # Blend forward-diffused known joints back into unmasked channels
        timesteps_next = torch.full((batch,), t_next, device=device, dtype=torch.long)
        value_noisy = diffusion.q_sample(value, timesteps_next) if (t_cur > 0) else x
        x = value_noisy * mask + (1.0 - mask) * x

    return x


SOLVER_REGISTRY = {
    "ddim": inpaint_ddim_n_steps,
    "dpm_solver_pp_2m": inpaint_dpm_solver_pp_2m,
}


def benchmark_latency(opt, refinement_model, diffusion_model, solver_name, n_steps, warmup=3, n_runs=20):
    """Measure single-window (batch=1, 150 frames) GPU latency in milliseconds."""
    solver_fn = SOLVER_REGISTRY[solver_name]
    D = len(opt.model_states_column_names)
    st = torch.zeros((1, opt.window_len, D), dtype=torch.float32)
    mk = torch.zeros((1, opt.window_len, D), dtype=torch.float32)
    mk[:, :, opt.kinematic_diffusion_col_loc] = 1.0
    for col in ["knee_angle_r", "knee_angle_r_vel", "knee_angle_l", "knee_angle_l_vel"]:
        mk[:, :, opt.model_states_column_names.index(col)] = 0.0
    cond = torch.ones([6])
    constraint = {"mask": mk, "value": st, "cond": cond}

    for _ in range(warmup):
        _ = solver_fn(diffusion_model.diffusion, st.shape, constraint, n_steps)
        _ = refinement_model.eval_loop(opt, st, mk, num_of_generation_per_window=1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    diff_ms, ref_ms = [], []
    for _ in range(n_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = solver_fn(diffusion_model.diffusion, st.shape, constraint, n_steps)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        diff_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = refinement_model.eval_loop(opt, st, mk, num_of_generation_per_window=1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ref_ms.append((time.perf_counter() - t1) * 1000.0)

    total_mean = float(np.mean(diff_ms) + np.mean(ref_ms))
    return {
        "diff_ms_mean": round(float(np.mean(diff_ms)), 2),
        "diff_ms_std": round(float(np.std(diff_ms)), 2),
        "ref_ms_mean": round(float(np.mean(ref_ms)), 2),
        "total_ms_mean": round(total_mean, 2),
        "effective_fps": round(150.0 / (total_mean / 1000.0), 1),
    }


def run_trial_with_solver(gd, opt, skel, refinement_model, diffusion_model, trial_cache,
                          solver_name: str, n_steps: int, masked_cols: list, stride: int = 50):
    """Mask bilateral knees, run diffusion inpainting, and predict forces with refinement model."""
    solver_fn = SOLVER_REGISTRY[solver_name]
    norm_pose = trial_cache["norm_pose"]

    col_loc_to_unmask = list(opt.kinematic_diffusion_col_loc)
    for col in masked_cols:
        idx = opt.model_states_column_names.index(col)
        if idx in col_loc_to_unmask:
            col_loc_to_unmask.remove(idx)

    state_true, masks, s_list, e_list = utils.build_clean_windows(
        norm_pose, opt, col_loc_to_unmask, stride=stride
    )

    cond = torch.ones([6])
    constraint = {"mask": masks, "value": state_true.clone(), "cond": cond}
    samples = solver_fn(diffusion_model.diffusion, state_true.shape, constraint, n_steps)
    state_inpainted = state_true * masks + (1.0 - masks) * samples.to(state_true.device)

    valid_frames = (masks.sum(dim=2, keepdim=True) > 0).float()
    masks_for_ref = torch.zeros_like(masks)
    masks_for_ref[:, :, opt.kinematic_diffusion_col_loc] = 1.0
    masks_for_ref = masks_for_ref * valid_frames

    state_pred = refinement_model.eval_loop(opt, state_inpainted, masks_for_ref, num_of_generation_per_window=1)[0]

    L = norm_pose.shape[0]
    results_pred, _ = gd.convert_overlapped_list_to_array(L, state_pred, s_list, e_list)
    height_m = trial_cache["height_m"]
    weight_kg = trial_cache["weight_kg"]

    results_pred = gd.inverse_convert_addb_state_to_model_input(
        torch.from_numpy(results_pred).unsqueeze(0),
        opt.model_states_column_names, 0.0, opt.joints_3d, opt.osim_dof_columns,
        trial_cache["pos_vec"], torch.tensor([height_m]),
    )[0].numpy()
    results_pred = gd.inverse_norm_cops(skel, results_pred, opt, weight_kg, height_m)
    results_pred = gd.inverse_align_moving_direction(results_pred, opt.osim_dof_columns, trial_cache["rot_mat"])

    results_pred[:, -12:-9] *= weight_kg
    results_pred[:, -6:-3] *= weight_kg
    return pd.DataFrame(results_pred, columns=opt.osim_dof_columns)


def plot_pareto(summary_rows: list, cfg: dict, fig_path: str):
    """Plot 3-panel Track 1A speed vs. knee RMSE, vertical GRF MAE, and jerk RMS Pareto curves."""
    df = pd.DataFrame(summary_rows)
    _fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    styles = {
        "ddim": {"color": "#1f77b4", "marker": "o", "label": "1st-Order DDIM"},
        "dpm_solver_pp_2m": {"color": "#d62728", "marker": "s", "label": "2nd-Order DPM-Solver++(2M)"},
    }

    for solver, st in styles.items():
        sub = df[df["solver"] == solver].sort_values("n_steps")
        # Panel 1: Latency vs. Bilateral Knee RMSE
        axes[0].errorbar(
            sub["total_ms_mean"], sub["knee_rmse_mean"], yerr=sub["knee_rmse_seed_sd"],
            color=st["color"], marker=st["marker"], lw=2, capsize=3, label=st["label"],
        )
        for _, r in sub.iterrows():
            if solver == "ddim":
                axes[0].annotate(f"N={int(r['n_steps'])}", (r["total_ms_mean"], r["knee_rmse_mean"]),
                                 textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color=st["color"])

        # Panel 2: Latency vs. Vertical GRF MAE (% BW)
        axes[1].errorbar(
            sub["total_ms_mean"], sub["vgrf_mae_mean"], yerr=sub["vgrf_mae_seed_sd"],
            color=st["color"], marker=st["marker"], lw=2, capsize=3, label=st["label"],
        )

        # Panel 3: Step Count vs. Knee Jerk RMS (deg/s^3)
        axes[2].plot(
            sub["n_steps"], sub["jerk_rms_mean"] / 1e4,
            color=st["color"], marker=st["marker"], lw=2, label=st["label"],
        )

    # Shaded "Real-Time (<50 ms) & Clinically Valid (<5.0 deg)" target zone on Panel 1
    axes[0].axvspan(0, cfg["thresholds"]["biofeedback_latency_ms"], color="green", alpha=0.08)
    axes[0].axvline(cfg["thresholds"]["biofeedback_latency_ms"], color="green", ls="--", lw=1.2, label="Biofeedback (<50 ms)")
    axes[0].axhline(cfg["thresholds"]["clinical_knee_rmse_deg"], color="black", ls=":", lw=1.3, label="Clinical Limit (5.0°)")
    axes[0].set_xlabel("Single-Window GPU Latency (ms)")
    axes[0].set_ylabel("Bilateral Knee RMSE (deg)")
    axes[0].set_title("Pareto Curve: Speed vs. Knee Inpainting")
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].axvline(cfg["thresholds"]["biofeedback_latency_ms"], color="green", ls="--", lw=1.2, label="Biofeedback (<50 ms)")
    axes[1].axhline(cfg["thresholds"]["healthy_walking_mdc_bw"], color="navy", ls="--", lw=1.2, label="Healthy MDC (10.2% BW)")
    axes[1].axhline(cfg["thresholds"]["post_stroke_mdc_bw"], color="purple", ls=":", lw=1.2, label="Stroke MDC (4.7% BW)")
    axes[1].set_xlabel("Single-Window GPU Latency (ms)")
    axes[1].set_ylabel("Mean Vertical GRF MAE (% BW)")
    axes[1].set_title("Pareto Curve: Speed vs. Vertical GRF Error")
    axes[1].legend(fontsize=7.5, loc="upper right")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xscale("log")
    axes[2].set_xticks([1, 2, 5, 10, 15, 25, 50])
    axes[2].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[2].set_xlabel("Diffusion Sampling Steps (N)")
    axes[2].set_ylabel("Knee Jerk RMS (×10⁴ deg/s³)")
    axes[2].set_title("Smoothness: Diffusion Chatter vs. Steps")
    axes[2].legend(fontsize=7.5, loc="upper right")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)


def main():
    """Run the 2,520-trial Track 1A solver x step-count sweep and save metrics and Pareto plot."""
    cfg = utils.load_config()
    example_dir = cfg["paths"]["example_dir"]
    clean_dir = cfg["paths"]["clean_dataset_dir"]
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

    # Load all 60 in-distribution gait trials into memory
    manifest = pd.read_csv(os.path.join(clean_dir, "manifest.csv"))
    gait_df = manifest[manifest["in_distribution"] == True].reset_index(drop=True)
    print(f"Caching {len(gait_df)} in-distribution gait trials (10 unseen subjects)...")

    skels = {}
    for subj in sorted(gait_df["subject"].unique()):
        osim_rel = gait_df.loc[gait_df["subject"] == subj, "osim_path"].iloc[0]
        skels[subj] = gd.nimble.biomechanics.OpenSimParser.parseOsim(
            os.path.join(clean_dir, osim_rel), opt.geometry_folder
        ).skeleton

    trial_caches = []
    for _, row in gait_df.iterrows():
        ik_df, in_deg = utils.read_mot(os.path.join(clean_dir, row["ik_mocap_path"]))
        grf_df, _ = utils.read_mot(os.path.join(clean_dir, row["grf_100hz_path"]))
        norm_pose, rot_mat, pos_vec = utils.preprocess_trial_to_model_tensor(
            gd, opt, refinement_model.normalizer, ik_df, in_deg, row["height_m"], 0.0
        )
        trial_caches.append({
            "trial_uid": row["trial_uid"],
            "subject": row["subject"],
            "task_group": row["task_group"],
            "height_m": float(row["height_m"]),
            "weight_kg": float(row["weight_kg"]),
            "ik_df": ik_df,
            "grf_df": grf_df,
            "norm_pose": norm_pose,
            "rot_mat": rot_mat,
            "pos_vec": pos_vec,
        })

    solvers = cfg["track1"]["solvers"]
    step_grid = cfg["track1"]["sampling_steps"]
    seeds = cfg["track1"]["seeds"]
    masked_cols = cfg["evaluation"]["masked_knee_cols"]
    stride = cfg["evaluation"]["stride"]

    all_rows = []
    summary_rows = []
    t_global = time.perf_counter()

    for solver_name in solvers:
        for n_steps in step_grid:
            t_cfg = time.perf_counter()
            lat = benchmark_latency(
                opt, refinement_model, diffusion_model, solver_name, n_steps,
                warmup=cfg["track1"]["latency_warmup_runs"],
                n_runs=cfg["track1"]["latency_timed_runs"],
            )

            seed_knee_means, seed_grf_means = [], []
            cfg_rows = []
            for seed in seeds:
                seed_knees, seed_grfs = [], []
                for tc in trial_caches:
                    utils.set_all_seeds(seed)
                    pred_df = run_trial_with_solver(
                        gd, opt, skels[tc["subject"]], refinement_model, diffusion_model,
                        tc, solver_name, n_steps, masked_cols, stride=stride,
                    )
                    m = utils.compute_metrics(pred_df, tc["ik_df"], tc["grf_df"], tc["weight_kg"])
                    rec = {
                        "solver": solver_name,
                        "n_steps": n_steps,
                        "seed": seed,
                        "trial_uid": tc["trial_uid"],
                        "subject": tc["subject"],
                        "task_group": tc["task_group"],
                        "mean_knee_rmse_deg": m["mean_knee_rmse_deg"],
                        "mean_vy_mae_bw": m["mean_vy_mae_bw"],
                        "mean_vy_peak_err_bw": m["mean_vy_peak_err_bw"],
                        "mean_vy_corr": m["mean_vy_corr"],
                        "mean_vy_swing_leak_bw": m["mean_vy_swing_leak_bw"],
                        "mean_vel_viol_pct": m["mean_vel_viol_pct"],
                        "mean_jerk_rms": m["mean_jerk_rms"],
                    }
                    all_rows.append(rec)
                    cfg_rows.append(rec)
                    seed_knees.append(m["mean_knee_rmse_deg"])
                    seed_grfs.append(m["mean_vy_mae_bw"])
                seed_knee_means.append(float(np.mean(seed_knees)))
                seed_grf_means.append(float(np.mean(seed_grfs)))

            cdf = pd.DataFrame(cfg_rows)
            srow = {
                "solver": solver_name,
                "n_steps": n_steps,
                **lat,
                "knee_rmse_mean": round(float(cdf["mean_knee_rmse_deg"].mean()), 3),
                "knee_rmse_trial_sd": round(float(cdf["mean_knee_rmse_deg"].std()), 3),
                "knee_rmse_seed_sd": round(float(np.std(seed_knee_means, ddof=1)), 4),
                "vgrf_mae_mean": round(float(cdf["mean_vy_mae_bw"].mean()), 3),
                "vgrf_mae_trial_sd": round(float(cdf["mean_vy_mae_bw"].std()), 3),
                "vgrf_mae_seed_sd": round(float(np.std(seed_grf_means, ddof=1)), 4),
                "vgrf_peak_err_mean": round(float(cdf["mean_vy_peak_err_bw"].mean()), 3),
                "vgrf_corr_mean": round(float(cdf["mean_vy_corr"].mean()), 4),
                "swing_leak_mean": round(float(cdf["mean_vy_swing_leak_bw"].mean()), 3),
                "vel_viol_pct": round(float(cdf["mean_vel_viol_pct"].mean()), 4),
                "jerk_rms_mean": round(float(cdf["mean_jerk_rms"].mean()), 1),
                "passes_biofeedback_50ms": lat["total_ms_mean"] < cfg["thresholds"]["biofeedback_latency_ms"],
                "passes_knee_5deg": float(cdf["mean_knee_rmse_deg"].mean()) < cfg["thresholds"]["clinical_knee_rmse_deg"],
                "passes_healthy_mdc": float(cdf["mean_vy_mae_bw"].mean()) < cfg["thresholds"]["healthy_walking_mdc_bw"],
            }
            summary_rows.append(srow)
            print(
                f"[{solver_name:16s} | N={n_steps:2d}] "
                f"lat={lat['total_ms_mean']:6.2f} ms ({lat['effective_fps']:7.1f} FPS) | "
                f"knee={srow['knee_rmse_mean']:5.2f}° | vGRF={srow['vgrf_mae_mean']:5.2f}% BW | "
                f"jerk={srow['jerk_rms_mean']/1e4:5.1f}e4 | vel_viol={srow['vel_viol_pct']:.3f}% "
                f"({time.perf_counter() - t_cfg:.1f} s)"
            )

    # Save per-trial CSV, summary JSON, and 3-panel Pareto plot
    csv_path = os.path.join(metrics_dir, "step7_track1_per_trial.csv")
    json_path = os.path.join(metrics_dir, "step7_track1_summary.json")
    fig_path = os.path.join(figures_dir, "step7_pareto_speed_vs_accuracy.png")

    pd.DataFrame(all_rows).to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump({
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "n_trials": len(trial_caches),
            "seeds": seeds,
            "total_runtime_s": round(time.perf_counter() - t_global, 1),
            "summary": summary_rows,
        }, f, indent=2)

    plot_pareto(summary_rows, cfg, fig_path)
    print(f"\nDone in {time.perf_counter() - t_global:.1f} s!")
    print(f"Saved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved plot: {fig_path}")


if __name__ == "__main__":
    main()
