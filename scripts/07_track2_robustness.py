"""
Step 8 (Track 2): Focused Out-of-Lab Sensor Robustness (2 High-Impact Comparisons)
==================================================================================
Evaluates GaitDynamics across all 60 unseen in-distribution gait trials
(30 walking + 30 walkingTS, 10 subjects) on TWO focused real-world modalities:

  1. REAL 2-Camera Smartphone Video (`ik_opencap_2cam.mot`) vs. Clean Lab Mocap
     (zero synthetic assumptions — authentic out-of-lab camera accuracy!)
  2. Wearable IMU Mounting Bias + Gyro Drift (3 clean levels: Mild 2°+1°/s,
     Moderate 5°+3°/s, Severe 10°+5°/s) injected on raw OpenSim angles BEFORE
     preprocessing so 6D rotations and angular velocities remain consistent.
"""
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

# 18 lower-limb joint angles perturbed in Comparison 2 (IMU Bias + Gyro Drift)
ANGLE_COLS = [
    "pelvis_tilt", "pelvis_list", "pelvis_rotation",
    "hip_flexion_r", "hip_adduction_r", "hip_rotation_r",
    "knee_angle_r", "ankle_angle_r", "subtalar_angle_r",
    "hip_flexion_l", "hip_adduction_l", "hip_rotation_l",
    "knee_angle_l", "ankle_angle_l", "subtalar_angle_l",
    "lumbar_extension", "lumbar_bending", "lumbar_rotation",
]


# =============================================================================
# 1. WEARABLE IMU BIAS + DRIFT PERTURBATION (ON RAW OPENSIM ANGLES)
# =============================================================================

def add_imu_bias_and_drift(ik_df: pd.DataFrame, bias_deg: float, drift_deg_s: float,
                           rng: np.random.Generator) -> pd.DataFrame:
    """Add independent random-sign static strap offset b0 + linear gyro drift r*t."""
    drifted = ik_df.copy()
    t = drifted["time"].values - drifted["time"].values[0]
    for col in ANGLE_COLS:
        if col in drifted.columns:
            sign_b = rng.choice([-1.0, 1.0])
            sign_r = rng.choice([-1.0, 1.0])
            drifted[col] = drifted[col].values + sign_b * bias_deg + sign_r * drift_deg_s * t
    return drifted


# =============================================================================
# 2. FORCE PREDICTION PIPELINE (PREPROCESS -> REFINEMENT -> OPENSIM GRFs)
# =============================================================================

def run_grf_from_ik(gd, opt, skel, refinement_model, ik_df, in_deg, height_m, weight_kg, stride=50):
    """Preprocess raw/OpenCap/drifted IK -> Force Refinement -> predicted GRFs in Newtons."""
    norm_pose, rot_mat, pos_vec = utils.preprocess_trial_to_model_tensor(
        gd, opt, refinement_model.normalizer, ik_df, in_deg, height_m, 0.0
    )
    state_true, masks, s_list, e_list = utils.build_clean_windows(
        norm_pose, opt, list(opt.kinematic_diffusion_col_loc), stride=stride
    )
    state_pred = refinement_model.eval_loop(opt, state_true, masks, num_of_generation_per_window=1)[0]

    L = norm_pose.shape[0]
    results_pred, _ = gd.convert_overlapped_list_to_array(L, state_pred, s_list, e_list)
    results_pred = gd.inverse_convert_addb_state_to_model_input(
        torch.from_numpy(results_pred).unsqueeze(0),
        opt.model_states_column_names, 0.0, opt.joints_3d, opt.osim_dof_columns,
        pos_vec, torch.tensor([height_m]),
    )[0].numpy()
    results_pred = gd.inverse_norm_cops(skel, results_pred, opt, weight_kg, height_m)
    results_pred = gd.inverse_align_moving_direction(results_pred, opt.osim_dof_columns, rot_mat)
    results_pred[:, -12:-9] *= weight_kg
    results_pred[:, -6:-3] *= weight_kg
    return pd.DataFrame(results_pred, columns=opt.osim_dof_columns)


# =============================================================================
# 3. 2-PANEL PRESENTATION FIGURE
# =============================================================================

def plot_track2_two_panel(summary: dict, fig_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    clean = summary["clean_mocap_baseline"]
    oc = summary["comparison1_real_opencap_2cam"]

    # --- Panel A: Comparison 1 — Real 2-iPhone Smartphone Video vs. Lab Mocap ---
    labels_a = ["Lab Mocap\n(Optical Vicon)", "Real 2-iPhone Video\n(OpenCap)"]
    means_a = [clean["vgrf_mae_mean"], oc["vgrf_mae_mean"]]
    sds_a = [clean["vgrf_mae_sd"], oc["vgrf_mae_sd"]]
    bars_a = axes[0].bar(labels_a, means_a, yerr=sds_a, capsize=5, width=0.48,
                         color=["#2ca02c", "#17becf"], alpha=0.88, edgecolor="black", lw=0.8)
    for b, m, sd in zip(bars_a, means_a, sds_a):
        axes[0].text(b.get_x() + b.get_width() / 2, m + sd + 0.35, f"{m:.2f}% BW",
                     ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[0].axhline(10.2, color="navy", ls="--", lw=1.3, label="Healthy Walking MDC (10.2% BW)")
    axes[0].axhline(4.7, color="purple", ls=":", lw=1.2, label="Post-Stroke MDC (4.7% BW)")
    axes[0].set_ylim(0, max(13.0, max(means_a) + max(sds_a) + 2.5))
    axes[0].set_ylabel("Mean Vertical GRF MAE (% BW)")
    axes[0].set_title(
        f"A. Real Smartphone Video vs. Lab Mocap\n(Input Knee Diff = {oc['input_knee_diff_vs_mocap_deg']:.2f}°, r = {oc['vgrf_corr_mean']:.3f})",
        fontweight="bold",
    )
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(True, axis="y", alpha=0.3)

    # --- Panel B: Comparison 2 — Wearable IMU Mounting Bias + Gyro Drift ---
    imu_rows = summary["comparison2_imu_bias_drift"]
    labels_b = ["Clean\nMocap"] + [r["label"] for r in imu_rows]
    means_b = [clean["vgrf_mae_mean"]] + [r["vgrf_mae_mean"] for r in imu_rows]
    sds_b = [clean["vgrf_mae_sd"]] + [r["vgrf_mae_sd"] for r in imu_rows]
    colors_b = ["#2ca02c", "#ffbb78", "#ff7f0e", "#d62728"]

    bars_b = axes[1].bar(np.arange(len(labels_b)), means_b, yerr=sds_b, capsize=4, width=0.55,
                         color=colors_b, alpha=0.88, edgecolor="black", lw=0.8)
    for b, m, sd in zip(bars_b, means_b, sds_b):
        axes[1].text(b.get_x() + b.get_width() / 2, m + sd + 0.35, f"{m:.2f}%",
                     ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].axhline(10.2, color="navy", ls="--", lw=1.3, label="Healthy Walking MDC (10.2% BW)")
    axes[1].axhline(4.7, color="purple", ls=":", lw=1.2, label="Post-Stroke MDC (4.7% BW)")
    axes[1].set_xticks(np.arange(len(labels_b)))
    axes[1].set_xticklabels(labels_b, fontsize=9)
    axes[1].set_ylim(0, max(13.0, max(means_b) + max(sds_b) + 2.5))
    axes[1].set_ylabel("Mean Vertical GRF MAE (% BW)")
    axes[1].set_title("B. Wearable IMU Mounting Bias + Gyro Drift\n(Perturbed Before Preprocessing)", fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Track 2 Robustness: Real 2-iPhone Video & Wearable IMU Bias/Drift (n = 60 Unseen Gait Trials, 10 Subjects)",
                 fontsize=11.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(fig_path, dpi=150)


# =============================================================================
# 4. MAIN BENCHMARK
# =============================================================================

def main():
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
    gd.opt = opt

    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    refinement_model = gd.BaselineModel(opt, gd.TransformerEncoderArchitecture)

    manifest = pd.read_csv(os.path.join(clean_dir, "manifest.csv"))
    gait_df = manifest[manifest["in_distribution"] == True].reset_index(drop=True)
    print(f"Loaded {len(gait_df)} unseen gait trials across {gait_df['subject'].nunique()} subjects.")

    skels = {}
    for subj in sorted(gait_df["subject"].unique()):
        osim_rel = gait_df.loc[gait_df["subject"] == subj, "osim_path"].iloc[0]
        skels[subj] = gd.nimble.biomechanics.OpenSimParser.parseOsim(
            os.path.join(clean_dir, osim_rel), opt.geometry_folder
        ).skeleton

    trials = []
    for _, row in gait_df.iterrows():
        ik_df, in_deg = utils.read_mot(os.path.join(clean_dir, row["ik_mocap_path"]))
        grf_df, _ = utils.read_mot(os.path.join(clean_dir, row["grf_100hz_path"]))
        oc_df, oc_deg = utils.read_mot(os.path.join(clean_dir, row["ik_opencap_2cam_path"]))
        trials.append({
            "trial_uid": row["trial_uid"], "subject": row["subject"], "task_group": row["task_group"],
            "height_m": float(row["height_m"]), "weight_kg": float(row["weight_kg"]),
            "ik_df": ik_df, "in_deg": in_deg, "grf_df": grf_df, "oc_df": oc_df, "oc_deg": oc_deg,
        })

    t0 = time.perf_counter()
    all_rows, summary = [], {}

    # --- Reference: Clean Lab Mocap ---
    v_c, p_c, r_c = [], [], []
    for tc in trials:
        pred = run_grf_from_ik(gd, opt, skels[tc["subject"]], refinement_model,
                               tc["ik_df"], tc["in_deg"], tc["height_m"], tc["weight_kg"])
        m = utils.compute_metrics(pred, tc["ik_df"], tc["grf_df"], tc["weight_kg"])
        v_c.append(m["mean_vy_mae_bw"]); p_c.append(m["mean_vy_peak_err_bw"]); r_c.append(m["mean_vy_corr"])
        all_rows.append({"comparison": "clean_mocap", "level": "clean", "trial_uid": tc["trial_uid"], "vgrf_mae_bw": m["mean_vy_mae_bw"], "vgrf_peak_err_bw": m["mean_vy_peak_err_bw"], "vgrf_corr": m["mean_vy_corr"]})
    summary["clean_mocap_baseline"] = {
        "vgrf_mae_mean": round(float(np.mean(v_c)), 2),
        "vgrf_mae_sd": round(float(np.std(v_c)), 2),
        "vgrf_peak_err_mean": round(float(np.mean(p_c)), 2),
        "vgrf_corr_mean": round(float(np.mean(r_c)), 4),
    }
    print(f"[Clean Lab Mocap]          vGRF MAE = {summary['clean_mocap_baseline']['vgrf_mae_mean']:5.2f} ± {summary['clean_mocap_baseline']['vgrf_mae_sd']:.2f}% BW | r = {summary['clean_mocap_baseline']['vgrf_corr_mean']:.4f}")

    # --- Comparison 1: REAL 2-Camera Smartphone Video (OpenCap) ---
    v_o, p_o, r_o, k_diff = [], [], [], []
    for tc in trials:
        oc_df = tc["oc_df"]
        pred = run_grf_from_ik(gd, opt, skels[tc["subject"]], refinement_model,
                               oc_df, tc["oc_deg"], tc["height_m"], tc["weight_kg"])
        t_oc = oc_df["time"].values[:len(pred)]
        t_gt = tc["grf_df"]["time"].values
        grf_aligned = pd.DataFrame({"time": t_oc})
        for col in tc["grf_df"].columns:
            if col != "time":
                grf_aligned[col] = np.interp(t_oc, t_gt, tc["grf_df"][col].values)
        m = utils.compute_metrics(pred, oc_df, grf_aligned, tc["weight_kg"])
        v_o.append(m["mean_vy_mae_bw"]); p_o.append(m["mean_vy_peak_err_bw"]); r_o.append(m["mean_vy_corr"])

        k_gt = np.interp(t_oc, tc["ik_df"]["time"].values, tc["ik_df"]["knee_angle_r"].values)
        k_diff.append(float(np.sqrt(np.mean((oc_df["knee_angle_r"].values[:len(t_oc)] - k_gt) ** 2))))
        all_rows.append({"comparison": "real_opencap_2cam", "level": "2cam_iPhone", "trial_uid": tc["trial_uid"], "vgrf_mae_bw": m["mean_vy_mae_bw"], "vgrf_peak_err_bw": m["mean_vy_peak_err_bw"], "vgrf_corr": m["mean_vy_corr"]})

    summary["comparison1_real_opencap_2cam"] = {
        "vgrf_mae_mean": round(float(np.mean(v_o)), 2),
        "vgrf_mae_sd": round(float(np.std(v_o)), 2),
        "vgrf_peak_err_mean": round(float(np.mean(p_o)), 2),
        "vgrf_corr_mean": round(float(np.mean(r_o)), 4),
        "input_knee_diff_vs_mocap_deg": round(float(np.mean(k_diff)), 2),
        "passes_healthy_mdc": float(np.mean(v_o)) < 10.2,
    }
    oc_s = summary["comparison1_real_opencap_2cam"]
    print(f"[Comp 1: Real 2-iPhone]    vGRF MAE = {oc_s['vgrf_mae_mean']:5.2f} ± {oc_s['vgrf_mae_sd']:.2f}% BW | r = {oc_s['vgrf_corr_mean']:.4f} | Input Knee Diff = {oc_s['input_knee_diff_vs_mocap_deg']:.2f}°")

    # --- Comparison 2: Wearable IMU Mounting Bias + Gyro Drift (3 levels) ---
    summary["comparison2_imu_bias_drift"] = []
    for label, bias_d, drift_r in [("Mild\n2°+1°/s", 2.0, 1.0), ("Moderate\n5°+3°/s", 5.0, 3.0), ("Severe\n10°+5°/s", 10.0, 5.0)]:
        rng = np.random.default_rng(100)
        v_i, p_i, r_i = [], [], []
        for tc in trials:
            drifted_ik = add_imu_bias_and_drift(tc["ik_df"], bias_d, drift_r, rng)
            pred = run_grf_from_ik(gd, opt, skels[tc["subject"]], refinement_model,
                                   drifted_ik, tc["in_deg"], tc["height_m"], tc["weight_kg"])
            m = utils.compute_metrics(pred, tc["ik_df"], tc["grf_df"], tc["weight_kg"])
            v_i.append(m["mean_vy_mae_bw"]); p_i.append(m["mean_vy_peak_err_bw"]); r_i.append(m["mean_vy_corr"])
            all_rows.append({"comparison": "imu_bias_drift", "level": f"b{bias_d}_r{drift_r}", "trial_uid": tc["trial_uid"], "vgrf_mae_bw": m["mean_vy_mae_bw"], "vgrf_peak_err_bw": m["mean_vy_peak_err_bw"], "vgrf_corr": m["mean_vy_corr"]})
        rec = {
            "label": label, "bias_deg": bias_d, "drift_deg_s": drift_r,
            "vgrf_mae_mean": round(float(np.mean(v_i)), 2),
            "vgrf_mae_sd": round(float(np.std(v_i)), 2),
            "vgrf_peak_err_mean": round(float(np.mean(p_i)), 2),
            "vgrf_corr_mean": round(float(np.mean(r_i)), 4),
            "passes_healthy_mdc": float(np.mean(v_i)) < 10.2,
        }
        summary["comparison2_imu_bias_drift"].append(rec)
        print(f"[Comp 2: IMU {bias_d:4.1f}°+{drift_r:3.1f}°/s] vGRF MAE = {rec['vgrf_mae_mean']:5.2f} ± {rec['vgrf_mae_sd']:.2f}% BW | r = {rec['vgrf_corr_mean']:.4f} | MDC pass = {rec['passes_healthy_mdc']}")

    summary["total_runtime_s"] = round(time.perf_counter() - t0, 1)

    csv_path = os.path.join(metrics_dir, "step8_track2_per_trial.csv")
    json_path = os.path.join(metrics_dir, "step8_track2_summary.json")
    fig_path = os.path.join(figures_dir, "step8_track2_robustness.png")

    pd.DataFrame(all_rows).to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    plot_track2_two_panel(summary, fig_path)

    print(f"\nDone in {summary['total_runtime_s']} s!")
    print(f"Saved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")
    print(f"Saved plot: {fig_path}")


if __name__ == "__main__":
    main()
