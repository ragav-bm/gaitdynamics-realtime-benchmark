"""
Part B: Full-Cohort Step 6 Baseline Evaluation across ALL 160 intact, grouped trials
in benchmark_dataset/uhlrich2023_clean/ (10 unseen subjects, 5 task groups).
- Evaluates BOTH:
    1) Complete Kinematics (Refinement model only, 0 diffusion steps)
    2) Masked Bilateral Knees (50-step DDIM Diffusion + Refinement, masked in memory only)
- Properly pads <150-frame trials with mask=0 on padded frames (mirroring downstream_task_2_run.py:46)
  and uses overlapping + end-aligned full 150-frame windows on >150-frame trials (zero 8-frame tail stub).
- Does NOT touch seminar_gaitdiffusion/ or modify any stored dataset file.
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

WORKSPACE = "/home/robolab-1/workspaces/gaitDynamics"
REPO_DIR = os.path.join(WORKSPACE, "seminar_gaitdiffusion")
EXAMPLE_DIR = os.path.join(REPO_DIR, "example_usage")
CLEAN_DIR = os.path.join(WORKSPACE, "datasets", "modified", "uhlrich2023_clean")
METRICS_DIR = os.path.join(WORKSPACE, "experiments", "results", "metrics")
FIGURES_DIR = os.path.join(WORKSPACE, "experiments", "results", "figures")
OUT_DIR = METRICS_DIR
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_gait_dynamics_module():
    gd_path = os.path.join(EXAMPLE_DIR, "gait_dynamics.py")
    with open(gd_path, "r") as f:
        src = f.read()
    marker = "\nopt = usr_inputs()"
    src_lib = src.split(marker)[0]
    mod = types.ModuleType("gd_lib")
    mod.__file__ = gd_path
    exec(compile(src_lib, gd_path, "exec"), mod.__dict__)
    main_mod = sys.modules["__main__"]
    main_mod.Normalizer = mod.Normalizer
    main_mod.MinMaxScaler = mod.MinMaxScaler
    return mod


def read_mot(path: str):
    in_deg = False
    with open(path, "r", errors="replace") as f:
        for idx, line in enumerate(f, 1):
            if "inDegrees" in line and "yes" in line and "no" not in line:
                in_deg = True
            if "endheader" in line:
                end_line = idx
                break
    df = pd.read_csv(path, sep="\t", skiprows=end_line)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df, in_deg


def preprocess_trial_to_model_tensor(gd, opt, normalizer, ik_df, in_deg, height_m, treadmill_speed=0.0):
    """Exact same preprocessing as gait_dynamics.MotionDataset.load_addb, without dropping <152-frame trials."""
    poses_df = ik_df.copy()
    sampling_rate = round((poses_df.shape[0] - 1) / (poses_df["time"].iloc[-1] - poses_df["time"].iloc[0]))
    angle_scale = (np.pi / 180.0) if in_deg else 1.0

    poses_df = poses_df.astype(float)
    col_list = list(poses_df.columns)
    col_loc = [col_list.index(col) for col in gd.OSIM_DOF_ALL[:23]]
    angle_col_loc = [col_list.index(col) for col in gd.OSIM_DOF_ALL[:23] if col not in ["pelvis_tx", "pelvis_ty", "pelvis_tz"]]
    poses_df.iloc[:, angle_col_loc] = poses_df.iloc[:, angle_col_loc] * angle_scale
    poses = poses_df.values[:, col_loc]

    all_zeros = np.zeros([poses_df.shape[0], 12])
    states = np.concatenate([np.array(poses), all_zeros], axis=1)

    states_aligned, rot_mat = gd.align_moving_direction(states, opt.osim_dof_columns)
    if states_aligned is False:
        rot_mat = torch.eye(3).float()
    else:
        states = states_aligned

    states_df = pd.DataFrame(states, columns=opt.osim_dof_columns)
    states_df, pos_vec = gd.convert_addb_state_to_model_input(states_df, opt.joints_3d, sampling_rate)

    if sampling_rate != opt.target_sampling_rate:
        states_resampled = gd.linear_resample_data(states_df.values, sampling_rate, opt.target_sampling_rate)
        states_df = pd.DataFrame(states_resampled, columns=states_df.columns)

    assert opt.model_states_column_names == list(states_df.columns)
    converted = torch.tensor(states_df.values).float()

    # Velocity replacement for pelvis_tx/ty/tz (exact match to guess_vel_and_replace_txtytz)
    pelvis_pos_loc = [opt.model_states_column_names.index(col) for col in ["pelvis_tx", "pelvis_ty", "pelvis_tz"]]
    body_center = converted[:, 0:3].numpy()
    body_center = gd.data_filter(body_center, 10, opt.target_sampling_rate).astype(np.float32)
    vel_from_t = np.diff(body_center, axis=0) * opt.target_sampling_rate
    vel_from_t = np.concatenate([vel_from_t, vel_from_t[-1][None, :]], axis=0)
    vel_from_t[:, 0] = vel_from_t[:, 0] + treadmill_speed
    converted[:, pelvis_pos_loc] = torch.from_numpy(vel_from_t) / height_m

    norm_pose = normalizer.normalize(converted).clone().detach().float()
    return norm_pose, rot_mat, pos_vec


def build_clean_windows(norm_pose, opt, col_loc_to_unmask, stride=50):
    """
    Build 150-frame windows with ZERO tail-stub artifacts:
    - If trial_len < 150: single window padded at [trial_len:] with mask=0 on padded frames.
    - If trial_len >= 150: overlapping full 150-frame windows at 0, stride, ... PLUS end-aligned [L-150 : L].
    """
    L = norm_pose.shape[0]
    W = opt.window_len
    D = norm_pose.shape[1]

    poses_list, masks_list, s_list, e_list = [], [], [], []
    if L < W:
        data_ = torch.zeros((W, D), dtype=torch.float32)
        mask_ = torch.zeros((W, D), dtype=torch.float32)
        data_[:L] = norm_pose
        mask_[:L, col_loc_to_unmask] = 1.0
        poses_list.append(data_)
        masks_list.append(mask_)
        s_list.append(0)
        e_list.append(L)
    else:
        starts = list(range(0, L - W + 1, stride))
        if starts[-1] != L - W:
            starts.append(L - W)
        for s in starts:
            e = s + W
            mask_ = torch.zeros((W, D), dtype=torch.float32)
            mask_[:, col_loc_to_unmask] = 1.0
            poses_list.append(norm_pose[s:e].clone())
            masks_list.append(mask_)
            s_list.append(s)
            e_list.append(e)

    return torch.stack(poses_list), torch.stack(masks_list), s_list, e_list


def infer_trial(gd, opt, skel, refinement_model, diffusion_model, norm_pose, rot_mat, pos_vec,
                height_m, weight_kg, mask_knees=False, stride=50):
    col_loc_to_unmask = list(opt.kinematic_diffusion_col_loc)
    if mask_knees:
        for col in ["knee_angle_r", "knee_angle_r_vel", "knee_angle_l", "knee_angle_l_vel"]:
            idx = opt.model_states_column_names.index(col)
            if idx in col_loc_to_unmask:
                col_loc_to_unmask.remove(idx)

    state_true, masks, s_list, e_list = build_clean_windows(norm_pose, opt, col_loc_to_unmask, stride=stride)
    n_win = state_true.shape[0]

    # Stage 1: 50-step DDIM Diffusion (only when knees are masked)
    if mask_knees:
        cond = torch.ones([6])
        samples_all = []
        for i0 in range(0, n_win, opt.batch_size_inference):
            st_b = state_true[i0:i0 + opt.batch_size_inference]
            mk_b = masks[i0:i0 + opt.batch_size_inference]
            constraint = {"mask": mk_b, "value": st_b.clone(), "cond": cond}
            samp = diffusion_model.diffusion.inpaint_ddim_loop(st_b.shape, constraint=constraint)
            samp = st_b * mk_b + (1.0 - mk_b) * samp.to(st_b.device)
            samples_all.append(samp)
        state_for_ref = torch.cat(samples_all, dim=0)
        # Update masks to unmask reconstructed kinematics (only on valid non-padded frames)
        valid_frames = (masks.sum(dim=2, keepdim=True) > 0).float()
        masks_for_ref = torch.zeros_like(masks)
        masks_for_ref[:, :, opt.kinematic_diffusion_col_loc] = 1.0
        masks_for_ref = masks_for_ref * valid_frames
    else:
        state_for_ref = state_true
        masks_for_ref = masks

    # Stage 2: Force Refinement
    ref_preds = []
    for i0 in range(0, n_win, opt.batch_size_inference):
        st_b = state_for_ref[i0:i0 + opt.batch_size_inference]
        mk_b = masks_for_ref[i0:i0 + opt.batch_size_inference]
        pred_b = refinement_model.eval_loop(opt, st_b, mk_b, num_of_generation_per_window=1)[0]
        ref_preds.append(pred_b)
    state_pred = torch.cat(ref_preds, dim=0)

    L = norm_pose.shape[0]
    results_pred, _ = gd.convert_overlapped_list_to_array(L, state_pred, s_list, e_list)

    height_m_tensor = torch.tensor([height_m])
    results_pred = gd.inverse_convert_addb_state_to_model_input(
        torch.from_numpy(results_pred).unsqueeze(0),
        opt.model_states_column_names,
        0.0,
        opt.joints_3d,
        opt.osim_dof_columns,
        pos_vec,
        height_m_tensor,
    )[0].numpy()
    results_pred = gd.inverse_norm_cops(skel, results_pred, opt, weight_kg, height_m)
    results_pred = gd.inverse_align_moving_direction(results_pred, opt.osim_dof_columns, rot_mat)

    results_pred[:, -12:-9] = results_pred[:, -12:-9] * weight_kg
    results_pred[:, -6:-3] = results_pred[:, -6:-3] * weight_kg
    return pd.DataFrame(results_pred, columns=opt.osim_dof_columns)


def compute_metrics(pred_df, ik_gt_df, grf_gt_df, weight_kg):
    bw_n = weight_kg * 9.81
    L = min(len(pred_df), len(ik_gt_df), len(grf_gt_df))
    m = {}

    for side in ["r", "l"]:
        for axis in ["vx", "vy", "vz"]:
            col = f"calcn_{side}_force_{axis}"
            p = pred_df[col].values[:L]
            g = grf_gt_df[col].values[:L]
            m[f"{side}_{axis}_mae_bw"] = float(np.mean(np.abs(p - g)) / bw_n * 100.0)
            m[f"{side}_{axis}_corr"] = float(np.corrcoef(p, g)[0, 1]) if (np.std(p) > 1e-6 and np.std(g) > 1e-6) else np.nan

        p_vy = pred_df[f"calcn_{side}_force_vy"].values[:L]
        g_vy = grf_gt_df[f"calcn_{side}_force_vy"].values[:L]
        stance = g_vy > 20.0
        swing = ~stance
        m[f"{side}_vy_stance_mae_bw"] = float(np.mean(np.abs(p_vy[stance] - g_vy[stance])) / bw_n * 100.0) if stance.any() else np.nan
        m[f"{side}_vy_peak_err_bw"] = float(abs(np.max(p_vy) - np.max(g_vy)) / bw_n * 100.0)
        m[f"{side}_vy_swing_leak_bw"] = float(np.mean(np.abs(p_vy[swing])) / bw_n * 100.0) if swing.any() else np.nan

    m["mean_vy_mae_bw"] = 0.5 * (m["r_vy_mae_bw"] + m["l_vy_mae_bw"])
    m["mean_vy_peak_err_bw"] = 0.5 * (m["r_vy_peak_err_bw"] + m["l_vy_peak_err_bw"])
    m["mean_vy_corr"] = np.nanmean([m["r_vy_corr"], m["l_vy_corr"]])
    m["mean_vy_swing_leak_bw"] = np.nanmean([m["r_vy_swing_leak_bw"], m["l_vy_swing_leak_bw"]])

    # Knee RMSE (deg) & physical plausibility (vel > 2000 deg/s, jerk deg/s^3)
    for col in ["knee_angle_r", "knee_angle_l"]:
        p_deg = np.rad2deg(pred_df[col].values[:L])
        g_deg = ik_gt_df[col].values[:L]
        m[f"{col}_rmse_deg"] = float(np.sqrt(np.mean((p_deg - g_deg) ** 2)))
        vel = np.diff(p_deg) * 100.0
        m[f"{col}_vel_viol_pct"] = float(np.mean(np.abs(vel) > 2000.0) * 100.0)
        jerk = np.diff(p_deg, n=3) * (100.0 ** 3)
        m[f"{col}_jerk_rms"] = float(np.sqrt(np.mean(jerk ** 2))) if len(jerk) > 0 else np.nan

    m["mean_knee_rmse_deg"] = 0.5 * (m["knee_angle_r_rmse_deg"] + m["knee_angle_l_rmse_deg"])
    m["mean_vel_viol_pct"] = 0.5 * (m["knee_angle_r_vel_viol_pct"] + m["knee_angle_l_vel_viol_pct"])
    m["mean_jerk_rms"] = 0.5 * (m["knee_angle_r_jerk_rms"] + m["knee_angle_l_jerk_rms"])
    return m


def benchmark_single_window_latency(opt, refinement_model, diffusion_model, n_runs=20):
    """Measure clean warmed single-window (batch=1, 150 frames) GPU latency."""
    D = len(opt.model_states_column_names)
    st = torch.zeros((1, opt.window_len, D), dtype=torch.float32)
    mk = torch.zeros((1, opt.window_len, D), dtype=torch.float32)
    mk[:, :, opt.kinematic_diffusion_col_loc] = 1.0
    for col in ["knee_angle_r", "knee_angle_r_vel", "knee_angle_l", "knee_angle_l_vel"]:
        mk[:, :, opt.model_states_column_names.index(col)] = 0.0
    cond = torch.ones([6])

    # Warmup
    for _ in range(3):
        _ = diffusion_model.diffusion.inpaint_ddim_loop(st.shape, constraint={"mask": mk, "value": st, "cond": cond})
        _ = refinement_model.eval_loop(opt, st, mk, num_of_generation_per_window=1)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    diff_times, ref_times = [], []
    for _ in range(n_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = diffusion_model.diffusion.inpaint_ddim_loop(st.shape, constraint={"mask": mk, "value": st, "cond": cond})
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        diff_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = refinement_model.eval_loop(opt, st, mk, num_of_generation_per_window=1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ref_times.append((time.perf_counter() - t1) * 1000.0)

    return {
        "diff_50ddim_ms_mean": round(float(np.mean(diff_times)), 2),
        "diff_50ddim_ms_std": round(float(np.std(diff_times)), 2),
        "refinement_ms_mean": round(float(np.mean(ref_times)), 2),
        "refinement_ms_std": round(float(np.std(ref_times)), 2),
        "total_ms_mean": round(float(np.mean(diff_times) + np.mean(ref_times)), 2),
    }


def main():
    os.chdir(EXAMPLE_DIR)
    gd = load_gait_dynamics_module()

    opt = gd.parse_opt()
    opt.subject_data_path = EXAMPLE_DIR
    opt.geometry_folder = os.path.join(EXAMPLE_DIR, "Geometry") + "/"
    opt.checkpoint_bl = os.path.join(EXAMPLE_DIR, "GaitDynamicsRefinement.pt")
    opt.checkpoint = os.path.join(EXAMPLE_DIR, "GaitDynamicsDiffusion.pt")
    gd.opt = opt

    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("Loading pretrained Refinement & Diffusion models...")
    refinement_model = gd.BaselineModel(opt, gd.TransformerEncoderArchitecture)
    diffusion_model = gd.MotionModel(opt)

    print("Benchmarking warmed single-window (150 frames) GPU latency (20 runs)...")
    lat = benchmark_single_window_latency(opt, refinement_model, diffusion_model, n_runs=20)
    print("Latency:", lat)

    manifest = pd.read_csv(os.path.join(CLEAN_DIR, "manifest.csv"))
    print(f"Loaded manifest: {len(manifest)} trials across {manifest['subject'].nunique()} subjects")

    # Cache parsed nimble skeletons per subject (only 10 parses instead of 320!)
    skels = {}
    for subj in sorted(manifest["subject"].unique()):
        osim_rel = manifest.loc[manifest["subject"] == subj, "osim_path"].iloc[0]
        osim_abs = os.path.join(CLEAN_DIR, osim_rel)
        skels[subj] = gd.nimble.biomechanics.OpenSimParser.parseOsim(osim_abs, opt.geometry_folder).skeleton

    rows = []
    t_start = time.perf_counter()
    for idx, row in manifest.iterrows():
        subj = row["subject"]
        ik_df, in_deg = read_mot(os.path.join(CLEAN_DIR, row["ik_mocap_path"]))
        grf_df, _ = read_mot(os.path.join(CLEAN_DIR, row["grf_100hz_path"]))

        norm_pose, rot_mat, pos_vec = preprocess_trial_to_model_tensor(
            gd, opt, refinement_model.normalizer, ik_df, in_deg, row["height_m"], 0.0
        )

        for cond_name, mask_knees in [("complete_kinematics", False), ("masked_knees_50ddim", True)]:
            gd.fix_seed()
            pred_df = infer_trial(
                gd, opt, skels[subj], refinement_model, diffusion_model,
                norm_pose, rot_mat, pos_vec, row["height_m"], row["weight_kg"],
                mask_knees=mask_knees, stride=50,
            )
            m = compute_metrics(pred_df, ik_df, grf_df, row["weight_kg"])
            rec = {
                "trial_uid": row["trial_uid"],
                "subject": subj,
                "trial_name": row["trial_name"],
                "task_group": row["task_group"],
                "in_distribution": bool(row["in_distribution"]),
                "length_group": row["length_group"],
                "n_frames": int(row["n_frames"]),
                "condition": cond_name,
            }
            rec.update(m)
            rows.append(rec)

        if (idx + 1) % 20 == 0 or (idx + 1) == len(manifest):
            print(f"  Processed {idx + 1}/{len(manifest)} trials ({time.perf_counter() - t_start:.1f} s)")

    res_df = pd.DataFrame(rows)
    csv_out = os.path.join(OUT_DIR, "step6b_per_trial_metrics.csv")
    res_df.to_csv(csv_out, index=False)

    # Aggregate summary by task_group & condition
    def agg_block(df_sub):
        return {
            "n_trials": int(len(df_sub)),
            "mean_vy_mae_bw_mean": round(float(df_sub["mean_vy_mae_bw"].mean()), 2),
            "mean_vy_mae_bw_std": round(float(df_sub["mean_vy_mae_bw"].std()), 2),
            "mean_vy_peak_err_bw_mean": round(float(df_sub["mean_vy_peak_err_bw"].mean()), 2),
            "mean_vy_peak_err_bw_std": round(float(df_sub["mean_vy_peak_err_bw"].std()), 2),
            "mean_vy_corr_mean": round(float(df_sub["mean_vy_corr"].mean()), 4),
            "mean_vy_swing_leak_bw_mean": round(float(df_sub["mean_vy_swing_leak_bw"].mean()), 2),
            "mean_knee_rmse_deg_mean": round(float(df_sub["mean_knee_rmse_deg"].mean()), 2),
            "mean_knee_rmse_deg_std": round(float(df_sub["mean_knee_rmse_deg"].std()), 2),
            "vel_viol_pct_mean": round(float(df_sub["mean_vel_viol_pct"].mean()), 4),
        }

    summary = {"latency_single_window": lat, "by_task_group": {}, "in_dist_gait_all": {}, "in_dist_by_length": {}}
    order = ["walking", "walkingTS", "drop_jump", "sit_to_stand", "squats"]
    for cond_name in ["complete_kinematics", "masked_knees_50ddim"]:
        sub_c = res_df[res_df["condition"] == cond_name]
        summary["by_task_group"][cond_name] = {
            g: agg_block(sub_c[sub_c["task_group"] == g]) for g in order
        }
        gait_c = sub_c[sub_c["in_distribution"]]
        summary["in_dist_gait_all"][cond_name] = agg_block(gait_c)
        summary["in_dist_by_length"][cond_name] = {
            lg: agg_block(gait_c[gait_c["length_group"] == lg]) for lg in ["full_ge150", "short_lt150"]
        }

    # Also record subject2/walking1 specifically to compare with old Step 6 (proving tail-stub fix!)
    s2w1 = res_df[res_df["trial_uid"] == "subject2__walking1"].set_index("condition").to_dict(orient="index")
    summary["subject2_walking1_fixed_window"] = {
        k: {mk: round(float(v[mk]), 3) for mk in ["mean_vy_mae_bw", "r_vy_peak_err_bw", "l_vy_peak_err_bw", "knee_angle_r_rmse_deg", "knee_angle_l_rmse_deg", "mean_knee_rmse_deg"]}
        for k, v in s2w1.items()
    }

    json_out = os.path.join(OUT_DIR, "step6b_summary.json")
    with open(json_out, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== STEP 6B SUMMARY (ALL 160 TRIALS, 10 SUBJECTS) ===")
    print(json.dumps(summary, indent=2))

    # Plot 2-panel grouped bar chart across all 5 task groups
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(order))
    labels = ["Walking\n(In-Dist, n=30)", "Trunk Sway\n(In-Dist, n=30)", "Drop Jump\n(OOD, n=60)", "Sit-to-Stand\n(OOD, n=20)", "Squats\n(OOD, n=20)"]
    w = 0.36

    # Panel 1: Vertical GRF MAE (% BW)
    c_means = [summary["by_task_group"]["complete_kinematics"][g]["mean_vy_mae_bw_mean"] for g in order]
    c_stds = [summary["by_task_group"]["complete_kinematics"][g]["mean_vy_mae_bw_std"] for g in order]
    m_means = [summary["by_task_group"]["masked_knees_50ddim"][g]["mean_vy_mae_bw_mean"] for g in order]
    m_stds = [summary["by_task_group"]["masked_knees_50ddim"][g]["mean_vy_mae_bw_std"] for g in order]

    axes[0].bar(x - w / 2, c_means, w, yerr=c_stds, capsize=3, color="#2ca02c", alpha=0.85, label="Complete Kin. (Ref. only)")
    axes[0].bar(x + w / 2, m_means, w, yerr=m_stds, capsize=3, color="#d62728", alpha=0.85, label="Masked Knees (50-DDIM)")
    axes[0].axhline(10.2, color="navy", ls="--", lw=1.2, label="Healthy Walking MDC (10.2% BW)")
    axes[0].axhline(4.7, color="purple", ls=":", lw=1.2, label="Post-Stroke MDC (4.7% BW)")
    axes[0].axvline(1.5, color="gray", ls="-.", lw=1.0, alpha=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Mean Vertical GRF MAE (% BW)")
    axes[0].set_title("Vertical GRF Error Across All 5 Task Groups (n=160)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    axes[0].grid(True, axis="y", alpha=0.3)

    # Panel 2: Bilateral Knee Inpainting RMSE (50-DDIM)
    k_means = [summary["by_task_group"]["masked_knees_50ddim"][g]["mean_knee_rmse_deg_mean"] for g in order]
    k_stds = [summary["by_task_group"]["masked_knees_50ddim"][g]["mean_knee_rmse_deg_std"] for g in order]
    colors = ["#1f77b4", "#1f77b4", "#ff7f0e", "#ff7f0e", "#ff7f0e"]
    axes[1].bar(x, k_means, 0.5, yerr=k_stds, capsize=3, color=colors, alpha=0.85)
    axes[1].axhline(5.0, color="red", ls="--", lw=1.3, label="Clinical Limit (5.0°)")
    axes[1].axvline(1.5, color="gray", ls="-.", lw=1.0, alpha=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Bilateral Knee Inpainting RMSE (deg)")
    axes[1].set_title("50-DDIM Knee Inpainting Error: In-Dist Gait vs. OOD Tasks")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig_out = os.path.join(FIGURES_DIR, "step6b_group_comparison.png")
    plt.savefig(fig_out, dpi=150)
    print(f"\nSaved per-trial CSV: {csv_out}")
    print(f"Saved summary JSON:  {json_out}")
    print(f"Saved figure:        {fig_out}")


if __name__ == "__main__":
    main()
