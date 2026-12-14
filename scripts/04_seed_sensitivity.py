"""Evaluate 5-seed diffusion sampling stability across all 60 unseen gait trials.

Inputs:
    config.yaml, datasets/modified/uhlrich2023_clean/ (60 walking/walkingTS trials), pretrained checkpoints.
Outputs:
    results/metrics/step6c_seed_sensitivity.csv, results/metrics/step6c_seed_sensitivity.json.
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

EXP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EXP_ROOT)
import utils

spec = importlib.util.spec_from_file_location(
    "baseline_cohort", os.path.join(EXP_ROOT, "scripts", "03_baseline_cohort.py")
)
s6b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s6b)

CFG = utils.load_config()
CLEAN_DIR = CFG["paths"]["clean_dataset_dir"]
EXAMPLE_DIR = CFG["paths"]["example_dir"]
OUT_DIR = CFG["paths"]["metrics_dir"]
SEEDS = CFG["track1"]["seed_check_seeds"]


def set_all_seeds(seed: int):
    """Set all random number generator seeds via shared utils."""
    utils.set_all_seeds(seed)


def main():
    """Run 50-step DDIM with masked knees across 5 random seeds (0..4) and report seed variance."""
    os.chdir(EXAMPLE_DIR)
    gd = s6b.load_gait_dynamics_module()

    opt = gd.parse_opt()
    opt.subject_data_path = EXAMPLE_DIR
    opt.geometry_folder = os.path.join(EXAMPLE_DIR, "Geometry") + "/"
    opt.checkpoint_bl = os.path.join(EXAMPLE_DIR, "GaitDynamicsRefinement.pt")
    opt.checkpoint = os.path.join(EXAMPLE_DIR, "GaitDynamicsDiffusion.pt")
    gd.opt = opt

    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    refinement_model = gd.BaselineModel(opt, gd.TransformerEncoderArchitecture)
    diffusion_model = gd.MotionModel(opt)

    manifest = pd.read_csv(os.path.join(CLEAN_DIR, "manifest.csv"))
    gait_df = manifest[manifest["in_distribution"] == True].reset_index(drop=True)
    print(f"Running 5-seed check ({SEEDS}) on {len(gait_df)} in-distribution gait trials (30 walking + 30 walkingTS)...")

    skels = {}
    for subj in sorted(gait_df["subject"].unique()):
        osim_rel = gait_df.loc[gait_df["subject"] == subj, "osim_path"].iloc[0]
        skels[subj] = gd.nimble.biomechanics.OpenSimParser.parseOsim(
            os.path.join(CLEAN_DIR, osim_rel), opt.geometry_folder
        ).skeleton

    rows = []
    t0 = time.perf_counter()
    for idx, row in gait_df.iterrows():
        subj = row["subject"]
        ik_df, in_deg = s6b.read_mot(os.path.join(CLEAN_DIR, row["ik_mocap_path"]))
        grf_df, _ = s6b.read_mot(os.path.join(CLEAN_DIR, row["grf_100hz_path"]))
        norm_pose, rot_mat, pos_vec = s6b.preprocess_trial_to_model_tensor(
            gd, opt, refinement_model.normalizer, ik_df, in_deg, row["height_m"], 0.0
        )

        for seed in SEEDS:
            set_all_seeds(seed)
            pred_df = s6b.infer_trial(
                gd, opt, skels[subj], refinement_model, diffusion_model,
                norm_pose, rot_mat, pos_vec, row["height_m"], row["weight_kg"],
                mask_knees=True, stride=50,
            )
            m = s6b.compute_metrics(pred_df, ik_df, grf_df, row["weight_kg"])
            rows.append({
                "trial_uid": row["trial_uid"],
                "subject": subj,
                "task_group": row["task_group"],
                "seed": seed,
                "mean_knee_rmse_deg": m["mean_knee_rmse_deg"],
                "mean_vy_mae_bw": m["mean_vy_mae_bw"],
                "mean_vy_peak_err_bw": m["mean_vy_peak_err_bw"],
                "mean_vy_corr": m["mean_vy_corr"],
            })

        if (idx + 1) % 15 == 0 or (idx + 1) == len(gait_df):
            print(f"  Processed {idx + 1}/{len(gait_df)} trials x {len(SEEDS)} seeds ({time.perf_counter() - t0:.1f} s)")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "step6c_seed_sensitivity.csv")
    df.to_csv(csv_path, index=False)

    # Per-seed cohort averages
    per_seed = {}
    for seed in SEEDS:
        sub = df[df["seed"] == seed]
        per_seed[f"seed_{seed}"] = {
            "all_gait_knee_rmse_deg": round(float(sub["mean_knee_rmse_deg"].mean()), 3),
            "all_gait_vy_mae_bw": round(float(sub["mean_vy_mae_bw"].mean()), 3),
            "walking_knee_rmse_deg": round(float(sub[sub["task_group"] == "walking"]["mean_knee_rmse_deg"].mean()), 3),
            "walkingTS_knee_rmse_deg": round(float(sub[sub["task_group"] == "walkingTS"]["mean_knee_rmse_deg"].mean()), 3),
        }

    # Standard deviation across seeds
    seed_means_knee = [per_seed[f"seed_{s}"]["all_gait_knee_rmse_deg"] for s in SEEDS]
    seed_means_grf = [per_seed[f"seed_{s}"]["all_gait_vy_mae_bw"] for s in SEEDS]

    # Within-trial seed variability
    within = df.groupby(["trial_uid", "task_group"]).agg(
        knee_sd=("mean_knee_rmse_deg", "std"),
        knee_range=("mean_knee_rmse_deg", lambda x: x.max() - x.min()),
        grf_sd=("mean_vy_mae_bw", "std"),
        grf_range=("mean_vy_mae_bw", lambda x: x.max() - x.min()),
    ).reset_index()

    summary = {
        "n_trials": len(gait_df),
        "seeds": SEEDS,
        "per_seed_cohort_means": per_seed,
        "cohort_mean_across_5_seeds": {
            "knee_rmse_deg_mean": round(float(np.mean(seed_means_knee)), 3),
            "knee_rmse_deg_sd_across_seeds": round(float(np.std(seed_means_knee, ddof=1)), 4),
            "vy_mae_bw_mean": round(float(np.mean(seed_means_grf)), 3),
            "vy_mae_bw_sd_across_seeds": round(float(np.std(seed_means_grf, ddof=1)), 4),
        },
        "within_trial_seed_variability": {
            "mean_knee_sd_deg": round(float(within["knee_sd"].mean()), 3),
            "max_knee_sd_deg": round(float(within["knee_sd"].max()), 3),
            "mean_knee_range_deg": round(float(within["knee_range"].mean()), 3),
            "mean_grf_sd_bw": round(float(within["grf_sd"].mean()), 3),
            "max_grf_sd_bw": round(float(within["grf_sd"].max()), 3),
            "mean_grf_range_bw": round(float(within["grf_range"].mean()), 3),
        },
    }

    json_path = os.path.join(OUT_DIR, "step6c_seed_sensitivity.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== STEP 6C SEED-SENSITIVITY SUMMARY (5 SEEDS x 60 GAIT TRIALS) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

