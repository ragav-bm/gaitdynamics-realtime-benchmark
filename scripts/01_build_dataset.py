"""
Part A: Build standardized, intact, grouped benchmark dataset from Uhlrich et al. 2023.
- Preserves ALL 160 dynamic trials across all 10 subjects (never cuts frames, never pre-masks columns).
- Groups trials into 5 task categories: walking, walkingTS (in-distribution gait) and
  drop_jump, sit_to_stand, squats (out-of-distribution non-gait).
- Uses Step 5 force-plate verified weights (consts.py for 9 subjects; validated 75.7 kg for subject9).
- Resamples 2,000 Hz ForceData onto exact 100 Hz Mocap IK timestamps with standardized calcn_r/l columns.
- Links paired 2-camera OpenCap smartphone IK (OpenPose_highAccuracy/2-cameras/IK/) where available.
- Does NOT touch test_data/ or seminar_gaitdiffusion/.
"""
import glob
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import yaml

WORKSPACE = "/home/robolab-1/workspaces/gaitDynamics"
REPO_DIR = os.path.join(WORKSPACE, "seminar_gaitdiffusion")
SRC_DIR = os.path.join(WORKSPACE, "datasets", "original", "uhlrich2023")
OUT_DIR = os.path.join(WORKSPACE, "datasets", "modified", "uhlrich2023_clean")

sys.path.insert(0, REPO_DIR)
from consts import OSIM_DOF_ALL, WEIGHT_KG_OVERWRITE


def classify_trial(trial_name: str):
    if trial_name.startswith("walkingTS"):
        return "walkingTS", True
    if trial_name.startswith("walking"):
        return "walking", True
    if trial_name.startswith("DJ"):
        return "drop_jump", False
    if trial_name.startswith("STS"):
        return "sit_to_stand", False
    if trial_name.startswith("squats"):
        return "squats", False
    return "other", False


def read_mot(path: str):
    with open(path, "r", errors="replace") as f:
        for idx, line in enumerate(f, 1):
            if "endheader" in line:
                end_line = idx
                break
    df = pd.read_csv(path, sep="\t", skiprows=end_line)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df


def write_grf_100hz_mot(df_out: pd.DataFrame, dst_path: str):
    n_rows, n_cols = df_out.shape
    header = (
        f"GroundReactionForces_100Hz\n"
        f"version=1\n"
        f"nRows={n_rows}\n"
        f"nColumns={n_cols}\n"
        f"inDegrees=no\n\n"
        f"endheader\n"
    )
    with open(dst_path, "w") as f:
        f.write(header)
        df_out.to_csv(f, sep="\t", index=False, float_format="%.6f")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    models_dir = os.path.join(OUT_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    manifest_rows = []
    subjects = [f"subject{i}" for i in range(2, 12)]

    for subj in subjects:
        sdir = os.path.join(SRC_DIR, subj)
        with open(os.path.join(sdir, "sessionMetadata.yaml"), "r") as f:
            meta = yaml.safe_load(f)

        height_m = float(meta["height_m"])
        yaml_mass_kg = float(meta["mass_kg"])
        sex = str(meta.get("sex", ""))

        # Step 5 verified weight rule: consts.py force-plate mass for 9 subjects, validated YAML 75.7 kg for subject9
        const_key = f"uhlrich_dset_{subj}"
        if const_key in WEIGHT_KG_OVERWRITE:
            weight_kg = float(WEIGHT_KG_OVERWRITE[const_key])
            weight_source = "force_plate_consts"
        else:
            weight_kg = yaml_mass_kg
            weight_source = "yaml_validated_bilateral"

        # Copy scaled .osim model per subject
        src_osim = os.path.join(
            sdir, "OpenSimData", "Mocap", "Model",
            "LaiArnoldModified2017_poly_withArms_weldHand_scaled.osim",
        )
        dst_osim = os.path.join(models_dir, f"{subj}_scaled.osim")
        if not os.path.exists(dst_osim):
            shutil.copy2(src_osim, dst_osim)

        ik_dir = os.path.join(sdir, "OpenSimData", "Mocap", "IK")
        force_dir = os.path.join(sdir, "ForceData")
        opencap_dir = os.path.join(
            sdir, "OpenSimData", "Video", "OpenPose_highAccuracy", "2-cameras", "IK"
        )

        for ik_path in sorted(glob.glob(os.path.join(ik_dir, "*.mot"))):
            trial_name = os.path.basename(ik_path).replace(".mot", "")
            task_group, in_dist = classify_trial(trial_name)

            ik_df = read_mot(ik_path)
            n_frames = len(ik_df)
            t_ik = ik_df["time"].values.astype(float)
            duration_s = float(t_ik[-1] - t_ik[0])
            sr_hz = int(round((n_frames - 1) / duration_s)) if duration_s > 0 else 0
            length_group = "full_ge150" if n_frames >= 150 else "short_lt150"

            # Verify all 23 lower-limb DoFs present and NaN-free
            missing_23 = [c for c in OSIM_DOF_ALL[:23] if c not in ik_df.columns]
            has_nan = bool(ik_df[OSIM_DOF_ALL[:23]].isna().any().any()) if not missing_23 else True

            trial_out_dir = os.path.join(OUT_DIR, task_group, f"{subj}__{trial_name}")
            os.makedirs(trial_out_dir, exist_ok=True)

            # 1. Copy intact, unmasked Mocap IK
            dst_ik = os.path.join(trial_out_dir, "ik_mocap.mot")
            shutil.copy2(ik_path, dst_ik)

            # 2. Resample 2,000 Hz ForceData -> exact 100 Hz IK timestamps
            src_grf = os.path.join(force_dir, f"{trial_name}_forces.mot")
            dst_grf = os.path.join(trial_out_dir, "grf_gt_100hz.mot")
            has_grf = os.path.exists(src_grf)
            r_peak_bw = np.nan
            l_peak_bw = np.nan
            if has_grf:
                grf_raw = read_mot(src_grf)
                t_grf = grf_raw["time"].values.astype(float)
                out_cols = {"time": t_ik}
                col_map = [
                    ("R_ground_force_vx", "calcn_r_force_vx"),
                    ("R_ground_force_vy", "calcn_r_force_vy"),
                    ("R_ground_force_vz", "calcn_r_force_vz"),
                    ("R_ground_force_px", "calcn_r_force_px"),
                    ("R_ground_force_py", "calcn_r_force_py"),
                    ("R_ground_force_pz", "calcn_r_force_pz"),
                    ("L_ground_force_vx", "calcn_l_force_vx"),
                    ("L_ground_force_vy", "calcn_l_force_vy"),
                    ("L_ground_force_vz", "calcn_l_force_vz"),
                    ("L_ground_force_px", "calcn_l_force_px"),
                    ("L_ground_force_py", "calcn_l_force_py"),
                    ("L_ground_force_pz", "calcn_l_force_pz"),
                ]
                for src_c, dst_c in col_map:
                    if src_c in grf_raw.columns:
                        out_cols[dst_c] = np.interp(t_ik, t_grf, grf_raw[src_c].values.astype(float))
                    else:
                        out_cols[dst_c] = np.zeros_like(t_ik)
                grf_100_df = pd.DataFrame(out_cols)
                write_grf_100hz_mot(grf_100_df, dst_grf)
                bw_n = weight_kg * 9.81
                r_peak_bw = round(float(grf_100_df["calcn_r_force_vy"].max() / bw_n * 100.0), 2)
                l_peak_bw = round(float(grf_100_df["calcn_l_force_vy"].max() / bw_n * 100.0), 2)

            # 3. Copy paired 2-camera OpenCap smartphone IK if available
            src_oc = os.path.join(opencap_dir, f"{trial_name}.mot")
            dst_oc = os.path.join(trial_out_dir, "ik_opencap_2cam.mot")
            has_oc = os.path.exists(src_oc)
            if has_oc:
                shutil.copy2(src_oc, dst_oc)

            manifest_rows.append({
                "trial_uid": f"{subj}__{trial_name}",
                "subject": subj,
                "sex": sex,
                "trial_name": trial_name,
                "task_group": task_group,
                "in_distribution": in_dist,
                "height_m": height_m,
                "weight_kg": weight_kg,
                "yaml_mass_kg": yaml_mass_kg,
                "weight_source": weight_source,
                "treadmill_speed_ms": 0.0,
                "n_frames": n_frames,
                "sampling_rate_hz": sr_hz,
                "duration_s": round(duration_s, 3),
                "length_group": length_group,
                "has_nan": has_nan,
                "has_grf": has_grf,
                "r_peak_vgrf_pct_bw": r_peak_bw,
                "l_peak_vgrf_pct_bw": l_peak_bw,
                "has_opencap_2cam": has_oc,
                "osim_path": os.path.relpath(dst_osim, OUT_DIR),
                "ik_mocap_path": os.path.relpath(dst_ik, OUT_DIR),
                "grf_100hz_path": os.path.relpath(dst_grf, OUT_DIR) if has_grf else "",
                "ik_opencap_2cam_path": os.path.relpath(dst_oc, OUT_DIR) if has_oc else "",
            })

    manifest_df = pd.DataFrame(manifest_rows)
    csv_path = os.path.join(OUT_DIR, "manifest.csv")
    json_path = os.path.join(OUT_DIR, "manifest.json")
    manifest_df.to_csv(csv_path, index=False)
    manifest_df.to_json(json_path, orient="records", indent=2)

    print(f"Built clean dataset at: {OUT_DIR}")
    print(f"Total trials: {len(manifest_df)} | Subjects: {manifest_df['subject'].nunique()}")
    print(f"All have GRF: {manifest_df['has_grf'].all()} | All have OpenCap 2-cam IK: {manifest_df['has_opencap_2cam'].all()} | Any NaN: {manifest_df['has_nan'].any()}")
    print("\nBreakdown by task_group and length_group:")
    print(manifest_df.groupby(["in_distribution", "task_group", "length_group"]).size())


if __name__ == "__main__":
    main()
