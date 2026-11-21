# GaitDynamics Experiments

Standalone evaluation scripts for analyzing **GaitDynamics** (*Tan et al., Nature Biomedical Engineering, 2026*) on the held-out **Uhlrich et al. 2023** (`LabValidation_withoutVideos`) test cohort — without modifying the upstream `stanfordnmbl/GaitDynamics` repository.

## Scripts
- `build_clean_dataset.py` — Builds a standardized, intact 160-trial grouped dataset (`walking`, `walkingTS`, `drop_jump`, `sit_to_stand`, `squats`) across all 10 unseen subjects (`subject2`–`subject11`), with force-plate verified subject masses, 100 Hz aligned ground-truth GRFs, and paired 2-camera OpenCap smartphone IK.
- `step6_uhlrich_baseline.py` — Initial 50-step DDIM + Refinement baseline verification on `subject2/walking1` against measured floor force plates.
- `step6b_full_cohort_baseline.py` — Full-cohort 50-step baseline across all 160 trials (10 subjects, 5 task groups) with end-aligned full 150-frame windowing and `mask = 0` padding for `< 150`-frame trials.
- `step6c_seed_sensitivity.py` — 5-seed (`0–4`) diffusion noise sensitivity check across all 60 in-distribution gait trials (`walking` + `walkingTS`).

## Outputs
Summary metrics (`*.json`, `*.csv`) and verification figures (`*.png`) are stored under `outputs/`. Raw datasets (`test_data/`, `benchmark_dataset/`) and pretrained checkpoints (`*.pt`) are intentionally excluded from this repository.
