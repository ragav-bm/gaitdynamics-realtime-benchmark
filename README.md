# GaitDynamics Experiments

Minimal, reproducible evaluation suite for **GaitDynamics** (*Tan et al., Nature Biomedical Engineering, 2026*) on the held-out **Uhlrich et al. 2023** (`LabValidation_withoutVideos`) test cohort — with **zero edits** to the upstream `stanfordnmbl/GaitDynamics` repository.

## Structure

```text
experiments/
├── config.yaml                       # Paths, clinical thresholds (MDC/5°), seeds, step grid
├── utils.py                          # Shared .mot I/O, model loader, windowing & metrics
├── scripts/
│   ├── 01_build_dataset.py           # Build clean 160-trial grouped dataset (10 unseen subjects)
│   ├── 02_baseline_single.py         # Initial single-trial baseline (subject2/walking1)
│   ├── 03_baseline_cohort.py         # Full 160-trial 50-DDIM baseline (5 task groups)
│   ├── 04_seed_sensitivity.py        # 5-seed stability check across 60 gait trials
│   ├── 05_track1_solvers.py          # Track 1: DDIM vs. 2nd-order DPM-Solver++(2M) (N=50..1)
│   ├── 06_track1_window_stride.py    # Track 1B: Sliding-window stride sweep (0.15s..1.50s)
│   ├── 06b_plot_track1_summary.py    # Track 1 overall speedup & quality scorecard figure
│   └── 07_track2_robustness.py       # Track 2: Real 2-iPhone OpenCap video & Wearable IMU bias/drift
└── results/
    ├── metrics/                      # *.json, *.csv verified experiment logs
    └── figures/                      # *.png publication figures
```

## Headline Verified Findings (NVIDIA RTX 5070 Ti, 10 Unseen Subjects)
- **Baseline & Seed Stability (`03_`, `04_`):** Across 60 unseen gait trials, 50-DDIM achieves **`4.74 ± 0.13°`** knee RMSE (`< 5.0°` clinical limit) and **`6.80 ± 0.11% BW`** vertical GRF MAE (`< 10.2% BW` Healthy MDC), while OOD non-gait tasks (`drop_jump`, `sit_to_stand`, `squats`) break down sharply (`8.8°–13.9°` knee RMSE).
- **Track 1 Real-Time Speedup (`05_`, `06_`, `06b_`):** Replacing `50-DDIM + Δt=0.15 s` with **`15-step DPM-Solver++(2M) + Δt=0.50 s`** delivers a **`7.6×` continuous speedup** (`485.3 → 63.9 ms` for 5 s walk) and **`32.2 ms`** single-window latency (`< 50 ms` biofeedback) with virtually unchanged GRF accuracy (`6.85% BW`). Force-only biofeedback runs at **`13.5 ms`** (`5-DPM++`, `7.03% BW`). Hard breakdown cliff occurs at **`N ≤ 2`** (`22.4°–29.6°`, `13.1%–19.1% BW`).
- **Track 2 Out-of-Lab Robustness (`07_`):** Real 2-iPhone OpenCap video (`5.71°` input knee error → **`12.35% BW`** vGRF MAE) and synthetic Moderate IMU bias+drift (`5°+3°/s` → **`12.19% BW`**) both break the `10.2% BW` Healthy MDC, whereas well-calibrated Mild IMU (`2°+1°/s` → **`7.17% BW`**) passes — establishing **`~5°` input error** as the out-of-lab breakdown boundary.

## Quick Run (using the project `.venv`)

```bash
PYTHON=../seminar_gaitdiffusion/.venv/bin/python
$PYTHON scripts/01_build_dataset.py
$PYTHON scripts/03_baseline_cohort.py
$PYTHON scripts/04_seed_sensitivity.py
$PYTHON scripts/05_track1_solvers.py
$PYTHON scripts/06_track1_window_stride.py
$PYTHON scripts/06b_plot_track1_summary.py
$PYTHON scripts/07_track2_robustness.py
```

Raw datasets (`datasets/`), `.mot` scratch files, and pretrained `.pt` checkpoints are excluded from git.
