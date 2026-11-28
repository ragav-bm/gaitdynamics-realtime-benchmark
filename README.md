# GaitDynamics Experiments

Evaluation codebase for **GaitDynamics** (*Tan et al., Nature Biomedical Engineering, 2026*) on the **Uhlrich et al. 2023** (`LabValidation_withoutVideos`) validation dataset.

- **Original GaitDynamics Repository:** https://github.com/stanfordnmbl/GaitDynamics

## Codebase Structure

```text
experiments/
├── config.yaml                       # Paths, clinical thresholds, seeds, and step grid
├── utils.py                          # Shared .mot I/O, model loader, windowing, and metrics
├── scripts/
│   ├── 01_build_dataset.py           # Build clean 160-trial grouped dataset (10 subjects)
│   ├── 02_baseline_single.py         # Single-trial baseline verification (subject2/walking1)
│   ├── 03_baseline_cohort.py         # Full 160-trial 50-DDIM baseline evaluation
│   ├── 04_seed_sensitivity.py        # 5-seed stability check across 60 gait trials
│   ├── 05_track1_solvers.py          # Track 1A: DDIM vs. DPM-Solver++(2M) step sweep (N=50..1)
│   ├── 06_track1_window_stride.py    # Track 1B: Sliding-window stride sweep (0.15s..1.50s)
│   ├── 06b_plot_track1_summary.py    # Track 1 summary figure generator
│   └── 07_track2_robustness.py       # Track 2: 2-iPhone OpenCap video & wearable IMU drift
└── results/
    ├── metrics/                      # Generated *.json and *.csv evaluation outputs
    └── figures/                      # Generated *.png figures
```

## Usage

Run the scripts from the `experiments/` directory using the project virtual environment:

```bash
PYTHON=../seminar_gaitdiffusion/.venv/bin/python
$PYTHON scripts/01_build_dataset.py
$PYTHON scripts/02_baseline_single.py
$PYTHON scripts/03_baseline_cohort.py
$PYTHON scripts/04_seed_sensitivity.py
$PYTHON scripts/05_track1_solvers.py
$PYTHON scripts/06_track1_window_stride.py
$PYTHON scripts/06b_plot_track1_summary.py
$PYTHON scripts/07_track2_robustness.py
```
