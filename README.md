# GaitDynamics Experiments

Minimal, reproducible evaluation suite for **GaitDynamics** (*Tan et al., Nature Biomedical Engineering, 2026*) on the held-out **Uhlrich et al. 2023** (`LabValidation_withoutVideos`) test cohort — with **zero edits** to the upstream `stanfordnmbl/GaitDynamics` repository.

## Structure

```text
experiments/
├── config.yaml                  # Paths, clinical thresholds (MDC/5°), seeds, step grid
├── utils.py                     # Shared .mot I/O, model loader, windowing & metrics
├── scripts/
│   ├── 01_build_dataset.py      # Build clean 160-trial grouped dataset (10 unseen subjects)
│   ├── 02_baseline_single.py    # Initial single-trial baseline (subject2/walking1)
│   ├── 03_baseline_cohort.py    # Full 160-trial 50-DDIM baseline (5 task groups)
│   └── 04_seed_sensitivity.py   # 5-seed stability check across 60 gait trials
└── results/
    ├── metrics/                 # *.json, *.csv experiment logs
    └── figures/                 # *.png plots
```

## Quick Run (using the project `.venv`)

```bash
PYTHON=../seminar_gaitdiffusion/.venv/bin/python
$PYTHON scripts/01_build_dataset.py
$PYTHON scripts/03_baseline_cohort.py
$PYTHON scripts/04_seed_sensitivity.py
```

Raw datasets (`test_data/`, `benchmark_dataset/`), `.mot` scratch files, and pretrained `.pt` checkpoints are excluded from git.
