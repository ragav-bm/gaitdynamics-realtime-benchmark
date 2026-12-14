# GaitDynamics — Real-Time Sampling & Out-of-Lab Sensor Benchmark

**GaitDynamics** (*Tan et al., Nature Biomedical Engineering, 2026*) is a two-stage generative Transformer (diffusion inpainting + force refinement) that estimates ground reaction forces (GRFs) from joint kinematics without floor force plates. However, two deployment gaps remain open: **high inference latency** when joints are missing (50 DDIM steps × 10× sliding-window overlap) and **lab-only validation** (untested on smartphone video or drifting wearable IMUs).

Completed as a **2.5 ECTS seminar project** (*Machine Learning in Movement Analysis*, FAU Erlangen-Nürnberg), I presented the paper, benchmarked both gaps on 10 unseen subjects (160 trials, Iphone video record, *Uhlrich et al., 2023*), and wrote a IEEE format report.


- **Full Report:** [`docs/GaitDynamics_Report.pdf`](docs/GaitDynamics_Report.pdf)
- **Presentation Slides:** [`docs/GaitDynamics_Presentation.pdf`](docs/GaitDynamics_Presentation.pdf)
- **Upstream Model:** https://github.com/stanfordnmbl/GaitDynamics
- **Grades (German scale):** **2.3** (Report & Code) · **2.3** (Presentation)

<p align="center">
  <img src="docs/gait_grf_demo.gif" alt="100 Hz walking kinematics and synchronized ground reaction forces" width="540">
  <br>
  <em>100 Hz walking kinematics and synchronized GaitDynamics-predicted GRFs.</em>
</p>

## Key Results

Evaluated on an NVIDIA RTX 5070 Ti across 160 unseen trials (60 gait + 100 non-gait) from *Uhlrich et al. (2023)*:

### 1. Real-Time Speedup (Track 1 — Partial/Masked Kinematics)
<p align="center">
  <img src="results/figures/step7_track1_overall_summary.png" alt="Track 1 end-to-end 7.6x speedup and quality retention" width="760">
  <br>
  <em>Replacing 50-step DDIM + 0.15 s stride with 15-step DPM-Solver++(2M) + 0.50 s stride achieves a 7.6× end-to-end speedup (485.3 ms → 63.9 ms for a 5.0 s walk; 32.2 ms / window) with +0.07% BW GRF shift and 0% velocity violations.</em>
</p>

### 2. Out-of-Lab Sensor Breakdown (Track 2 — Complete Kinematics, Stage 2)
<p align="center">
  <img src="results/figures/step8_track2_robustness.png" alt="Track 2 robustness on real 2-iPhone video and simulated IMU drift" width="760">
  <br>
  <em>Both real 2-iPhone OpenCap video (5.71° R-knee error → 12.35% BW) and moderate IMU drift (5° + 3°/s → 12.19% BW) exceed the 10.2% BW healthy walking MDC, identifying a ~5° input error ceiling for the pretrained model.</em>
</p>

## Repository Structure

```text
.
├── docs/
│   ├── GaitDynamics_Report.pdf       # Full 6-page IEEE seminar report
│   ├── GaitDynamics_Presentation.pdf # 26-slide seminar presentation
│   └── gait_grf_demo.gif             # 100 Hz walking + GRF animation
├── config.yaml                       # Relative paths, thresholds, seeds, and step grid
├── requirements.txt                  # Python dependencies
├── utils.py                          # Shared .mot I/O, model loader, windowing, and metrics
├── scripts/
│   ├── 01_build_dataset.py           # Build 160-trial grouped dataset (10 subjects)
│   ├── 02_baseline_single.py         # Single-trial sanity check (subject2/walking1)
│   ├── 03_baseline_cohort.py         # Full 160-trial baseline (gait + OOD non-gait)
│   ├── 04_seed_sensitivity.py        # 5-seed stability check (60 gait trials)
│   ├── 05_track1_solvers.py          # Track 1A: DDIM vs. DPM-Solver++(2M) step sweep
│   ├── 06_track1_window_stride.py    # Track 1B: Sliding-window stride sweep
│   ├── 06b_plot_track1_summary.py    # Track 1 summary figure
│   └── 07_track2_robustness.py       # Track 2: 2-iPhone OpenCap & IMU drift tests
└── results/
    ├── metrics/                      # Generated *.json and *.csv outputs
    └── figures/                      # Generated *.png plots
```

## Setup & Usage

```bash
pip install -r requirements.txt

# Point to your local GaitDynamics repo & Uhlrich et al. (2023) dataset (or edit config.yaml)
export GAITDYNAMICS_REPO=/path/to/GaitDynamics
export UHLRICH_RAW_DIR=/path/to/LabValidation_withoutVideos
export UHLRICH_CLEAN_DIR=/path/to/uhlrich2023_clean

python scripts/01_build_dataset.py
python scripts/02_baseline_single.py
python scripts/03_baseline_cohort.py
python scripts/04_seed_sensitivity.py
python scripts/05_track1_solvers.py
python scripts/06_track1_window_stride.py
python scripts/06b_plot_track1_summary.py   # runs offline from saved metrics JSONs
python scripts/07_track2_robustness.py
```
