# TPCDC — Typicality-Based Active Learning on a Budget
KCL Machine Learning Coursework 2

## Overview

Implementation and evaluation of the TPCRP algorithm from
**"Active Learning on a Budget"** (Hacohen et al., 2022) on CIFAR-10,
plus a SCAN-based clustering modification (Task 3).

## Results

| Budget | Method | Accuracy |
|--------|--------|----------|
| B=10 | TPCDC (K-means) | 19.27% |
| B=10 | TPCDC + SCAN | 18.68% |
| B=10 | Random | 17.18% |
| B=50 | TPCDC (K-means) | 23.60% |
| B=50 | TPCDC + SCAN | **24.94%** |
| B=50 | Random | 20.33% |

## Project Structure

```
.
├── generate_plots.py          # Generates all report figures
├── results_summary.txt        # Experiment results summary
├── report.pdf                 # Compiled report (recompile from report/)
├── report/
│   ├── report.tex             # LaTeX source (compile on Overleaf)
│   ├── refs.bib               # Bibliography
│   └── figures/               # All generated figures
└── tpcdc/
    ├── main.py                # Task 1: TPCRP baseline (K-means)
    ├── main_modification.py   # Task 3: TPCRP + SCAN modification
    ├── simclr.py              # SimCLR self-supervised pretraining
    ├── scan.py                # SCAN clustering head
    ├── typiclust.py           # Typicality selection (Algorithm 1)
    ├── classifier.py          # Downstream ResNet-18 classifier
    ├── data.py                # CIFAR-10 loading and augmentation
    ├── requirements.txt       # Python dependencies
    ├── simclr.pth             # Saved SimCLR backbone weights
    ├── scan_head_B10.pth      # Saved SCAN head (B=10)
    ├── scan_head_B50.pth      # Saved SCAN head (B=50)
    ├── logs/                  # Run logs (JSON + text)
    └── data/                  # CIFAR-10 dataset (local)
```

## Usage

```bash
cd tpcdc

# Task 1 — baseline (uses saved simclr.pth)
python main.py --skip-simclr --epochs-cls 200

# Task 3 — SCAN modification
python main_modification.py --skip-simclr --epochs-cls 200

# Regenerate report figures (run from repo root)
cd ..
python generate_plots.py
```

## Dependencies

```bash
pip install -r tpcdc/requirements.txt
```

Tested on Python 3.13, PyTorch with Apple MPS (M-series Mac).
