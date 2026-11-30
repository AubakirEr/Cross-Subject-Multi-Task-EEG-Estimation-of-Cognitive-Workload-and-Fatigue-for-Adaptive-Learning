#!/usr/bin/env bash
# Full pipeline. Run from the repository root with the virtual environment active.
set -euo pipefail
python -m src.preprocess --n-jobs 4                       # raw .set -> cache/sub-XX.npz
python -m src.train --methods LR SVM --n-jobs 6           # feature baselines (CPU)
python -m src.train --methods MT-EEGNet-SN EEGNet-ST      # main deep models (GPU), seeds from config
python -m src.train --methods "MT-EEGNet (no SN)" "EEGNet-ST-SN (no fatigue head)" \
    "MT-EEGNet-SN lam=0.25" "MT-EEGNet-SN lam=0.5" "MT-EEGNet-SN lam=2.0"   # ablation
python -m src.stats                                       # summary, bootstrap CI, Wilcoxon + Holm
python -m src.make_figures                                # figures/*.png|pdf
python -m src.make_excel                                  # results/Research_Experiments.xlsx
