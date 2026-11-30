# Results (run of 30.11.2026)

Every number below is copied from `results/summary.csv`, `results/stats_wilcoxon.csv`,
`results/fatigue_label_check.csv` and `results/preprocess_log.csv`, all produced by the code
in this repository. Per-subject rows: `results/per_subject.csv`.

## Setup of this run

| Item | Value |
|---|---|
| Subjects | **10** (sub-01 … sub-10); see "Deviations" for why not 29 |
| Channels | 54 |
| Epochs after rejection | workload 5 991 (0/1/2-back balanced), fatigue 2 307; 12.2 % rejected |
| Validation | **GroupKFold by subject, 5 folds** (2 test subjects per fold), 2 inner validation subjects for early stopping, same folds for all methods |
| Seeds | **1 seed (0)** for the deep models; LR/SVM are deterministic |
| Training | Adam 1e-3, batch 64, ≤ 40 epochs, patience 8 |
| Hardware | Intel Core i5-12450H, 15.7 GB RAM, NVIDIA RTX 4050 Laptop (6 GB); Windows 11, Python 3.12.10, PyTorch 2.6.0+cu124 |

## Fatigue-label check (manipulation check), 10 subjects, Wilcoxon signed-rank

| Measure | First 3 min / session start | Last 3 min / session end | p |
|---|---|---|---|
| PVT median RT, ms | 315.7 | 326.4 (9 of 10 subjects slower) | 0.020 |
| PVT mean RT, ms | 327.6 | 337.9 (8 of 10) | 0.049 |
| Lapses (RT > 500 ms) per window | 0.83 | 0.90 | 0.92 (n.s.) |
| KSS (1–9), session start vs end | 3.33 | 4.27 (7 of 10) | 0.12 (n.s.) |

On the 21 unique subjects available (archive `archive_21subj_partial/fatigue_label_check_21subj.csv`):
median RT +17.0 ms (20 of 21 slower, p = 1.3e-5), KSS +0.75 (p = 0.024).

## Main comparison: cross-subject, 10 subjects (mean ± SD over subjects; [95 % bootstrap CI])

Chance: workload 33.3 %, fatigue 50 %.

| Method | BA workload, % | BA fatigue, % | Macro-F1 W / F, % | ROC-AUC W / F | Params | Train s/fold | CPU ms / 4-s window |
|---|---|---|---|---|---|---|---|
| LR | **44.0 ± 10.7** [37.9, 50.6] | 55.3 ± 7.6 [51.3, 60.1] | 38.4 / 50.7 | 0.649 / 0.573 | 813 / 271 | 1.3 / 0.2 | 1.9 / 1.8 |
| SVM | 41.4 ± 10.0 [35.9, 47.8] | **57.8 ± 6.6** [54.1, 61.7] | 33.3 / 53.2 | 0.589 / 0.645 | ~1.08 M / 0.39 M (stored SVs) | 3.6 / 0.4 | 3.1 / 2.6 |
| EEGNet-ST (2 nets) | 36.1 ± 3.5 [33.8, 37.9] | 51.6 ± 6.1 [48.0, 55.1] | 30.2 / 49.1 | 0.555 / 0.518 | 2 739 + 2 482 | 15.0 + 7.2 | 3.6 / 3.9 |
| **MT-EEGNet-SN** (1 net) | 39.3 ± 4.1 [36.8, 41.6] | 57.7 ± 6.8 [53.8, 61.7] | 34.0 / 53.9 | 0.588 / 0.612 | 3 253 | 37.7 | 4.2 (both outputs) |

(Train time and latency: LR/SVM include feature extraction for latency; deep models: one
training per fold on the GPU, latency = one forward pass on the CPU.)

## Statistics: MT-EEGNet-SN vs. baselines (Wilcoxon signed-rank, Holm within each task, n = 10)

| Task | Comparison | Mean diff, pp | W | p | p (Holm) | r (rank-biserial) |
|---|---|---|---|---|---|---|
| workload | vs LR (**best baseline**) | −4.66 | 16 | 0.275 | 0.551 | −0.42 |
| workload | vs SVM | −2.12 | 25 | 0.846 | 0.846 | −0.09 |
| workload | vs EEGNet-ST | **+3.26** | 0 | 0.0020 | **0.0059** | 1.00 (10 of 10 subjects better) |
| fatigue | vs LR | +2.36 | 20 | 0.492 | 0.984 | 0.27 |
| fatigue | vs SVM (**best baseline**) | −0.16 | 23 | 0.695 | 0.984 | 0.16 |
| fatigue | vs EEGNet-ST | +6.10 | 9 | 0.064 | 0.193 | 0.67 |

### Honest reading

* **Against its own single-task deep counterpart, the multi-task + SN model is better**: on
  workload in all 10 subjects (+3.3 pp, p_Holm = 0.006); on fatigue +6.1 pp but not significant
  after correction (p_Holm = 0.19). A single network serves both tasks with 3 253 parameters
  instead of 2 × ~2 600.
* **It does not beat the best classical baseline.** Workload: LR on band-power features is
  higher (44.0 vs 39.3 %, n.s.). Fatigue: equal to SVM (57.7 vs 57.8 %). The paper must
  not claim superiority over LR/SVM.
* All methods are only modestly above chance across subjects. That is typical for
  cross-subject passive BCI. The deep models have a much smaller spread between subjects
  (SD 3–4 pp vs 10–11 pp for LR/SVM on workload).
* Confusion matrix (`figures/fig3_confusion.png`): workload errors are mostly between
  0-back and 1-back, and 2-back is the hardest class (30.6 % recall).

## Not done in this run (time / laptop thermal limit)

* **Ablation** (no SN, no fatigue head, λ = 0.25/0.5/2.0): code ready, not run.
  Command: `python -m src.train --seeds 0 --methods "MT-EEGNet (no SN)" "EEGNet-ST-SN (no fatigue head)" "MT-EEGNet-SN lam=0.25" "MT-EEGNet-SN lam=0.5" "MT-EEGNet-SN lam=2.0"`
  then `python -m src.stats && python -m src.make_figures && python -m src.make_excel`.
  On this laptop: ~10–15 min, one process.
* **Seeds 1–4** for the deep models (`--seeds 1 2 3 4`, ~5 min per seed for both models).
* Without the ablation we **cannot say whether the gain over EEGNet-ST comes from SN or from
  the fatigue head**.

## Deviations from the paper draft (update the text; marked [CHECK] there)

1. **Subjects: 10, not 29.** In addition, the local archives of **sub-17, 18, 19, 20, 21,
   22, 23, 24, 27 contain byte-identical EEG** (CRC32 of all 36 `.fdt` files is equal), and
   session S1 of sub-28 equals S1 of sub-25. Their sizes differ from the Zenodo originals, so
   the local copies are damaged, not the published dataset. Only 21 unique subjects were
   available locally; 10 were used because of the time limit. With fresh downloads from Zenodo
   all 29 can be used (set `data.subjects` in the config).
2. **Channels: 54, not 62.** Fp1, Fp2, AF7, AF8 removed (eye blinks: with them the 150 µV
   criterion rejected up to 97 % of epochs in pilot subjects; there is no EOG channel for
   regression/ICA labelling). FT9, FT10, TP10, CP5 removed (labelled F9/F10/P9/P10 in 5 subjects).
   **Features: 270, not 310.**
3. **Validation: GroupKFold (5 folds, by subject), not LOSO**; 2 (not 3) inner validation subjects.
4. **Seeds: 1, not 5**; ≤ 40 epochs / patience 8 (not 100 / 15). No mixed precision; cuDNN
   non-deterministic mode (benchmarked faster).
5. Ratios are used as log10 (θ/α), log10 ((θ+α)/β).
