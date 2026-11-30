# Cross-subject multi-task EEG estimation of mental workload and fatigue (COG-BCI)

One EEGNet model with a shared encoder and two heads estimates, from a 4-s EEG window,

1. **mental workload**: N-back level 0 / 1 / 2 (3 classes);
2. **fatigue (vigilance decrement)**: first vs. last 3 minutes of the Psychomotor Vigilance Task (2 classes),

and is evaluated **across subjects**: test subjects are never seen during training.
The proposed model (**MT-EEGNet-SN**) adds subject-wise normalisation (SN), meaning each
subject's channels are z-scored with statistics of that subject's own unlabeled EEG.

All numbers in `results/` and `figures/` come from the code in this repository and the
runs it logs. Nothing is typed in by hand. Results: see [RESULTS.md](RESULTS.md).

---

## 1. Data: COG-BCI (Hinss et al., 2023, *Scientific Data*)

Zenodo record **7413650** (CC BY 4.0): `sub-01.zip … sub-29.zip` (~1.1 GB each) plus small
files `KSS.txt`, `RSME.txt`, `notebook.mat`, `triggerlist.txt`, `COG-BCI_info.pdf`.

What the dataset actually contains (checked on the files, not taken from the paper):

| Item | Content |
|---|---|
| Subjects / sessions | 29 subjects × 3 sessions (one week apart) |
| EEG | 64-electrode ActiCap, 500 Hz, EEGLAB `.set/.fdt`, one file per task and session |
| Tasks per session | N-back 0/1/2 (3 blocks × ~2 min each), MATB easy/medium/difficult (5 min each), PVT (10 min, 90 trials), Flanker (~10 min), resting state eyes open/closed at session **start** and **end** (1 min each) |
| Events | trial onsets / responses (`triggerlist.txt`): e.g. N-back `6x21/6x22/6x23`, PVT `13` stimulus, `14` response |
| Behaviour | `behavioral/*.mat` per task (N-back, MATB, PVT, Flanker) |
| Questionnaires | **KSS** (Karolinska Sleepiness Scale, 1–9), only **per session**: code 0 = session start, 1 = session end, 2 = after the PVT; code 3 is not a fourth measurement: it equals end − start in all 86 sessions (checked). **RSME** (subjective mental effort) per task and session. One session (sub-14, S3) has no KSS. |
| Notebook | `notebook.mat`: task order per session (pseudo-randomised), interruptions |
| Channel quirks | sub-01…09: 63 channels (no Cz). sub-10…29: 64. Channel 10 is **ECG1**. sub-17/25/26/28/29 carry F9/F10/P9/P10 **instead of** FT9/FT10/TP10/CP5. |

## 2. Labels and why

**Workload:** N-back level (0/1/2-back) of the block an epoch comes from. Epochs are cut
only inside task blocks (spans of trial onsets), all 3 sessions. MATB is not used here
(N-back is the cleaner, block-balanced manipulation; MATB can be added in `config.yaml`).

**Fatigue:** *time-on-task in the PVT*: first 180 s = 0 ("alert"), last 180 s = 1
("fatigued"), middle 4 min discarded.

Why not the KSS? The KSS is a validated fatigue/sleepiness questionnaire and it is in the
data, but it exists only **once at the start and once at the end of each ~1.5-h session**
(plus once after the PVT). It cannot label 4-s epochs inside a task. Using it as an epoch
label would mean "all EEG of a session gets the same score", which is a session/day
identifier rather than a fatigue state. Instead, we use the classical **PVT
vigilance-decrement** paradigm (Dinges & Powell, 1985) and **check that the label is real**
with independent measures:

* PVT reaction time in the last vs. the first 3 min (from the EEG event markers),
* KSS at session end vs. session start (subjective fatigue does rise during a session).

Both checks are computed by `src/preprocess.py` → `results/fatigue_label_check.csv`
(Wilcoxon signed-rank across subjects) and shown in `figures/fig5_fatigue_check.png`.
**Limitation:** time-on-task is confounded with anything else that drifts within 10 min
(electrode impedance, posture). The label is "late vs. early in a monotonous vigilance
task", not a clinical fatigue score.

## 3. Pipeline

| Step | Setting (all in `configs/config.yaml`) |
|---|---|
| Channels | 62 EEG (ECG1, Cz removed) → minus Fp1, Fp2, AF7, AF8 (ocular) → minus FT9, FT10, TP10, CP5 (label differs between subjects) = **54 channels** |
| Filtering (MNE) | notch 50 Hz (FIR), band-pass 1–40 Hz (FIR, zero phase, firwin), average reference |
| Resampling | 128 Hz |
| Epochs | 4 s, non-overlapping (54 × 512 samples) |
| Artifact rejection | epoch dropped if peak-to-peak > 150 µV on any channel |
| Features (LR/SVM) | Welch PSD (2-s window, 50 % overlap): log10 band power θ 4–8, α 8–13, β 13–30 Hz per channel, log10 θ/α and log10 (θ+α)/β per channel → **270 features** |
| LR | L2, C = 1, max_iter = 1000, StandardScaler fitted on the training fold |
| SVM | RBF, C = 1, gamma = "scale", StandardScaler fitted on the training fold |
| EEGNet-ST | two separate EEGNet-8,2 (one per task), channel z-score with statistics of the training subjects |
| **MT-EEGNet-SN** | shared EEGNet-8,2 encoder (F1 = 8, D = 2, F2 = 16, kernel 64, dropout 0.25) + workload head (3) + fatigue head (2); loss = CE_workload(N-back epochs) + λ·CE_fatigue(PVT epochs), λ = 1; each batch = 32 N-back + 32 PVT epochs |
| SN | per subject and channel: mean/std over **all of that subject's epochs, without labels** (training, validation and test subjects alike); no other subject's data involved |
| Training | Adam, lr 1e-3, batch 64, ≤ 40 epochs, early stopping (patience 8) on mean balanced accuracy of 2 validation subjects drawn from the training fold (values in `config.yaml`) |
| Validation | see `cv.scheme`; folds are built by subject, so a subject's epochs are never split between train and test; same folds for all methods and seeds (paired comparison) |
| Ablation | no SN (global normalisation); no fatigue head (single-task with SN); λ ∈ {0.25, 0.5, 2.0} |
| Metrics | balanced accuracy (main), macro-F1, ROC-AUC (one-vs-rest macro for 3 classes), confusion matrix, training time per fold, CPU inference time per 4-s window, number of parameters |
| Statistics | per subject: mean over seeds → mean ± SD over subjects, 95 % percentile bootstrap CI (10 000 resamples of subjects), Wilcoxon signed-rank MT-EEGNet-SN vs. each baseline with Holm correction (per task) |

`n_params` for LR = coefficients + intercepts; for SVM = support vectors × features +
dual coefficients (the size of the stored model); for EEGNet-ST it is the parameter count
of the single-task network that serves that task (two such networks are needed to cover
both tasks); for the multi-task model it is the whole network (both heads).

SN is *transductive in the unsupervised sense*: at deployment it needs a few minutes of
unlabeled EEG of the new user to compute the channel statistics. It never uses labels.

## 4. How to run

```bash
# 1) data: download sub-XX.zip from https://zenodo.org/records/7413650 into one folder
#    (unzipped folders sub-XX/ are also fine; missing/partial files are read from the zip).
#    Put KSS.txt, RSME.txt, notebook.mat, triggerlist.txt into data_meta/.
#    Set data.root in configs/config.yaml to that folder.
# 2) environment (Python 3.12)
python -m venv .venv && .venv\Scripts\activate          # Windows  (Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # GPU build
# 3) everything
bash run_all.sh            # or run the commands inside it one by one
```

Quick check on 3 subjects (≈ 2 min):
```bash
python -m src.preprocess --subjects 1 3 12 --n-jobs 3
python -m src.train --methods LR SVM MT-EEGNet-SN --subjects 1 3 12 --seeds 0 --max-epochs 3 --results results_pilot
```

## 5. Repository layout

```
configs/config.yaml        all settings (paths, preprocessing, CV, seeds, hyper-parameters)
src/preprocess.py          raw .set -> cleaned epochs (cache/), label check (results/fatigue_label_check.csv)
src/features.py            band-power features
src/models.py              EEGNet encoder, single-task and multi-task networks
src/train.py               cross-subject training/evaluation of all methods -> results/runs/*.csv
src/stats.py               per_subject.csv, summary.csv, bootstrap CI, Wilcoxon + Holm
src/make_figures.py        figures/*.png|pdf (+ figures/data/*.csv with the plotted numbers)
src/make_excel.py          results/Research_Experiments.xlsx from excel/Research_Experiments_template.xlsx
data_meta/                 KSS.txt, RSME.txt, notebook.mat, triggerlist.txt (from Zenodo)
results/                   CSV outputs (see RESULTS.md)
figures/                   figures
```

## 6. Reproducibility

* Seeds: `train.seeds` in the config (Python, NumPy, PyTorch; cuDNN deterministic mode).
  The subject→fold assignment and the validation subjects are fixed by `cv.split_seed`.
  GPU training is not bit-exact across different hardware/driver versions.
* LR and SVM are deterministic and are run once (seed 0).
* Versions: `requirements.txt`; hardware and timing: `RESULTS.md`.

## 7. Deviations from the original plan (must also be reflected in the paper)

See RESULTS.md, section "Deviations".

## License / citation

Code: MIT. Data: COG-BCI, CC BY 4.0. Please cite the dataset paper (Hinss, M. F., Jahanpour,
E. S., Brock, A. M., Roy, R. N., 2023, *Scientific Data* 10, 85, "Open multi-session and
multi-task EEG cognitive dataset for passive brain-computer interface applications"; verify the
reference via its DOI before submission), the Zenodo record 7413650, and Lawhern et al. (2018),
*J. Neural Eng.* 15, 056013, for EEGNet.
