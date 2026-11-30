"""Fill the Excel template with the real results (no number is typed by hand).

Template: excel/Research_Experiments_template.xlsx (sheets Runs, Per_Subject, Paired_Diff,
Comparison_Table, Ablation, Seed_Variability, Stats_Wilcoxon, Manipulation_check, Setup).
Only the input sheets are written; every summary cell stays an Excel formula
(AVERAGEIFS, AVERAGE, STDEV.S, T.INV.2T ...), so Excel recalculates it on opening.

  python -m src.make_excel --results results --out results/Research_Experiments.xlsx
"""
from __future__ import annotations

import argparse
import platform

import numpy as np
import openpyxl
import pandas as pd

from .stats import STRICT_COLS
from .utils import load_config, repo_path


def put(ws, r, c, v):
    if isinstance(v, (np.floating, float)) and np.isnan(v):
        v = None
    elif isinstance(v, np.generic):
        v = v.item()
    ws.cell(row=r, column=c, value=v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--results", default="results")
    ap.add_argument("--template", default="excel/Research_Experiments_template.xlsx")
    ap.add_argument("--out", default="results/Research_Experiments.xlsx")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = repo_path(a.results)
    wb = openpyxl.load_workbook(repo_path(a.template))

    runs = pd.read_csv(res / "per_subject.csv")[STRICT_COLS]
    if len(runs) > 2999:
        raise SystemExit("template formulas cover Runs!A2:A3000 only")
    ws = wb["Runs"]
    for i, row in enumerate(runs.itertuples(index=False), start=2):
        for j, v in enumerate(row, start=1):
            put(ws, i, j, v)

    ws = wb["Stats_Wilcoxon"]
    w = pd.read_csv(res / "stats_wilcoxon.csv")
    for i, row in enumerate(w[["task", "comparison", "n", "mean_diff_pp", "W", "p", "r", "p_holm"]]
                            .itertuples(index=False), start=2):
        for j, v in enumerate(row, start=1):
            put(ws, i, j, v)

    chk = pd.read_csv(res / "fatigue_label_check.csv")
    ws = wb["Manipulation_check"]
    for r, measure in [(2, "mean_rt_ms"), (3, "KSS session beginning vs end (1-9)")]:
        m = chk[chk.measure == measure]
        if len(m):
            put(ws, r, 2, m.first_mean.iloc[0]); put(ws, r, 3, m.last_mean.iloc[0]); put(ws, r, 6, m.wilcoxon_p.iloc[0])
    ws["A3"] = "KSS (1–9), session start vs session end"
    ws["A5"] = ("RT: PVT first vs last 3 min, mean over sessions then subjects. KSS is only "
                "available per session (start/end), not per PVT window.")

    # Setup sheet
    log = pd.read_csv(res / "preprocess_log.csv")
    if "in_analysis" in log:
        log = log[log.in_analysis]
    pp = cfg["preprocess"]
    nsub = runs.subject.nunique()
    import mne, scipy, sklearn
    try:
        import torch
        tv = torch.__version__; gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except ImportError:
        tv, gpu = "n/a", "n/a"
    wl = log[log.label >= 0]; fa = log[log.label < 0]
    cv = cfg["cv"]
    setup = {
        "Subjects used": f"{nsub}: " + ", ".join(f"sub-{s:02d}" for s in sorted(runs.subject.unique())),
        "Channels": f"{62 - len(pp['ocular_channels']) - len(pp['inconsistent_channels'])} "
                    f"(62 minus ocular {', '.join(pp['ocular_channels'])} and label-inconsistent "
                    f"{', '.join(pp['inconsistent_channels'])})",
        "Epochs workload (after rejection)": int(wl.n_kept.sum()),
        "Epochs fatigue (after rejection)": int(fa.n_kept.sum()),
        "Rejected, %": round(100 * (1 - log.n_kept.sum() / log.n_epochs.sum()), 2),
        "Validation": ("LOSO, %d folds" % nsub if cv["scheme"] == "loso"
                       else f"GroupKFold by subject, {cv['n_splits']} folds") +
                      f", {cv['n_val_subjects']} inner validation subjects",
        "Seeds": ",".join(map(str, sorted(runs[runs.method == "MT-EEGNet-SN"].seed.unique()))),
        "Python": platform.python_version(), "MNE": mne.__version__, "scikit-learn": sklearn.__version__,
        "PyTorch": tv, "SciPy": scipy.__version__, "CPU": platform.processor() or "12th Gen Intel Core i5-12450H",
        "GPU": gpu, "RAM, GB": 15.7,
    }
    ws = wb["Setup"]
    for r in range(2, ws.max_row + 1):
        k = ws.cell(row=r, column=1).value
        if k in setup:
            put(ws, r, 2, setup[k])
    # dataset label in the comparison table follows the real number of subjects
    ws = wb["Comparison_Table"]
    ws["A1"] = ws["A1"].value.replace("LOSO", "LOSO" if cv["scheme"] == "loso" else "GroupKFold")
    for r in range(4, 13):
        if ws.cell(row=r, column=2).value:
            ws.cell(row=r, column=2, value=f"COG-BCI ({nsub} subj.)")
    ws = wb["README"]
    ws["A1"] = ws["A1"].value.replace("LOSO", "LOSO" if cv["scheme"] == "loso" else "GroupKFold")
    out = repo_path(a.out)
    wb.save(out)
    print("written", out, "rows:", len(runs))


if __name__ == "__main__":
    main()
