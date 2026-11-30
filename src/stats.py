"""Merge run files and compute statistics.

Unit of analysis = test subject. For every (method, task, subject) the metrics are first
averaged over seeds; mean +- SD and a percentile bootstrap 95 % CI (resampling subjects)
are then computed across subjects. Paired comparisons use the Wilcoxon signed-rank test on
the per-subject balanced accuracy, with Holm correction inside each family
(main comparison per task; ablation per task).

Writes
  results/per_subject.csv      all rows (method, task, subject, seed, metrics, fold, ...)
  results/per_fold.csv         metrics averaged over the test subjects of each fold
  results/subject_means.csv    seed-averaged metrics per subject
  results/summary.csv          table for the paper (mean, SD, bootstrap CI, cost)
  results/stats_wilcoxon.csv   MT-EEGNet-SN vs. each baseline (main family)
  results/stats_ablation.csv   MT-EEGNet-SN vs. each ablation variant
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .utils import load_config, repo_path

PROPOSED = "MT-EEGNet-SN"
BASELINES = ["LR", "SVM", "EEGNet-ST"]
ABLATIONS = ["MT-EEGNet (no SN)", "EEGNet-ST-SN (no fatigue head)", "MT-EEGNet-SN lam=0.25",
             "MT-EEGNet-SN lam=0.5", "MT-EEGNet-SN lam=2.0"]
ORDER = BASELINES + [PROPOSED] + ABLATIONS
METRICS = ["balanced_accuracy", "macro_f1", "roc_auc"]
STRICT_COLS = ["method", "task", "subject", "seed", "balanced_accuracy", "macro_f1", "roc_auc",
               "train_time_s", "infer_ms_per_epoch", "n_params"]


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    m = ok.sum()
    adj = np.maximum.accumulate((m - np.arange(m)) * p[ok][idx])
    tmp = np.empty(m)
    tmp[idx] = np.minimum(adj, 1)
    out[ok] = tmp
    return out


def bootstrap_ci(x, n_boot, ci, seed):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    a = (1 - ci) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def paired_test(a: pd.Series, b: pd.Series):
    """Wilcoxon signed-rank (two-sided) on paired per-subject values a - b."""
    d = (a - b).dropna()
    n = len(d)
    if n < 5 or np.allclose(d, 0):
        return dict(n=n, mean_diff_pp=100 * d.mean() if n else np.nan, W=np.nan, p=np.nan, r=np.nan)
    res = wilcoxon(d)
    # matched-pairs rank-biserial correlation: (R+ - R-) / (R+ + R-)
    ranks = pd.Series(np.abs(d.values)).rank().values
    rp, rm = ranks[d.values > 0].sum(), ranks[d.values < 0].sum()
    return dict(n=n, mean_diff_pp=100 * d.mean(), W=float(res.statistic), p=float(res.pvalue),
                r=(rp - rm) / (rp + rm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    cfg = load_config(a.config)
    st = cfg["stats"]
    res = repo_path(a.results)
    runs = sorted((res / "runs").glob("*.csv"))
    if not runs:
        raise SystemExit("no run files in results/runs")
    df = pd.concat([pd.read_csv(p) for p in runs], ignore_index=True)
    df = df.drop_duplicates(["method", "task", "subject", "seed"], keep="last")
    df["_o"] = df.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    df = df.sort_values(["_o", "task", "seed", "subject"], ascending=[True, False, True, True]).drop(columns="_o")
    extra = [c for c in df.columns if c not in STRICT_COLS]
    df[STRICT_COLS + extra].to_csv(res / "per_subject.csv", index=False)

    num = METRICS + ["train_time_s", "infer_ms_per_epoch", "n_params"]
    df.groupby(["method", "task", "seed", "fold"], sort=False)[num].mean().reset_index() \
        .to_csv(res / "per_fold.csv", index=False)
    sm = df.groupby(["method", "task", "subject"], sort=False)[num].mean().reset_index()
    sm.to_csv(res / "subject_means.csv", index=False)

    rows = []
    for (m, t), g in sm.groupby(["method", "task"], sort=False):
        r = dict(method=m, task=t, n_subjects=len(g), n_seeds=df[(df.method == m) & (df.task == t)].seed.nunique())
        for k in METRICS:
            r[f"{k}_mean"] = g[k].mean()
            r[f"{k}_sd"] = g[k].std(ddof=1)
            r[f"{k}_ci_low"], r[f"{k}_ci_high"] = bootstrap_ci(g[k], st["n_boot"], st["ci"], st["boot_seed"])
        # variability caused by the random seed: SD over seeds of the subject-averaged BA
        seed_means = df[(df.method == m) & (df.task == t)].groupby("seed").balanced_accuracy.mean()
        r["balanced_accuracy_sd_over_seeds"] = seed_means.std(ddof=1) if len(seed_means) > 1 else np.nan
        r["train_time_s_per_fold"] = df[(df.method == m) & (df.task == t)].groupby(["seed", "fold"]).train_time_s.first().mean()
        r["infer_ms_per_epoch"] = g.infer_ms_per_epoch.mean()
        r["n_params"] = g.n_params.mean()
        rows.append(r)
    summary = pd.DataFrame(rows)
    summary.to_csv(res / "summary.csv", index=False)

    piv = sm.pivot_table(index="subject", columns=["method", "task"], values="balanced_accuracy")

    def family(others, name):
        out = []
        for task in ("workload", "fatigue"):
            fam = []
            for o in others:
                if (PROPOSED, task) not in piv or (o, task) not in piv:
                    continue
                fam.append(dict(task=task, comparison=f"{PROPOSED} vs {o}",
                                **paired_test(piv[(PROPOSED, task)], piv[(o, task)])))
            if fam:
                ph = holm([f["p"] for f in fam])
                for f, p in zip(fam, ph):
                    f["p_holm"] = p
                out += fam
        pd.DataFrame(out, columns=["task", "comparison", "n", "mean_diff_pp", "W", "p", "r", "p_holm"]) \
            .to_csv(res / name, index=False)
        return pd.DataFrame(out)

    w = family(BASELINES, "stats_wilcoxon.csv")
    ab = family(ABLATIONS, "stats_ablation.csv")
    # best baseline per task (highest mean BA) - the comparison asked for in the protocol
    best = summary[summary.method.isin(BASELINES)].sort_values("balanced_accuracy_mean", ascending=False) \
        .groupby("task").head(1)[["task", "method", "balanced_accuracy_mean"]]
    best.to_csv(res / "best_baseline.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["method", "task", "n_subjects", "n_seeds", "balanced_accuracy_mean", "balanced_accuracy_sd",
            "balanced_accuracy_ci_low", "balanced_accuracy_ci_high", "macro_f1_mean", "roc_auc_mean"]
    print(summary[cols].round(4).to_string(index=False))
    print("\nbest baseline:\n", best.to_string(index=False))
    if len(w):
        print("\nWilcoxon (main):\n", w.round(5).to_string(index=False))
    if len(ab):
        print("\nWilcoxon (ablation):\n", ab.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
