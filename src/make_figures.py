"""Figures for the paper (PNG 300 dpi + PDF). Every figure that shows results is drawn from
results/*.csv, and the exact numbers plotted are saved next to it in figures/data/.

  fig1_architecture   MT-EEGNet-SN block diagram (no data)
  fig2_comparison     balanced accuracy per method, both tasks (mean, 95 % bootstrap CI, subjects)
  fig3_confusion      row-normalised confusion matrices of MT-EEGNet-SN (seed 0, all folds)
  fig4_ablation       ablation variants vs. the full model
  fig5_fatigue_check  PVT reaction time and KSS: first vs. last window (label validity)

  python -m src.make_figures --results results --out figures
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from .stats import ABLATIONS, BASELINES, PROPOSED
from .train import safe
from .utils import load_config, repo_path

ACCENT = "#257de0"      # proposed method
NEUTRAL = "#9c9c9c"     # baselines / variants
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
CHANCE = {"workload": 1 / 3, "fatigue": 1 / 2}
TASK_TITLE = {"workload": "Workload (0/1/2-back, 3 classes)", "fatigue": "Fatigue (PVT start vs end, 2 classes)"}


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def short(m):
    return (m.replace("MT-EEGNet-SN lam=", "λ=").replace("EEGNet-ST-SN (no fatigue head)", "no fatigue head\n(ST-SN)")
             .replace("MT-EEGNet (no SN)", "no SN"))


# ----------------------------------------------------------------------------- fig 1
def fig_architecture(out, n_ch, n_t):
    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.set_xlim(-1.5, 100); ax.set_ylim(0, 40); ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec=INK2, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=INK,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))

    box(0, 15, 11, 10, f"EEG epoch\n{n_ch} ch × {n_t}\n(4 s, 128 Hz)")
    box(14, 15, 11, 10, "Subject-wise\nz-score (SN)\nunlabeled data", fc="#cce3fd")
    arrow(11.4, 20, 13.6, 20)
    enc_x = 28
    ax.add_patch(FancyBboxPatch((enc_x - 1, 8), 45, 24, boxstyle="round,pad=0.3,rounding_size=1.5",
                                fc="#f5f5f5", ec=INK2, lw=0.8, ls="--"))
    ax.text(enc_x + 21.5, 33.5, "Shared EEGNet-8,2 encoder", ha="center", fontsize=7.5, color=INK, fontweight="bold")
    box(enc_x, 15, 9.5, 10, "Temporal conv\n8 × (1×64)\nBN")
    box(enc_x + 11.5, 15, 9.5, 10, f"Depthwise\nspatial conv\nD=2 ({n_ch}×1)\nBN·ELU·Pool4")
    box(enc_x + 23, 15, 9.5, 10, "Separable\nconv 16\n(1×16)\nBN·ELU·Pool8")
    box(enc_x + 34.5, 15, 8.5, 10, f"Flatten\n{16 * (n_t // 32)}-d")
    arrow(25.4, 20, enc_x - 0.4, 20)
    for i in range(3):
        arrow(enc_x + 9.5 + 11.5 * i + 0.3, 20, enc_x + 11.5 * (i + 1) - 0.3, 20)
    box(78, 24, 20, 8, "Workload head\nlinear → 3 (0/1/2-back)", fc="#cce3fd")
    box(78, 8, 20, 8, "Fatigue head\nlinear → 2 (start/end PVT)", fc="#cce3fd")
    arrow(enc_x + 43.3, 21, 77.6, 28); arrow(enc_x + 43.3, 19, 77.6, 12)
    ax.text(50, 2.5, "L = CE(workload head, N-back epochs) + λ · CE(fatigue head, PVT epochs)",
            ha="center", fontsize=7.5, color=INK)
    save(fig, out, "fig1_architecture")


# ----------------------------------------------------------------------------- fig 2 / 4
def bars(ax, methods, sm, summ, task, highlight):
    xs = np.arange(len(methods))
    for x, m in zip(xs, methods):
        g = sm[(sm.method == m) & (sm.task == task)].balanced_accuracy * 100
        s = summ[(summ.method == m) & (summ.task == task)]
        if s.empty:
            continue
        mean = s.balanced_accuracy_mean.iloc[0] * 100
        lo, hi = s.balanced_accuracy_ci_low.iloc[0] * 100, s.balanced_accuracy_ci_high.iloc[0] * 100
        c = ACCENT if m == highlight else NEUTRAL
        ax.bar(x, mean, width=0.62, color=c, zorder=2)
        jit = np.random.default_rng(0).uniform(-0.18, 0.18, len(g))
        ax.scatter(x + jit, g, s=8, color="white", edgecolor=INK2, lw=0.5, zorder=3)
        ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], color=INK, lw=1, capsize=3, zorder=4)
        ax.text(x, 2, f"{mean:.1f}", ha="center", va="bottom", fontsize=7.5, color="white",
                fontweight="bold", zorder=5)
    ax.axhline(CHANCE[task] * 100, color=INK2, lw=0.8, ls=":", zorder=1)
    ax.text(-0.36, CHANCE[task] * 100 + 0.8, "chance", ha="right", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xlim(-0.75, len(methods) - 0.5)
    ax.set_xticks(xs, [short(m) for m in methods], fontsize=7)
    ax.set_ylabel("Balanced accuracy, %")
    ax.set_title(TASK_TITLE[task], fontsize=8, color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)


def fig_comparison(out, sm, summ, methods, name):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, task in zip(axs, ("workload", "fatigue")):
        ms = [m for m in methods if ((summ.method == m) & (summ.task == task)).any()]
        bars(ax, ms, sm, summ, task, PROPOSED)
    fig.text(0.5, -0.03, "Bars: mean over test subjects (seed-averaged); whiskers: 95 % bootstrap CI; "
             "dots: individual subjects.", ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, out, name)


# ----------------------------------------------------------------------------- fig 3
def fig_confusion(out, res):
    labels = {"workload": ["0-back", "1-back", "2-back"], "fatigue": ["start", "end"]}
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.7), gridspec_kw=dict(width_ratios=[3, 2.3]))
    data = {}
    for ax, task in zip(axs, ("workload", "fatigue")):
        p = res / f"confusion_{safe(PROPOSED)}_{task}.csv"
        if not p.exists():
            ax.axis("off"); continue
        cm = pd.read_csv(p, index_col=0).values.astype(float)
        cmn = cm / cm.sum(1, keepdims=True) * 100
        data[task] = pd.DataFrame(cmn, index=labels[task], columns=labels[task])
        ax.imshow(cmn, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "b", ["#ffffff", "#84b9f3", "#1757ac"]), vmin=0, vmax=100)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cmn[i, j]:.1f}%\n(n={int(cm[i, j])})", ha="center", va="center",
                        fontsize=6.5, color="white" if cmn[i, j] > 60 else INK)
        ax.set_xticks(range(len(labels[task])), labels[task]); ax.set_yticks(range(len(labels[task])), labels[task])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(TASK_TITLE[task].split(" (")[0], fontsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(f"{PROPOSED}, seed 0, pooled over all test folds (row-normalised)", fontsize=7, color=INK2, y=0.02)
    fig.tight_layout()
    save(fig, out, "fig3_confusion")
    for t, d in data.items():
        d.to_csv(out / "data" / f"fig3_confusion_{t}.csv")


# ----------------------------------------------------------------------------- fig 5
def fig_fatigue_check(out, res, cfg):
    p = res / "pvt_reaction_times.csv"
    if not p.exists():
        return
    rt = pd.read_csv(p).groupby(["subject", "window"]).median_rt_ms.mean().unstack()[["first", "last"]]
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.5))
    for ax, d, ylab, title in [(axs[0], rt, "Median RT, ms", "PVT reaction time")]:
        for _, r in d.iterrows():
            ax.plot([0, 1], r.values, color=NEUTRAL, lw=0.7, marker="o", ms=3, mfc="white")
        ax.plot([0, 1], d.mean().values, color=ACCENT, lw=2, marker="o", ms=5)
        ax.set_xticks([0, 1], ["first 3 min", "last 3 min"]); ax.set_ylabel(ylab); ax.set_title(title, fontsize=8)
    rt.to_csv(out / "data" / "fig5_pvt_rt.csv")
    kp = repo_path(cfg["data"]["meta_dir"]) / "KSS.txt"
    if kp.exists():
        k = pd.read_csv(kp)
        k = k[k.sbj.isin(rt.index)].pivot_table(index="sbj", columns="condition", values="score")[[0, 1]]
        ax = axs[1]
        for _, r in k.iterrows():
            ax.plot([0, 1], r.values + np.random.default_rng(int(_)).uniform(-0.08, 0.08, 2),
                    color=NEUTRAL, lw=0.7, marker="o", ms=3, mfc="white")
        ax.plot([0, 1], k.mean().values, color=ACCENT, lw=2, marker="o", ms=5)
        ax.set_xticks([0, 1], ["session start", "session end"]); ax.set_ylabel("KSS (1 = alert … 9 = sleepy)")
        ax.set_title("Karolinska Sleepiness Scale", fontsize=8)
        k.columns = ["session_start", "session_end"]; k.to_csv(out / "data" / "fig5_kss.csv")
    fig.text(0.5, -0.04, "Grey: individual subjects (mean of 3 sessions); blue: group mean.",
             ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, out, "fig5_fatigue_check")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res, out = repo_path(a.results), repo_path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    n_ch = 62 - len(cfg["preprocess"].get("ocular_channels", [])) - len(cfg["preprocess"].get("inconsistent_channels", []))
    n_t = int(cfg["preprocess"]["epoch_len_s"] * cfg["preprocess"]["sfreq"])
    fig_architecture(out, n_ch, n_t)
    if (res / "summary.csv").exists():
        sm = pd.read_csv(res / "subject_means.csv")
        summ = pd.read_csv(res / "summary.csv")
        main_m = BASELINES + [PROPOSED]
        fig_comparison(out, sm, summ, main_m, "fig2_comparison")
        if summ.method.isin(ABLATIONS).any():
            fig_comparison(out, sm, summ, [PROPOSED] + ABLATIONS, "fig4_ablation")
        summ[summ.method.isin(main_m)].to_csv(out / "data" / "fig2_comparison.csv", index=False)
        summ[summ.method.isin([PROPOSED] + ABLATIONS)].to_csv(out / "data" / "fig4_ablation.csv", index=False)
        fig_confusion(out, res)
    fig_fatigue_check(out, res, cfg)
    print("figures written to", out)


if __name__ == "__main__":
    main()
