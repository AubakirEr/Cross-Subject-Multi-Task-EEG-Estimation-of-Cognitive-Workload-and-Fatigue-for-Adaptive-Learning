"""Preprocessing of COG-BCI EEG: raw .set files -> cleaned 4-s epochs cached as .npz.

Steps (per recording, MNE):
  1. drop ECG1 and Cz -> 62 EEG channels (fixed order); drop the 4 blink-dominated
     prefrontal channels Fp1, Fp2, AF7, AF8 and the 4 channels whose labels differ between
     subjects (FT9, FT10, TP10, CP5) -> 54 channels (see README, "Deviations"),
  2. notch 50 Hz, band-pass 1-40 Hz (FIR, zero phase), average reference,
  3. resample to 128 Hz,
  4. cut non-overlapping 4-s epochs,
  5. reject epochs whose peak-to-peak amplitude exceeds 150 uV on any channel.

Labels
  workload : N-back condition (0-back = 0, 1-back = 1, 2-back = 2), epochs cut inside the
             task blocks (spans of trial onsets), all three sessions.
  fatigue  : PVT time-on-task. First 180 s of the PVT = 0 ("alert"), last 180 s = 1
             ("fatigued"); the middle part is discarded. Reaction times (stimulus 13 ->
             response 14) for the same windows are saved to check that performance
             really degrades (see README, section "Fatigue labels").

Usage
  python -m src.preprocess --config configs/config.yaml               # all subjects
  python -m src.preprocess --config configs/config.yaml --subjects 1 2 3 --n-jobs 3
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from .utils import load_config, repo_path

mne.set_log_level("ERROR")

# 62 channels shared by all subjects (order of the .set files, without ECG1 and Cz)
CHANNELS = ['Fp1', 'Fz', 'F3', 'F7', 'FT9', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1', 'Pz',
            'P3', 'P7', 'O1', 'Oz', 'O2', 'P4', 'P8', 'TP10', 'CP6', 'CP2', 'FCz', 'C4',
            'T8', 'FT10', 'FC6', 'FC2', 'F4', 'F8', 'Fp2', 'AF7', 'AF3', 'AFz', 'F1', 'F5',
            'FT7', 'FC3', 'C1', 'C5', 'TP7', 'CP3', 'P1', 'P5', 'PO7', 'PO3', 'POz', 'PO4',
            'PO8', 'P6', 'P2', 'CPz', 'CP4', 'TP8', 'C6', 'C2', 'FC4', 'FT8', 'F6', 'AF8',
            'AF4', 'F2']
NBACK_TRIAL_CODES = {"0": ("6021", "6022", "6023"),   # 0-back normal / hit / conflict onset
                     "1": ("6121", "6122", "6123"),
                     "2": ("6221", "6222", "6223")}


# ----------------------------------------------------------------------------- file access
class RecordingLocator:
    """Finds sub-XX/ses-SY/eeg/<name>.set on disk; falls back to the subject's zip archive.

    A file on disk is trusted only if its size equals the size stored in the zip (this
    catches partially extracted archives). Files taken from a zip are extracted into a
    temporary folder that is deleted after the subject is processed.
    """

    def __init__(self, cfg: dict, subject: int):
        self.sub = f"sub-{subject:02d}"
        root = repo_path(cfg["data"]["root"])
        self.disk_roots = [root / self.sub, root / self.sub / self.sub]
        zip_dirs = [root] + [repo_path(d) for d in cfg["data"].get("extra_zip_dirs", [])]
        self.zip_path = next((d / f"{self.sub}.zip" for d in zip_dirs
                              if (d / f"{self.sub}.zip").exists()), None)
        self._zip = zipfile.ZipFile(self.zip_path) if self.zip_path else None
        self._names = {i.filename: i.file_size for i in self._zip.infolist()} if self._zip else {}
        self.tmp = Path(tempfile.mkdtemp(prefix=f"cogbci_{self.sub}_"))

    def _zip_member(self, ses: int, name: str, ext: str):
        for k in self._names:
            if k.endswith(f"{self.sub}/ses-S{ses}/eeg/{name}{ext}"):
                return k
        return None

    def get(self, ses: int, name: str) -> tuple[Path | None, str]:
        ok_on_disk = None
        for r in self.disk_roots:
            p = r / f"ses-S{ses}" / "eeg" / f"{name}.set"
            if p.exists() and p.with_suffix(".fdt").exists():
                ok_on_disk = p
                break
        if ok_on_disk is not None:
            if not self._zip:
                return ok_on_disk, "disk"
            sizes_ok = all(
                (m := self._zip_member(ses, name, ext)) is None
                or (ok_on_disk.with_suffix(ext).stat().st_size == self._names[m])
                for ext in (".set", ".fdt"))
            if sizes_ok:
                return ok_on_disk, "disk"
        if self._zip:
            members = [self._zip_member(ses, name, ext) for ext in (".set", ".fdt")]
            if all(members):
                out = self.tmp / f"ses-S{ses}"
                out.mkdir(exist_ok=True)
                for m in members:
                    with self._zip.open(m) as src, open(out / Path(m).name, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=16 << 20)
                return out / f"{name}.set", "zip"
        return None, "missing"

    def close(self):
        if self._zip:
            self._zip.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


# ----------------------------------------------------------------------------- signal processing
def used_channels(pp: dict) -> list[str]:
    drop = set(pp.get("ocular_channels", [])) | set(pp.get("inconsistent_channels", []))
    return [c for c in CHANNELS if c not in drop]


def load_clean(path: Path, pp: dict) -> mne.io.BaseRaw:
    import warnings
    with warnings.catch_warnings():
        # 'boundary' event at sample 0.5 and the ECG montage warning are harmless here
        warnings.simplefilter("ignore", RuntimeWarning)
        raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="error")
    missing = [c for c in used_channels(pp) if c not in raw.ch_names]
    if missing:
        raise RuntimeError(f"{path}: channels missing {missing}")
    raw.pick(used_channels(pp))             # drops ECG1 / Cz (+ ocular), fixes channel order
    raw.notch_filter(pp["notch"], method="fir", phase="zero", verbose="error")
    raw.filter(pp["l_freq"], pp["h_freq"], method="fir", phase="zero",
               fir_design="firwin", verbose="error")
    raw.set_eeg_reference(pp["reference"], projection=False, verbose="error")
    raw.resample(pp["sfreq"], verbose="error")
    return raw


def annotations(raw) -> list[tuple[str, float]]:
    return [(str(d).strip(), float(o)) for d, o in
            zip(raw.annotations.description, raw.annotations.onset)]


def cut_epochs(data_uv: np.ndarray, sfreq: float, t0: float, t1: float, ep_len: float):
    """Non-overlapping epochs of ep_len seconds inside [t0, t1]. Returns (n, ch, samples)."""
    n_s = int(round(ep_len * sfreq))
    starts = np.arange(int(round(t0 * sfreq)), int(round(t1 * sfreq)) - n_s + 1, n_s)
    starts = starts[(starts >= 0) & (starts + n_s <= data_uv.shape[1])]
    if len(starts) == 0:
        return np.empty((0, data_uv.shape[0], n_s), np.float32), starts
    return np.stack([data_uv[:, s:s + n_s] for s in starts]).astype(np.float32), starts / sfreq


def reject(X: np.ndarray, thr_uv: float):
    keep = (X.max(axis=2) - X.min(axis=2)).max(axis=1) <= thr_uv
    return keep


def nback_spans(ann, codes, gap_s, trial_len_s):
    onsets = np.sort([o for d, o in ann if d in codes])
    if len(onsets) == 0:
        return []
    breaks = np.where(np.diff(onsets) > gap_s)[0]
    starts = np.r_[onsets[0], onsets[breaks + 1]]
    ends = np.r_[onsets[breaks], onsets[-1]] + trial_len_s
    return list(zip(starts, ends))


def pvt_info(ann):
    """Task span and per-trial reaction times (s) from PVT events."""
    stim = [o for d, o in ann if d == "13"]
    resp = [o for d, o in ann if d == "14"]
    trial = [o for d, o in ann if d == "11"]
    end = [o for d, o in ann if d == "15"]
    t0 = min(trial + stim) if (trial or stim) else None
    t1 = max(end) if end else (max(resp) if resp else None)
    rts = []
    resp = np.sort(resp)
    for s in np.sort(stim):
        nxt = resp[resp > s]
        if len(nxt):
            rts.append((s, nxt[0] - s))
    return t0, t1, rts


# ----------------------------------------------------------------------------- per subject
def process_subject(cfg: dict, subject: int, overwrite: bool = False) -> str:
    pp = cfg["preprocess"]
    cache = repo_path(cfg["data"]["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / f"sub-{subject:02d}.npz"
    if out.exists() and not overwrite:
        return f"sub-{subject:02d}: cached"
    loc = RecordingLocator(cfg, subject)
    log, rt_rows = [], []
    Xw, yw, sw, Xf, yf, sf = [], [], [], [], [], []
    try:
        for ses in cfg["data"]["sessions"]:
            # ---------------- workload: N-back
            for name, label in pp["workload"]["files"].items():
                path, src = loc.get(ses, name)
                row = dict(subject=subject, session=ses, file=name, source=src,
                           label=label, n_epochs=0, n_kept=0)
                if path is None:
                    log.append(row)
                    continue
                raw = load_clean(path, pp)
                data = raw.get_data() * 1e6          # volts -> microvolts
                spans = nback_spans(annotations(raw), NBACK_TRIAL_CODES[str(label)],
                                    pp["workload"]["block_gap_s"],
                                    pp["workload"]["trial_len_s"])
                for (a, b) in spans:
                    X, _ = cut_epochs(data, raw.info["sfreq"], a, b, pp["epoch_len_s"])
                    keep = reject(X, pp["reject_ptp_uv"])
                    row["n_epochs"] += len(X)
                    row["n_kept"] += int(keep.sum())
                    Xw.append(X[keep]); yw += [label] * int(keep.sum())
                    sw += [ses] * int(keep.sum())
                row["n_blocks"] = len(spans)
                log.append(row)
                if src == "zip":
                    path.unlink(); path.with_suffix(".fdt").unlink()
            # ---------------- fatigue: PVT time-on-task
            name = pp["fatigue"]["file"]
            path, src = loc.get(ses, name)
            row = dict(subject=subject, session=ses, file=name, source=src, label=-1,
                       n_epochs=0, n_kept=0)
            if path is None:
                log.append(row)
                continue
            raw = load_clean(path, pp)
            data = raw.get_data() * 1e6
            t0, t1, rts = pvt_info(annotations(raw))
            w = pp["fatigue"]["window_s"]
            row["task_duration_s"] = (t1 - t0) if t0 is not None else np.nan
            if t0 is None or t1 - t0 < 2 * w:
                row["note"] = "PVT shorter than 2 windows - skipped"
                log.append(row)
                continue
            for label, (a, b) in enumerate([(t0, t0 + w), (t1 - w, t1)]):
                X, _ = cut_epochs(data, raw.info["sfreq"], a, b, pp["epoch_len_s"])
                keep = reject(X, pp["reject_ptp_uv"])
                row["n_epochs"] += len(X); row["n_kept"] += int(keep.sum())
                Xf.append(X[keep]); yf += [label] * int(keep.sum()); sf += [ses] * int(keep.sum())
                r = np.array([rt for (s, rt) in rts if a <= s < b])
                rt_rows.append(dict(subject=subject, session=ses, window=["first", "last"][label],
                                    n_trials=len(r), mean_rt_ms=1000 * r.mean() if len(r) else np.nan,
                                    median_rt_ms=1000 * np.median(r) if len(r) else np.nan,
                                    lapses_500ms=int((r > 0.5).sum())))
            log.append(row)
            if src == "zip":
                path.unlink(); path.with_suffix(".fdt").unlink()
    finally:
        loc.close()

    chans = used_channels(pp)
    cat = lambda L, shape: np.concatenate(L) if L else np.empty(shape, np.float32)
    n_s = int(pp["epoch_len_s"] * pp["sfreq"])
    np.savez(out,
             Xw=cat(Xw, (0, len(chans), n_s)), yw=np.array(yw, np.int64), sw=np.array(sw, np.int64),
             Xf=cat(Xf, (0, len(chans), n_s)), yf=np.array(yf, np.int64), sf=np.array(sf, np.int64),
             ch_names=np.array(chans), sfreq=pp["sfreq"])
    pd.DataFrame(log).to_csv(cache / f"sub-{subject:02d}_log.csv", index=False)
    pd.DataFrame(rt_rows).to_csv(cache / f"sub-{subject:02d}_pvt_rt.csv", index=False)
    return (f"sub-{subject:02d}: workload {len(yw)} epochs {np.bincount(yw, minlength=3).tolist()}, "
            f"fatigue {len(yf)} epochs {np.bincount(yf, minlength=2).tolist()}")


def collect_logs(cfg: dict):
    """Merge per-subject logs into results/ and test the fatigue labels behaviourally."""
    from scipy.stats import wilcoxon
    cache = repo_path(cfg["data"]["cache_dir"])
    res = repo_path("results"); res.mkdir(exist_ok=True)
    logs = [pd.read_csv(p) for p in sorted(cache.glob("sub-*_log.csv"))]
    rts = [pd.read_csv(p) for p in sorted(cache.glob("sub-*_pvt_rt.csv")) if p.stat().st_size > 5]
    if logs:
        lg = pd.concat(logs)
        lg["in_analysis"] = lg.subject.isin(cfg["data"]["subjects"])
        for s, bad in cfg["data"].get("exclude_sessions", {}).items():
            lg.loc[(lg.subject == s) & lg.session.isin(bad), "in_analysis"] = False
        lg.to_csv(res / "preprocess_log.csv", index=False)
    if not rts:
        return
    rt = pd.concat(rts)
    # analysis set only: configured subjects, without sessions flagged as duplicates
    rt = rt[rt.subject.isin(cfg["data"]["subjects"])]
    for s, bad in cfg["data"].get("exclude_sessions", {}).items():
        rt = rt[~((rt.subject == s) & rt.session.isin(bad))]
    rt.to_csv(res / "pvt_reaction_times.csv", index=False)
    per_sub = rt.pivot_table(index="subject", columns="window",
                             values=["mean_rt_ms", "median_rt_ms", "lapses_500ms"], aggfunc="mean")
    lines = []
    for v in ["mean_rt_ms", "median_rt_ms", "lapses_500ms"]:
        a, b = per_sub[(v, "first")], per_sub[(v, "last")]
        ok = a.notna() & b.notna()
        p = wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 else np.nan
        lines.append(dict(measure=v, n_subjects=int(ok.sum()), first_mean=a[ok].mean(),
                          last_mean=b[ok].mean(), diff_mean=(b - a)[ok].mean(),
                          n_subjects_increase=int(((b - a)[ok] > 0).sum()), wilcoxon_p=p))
    # KSS: sleepiness at the beginning vs. the end of each session (session-level only)
    kss_path = repo_path(cfg["data"]["meta_dir"]) / "KSS.txt"
    if kss_path.exists():
        k = pd.read_csv(kss_path)
        k = k[k.sbj.isin(rt.subject.unique())]
        kp = k.pivot_table(index="sbj", columns="condition", values="score", aggfunc="mean")
        a, b = kp[0], kp[1]
        lines.append(dict(measure="KSS session beginning vs end (1-9)", n_subjects=len(kp),
                          first_mean=a.mean(), last_mean=b.mean(), diff_mean=(b - a).mean(),
                          n_subjects_increase=int(((b - a) > 0).sum()),
                          wilcoxon_p=wilcoxon(a, b).pvalue if len(kp) >= 5 else np.nan))
    pd.DataFrame(lines).to_csv(res / "fatigue_label_check.csv", index=False)
    print(pd.DataFrame(lines).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--subjects", type=int, nargs="*")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    subs = a.subjects or cfg["data"]["subjects"]
    if a.n_jobs > 1:
        from joblib import Parallel, delayed
        msgs = Parallel(n_jobs=a.n_jobs)(delayed(process_subject)(cfg, s, a.overwrite) for s in subs)
        for m in msgs:
            print(m, flush=True)
    else:
        for s in subs:
            print(process_subject(cfg, s, a.overwrite), flush=True)
    collect_logs(cfg)


if __name__ == "__main__":
    main()
