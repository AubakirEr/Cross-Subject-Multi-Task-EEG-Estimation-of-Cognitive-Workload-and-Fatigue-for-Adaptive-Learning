"""Cross-subject training and evaluation of all methods.

Validation: test subjects are never seen in training (LOSO by default, or GroupKFold by
subject). Inside each training fold, `n_val_subjects` subjects are held out for early
stopping. Scalers / global normalisation statistics are fitted on the training subjects
only. Subject-wise normalisation (SN) z-scores every channel of a subject with the mean
and std of *that subject's own unlabeled epochs* (N-back + PVT), so it uses no labels and
no information from other subjects.

Each (method, seed) writes results/runs/<method>__seed<k>.csv with one row per test
subject and task; finished folds are skipped on restart.

Examples
  python -m src.train --methods LR SVM --seeds 0
  python -m src.train --methods EEGNet-ST MT-EEGNet-SN --seeds 0 1 2 3 4
  python -m src.train --methods MT-EEGNet-SN --seeds 0 --subjects 1 3 12 --max-epochs 5   # smoke test
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .features import extract
from .utils import (confusion, load_config, make_folds, metrics, pick_val_subjects, repo_path,
                    set_seed)

DEEP = {
    # name: (architecture, normalisation, lambda)
    "EEGNet-ST": ("st_both", "global", None),
    "MT-EEGNet-SN": ("mt", "subject", 1.0),
    "MT-EEGNet (no SN)": ("mt", "global", 1.0),
    "EEGNet-ST-SN (no fatigue head)": ("st_workload", "subject", None),
    "MT-EEGNet-SN lam=0.25": ("mt", "subject", 0.25),
    "MT-EEGNet-SN lam=0.5": ("mt", "subject", 0.5),
    "MT-EEGNet-SN lam=2.0": ("mt", "subject", 2.0),
}
FEATURE_BASED = ("LR", "SVM")
N_CLASSES = {"workload": 3, "fatigue": 2}


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.=-]+", "_", name).strip("_")


# ----------------------------------------------------------------------------- data
class Data:
    """All cached epochs in memory. Global index arrays per task."""

    def __init__(self, cfg, subjects):
        cache = repo_path(cfg["data"]["cache_dir"])
        Xw, yw, gw, Xf, yf, gf = [], [], [], [], [], []
        self.subjects = []
        for s in subjects:
            p = cache / f"sub-{s:02d}.npz"
            if not p.exists():
                print(f"[warn] {p.name} missing - subject {s} skipped", flush=True)
                continue
            d = dict(np.load(p))
            bad = cfg["data"].get("exclude_sessions", {}).get(s, [])
            if bad:   # drop sessions known to be duplicates of another subject's recording
                kw, kf = ~np.isin(d["sw"], bad), ~np.isin(d["sf"], bad)
                d["Xw"], d["yw"], d["sw"] = d["Xw"][kw], d["yw"][kw], d["sw"][kw]
                d["Xf"], d["yf"], d["sf"] = d["Xf"][kf], d["yf"][kf], d["sf"][kf]
            if len(d["yw"]) == 0 or len(d["yf"]) == 0:
                print(f"[warn] subject {s} has no workload or fatigue epochs - skipped", flush=True)
                continue
            self.subjects.append(s)
            Xw.append(d["Xw"]); yw.append(d["yw"]); gw.append(np.full(len(d["yw"]), s))
            Xf.append(d["Xf"]); yf.append(d["yf"]); gf.append(np.full(len(d["yf"]), s))
            self.ch_names = d["ch_names"].tolist()
            self.sfreq = float(d["sfreq"])
        self.X = {"workload": np.concatenate(Xw), "fatigue": np.concatenate(Xf)}
        self.y = {"workload": np.concatenate(yw), "fatigue": np.concatenate(yf)}
        self.g = {"workload": np.concatenate(gw), "fatigue": np.concatenate(gf)}
        self.n_ch, self.n_t = self.X["workload"].shape[1:]
        self._feat = None

    def idx(self, task, subjects):
        return np.where(np.isin(self.g[task], subjects))[0]

    def features(self, cfg):
        if self._feat is None:
            self._feat = {t: extract(self.X[t], self.sfreq, cfg["features"]) for t in self.X}
        return self._feat


# ----------------------------------------------------------------------------- feature baselines
def run_feature_baseline(method, data, cfg, folds, out_csv, conf_dir, n_jobs):
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    F = data.features(cfg)
    done = set(pd.read_csv(out_csv).subject) if out_csv.exists() else set()

    def make():
        if method == "LR":
            c = cfg["baselines"]["lr"]
            return make_pipeline(StandardScaler(), LogisticRegression(C=c["C"], max_iter=c["max_iter"]))
        c = cfg["baselines"]["svm"]
        return make_pipeline(StandardScaler(), SVC(C=c["C"], gamma=c["gamma"],
                                                   decision_function_shape="ovr"))

    def one_fold(fi, test):
        rows, confs = [], {}
        train = [s for s in data.subjects if s not in test]
        for task in ("workload", "fatigue"):
            tr, te = data.idx(task, train), data.idx(task, test)
            clf = make()
            t0 = time.perf_counter()
            clf.fit(F[task][tr], data.y[task][tr])
            t_train = time.perf_counter() - t0
            sc = clf.decision_function(F[task][te])
            if sc.ndim == 1:
                sc = np.stack([-sc, sc], 1)
            # CPU latency for one 4-s epoch: feature extraction + scaling + prediction
            x1 = data.X[task][te[:1]]
            ts = []
            for r in range(25):
                t0 = time.perf_counter()
                clf.decision_function(extract(x1, data.sfreq, cfg["features"]))
                ts.append(time.perf_counter() - t0)
            infer = 1000 * float(np.median(ts[5:]))
            est = clf[-1]
            n_par = (est.coef_.size + est.intercept_.size) if method == "LR" else \
                (est.support_vectors_.size + est.dual_coef_.size + est.intercept_.size)
            nc = N_CLASSES[task]
            confs[task] = confusion(data.y[task][te], sc, nc)
            for s in test:
                m = data.g[task][te] == s
                rows.append(dict(method=method, task=task, subject=s, seed=0, fold=fi,
                                 **metrics(data.y[task][te][m], sc[m], nc),
                                 train_time_s=t_train, infer_ms_per_epoch=infer,
                                 n_params=int(n_par), n_test_epochs=int(m.sum())))
        return rows, confs

    todo = [(fi, t) for fi, t in enumerate(folds) if not set(t) <= done]
    print(f"{method}: {len(todo)} folds to run", flush=True)
    res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(one_fold)(fi, t) for fi, t in todo)
    rows = [r for rr, _ in res for r in rr]
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        for task in ("workload", "fatigue"):
            cm = sum(c[task] for _, c in res)
            p = conf_dir / f"confusion_{safe(method)}_{task}.csv"
            if p.exists():
                cm = cm + pd.read_csv(p, index_col=0).values
            pd.DataFrame(cm).to_csv(p)


# ----------------------------------------------------------------------------- deep models
class DeepRunner:
    def __init__(self, data: Data, cfg: dict, device: str):
        import torch
        self.torch = torch
        self.cfg, self.data, self.dev = cfg, data, device
        # every subject's epochs once on the device, fp16 to save memory (values in uV)
        self.Xd = {t: torch.from_numpy(data.X[t]).to(device, torch.float16) for t in data.X}
        self.yd = {t: torch.from_numpy(data.y[t]).to(device) for t in data.y}
        sid = {s: i for i, s in enumerate(data.subjects)}
        self.sidx = {t: torch.from_numpy(np.vectorize(sid.get)(data.g[t])).to(device) for t in data.g}
        # subject-wise statistics from unlabeled epochs of both tasks (no labels used)
        mu, sd = [], []
        for s in data.subjects:
            Xs = np.concatenate([data.X[t][data.g[t] == s] for t in data.X]).astype(np.float64)
            mu.append(Xs.mean(axis=(0, 2))); sd.append(Xs.std(axis=(0, 2)))
        self.mu_subj = torch.tensor(np.array(mu), dtype=torch.float32, device=device)[..., None]
        self.sd_subj = torch.tensor(np.array(sd), dtype=torch.float32, device=device)[..., None]
        self._subj_stats = (np.array(mu), np.array(sd), {t: data.g[t] for t in data.g})

    def global_stats(self, train_subjects):
        """Channel mean/std pooled over the training subjects (epochs of both tasks)."""
        d = self.data
        n, s1, s2 = 0, 0.0, 0.0
        for t in d.X:
            for s in train_subjects:
                Xs = d.X[t][d.g[t] == s].astype(np.float64)
                n += Xs.shape[0] * Xs.shape[2]
                s1 = s1 + Xs.sum(axis=(0, 2)); s2 = s2 + (Xs ** 2).sum(axis=(0, 2))
        mu = s1 / n; sd = np.sqrt(s2 / n - mu ** 2)
        T = lambda a: self.torch.tensor(a, dtype=self.torch.float32, device=self.dev)[None, :, None]
        return T(mu), T(sd)

    def batch(self, task, idx, norm):
        x = self.Xd[task][idx].float()
        if norm == "subject":
            si = self.sidx[task][idx]
            x = (x - self.mu_subj[si]) / self.sd_subj[si]
        else:
            x = (x - norm[0]) / norm[1]
        return x.unsqueeze(1)

    @staticmethod
    def _logits(model, x, task, arch):
        out = model(x)
        if arch == "mt":
            return out[0] if task == "workload" else out[1]
        return out

    def predict(self, model, task, idx, norm, arch, bs=512):
        torch = self.torch
        model.eval()
        outs = []
        with torch.no_grad(), torch.autocast("cuda", enabled=self.dev == "cuda" and self.cfg["train"]["amp"]):
            for i in range(0, len(idx), bs):
                b = torch.from_numpy(idx[i:i + bs]).to(self.dev)
                outs.append(torch.softmax(self._logits(model, self.batch(task, b, norm), task, arch).float(), 1))
        return torch.cat(outs).cpu().numpy() if outs else np.zeros((0, N_CLASSES[task]))

    def fit(self, arch, tasks, norm, lam, train_subj, val_subj, seed, max_epochs):
        """arch: 'mt' (both tasks, shared encoder) or 'st' (single task tasks[0])."""
        torch = self.torch
        from .models import EEGNet, MultiTaskEEGNet
        tc = self.cfg["train"]
        set_seed(seed)
        d = self.data
        if arch == "mt":
            model = MultiTaskEEGNet(d.n_ch, d.n_t, **tc["eegnet"])
        else:
            model = EEGNet(d.n_ch, d.n_t, N_CLASSES[tasks[0]], **tc["eegnet"])
        model.to(self.dev)
        opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
        scaler = torch.amp.GradScaler("cuda", enabled=self.dev == "cuda" and tc["amp"])
        ce = torch.nn.CrossEntropyLoss()
        rng = np.random.RandomState(seed)
        tr = {t: d.idx(t, train_subj) for t in tasks}
        va = {t: d.idx(t, val_subj) for t in tasks}
        bs = tc["batch_size"]
        main = tasks[0]
        per = bs // len(tasks)                      # MT: 32 workload + 32 fatigue
        steps = int(np.ceil(len(tr[main]) / per))
        best, best_state, wait, n_ep = -np.inf, None, 0, 0
        t_start = time.perf_counter()
        for ep in range(max_epochs):
            model.train()
            perm = {t: rng.permutation(tr[t]) for t in tasks}
            # auxiliary task stream is cycled so that every step has `per` epochs of it
            if len(tasks) == 2:
                aux = tasks[1]
                reps = int(np.ceil(steps * per / len(tr[aux])))
                perm[aux] = np.concatenate([rng.permutation(tr[aux]) for _ in range(reps)])
            for k in range(steps):
                xs, ys, n_main = [], [], None
                for t in tasks:
                    b = perm[t][k * per:(k + 1) * per]
                    bt = torch.from_numpy(b).to(self.dev)
                    xs.append(self.batch(t, bt, norm)); ys.append(self.yd[t][bt])
                if len(ys[0]) < 2:
                    continue
                n_main = len(ys[0])
                with torch.autocast("cuda", enabled=self.dev == "cuda" and tc["amp"]):
                    out = model(torch.cat(xs))
                    if arch == "mt":
                        loss = ce(out[0][:n_main].float(), ys[0]) + lam * ce(out[1][n_main:].float(), ys[1])
                    else:
                        loss = ce(out.float(), ys[0])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
            # early stopping on held-out training subjects: mean balanced accuracy over tasks
            from sklearn.metrics import balanced_accuracy_score
            score = np.mean([balanced_accuracy_score(d.y[t][va[t]],
                                                     self.predict(model, t, va[t], norm, arch).argmax(1))
                             for t in tasks])
            n_ep = ep + 1
            if score > best + 1e-6:
                best, wait = score, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= tc["patience"]:
                    break
        model.load_state_dict(best_state)
        return model, time.perf_counter() - t_start, n_ep, best

    def cpu_latency_ms(self, model):
        torch = self.torch
        import copy
        m = copy.deepcopy(model).cpu().eval()
        x = torch.randn(1, 1, self.data.n_ch, self.data.n_t)
        ts = []
        with torch.no_grad():
            for _ in range(35):
                t0 = time.perf_counter(); m(x); ts.append(time.perf_counter() - t0)
        return 1000 * float(np.median(ts[5:]))


def run_deep(method, seed, data, cfg, folds, out_csv, conf_dir, runner: DeepRunner, max_epochs):
    from .models import n_params
    arch_kind, norm_kind, lam = DEEP[method]
    done = set()
    if out_csv.exists():
        done = set(pd.read_csv(out_csv).subject)
    nval = min(cfg["cv"]["n_val_subjects"], max(1, len(data.subjects) - 2))
    confs = {}
    for fi, test in enumerate(folds):
        test = [s for s in test if s in data.subjects]
        if not test or set(test) <= done:
            continue
        train_all = [s for s in data.subjects if s not in test]
        val = pick_val_subjects(train_all, nval, cfg["cv"], fi)
        train = [s for s in train_all if s not in val]
        norm = "subject" if norm_kind == "subject" else runner.global_stats(train)
        jobs = {"st_both": [("st", ["workload"]), ("st", ["fatigue"])],
                "st_workload": [("st", ["workload"])],
                "mt": [("mt", ["workload", "fatigue"])]}[arch_kind]
        rows = []
        for arch, tasks in jobs:
            model, t_train, n_ep, best = runner.fit(arch, tasks, norm, lam, train, val, seed, max_epochs)
            lat = runner.cpu_latency_ms(model)
            for task in tasks:
                te = data.idx(task, test)
                P = runner.predict(model, task, te, norm, arch)
                nc = N_CLASSES[task]
                if seed == 0:
                    confs[task] = confs.get(task, 0) + confusion(data.y[task][te], P, nc)
                for s in test:
                    m = data.g[task][te] == s
                    rows.append(dict(method=method, task=task, subject=s, seed=seed, fold=fi,
                                     **metrics(data.y[task][te][m], P[m], nc),
                                     train_time_s=t_train, infer_ms_per_epoch=lat,
                                     n_params=n_params(model), n_test_epochs=int(m.sum()),
                                     epochs_trained=n_ep, val_score=best))
        df = pd.DataFrame(rows)
        df.to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
        msg = " | ".join(f"{t}: bacc={df[df.task == t].balanced_accuracy.mean():.3f}"
                         for t in df.task.unique())
        print(f"[{method} seed={seed} fold={fi} test={test}] {msg} "
              f"(train {df.train_time_s.iloc[0]:.0f}s, {df.epochs_trained.iloc[0]} ep)", flush=True)
        if seed == 0:
            for task, cm in confs.items():
                p = conf_dir / f"confusion_{safe(method)}_{task}.csv"
                prev = pd.read_csv(p, index_col=0).values if p.exists() else 0
                pd.DataFrame(cm + prev).to_csv(p)
            confs = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--subjects", type=int, nargs="*")
    ap.add_argument("--cv", choices=["loso", "groupkfold"])
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--n-jobs", type=int, default=4, help="parallel folds for LR/SVM")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cv:
        cfg["cv"]["scheme"] = a.cv
    subjects = a.subjects or cfg["data"]["subjects"]
    data = Data(cfg, subjects)
    folds = make_folds(data.subjects, cfg["cv"])
    res = repo_path(a.results); (res / "runs").mkdir(parents=True, exist_ok=True)
    print(f"subjects={len(data.subjects)} channels={data.n_ch} samples={data.n_t} "
          f"workload epochs={len(data.y['workload'])} fatigue epochs={len(data.y['fatigue'])} "
          f"cv={cfg['cv']['scheme']} folds={len(folds)}", flush=True)
    runner = None
    for method in a.methods:
        if method in FEATURE_BASED:
            run_feature_baseline(method, data, cfg, folds, res / "runs" / f"{safe(method)}__seed0.csv",
                                 res, a.n_jobs)
            continue
        if method not in DEEP:
            raise SystemExit(f"unknown method {method}; choose from {FEATURE_BASED + tuple(DEEP)}")
        if runner is None:
            import torch
            dev = cfg["train"]["device"] if torch.cuda.is_available() else "cpu"
            runner = DeepRunner(data, cfg, dev)
        for seed in (a.seeds if a.seeds is not None else cfg["train"]["seeds"]):
            run_deep(method, seed, data, cfg, folds, res / "runs" / f"{safe(method)}__seed{seed}.csv",
                     res, runner, a.max_epochs or cfg["train"]["max_epochs"])


if __name__ == "__main__":
    main()
