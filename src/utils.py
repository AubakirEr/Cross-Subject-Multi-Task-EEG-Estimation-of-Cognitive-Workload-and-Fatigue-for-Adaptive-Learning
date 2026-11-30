"""Small shared helpers: config loading, paths, seeding, metrics."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def repo_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_config(path: str | Path) -> dict:
    with open(repo_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # speed over bit-exactness (benchmarked: deterministic cuDNN was slower); seeds still fix
        # initialisation, data order and dropout masks
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    except ImportError:
        pass


def roc_auc_macro_ovr(y: np.ndarray, scores: np.ndarray, n_classes: int) -> float:
    """Binary: AUC of the positive-class score. Multi-class: unweighted mean of one-vs-rest
    AUCs computed on each class's own score column (works for probabilities and for raw
    decision scores alike). NaN if a class is absent from y."""
    if n_classes == 2:
        s = scores[:, 1] if scores.ndim == 2 else scores
        return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan
    aucs = []
    for k in range(n_classes):
        yk = (y == k).astype(int)
        if yk.min() == yk.max():
            return np.nan
        aucs.append(roc_auc_score(yk, scores[:, k]))
    return float(np.mean(aucs))


def metrics(y: np.ndarray, scores: np.ndarray, n_classes: int) -> dict:
    pred = scores.argmax(1)
    return dict(balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average="macro", labels=list(range(n_classes))),
                roc_auc=roc_auc_macro_ovr(y, scores, n_classes))


def confusion(y, scores, n_classes):
    return confusion_matrix(y, scores.argmax(1), labels=list(range(n_classes)))


def make_folds(subjects: list[int], cv: dict) -> list[list[int]]:
    """List of test-subject groups. LOSO -> one subject per fold. GroupKFold -> subjects
    shuffled once with split_seed and dealt into n_splits folds. Same folds for every
    method and seed, so comparisons are paired."""
    subjects = sorted(subjects)
    if cv["scheme"] == "loso":
        return [[s] for s in subjects]
    rng = np.random.RandomState(cv["split_seed"])
    perm = rng.permutation(subjects)
    return [sorted(perm[i::cv["n_splits"]].tolist()) for i in range(cv["n_splits"])]


def pick_val_subjects(train_subjects: list[int], n_val: int, cv: dict, fold: int) -> list[int]:
    rng = np.random.RandomState(cv["split_seed"] + 1000 + fold)
    return sorted(rng.choice(sorted(train_subjects), size=n_val, replace=False).tolist())
