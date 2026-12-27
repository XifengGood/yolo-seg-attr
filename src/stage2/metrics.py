"""Pure NumPy evaluation metrics for multi-class and binary attribute heads."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.stage2.schema import BINARY_ATTRS, MATERIAL_TYPES, PACKAGE_TYPES


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    n_cls = len(class_names)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    per_class: dict[str, dict[str, Any]] = {}
    f1_observed: list[float] = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        sup = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sup,
        }
        if sup > 0:
            f1_observed.append(f1)

    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    macro_f1 = float(np.mean(f1_observed)) if f1_observed else 0.0
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "observed_classes": len(f1_observed),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def compute_ap(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Average Precision (area under step PR curve, scikit-learn style)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp_cum = np.cumsum(y_sorted)
    fp_cum = np.cumsum(1.0 - y_sorted)
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1.0)
    rec = tp_cum / float(n_pos)
    # Sum over positions where recall increases
    ap = float(np.sum(prec[y_sorted == 1.0]) / float(n_pos))
    return ap


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney U ROC-AUC with average ranks for ties."""
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos = float(ranks[y_true == 1].sum())
    return (sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def _bin_stats_at_thr(y_true: np.ndarray, probs: np.ndarray, thr: float) -> dict[str, Any]:
    pred = probs >= thr
    yt = y_true >= 0.5
    tp = int(np.sum(pred & yt))
    fp = int(np.sum(pred & ~yt))
    fn = int(np.sum(~pred & yt))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "threshold": round(float(thr), 2),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    n_pos = int(y_true.sum())
    ap = compute_ap(y_true, probs)
    roc_auc = compute_roc_auc(y_true, probs)
    at_050 = _bin_stats_at_thr(y_true, probs, 0.50)

    best = at_050
    for thr in np.linspace(0.05, 0.95, 91):
        st = _bin_stats_at_thr(y_true, probs, float(thr))
        if st["f1"] > best["f1"] + 1e-9:
            best = st

    return {
        "support_pos": n_pos,
        "support_total": int(len(y_true)),
        "ap": round(ap, 4),
        "roc_auc": round(roc_auc, 4),
        "f1_050": at_050["f1"],
        "f1_opt": best["f1"],
        "opt_threshold": best["threshold"],
        "at_opt": best,
        "at_050": at_050,
    }


def evaluate_predictions(
    targets: dict[str, np.ndarray],
    logits: dict[str, np.ndarray],
) -> dict[str, Any]:
    pkg_pred = logits["package_type"].argmax(axis=1)
    mat_pred = logits["material_type"].argmax(axis=1)

    pkg_m = compute_multiclass_metrics(targets["package_type"], pkg_pred, PACKAGE_TYPES)
    mat_m = compute_multiclass_metrics(targets["material_type"], mat_pred, MATERIAL_TYPES)

    bin_m: dict[str, dict[str, Any]] = {}
    for bk in BINARY_ATTRS:
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits[bk], -30.0, 30.0)))
        bin_m[bk] = compute_binary_metrics(targets[bk], probs)

    score = (
        0.25 * pkg_m["macro_f1"]
        + 0.25 * mat_m["macro_f1"]
        + 0.20 * bin_m["occluded"]["f1_opt"]
        + 0.15 * bin_m["damage"]["ap"]
        + 0.15 * bin_m["deformed"]["ap"]
    )
    return {
        "composite_score": round(float(score), 4),
        "package_type": pkg_m,
        "material_type": mat_m,
        "binary": bin_m,
    }
