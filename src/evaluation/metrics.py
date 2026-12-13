"""Evaluation metrics for SCMS binary warning and SynDelay 3-class classification."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)


def select_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Select F1-maximizing threshold strictly on validation OOF predictions."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    if len(y_arr) == 0 or len(np.unique(y_arr)) < 2:
        return 0.5
    grid = np.linspace(0.02, 0.95, 94)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in grid:
        score = f1_score(y_arr, (p_arr >= thr).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def compute_binary_window_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """Compute AP, AP Lift, ROC-AUC, F1, MCC, and Brier score for a single window."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    if len(y_arr) == 0:
        return {k: np.nan for k in ("ap", "ap_lift", "prevalence", "roc_auc", "f1", "mcc", "brier")}
    prevalence = float(np.mean(y_arr))
    ap = float(average_precision_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else np.nan
    ap_lift = float(ap / prevalence) if prevalence > 0 and not np.isnan(ap) else np.nan
    roc = float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else np.nan
    preds = (p_arr >= threshold).astype(int)
    return {
        "ap": ap,
        "ap_lift": ap_lift,
        "prevalence": prevalence,
        "roc_auc": roc,
        "f1": float(f1_score(y_arr, preds, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_arr, preds)) if len(np.unique(preds)) > 1 else 0.0,
        "brier": float(brier_score_loss(y_arr, p_arr)),
    }


def aggregate_equal_weight_windows(
    window_ys: List[np.ndarray],
    window_probs: List[np.ndarray],
    threshold: float,
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Compute per-window metrics and their equal-weighted 3-window mean."""
    per_window = [
        compute_binary_window_metrics(y_w, p_w, threshold)
        for y_w, p_w in zip(window_ys, window_probs)
    ]
    keys = ["ap", "ap_lift", "roc_auc", "f1", "mcc"]
    summary = {k: float(np.nanmean([m[k] for m in per_window])) for k in keys}
    pooled_y = np.concatenate(window_ys)
    pooled_p = np.concatenate(window_probs)
    # Match manuscript Section 4.3: overall Brier aligns with pooled out-of-time & subgroup weighting.
    summary["brier"] = float(brier_score_loss(pooled_y, pooled_p)) if len(pooled_y) > 0 else np.nan
    summary["equal_weight_brier"] = float(np.nanmean([m["brier"] for m in per_window]))
    summary["pooled_ap"] = (
        float(average_precision_score(pooled_y, pooled_p))
        if len(np.unique(pooled_y)) > 1
        else np.nan
    )
    return summary, per_window


def compute_multiclass_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
) -> Dict[str, object]:
    """Compute Macro-F1, Weighted-F1, per-class F1, and confusion matrix for SynDelay."""
    y_arr = np.asarray(y_true, dtype=int)
    preds = np.argmax(np.asarray(probs, dtype=float), axis=1)
    per_class = f1_score(
        y_arr,
        preds,
        average=None,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    cm = confusion_matrix(y_arr, preds, labels=list(range(len(class_names))))
    result: Dict[str, object] = {
        "macro_f1": float(f1_score(y_arr, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_arr, preds, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "class_support": [int(np.sum(y_arr == i)) for i in range(len(class_names))],
    }
    for name, score in zip(class_names, per_class):
        result[f"{name.lower()}_f1"] = float(score)
    return result
