"""Statistical uncertainty estimation and distribution-free sample size analysis.

Implements:
- Paired order-level cluster bootstrap stratified across outer evaluation windows
  with identical aggregation order as point estimates.
- Stratified fixed-test-set bootstrap and paired t-intervals for SynDelay.
- Banerjee (2020) distribution-free MDE and sample-size sensitivity analysis on
  order-aggregated paired Brier differences.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score


def paired_cluster_bootstrap_scms(
    window_order_ids: List[np.ndarray],
    window_ys: List[np.ndarray],
    probs_a_by_seed: List[List[np.ndarray]],
    probs_b_by_seed: List[List[np.ndarray]],
    metric: str = "ap",
    n_resamples: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Estimate paired difference (A - B) and 95% cluster bootstrap CI across outer windows."""
    rng = np.random.default_rng(seed)
    n_seeds = len(probs_a_by_seed)
    n_windows = len(window_ys)

    win_order_groups: List[List[np.ndarray]] = []
    for oids in window_order_ids:
        df_idx = pd.DataFrame({"oid": oids, "pos": np.arange(len(oids))})
        groups = [g["pos"].to_numpy() for _, g in df_idx.groupby("oid", sort=False)]
        win_order_groups.append(groups)

    def _eval_metric(y: np.ndarray, p: np.ndarray) -> float:
        if metric == "ap":
            return float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else np.nan
        if metric == "brier":
            return float(brier_score_loss(y, p))
        raise ValueError(f"Unsupported metric for cluster bootstrap: {metric}")

    point_diffs = []
    for s in range(n_seeds):
        if metric == "brier":
            y_all = np.concatenate(window_ys)
            pa_all = np.concatenate(probs_a_by_seed[s])
            pb_all = np.concatenate(probs_b_by_seed[s])
            point_diffs.append(float(_eval_metric(y_all, pa_all) - _eval_metric(y_all, pb_all)))
        else:
            w_a = [_eval_metric(window_ys[w], probs_a_by_seed[s][w]) for w in range(n_windows)]
            w_b = [_eval_metric(window_ys[w], probs_b_by_seed[s][w]) for w in range(n_windows)]
            point_diffs.append(float(np.nanmean(w_a) - np.nanmean(w_b)))
    point_est = float(np.mean(point_diffs))

    boot_diffs = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        sampled_indices_per_win = []
        for w in range(n_windows):
            groups = win_order_groups[w]
            chosen = rng.integers(0, len(groups), size=len(groups))
            sampled_indices_per_win.append(np.concatenate([groups[i] for i in chosen]))

        seed_diffs = []
        for s in range(n_seeds):
            if metric == "brier":
                y_sub_all = np.concatenate([window_ys[w][sampled_indices_per_win[w]] for w in range(n_windows)])
                pa_sub_all = np.concatenate([probs_a_by_seed[s][w][sampled_indices_per_win[w]] for w in range(n_windows)])
                pb_sub_all = np.concatenate([probs_b_by_seed[s][w][sampled_indices_per_win[w]] for w in range(n_windows)])
                seed_diffs.append(float(_eval_metric(y_sub_all, pa_sub_all) - _eval_metric(y_sub_all, pb_sub_all)))
            else:
                w_a, w_b = [], []
                for w in range(n_windows):
                    idx = sampled_indices_per_win[w]
                    y_sub = window_ys[w][idx]
                    w_a.append(_eval_metric(y_sub, probs_a_by_seed[s][w][idx]))
                    w_b.append(_eval_metric(y_sub, probs_b_by_seed[s][w][idx]))
                seed_diffs.append(float(np.nanmean(w_a) - np.nanmean(w_b)))
        boot_diffs[b] = float(np.nanmean(seed_diffs))

    lo, hi = np.nanpercentile(boot_diffs, [2.5, 97.5])
    return {
        "point_diff": point_est,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "boot_sd": float(np.nanstd(boot_diffs, ddof=1)),
    }


def paired_seed_t_interval(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute paired mean difference and 95% Student-t CI across paired random seeds."""
    diffs = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se = sd_diff / np.sqrt(max(n, 1))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(n - 1, 1)))
    return {
        "mean_diff": mean_diff,
        "sd_diff": sd_diff,
        "ci_low": mean_diff - t_crit * se,
        "ci_high": mean_diff + t_crit * se,
    }


def stratified_multiclass_bootstrap(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_resamples: int = 5000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Compute class-stratified bootstrap 95% CIs for Macro-F1 and Weighted-F1 on SynDelay."""
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y_true, dtype=int)
    preds = np.argmax(np.asarray(probs, dtype=float), axis=1)
    class_indices = [np.where(y_arr == c)[0] for c in np.unique(y_arr)]

    macro_vals = np.empty(n_resamples, dtype=float)
    weighted_vals = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        idx = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in class_indices])
        macro_vals[b] = f1_score(y_arr[idx], preds[idx], average="macro", zero_division=0)
        weighted_vals[b] = f1_score(y_arr[idx], preds[idx], average="weighted", zero_division=0)

    return {
        "macro_f1_ci": (float(np.percentile(macro_vals, 2.5)), float(np.percentile(macro_vals, 97.5))),
        "weighted_f1_ci": (
            float(np.percentile(weighted_vals, 2.5)),
            float(np.percentile(weighted_vals, 97.5)),
        ),
    }


def banerjee_multiplier(alpha: float, beta: float) -> float:
    """Distribution-free constant C_{alpha, beta} = (1/sqrt(alpha) + 1/sqrt(beta))^2."""
    return float((1.0 / np.sqrt(alpha) + 1.0 / np.sqrt(beta)) ** 2)


def order_level_paired_brier_sd(
    order_ids: np.ndarray,
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
) -> Tuple[float, int]:
    """Compute SD of order-averaged paired Brier differences Z_o and unique order count."""
    brier_a = (np.asarray(probs_a, dtype=float) - np.asarray(y_true, dtype=float)) ** 2
    brier_b = (np.asarray(probs_b, dtype=float) - np.asarray(y_true, dtype=float)) ** 2
    z_df = pd.DataFrame({"oid": order_ids, "diff": brier_a - brier_b})
    z_order = z_df.groupby("oid")["diff"].mean().to_numpy(dtype=float)
    if len(z_order) <= 1:
        return np.nan, int(len(z_order))
    return float(np.std(z_order, ddof=1)), int(len(z_order))


def banerjee_mde_and_sample_size(
    sigma_z: float,
    n_orders: int,
    alpha: float = 0.05,
    betas: Sequence[float] = (0.10, 0.20),
    delta_mins: Sequence[float] = (0.004, 0.002),
) -> Dict[str, object]:
    """Compute Banerjee (2020) MDE at current n_orders and required n for target delta_mins."""
    out: Dict[str, object] = {"sigma_z": float(sigma_z), "n_orders": int(n_orders), "by_beta": {}}
    for beta in betas:
        c_ab = banerjee_multiplier(alpha, beta)
        mde = float(sigma_z * np.sqrt(c_ab / max(n_orders, 1)))
        req_n = {
            f"delta_{d}": int(np.ceil((sigma_z ** 2 / (d ** 2)) * c_ab))
            for d in delta_mins
        }
        out["by_beta"][f"beta_{beta:.2f}"] = {
            "C_alpha_beta": c_ab,
            "mde": mde,
            "required_orders": req_n,
        }
    return out
