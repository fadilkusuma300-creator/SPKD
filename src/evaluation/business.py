"""Order-level aggregation, fixed-budget follow-up evaluation, and teacher confidence analysis.

Implements Sections 4.4, 5.3, 5.4, and 5.5 of the manuscript.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src.data.scms import COL_LINE_VALUE, COL_ORDER_ID
from src.evaluation.statistics import banerjee_multiplier, order_level_paired_brier_sd
from src.models.spkd import binary_normalized_entropy


def aggregate_orders_in_window(
    window_df: pd.DataFrame,
    scores: np.ndarray,
    severe_delay_days: int = 14,
) -> pd.DataFrame:
    """Aggregate line-item scores and outcomes to the PO/SO order decision unit."""
    tmp = window_df[[COL_ORDER_ID, "delay_days", "y", COL_LINE_VALUE]].copy()
    tmp["score"] = np.asarray(scores, dtype=float)
    grouped = (
        tmp.groupby(COL_ORDER_ID, as_index=False)
        .agg(
            score_max=("score", "max"),
            score_mean=("score", "mean"),
            max_delay_days=("delay_days", "max"),
            any_delay=("y", "max"),
            order_value=(COL_LINE_VALUE, "sum"),
            n_lines=("y", "size"),
        )
    )
    grouped["is_severe"] = (grouped["max_delay_days"] > severe_delay_days).astype(int)
    grouped["is_mild"] = (
        (grouped["max_delay_days"] > 0) & (grouped["max_delay_days"] <= severe_delay_days)
    ).astype(int)
    grouped["is_ontime"] = (grouped["max_delay_days"] <= 0).astype(int)
    return grouped


def evaluate_order_level_ap(
    window_dfs: List[pd.DataFrame],
    window_scores: List[np.ndarray],
    severe_delay_days: int = 14,
) -> Dict[str, float]:
    """Compute equal-weighted 3-window order-level AP under max and mean aggregation."""
    ap_max_list, ap_mean_list = [], []
    total_orders = 0
    total_any_delay = 0
    total_severe = 0

    for df_w, s_w in zip(window_dfs, window_scores):
        odf = aggregate_orders_in_window(df_w, s_w, severe_delay_days=severe_delay_days)
        total_orders += len(odf)
        total_any_delay += int(odf["any_delay"].sum())
        total_severe += int(odf["is_severe"].sum())
        if odf["any_delay"].nunique() > 1:
            ap_max_list.append(float(average_precision_score(odf["any_delay"], odf["score_max"])))
            ap_mean_list.append(float(average_precision_score(odf["any_delay"], odf["score_mean"])))

    return {
        "n_orders": int(total_orders),
        "any_delay_orders": int(total_any_delay),
        "severe_delay_orders": int(total_severe),
        "order_ap_max": float(np.mean(ap_max_list)) if ap_max_list else np.nan,
        "order_ap_mean": float(np.mean(ap_mean_list)) if ap_mean_list else np.nan,
    }


def summarize_order_size_stratification(
    window_dfs: List[pd.DataFrame],
    severe_delay_days: int = 14,
) -> List[Dict[str, object]]:
    """Summarize single-line vs. multi-line order counts and delay composition (Table 5)."""
    order_tables = [
        aggregate_orders_in_window(df_w, np.zeros(len(df_w)), severe_delay_days=severe_delay_days)
        for df_w in window_dfs
    ]
    pooled_orders = pd.concat(order_tables, axis=0, ignore_index=True)
    single = pooled_orders.loc[pooled_orders["n_lines"] == 1]
    multi = pooled_orders.loc[pooled_orders["n_lines"] > 1]
    return [
        {
            "model": "single_line_orders_composition",
            "n_orders": int(len(single)),
            "any_delay_orders": int(single["any_delay"].sum()),
            "severe_delay_orders": int(single["is_severe"].sum()),
            "order_ap_max": np.nan,
            "order_ap_mean": np.nan,
        },
        {
            "model": "multi_line_orders_composition",
            "n_orders": int(len(multi)),
            "any_delay_orders": int(multi["any_delay"].sum()),
            "severe_delay_orders": int(multi["is_severe"].sum()),
            "order_ap_max": np.nan,
            "order_ap_mean": np.nan,
        },
    ]


def evaluate_fixed_budget_ranking(
    window_dfs: List[pd.DataFrame],
    window_scores: List[np.ndarray] | None,
    budget_fraction: float,
    use_order_value_baseline: bool = False,
    severe_delay_days: int = 14,
) -> Dict[str, float]:
    """Evaluate fixed Top-k% order follow-up budget applied independently in each outer window."""
    total_selected = 0
    total_severe = 0
    total_any_delay = 0
    sel_ontime = 0
    sel_mild = 0
    sel_severe = 0

    for idx, df_w in enumerate(window_dfs):
        scores_w = (
            np.zeros(len(df_w), dtype=float)
            if use_order_value_baseline or window_scores is None
            else window_scores[idx]
        )
        odf = aggregate_orders_in_window(df_w, scores_w, severe_delay_days=severe_delay_days)
        rank_col = "order_value" if use_order_value_baseline else "score_max"
        k = int(np.ceil(len(odf) * budget_fraction))
        top_k = odf.sort_values([rank_col, COL_ORDER_ID], ascending=[False, True]).head(k)

        total_selected += len(top_k)
        total_severe += int(odf["is_severe"].sum())
        total_any_delay += int(odf["any_delay"].sum())
        sel_ontime += int(top_k["is_ontime"].sum())
        sel_mild += int(top_k["is_mild"].sum())
        sel_severe += int(top_k["is_severe"].sum())

    return {
        "budget_pct": float(budget_fraction * 100.0),
        "selected_orders": int(total_selected),
        "selected_ontime": int(sel_ontime),
        "selected_mild": int(sel_mild),
        "selected_severe": int(sel_severe),
        "selected_any_delay": int(sel_mild + sel_severe),
        "total_severe_orders": int(total_severe),
        "total_any_delay_orders": int(total_any_delay),
        "severe_recall": float(sel_severe / max(total_severe, 1)),
        "severe_precision": float(sel_severe / max(total_selected, 1)),
    }


def assign_confidence_group(probs: np.ndarray) -> np.ndarray:
    """Assign normalized-entropy confidence bins defined in Section 3.3."""
    p = np.asarray(probs, dtype=float)
    h_norm = binary_normalized_entropy(p)
    groups = np.empty(len(p), dtype=object)
    groups[(h_norm <= 0.3) & (p >= 0.5)] = "High_Delayed"
    groups[(h_norm <= 0.3) & (p < 0.5)] = "High_Ontime"
    groups[(h_norm > 0.3) & (h_norm <= 0.7)] = "Medium"
    groups[h_norm > 0.7] = "Low"
    return groups


def evaluate_teacher_confidence_subgroups(
    pooled_df: pd.DataFrame,
    teacher_probs: np.ndarray,
    catboost_probs: np.ndarray,
    gd_probs: np.ndarray,
    spkd_probs: np.ndarray,
    alpha: float = 0.05,
    beta: float = 0.10,
) -> pd.DataFrame:
    """Build Table 7: teacher calibration, accuracy@0.5, subgroup Brier, order-level MDE, and Total row."""
    y = pooled_df["y"].to_numpy(dtype=int)
    oids = pooled_df[COL_ORDER_ID].to_numpy()
    item_groups = assign_confidence_group(teacher_probs)

    order_tmp = pd.DataFrame({"oid": oids, "y": y, "t_prob": teacher_probs})
    order_agg = order_tmp.groupby("oid", as_index=False).agg(
        any_delay=("y", "max"),
        t_prob_max=("t_prob", "max"),
    )
    order_agg["order_group"] = assign_confidence_group(order_agg["t_prob_max"].to_numpy())
    order_group_map = order_agg.set_index("oid")["order_group"]
    item_order_groups = pd.Series(oids).map(order_group_map).to_numpy()

    c_ab = banerjee_multiplier(alpha, beta)
    rows = []
    for grp in ["High_Delayed", "High_Ontime", "Medium", "Low"]:
        mask = item_groups == grp
        y_g = y[mask]
        t_g = teacher_probs[mask]
        cb_g = catboost_probs[mask]
        gd_g = gd_probs[mask]
        sp_g = spkd_probs[mask]

        pred_late = (t_g >= 0.5).astype(int)
        n_pred_late = int(np.sum(pred_late == 1))
        n_tp = int(np.sum((pred_late == 1) & (y_g == 1)))
        acc_05 = float(np.mean(pred_late == y_g)) if len(y_g) > 0 else np.nan

        o_sub = order_agg.loc[order_agg["order_group"] == grp]
        n_orders_g = int(len(o_sub))
        n_delay_orders_g = int(o_sub["any_delay"].sum())

        omask = item_order_groups == grp
        if n_orders_g > 1:
            sigma_g, _ = order_level_paired_brier_sd(
                oids[omask], y[omask], spkd_probs[omask], gd_probs[omask]
            )
            mde_g = float(sigma_g * np.sqrt(c_ab / n_orders_g))
        else:
            sigma_g, mde_g = np.nan, np.nan

        rows.append(
            {
                "confidence_group": grp,
                "n_line_items": int(np.sum(mask)),
                "n_delayed_items": int(np.sum(y_g)),
                "mean_teacher_prob": float(np.mean(t_g)) if len(t_g) > 0 else np.nan,
                "teacher_pred_late": n_pred_late,
                "teacher_tp": n_tp,
                "teacher_acc_at_05": acc_05,
                "n_orders": n_orders_g,
                "n_delayed_orders": n_delay_orders_g,
                "teacher_brier": float(brier_score_loss(y_g, t_g)) if len(y_g) > 0 else np.nan,
                "catboost_brier": float(brier_score_loss(y_g, cb_g)) if len(y_g) > 0 else np.nan,
                "gd_brier": float(brier_score_loss(y_g, gd_g)) if len(y_g) > 0 else np.nan,
                "spkd_brier": float(brier_score_loss(y_g, sp_g)) if len(y_g) > 0 else np.nan,
                "subgroup_sigma_z": sigma_g,
                "subgroup_mde_beta10": mde_g,
            }
        )

    pred_late_all = (teacher_probs >= 0.5).astype(int)
    sigma_all, n_orders_all = order_level_paired_brier_sd(oids, y, spkd_probs, gd_probs)
    rows.append(
        {
            "confidence_group": "Total",
            "n_line_items": int(len(y)),
            "n_delayed_items": int(np.sum(y)),
            "mean_teacher_prob": float(np.mean(teacher_probs)),
            "teacher_pred_late": int(np.sum(pred_late_all == 1)),
            "teacher_tp": int(np.sum((pred_late_all == 1) & (y == 1))),
            "teacher_acc_at_05": float(np.mean(pred_late_all == y)),
            "n_orders": int(n_orders_all),
            "n_delayed_orders": int(order_agg["any_delay"].sum()),
            "teacher_brier": float(brier_score_loss(y, teacher_probs)),
            "catboost_brier": float(brier_score_loss(y, catboost_probs)),
            "gd_brier": float(brier_score_loss(y, gd_probs)),
            "spkd_brier": float(brier_score_loss(y, spkd_probs)),
            "subgroup_sigma_z": sigma_all,
            "subgroup_mde_beta10": float(sigma_all * np.sqrt(c_ab / max(n_orders_all, 1))),
        }
    )

    return pd.DataFrame(rows)
