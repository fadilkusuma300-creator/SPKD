"""Reproduce main SCMS experiments (Tables 2-7, information-stage comparison, and MDE analysis).

Usage:
    python -m scripts.run_scms_main --config configs/default.yaml --output-dir results/scms
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import load_config, set_global_seed
from src.data.scms import (
    COL_ORDER_ID,
    EARLY_CAT_FEATURES,
    EARLY_NUM_FEATURES,
    PRIV_MODE_FEATURES,
    build_scms_temporal_protocol,
)
from src.evaluation.business import (
    evaluate_fixed_budget_ranking,
    evaluate_order_level_ap,
    evaluate_teacher_confidence_subgroups,
    summarize_order_size_stratification,
)
from src.evaluation.metrics import (
    aggregate_equal_weight_windows,
    select_best_f1_threshold,
)
from src.evaluation.statistics import (
    banerjee_mde_and_sample_size,
    order_level_paired_brier_sd,
    paired_cluster_bootstrap_scms,
)
from src.models.baselines import run_early_baseline_across_windows
from src.models.spkd import run_scms_distillation_method


def main() -> None:
    parser = argparse.ArgumentParser(description="Run main SCMS experiments for SPKD.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default="results/scms")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scms_cfg = cfg["scms"]
    cb_cfg = cfg["catboost"]
    spkd_cfg = cfg["spkd"]
    ft_cfg = cfg["ft_transformer"]
    stat_cfg = cfg["statistics"]

    protocol = build_scms_temporal_protocol(
        data_path=scms_cfg["data_path"],
        initial_history_ratio=scms_cfg["initial_history_ratio"],
        oof_dev_ratio=scms_cfg["oof_dev_ratio"],
        outer_windows=scms_cfg["outer_windows"],
        severe_delay_days=scms_cfg["severe_delay_days"],
    )

    with open(out_dir / "cohort_summary.json", "w", encoding="utf-8") as f:
        json.dump(protocol.summary, f, indent=2)

    window_dfs = [
        protocol.df.loc[protocol.df[COL_ORDER_ID].isin(w)].copy()
        for w in protocol.outer_test_orders
    ]
    window_ys = [w["y"].to_numpy(dtype=int) for w in window_dfs]
    window_oids = [w[COL_ORDER_ID].to_numpy() for w in window_dfs]

    seeds: List[int] = list(scms_cfg["seeds"])
    baseline_models = [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
        "ft_transformer",
    ]
    distill_models = ["same_feature_self_distill", "gd", "spkd"]

    probs_store: Dict[str, List[List[np.ndarray]]] = {
        m: [] for m in baseline_models + distill_models + ["privileged_teacher"]
    }
    metrics_rows: List[Dict[str, object]] = []

    for seed in seeds:
        set_global_seed(seed)

        for m in baseline_models:
            w_probs, vy, vp = run_early_baseline_across_windows(
                protocol, m, seed, cb_cfg, ft_cfg, EARLY_CAT_FEATURES, EARLY_NUM_FEATURES
            )
            thr = select_best_f1_threshold(vy, vp)
            summary, per_w = aggregate_equal_weight_windows(window_ys, w_probs, thr)
            probs_store[m].append(w_probs)
            metrics_rows.append(
                {
                    "model": m,
                    "seed": seed,
                    **summary,
                    "t1_ap": per_w[0]["ap"],
                    "t2_ap": per_w[1]["ap"],
                    "t3_ap": per_w[2]["ap"],
                }
            )

        for m in distill_models:
            res = run_scms_distillation_method(
                protocol=protocol,
                method=m,
                seed=seed,
                catboost_cfg=cb_cfg,
                temperature=spkd_cfg["temperature"],
                alpha_max=spkd_cfg["alpha_max"],
                gamma=spkd_cfg["gamma"],
                gd_fixed_weight=spkd_cfg["gd_fixed_weight"],
            )
            thr = select_best_f1_threshold(res.val_oof_y, res.val_oof_probs)
            summary, per_w = aggregate_equal_weight_windows(window_ys, res.student_probs, thr)
            probs_store[m].append(res.student_probs)
            metrics_rows.append(
                {
                    "model": m,
                    "seed": seed,
                    **summary,
                    "t1_ap": per_w[0]["ap"],
                    "t2_ap": per_w[1]["ap"],
                    "t3_ap": per_w[2]["ap"],
                }
            )

            if m == "spkd":
                t_thr = select_best_f1_threshold(res.teacher_val_oof_y, res.teacher_val_oof_probs)
                t_summary, t_per_w = aggregate_equal_weight_windows(
                    window_ys, res.teacher_probs, t_thr
                )
                probs_store["privileged_teacher"].append(res.teacher_probs)
                metrics_rows.append(
                    {
                        "model": "privileged_teacher",
                        "seed": seed,
                        **t_summary,
                        "t1_ap": t_per_w[0]["ap"],
                        "t2_ap": t_per_w[1]["ap"],
                        "t3_ap": t_per_w[2]["ap"],
                    }
                )

    raw_metrics_df = pd.DataFrame(metrics_rows)
    raw_metrics_df.to_csv(out_dir / "table4_seed_metrics.csv", index=False)

    agg_cols = ["ap", "ap_lift", "roc_auc", "f1", "mcc", "brier", "t1_ap", "t2_ap", "t3_ap"]
    raw_metrics_df.groupby("model")[agg_cols].agg(["mean", "std"]).to_csv(
        out_dir / "table4_summary.csv"
    )

    # Information-stage comparison (Early -> +Shipment Mode -> +Weight/Freight)
    mode_aps = []
    for seed in seeds:
        set_global_seed(seed)
        w_probs_mode, _, _ = run_early_baseline_across_windows(
            protocol,
            "catboost",
            seed,
            cb_cfg,
            ft_cfg,
            EARLY_CAT_FEATURES + PRIV_MODE_FEATURES,
            EARLY_NUM_FEATURES,
        )
        mode_summary, _ = aggregate_equal_weight_windows(window_ys, w_probs_mode, 0.5)
        mode_aps.append(mode_summary["ap"])

    info_stage_summary = {
        "early_only_ap": float(raw_metrics_df.loc[raw_metrics_df["model"] == "catboost", "ap"].mean()),
        "early_plus_shipment_mode_ap": float(np.mean(mode_aps)),
        "full_privileged_teacher_ap": float(
            raw_metrics_df.loc[raw_metrics_df["model"] == "privileged_teacher", "ap"].mean()
        ),
    }
    with open(out_dir / "info_stage_comparison.json", "w", encoding="utf-8") as f:
        json.dump(info_stage_summary, f, indent=2)

    # Paired order-level cluster bootstrap CIs
    boot_results = {
        "spkd_vs_catboost_ap": paired_cluster_bootstrap_scms(
            window_oids,
            window_ys,
            probs_store["spkd"],
            probs_store["catboost"],
            metric="ap",
            n_resamples=scms_cfg["bootstrap_resamples"],
        ),
        "spkd_vs_gd_ap": paired_cluster_bootstrap_scms(
            window_oids,
            window_ys,
            probs_store["spkd"],
            probs_store["gd"],
            metric="ap",
            n_resamples=scms_cfg["bootstrap_resamples"],
        ),
        "spkd_vs_gd_brier": paired_cluster_bootstrap_scms(
            window_oids,
            window_ys,
            probs_store["spkd"],
            probs_store["gd"],
            metric="brier",
            n_resamples=scms_cfg["bootstrap_resamples"],
        ),
    }
    with open(out_dir / "paired_cluster_bootstrap.json", "w", encoding="utf-8") as f:
        json.dump(boot_results, f, indent=2)

    def _mean_window_probs(model_key: str) -> List[np.ndarray]:
        return [
            np.mean([probs_store[model_key][s][w] for s in range(len(seeds))], axis=0)
            for w in range(len(window_dfs))
        ]

    mean_probs = {
        m: _mean_window_probs(m) for m in ["catboost", "gd", "spkd", "privileged_teacher"]
    }

    # Table 5: Order-level max vs. mean aggregation + single-line vs. multi-line composition
    order_agg_rows = [
        {
            "model": m,
            **evaluate_order_level_ap(
                window_dfs, mean_probs[m], severe_delay_days=scms_cfg["severe_delay_days"]
            ),
        }
        for m in ["catboost", "gd", "spkd"]
    ]
    order_agg_rows.extend(
        summarize_order_size_stratification(window_dfs, severe_delay_days=scms_cfg["severe_delay_days"])
    )
    pd.DataFrame(order_agg_rows).to_csv(out_dir / "table5_order_aggregation.csv", index=False)

    # Table 6: Fixed follow-up budgets (Top 10% and Top 5%) vs. Order Value baseline
    budget_rows = []
    for b_frac in scms_cfg["budgets"]:
        for m in ["catboost", "gd", "spkd", "privileged_teacher"]:
            budget_rows.append(
                {
                    "strategy": m,
                    **evaluate_fixed_budget_ranking(
                        window_dfs,
                        mean_probs[m],
                        budget_fraction=b_frac,
                        severe_delay_days=scms_cfg["severe_delay_days"],
                    ),
                }
            )
        budget_rows.append(
            {
                "strategy": "order_value_ranking",
                **evaluate_fixed_budget_ranking(
                    window_dfs,
                    None,
                    budget_fraction=b_frac,
                    use_order_value_baseline=True,
                    severe_delay_days=scms_cfg["severe_delay_days"],
                ),
            }
        )
    pd.DataFrame(budget_rows).to_csv(out_dir / "table6_fixed_budget.csv", index=False)

    # Table 7: Teacher confidence subgroups, calibration, subgroup MDE, and Total row
    pooled_df = pd.concat(window_dfs, axis=0, ignore_index=True)
    pooled_teacher = np.concatenate(mean_probs["privileged_teacher"])
    pooled_cb = np.concatenate(mean_probs["catboost"])
    pooled_gd = np.concatenate(mean_probs["gd"])
    pooled_spkd = np.concatenate(mean_probs["spkd"])

    table7 = evaluate_teacher_confidence_subgroups(
        pooled_df=pooled_df,
        teacher_probs=pooled_teacher,
        catboost_probs=pooled_cb,
        gd_probs=pooled_gd,
        spkd_probs=pooled_spkd,
        alpha=stat_cfg["alpha"],
        beta=stat_cfg["betas"][0],
    )
    table7.to_csv(out_dir / "table7_confidence_subgroups.csv", index=False)

    # Banerjee (2020) overall order-level MDE & sample-size sensitivity
    pooled_oids = pooled_df[COL_ORDER_ID].to_numpy()
    pooled_y = pooled_df["y"].to_numpy(dtype=int)
    emp_sd_spkd_cb, n_orders = order_level_paired_brier_sd(pooled_oids, pooled_y, pooled_spkd, pooled_cb)
    emp_sd_spkd_gd, _ = order_level_paired_brier_sd(pooled_oids, pooled_y, pooled_spkd, pooled_gd)

    sens_sigma = stat_cfg.get("sensitivity_sigma_z", {})
    sigma_spkd_cb = float(sens_sigma.get("spkd_vs_catboost", emp_sd_spkd_cb))
    sigma_spkd_gd = float(sens_sigma.get("spkd_vs_gd", emp_sd_spkd_gd))

    mde_summary = {
        "spkd_vs_catboost": banerjee_mde_and_sample_size(
            sigma_spkd_cb, n_orders, stat_cfg["alpha"], stat_cfg["betas"], stat_cfg["delta_mins"]
        ),
        "spkd_vs_gd": banerjee_mde_and_sample_size(
            sigma_spkd_gd, n_orders, stat_cfg["alpha"], stat_cfg["betas"], stat_cfg["delta_mins"]
        ),
        "empirical_test_paired_brier_sd": {
            "spkd_vs_catboost": float(emp_sd_spkd_cb),
            "spkd_vs_gd": float(emp_sd_spkd_gd),
        },
    }
    with open(out_dir / "banerjee_mde_sensitivity.json", "w", encoding="utf-8") as f:
        json.dump(mde_summary, f, indent=2)

    print(f"SCMS main results exported to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
