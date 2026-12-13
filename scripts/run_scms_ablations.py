"""Reproduce SCMS mechanism control experiments (Table 8) and hyperparameter sensitivity.

Usage:
    python -m scripts.run_scms_ablations --config configs/default.yaml --output-dir results/ablations
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.config import load_config, set_global_seed
from src.data.scms import (
    COL_ORDER_ID,
    EARLY_CAT_FEATURES,
    EARLY_NUM_FEATURES,
    build_scms_temporal_protocol,
)
from src.evaluation.metrics import aggregate_equal_weight_windows, select_best_f1_threshold
from src.models.baselines import run_early_baseline_across_windows
from src.models.spkd import run_scms_distillation_method


CONTROL_METHODS: List[str] = [
    "catboost_early",
    "same_feature_self_distill",
    "early_teacher_entropy",
    "gd",
    "matched_mean_gd",
    "shuffled_weight",
    "spkd",
    "spkd_no_hard_labels",
    "ordinary_cross_fitting",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SCMS mechanism controls and sensitivity analysis.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default="results/ablations")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scms_cfg = cfg["scms"]
    cb_cfg = cfg["catboost"]
    spkd_cfg = cfg["spkd"]
    ft_cfg = cfg["ft_transformer"]

    protocol = build_scms_temporal_protocol(
        data_path=scms_cfg["data_path"],
        initial_history_ratio=scms_cfg["initial_history_ratio"],
        oof_dev_ratio=scms_cfg["oof_dev_ratio"],
        outer_windows=scms_cfg["outer_windows"],
        severe_delay_days=scms_cfg["severe_delay_days"],
    )
    window_ys = [
        protocol.df.loc[protocol.df[COL_ORDER_ID].isin(w), "y"].to_numpy(dtype=int)
        for w in protocol.outer_test_orders
    ]
    seeds: List[int] = list(scms_cfg["seeds"])

    # 1. Core mechanism controls (all 9 rows of Table 8)
    ablation_rows: List[Dict[str, object]] = []
    for method in CONTROL_METHODS:
        for seed in seeds:
            set_global_seed(seed)
            if method == "catboost_early":
                w_probs, vy, vp = run_early_baseline_across_windows(
                    protocol,
                    "catboost",
                    seed,
                    cb_cfg,
                    ft_cfg,
                    EARLY_CAT_FEATURES,
                    EARLY_NUM_FEATURES,
                )
                thr = select_best_f1_threshold(vy, vp)
                summary, _ = aggregate_equal_weight_windows(window_ys, w_probs, thr)
            else:
                res = run_scms_distillation_method(
                    protocol=protocol,
                    method=method,
                    seed=seed,
                    catboost_cfg=cb_cfg,
                    temperature=spkd_cfg["temperature"],
                    alpha_max=spkd_cfg["alpha_max"],
                    gamma=spkd_cfg["gamma"],
                    gd_fixed_weight=spkd_cfg["gd_fixed_weight"],
                )
                thr = select_best_f1_threshold(res.val_oof_y, res.val_oof_probs)
                summary, _ = aggregate_equal_weight_windows(window_ys, res.student_probs, thr)
            ablation_rows.append({"method": method, "seed": seed, **summary})

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_dir / "table8_seed_controls.csv", index=False)
    ablation_df.groupby("method")[["ap", "roc_auc", "f1", "mcc", "brier"]].agg(["mean", "std"]).to_csv(
        out_dir / "table8_controls_summary.csv"
    )

    # 2. One-at-a-time hyperparameter sensitivity (T, alpha_max, gamma)
    sens_rows: List[Dict[str, object]] = []
    grid = spkd_cfg["sensitivity_grid"]
    base_t = spkd_cfg["temperature"]
    base_a = spkd_cfg["alpha_max"]
    base_g = spkd_cfg["gamma"]

    configs_to_eval = (
        [("temperature", t, base_a, base_g) for t in grid["temperature"]]
        + [("alpha_max", base_t, a, base_g) for a in grid["alpha_max"]]
        + [("gamma", base_t, base_a, g) for g in grid["gamma"]]
    )

    # Deduplicate overlapping base configuration across one-at-a-time sweeps via cache
    cached_aps: Dict[tuple, List[float]] = {}
    for param_name, t_val, a_val, g_val in configs_to_eval:
        cfg_key = (float(t_val), float(a_val), float(g_val))
        if cfg_key not in cached_aps:
            aps: List[float] = []
            for seed in seeds:
                set_global_seed(seed)
                res = run_scms_distillation_method(
                    protocol=protocol,
                    method="spkd",
                    seed=seed,
                    catboost_cfg=cb_cfg,
                    temperature=t_val,
                    alpha_max=a_val,
                    gamma=g_val,
                    gd_fixed_weight=spkd_cfg["gd_fixed_weight"],
                )
                thr = select_best_f1_threshold(res.val_oof_y, res.val_oof_probs)
                summary, _ = aggregate_equal_weight_windows(window_ys, res.student_probs, thr)
                aps.append(float(summary["ap"]))
            cached_aps[cfg_key] = aps

        for seed, ap_val in zip(seeds, cached_aps[cfg_key]):
            sens_rows.append(
                {
                    "varied_param": param_name,
                    "temperature": t_val,
                    "alpha_max": a_val,
                    "gamma": g_val,
                    "seed": seed,
                    "ap": ap_val,
                }
            )

    sens_df = pd.DataFrame(sens_rows)
    sens_df.groupby(["varied_param", "temperature", "alpha_max", "gamma"])["ap"].agg(
        ["mean", "std"]
    ).reset_index().to_csv(out_dir / "hyperparameter_sensitivity.csv", index=False)

    print(f"SCMS ablation and sensitivity results exported to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
