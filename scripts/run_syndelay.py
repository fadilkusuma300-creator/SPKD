"""Reproduce SynDelay 3-class cross-benchmark evaluation (Tables 9 & 10).

Usage:
    python -m scripts.run_syndelay --config configs/default.yaml --output-dir results/syndelay
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.config import load_config, set_global_seed
from src.data.syndelay import load_syndelay
from src.evaluation.metrics import compute_multiclass_metrics
from src.evaluation.statistics import paired_seed_t_interval, stratified_multiclass_bootstrap
from src.models.ft_transformer import FTTransformerClassifier
from src.models.spkd import run_syndelay_multiclass_distillation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SynDelay 3-class benchmark for SPKD.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default="results/syndelay")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    syn_cfg = cfg["syndelay"]
    cb_cfg = cfg["catboost"]
    spkd_cfg = cfg["spkd"]
    ft_cfg = cfg["ft_transformer"]

    split = load_syndelay(
        data_path=syn_cfg["data_path"],
        train_ratio=syn_cfg["train_ratio"],
        val_ratio=syn_cfg["val_ratio"],
        test_ratio=syn_cfg["test_ratio"],
        split_seed=syn_cfg["split_seed"],
        target_col=syn_cfg.get("target_col"),
        early_features=syn_cfg.get("early_features"),
        privileged_features=syn_cfg.get("privileged_features"),
    )
    y_test = split.test_df["y"].to_numpy(dtype=int)
    early_num = [c for c in split.early_features if c not in split.early_cat_features]
    seeds: List[int] = list(syn_cfg["seeds"])

    rows: List[Dict[str, object]] = []
    gd_macro, spkd_macro = [], []
    gd_weighted, spkd_weighted = [], []
    rep_gd_probs = None
    rep_spkd_probs = None
    rep_confusions: Dict[str, object] = {}

    for idx, seed in enumerate(seeds):
        set_global_seed(seed)

        ft = FTTransformerClassifier(
            cat_features=split.early_cat_features,
            num_features=early_num,
            n_classes=3,
            d_token=ft_cfg["d_token"],
            n_layers=ft_cfg["n_layers"],
            n_heads=ft_cfg["n_heads"],
            dropout=ft_cfg["dropout"],
            lr=ft_cfg["lr"],
            weight_decay=ft_cfg["weight_decay"],
            batch_size=ft_cfg["batch_size"],
            max_epochs=ft_cfg["max_epochs"],
            patience=ft_cfg["patience"],
            seed=seed,
        )
        ft.fit(
            split.train_df,
            split.train_df["y"].to_numpy(dtype=int),
            val_df=split.val_df,
            y_val=split.val_df["y"].to_numpy(dtype=int),
        )
        ft_probs = ft.predict_proba(split.test_df)
        ft_m = compute_multiclass_metrics(y_test, ft_probs, split.class_names)
        rows.append(
            {
                "model": "ft_transformer",
                "seed": seed,
                **{k: v for k, v in ft_m.items() if isinstance(v, float)},
            }
        )

        for method in ["early_student", "gd", "spkd", "privileged_teacher"]:
            probs = run_syndelay_multiclass_distillation(
                train_df=split.train_df,
                val_df=split.val_df,
                test_df=split.test_df,
                early_features=split.early_features,
                privileged_features=split.privileged_features,
                early_cat_features=split.early_cat_features,
                all_cat_features=split.all_cat_features,
                method=method,
                seed=seed,
                catboost_cfg=cb_cfg,
                temperature=spkd_cfg["temperature"],
                alpha_max=spkd_cfg["alpha_max"],
                gamma=spkd_cfg["gamma"],
                gd_fixed_weight=spkd_cfg["gd_fixed_weight"],
            )
            m = compute_multiclass_metrics(y_test, probs, split.class_names)
            rows.append(
                {
                    "model": method,
                    "seed": seed,
                    **{k: v for k, v in m.items() if isinstance(v, float)},
                }
            )

            rep_idx = min(int(syn_cfg.get("representative_run_index", 6)), max(len(seeds) - 1, 0))
            if method == "gd":
                gd_macro.append(float(m["macro_f1"]))
                gd_weighted.append(float(m["weighted_f1"]))
                if idx == rep_idx:
                    rep_gd_probs = probs
                    rep_confusions["gd"] = m
            elif method == "spkd":
                spkd_macro.append(float(m["macro_f1"]))
                spkd_weighted.append(float(m["weighted_f1"]))
                if idx == rep_idx:
                    rep_spkd_probs = probs
                    rep_confusions["spkd"] = m

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "table9_seed_results.csv", index=False)
    metric_cols = ["macro_f1", "weighted_f1", "early_f1", "on-time_f1", "delayed_f1"]
    res_df.groupby("model")[metric_cols].agg(["mean", "std"]).to_csv(out_dir / "table9_summary.csv")

    rep_idx_final = min(int(syn_cfg.get("representative_run_index", 6)), max(len(seeds) - 1, 0))
    stats_summary = {
        "representative_run_index": int(rep_idx_final),
        "representative_seed": int(seeds[rep_idx_final]) if seeds else None,
        "paired_t_macro_f1_spkd_vs_gd": paired_seed_t_interval(spkd_macro, gd_macro),
        "paired_t_weighted_f1_spkd_vs_gd": paired_seed_t_interval(spkd_weighted, gd_weighted),
        "representative_run_bootstrap_gd": (
            stratified_multiclass_bootstrap(
                y_test, rep_gd_probs, n_resamples=syn_cfg["bootstrap_resamples"]
            )
            if rep_gd_probs is not None
            else None
        ),
        "representative_run_bootstrap_spkd": (
            stratified_multiclass_bootstrap(
                y_test, rep_spkd_probs, n_resamples=syn_cfg["bootstrap_resamples"]
            )
            if rep_spkd_probs is not None
            else None
        ),
        "representative_run_confusion_matrices": rep_confusions,
    }
    with open(out_dir / "table10_and_uncertainty.json", "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, indent=2)

    print(f"SynDelay benchmark results exported to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
