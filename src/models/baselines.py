"""Deployable early-feature baselines and rolling-window baseline runner.

Includes Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, and FT-Transformer,
configured with dynamic class-imbalance weighting computed strictly from each historical
training pool's hard-label distribution and leak-free temporal early stopping.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data.scms import COL_ORDER_ID, SCMSTemporalProtocol, get_available_history_mask
from src.models.calibration import StudentLogisticCalibrator
from src.models.ft_transformer import FTTransformerClassifier


def compute_dynamic_pos_weight(y: np.ndarray) -> float:
    """Compute negative-to-positive ratio dynamically from available hard labels."""
    y_arr = np.asarray(y, dtype=int)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    if n_pos == 0 or n_neg == 0:
        return 1.0
    return float(n_neg / n_pos)


def compute_sample_class_weights(y: np.ndarray) -> np.ndarray:
    """Assign omega(y_i): dynamic pos_weight for y_i=1 and 1.0 for y_i=0."""
    pos_w = compute_dynamic_pos_weight(y)
    return np.where(np.asarray(y, dtype=int) == 1, pos_w, 1.0).astype(float)


def split_chronological_early_stop(
    hist_df: pd.DataFrame,
    val_fraction: float = 0.15,
    exclude_val_blocks: Sequence[str] = ("Pilot",),
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Carve a chronological early-stopping slice strictly inside historical orders.

    Orders belonging to ``exclude_val_blocks`` (by default the independent Pilot tail)
    are never selected for early stopping or model selection; they remain solely in
    the training pool when present as completed history.
    """
    if COL_ORDER_ID not in hist_df.columns or "po_date" not in hist_df.columns:
        return hist_df, None

    if "split_block" in hist_df.columns and exclude_val_blocks:
        eligible_df = hist_df.loc[~hist_df["split_block"].isin(exclude_val_blocks)]
    else:
        eligible_df = hist_df

    order_dates = (
        eligible_df.groupby(COL_ORDER_ID, as_index=False)["po_date"]
        .min()
        .sort_values(["po_date", COL_ORDER_ID])
    )
    if len(order_dates) < 20:
        return hist_df, None

    n_val = max(1, int(round(len(order_dates) * val_fraction)))
    val_orders = order_dates[COL_ORDER_ID].iloc[-n_val:].to_numpy()
    val_mask = hist_df[COL_ORDER_ID].isin(val_orders)
    va_sub = hist_df.loc[val_mask]
    # Enforce strict temporal ordering: training orders must precede the validation slice
    # so later completed blocks (e.g., Pilot at T1) never train a model early-stopped on earlier orders.
    va_start = va_sub["po_date"].min()
    tr_sub = hist_df.loc[(~val_mask) & (hist_df["po_date"] < va_start)]

    if len(tr_sub) == 0 or tr_sub["y"].nunique() < 2 or va_sub["y"].nunique() < 2:
        return hist_df, None
    return tr_sub, va_sub


def _build_sklearn_preprocessor(
    cat_features: List[str],
    num_features: List[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_features),
            ("cat", Pipeline(cat_steps), cat_features),
        ],
        remainder="drop",
    )


def fit_predict_binary_baseline(
    model_name: str,
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    eval_df: pd.DataFrame,
    cat_features: List[str],
    num_features: List[str],
    seed: int,
    catboost_cfg: Dict[str, Any],
    ft_cfg: Optional[Dict[str, Any]] = None,
    val_df: Optional[pd.DataFrame] = None,
    y_val: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Train a binary baseline on historical training data and return positive-class probabilities."""
    features = cat_features + num_features
    pos_weight = compute_dynamic_pos_weight(y_train)
    es_rounds = int(catboost_cfg.get("early_stopping_rounds", 80))
    use_es = val_df is not None and y_val is not None and len(np.unique(y_val)) > 1

    if model_name == "logistic_regression":
        pipe = Pipeline(
            [
                ("prep", _build_sklearn_preprocessor(cat_features, num_features, scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        class_weight={0: 1.0, 1: pos_weight},
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
        pipe.fit(train_df[features], y_train)
        return pipe.predict_proba(eval_df[features])[:, 1]

    if model_name == "random_forest":
        pipe = Pipeline(
            [
                ("prep", _build_sklearn_preprocessor(cat_features, num_features, scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_depth=12,
                        min_samples_leaf=5,
                        class_weight={0: 1.0, 1: pos_weight},
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe.fit(train_df[features], y_train)
        return pipe.predict_proba(eval_df[features])[:, 1]

    if model_name == "xgboost":
        prep = _build_sklearn_preprocessor(cat_features, num_features, scale_numeric=False)
        X_tr = prep.fit_transform(train_df[features])
        X_ev = prep.transform(eval_df[features])
        clf = XGBClassifier(
            n_estimators=catboost_cfg.get("iterations", 1000),
            max_depth=6,
            learning_rate=0.035,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=6.0,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=-1,
            early_stopping_rounds=es_rounds if use_es else None,
        )
        if use_es:
            X_va = prep.transform(val_df[features])
            clf.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)
        else:
            clf.fit(X_tr, y_train, verbose=False)
        return clf.predict_proba(X_ev)[:, 1]

    if model_name == "lightgbm":
        prep = _build_sklearn_preprocessor(cat_features, num_features, scale_numeric=False)
        X_tr = prep.fit_transform(train_df[features])
        X_ev = prep.transform(eval_df[features])
        clf = lgb.LGBMClassifier(
            n_estimators=catboost_cfg.get("iterations", 1000),
            num_leaves=31,
            learning_rate=0.035,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=6.0,
            scale_pos_weight=pos_weight,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        if use_es:
            X_va = prep.transform(val_df[features])
            clf.fit(
                X_tr,
                y_train,
                eval_set=[(X_va, y_val)],
                eval_metric="average_precision",
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
        else:
            clf.fit(X_tr, y_train)
        return clf.predict_proba(X_ev)[:, 1]

    if model_name == "catboost":
        model = fit_catboost_binary(
            train_df=train_df,
            y_train=y_train,
            cat_features=cat_features,
            num_features=num_features,
            seed=seed,
            catboost_cfg=catboost_cfg,
            val_df=val_df,
            y_val=y_val,
        )
        ev_pool = Pool(eval_df[features], cat_features=cat_features)
        return model.predict_proba(ev_pool)[:, 1]

    if model_name == "ft_transformer":
        cfg = ft_cfg or {}
        ft = FTTransformerClassifier(
            cat_features=cat_features,
            num_features=num_features,
            n_classes=2,
            d_token=cfg.get("d_token", 64),
            n_layers=cfg.get("n_layers", 3),
            n_heads=cfg.get("n_heads", 4),
            dropout=cfg.get("dropout", 0.15),
            lr=cfg.get("lr", 1e-3),
            weight_decay=cfg.get("weight_decay", 1e-4),
            batch_size=cfg.get("batch_size", 256),
            max_epochs=cfg.get("max_epochs", 60),
            patience=cfg.get("patience", 10),
            seed=seed,
        )
        ft.fit(train_df, y_train, val_df=val_df, y_val=y_val)
        return ft.predict_proba(eval_df)[:, 1]

    raise ValueError(f"Unsupported binary baseline: {model_name}")


def fit_catboost_binary(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    cat_features: List[str],
    num_features: List[str],
    seed: int,
    catboost_cfg: Dict[str, Any],
    val_df: Optional[pd.DataFrame] = None,
    y_val: Optional[np.ndarray] = None,
) -> CatBoostClassifier:
    """Fit standard binary CatBoost classifier with dynamic positive-class weighting."""
    features = cat_features + num_features
    sample_weight = compute_sample_class_weights(y_train)
    train_pool = Pool(
        train_df[features], label=y_train, cat_features=cat_features, weight=sample_weight
    )

    params = dict(
        iterations=catboost_cfg.get("iterations", 1000),
        depth=catboost_cfg.get("depth", 7),
        learning_rate=catboost_cfg.get("learning_rate", 0.035),
        l2_leaf_reg=catboost_cfg.get("l2_leaf_reg", 6.0),
        loss_function="Logloss",
        eval_metric="PRAUC",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    model = CatBoostClassifier(**params)
    if val_df is not None and y_val is not None and len(np.unique(y_val)) > 1:
        val_pool = Pool(val_df[features], label=y_val, cat_features=cat_features)
        model.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=catboost_cfg.get("early_stopping_rounds", 80),
            use_best_model=True,
        )
    else:
        model.fit(train_pool)
    return model


def run_early_baseline_across_windows(
    protocol: SCMSTemporalProtocol,
    model_name: str,
    seed: int,
    catboost_cfg: Dict[str, Any],
    ft_cfg: Dict[str, Any],
    cat_features: List[str],
    num_features: List[str],
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Run a deployable baseline across M=3 outer windows with leak-free OOF calibration."""
    df = protocol.df
    warmup_df = df.loc[get_available_history_mask(df, protocol.cutoff_c, protocol.warmup_orders)]
    c_df = df.loc[df[COL_ORDER_ID].isin(protocol.cal_c_orders)]
    d_df = df.loc[df[COL_ORDER_ID].isin(protocol.distill_d_orders)]

    wu_tr, wu_va = split_chronological_early_stop(warmup_df)
    p_c = fit_predict_binary_baseline(
        model_name,
        wu_tr,
        wu_tr["y"].to_numpy(),
        c_df,
        cat_features,
        num_features,
        seed,
        catboost_cfg,
        ft_cfg,
        val_df=wu_va,
        y_val=wu_va["y"].to_numpy() if wu_va is not None else None,
    )

    uses_early_stop = model_name not in {"logistic_regression", "random_forest"}
    cd_orders = np.concatenate([protocol.warmup_orders, protocol.cal_c_orders])
    d_hist = df.loc[get_available_history_mask(df, protocol.cutoff_d, cd_orders)]
    d_tr, d_va = split_chronological_early_stop(d_hist) if uses_early_stop else (d_hist, None)
    p_d = fit_predict_binary_baseline(
        model_name,
        d_tr,
        d_tr["y"].to_numpy(),
        d_df,
        cat_features,
        num_features,
        seed,
        catboost_cfg,
        ft_cfg,
        val_df=d_va,
        y_val=d_va["y"].to_numpy() if d_va is not None else None,
    )

    oof_p = pd.Series(np.nan, index=df.index, dtype=float)
    oof_p.loc[c_df.index] = p_c
    oof_p.loc[d_df.index] = p_d

    window_probs: List[np.ndarray] = []
    val_y_first = np.array([], dtype=int)
    val_p_first = np.array([], dtype=float)

    for w_idx, (test_orders, tau_m) in enumerate(
        zip(protocol.outer_test_orders, protocol.outer_cutoffs)
    ):
        hist_df = df.loc[get_available_history_mask(df, tau_m)]
        test_df = df.loc[df[COL_ORDER_ID].isin(test_orders)]
        h_tr, h_va = split_chronological_early_stop(hist_df) if uses_early_stop else (hist_df, None)

        raw_p = fit_predict_binary_baseline(
            model_name,
            h_tr,
            h_tr["y"].to_numpy(),
            test_df,
            cat_features,
            num_features,
            seed,
            catboost_cfg,
            ft_cfg,
            val_df=h_va,
            y_val=h_va["y"].to_numpy() if h_va is not None else None,
        )

        cal_mask = oof_p.notna() & (df["avail_date"] < tau_m) & (df["split_block"] != "Pilot")
        cal_p = oof_p.loc[cal_mask].to_numpy(dtype=float)
        cal_y = df.loc[cal_mask, "y"].to_numpy(dtype=int)
        calibrator = StudentLogisticCalibrator().fit(cal_p, cal_y)
        cal_test_p = calibrator.transform(raw_p)

        if w_idx == 0:
            val_y_first = cal_y
            val_p_first = calibrator.transform(cal_p)

        oof_p.loc[test_df.index] = raw_p
        window_probs.append(cal_test_p)

    return window_probs, val_y_first, val_p_first
