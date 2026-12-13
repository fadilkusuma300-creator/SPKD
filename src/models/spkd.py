"""Stage-Privileged Knowledge Distillation (SPKD) and mechanism controls.

Implements:
1. Binary normalized entropy weighting:
       H(q_i^T) = -q_i^T ln(q_i^T) - (1 - q_i^T) ln(1 - q_i^T)
       w_i = alpha_max * [1 - H(q_i^T) / ln(2)]^gamma
2. Sample-wise label fusion with hard-label-only dynamic class weighting omega(y_i):
       y_tilde_i = (1 - w_i) * y_i + w_i * q_i^T
       L^S = -sum_i omega(y_i) * [y_tilde_i ln(p_i^S) + (1 - y_tilde_i) ln(1 - p_i^S)]
3. Strict PO-time C/D calibration isolation and M=3 outer rolling evaluation for SCMS,
   covering all mechanism controls in Table 8.
4. 3-class One-vs-Rest (OvR) SPKD for SynDelay with ln(C)-normalized entropy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from catboost import CatBoost, CatBoostClassifier, Pool
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

from src.data.scms import (
    ALL_TEACHER_CAT_FEATURES,
    ALL_TEACHER_NUM_FEATURES,
    COL_ORDER_ID,
    EARLY_CAT_FEATURES,
    EARLY_NUM_FEATURES,
    SCMSTemporalProtocol,
    get_available_history_mask,
)
from src.models.baselines import (
    compute_dynamic_pos_weight,
    fit_catboost_binary,
    split_chronological_early_stop,
)
from src.models.calibration import (
    StudentLogisticCalibrator,
    TeacherBiasCalibrator,
    multiclass_temperature_scale,
)


EPS = 1e-6


def binary_normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute binary entropy normalized by ln(2) in [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1.0 - EPS)
    h = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return np.clip(h / np.log(2.0), 0.0, 1.0)


def multiclass_normalized_entropy(probs: np.ndarray) -> np.ndarray:
    """Compute C-class entropy normalized by ln(C) in [0, 1]."""
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    n_classes = p.shape[1]
    h = -np.sum(p * np.log(p), axis=1)
    return np.clip(h / np.log(float(n_classes)), 0.0, 1.0)


def compute_entropy_weights(
    calibrated_probs: np.ndarray,
    alpha_max: float = 0.70,
    gamma: float = 1.0,
) -> np.ndarray:
    """Compute sample-wise SPKD distillation weights w_i."""
    if calibrated_probs.ndim == 1:
        h_norm = binary_normalized_entropy(calibrated_probs)
    else:
        h_norm = multiclass_normalized_entropy(calibrated_probs)
    return float(alpha_max) * np.power(np.clip(1.0 - h_norm, 0.0, 1.0), float(gamma))


def fit_soft_target_catboost(
    train_df: pd.DataFrame,
    y_soft: np.ndarray,
    y_hard: np.ndarray,
    cat_features: List[str],
    num_features: List[str],
    seed: int,
    catboost_cfg: Dict[str, Any],
    val_df: Optional[pd.DataFrame] = None,
    y_val: Optional[np.ndarray] = None,
) -> CatBoost:
    """Fit CatBoost student on continuous soft targets y_tilde in [0, 1].

    Uses CrossEntropy loss with sample weights determined solely by hard labels omega(y_i).
    When an early-stopping validation set is supplied, the same positive-class weight is
    applied to ``val_pool`` so training and validation optimize the identical objective.
    """
    features = cat_features + num_features
    y_soft_clipped = np.clip(np.asarray(y_soft, dtype=float), 0.0, 1.0)
    y_hard_arr = np.asarray(y_hard, dtype=int)
    pos_w = compute_dynamic_pos_weight(y_hard_arr)
    sample_weight = np.where(y_hard_arr == 1, pos_w, 1.0).astype(float)

    train_pool = Pool(
        train_df[features],
        label=y_soft_clipped,
        cat_features=cat_features,
        weight=sample_weight,
    )

    model = CatBoost(
        params={
            "iterations": catboost_cfg.get("iterations", 1000),
            "depth": catboost_cfg.get("depth", 7),
            "learning_rate": catboost_cfg.get("learning_rate", 0.035),
            "l2_leaf_reg": catboost_cfg.get("l2_leaf_reg", 6.0),
            "loss_function": "CrossEntropy",
            "eval_metric": "CrossEntropy",
            "random_seed": seed,
            "verbose": False,
            "allow_writing_files": False,
        }
    )
    if val_df is not None and y_val is not None and len(val_df) > 0:
        y_val_arr = np.asarray(y_val, dtype=float)
        val_weight = np.where(y_val_arr >= 0.5, pos_w, 1.0).astype(float)
        val_pool = Pool(
            val_df[features],
            label=y_val_arr,
            cat_features=cat_features,
            weight=val_weight,
        )
        model.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=catboost_cfg.get("early_stopping_rounds", 80),
            use_best_model=True,
        )
    else:
        model.fit(train_pool)
    return model


def predict_soft_target_proba(
    model: CatBoost,
    df: pd.DataFrame,
    cat_features: List[str],
    num_features: List[str],
) -> np.ndarray:
    """Return predicted probabilities in (0, 1) from a CrossEntropy CatBoost model."""
    pool = Pool(df[cat_features + num_features], cat_features=cat_features)
    raw_margin = model.predict(pool, prediction_type="RawFormulaVal")
    return np.asarray(expit(raw_margin), dtype=float)


@dataclass
class SCMSOuterRunResult:
    """Collected out-of-time predictions across M=3 outer windows for one seed."""

    window_dfs: List[pd.DataFrame]
    student_probs: List[np.ndarray]
    teacher_probs: List[np.ndarray]
    val_oof_y: np.ndarray
    val_oof_probs: np.ndarray
    teacher_val_oof_y: np.ndarray
    teacher_val_oof_probs: np.ndarray


def _shuffle_weights_within_block_and_class(
    weights: np.ndarray,
    block_ids: np.ndarray,
    y_hard: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Permute weights strictly within identical OOF time block and hard-label class."""
    rng = np.random.default_rng(seed)
    shuffled = weights.copy()
    for blk in np.unique(block_ids):
        for cls in (0, 1):
            idx = np.where((block_ids == blk) & (y_hard == cls))[0]
            if len(idx) > 1:
                shuffled[idx] = rng.permutation(shuffled[idx])
    return shuffled


def run_scms_distillation_method(
    protocol: SCMSTemporalProtocol,
    method: str,
    seed: int,
    catboost_cfg: Dict[str, Any],
    temperature: float = 1.5,
    alpha_max: float = 0.70,
    gamma: float = 1.0,
    gd_fixed_weight: float = 0.35,
) -> SCMSOuterRunResult:
    """Execute an SCMS distillation or control variant under strict PO-time rolling windows.

    Supported methods:
        - "spkd": Full Stage-Privileged Knowledge Distillation (C/D isolation + entropy weights)
        - "gd": Fixed-weight Generalized Distillation
        - "matched_mean_gd": Fixed-weight GD matched to SPKD's exact mean distillation weight
        - "shuffled_weight": SPKD weights permuted within identical OOF block and hard class
        - "spkd_no_hard_labels": Pure teacher soft targets on samples with valid temporal OOF predictions
        - "same_feature_self_distill": Early-only teacher with fixed weight
        - "early_teacher_entropy": Early-only teacher with entropy weighting
        - "ordinary_cross_fitting": Non-temporal 5-fold cross-fitting diagnostic (not deployable)
    """
    df = protocol.df
    use_privileged_teacher = method not in {"same_feature_self_distill", "early_teacher_entropy"}
    teacher_cat = ALL_TEACHER_CAT_FEATURES if use_privileged_teacher else EARLY_CAT_FEATURES
    teacher_num = ALL_TEACHER_NUM_FEATURES if use_privileged_teacher else EARLY_NUM_FEATURES
    teacher_feats = teacher_cat + teacher_num
    early_feats = EARLY_CAT_FEATURES + EARLY_NUM_FEATURES

    # Step 1: Initial OOF Teacher training (Warm-up -> C & D) with C/D calibration isolation
    warmup_avail_mask = get_available_history_mask(df, protocol.cutoff_c, protocol.warmup_orders)
    warmup_df = df.loc[warmup_avail_mask]
    c_df = df.loc[df[COL_ORDER_ID].isin(protocol.cal_c_orders)]
    d_df = df.loc[df[COL_ORDER_ID].isin(protocol.distill_d_orders)]

    wu_tr, wu_va = split_chronological_early_stop(warmup_df)
    init_teacher = fit_catboost_binary(
        train_df=wu_tr,
        y_train=wu_tr["y"].to_numpy(),
        cat_features=teacher_cat,
        num_features=teacher_num,
        seed=seed,
        catboost_cfg=catboost_cfg,
        val_df=wu_va,
        y_val=wu_va["y"].to_numpy() if wu_va is not None else None,
    )
    p_c_raw = init_teacher.predict_proba(Pool(c_df[teacher_feats], cat_features=teacher_cat))[:, 1]
    p_d_raw = init_teacher.predict_proba(Pool(d_df[teacher_feats], cat_features=teacher_cat))[:, 1]

    # Estimate teacher calibration bias ONLY on C-block records available before D starts
    c_avail_before_d = (c_df["avail_date"] < protocol.cutoff_d).to_numpy()
    init_t_cal = TeacherBiasCalibrator(temperature=temperature).fit(
        p_c_raw[c_avail_before_d], c_df["y"].to_numpy()[c_avail_before_d]
    )
    q_d_cal = init_t_cal.transform(p_d_raw)

    oof_teacher_q = pd.Series(np.nan, index=df.index, dtype=float)
    oof_teacher_q.loc[d_df.index] = q_d_cal

    # Validation OOF teacher predictions available before T1 (for leak-free Teacher F1 threshold)
    d_avail_before_t1 = (d_df["avail_date"] < protocol.outer_cutoffs[0]).to_numpy()
    teacher_val_oof_y = d_df["y"].to_numpy(dtype=int)[d_avail_before_t1]
    teacher_val_oof_probs = q_d_cal[d_avail_before_t1]

    # Step 2: Initial Student OOF predictions (C and D) for leak-free Student calibration
    c_student = fit_catboost_binary(
        train_df=wu_tr,
        y_train=wu_tr["y"].to_numpy(),
        cat_features=EARLY_CAT_FEATURES,
        num_features=EARLY_NUM_FEATURES,
        seed=seed,
        catboost_cfg=catboost_cfg,
        val_df=wu_va,
        y_val=wu_va["y"].to_numpy() if wu_va is not None else None,
    )
    p_s_c_oof = c_student.predict_proba(Pool(c_df[early_feats], cat_features=EARLY_CAT_FEATURES))[:, 1]

    cd_hist_orders = np.concatenate([protocol.warmup_orders, protocol.cal_c_orders])
    d_student_hist = df.loc[get_available_history_mask(df, protocol.cutoff_d, cd_hist_orders)]
    d_tr, d_va = split_chronological_early_stop(d_student_hist)
    d_student = fit_catboost_binary(
        train_df=d_tr,
        y_train=d_tr["y"].to_numpy(),
        cat_features=EARLY_CAT_FEATURES,
        num_features=EARLY_NUM_FEATURES,
        seed=seed,
        catboost_cfg=catboost_cfg,
        val_df=d_va,
        y_val=d_va["y"].to_numpy() if d_va is not None else None,
    )
    p_s_d_oof = d_student.predict_proba(Pool(d_df[early_feats], cat_features=EARLY_CAT_FEATURES))[:, 1]

    oof_student_p = pd.Series(np.nan, index=df.index, dtype=float)
    oof_student_p.loc[c_df.index] = p_s_c_oof
    oof_student_p.loc[d_df.index] = p_s_d_oof

    # Step 3: M=3 Outer Rolling Evaluation Windows (T1, T2, T3)
    window_dfs: List[pd.DataFrame] = []
    student_probs_list: List[np.ndarray] = []
    teacher_probs_list: List[np.ndarray] = []
    val_oof_y_final = np.array([], dtype=int)
    val_oof_p_final = np.array([], dtype=float)

    for win_idx, (test_orders, tau_m) in enumerate(
        zip(protocol.outer_test_orders, protocol.outer_cutoffs)
    ):
        hist_df = df.loc[get_available_history_mask(df, tau_m)].copy()
        test_df = df.loc[df[COL_ORDER_ID].isin(test_orders)].copy()

        t_tr, t_va = split_chronological_early_stop(hist_df)
        outer_teacher = fit_catboost_binary(
            train_df=t_tr,
            y_train=t_tr["y"].to_numpy(),
            cat_features=teacher_cat,
            num_features=teacher_num,
            seed=seed,
            catboost_cfg=catboost_cfg,
            val_df=t_va,
            y_val=t_va["y"].to_numpy() if t_va is not None else None,
        )
        p_test_teacher_raw = outer_teacher.predict_proba(
            Pool(test_df[teacher_feats], cat_features=teacher_cat)
        )[:, 1]
        q_test_teacher = init_t_cal.transform(p_test_teacher_raw)

        y_hard = hist_df["y"].to_numpy(dtype=float)
        if method == "ordinary_cross_fitting":
            q_hist = np.full(len(hist_df), np.nan, dtype=float)
            n_pos_hist = int(np.sum(hist_df["y"].to_numpy() == 1))
            n_splits = min(5, max(2, n_pos_hist))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for tr_i, va_i in skf.split(hist_df, hist_df["y"].to_numpy()):
                fold_t = fit_catboost_binary(
                    train_df=hist_df.iloc[tr_i],
                    y_train=hist_df["y"].to_numpy()[tr_i],
                    cat_features=teacher_cat,
                    num_features=teacher_num,
                    seed=seed,
                    catboost_cfg=catboost_cfg,
                )
                p_va = fold_t.predict_proba(
                    Pool(hist_df.iloc[va_i][teacher_feats], cat_features=teacher_cat)
                )[:, 1]
                q_hist[va_i] = init_t_cal.transform(p_va)
            has_soft = ~np.isnan(q_hist)
        else:
            q_hist = oof_teacher_q.loc[hist_df.index].to_numpy(dtype=float)
            has_soft = ~np.isnan(q_hist)

        weights = np.zeros(len(hist_df), dtype=float)
        if np.any(has_soft):
            spkd_w = compute_entropy_weights(q_hist[has_soft], alpha_max=alpha_max, gamma=gamma)
            if method in {"spkd", "early_teacher_entropy", "ordinary_cross_fitting"}:
                weights[has_soft] = spkd_w
            elif method in {"gd", "same_feature_self_distill"}:
                weights[has_soft] = float(gd_fixed_weight)
            elif method == "matched_mean_gd":
                weights[has_soft] = float(np.mean(spkd_w))
            elif method == "shuffled_weight":
                weights[has_soft] = _shuffle_weights_within_block_and_class(
                    weights=spkd_w,
                    block_ids=hist_df["split_block"].to_numpy()[has_soft],
                    y_hard=hist_df["y"].to_numpy()[has_soft],
                    seed=seed + win_idx,
                )
            elif method == "spkd_no_hard_labels":
                weights[has_soft] = 1.0
            else:
                raise ValueError(f"Unknown distillation method: {method}")

        q_filled = np.where(has_soft, q_hist, y_hard)
        y_fused = (1.0 - weights) * y_hard + weights * q_filled

        # Train Student on early features only; Pilot records never enter early-stopping val_df
        s_tr, s_va = split_chronological_early_stop(hist_df)
        if s_va is not None:
            tr_mask = hist_df.index.isin(s_tr.index)
            student_model = fit_soft_target_catboost(
                train_df=s_tr,
                y_soft=y_fused[tr_mask],
                y_hard=s_tr["y"].to_numpy(),
                cat_features=EARLY_CAT_FEATURES,
                num_features=EARLY_NUM_FEATURES,
                seed=seed,
                catboost_cfg=catboost_cfg,
                val_df=s_va,
                y_val=s_va["y"].to_numpy(),
            )
        else:
            student_model = fit_soft_target_catboost(
                train_df=hist_df,
                y_soft=y_fused,
                y_hard=hist_df["y"].to_numpy(),
                cat_features=EARLY_CAT_FEATURES,
                num_features=EARLY_NUM_FEATURES,
                seed=seed,
                catboost_cfg=catboost_cfg,
            )

        p_test_student_raw = predict_soft_target_proba(
            student_model, test_df, EARLY_CAT_FEATURES, EARLY_NUM_FEATURES
        )

        # Independent Student logistic calibrator (Pilot tail strictly excluded)
        cal_mask = (
            oof_student_p.notna()
            & (df["avail_date"] < tau_m)
            & (df["split_block"] != "Pilot")
        )
        cal_p = oof_student_p.loc[cal_mask].to_numpy(dtype=float)
        cal_y = df.loc[cal_mask, "y"].to_numpy(dtype=int)

        s_cal = StudentLogisticCalibrator().fit(cal_p, cal_y)
        q_test_student = s_cal.transform(p_test_student_raw)

        if win_idx == 0:
            val_oof_y_final = cal_y
            val_oof_p_final = s_cal.transform(cal_p)

        oof_student_p.loc[test_df.index] = p_test_student_raw
        oof_teacher_q.loc[test_df.index] = q_test_teacher

        window_dfs.append(test_df)
        student_probs_list.append(q_test_student)
        teacher_probs_list.append(q_test_teacher)

    return SCMSOuterRunResult(
        window_dfs=window_dfs,
        student_probs=student_probs_list,
        teacher_probs=teacher_probs_list,
        val_oof_y=val_oof_y_final,
        val_oof_probs=val_oof_p_final,
        teacher_val_oof_y=teacher_val_oof_y,
        teacher_val_oof_probs=teacher_val_oof_probs,
    )


def run_syndelay_multiclass_distillation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    early_features: List[str],
    privileged_features: List[str],
    early_cat_features: List[str],
    all_cat_features: List[str],
    method: str,
    seed: int,
    catboost_cfg: Dict[str, Any],
    temperature: float = 1.5,
    alpha_max: float = 0.70,
    gamma: float = 1.0,
    gd_fixed_weight: float = 0.35,
    n_folds: int = 5,
) -> np.ndarray:
    """Run 3-class SynDelay models (early_student, privileged_teacher, gd, spkd)."""
    n_classes = 3
    all_features = early_features + privileged_features
    early_num_features = [c for c in early_features if c not in early_cat_features]
    y_train = train_df["y"].to_numpy(dtype=int)
    y_val = val_df["y"].to_numpy(dtype=int)

    def _fit_multiclass_cb(
        tr: pd.DataFrame,
        va: pd.DataFrame,
        feats: List[str],
        cats: List[str],
        s: int,
    ) -> CatBoostClassifier:
        cb = CatBoostClassifier(
            iterations=catboost_cfg.get("iterations", 1000),
            depth=catboost_cfg.get("depth", 7),
            learning_rate=catboost_cfg.get("learning_rate", 0.035),
            l2_leaf_reg=catboost_cfg.get("l2_leaf_reg", 6.0),
            loss_function="MultiClass",
            auto_class_weights="Balanced",
            random_seed=s,
            verbose=False,
            allow_writing_files=False,
        )
        cb.fit(
            Pool(tr[feats], label=tr["y"].to_numpy(dtype=int), cat_features=cats),
            eval_set=Pool(va[feats], label=va["y"].to_numpy(dtype=int), cat_features=cats),
            early_stopping_rounds=catboost_cfg.get("early_stopping_rounds", 80),
            use_best_model=True,
        )
        return cb

    if method == "early_student":
        model = _fit_multiclass_cb(train_df, val_df, early_features, early_cat_features, seed)
        return model.predict_proba(Pool(test_df[early_features], cat_features=early_cat_features))

    if method == "privileged_teacher":
        model = _fit_multiclass_cb(train_df, val_df, all_features, all_cat_features, seed)
        return model.predict_proba(Pool(test_df[all_features], cat_features=all_cat_features))

    oof_probs = np.zeros((len(train_df), n_classes), dtype=float)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold_idx, (tr_i, va_i) in enumerate(skf.split(train_df, y_train)):
        fold_teacher = _fit_multiclass_cb(
            train_df.iloc[tr_i],
            val_df,
            all_features,
            all_cat_features,
            seed + fold_idx,
        )
        oof_probs[va_i] = fold_teacher.predict_proba(
            Pool(train_df.iloc[va_i][all_features], cat_features=all_cat_features)
        )

    q_teacher = multiclass_temperature_scale(oof_probs, temperature=temperature)
    if method == "spkd":
        weights = compute_entropy_weights(q_teacher, alpha_max=alpha_max, gamma=gamma)
    elif method == "gd":
        weights = np.full(len(train_df), float(gd_fixed_weight), dtype=float)
    else:
        raise ValueError(f"Unsupported SynDelay method: {method}")

    test_probs = np.zeros((len(test_df), n_classes), dtype=float)
    for cls in range(n_classes):
        y_bin_tr = (y_train == cls).astype(float)
        y_bin_va = (y_val == cls).astype(float)
        y_soft_c = (1.0 - weights) * y_bin_tr + weights * q_teacher[:, cls]

        ovr_student = fit_soft_target_catboost(
            train_df=train_df,
            y_soft=y_soft_c,
            y_hard=y_bin_tr.astype(int),
            cat_features=early_cat_features,
            num_features=early_num_features,
            seed=seed + 100 * cls,
            catboost_cfg=catboost_cfg,
            val_df=val_df,
            y_val=y_bin_va,
        )
        test_probs[:, cls] = predict_soft_target_proba(
            ovr_student, test_df, early_cat_features, early_num_features
        )

    row_sums = np.maximum(np.sum(test_probs, axis=1, keepdims=True), EPS)
    return test_probs / row_sums
