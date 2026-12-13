"""SynDelay 3-class synthetic benchmark loader and feature partition.

Implements the 80:10:10 stratified random split across Early, On-time, and Delayed classes
as described in Sections 4.5 and 5.7 of the manuscript.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


CLASS_NAMES: List[str] = ["Early", "On-time", "Delayed"]
LABEL_TO_INDEX = {
    "early": 0,
    "on-time": 1,
    "ontime": 1,
    "on time": 1,
    "delayed": 2,
    "late": 2,
}

PRIVILEGED_COLUMN_HINTS = (
    "transit",
    "dispatch",
    "ship_mode",
    "shipment",
    "carrier",
    "freight",
    "weight",
    "customs",
    "port",
    "execution",
    "weather",
    "congestion",
    "delay_cause",
    "transport",
    "stage",
    "actual_ship",
)

# Exact token exclusions (matched on identifier word boundaries, never arbitrary substrings)
EXCLUDED_TOKENS = {"id", "target", "label", "status", "class"}

# Multi-word outcome / leakage column phrases
EXCLUDED_PHRASES = (
    "actual_delivery",
    "delivery_date",
    "delay_days",
    "delivery_status",
    "delay_class",
)


@dataclass
class SynDelaySplit:
    """Stratified 80:10:10 split of SynDelay with early and privileged feature lists."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    early_features: List[str]
    privileged_features: List[str]
    early_cat_features: List[str]
    all_cat_features: List[str]
    class_names: List[str]


def _detect_target_column(df: pd.DataFrame) -> str:
    """Locate the 3-class target column in SynDelay CSV."""
    candidates = [
        "delivery_status",
        "Delivery_Status",
        "delay_class",
        "Delay_Class",
        "status",
        "Status",
        "target",
        "label",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        unique_vals = {str(v).strip().lower() for v in df[col].dropna().unique()}
        if unique_vals.issubset(set(LABEL_TO_INDEX.keys())) and len(unique_vals) == 3:
            return col
    raise ValueError(
        "Could not locate the 3-class target column in SynDelay dataset. "
        "Please pass target_col explicitly."
    )


def _encode_target(series: pd.Series) -> np.ndarray:
    """Map class labels to {0: Early, 1: On-time, 2: Delayed}."""
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype(int).to_numpy()
        uniq = sorted(np.unique(vals).tolist())
        if uniq == [0, 1, 2]:
            return vals
        mapping = {v: idx for idx, v in enumerate(uniq)}
        return np.array([mapping[v] for v in vals], dtype=int)

    mapped = series.astype(str).str.strip().str.lower().map(LABEL_TO_INDEX)
    if mapped.isna().any():
        unknown = series.loc[mapped.isna()].unique().tolist()
        raise ValueError(f"Unrecognized SynDelay class labels: {unknown}")
    return mapped.astype(int).to_numpy()


def _is_categorical_series(series: pd.Series) -> bool:
    """Check whether a pandas Series should be treated as categorical."""
    return (
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    )


def _is_excluded_column(col_name: str) -> bool:
    """Check whether a column is an ID or outcome/leakage field using token boundaries."""
    low = col_name.strip().lower()
    if any(phrase in low for phrase in EXCLUDED_PHRASES):
        return True
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", low) if tok}
    return bool(tokens & EXCLUDED_TOKENS)


def load_syndelay(
    data_path: str | Path,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    split_seed: int = 42,
    target_col: str | None = None,
    early_features: List[str] | None = None,
    privileged_features: List[str] | None = None,
) -> SynDelaySplit:
    """Load SynDelay CSV and produce a stratified 80:10:10 train/val/test split."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    df = pd.read_csv(data_path)
    tcol = target_col or _detect_target_column(df)
    df["y"] = _encode_target(df[tcol])

    if early_features is None or privileged_features is None:
        inferred_early: List[str] = []
        inferred_priv: List[str] = []
        for col in df.columns:
            if col in {tcol, "y"}:
                continue
            if _is_excluded_column(col):
                continue
            low = col.strip().lower()
            is_priv = any(p in low for p in PRIVILEGED_COLUMN_HINTS)
            if is_priv:
                inferred_priv.append(col)
            else:
                inferred_early.append(col)
        early_cols = list(early_features) if early_features is not None else inferred_early
        priv_cols = list(privileged_features) if privileged_features is not None else inferred_priv
        if early_features is not None and privileged_features is None:
            priv_cols = [c for c in priv_cols if c not in set(early_cols)]
        elif privileged_features is not None and early_features is None:
            early_cols = [c for c in early_cols if c not in set(priv_cols)]
    else:
        early_cols = list(early_features)
        priv_cols = list(privileged_features)

    all_cols = early_cols + priv_cols
    early_cat: List[str] = []
    all_cat: List[str] = []
    for col in all_cols:
        if _is_categorical_series(df[col]):
            df[col] = df[col].fillna("Missing").astype(str).str.strip().replace("", "Missing")
            all_cat.append(col)
            if col in early_cols:
                early_cat.append(col)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    train_df, temp_df = train_test_split(
        df,
        test_size=(1.0 - train_ratio),
        stratify=df["y"],
        random_state=split_seed,
    )
    rel_test = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test,
        stratify=temp_df["y"],
        random_state=split_seed,
    )

    return SynDelaySplit(
        train_df=train_df.reset_index(drop=True),
        val_df=val_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
        early_features=early_cols,
        privileged_features=priv_cols,
        early_cat_features=early_cat,
        all_cat_features=all_cat,
        class_names=CLASS_NAMES,
    )
