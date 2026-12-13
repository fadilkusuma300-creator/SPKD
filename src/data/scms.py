"""SCMS Delivery History preprocessing, shipment-level recovery, and strict PO-time splitting.

Implements the data protocol described in Sections 3.1, 4.1, and 4.2 of the manuscript:
- Filters raw SCMS records to Direct Drop records with valid PO Sent to Vendor Date.
- Excludes chronological anomalies where PO Sent to Vendor Date > Delivered to Client Date.
- Recovers ASN/DN-level Weight and Freight fields via First Line Designation == "Yes".
- Constructs order-grouped temporal splits aligned to distinct PO-date boundaries:
  Warm-up, C calibration block, D distillation block, independent pilot tail, and
  M=3 outer rolling evaluation windows (T1, T2, T3).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


COL_ORDER_ID = "PO / SO #"
COL_SHIPMENT_ID = "ASN/DN #"
COL_FIRST_LINE = "First Line Designation"
COL_FULFILL_VIA = "Fulfill Via"
COL_PO_DATE = "PO Sent to Vendor Date"
COL_SCHED_DATE = "Scheduled Delivery Date"
COL_ACTUAL_DATE = "Delivered to Client Date"
COL_RECORDED_DATE = "Delivery Recorded Date"
COL_WEIGHT_RAW = "Weight (Kilograms)"
COL_FREIGHT_RAW = "Freight Cost (USD)"
COL_SHIPMENT_MODE = "Shipment Mode"
COL_LINE_VALUE = "Line Item Value"

# Early PO-time features (Student & Teacher)
EARLY_CAT_FEATURES: List[str] = [
    "Vendor",
    "Country",
    "Product Group",
    "Sub Classification",
    "Brand",
    "Dosage",
    "Dosage Form",
    "Vendor INCO Term",
]

EARLY_NUM_FEATURES: List[str] = [
    "Line Item Quantity",
    "Unit Price",
    "Line Item Value",
]

EARLY_FEATURES: List[str] = EARLY_CAT_FEATURES + EARLY_NUM_FEATURES

# Late-stage privileged features (Teacher only)
PRIV_MODE_FEATURES: List[str] = ["Shipment Mode"]
PRIV_SHIPMENT_NUM_FEATURES: List[str] = ["Weight_Num", "Freight_Num"]
PRIV_SHIPMENT_CAT_FEATURES: List[str] = ["Weight_Status", "Freight_Status"]

PRIVILEGED_CAT_FEATURES: List[str] = PRIV_MODE_FEATURES + PRIV_SHIPMENT_CAT_FEATURES
PRIVILEGED_NUM_FEATURES: List[str] = PRIV_SHIPMENT_NUM_FEATURES
PRIVILEGED_FEATURES: List[str] = (
    PRIV_MODE_FEATURES + PRIV_SHIPMENT_NUM_FEATURES + PRIV_SHIPMENT_CAT_FEATURES
)

ALL_TEACHER_CAT_FEATURES: List[str] = EARLY_CAT_FEATURES + PRIVILEGED_CAT_FEATURES
ALL_TEACHER_NUM_FEATURES: List[str] = EARLY_NUM_FEATURES + PRIVILEGED_NUM_FEATURES
ALL_TEACHER_FEATURES: List[str] = EARLY_FEATURES + PRIVILEGED_FEATURES


@dataclass
class SCMSTemporalProtocol:
    """Order-grouped strict PO-time split indices and window boundaries."""

    df: pd.DataFrame
    warmup_orders: np.ndarray
    cal_c_orders: np.ndarray
    distill_d_orders: np.ndarray
    pilot_orders: np.ndarray
    outer_test_orders: List[np.ndarray]
    cutoff_c: pd.Timestamp
    cutoff_d: pd.Timestamp
    outer_cutoffs: List[pd.Timestamp]
    summary: Dict[str, int]


def _parse_scms_date(series: pd.Series) -> pd.Series:
    """Parse SCMS date strings; non-date entries become NaT."""
    cleaned = series.astype(str).str.strip()
    invalid_tokens = {"Date Not Captured", "N/A - From RDC", "Pre-PQ Process", "nan", "None", ""}
    cleaned = cleaned.where(~cleaned.isin(invalid_tokens), np.nan)
    try:
        return pd.to_datetime(cleaned, format="mixed", errors="coerce")
    except (TypeError, ValueError):
        return pd.to_datetime(cleaned, errors="coerce")


def _parse_numeric_and_status(value: object, kind: str) -> Tuple[float, str]:
    """Separate numeric measurement from explicit SCMS operational status tokens."""
    if pd.isna(value):
        return np.nan, f"{kind}_Missing"
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return np.nan, f"{kind}_Missing"
    try:
        return float(text), "Numeric"
    except ValueError:
        return np.nan, text


def recover_shipment_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Recover ASN/DN-level Weight and Freight from 'See ASN' references.

    Rows referencing 'See ASN' inherit the numeric value or status token from the
    shipment's anchor line item (First Line Designation == 'Yes').
    """
    out = df.copy()
    is_anchor = out[COL_FIRST_LINE].astype(str).str.strip().str.lower() == "yes"
    anchor_df = out.loc[is_anchor].drop_duplicates(subset=[COL_SHIPMENT_ID], keep="first")
    weight_map = anchor_df.set_index(COL_SHIPMENT_ID)[COL_WEIGHT_RAW].to_dict()
    freight_map = anchor_df.set_index(COL_SHIPMENT_ID)[COL_FREIGHT_RAW].to_dict()

    def _resolve(row: pd.Series, col: str, lookup: Dict[object, object]) -> object:
        raw = row[col]
        if isinstance(raw, str) and raw.strip().lower().startswith("see "):
            return lookup.get(row[COL_SHIPMENT_ID], raw)
        return raw

    resolved_weight = out.apply(lambda r: _resolve(r, COL_WEIGHT_RAW, weight_map), axis=1)
    resolved_freight = out.apply(lambda r: _resolve(r, COL_FREIGHT_RAW, freight_map), axis=1)

    w_parsed = resolved_weight.apply(lambda v: _parse_numeric_and_status(v, "Weight"))
    f_parsed = resolved_freight.apply(lambda v: _parse_numeric_and_status(v, "Freight"))

    out["Weight_Num"] = [x[0] for x in w_parsed]
    out["Weight_Status"] = [x[1] for x in w_parsed]
    out["Freight_Num"] = [x[0] for x in f_parsed]
    out["Freight_Status"] = [x[1] for x in f_parsed]
    return out


def _split_orders_by_distinct_dates(
    order_dates_df: pd.DataFrame,
    target_ratios: List[float],
) -> List[np.ndarray]:
    """Partition chronologically sorted orders at distinct PO-date boundaries.

    Guarantees that all orders sharing the same PO transmission date remain in the
    same split block so consecutive blocks never overlap on PO date.
    """
    if len(target_ratios) == 1:
        return [order_dates_df[COL_ORDER_ID].to_numpy()]

    grouped = (
        order_dates_df.groupby("po_date", sort=True)[COL_ORDER_ID]
        .apply(list)
        .reset_index()
    )
    date_counts = np.array([len(x) for x in grouped[COL_ORDER_ID]], dtype=int)
    cum_counts = np.cumsum(date_counts)
    total = int(cum_counts[-1])
    n_dates = len(date_counts)

    cum_ratios = np.cumsum(target_ratios[:-1])
    cut_date_indices: List[int] = []
    prev_idx = 0
    remaining_blocks = len(target_ratios)

    for r_idx, ratio in enumerate(cum_ratios):
        target_n = ratio * total
        min_idx = prev_idx + 1
        max_idx = n_dates - (remaining_blocks - r_idx - 1)
        if min_idx >= max_idx:
            chosen = max_idx
        else:
            candidates = np.arange(min_idx, max_idx + 1)
            diffs = np.abs(cum_counts[candidates - 1] - target_n)
            chosen = int(candidates[int(np.argmin(diffs))])
        cut_date_indices.append(chosen)
        prev_idx = chosen

    boundaries = [0] + cut_date_indices + [n_dates]
    parts: List[np.ndarray] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        orders = [oid for sublist in grouped[COL_ORDER_ID].iloc[start:end] for oid in sublist]
        parts.append(np.asarray(orders))
    return parts


def load_scms_strict(
    data_path: str | Path,
    severe_delay_days: int = 14,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load SCMS Delivery History CSV and construct the strict PO-time Direct Drop cohort."""
    raw = pd.read_csv(data_path)
    summary: Dict[str, int] = {
        "raw_line_items": int(len(raw)),
        "raw_unique_orders": int(raw[COL_ORDER_ID].nunique()),
        "raw_unique_shipments": int(raw[COL_SHIPMENT_ID].nunique()),
        "direct_drop_items": int((raw[COL_FULFILL_VIA] == "Direct Drop").sum()),
        "from_rdc_items": int((raw[COL_FULFILL_VIA] == "From RDC").sum()),
    }

    df = raw.copy()
    df["po_date"] = _parse_scms_date(df[COL_PO_DATE])
    df["scheduled_date"] = _parse_scms_date(df[COL_SCHED_DATE])
    df["actual_date"] = _parse_scms_date(df[COL_ACTUAL_DATE])
    df["recorded_date"] = _parse_scms_date(df[COL_RECORDED_DATE])

    is_direct_drop = df[COL_FULFILL_VIA].astype(str).str.strip() == "Direct Drop"
    df = df.loc[is_direct_drop & df["po_date"].notna()].copy()
    summary["with_valid_po_date"] = int(len(df))

    # Recover shipment-level Weight and Freight before row-level anomaly filtering
    # so no multi-line shipment loses its anchor row (First Line Designation == 'Yes').
    df = recover_shipment_fields(df)

    has_outcome_dates = df["scheduled_date"].notna() & df["actual_date"].notna()
    po_after_delivery = has_outcome_dates & (df["po_date"] > df["actual_date"])
    summary["excluded_missing_outcome_dates"] = int((~has_outcome_dates).sum())
    summary["excluded_po_after_delivery"] = int(po_after_delivery.sum())
    df = df.loc[has_outcome_dates & (~po_after_delivery)].copy()

    # Historical outcome availability timestamp: max(Delivery Recorded Date, Delivered to Client Date)
    df["avail_date"] = df[["recorded_date", "actual_date"]].max(axis=1)

    df["delay_days"] = (df["actual_date"] - df["scheduled_date"]).dt.days.astype(float)
    df["y"] = (df["delay_days"] > 0).astype(int)
    df["is_severe"] = (df["delay_days"] > severe_delay_days).astype(int)
    df["is_mild"] = ((df["delay_days"] > 0) & (df["delay_days"] <= severe_delay_days)).astype(int)

    for col in ALL_TEACHER_CAT_FEATURES:
        df[col] = df[col].fillna("Missing").astype(str).str.strip().replace("", "Missing")
    for col in ALL_TEACHER_NUM_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(["po_date", COL_ORDER_ID, COL_SHIPMENT_ID]).reset_index(drop=True)

    summary["strict_line_items"] = int(len(df))
    summary["strict_unique_orders"] = int(df[COL_ORDER_ID].nunique())
    summary["strict_unique_shipments"] = int(df[COL_SHIPMENT_ID].nunique())
    summary["strict_delayed_items"] = int(df["y"].sum())
    summary["strict_severe_items"] = int(df["is_severe"].sum())

    return df, summary


def build_scms_temporal_protocol(
    data_path: str | Path,
    initial_history_ratio: float = 0.40,
    oof_dev_ratio: float = 0.80,
    outer_windows: int = 3,
    severe_delay_days: int = 14,
) -> SCMSTemporalProtocol:
    """Build order-grouped strict PO-time splits aligned to distinct PO-date boundaries."""
    df, summary = load_scms_strict(data_path, severe_delay_days=severe_delay_days)

    order_dates = (
        df.groupby(COL_ORDER_ID, as_index=False)["po_date"]
        .min()
        .sort_values(["po_date", COL_ORDER_ID])
        .reset_index(drop=True)
    )

    outer_share = (1.0 - initial_history_ratio) / float(outer_windows)
    top_parts = _split_orders_by_distinct_dates(
        order_dates,
        [initial_history_ratio] + [outer_share] * outer_windows,
    )
    init_orders = top_parts[0]
    outer_test_orders = top_parts[1:]

    init_df_orders = order_dates.loc[order_dates[COL_ORDER_ID].isin(init_orders)].reset_index(drop=True)
    warmup_share = oof_dev_ratio * 0.50
    c_share = oof_dev_ratio * 0.25
    d_share = oof_dev_ratio * 0.25
    pilot_share = 1.0 - oof_dev_ratio
    warmup_orders, cal_c_orders, distill_d_orders, pilot_orders = _split_orders_by_distinct_dates(
        init_df_orders,
        [warmup_share, c_share, d_share, pilot_share],
    )

    order_date_map = order_dates.set_index(COL_ORDER_ID)["po_date"]
    cutoff_c = pd.Timestamp(order_date_map.loc[cal_c_orders].min())
    cutoff_d = pd.Timestamp(order_date_map.loc[distill_d_orders].min())
    outer_cutoffs = [pd.Timestamp(order_date_map.loc[win].min()) for win in outer_test_orders]

    window_map: Dict[object, str] = {}
    for oid in warmup_orders:
        window_map[oid] = "Warmup"
    for oid in cal_c_orders:
        window_map[oid] = "C_Cal"
    for oid in distill_d_orders:
        window_map[oid] = "D_Distill"
    for oid in pilot_orders:
        window_map[oid] = "Pilot"
    for idx, win in enumerate(outer_test_orders, start=1):
        for oid in win:
            window_map[oid] = f"T{idx}"
    df["split_block"] = df[COL_ORDER_ID].map(window_map)

    return SCMSTemporalProtocol(
        df=df,
        warmup_orders=warmup_orders,
        cal_c_orders=cal_c_orders,
        distill_d_orders=distill_d_orders,
        pilot_orders=pilot_orders,
        outer_test_orders=outer_test_orders,
        cutoff_c=cutoff_c,
        cutoff_d=cutoff_d,
        outer_cutoffs=outer_cutoffs,
        summary=summary,
    )


def get_available_history_mask(
    df: pd.DataFrame,
    cutoff_time: pd.Timestamp,
    allowed_orders: np.ndarray | None = None,
) -> pd.Series:
    """Return mask of records with PO date < cutoff_time and outcome avail_date < cutoff_time."""
    mask = (df["po_date"] < cutoff_time) & (df["avail_date"] < cutoff_time)
    if allowed_orders is not None:
        mask = mask & df[COL_ORDER_ID].isin(allowed_orders)
    return mask
