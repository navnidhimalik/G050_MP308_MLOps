"""Programmatic data quality audit for the seven Stage 1 problem categories."""

from __future__ import annotations

import argparse
import json
import re
from typing import Any

import pandas as pd

from .config import file_sha256, load_params, resolve_path


def detect_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str,
    corr_threshold: float,
) -> dict[str, Any]:
    """Detect columns absent at prediction time that strongly correlate with target."""
    extra_cols = [
        col
        for col in train_df.columns
        if col not in holdout_df.columns and col != target_col
    ]
    for col in extra_cols:
        if pd.api.types.is_numeric_dtype(train_df[col]):
            corr = float(train_df[col].corr(train_df[target_col]))
            if abs(corr) >= corr_threshold:
                return {"present": True, "column": col}
    return {"present": False, "column": None}


def detect_unit_mixup(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    group_col: str,
    candidate_factors: list[int],
    tolerance: float,
) -> dict[str, Any]:
    """Check whether one group recorded a numeric column in a scaled unit."""
    for col in numeric_cols:
        medians = train_df.groupby(group_col)[col].median()
        if len(medians) < 2:
            continue
        overall_median = float(medians.median())
        if overall_median == 0:
            continue
        for group_val, grp_median in medians.items():
            ratio = float(grp_median) / overall_median
            for factor in candidate_factors:
                if abs(ratio - factor) / factor <= tolerance:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": str(group_val),
                        "factor": int(factor),
                    }
                if abs(ratio - (1.0 / factor)) / (1.0 / factor) <= tolerance:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": str(group_val),
                        "factor": float(1.0 / factor),
                    }
    return {"present": False, "column": None, "group_value": None, "factor": None}


def detect_sentinel_value(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    min_repeats: int,
) -> dict[str, Any]:
    """Find impossible repeated sentinel numbers (e.g. -1, -999, 999, 9999)."""
    common_sentinels = {-9999, -999, -99, -1, 999, 9999}
    for col in numeric_cols:
        counts = train_df[col].value_counts()
        for val, count in counts.items():
            if count < min_repeats:
                continue
            if val in common_sentinels or (col == "shift_hour" and (val < 0 or val > 23)):
                num_val = int(val) if float(val).is_integer() else float(val)
                return {
                    "present": True,
                    "column": col,
                    "value": num_val,
                    "count": int(count),
                }
    return {"present": False, "column": None, "value": None, "count": None}


def detect_duplicate_rows(train_df: pd.DataFrame) -> dict[str, Any]:
    """Count exact extra duplicate rows in train.csv."""
    dup_count = int(train_df.duplicated().sum())
    return {
        "present": dup_count > 0,
        "count": dup_count if dup_count > 0 else None,
    }


def detect_stuck_sensor(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    date_col: str,
    id_col: str,
    min_run: int,
) -> dict[str, Any]:
    """Find a numeric column stuck at one constant value over a multi-day run."""
    ordered = train_df.sort_values([date_col, id_col]).reset_index(drop=True)
    dates = ordered[date_col].tolist()
    best: dict[str, Any] = {
        "present": False,
        "column": None,
        "start_date": None,
        "end_date": None,
    }
    best_len = min_run - 1

    for col in numeric_cols:
        vals = ordered[col].tolist()
        if not vals:
            continue
        cur_val = vals[0]
        cur_start = dates[0]
        cur_len = 1
        for idx in range(1, len(vals)):
            if vals[idx] == cur_val:
                cur_len += 1
            else:
                if cur_len > best_len:
                    best_len = cur_len
                    best = {
                        "present": True,
                        "column": col,
                        "start_date": str(cur_start),
                        "end_date": str(dates[idx - 1]),
                    }
                cur_val = vals[idx]
                cur_start = dates[idx]
                cur_len = 1
        if cur_len > best_len:
            best_len = cur_len
            best = {
                "present": True,
                "column": col,
                "start_date": str(cur_start),
                "end_date": str(dates[-1]),
            }
    return best


def detect_target_typos(
    train_df: pd.DataFrame,
    target_col: str,
    gap_ratio: float,
) -> dict[str, Any]:
    """Detect 10x target typos separated by a large empty gap above normal targets."""
    sorted_vals = train_df[target_col].sort_values().to_numpy()
    if len(sorted_vals) < 10:
        return {"present": False, "count": None}

    # Only a small upper-tail group sitting far above the bulk can be 10x target typos.
    start_idx = int(len(sorted_vals) * 0.85)
    upper_ratios = sorted_vals[start_idx + 1 :] / sorted_vals[start_idx:-1]
    max_rel_idx = int(upper_ratios.argmax())
    if upper_ratios[max_rel_idx] >= gap_ratio:
        typo_count = int(len(sorted_vals) - (start_idx + max_rel_idx + 1))
        return {"present": True, "count": typo_count}
    return {"present": False, "count": None}


def _normalize_category(value: Any) -> str:
    """Normalize whitespace, casing, and trailing punctuation to canonicalize labels."""
    text = str(value).strip().lower()
    text = re.sub(r"[._-]+$", "", text)
    return text


def detect_spelling_variants(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    categorical_cols: list[str],
) -> dict[str, Any]:
    """Detect text columns with dirty spelling variants compared to later.csv."""
    for col in categorical_cols:
        train_levels = set(train_df[col].dropna().astype(str).unique())
        later_levels = set(later_df[col].dropna().astype(str).unique())
        if not train_levels.issubset(later_levels):
            return {
                "present": True,
                "column": col,
                "true_levels": int(len(later_levels)),
            }
        normalized = {_normalize_category(v) for v in train_levels}
        if len(normalized) < len(train_levels):
            return {
                "present": True,
                "column": col,
                "true_levels": int(len(later_levels)),
            }
    return {"present": False, "column": None, "true_levels": None}


def run_data_audit(params_path: str | None = None) -> dict[str, Any]:
    """Run all seven data quality checks driven by params.yaml."""
    params = load_params() if params_path is None else load_params(params_path)
    train_path = resolve_path(params["data"]["train_path"])
    later_path = resolve_path(params["data"]["later_path"])
    holdout_path = resolve_path(params["data"]["holdout_path"])

    train_df = pd.read_csv(train_path)
    later_df = pd.read_csv(later_path)
    holdout_df = pd.read_csv(holdout_path)

    cols = params["columns"]
    audit_cfg = params["audit"]

    issues = {
        "leaking_column": detect_leaking_column(
            train_df, holdout_df, cols["target"], audit_cfg["leakage_corr_threshold"]
        ),
        "unit_mixup": detect_unit_mixup(
            train_df,
            cols["numeric"],
            cols["group"],
            audit_cfg["unit_mixup_candidate_factors"],
            audit_cfg["unit_mixup_tolerance"],
        ),
        "sentinel_value": detect_sentinel_value(
            train_df, cols["numeric"], audit_cfg["sentinel_min_repeats"]
        ),
        "duplicate_rows": detect_duplicate_rows(train_df),
        "stuck_sensor": detect_stuck_sensor(
            train_df,
            cols["numeric"],
            cols["date"],
            cols["id"],
            audit_cfg["stuck_sensor_min_run"],
        ),
        "target_typos": detect_target_typos(
            train_df, cols["target"], audit_cfg["target_typo_gap_ratio"]
        ),
        "spelling_variants": detect_spelling_variants(
            train_df, later_df, cols["categorical"]
        ),
    }

    return {
        "train_rows": int(len(train_df)),
        "train_sha256": file_sha256(train_path),
        "later_rows": int(len(later_df)),
        "holdout_rows": int(len(holdout_df)),
        "data_issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit MP308 train.csv for data issues.")
    parser.add_argument("--params", default=None, help="Optional path to params.yaml")
    args = parser.parse_args()
    result = run_data_audit(args.params)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
