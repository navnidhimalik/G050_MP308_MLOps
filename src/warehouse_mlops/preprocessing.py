"""Data cleaning, validation, and sklearn preprocessing pipeline for Group G050 (MP308)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_MISSING_TEXT_TOKENS = {"", "nan", "none", "null", "na", "n/a"}


def load_params(path: str | Path = "params.yaml") -> dict:
    """Load project configuration from params.yaml using yaml.safe_load."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _normalize_text_series(
    series: pd.Series,
    *,
    lowercase: bool = True,
    titlecase: bool = False,
    aliases: dict[str, str] | None = None,
) -> pd.Series:
    """Normalize text categories while keeping missing and blank values as NaN."""
    missing_mask = series.isna()
    text = series.astype(str).str.strip()
    text = text.mask(missing_mask | text.str.lower().isin(_MISSING_TEXT_TOKENS), np.nan)

    valid = text.notna()
    if not valid.any():
        return text.astype(object)

    if lowercase:
        text.loc[valid] = text.loc[valid].str.lower()
    if aliases:
        normalized_aliases = {str(k).strip().lower(): str(v).strip() for k, v in aliases.items()}
        lowered = text.loc[valid].str.lower()
        text.loc[valid] = lowered.replace(normalized_aliases)

    # Strip trailing punctuation typos (e.g. "ambient." -> "ambient") after explicit aliases
    text.loc[valid] = text.loc[valid].str.replace(r"[._-]+$", "", regex=True).str.strip()
    text = text.mask(text.isin(_MISSING_TEXT_TOKENS), np.nan)

    valid = text.notna()
    if titlecase and valid.any():
        text.loc[valid] = text.loc[valid].str.title()

    return text


def validate_dataframe(
    df: pd.DataFrame, params: dict, *, require_target: bool = False
) -> None:
    """Validate non-empty input and presence of configured feature/target columns."""
    if df.empty:
        raise ValueError("Input dataframe is empty")

    required = list(get_feature_columns(params))
    if require_target:
        required.append(params["features"]["target"])

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def clean_dataframe(
    df: pd.DataFrame, params: dict, *, is_training: bool = True
) -> pd.DataFrame:
    """Apply reproducible cleaning rules derived from Stage 1 audit."""
    cleaned = df.copy()
    cleaning_cfg = params.get("cleaning", {})
    numeric_cols = params.get("features", {}).get("numeric", [])
    target_col = params.get("features", {}).get("target")

    if is_training and cleaning_cfg.get("drop_duplicates", True):
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Remove post-event leaking columns (e.g. pick_time_from_scanner)
    for col in cleaning_cfg.get("leaking_columns", []):
        if col in cleaned.columns:
            cleaned = cleaned.drop(columns=[col])

    # Normalize spelling variants in zone_type and shift without turning NaN into "nan"
    if "zone_type" in cleaned.columns:
        aliases = cleaning_cfg.get("zone_type_aliases", {})
        cleaned["zone_type"] = _normalize_text_series(
            cleaned["zone_type"], lowercase=True, aliases=aliases
        )

    if "shift" in cleaned.columns:
        cleaned["shift"] = _normalize_text_series(
            cleaned["shift"], lowercase=True, titlecase=True
        )

    # Coerce numeric feature columns before introducing NaNs (pandas 3 dtype safety)
    for col in numeric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype(float)

    # Replace sentinel placeholders (e.g. shift_hour == -1) with NaN for imputation
    for col, sentinel in cleaning_cfg.get("sentinel_values", {}).items():
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype(float)
            cleaned.loc[cleaned[col] == float(sentinel), col] = np.nan

    # Mask stuck sensor readings in the affected date window so imputer fills them
    stuck_cfg = cleaning_cfg.get("stuck_sensor") or {}
    stuck_col = stuck_cfg.get("column")
    if (
        is_training
        and stuck_col
        and stuck_col in cleaned.columns
        and "date" in cleaned.columns
    ):
        parsed_dates = pd.to_datetime(cleaned["date"], errors="coerce")
        start_d = pd.Timestamp(stuck_cfg["start_date"])
        end_d = pd.Timestamp(stuck_cfg["end_date"])
        mask = (parsed_dates >= start_d) & (parsed_dates <= end_d)
        cleaned.loc[mask, stuck_col] = np.nan

    if is_training and target_col and target_col in cleaned.columns:
        cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="coerce")
        valid_target = np.isfinite(cleaned[target_col]) & (cleaned[target_col] > 0)
        cleaned = cleaned.loc[valid_target].reset_index(drop=True)

    return cleaned


def prepare_features_and_target(
    df: pd.DataFrame, params: dict, *, is_training: bool = True
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Clean, validate, and split a dataframe into model features and optional target."""
    cleaned = clean_dataframe(df, params, is_training=is_training)
    validate_dataframe(cleaned, params, require_target=is_training)
    features = cleaned[get_feature_columns(params)]
    target = cleaned[params["features"]["target"]] if is_training else None
    return features, target


def get_feature_columns(params: dict) -> list[str]:
    """Return ordered list of model input features."""
    return params["features"]["numeric"] + params["features"]["categorical"]


def build_preprocessor(params: dict) -> ColumnTransformer:
    """Create numeric + categorical preprocessing ColumnTransformer."""
    numeric_cols = params["features"]["numeric"]
    categorical_cols = params["features"]["categorical"]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )
