"""Unit tests for Stage 2 cleaning and sklearn preprocessing (no CSV reads).

This module covers:
  - Original teammate tests (preserved and extended).
  - New tests for validate_dataframe, prepare_features_and_target, and
    edge-case cleaning behaviour added in the preprocessing hardening commit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from warehouse_mlops.preprocessing import (
    _normalize_text_series,
    build_preprocessor,
    clean_dataframe,
    get_feature_columns,
    load_params,
    prepare_features_and_target,
    validate_dataframe,
)


# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

def _params() -> dict:
    return load_params("params.yaml")


def _make_row(**overrides) -> dict:
    """Return a minimal but complete training row; override any field."""
    base = {
        "record_id": "R1",
        "date": "2026-06-01",
        "items_in_order": 15,
        "aisle_distance_m": 160.0,
        "picker_exp_months": 24,
        "shelf_height_m": 2.1,
        "shift_hour": 14,
        "order_weight_kg": 10.0,
        "zone_type": "ambient",
        "shift": "Night",
        "pick_time_from_scanner": 240.0,
        "pick_seconds": 241.0,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Original teammate tests (preserved as-is so we don't break prior coverage)
# ---------------------------------------------------------------------------

def test_clean_dataframe_fixes_all_issues():
    params = _params()
    raw = pd.DataFrame(
        [
            {
                "record_id": "R1",
                "date": "2026-05-10",
                "items_in_order": 5,
                "aisle_distance_m": 80.0,
                "picker_exp_months": 12,
                "shelf_height_m": 1.35,
                "shift_hour": -1,
                "order_weight_kg": 4.2,
                "zone_type": "bul.",
                "shift": "morning ",
                "pick_time_from_scanner": 110.0,
                "pick_seconds": 111.0,
            },
            {
                "record_id": "R1",
                "date": "2026-05-10",
                "items_in_order": 5,
                "aisle_distance_m": 80.0,
                "picker_exp_months": 12,
                "shelf_height_m": 1.35,
                "shift_hour": -1,
                "order_weight_kg": 4.2,
                "zone_type": "bul.",
                "shift": "morning ",
                "pick_time_from_scanner": 110.0,
                "pick_seconds": 111.0,
            },
            {
                "record_id": "R2",
                "date": "2026-06-01",
                "items_in_order": 15,
                "aisle_distance_m": 160.0,
                "picker_exp_months": 24,
                "shelf_height_m": 2.1,
                "shift_hour": 14,
                "order_weight_kg": 10.0,
                "zone_type": " Amb. ",
                "shift": "Night",
                "pick_time_from_scanner": 240.0,
                "pick_seconds": 241.0,
            },
        ]
    )

    cleaned = clean_dataframe(raw, params, is_training=True)
    assert len(cleaned) == 2
    assert "pick_time_from_scanner" not in cleaned.columns
    assert cleaned["zone_type"].tolist() == ["bulky", "ambient"]
    assert cleaned["shift"].tolist() == ["Morning", "Night"]
    assert np.isnan(cleaned.loc[0, "shift_hour"])
    assert np.isnan(cleaned.loc[0, "shelf_height_m"])
    assert cleaned.loc[1, "shelf_height_m"] == 2.1


def test_preprocessor_handles_missing_and_transforms():
    params = _params()
    df = pd.DataFrame(
        [
            {
                "items_in_order": 10,
                "aisle_distance_m": 100.0,
                "picker_exp_months": 12,
                "shelf_height_m": np.nan,
                "shift_hour": np.nan,
                "order_weight_kg": 5.0,
                "zone_type": "ambient",
                "shift": "Morning",
            },
            {
                "items_in_order": 20,
                "aisle_distance_m": 200.0,
                "picker_exp_months": 24,
                "shelf_height_m": 1.6,
                "shift_hour": 15.0,
                "order_weight_kg": 12.0,
                "zone_type": "bulky",
                "shift": "Evening",
            },
        ]
    )
    pre = build_preprocessor(params)
    X_t = pre.fit_transform(df[get_feature_columns(params)])
    assert X_t.shape[0] == 2
    assert not np.isnan(X_t).any()


# ---------------------------------------------------------------------------
# New tests: _normalize_text_series helper
# ---------------------------------------------------------------------------

class TestNormalizeTextSeries:
    def test_strips_whitespace_and_lowercases(self):
        s = pd.Series(["  Ambient ", "BULKY", " chilled"])
        out = _normalize_text_series(s, lowercase=True)
        assert out.tolist() == ["ambient", "bulky", "chilled"]

    def test_titlecase_flag(self):
        s = pd.Series(["morning", "evening", "night"])
        out = _normalize_text_series(s, lowercase=True, titlecase=True)
        assert out.tolist() == ["Morning", "Evening", "Night"]

    def test_explicit_aliases_applied(self):
        s = pd.Series(["bul.", "amb.", "chi."])
        aliases = {"bul.": "bulky", "amb.": "ambient", "chi.": "chilled"}
        out = _normalize_text_series(s, lowercase=True, aliases=aliases)
        assert out.tolist() == ["bulky", "ambient", "chilled"]

    def test_trailing_punctuation_stripped_after_aliases(self):
        # e.g. "ambient." not in aliases but still cleaned
        s = pd.Series(["ambient.", "bulky-", "chilled_"])
        out = _normalize_text_series(s, lowercase=True)
        assert out.tolist() == ["ambient", "bulky", "chilled"]

    def test_true_missing_values_stay_nan(self):
        s = pd.Series(["ambient", None, np.nan, "bulky"])
        out = _normalize_text_series(s, lowercase=True)
        assert out[0] == "ambient"
        assert pd.isna(out[1])
        assert pd.isna(out[2])
        assert out[3] == "bulky"

    def test_blank_and_placeholder_strings_become_nan(self):
        s = pd.Series(["", "  ", "nan", "none", "null", "n/a", "ambient"])
        out = _normalize_text_series(s, lowercase=True)
        for idx in range(6):
            assert pd.isna(out[idx]), f"index {idx} ({s[idx]!r}) should be NaN"
        assert out[6] == "ambient"

    def test_all_missing_returns_object_series(self):
        s = pd.Series([None, None])
        out = _normalize_text_series(s, lowercase=True)
        assert out.isna().all()
        assert out.dtype == object


# ---------------------------------------------------------------------------
# New tests: validate_dataframe
# ---------------------------------------------------------------------------

class TestValidateDataframe:
    def test_raises_on_empty_dataframe(self):
        params = _params()
        with pytest.raises(ValueError, match="empty"):
            validate_dataframe(pd.DataFrame(), params)

    def test_raises_on_missing_feature_column(self):
        params = _params()
        df = pd.DataFrame([{"items_in_order": 5}])  # most feature cols absent
        with pytest.raises(ValueError, match="Missing required columns"):
            validate_dataframe(df, params)

    def test_passes_when_all_feature_columns_present(self):
        params = _params()
        row = _make_row()
        df = pd.DataFrame([row])
        # Should not raise — target is present but require_target=False by default
        validate_dataframe(df, params)

    def test_raises_when_target_missing_and_required(self):
        params = _params()
        row = {k: v for k, v in _make_row().items() if k != "pick_seconds"}
        df = pd.DataFrame([row])
        with pytest.raises(ValueError, match="Missing required columns"):
            validate_dataframe(df, params, require_target=True)

    def test_passes_with_target_when_required(self):
        params = _params()
        df = pd.DataFrame([_make_row()])
        validate_dataframe(df, params, require_target=True)


# ---------------------------------------------------------------------------
# New tests: prepare_features_and_target
# ---------------------------------------------------------------------------

class TestPrepareFeaturesAndTarget:
    def test_returns_features_and_target_in_training_mode(self):
        params = _params()
        # R1 and R2 differ in record_id and shift_hour → they are NOT duplicates
        df = pd.DataFrame([_make_row(), _make_row(record_id="R2", shift_hour=10)])
        X, y = prepare_features_and_target(df, params, is_training=True)
        assert list(X.columns) == get_feature_columns(params)
        assert y is not None
        assert len(X) == len(y) == 2  # both rows are unique

    def test_target_is_none_in_inference_mode(self):
        params = _params()
        row = {k: v for k, v in _make_row().items() if k != "pick_seconds"}
        df = pd.DataFrame([row])
        X, y = prepare_features_and_target(df, params, is_training=False)
        assert y is None
        assert list(X.columns) == get_feature_columns(params)

    def test_raises_on_empty_input(self):
        params = _params()
        with pytest.raises(ValueError):
            prepare_features_and_target(pd.DataFrame(), params)


# ---------------------------------------------------------------------------
# New tests: clean_dataframe edge cases
# ---------------------------------------------------------------------------

class TestCleanDataframeEdgeCases:
    def test_leaking_column_removed_in_inference(self):
        params = _params()
        df = pd.DataFrame([_make_row()])
        cleaned = clean_dataframe(df, params, is_training=False)
        assert "pick_time_from_scanner" not in cleaned.columns

    def test_no_deduplication_in_inference_mode(self):
        params = _params()
        row = _make_row()
        df = pd.DataFrame([row, row])  # two identical rows
        cleaned = clean_dataframe(df, params, is_training=False)
        assert len(cleaned) == 2  # both kept

    def test_deduplication_occurs_in_training_mode(self):
        params = _params()
        row = _make_row()
        df = pd.DataFrame([row, row, _make_row(record_id="R2", shift_hour=8)])
        cleaned = clean_dataframe(df, params, is_training=True)
        # R1 duplicate removed → 2 unique rows remain
        assert len(cleaned) == 2

    def test_stuck_sensor_masked_only_in_training(self):
        params = _params()
        row = _make_row(date="2026-05-15", shelf_height_m=1.35)
        df = pd.DataFrame([row])
        # Training: stuck window → NaN
        c_train = clean_dataframe(df, params, is_training=True)
        assert pd.isna(c_train.loc[0, "shelf_height_m"])
        # Inference: original value preserved
        c_infer = clean_dataframe(df, params, is_training=False)
        assert c_infer.loc[0, "shelf_height_m"] == pytest.approx(1.35)

    def test_sentinel_shift_hour_replaced_with_nan(self):
        params = _params()
        df = pd.DataFrame([_make_row(shift_hour=-1)])
        cleaned = clean_dataframe(df, params, is_training=False)
        assert pd.isna(cleaned.loc[0, "shift_hour"])

    def test_mixed_case_zone_type_normalised(self):
        params = _params()
        for raw_val, expected in [
            ("AMBIENT", "ambient"),
            ("Bulky", "bulky"),
            (" CHILLED ", "chilled"),
            ("bul.", "bulky"),
            ("amb.", "ambient"),
            ("chi.", "chilled"),
        ]:
            df = pd.DataFrame([_make_row(zone_type=raw_val)])
            cleaned = clean_dataframe(df, params, is_training=False)
            assert cleaned.loc[0, "zone_type"] == expected, f"Input {raw_val!r}"

    def test_mixed_case_shift_normalised(self):
        params = _params()
        for raw_val, expected in [
            ("morning", "Morning"),
            ("EVENING", "Evening"),
            (" night ", "Night"),
        ]:
            df = pd.DataFrame([_make_row(shift=raw_val)])
            cleaned = clean_dataframe(df, params, is_training=False)
            assert cleaned.loc[0, "shift"] == expected, f"Input {raw_val!r}"

    def test_non_positive_target_rows_dropped_in_training(self):
        """Rows with pick_seconds <= 0 or non-finite should be excluded."""
        params = _params()
        rows = [
            _make_row(record_id="good", pick_seconds=200.0),
            _make_row(record_id="zero", pick_seconds=0.0),
            _make_row(record_id="neg", pick_seconds=-50.0),
            _make_row(record_id="inf", pick_seconds=float("inf")),
            _make_row(record_id="nan_tgt", pick_seconds=float("nan")),
        ]
        df = pd.DataFrame(rows)
        cleaned = clean_dataframe(df, params, is_training=True)
        assert len(cleaned) == 1
        assert cleaned.iloc[0]["pick_seconds"] == pytest.approx(200.0)

    def test_numeric_coercion_on_string_numbers(self):
        """String-encoded numbers should be coerced to float."""
        params = _params()
        df = pd.DataFrame([_make_row(items_in_order="12", order_weight_kg="9.5")])
        cleaned = clean_dataframe(df, params, is_training=False)
        assert cleaned.loc[0, "items_in_order"] == pytest.approx(12.0)
        assert cleaned.loc[0, "order_weight_kg"] == pytest.approx(9.5)


# ---------------------------------------------------------------------------
# New tests: preprocessor pipeline determinism
# ---------------------------------------------------------------------------

class TestPreprocessorDeterminism:
    def test_same_output_on_repeated_transform(self):
        """Fitted preprocessor must give identical output on the same input."""
        params = _params()
        pre = build_preprocessor(params)
        rows = [_make_row(record_id=str(i), shift_hour=i % 24) for i in range(5)]
        df = pd.DataFrame(rows)
        feats = df[get_feature_columns(params)]
        pre.fit(feats)
        out_a = pre.transform(feats)
        out_b = pre.transform(feats)
        np.testing.assert_array_equal(out_a, out_b)

    def test_no_nans_after_transform_with_missing_input(self):
        """Imputer must eliminate all NaNs so the model receives finite input."""
        params = _params()
        pre = build_preprocessor(params)
        # Row with all numeric features missing
        all_nan = {c: np.nan for c in params["features"]["numeric"]}
        all_nan.update({c: "ambient" for c in params["features"]["categorical"]})
        df_all_nan = pd.DataFrame([all_nan])
        # Train on a valid row first
        valid = pd.DataFrame([_make_row()])[get_feature_columns(params)]
        pre.fit(valid)
        out = pre.transform(df_all_nan[get_feature_columns(params)])
        assert np.isfinite(out).all()
