"""Extended API tests for the MP308 prediction service (no CSV or joblib needed).

Builds on the original five tests from Md Amaan Haque's Stage 3 commit and adds:
  - Boundary-value tests for the two client validation rules.
  - JSON-log emission verification per prediction.
  - /health endpoint model_ready flag behaviour.
  - API determinism: same input → same prediction.
  - Response schema completeness.
  - Extra field rejection (extra=\"forbid\").
"""

from __future__ import annotations

import json
import logging
import sys
import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import LOGGER_NAME, create_app


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

class _StubModel:
    """Minimal stand-in for the champion pipeline."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), 250.0)


class _EchoModel:
    """Returns order_weight_kg * 10 so we can verify the right feature is passed."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (X["order_weight_kg"].to_numpy() * 10).astype(float)


VALID_PAYLOAD = {
    "items_in_order": 18,
    "aisle_distance_m": 210.5,
    "picker_exp_months": 24,
    "shelf_height_m": 1.4,
    "shift_hour": 10,
    "order_weight_kg": 12.5,
    "zone_type": "ambient",
    "shift": "Morning",
}


def _client(model=None) -> TestClient:
    return TestClient(create_app(model=model or _StubModel()))


# ---------------------------------------------------------------------------
# Original teammate tests (preserved as-is)
# ---------------------------------------------------------------------------

def test_health_returns_ok():
    response = _client().get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_a_number():
    response = _client().post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)


def test_order_weight_above_45_is_rejected():
    payload = {**VALID_PAYLOAD, "order_weight_kg": 46.0}
    assert _client().post("/predict", json=payload).status_code == 422


def test_negative_experience_is_rejected():
    payload = {**VALID_PAYLOAD, "picker_exp_months": -1}
    assert _client().post("/predict", json=payload).status_code == 422


def test_missing_field_is_rejected():
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "zone_type"}
    assert _client().post("/predict", json=payload).status_code == 422


# ---------------------------------------------------------------------------
# New tests: validation boundary values (client rules, PROBLEM.md §5)
# ---------------------------------------------------------------------------

class TestClientValidationRules:
    """Exactly 45 kg and 0 months experience must be accepted; violations rejected."""

    def test_weight_exactly_45_is_accepted(self):
        payload = {**VALID_PAYLOAD, "order_weight_kg": 45.0}
        assert _client().post("/predict", json=payload).status_code == 200

    def test_weight_zero_is_rejected(self):
        # gt=0 (strictly positive), so 0.0 must be rejected
        payload = {**VALID_PAYLOAD, "order_weight_kg": 0.0}
        assert _client().post("/predict", json=payload).status_code == 422

    def test_experience_zero_months_is_accepted(self):
        # ge=0 — a brand-new picker with zero months experience is valid
        payload = {**VALID_PAYLOAD, "picker_exp_months": 0}
        assert _client().post("/predict", json=payload).status_code == 200

    def test_shift_hour_zero_is_accepted(self):
        payload = {**VALID_PAYLOAD, "shift_hour": 0}
        assert _client().post("/predict", json=payload).status_code == 200

    def test_shift_hour_23_is_accepted(self):
        payload = {**VALID_PAYLOAD, "shift_hour": 23}
        assert _client().post("/predict", json=payload).status_code == 200

    def test_items_in_order_minimum_1_is_accepted(self):
        payload = {**VALID_PAYLOAD, "items_in_order": 1}
        assert _client().post("/predict", json=payload).status_code == 200

    def test_items_in_order_zero_is_rejected(self):
        payload = {**VALID_PAYLOAD, "items_in_order": 0}
        assert _client().post("/predict", json=payload).status_code == 422


# ---------------------------------------------------------------------------
# New tests: extra-field rejection (extra="forbid" in PredictRequest)
# ---------------------------------------------------------------------------

class TestExtraFieldRejection:
    def test_unknown_field_is_rejected(self):
        payload = {**VALID_PAYLOAD, "not_a_real_field": "oops"}
        assert _client().post("/predict", json=payload).status_code == 422

    def test_record_id_as_extra_field_is_rejected(self):
        payload = {**VALID_PAYLOAD, "record_id": "R12345"}
        assert _client().post("/predict", json=payload).status_code == 422


# ---------------------------------------------------------------------------
# New tests: response schema
# ---------------------------------------------------------------------------

class TestResponseSchema:
    def test_prediction_key_is_float(self):
        body = _client().post("/predict", json=VALID_PAYLOAD).json()
        assert isinstance(body["prediction"], float)

    def test_model_key_is_string(self):
        body = _client().post("/predict", json=VALID_PAYLOAD).json()
        assert isinstance(body["model"], str)

    def test_no_extra_keys_in_response(self):
        body = _client().post("/predict", json=VALID_PAYLOAD).json()
        assert set(body.keys()) == {"prediction", "model"}

    def test_health_contains_status_and_model_ready(self):
        body = _client().get("/health").json()
        assert "status" in body
        assert "model_ready" in body
        assert body["model_ready"] is True  # injected stub model is always ready


# ---------------------------------------------------------------------------
# New tests: prediction determinism
# ---------------------------------------------------------------------------

class TestPredictionDeterminism:
    def test_same_input_gives_same_prediction(self):
        client = _client()
        r1 = client.post("/predict", json=VALID_PAYLOAD).json()["prediction"]
        r2 = client.post("/predict", json=VALID_PAYLOAD).json()["prediction"]
        assert r1 == r2

    def test_different_weight_gives_different_prediction_with_echo_model(self):
        client = _client(model=_EchoModel())
        p1 = client.post("/predict", json={**VALID_PAYLOAD, "order_weight_kg": 10.0}).json()["prediction"]
        p2 = client.post("/predict", json={**VALID_PAYLOAD, "order_weight_kg": 20.0}).json()["prediction"]
        assert p1 != p2


# ---------------------------------------------------------------------------
# New tests: JSON structured logging
# ---------------------------------------------------------------------------

class TestJsonLogging:
    """Every successful POST /predict must write exactly one valid JSON line."""

    def test_prediction_log_is_valid_json(self):
        """The logger should emit valid JSON with the required keys on each prediction."""
        import logging

        log_records = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                log_records.append(record)

        # Attach a list handler to the api logger before the request
        api_logger = logging.getLogger(LOGGER_NAME)
        handler = _ListHandler()
        api_logger.addHandler(handler)
        try:
            client = _client()
            client.post("/predict", json=VALID_PAYLOAD)
        finally:
            api_logger.removeHandler(handler)

        prediction_records = [
            r for r in log_records
            if getattr(r, "event", {}).get("event") == "prediction"
        ]
        assert len(prediction_records) >= 1, "No prediction log record was emitted"
        # Verify the JSON formatter serialises the event without error
        from app.main import JsonFormatter
        formatter = JsonFormatter()
        raw_json = formatter.format(prediction_records[0])
        parsed = json.loads(raw_json)
        assert "level" in parsed
        assert "time" in parsed
        assert "prediction" in parsed

    def test_prediction_log_does_not_contain_sensitive_fields(self, capsys):
        """Logs must never record raw customer PII (record_id, full payload dump)."""
        client = _client()
        client.post("/predict", json=VALID_PAYLOAD)
        captured = capsys.readouterr()
        combined = captured.out + captured.err
        # picker_exp_months is personal-ish; ensure it is not in logs
        assert "picker_exp_months" not in combined

    def test_health_check_does_not_produce_log_line(self, capsys):
        """Health probes must be silent — do not spam logs."""
        client = _client()
        client.get("/health")
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_prediction_log_contains_request_id(self):
        """Every prediction log line must contain a unique request_id for distributed tracing."""
        from app.main import LOGGER_NAME, JsonFormatter

        logger = logging.getLogger(LOGGER_NAME)
        records: list[logging.LogRecord] = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _ListHandler()
        logger.addHandler(handler)
        try:
            client = _client()
            client.post("/predict", json=VALID_PAYLOAD)
        finally:
            logger.removeHandler(handler)

        pred_records = [r for r in records if getattr(r, "event", {}).get("event") == "prediction"]
        assert len(pred_records) == 1
        event = pred_records[0].event  # type: ignore[attr-defined]
        assert "request_id" in event, "request_id must appear in every prediction log"
        # The request_id should be a non-empty string (UUID format)
        assert isinstance(event["request_id"], str) and len(event["request_id"]) > 0


class TestMetricsEndpoint:
    """Tests for the GET /metrics observability endpoint."""

    def test_metrics_returns_200(self):
        """/metrics must return HTTP 200."""
        client = _client()
        response = client.get("/metrics")
        assert response.status_code == 200

    def test_metrics_contains_required_keys(self):
        """/metrics response must carry status, model, and predictions_served keys."""
        client = _client()
        data = client.get("/metrics").json()
        assert "status" in data
        assert "model" in data
        assert "predictions_served" in data

    def test_metrics_status_is_ok(self):
        """/metrics status field must equal 'ok'."""
        client = _client()
        data = client.get("/metrics").json()
        assert data["status"] == "ok"

    def test_predictions_served_increments(self):
        """predictions_served counter must increase by 1 for each /predict call."""
        client = _client()
        before = client.get("/metrics").json()["predictions_served"]
        client.post("/predict", json=VALID_PAYLOAD)
        after = client.get("/metrics").json()["predictions_served"]
        assert after == before + 1

    def test_predictions_served_zero_on_fresh_app(self):
        """A freshly created app must start with predictions_served == 0."""
        client = _client()
        data = client.get("/metrics").json()
        assert data["predictions_served"] == 0


class TestInputNormalisation:
    """Verify that text field normalisation happens before model inference."""

    def test_uppercase_zone_type_is_accepted(self):
        """AMBIENT (uppercase) should map correctly to the ambient category."""
        client = _client(_EchoModel())
        payload = {**VALID_PAYLOAD, "zone_type": "AMBIENT"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_mixed_case_zone_type_is_accepted(self):
        """Ambient (mixed case) should produce a valid prediction."""
        client = _client(_EchoModel())
        payload = {**VALID_PAYLOAD, "zone_type": "Ambient"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_padded_shift_is_normalised(self):
        """'  morning  ' (lowercase with spaces) should be accepted after normalisation."""
        client = _client(_EchoModel())
        payload = {**VALID_PAYLOAD, "shift": "  morning  "}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_uppercase_shift_is_normalised(self):
        """'MORNING' (all caps) should be title-cased and accepted."""
        client = _client(_EchoModel())
        payload = {**VALID_PAYLOAD, "shift": "MORNING"}
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
