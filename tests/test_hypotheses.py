"""
Hypothesis tests found by analysis/hypothesis_backtest.py.

* Tests marked ``xfail(strict=True)`` record a known gap. They are expected to fail
  today. When the gap is fixed they start passing, and strict mode then fails the
  suite so the marker gets removed: the test turns into a regression guard.
* Tests that need the raw dataset are skipped when data/raw/telco_churn.csv is
  absent (as in CI), so the pipeline stays green.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from api.main import app
from src.predict import predict_customer, validate_customer
from src.preprocess import load_data
from src.train import RANDOM_STATE, TEST_SIZE, fit_final_model

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "telco_churn.csv"

needs_data = pytest.mark.skipif(
    not DATA_PATH.exists(), reason="raw dataset not available (not committed)"
)


@pytest.fixture(scope="module")
def split_data():
    X, y = load_data(DATA_PATH)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


# ============================================================
# Model behaviour (needs data)
# ============================================================

@needs_data
def test_committed_model_reproduces_reported_auc(pipeline, split_data):
    _, X_test, _, y_test = split_data
    reported = pd.read_csv(
        Path(__file__).resolve().parents[1] / "reports" / "final_model_metrics.csv"
    )["ROC-AUC"].iloc[0]

    observed = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])

    assert observed == pytest.approx(reported, abs=1e-6)


@needs_data
def test_same_seed_retrain_matches_committed_model(pipeline, split_data):
    X_train, X_test, y_train, _ = split_data
    retrained = fit_final_model(X_train, y_train, "Logistic Regression")

    np.testing.assert_allclose(
        retrained.predict_proba(X_test)[:, 1],
        pipeline.predict_proba(X_test)[:, 1],
        atol=1e-9,
    )


@needs_data
@pytest.mark.xfail(
    strict=True,
    reason="class_weight='balanced' inflates scores: mean ~0.415 vs observed churn ~0.265",
)
def test_churn_probability_is_calibrated(pipeline, split_data):
    _, X_test, _, y_test = split_data
    prob = pipeline.predict_proba(X_test)[:, 1]

    assert abs(prob.mean() - y_test.mean()) < 0.03


# ============================================================
# Input contract (no data needed; runs in CI)
# ============================================================

@pytest.mark.xfail(
    strict=True,
    reason="validate_customer accepts tenure='3'; the pipeline then crashes with TypeError",
)
def test_text_tenure_is_a_validation_error_not_a_crash(pipeline, customer):
    with pytest.raises(ValueError):
        predict_customer(pipeline, {**customer, "tenure": "3"})


@pytest.mark.xfail(
    strict=True,
    reason="no plausibility check linking TotalCharges to tenure x MonthlyCharges",
)
@pytest.mark.parametrize(
    "tenure, total",
    [(1, 9000.0), (72, 0.0)],
)
def test_implausible_total_charges_rejected(customer, tenure, total):
    assert validate_customer({**customer, "tenure": tenure, "TotalCharges": total})


@pytest.mark.xfail(
    strict=True,
    reason="True == 1 in Python, so a bool slips through the SeniorCitizen list",
)
def test_bool_senior_citizen_rejected(customer):
    assert validate_customer({**customer, "SeniorCitizen": True})


@pytest.mark.xfail(
    strict=True,
    reason="API types tenure as int (rejects 3.7); validate_customer accepts it",
)
def test_api_and_validator_agree_on_fractional_tenure(customer):
    bad = {**customer, "tenure": 3.7}
    with TestClient(app) as client:
        api_rejects = client.post("/predict", json=bad).status_code == 422

    validator_rejects = bool(validate_customer(bad))

    assert api_rejects == validator_rejects
