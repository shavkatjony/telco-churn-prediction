"""
Calibration and ranking checks on the same held-out test split as src/train.py.

Needs data/raw/telco_churn.csv, which is not in version control, so both
tests are skipped when it is missing (e.g. in CI).
"""

import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.preprocess import load_data
from src.train import DEFAULT_DATA_PATH, RANDOM_STATE, TEST_SIZE

pytestmark = pytest.mark.skipif(
    not DEFAULT_DATA_PATH.exists(),
    reason=f"raw data not found: {DEFAULT_DATA_PATH}",
)

CALIBRATION_TOLERANCE = 0.03
MIN_ROC_AUC = 0.83


@pytest.fixture(scope="module")
def test_split():
    X, y = load_data(DEFAULT_DATA_PATH)
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    return X_test, y_test


@pytest.fixture(scope="module")
def test_probabilities(pipeline, test_split):
    X_test, _ = test_split
    return pipeline.predict_proba(X_test)[:, 1]


def test_avg_predicted_churn_matches_real_rate(test_split, test_probabilities):
    _, y_test = test_split
    predicted = test_probabilities.mean()
    real = y_test.mean()

    assert abs(predicted - real) <= CALIBRATION_TOLERANCE, (
        f"avg predicted churn {predicted:.1%} vs real churn rate {real:.1%} "
        f"(gap {predicted - real:+.1%}, allowed ±{CALIBRATION_TOLERANCE:.0%})"
    )


def test_roc_auc_meets_minimum(test_split, test_probabilities):
    _, y_test = test_split
    auc = roc_auc_score(y_test, test_probabilities)

    assert auc >= MIN_ROC_AUC, (
        f"ROC-AUC {auc:.4f} is below minimum {MIN_ROC_AUC:.2f}"
    )
