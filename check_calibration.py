"""
check_calibration.py — compare predicted churn vs real churn per risk band
on the same held-out test split used in src/train.py.

    python check_calibration.py
"""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.predict import get_risk_band
from src.preprocess import load_data
from src.train import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)


def main() -> None:
    pipeline = joblib.load(DEFAULT_MODEL_PATH)

    X, y = load_data(DEFAULT_DATA_PATH)
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    proba = pipeline.predict_proba(X_test)[:, 1]

    df = pd.DataFrame(
        {
            "probability": proba,
            "actual": y_test.to_numpy(),
        }
    )
    df["risk_band"] = df["probability"].apply(get_risk_band)

    summary = (
        df.groupby("risk_band")
        .agg(
            customers=("actual", "size"),
            avg_predicted_churn=("probability", "mean"),
            real_churn_rate=("actual", "mean"),
        )
        .reindex(["Low", "Medium", "High"])
    )

    print("=== Calibration by risk band (test set) ===")
    print(
        summary.to_string(
            formatters={
                "avg_predicted_churn": "{:.1%}".format,
                "real_churn_rate": "{:.1%}".format,
            }
        )
    )

    print("\n=== All customers ===")
    print(f"Customers:           {len(df)}")
    print(f"Avg predicted churn: {df['probability'].mean():.1%}")
    print(f"Real churn rate:     {df['actual'].mean():.1%}")


if __name__ == "__main__":
    main()
