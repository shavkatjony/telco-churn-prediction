"""
hypothesis_backtest.py: check what the current churn model does well and where it breaks.

Each hypothesis is tested against the data, not assumed:

    H1  The committed model reproduces the metrics in reports/final_model_metrics.csv.
    H2  Retraining with the same seed reproduces the committed model exactly.
    H3  The reported test ROC-AUC is stable across many random train/test splits (backtest).
    H4  The test-set ROC-AUC has a tight confidence interval (bootstrap).
    H5  churn_probability is calibrated: predicted churn ~ observed churn.
    H6  Ranking quality holds inside each business segment, not just overall.
    H7  Cohort backtest: a model trained on established customers still works on new joiners.
    H8  The input contract rejects every implausible or malformed customer.

Requires the raw dataset at data/raw/telco_churn.csv (not committed).

    python -m analysis.hypothesis_backtest
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.predict import load_pipeline, predict_customer, sample_customer
from src.preprocess import clean_and_engineer, load_data
from src.train import RANDOM_STATE, TEST_SIZE, fit_final_model

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"
REPORT_MD = PROJECT_ROOT / "reports" / "hypothesis_checks.md"
REPORT_JSON = PROJECT_ROOT / "reports" / "hypothesis_checks.json"

MODEL_NAME = "Logistic Regression"
N_BACKTEST_SPLITS = 30
N_BOOTSTRAP = 1000


# ============================================================
# Helpers
# ============================================================

def split(X, y, seed=RANDOM_STATE):
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)


def expected_calibration_error(y_true, y_prob, bins=10) -> float:
    """Weighted mean |observed rate - mean predicted| over equal-width bins."""

    y_true = np.asarray(y_true)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(y_prob, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


# ============================================================
# Hypotheses
# ============================================================

def h1_reproduces_report(pipeline, X_test, y_test) -> dict:
    reported = pd.read_csv(PROJECT_ROOT / "reports" / "final_model_metrics.csv")["ROC-AUC"].iloc[0]
    observed = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
    return {
        "reported_auc": float(reported),
        "observed_auc": float(observed),
        "verdict": "CONFIRMED" if abs(reported - observed) < 1e-6 else "REJECTED",
    }


def h2_deterministic_retrain(pipeline, X_train, y_train, X_test) -> dict:
    retrained = fit_final_model(X_train, y_train, MODEL_NAME)
    diff = np.abs(
        retrained.predict_proba(X_test)[:, 1] - pipeline.predict_proba(X_test)[:, 1]
    ).max()
    return {
        "max_abs_probability_diff": float(diff),
        "verdict": "CONFIRMED" if diff < 1e-9 else "REJECTED",
    }


def h3_split_backtest(X, y, reported_auc) -> dict:
    aucs = []
    for seed in range(N_BACKTEST_SPLITS):
        X_tr, X_te, y_tr, y_te = split(X, y, seed=seed)
        model = fit_final_model(X_tr, y_tr, MODEL_NAME)
        aucs.append(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]))
    aucs = np.array(aucs)
    mean, std = aucs.mean(), aucs.std(ddof=1)
    percentile = float((aucs <= reported_auc).mean() * 100)
    return {
        "n_splits": N_BACKTEST_SPLITS,
        "auc_mean": float(mean),
        "auc_std": float(std),
        "auc_min": float(aucs.min()),
        "auc_max": float(aucs.max()),
        "reported_auc_percentile": percentile,
        "suggested_regression_floor": float(mean - 2 * std),
        "verdict": "CONFIRMED" if abs(reported_auc - mean) <= 2 * std else "REJECTED",
    }


def h4_bootstrap_ci(y_test, prob) -> dict:
    rng = np.random.default_rng(RANDOM_STATE)
    y = np.asarray(y_test)
    stats = []
    for _ in range(N_BOOTSTRAP):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            stats.append(roc_auc_score(y[i], prob[i]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {
        "auc_ci95_low": float(lo),
        "auc_ci95_high": float(hi),
        "ci_width": float(hi - lo),
        "verdict": "CONFIRMED" if hi - lo < 0.06 else "REJECTED",
    }


def h5_calibration(y_test, prob) -> dict:
    y = np.asarray(y_test)
    bands = {}
    for name, lo, hi in [("Low", 0.0, 0.35), ("Medium", 0.35, 0.60), ("High", 0.60, 1.01)]:
        m = (prob >= lo) & (prob < hi)
        bands[name] = {
            "n": int(m.sum()),
            "mean_predicted": float(prob[m].mean()),
            "observed_churn": float(y[m].mean()),
        }
    base_rate_brier = float(y.mean() * (1 - y.mean()))
    gap = float(prob.mean() - y.mean())
    return {
        "mean_predicted": float(prob.mean()),
        "observed_churn_rate": float(y.mean()),
        "gap": gap,
        "brier": float(brier_score_loss(y, prob)),
        "brier_of_constant_base_rate": base_rate_brier,
        "ece_10_bins": expected_calibration_error(y, prob),
        "bands": bands,
        "verdict": "CONFIRMED" if abs(gap) < 0.03 else "REJECTED",
    }


def h6_segments(X_test, y_test, prob, overall_auc) -> dict:
    cleaned = clean_and_engineer(X_test)
    y = np.asarray(y_test)
    rows = []
    for column in ["Contract", "tenure_group", "InternetService"]:
        for group in sorted(cleaned[column].unique()):
            m = (cleaned[column] == group).to_numpy()
            if len(np.unique(y[m])) == 2:
                rows.append({
                    "segment": f"{column}={group}",
                    "n": int(m.sum()),
                    "churn_rate": float(y[m].mean()),
                    "auc": float(roc_auc_score(y[m], prob[m])),
                })
    worst = min(rows, key=lambda r: r["auc"])
    return {
        "segments": rows,
        "worst_segment": worst["segment"],
        "worst_auc": worst["auc"],
        "verdict": "CONFIRMED" if worst["auc"] >= overall_auc - 0.05 else "REJECTED",
    }


def h7_cohort_backtest(X, y, max_new_tenure=12) -> dict:
    """Train on established customers only; score new joiners (out-of-cohort)."""

    new = X["tenure"] <= max_new_tenure
    model = fit_final_model(X[~new], y[~new], MODEL_NAME)
    prob_new = model.predict_proba(X[new])[:, 1]

    # Reference: same new-joiner rows scored by an in-distribution model
    # (5-fold out-of-fold, so no row is scored by a model that saw it).
    from sklearn.model_selection import StratifiedKFold
    ref = np.zeros(len(X))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(X, y):
        ref[te] = fit_final_model(X.iloc[tr], y.iloc[tr], MODEL_NAME).predict_proba(X.iloc[te])[:, 1]
    ref_new = ref[new.to_numpy()]

    y_new = y[new].to_numpy()
    return {
        "new_joiners": int(new.sum()),
        "new_joiner_churn_rate": float(y_new.mean()),
        "out_of_cohort_auc": float(roc_auc_score(y_new, prob_new)),
        "in_distribution_auc": float(roc_auc_score(y_new, ref_new)),
        "out_of_cohort_mean_predicted": float(prob_new.mean()),
        "in_distribution_mean_predicted": float(ref_new.mean()),
        "verdict": "CONFIRMED"
        if roc_auc_score(y_new, prob_new) >= roc_auc_score(y_new, ref_new) - 0.02
        else "REJECTED",
    }


INPUT_PROBES = {
    "tenure as text '3'": {"tenure": "3"},
    "tenure as fraction 3.7": {"tenure": 3.7},
    "SeniorCitizen as bool True": {"SeniorCitizen": True},
    "TotalCharges 9000 after 1 month": {"tenure": 1, "TotalCharges": 9000.0},
    "TotalCharges 0 after 72 months": {"tenure": 72, "TotalCharges": 0.0},
    "raw-CSV blank TotalCharges (tenure 0)": {"tenure": 0, "TotalCharges": " "},
}


def h8_input_contract(pipeline) -> dict:
    results = {}
    for name, change in INPUT_PROBES.items():
        customer = {**sample_customer(), **change}
        try:
            out = predict_customer(pipeline, customer)
            results[name] = f"ACCEPTED (p={out['churn_probability']:.3f})"
        except ValueError:
            results[name] = "REJECTED (ValueError)"
        except Exception as error:  # crash, not a validation error
            results[name] = f"CRASH ({type(error).__name__})"
    leaks = [k for k, v in results.items() if not v.startswith("REJECTED")]
    return {
        "probes": results,
        "leaks": leaks,
        "verdict": "CONFIRMED" if not leaks else "REJECTED",
    }


# ============================================================
# Report
# ============================================================

def write_markdown(r: dict) -> str:
    h = r
    lines = [
        "# Hypothesis checks & backtests (Telco churn model)",
        "",
        "Generated by `python -m analysis.hypothesis_backtest`. Diagnostic only: no model or code was changed.",
        "",
        "| # | Hypothesis | Verdict | Evidence |",
        "|---|---|---|---|",
        f"| H1 | Committed model reproduces reported metrics | {h['H1']['verdict']} | AUC {h['H1']['observed_auc']:.4f} vs reported {h['H1']['reported_auc']:.4f} |",
        f"| H2 | Same-seed retrain reproduces the model | {h['H2']['verdict']} | max prob diff {h['H2']['max_abs_probability_diff']:.1e} |",
        f"| H3 | AUC stable across {h['H3']['n_splits']} random splits | {h['H3']['verdict']} | {h['H3']['auc_mean']:.4f} ± {h['H3']['auc_std']:.4f} (range {h['H3']['auc_min']:.3f}–{h['H3']['auc_max']:.3f}); reported split at P{h['H3']['reported_auc_percentile']:.0f} |",
        f"| H4 | Test AUC has a tight 95% CI | {h['H4']['verdict']} | [{h['H4']['auc_ci95_low']:.3f}, {h['H4']['auc_ci95_high']:.3f}] |",
        f"| H5 | `churn_probability` is calibrated | **{h['H5']['verdict']}** | mean predicted {h['H5']['mean_predicted']:.3f} vs observed {h['H5']['observed_churn_rate']:.3f}; ECE {h['H5']['ece_10_bins']:.3f}; Brier {h['H5']['brier']:.3f} (constant base rate: {h['H5']['brier_of_constant_base_rate']:.3f}) |",
        f"| H6 | Ranking holds inside every segment | **{h['H6']['verdict']}** | worst: {h['H6']['worst_segment']} AUC {h['H6']['worst_auc']:.3f} vs overall {h['H1']['observed_auc']:.3f} |",
        f"| H7 | Model trained on established customers works on new joiners | {h['H7']['verdict']} | out-of-cohort AUC {h['H7']['out_of_cohort_auc']:.3f} vs in-distribution {h['H7']['in_distribution_auc']:.3f}; mean predicted {h['H7']['out_of_cohort_mean_predicted']:.3f} vs {h['H7']['in_distribution_mean_predicted']:.3f} (actual {h['H7']['new_joiner_churn_rate']:.3f}) |",
        f"| H8 | Input contract rejects malformed/implausible customers | **{h['H8']['verdict']}** | {len(h['H8']['leaks'])} of {len(h['H8']['probes'])} probes got through |",
        "",
        "## H5: calibration by risk band",
        "",
        "| Band | n | Mean predicted | Observed churn |",
        "|---|---|---|---|",
    ]
    for band, v in h["H5"]["bands"].items():
        lines.append(f"| {band} | {v['n']} | {v['mean_predicted']:.3f} | {v['observed_churn']:.3f} |")
    lines += ["", "## H6: segment AUC", "", "| Segment | n | Churn rate | AUC |", "|---|---|---|---|"]
    for s in h["H6"]["segments"]:
        lines.append(f"| {s['segment']} | {s['n']} | {s['churn_rate']:.3f} | {s['auc']:.3f} |")
    lines += ["", "## H8: input-contract probes", "", "| Probe | Result |", "|---|---|"]
    for k, v in h["H8"]["probes"].items():
        lines.append(f"| {k} | {v} |")
    lines += [
        "",
        "## Notes",
        "",
        f"- Suggested regression floor for a CI gate (mean − 2σ of H3): **{h['H3']['suggested_regression_floor']:.3f}**.",
        "- There is no time column in this snapshot dataset, so a true time-based backtest is impossible; "
        "H3 (resampling) and H7 (cohort split by tenure) are the closest honest substitutes.",
        "- H6: some drop inside segments is mathematically expected, because part of the overall AUC "
        "comes from separating segments (contract type alone splits churners well). The business point: "
        "inside Month-to-month, where most retention spend goes, ranking quality is ~0.74, not 0.84.",
        "- H7 confirms ranking transfers to new joiners, but scores overshoot their actual churn rate (H5 again).",
        "- H8 probes call `predict_customer` (the Streamlit/library path). The API's pydantic types catch "
        "some of these, so the two entry points do not enforce the same contract.",
        "- H5 is expected given `class_weight=\"balanced\"`: it trades calibration for recall, but the API "
        "still labels the output `churn_probability`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> dict:
    X, y = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = split(X, y)
    pipeline = load_pipeline()
    prob = pipeline.predict_proba(X_test)[:, 1]

    results = {}
    results["H1"] = h1_reproduces_report(pipeline, X_test, y_test)
    results["H2"] = h2_deterministic_retrain(pipeline, X_train, y_train, X_test)
    results["H3"] = h3_split_backtest(X, y, results["H1"]["observed_auc"])
    results["H4"] = h4_bootstrap_ci(y_test, prob)
    results["H5"] = h5_calibration(y_test, prob)
    results["H6"] = h6_segments(X_test, y_test, prob, results["H1"]["observed_auc"])
    results["H7"] = h7_cohort_backtest(X, y)
    results["H8"] = h8_input_contract(pipeline)

    REPORT_JSON.write_text(json.dumps(results, indent=2))
    REPORT_MD.write_text(write_markdown(results))

    for key, value in results.items():
        print(f"{key}: {value['verdict']}")
    print(f"\nReport: {REPORT_MD.relative_to(PROJECT_ROOT)}")
    return results


if __name__ == "__main__":
    main()
