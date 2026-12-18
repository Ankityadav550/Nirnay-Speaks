from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import CBC_DATASET_PATH, RANDOM_SEED, TARGET_COLUMN
from app.main import app
from app.preprocessing import analyze_duplicates, load_cbc_dataframe, separate_features_and_target, split_train_test
from app.uncertainty import (
    align_probabilities,
    compute_ece_and_reliability_bins,
    compute_multiclass_brier,
    compute_uncertainty_arrays,
    evaluate_selective_policy,
    make_selective_decision,
    predict_sample_with_uncertainty,
    run_stage4_experiments,
)
from app.validation import OutOfDistributionDetector, validate_cbc_sample


def test_entropy_margin_and_probability_alignment():
    canonical = ["Healthy", "Anemia", "Leukemia"]
    model_classes = np.array(["Leukemia", "Healthy", "Anemia"])
    raw_proba = np.array([
        [0.10, 0.70, 0.20],  # Healthy=0.70, Anemia=0.20, Leukemia=0.10
        [0.33, 0.34, 0.33],
        [0.0, 1.0, 0.0],     # zero-probability edge case
    ])
    aligned = align_probabilities(raw_proba, model_classes, canonical)
    assert aligned.shape == (3, 3)
    assert np.allclose(aligned[0], [0.70, 0.20, 0.10])
    assert np.allclose(aligned.sum(axis=1), 1.0)

    unc = compute_uncertainty_arrays(aligned, canonical)
    assert unc["predicted_class"] == ["Healthy", "Healthy", "Healthy"]
    assert pytest.approx(unc["margin"][0], abs=1e-6) == 0.50
    assert unc["entropy"][2] == 0.0
    assert unc["normalized_entropy"][2] == 0.0
    assert 0.99 <= unc["normalized_entropy"][1] <= 1.0


def test_input_validation_preserves_values_and_flags_anomalies():
    cols = ["WBC", "LYMp", "NEUTp", "LYMn", "NEUTn", "RBC", "HGB", "HCT", "MCV", "MCH", "MCHC", "PLT", "PDW", "PCT"]
    bad_sample = {c: 10.0 for c in cols}
    bad_sample["HGB"] = -10.0
    bad_sample["MCV"] = float("nan")
    bad_sample["WBC"] = "invalid_text"
    bad_sample["PLT"] = None

    res = validate_cbc_sample(bad_sample, cols)
    # Original input values preserved untouched
    assert res["preserved_input"]["HGB"] == -10.0
    assert res["preserved_input"]["WBC"] == "invalid_text"
    assert res["preserved_input"]["PLT"] is None
    assert res["valid_for_scoring"] is False
    assert res["severe_violation"] is True
    assert "MISSING_VALUES" in res["flags"]
    assert "INVALID_NUMERIC_VALUES" in res["flags"]
    assert "NON_FINITE_VALUES" in res["flags"]
    assert "OUT_OF_RANGE_EXPERIMENTAL_BOUNDS" in res["flags"]


def test_ood_detector_fits_only_on_train():
    df = load_cbc_dataframe(CBC_DATASET_PATH)
    dedup_df, _ = analyze_duplicates(df, TARGET_COLUMN)
    X, y, num_cols, _ = separate_features_and_target(dedup_df, TARGET_COLUMN)
    X_tr, X_te, _, _, _ = split_train_test(X, y, random_state=RANDOM_SEED)

    det = OutOfDistributionDetector(random_state=RANDOM_SEED).fit(X_tr)
    # Mean of scaler must match X_tr mean, unaffected by extreme synthetic sample
    assert pytest.approx(det.scaler.mean_[0], abs=1e-4) == float(X_tr.iloc[:, 0].mean())

    extreme = {col: 5000.0 for col in num_cols}
    ood_out = det.score_single(extreme)
    assert ood_out["is_ood_default"] is True
    assert ood_out["nn_distance"] > det.default_ood_threshold


def test_selective_decision_preserves_multiple_reasons():
    val_res = {"valid_for_scoring": True, "severe_violation": True, "has_suspicious": True}
    dec = make_selective_decision(
        predicted_class="Healthy",
        confidence=0.45,
        normalized_entropy=0.80,
        margin=0.05,
        ood_distance=12.0,
        validation_result=val_res,
        thresholds={
            "min_confidence": 0.70,
            "max_normalized_entropy": 0.45,
            "min_margin": 0.20,
            "max_ood_distance": 3.0,
            "block_severe_invalid": True,
        },
    )
    assert dec["accepted"] is False
    assert dec["returned_prediction"] is None
    assert set(dec["reasons"]) == {
        "ABSTAIN_INVALID_INPUT",
        "ABSTAIN_OUT_OF_DISTRIBUTION",
        "ABSTAIN_LOW_CONFIDENCE",
        "ABSTAIN_HIGH_ENTROPY",
        "ABSTAIN_LOW_MARGIN",
    }


def test_risk_coverage_math_and_minority_handling():
    classes = ["A", "B", "C"]
    y_true = np.array(["A", "A", "B", "C"])
    proba = np.array([
        [0.95, 0.03, 0.02],  # correct, high conf
        [0.55, 0.30, 0.15],  # correct, low conf -> rejected at 0.70
        [0.60, 0.35, 0.05],  # wrong, low conf -> rejected at 0.70
        [0.05, 0.05, 0.90],  # correct minority, high conf
    ])
    res = evaluate_selective_policy(
        y_true=y_true,
        proba=proba,
        canonical_classes=classes,
        ood_distances=np.array([0.5, 0.5, 0.5, 0.5]),
        severe_invalid_flags=[False, False, False, False],
        thresholds={"min_confidence": 0.70, "block_severe_invalid": False},
    )
    assert res["total_samples"] == 4
    assert res["accepted_count"] == 2
    assert res["abstained_count"] == 2
    assert res["coverage"] == 0.5
    assert res["selective_accuracy"] == 1.0
    assert res["selective_risk"] == 0.0
    brier = compute_multiclass_brier(y_true, proba, classes)
    ece, bins = compute_ece_and_reliability_bins(y_true, proba, classes, n_bins=5)
    assert 0.0 <= brier <= 2.0
    assert 0.0 <= ece <= 1.0
    assert len(bins) == 5


def test_stage4_end_to_end_and_fastapi_predict(tmp_path):
    res_dir = tmp_path / "results"
    art_dir = tmp_path / "artifacts"
    out = run_stage4_experiments(CBC_DATASET_PATH, res_dir, art_dir, random_state=RANDOM_SEED)

    assert len(out["calibration_results"]["models"]) == 7
    expected_files = [
        "uncertainty_metrics.json",
        "calibration_results.json",
        "calibration_curves.json",
        "reliability_diagrams_data.json",
        "selective_prediction_results.json",
        "risk_coverage_results.json",
        "threshold_selection_results.json",
        "ood_results.json",
        "per_class_uncertainty.json",
        "stage4_summary.json",
        "stage4_report.md",
    ]
    for fn in expected_files:
        assert (res_dir / fn).exists()

    # Predict invalid negative sample -> must abstain
    bad = {
        "WBC": 8.0, "LYMp": 30.0, "NEUTp": 60.0, "LYMn": 2.4, "NEUTn": 4.9,
        "RBC": 4.2, "HGB": -10.0, "HCT": 35.0, "MCV": -79.3, "MCH": 26.0,
        "MCHC": 32.0, "PLT": 210, "PDW": 12.5, "PCT": 0.22,
    }
    pred_bad = predict_sample_with_uncertainty(bad, artifacts_dir=art_dir)
    assert pred_bad["prediction"]["accepted"] is False
    assert pred_bad["prediction"]["predicted_class"] is None
    assert "ABSTAIN_INVALID_INPUT" in pred_bad["prediction"]["reasons"]

    # FastAPI endpoints test
    client = TestClient(app)
    st = client.get("/uncertainty/status")
    assert st.status_code == 200
    assert st.json()["status"] == "ok"



def test_risk_coverage_uses_training_ood_threshold_and_tracks_dropped_classes():
    from app.uncertainty import compute_risk_coverage_curve

    classes = ["A", "B", "C"]
    y_true = np.array(["A", "A", "B", "C"])
    proba = np.array([
        [0.95, 0.03, 0.02],
        [0.90, 0.05, 0.05],
        [0.85, 0.10, 0.05],  # misclassified B, high conf
        [0.10, 0.10, 0.80],
    ])
    # All test ood_distances are < 2.0, while train_ood_threshold is 1.2 -> should trigger OOD on sample index 3
    curve = compute_risk_coverage_curve(
        y_true=y_true,
        proba=proba,
        canonical_classes=classes,
        ood_distances=np.array([0.5, 0.6, 0.7, 1.5]),
        severe_invalid_flags=[False, False, False, False],
        strategy="combined",
        train_ood_threshold=1.2,
    )
    ood_point = next(p for p in curve if p["threshold_label"] == "Quality + Train-OOD")
    assert ood_point["abstained_count"] == 1
    assert ood_point["accepted_classes_count"] == 2
    assert "C" in ood_point["dropped_classes"]
