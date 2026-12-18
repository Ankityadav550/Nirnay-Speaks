from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import CBC_DATASET_PATH, RANDOM_SEED, TARGET_COLUMN
from app.evaluation import evaluate_model_on_test, run_stratified_cv
from app.main import app
from app.preprocessing import (
    analyze_duplicates,
    audit_dataset,
    build_preprocessor,
    load_cbc_dataframe,
    separate_features_and_target,
    split_train_test,
)
from app.train import run_baseline_experiments


def test_csv_loading_and_audit():
    df = load_cbc_dataframe(CBC_DATASET_PATH)
    assert len(df) == 1281
    assert TARGET_COLUMN in df.columns

    dedup_df, audit = audit_dataset(df, CBC_DATASET_PATH)
    assert audit["total_rows"] == 1281
    assert audit["num_features"] == 14
    assert TARGET_COLUMN not in audit["feature_columns"]
    assert audit["duplicate_analysis"]["exact_duplicate_count"] == 49
    assert audit["duplicate_analysis"]["duplicate_feature_groups_with_conflicting_labels"] == 0
    assert len(dedup_df) == 1232


def test_duplicate_conflict_reporting():
    sample = pd.DataFrame(
        [
            {"WBC": 5.0, "HGB": 12.0, "Diagnosis": "Healthy"},
            {"WBC": 5.0, "HGB": 12.0, "Diagnosis": "Healthy"},
            {"WBC": 9.0, "HGB": 8.0, "Diagnosis": "Anemia"},
            {"WBC": 9.0, "HGB": 8.0, "Diagnosis": "Healthy"},
        ]
    )
    dedup, report = analyze_duplicates(sample, "Diagnosis")
    assert report["original_row_count"] == 4
    assert report["exact_duplicate_count"] == 1
    assert report["duplicate_feature_groups_with_conflicting_labels"] == 1
    # Conflicting rows preserved for review, only exact duplicate dropped
    assert len(dedup) == 3


def test_target_separation_and_stratified_split():
    df = load_cbc_dataframe(CBC_DATASET_PATH)
    dedup_df, _ = audit_dataset(df, CBC_DATASET_PATH)
    X, y, num_cols, cat_cols = separate_features_and_target(dedup_df, TARGET_COLUMN)

    assert TARGET_COLUMN not in X.columns
    assert len(num_cols) == 14
    assert cat_cols == []

    X_train, X_test, y_train, y_test, split_info = split_train_test(X, y, random_state=RANDOM_SEED)
    assert split_info["stratified"] is True
    assert len(X_train) + len(X_test) == len(dedup_df)
    # Minority class (11 samples) must appear in both train and test
    assert set(y_train.unique()) == set(y.unique())
    assert set(y_test.unique()) == set(y.unique())


def test_preprocessor_fits_only_on_training_data():
    X_train = pd.DataFrame({"WBC": [4.0, 6.0, 8.0, 10.0], "HGB": [10.0, 12.0, 14.0, 16.0]})
    X_test = pd.DataFrame({"WBC": [100.0, 200.0], "HGB": [50.0, 60.0]})

    prep = build_preprocessor(["WBC", "HGB"], [], scale_numeric=True)
    prep.fit(X_train)
    scaler = prep.named_transformers_["num"].named_steps["scaler"]

    # Mean learned by StandardScaler must match X_train mean (7.0, 13.0), unaffected by X_test outliers
    assert pytest.approx(scaler.mean_[0], abs=1e-6) == 7.0
    assert pytest.approx(scaler.mean_[1], abs=1e-6) == 13.0


def test_full_training_metrics_cv_and_artifacts(tmp_path):
    artifacts_dir = tmp_path / "artifacts"
    results_dir = tmp_path / "results"

    output = run_baseline_experiments(
        csv_path=CBC_DATASET_PATH,
        artifacts_dir=artifacts_dir,
        results_dir=results_dir,
        random_state=RANDOM_SEED,
    )

    expected_models = {
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    }
    assert set(output["model_metrics"].keys()) == expected_models

    for model_key in expected_models:
        assert (artifacts_dir / f"{model_key}.joblib").exists()
        assert (artifacts_dir / f"{model_key}_metadata.json").exists()
        metrics = output["model_metrics"][model_key]
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["macro_f1"] <= 1.0
        cm = output["confusion_matrices"][model_key]
        assert len(cm["labels"]) == 9
        assert len(cm["matrix"]) == 9
        assert sum(sum(row) for row in cm["matrix"]) == output["summary"]["split_info"]["test_rows"]
        cv = output["cross_validation"][model_key]
        assert cv["n_folds"] == 5
        assert len(cv["fold_macro_f1"]) == 5

    assert (results_dir / "dataset_audit.json").exists()
    assert (results_dir / "experiment_summary.json").exists()
    assert (results_dir / "baseline_experiment_report.md").exists()


def test_fastapi_endpoints():
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["dataset_available"] is True

    audit = client.get("/audit")
    assert audit.status_code == 200
    assert audit.json()["total_rows"] == 1281

    missing_model = client.get("/models/does_not_exist/metrics")
    assert missing_model.status_code == 404


from app.reliability_audit import (
    run_class_imbalance_study,
    run_decision_tree_complexity_study,
    run_duplicate_and_near_duplicate_audit,
    run_experimental_validation,
    run_feature_ablation,
    run_leakage_and_dataset_audit,
    run_reliability_audit,
)


def test_reliability_audit_leakage_and_duplicates():
    df = load_cbc_dataframe(CBC_DATASET_PATH)
    dedup_df, _ = analyze_duplicates(df, TARGET_COLUMN)
    X, y, num_cols, _ = separate_features_and_target(dedup_df, TARGET_COLUMN)
    X_tr, _, y_tr, _, _ = split_train_test(X, y, random_state=RANDOM_SEED)

    leakage = run_leakage_and_dataset_audit(df, dedup_df, X_tr, y_tr, num_cols)
    assert leakage["pipeline_leakage_checks"]["target_column_in_features"] is False
    assert leakage["pipeline_leakage_checks"]["preprocessing_before_split"] is False
    assert leakage["single_feature_summary"]["single_feature_can_solve_task_alone"] is False
    assert len(leakage["anomalous_clinical_values"]) > 0

    dups = run_duplicate_and_near_duplicate_audit(df, dedup_df, num_cols)
    assert dups["original_dataset"]["exact_duplicate_count"] == 49
    assert dups["deduplicated_dataset"]["exact_test_in_train_count"] == 0
    assert dups["original_dataset"]["if_split_without_dedup_exact_test_in_train_count"] > 0


def test_reliability_audit_ablation_tree_complexity_and_files(tmp_path):
    out = run_reliability_audit(CBC_DATASET_PATH, tmp_path)

    assert len(out["repeated_holdout_results"]["repeated_holdout_summary"]) == 5
    assert len(out["feature_ablation_results"]["experiments"]) == 4
    assert len(out["decision_tree_complexity_results"]["regimes"]) == 5
    assert len(out["class_imbalance_analysis"]["model_comparisons"]) == 4

    for fname in [
        "leakage_audit.json",
        "duplicate_audit.json",
        "repeated_holdout_results.json",
        "feature_ablation_results.json",
        "decision_tree_complexity_results.json",
        "class_imbalance_analysis.json",
        "reliability_audit_report.md",
    ]:
        assert (tmp_path / fname).exists()


def test_reliability_audit_fastapi_endpoints():
    client = TestClient(app)
    resp = client.get("/reliability-audit")
    assert resp.status_code in (200, 404)
