from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import (
    ARTIFACTS_DIR,
    CBC_DATASET_FILENAME,
    CBC_DATASET_PATH,
    DEFAULT_CV_FOLDS,
    RANDOM_SEED,
    RESULTS_DIR,
    TARGET_COLUMN,
)
from .evaluation import evaluate_model_on_test, run_stratified_cv
from .preprocessing import (
    audit_dataset,
    build_preprocessor,
    load_cbc_dataframe,
    separate_features_and_target,
    split_train_test,
)


def get_baseline_model_specs(random_state: int = RANDOM_SEED) -> List[Dict[str, Any]]:
    """Baseline multiclass classifiers with model-appropriate preprocessing."""
    return [
        {
            "key": "logistic_regression",
            "display_name": "Logistic Regression",
            "scale_numeric": True,
            "preprocessing_note": "Median imputation + StandardScaler (required for linear optimization)",
            "estimator_factory": lambda: LogisticRegression(
                max_iter=2000,
                random_state=random_state,
            ),
        },
        {
            "key": "decision_tree",
            "display_name": "Decision Tree Classifier",
            "scale_numeric": False,
            "preprocessing_note": "Median imputation (no scaling needed for tree splits)",
            "estimator_factory": lambda: DecisionTreeClassifier(
                random_state=random_state,
            ),
        },
        {
            "key": "random_forest",
            "display_name": "Random Forest Classifier",
            "scale_numeric": False,
            "preprocessing_note": "Median imputation (no scaling needed for tree ensemble)",
            "estimator_factory": lambda: RandomForestClassifier(
                n_estimators=200,
                random_state=random_state,
                n_jobs=-1,
            ),
        },
        {
            "key": "extra_trees",
            "display_name": "Extra Trees Classifier",
            "scale_numeric": False,
            "preprocessing_note": "Median imputation (no scaling needed for randomized trees)",
            "estimator_factory": lambda: ExtraTreesClassifier(
                n_estimators=200,
                random_state=random_state,
                n_jobs=-1,
            ),
        },
        {
            "key": "hist_gradient_boosting",
            "display_name": "HistGradientBoosting Classifier",
            "scale_numeric": False,
            "preprocessing_note": "Median imputation (no scaling needed for histogram boosting)",
            "estimator_factory": lambda: HistGradientBoostingClassifier(
                random_state=random_state,
            ),
        },
    ]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _generate_markdown_report(
    audit_report: Dict[str, Any],
    split_info: Dict[str, Any],
    summary: Dict[str, Any],
    model_metrics: Dict[str, Any],
    cv_results: Dict[str, Any],
    classification_reports: Dict[str, Any],
) -> str:
    dup = audit_report["duplicate_analysis"]
    post_imbalance = audit_report["post_deduplication_summary"]["class_imbalance_analysis"]
    comparison_rows = summary["comparison_table"]

    lines = [
        "# Nirnay Speak — Stage 3 Baseline Experiment Report",
        "",
        f"- **Generated (UTC):** {summary['trained_at']}",
        f"- **Dataset:** `{audit_report['dataset_name']}`",
        f"- **Target Column:** `{audit_report['target_column']}` ({post_imbalance.get('num_classes')} classes)",
        f"- **Random Seed:** `{summary['random_seed']}`",
        "- **Purpose:** Exploratory multiclass dataset classification baselines for Stage 3 research. **Not a clinical diagnostic system.**",
        "",
        "## 1. Dataset Characteristics & Audit",
        f"- **Original rows:** {audit_report['total_rows']} across {audit_report['num_columns']} columns ({audit_report['num_features']} numeric CBC features + target).",
        f"- **Missing values:** {audit_report['total_missing_values']} missing cells across all columns.",
        f"- **Invalid numerical values:** {audit_report['total_invalid_numerical_values']} invalid entries.",
        f"- **Constant features:** {len(audit_report['constant_features'])}",
        "",
        "## 2. Duplicate Analysis & Handling",
        f"- **Original row count:** {dup['original_row_count']}",
        f"- **Exact duplicate rows:** {dup['exact_duplicate_count']}",
        f"- **Duplicates with identical labels:** {dup['duplicate_rows_with_identical_labels']}",
        f"- **Feature groups with conflicting labels:** {dup['duplicate_feature_groups_with_conflicting_labels']}",
        f"- **Deduplicated row count:** {dup['deduplicated_row_count']}",
        f"- **Decision:** {dup['duplicate_handling_strategy']}",
        "",
        "## 3. Preprocessing & Leakage-Free Split",
        f"- **Split Strategy:** {split_info['strategy']} ({int(split_info['train_size']*100)}% train = {split_info['train_rows']} rows / {int(split_info['test_size']*100)}% test = {split_info['test_rows']} rows).",
        "- **Leakage Prevention:** Train/test split is performed prior to fitting any imputer, scaler, or encoder. Each model wraps its preprocessing inside a `scikit-learn` `Pipeline` fitted strictly on `X_train`.",
        "- **Model-Specific Scaling:** `LogisticRegression` applies `StandardScaler` after median imputation; tree-based models apply median imputation without feature scaling.",
        "",
        "## 4. Class Imbalance (Deduplicated Dataset)",
        f"- **Majority class:** `{post_imbalance['majority_class']['label']}` ({post_imbalance['majority_class']['count']} rows, {post_imbalance['majority_class']['percentage']}%)",
        f"- **Minority class:** `{post_imbalance['minority_class']['label']}` ({post_imbalance['minority_class']['count']} rows, {post_imbalance['minority_class']['percentage']}%)",
        f"- **Imbalance ratio:** {post_imbalance['imbalance_ratio']} : 1 ({post_imbalance['imbalance_severity']})",
        "",
        "## 5. Held-Out Test Set Model Comparison",
        "",
        "| Model | Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Log Loss | CV Mean Macro F1 |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for row in comparison_rows:
        cv_str = f"{row['cv_mean_macro_f1']} ± {row['cv_std_macro_f1']}" if row.get("cv_mean_macro_f1") is not None else "N/A"
        roc_str = str(row["roc_auc_ovr"]) if row.get("roc_auc_ovr") is not None else "N/A"
        ll_str = str(row["log_loss"]) if row.get("log_loss") is not None else "N/A"
        lines.append(
            f"| {row['display_name']} | {row['accuracy']} | {row['balanced_accuracy']} | "
            f"{row['macro_f1']} | {row['weighted_f1']} | {roc_str} | {ll_str} | {cv_str} |"
        )

    top_model = comparison_rows[0] if comparison_rows else None
    if top_model:
        lines.extend([
            "",
            f"Top held-out **Macro F1** in this baseline run: **{top_model['display_name']}** (`{top_model['macro_f1']}`). "
            "Note that higher dataset accuracy or Macro F1 does **not** establish clinical safety or suitability for patient care.",
        ])

    lines.extend([
        "",
        "## 6. Cross-Validation Summary (Training Split Only)",
    ])
    for key, cv in cv_results.items():
        display = model_metrics[key]["display_name"]
        lines.append(
            f"- **{display}:** {cv['n_folds']}-fold {cv['cv_method']} -> Mean Macro F1 = `{cv['mean_macro_f1']}`, "
            f"Std = `{cv['std_macro_f1']}`, Folds = `{cv['fold_macro_f1']}`. ({cv['note']})"
        )

    if top_model:
        top_key = top_model["model_key"]
        lines.extend([
            "",
            f"## 7. Per-Class Performance Highlight ({top_model['display_name']})",
            "",
            "| Diagnosis Class | Precision | Recall | F1 | Test Support |",
            "|---|---|---|---|---|",
        ])
        for cls_row in classification_reports[top_key]:
            lines.append(
                f"| {cls_row['label']} | {cls_row['precision']} | {cls_row['recall']} | {cls_row['f1']} | {cls_row['support']} |"
            )

    lines.extend([
        "",
        "## 8. Scientific Limitations & Scope",
        "- **Class Imbalance & Minority Support:** Rare classes such as `Leukemia with thrombocytopenia` (11 deduplicated rows; 2 held-out test samples) yield noisy per-class estimates.",
        "- **Duplicate Records:** 49 exact duplicate rows existed in the source CSV; removing them reduces optimism bias, though hidden near-duplicates or cohort artifacts may still exist.",
        "- **No External Clinical Validation:** Labels reflect dataset annotations rather than adjudicated clinical ground truth. Models have not been calibrated or evaluated for real-world hospital generalization.",
        "- **Future Stage 4 Work:** Calibration, predictive uncertainty estimation, selective prediction, and abstention policies will build directly on these saved `Pipeline` probability outputs.",
        "",
        "## 9. Reproducibility",
        f"- Fixed random seed: `{summary['random_seed']}`",
        "- Run `python -m app.train` inside `backend/` (or `POST /train`) to regenerate all artifacts and JSON/Markdown reports deterministically.",
        "",
    ])
    return "\n".join(lines)


def run_baseline_experiments(
    csv_path: Path = CBC_DATASET_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    results_dir: Path = RESULTS_DIR,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Execute full Stage 3 pipeline: audit -> dedup -> split -> train -> CV -> test eval -> save artifacts & reports."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_cbc_dataframe(csv_path)
    dedup_df, audit_report = audit_dataset(raw_df, csv_path)

    X, y, numerical_features, categorical_features = separate_features_and_target(dedup_df, TARGET_COLUMN)
    X_train, X_test, y_train, y_test, split_info = split_train_test(
        X, y, random_state=random_state
    )

    class_labels = [
        str(label)
        for label in dedup_df[TARGET_COLUMN].astype(str).value_counts().index.tolist()
    ]

    trained_at = datetime.now(timezone.utc).isoformat()
    model_specs = get_baseline_model_specs(random_state=random_state)

    model_metrics: Dict[str, Any] = {}
    confusion_matrices: Dict[str, Any] = {}
    classification_reports: Dict[str, Any] = {}
    cross_validation: Dict[str, Any] = {}
    models_registry: Dict[str, Any] = {}
    comparison_table: List[Dict[str, Any]] = []

    for spec in model_specs:
        key = spec["key"]
        preprocessor = build_preprocessor(
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            scale_numeric=spec["scale_numeric"],
        )
        estimator = spec["estimator_factory"]()
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", estimator)])

        # Cross-validation strictly on training split
        cv_result = run_stratified_cv(
            pipeline_template=pipeline,
            X_train=X_train,
            y_train=y_train,
            requested_folds=DEFAULT_CV_FOLDS,
            random_state=random_state,
        )

        # Fit final baseline pipeline on training split only
        pipeline.fit(X_train, y_train)

        # Evaluate on held-out test split
        test_eval = evaluate_model_on_test(
            pipeline=pipeline,
            X_test=X_test,
            y_test=y_test,
            class_labels=class_labels,
        )

        # Save pipeline artifact (includes preprocessing + classifier)
        artifact_filename = f"{key}.joblib"
        artifact_path = artifacts_dir / artifact_filename
        joblib.dump(pipeline, artifact_path)

        metadata = {
            "model_key": key,
            "model_name": spec["display_name"],
            "dataset_name": CBC_DATASET_FILENAME,
            "feature_list": list(X.columns),
            "numerical_features": numerical_features,
            "categorical_features": categorical_features,
            "target_name": TARGET_COLUMN,
            "class_labels": class_labels,
            "trained_at": trained_at,
            "random_seed": random_state,
            "split_info": split_info,
            "dataset_row_counts": {
                "original_rows": audit_report["total_rows"],
                "deduplicated_rows": int(len(dedup_df)),
                "train_rows": split_info["train_rows"],
                "test_rows": split_info["test_rows"],
            },
            "preprocessing_config": {
                "scale_numeric": spec["scale_numeric"],
                "numeric_imputer": "median",
                "categorical_imputer": "most_frequent",
                "categorical_encoder": "OneHotEncoder(handle_unknown='ignore')",
                "description": spec["preprocessing_note"],
            },
            "model_config": estimator.get_params(),
            "artifact_filename": artifact_filename,
            "supports_predict_proba": hasattr(pipeline, "predict_proba"),
        }
        metadata_path = artifacts_dir / f"{key}_metadata.json"
        _write_json(metadata_path, metadata)

        models_registry[key] = {
            "model_key": key,
            "display_name": spec["display_name"],
            "artifact_filename": artifact_filename,
            "metadata_filename": f"{key}_metadata.json",
            "trained_at": trained_at,
            "preprocessing": metadata["preprocessing_config"],
            "model_config": metadata["model_config"],
            "supports_predict_proba": metadata["supports_predict_proba"],
        }

        metrics_entry = {
            "model_key": key,
            "display_name": spec["display_name"],
            **test_eval["metrics"],
            "cv_mean_macro_f1": cv_result["mean_macro_f1"],
            "cv_std_macro_f1": cv_result["std_macro_f1"],
        }
        model_metrics[key] = metrics_entry
        confusion_matrices[key] = {
            "model_key": key,
            "display_name": spec["display_name"],
            **test_eval["confusion_matrix"],
        }
        classification_reports[key] = test_eval["classification_report"]
        cross_validation[key] = {
            "model_key": key,
            "display_name": spec["display_name"],
            **cv_result,
        }

        comparison_table.append(metrics_entry)

    comparison_table.sort(key=lambda r: (r["macro_f1"] or 0.0, r["balanced_accuracy"] or 0.0), reverse=True)

    experiment_summary = {
        "stage": "Stage 3: Baseline ML Experiments",
        "dataset_name": CBC_DATASET_FILENAME,
        "target_column": TARGET_COLUMN,
        "feature_columns": list(X.columns),
        "num_features": int(X.shape[1]),
        "num_classes": len(class_labels),
        "class_labels": class_labels,
        "trained_at": trained_at,
        "random_seed": random_state,
        "original_rows": audit_report["total_rows"],
        "deduplicated_rows": int(len(dedup_df)),
        "duplicates_removed": audit_report["duplicate_analysis"]["rows_removed"],
        "split_info": split_info,
        "models_trained": [spec["key"] for spec in model_specs],
        "best_macro_f1_model": comparison_table[0]["model_key"] if comparison_table else None,
        "comparison_table": comparison_table,
        "scientific_notice": (
            "Experimental dataset classification baseline only. Not clinically validated and not "
            "intended for patient diagnosis or medical decision-making."
        ),
    }

    _write_json(artifacts_dir / "models_registry.json", models_registry)
    _write_json(results_dir / "dataset_audit.json", audit_report)
    _write_json(results_dir / "experiment_summary.json", experiment_summary)
    _write_json(results_dir / "model_metrics.json", model_metrics)
    _write_json(results_dir / "confusion_matrices.json", confusion_matrices)
    _write_json(results_dir / "classification_reports.json", classification_reports)
    _write_json(results_dir / "cross_validation.json", cross_validation)

    report_md = _generate_markdown_report(
        audit_report=audit_report,
        split_info=split_info,
        summary=experiment_summary,
        model_metrics=model_metrics,
        cv_results=cross_validation,
        classification_reports=classification_reports,
    )
    with open(results_dir / "baseline_experiment_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    return {
        "audit": audit_report,
        "summary": experiment_summary,
        "model_metrics": model_metrics,
        "confusion_matrices": confusion_matrices,
        "classification_reports": classification_reports,
        "cross_validation": cross_validation,
        "models": models_registry,
    }


def load_saved_results(results_dir: Path = RESULTS_DIR, artifacts_dir: Path = ARTIFACTS_DIR) -> Dict[str, Any]:
    """Load persisted Stage 3 JSON results if experiments have been executed."""
    required = [
        "dataset_audit.json",
        "experiment_summary.json",
        "model_metrics.json",
        "confusion_matrices.json",
        "classification_reports.json",
        "cross_validation.json",
    ]
    if not all((results_dir / name).exists() for name in required):
        return {}

    def _read(path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    registry_path = artifacts_dir / "models_registry.json"
    models = _read(registry_path) if registry_path.exists() else {}

    return {
        "audit": _read(results_dir / "dataset_audit.json"),
        "summary": _read(results_dir / "experiment_summary.json"),
        "model_metrics": _read(results_dir / "model_metrics.json"),
        "confusion_matrices": _read(results_dir / "confusion_matrices.json"),
        "classification_reports": _read(results_dir / "classification_reports.json"),
        "cross_validation": _read(results_dir / "cross_validation.json"),
        "models": models,
    }


if __name__ == "__main__":
    output = run_baseline_experiments()
    print(f"Trained {len(output['summary']['models_trained'])} baseline models on {output['summary']['deduplicated_rows']} deduplicated CBC rows.")
    for row in output["summary"]["comparison_table"]:
        print(
            f" - {row['display_name']}: Accuracy={row['accuracy']}, "
            f"BalancedAcc={row['balanced_accuracy']}, MacroF1={row['macro_f1']}, "
            f"WeightedF1={row['weighted_f1']}, CV_MacroF1={row['cv_mean_macro_f1']}"
        )
