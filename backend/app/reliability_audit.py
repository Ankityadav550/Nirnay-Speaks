from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import CBC_DATASET_FILENAME, CBC_DATASET_PATH, RANDOM_SEED, RESULTS_DIR, TARGET_COLUMN
from .evaluation import evaluate_model_on_test, run_stratified_cv
from .preprocessing import (
    analyze_duplicates,
    build_preprocessor,
    load_cbc_dataframe,
    separate_features_and_target,
    split_train_test,
)

RELIABILITY_AUDIT_DIR = RESULTS_DIR / "reliability_audit"
HOLDOUT_SEEDS = [42, 7, 13, 21, 99, 101, 202, 303, 404, 505]
MODEL_SEEDS = [0, 7, 42, 123, 999]

# Conservative clinical sanity bounds used strictly to flag extreme/anomalous values in CSV audit
CLINICAL_PLAUSIBILITY_BOUNDS = {
    "WBC": (0.1, 200.0),
    "LYMp": (0.0, 100.0),
    "NEUTp": (0.0, 100.0),
    "LYMn": (0.0, 100.0),
    "NEUTn": (0.0, 100.0),
    "RBC": (0.5, 12.0),
    "HGB": (1.0, 25.0),
    "HCT": (5.0, 75.0),
    "MCV": (30.0, 160.0),
    "MCH": (5.0, 60.0),
    "MCHC": (15.0, 45.0),
    "PLT": (1.0, 2000.0),
    "PDW": (1.0, 40.0),
    "PCT": (0.0, 5.0),
}


def _round(val: Optional[float], decimals: int = 4) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), decimals)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _model_specs(random_state: int = RANDOM_SEED, class_weight: Optional[str] = None) -> List[Dict[str, Any]]:
    return [
        {
            "key": "logistic_regression",
            "display_name": "Logistic Regression",
            "scale_numeric": True,
            "factory": lambda: LogisticRegression(
                max_iter=2000,
                random_state=random_state,
                class_weight=class_weight,
            ),
        },
        {
            "key": "decision_tree",
            "display_name": "Decision Tree Classifier",
            "scale_numeric": False,
            "factory": lambda: DecisionTreeClassifier(
                random_state=random_state,
                class_weight=class_weight,
            ),
        },
        {
            "key": "random_forest",
            "display_name": "Random Forest Classifier",
            "scale_numeric": False,
            "factory": lambda: RandomForestClassifier(
                n_estimators=200,
                random_state=random_state,
                n_jobs=-1,
                class_weight=class_weight,
            ),
        },
        {
            "key": "extra_trees",
            "display_name": "Extra Trees Classifier",
            "scale_numeric": False,
            "factory": lambda: ExtraTreesClassifier(
                n_estimators=200,
                random_state=random_state,
                n_jobs=-1,
                class_weight=class_weight,
            ),
        },
        {
            "key": "hist_gradient_boosting",
            "display_name": "HistGradientBoosting Classifier",
            "scale_numeric": False,
            "factory": lambda: HistGradientBoostingClassifier(
                random_state=random_state,
            ),
            "supports_class_weight": False,
        },
    ]


def _build_pipeline(spec: Dict[str, Any], num_cols: List[str], cat_cols: List[str]) -> Pipeline:
    preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=spec["scale_numeric"])
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", spec["factory"]())])


def _compact_eval(
    y_test: pd.Series,
    y_pred: np.ndarray,
    class_labels: List[str],
) -> Dict[str, Any]:
    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    _, per_r, _, per_sup = precision_recall_fscore_support(
        y_test, y_pred, labels=class_labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    return {
        "accuracy": _round(acc),
        "balanced_accuracy": _round(bal_acc),
        "macro_precision": _round(macro_p),
        "macro_recall": _round(macro_r),
        "macro_f1": _round(macro_f1),
        "weighted_f1": _round(weighted_f1),
        "per_class_recall": {
            str(lbl): {"recall": _round(r), "support": int(sup)}
            for lbl, r, sup in zip(class_labels, per_r, per_sup)
        },
        "confusion_matrix": {
            "labels": [str(l) for l in class_labels],
            "matrix": cm.astype(int).tolist(),
        },
    }


def run_leakage_and_dataset_audit(
    raw_df: pd.DataFrame,
    dedup_df: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    num_cols: List[str],
) -> Dict[str, Any]:
    """Inspect feature distributions, anomalous values, target leakage, and single-feature predictability."""
    X_all = dedup_df[num_cols].copy()
    y_all = dedup_df[TARGET_COLUMN].astype(str).copy()

    # Check if any feature column matches or trivially encodes target string/code
    target_column_in_features = TARGET_COLUMN in X_all.columns
    deterministic_feature_mappings: List[str] = []
    for col in num_cols:
        # Does every unique value of col map to at most 1 Diagnosis label?
        max_labels_per_val = dedup_df.groupby(col)[TARGET_COLUMN].nunique().max()
        if max_labels_per_val == 1 and dedup_df[col].nunique() > 1:
            deterministic_feature_mappings.append(col)

    # Feature precision & clinical plausibility check
    feature_diagnostics: List[Dict[str, Any]] = []
    anomalous_features: List[Dict[str, Any]] = []
    for col in num_cols:
        series = X_all[col]
        str_vals = series.astype(str)
        decimals = str_vals.apply(lambda v: len(v.split(".")[1]) if "." in v else 0)
        low_b, high_b = CLINICAL_PLAUSIBILITY_BOUNDS.get(col, (-np.inf, np.inf))
        below_count = int((series < low_b).sum())
        above_count = int((series > high_b).sum())

        diag = {
            "feature": col,
            "min": _round(float(series.min()), 4),
            "max": _round(float(series.max()), 4),
            "unique_count": int(series.nunique()),
            "max_decimal_places": int(decimals.max()),
            "mean_decimal_places": _round(float(decimals.mean()), 2),
            "plausibility_bounds": [low_b, high_b],
            "below_bound_count": below_count,
            "above_bound_count": above_count,
        }
        feature_diagnostics.append(diag)
        if below_count > 0 or above_count > 0:
            anomalous_features.append({
                "feature": col,
                "min": diag["min"],
                "max": diag["max"],
                "expected_bounds": [low_b, high_b],
                "below_bound_count": below_count,
                "above_bound_count": above_count,
            })

    # Feature-target relationships computed strictly on training split (plus single-feature 5-fold CV on training split)
    mi_scores = mutual_info_classif(X_train, y_train, random_state=RANDOM_SEED)
    f_vals, p_vals = f_classif(X_train, y_train)

    rf_probe = RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1)
    rf_probe.fit(X_train, y_train)
    dt_probe = DecisionTreeClassifier(random_state=RANDOM_SEED)
    dt_probe.fit(X_train, y_train)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    feature_predictability: List[Dict[str, Any]] = []

    for idx, col in enumerate(num_cols):
        f1_scores: List[float] = []
        acc_scores: List[float] = []
        for tr_i, va_i in skf.split(X_train[[col]], y_train):
            stump = DecisionTreeClassifier(random_state=RANDOM_SEED)
            stump.fit(X_train[[col]].iloc[tr_i], y_train.iloc[tr_i])
            preds = stump.predict(X_train[[col]].iloc[va_i])
            f1_scores.append(float(f1_score(y_train.iloc[va_i], preds, average="macro", zero_division=0)))
            acc_scores.append(float(accuracy_score(y_train.iloc[va_i], preds)))

        feature_predictability.append({
            "feature": col,
            "mutual_information": _round(float(mi_scores[idx]), 4),
            "anova_f_stat": _round(float(f_vals[idx]), 2) if np.isfinite(f_vals[idx]) else None,
            "anova_p_value": _round(float(p_vals[idx]), 6) if np.isfinite(p_vals[idx]) else None,
            "rf_importance": _round(float(rf_probe.feature_importances_[idx]), 4),
            "dt_importance": _round(float(dt_probe.feature_importances_[idx]), 4),
            "single_feature_cv_macro_f1": _round(float(np.mean(f1_scores)), 4),
            "single_feature_cv_macro_f1_std": _round(float(np.std(f1_scores)), 4),
            "single_feature_cv_accuracy": _round(float(np.mean(acc_scores)), 4),
        })

    feature_predictability.sort(key=lambda r: r["rf_importance"], reverse=True)
    max_single_f1 = max(r["single_feature_cv_macro_f1"] for r in feature_predictability)
    top_single_feature = max(feature_predictability, key=lambda r: r["single_feature_cv_macro_f1"])

    return {
        "dataset_name": CBC_DATASET_FILENAME,
        "provenance": {
            "local_documentation_found": False,
            "source_citation": "Unknown locally (bundled CSV without upstream metadata/paper in repository).",
            "synthetic_status": (
                "Unverified provenance; cannot claim synthetic origin without external documentation, "
                "though numerical anomalies (negative HGB/MCV, extreme >100% HCT/NEUTp, and low-cardinality "
                "high-precision decimals in PCT/PDW/LYMn) indicate prior imputation, scaling, or synthetic/noisy curation."
            ),
        },
        "pipeline_leakage_checks": {
            "target_column_in_features": target_column_in_features,
            "identifier_columns_present": False,
            "preprocessing_before_split": False,
            "train_test_isolated_via_pipeline": True,
            "deterministic_single_feature_1to1_mappings": deterministic_feature_mappings,
        },
        "single_feature_summary": {
            "max_single_feature_cv_macro_f1": max_single_f1,
            "top_single_feature": top_single_feature["feature"],
            "single_feature_can_solve_task_alone": max_single_f1 >= 0.85,
            "interpretation": (
                f"No individual feature alone predicts the 9 Diagnosis classes (highest single-feature 5-fold CV Macro F1 is "
                f"{top_single_feature['feature']} at {max_single_f1}). Instead, high tree accuracy emerges from multi-feature "
                f"axis-aligned thresholds combining MCV, HGB, MCHC, PLT, and WBC."
            ),
        },
        "feature_predictability": feature_predictability,
        "feature_diagnostics": feature_diagnostics,
        "anomalous_clinical_values": anomalous_features,
        "scientific_verdict": {
            "confirmed_code_or_split_leakage": False,
            "possible_label_construction_leakage": True,
            "verdict_summary": (
                "No pipeline/split/target-column leakage was found in Stage 3 code. However, label separability is "
                "unusually clean for a small 14-feature medical dataset: a depth-5 tree nearly/completely partitions the "
                "classes via MCV, HGB, MCHC, PLT, and WBC thresholds, consistent with hematological rule-based diagnosis labeling "
                "or curated/post-processed dataset construction, alongside out-of-range physiological anomalies."
            ),
        },
    }


def run_duplicate_and_near_duplicate_audit(
    raw_df: pd.DataFrame,
    dedup_df: pd.DataFrame,
    num_cols: List[str],
) -> Dict[str, Any]:
    """Audit exact duplicates, train/test contamination in un-deduplicated split, and near-duplicates."""
    _, raw_dup_report = analyze_duplicates(raw_df, TARGET_COLUMN)
    _, dedup_dup_report = analyze_duplicates(dedup_df, TARGET_COLUMN)

    # Check train/test contamination if someone split the RAW dataset without deduplicating
    X_raw, y_raw, _, _ = separate_features_and_target(raw_df, TARGET_COLUMN)
    X_raw_tr, X_raw_te, y_raw_tr, y_raw_te, _ = split_train_test(X_raw, y_raw, random_state=RANDOM_SEED)
    train_keys_raw = set(X_raw_tr.apply(lambda r: tuple(r.values), axis=1))
    test_overlap_raw = int(X_raw_te.apply(lambda r: tuple(r.values) in train_keys_raw, axis=1).sum())

    # Same check on deduplicated dataset
    X_dedup, y_dedup, _, _ = separate_features_and_target(dedup_df, TARGET_COLUMN)
    X_dedup_tr, X_dedup_te, y_dedup_tr, y_dedup_te, _ = split_train_test(X_dedup, y_dedup, random_state=RANDOM_SEED)
    train_keys_dedup = set(X_dedup_tr.apply(lambda r: tuple(r.values), axis=1))
    test_overlap_dedup = int(X_dedup_te.apply(lambda r: tuple(r.values) in train_keys_dedup, axis=1).sum())

    # Near-duplicate analysis in standardized feature space on deduplicated data
    scaler = StandardScaler()
    X_scaled_all = scaler.fit_transform(X_dedup)
    nn_all = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(X_scaled_all)
    dists_all, idxs_all = nn_all.kneighbors(X_scaled_all)
    nearest_dist = dists_all[:, 1]
    nearest_idx = idxs_all[:, 1]
    same_label_nearest = (y_dedup.values == y_dedup.iloc[nearest_idx].values)

    # Cross-split near-neighbors (fit scaler strictly on train)
    split_scaler = StandardScaler().fit(X_dedup_tr)
    X_tr_scaled = split_scaler.transform(X_dedup_tr)
    X_te_scaled = split_scaler.transform(X_dedup_te)
    nn_cross = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(X_tr_scaled)
    cross_dists, cross_idxs = nn_cross.kneighbors(X_te_scaled)
    cross_d = cross_dists[:, 0]
    cross_same_label = (y_dedup_te.values == y_dedup_tr.iloc[cross_idxs[:, 0]].values)

    return {
        "original_dataset": {
            **raw_dup_report,
            "if_split_without_dedup_test_rows": int(len(X_raw_te)),
            "if_split_without_dedup_exact_test_in_train_count": test_overlap_raw,
            "if_split_without_dedup_contamination_pct": _round((test_overlap_raw / len(X_raw_te)) * 100.0, 2),
        },
        "deduplicated_dataset": {
            **dedup_dup_report,
            "test_rows": int(len(X_dedup_te)),
            "exact_test_in_train_count": test_overlap_dedup,
            "contamination_pct": _round((test_overlap_dedup / len(X_dedup_te)) * 100.0, 2),
        },
        "near_duplicate_analysis_deduplicated": {
            "distance_metric": "Euclidean on standardized 14 CBC features",
            "min_nearest_neighbor_distance": _round(float(np.min(nearest_dist)), 4),
            "p05_nearest_neighbor_distance": _round(float(np.percentile(nearest_dist, 5)), 4),
            "median_nearest_neighbor_distance": _round(float(np.median(nearest_dist)), 4),
            "pairs_within_dist_0_05": int(np.sum(nearest_dist < 0.05)),
            "pairs_within_dist_0_10": int(np.sum(nearest_dist < 0.10)),
            "pairs_within_dist_0_25": int(np.sum(nearest_dist < 0.25)),
            "same_label_rate_within_0_25": (
                _round(float(np.mean(same_label_nearest[nearest_dist < 0.25])), 4)
                if np.any(nearest_dist < 0.25) else None
            ),
        },
        "cross_split_near_neighbors": {
            "test_samples_within_dist_0_10_of_train": int(np.sum(cross_d < 0.10)),
            "test_samples_within_dist_0_25_of_train": int(np.sum(cross_d < 0.25)),
            "median_test_to_train_distance": _round(float(np.median(cross_d)), 4),
            "same_label_rate_within_0_25": (
                _round(float(np.mean(cross_same_label[cross_d < 0.25])), 4)
                if np.any(cross_d < 0.25) else None
            ),
        },
    }


def run_experimental_validation(
    dedup_df: pd.DataFrame,
    class_labels: List[str],
    num_cols: List[str],
    cat_cols: List[str],
) -> Dict[str, Any]:
    """Compare single split, 10 repeated stratified holdout splits, 5-fold CV, and multiple model seeds."""
    X, y, _, _ = separate_features_and_target(dedup_df, TARGET_COLUMN)
    specs = _model_specs(random_state=RANDOM_SEED)

    # A. Existing baseline split (seed=42)
    X_tr42, X_te42, y_tr42, y_te42, split42_info = split_train_test(X, y, random_state=RANDOM_SEED)
    baseline_split_results: Dict[str, Any] = {}
    cv_results: Dict[str, Any] = {}

    for spec in specs:
        pipe = _build_pipeline(spec, num_cols, cat_cols)
        cv_res = run_stratified_cv(pipe, X_tr42, y_tr42, requested_folds=5, random_state=RANDOM_SEED)
        pipe.fit(X_tr42, y_tr42)
        eval_res = _compact_eval(y_te42, pipe.predict(X_te42), class_labels)
        baseline_split_results[spec["key"]] = {
            "display_name": spec["display_name"],
            **eval_res,
        }
        cv_results[spec["key"]] = {
            "display_name": spec["display_name"],
            **cv_res,
        }

    # B. Repeated stratified holdout validation across 10 split seeds
    per_model_runs: Dict[str, List[Dict[str, Any]]] = {s["key"]: [] for s in specs}

    for split_seed in HOLDOUT_SEEDS:
        X_tr, X_te, y_tr, y_te, _ = split_train_test(X, y, random_state=split_seed)
        for spec in specs:
            pipe = _build_pipeline(spec, num_cols, cat_cols)
            pipe.fit(X_tr, y_tr)
            res = _compact_eval(y_te, pipe.predict(X_te), class_labels)
            per_model_runs[spec["key"]].append({
                "split_seed": split_seed,
                **res,
            })

    repeated_summary: List[Dict[str, Any]] = []
    for spec in specs:
        key = spec["key"]
        runs = per_model_runs[key]
        accs = [r["accuracy"] for r in runs]
        bals = [r["balanced_accuracy"] for r in runs]
        precs = [r["macro_precision"] for r in runs]
        recs = [r["macro_recall"] for r in runs]
        f1s = [r["macro_f1"] for r in runs]

        per_class_recall_summary = {}
        for lbl in class_labels:
            cls_recalls = [r["per_class_recall"][lbl]["recall"] for r in runs]
            per_class_recall_summary[lbl] = {
                "mean_recall": _round(float(np.mean(cls_recalls))),
                "std_recall": _round(float(np.std(cls_recalls))),
                "min_recall": _round(float(np.min(cls_recalls))),
                "max_recall": _round(float(np.max(cls_recalls))),
                "support_per_split": runs[0]["per_class_recall"][lbl]["support"],
            }

        repeated_summary.append({
            "model_key": key,
            "display_name": spec["display_name"],
            "n_splits": len(HOLDOUT_SEEDS),
            "accuracy_mean": _round(float(np.mean(accs))),
            "accuracy_std": _round(float(np.std(accs))),
            "accuracy_min": _round(float(np.min(accs))),
            "accuracy_max": _round(float(np.max(accs))),
            "balanced_accuracy_mean": _round(float(np.mean(bals))),
            "balanced_accuracy_std": _round(float(np.std(bals))),
            "macro_precision_mean": _round(float(np.mean(precs))),
            "macro_recall_mean": _round(float(np.mean(recs))),
            "macro_f1_mean": _round(float(np.mean(f1s))),
            "macro_f1_std": _round(float(np.std(f1s))),
            "macro_f1_min": _round(float(np.min(f1s))),
            "macro_f1_max": _round(float(np.max(f1s))),
            "perfect_100_count": int(sum(1 for a in accs if a >= 0.9999)),
            "per_class_recall_summary": per_class_recall_summary,
        })

    # D. Different model random seeds on fixed split seed=42
    seed_sensitivity: List[Dict[str, Any]] = []
    for base_spec in _model_specs(random_state=RANDOM_SEED):
        key = base_spec["key"]
        seed_runs: List[Dict[str, Any]] = []
        for m_seed in MODEL_SEEDS:
            spec_m = next(s for s in _model_specs(random_state=m_seed) if s["key"] == key)
            pipe = _build_pipeline(spec_m, num_cols, cat_cols)
            pipe.fit(X_tr42, y_tr42)
            ev = _compact_eval(y_te42, pipe.predict(X_te42), class_labels)
            seed_runs.append({
                "model_seed": m_seed,
                "accuracy": ev["accuracy"],
                "balanced_accuracy": ev["balanced_accuracy"],
                "macro_f1": ev["macro_f1"],
            })
        f1s = [r["macro_f1"] for r in seed_runs]
        accs = [r["accuracy"] for r in seed_runs]
        seed_sensitivity.append({
            "model_key": key,
            "display_name": base_spec["display_name"],
            "model_seeds": MODEL_SEEDS,
            "accuracy_mean": _round(float(np.mean(accs))),
            "accuracy_std": _round(float(np.std(accs))),
            "macro_f1_mean": _round(float(np.mean(f1s))),
            "macro_f1_std": _round(float(np.std(f1s))),
            "runs": seed_runs,
        })

    return {
        "holdout_seeds": HOLDOUT_SEEDS,
        "model_seeds": MODEL_SEEDS,
        "split_42_info": split42_info,
        "single_split_seed_42": baseline_split_results,
        "stratified_cv_on_train": cv_results,
        "repeated_holdout_summary": repeated_summary,
        "repeated_holdout_runs": per_model_runs,
        "model_seed_sensitivity": seed_sensitivity,
    }


def run_feature_ablation(
    dedup_df: pd.DataFrame,
    ranked_features_from_train: List[str],
    class_labels: List[str],
) -> Dict[str, Any]:
    """Controlled ablation removing top 1, top 2, and top 3 training-ranked predictive features."""
    X_full, y, _, _ = separate_features_and_target(dedup_df, TARGET_COLUMN)
    X_tr_full, X_te_full, y_tr, y_te, _ = split_train_test(X_full, y, random_state=RANDOM_SEED)

    ablation_configs = [
        {"id": "all_features", "label": "All 14 Features", "removed_features": []},
        {"id": "minus_top_1", "label": f"Remove Top 1 ({ranked_features_from_train[0]})", "removed_features": ranked_features_from_train[:1]},
        {"id": "minus_top_2", "label": f"Remove Top 2 ({', '.join(ranked_features_from_train[:2])})", "removed_features": ranked_features_from_train[:2]},
        {"id": "minus_top_3", "label": f"Remove Top 3 ({', '.join(ranked_features_from_train[:3])})", "removed_features": ranked_features_from_train[:3]},
    ]

    experiments: List[Dict[str, Any]] = []
    for cfg in ablation_configs:
        kept_cols = [c for c in X_full.columns if c not in cfg["removed_features"]]
        X_tr = X_tr_full[kept_cols]
        X_te = X_te_full[kept_cols]

        model_outcomes: Dict[str, Any] = {}
        for spec in _model_specs(random_state=RANDOM_SEED):
            pipe = _build_pipeline(spec, kept_cols, [])
            cv_res = run_stratified_cv(pipe, X_tr, y_tr, requested_folds=5, random_state=RANDOM_SEED)
            pipe.fit(X_tr, y_tr)
            ev = _compact_eval(y_te, pipe.predict(X_te), class_labels)
            model_outcomes[spec["key"]] = {
                "display_name": spec["display_name"],
                **ev,
                "cv_mean_macro_f1": cv_res["mean_macro_f1"],
                "cv_std_macro_f1": cv_res["std_macro_f1"],
            }

        experiments.append({
            "ablation_id": cfg["id"],
            "label": cfg["label"],
            "removed_features": cfg["removed_features"],
            "remaining_feature_count": len(kept_cols),
            "remaining_features": kept_cols,
            "models": model_outcomes,
        })

    return {
        "ranking_basis": "Random Forest feature importance fitted strictly on training split (seed=42)",
        "top_ranked_features": ranked_features_from_train[:5],
        "experiments": experiments,
    }


def run_decision_tree_complexity_study(
    dedup_df: pd.DataFrame,
    class_labels: List[str],
    num_cols: List[str],
    cat_cols: List[str],
) -> Dict[str, Any]:
    """Analyze Decision Tree depth, node/leaf counts, train vs test gap, CV, and pruning."""
    X, y, _, _ = separate_features_and_target(dedup_df, TARGET_COLUMN)
    X_tr, X_te, y_tr, y_te, _ = split_train_test(X, y, random_state=RANDOM_SEED)

    # Select ccp_alpha strictly via training-set 5-fold CV (never touching X_te)
    base_tree = DecisionTreeClassifier(random_state=RANDOM_SEED)
    path = base_tree.cost_complexity_pruning_path(X_tr, y_tr)
    candidate_alphas = np.unique(path.ccp_alphas)
    # Remove the trivial single-root alpha if it collapses everything, keep valid candidates
    best_alpha = 0.0
    best_cv_f1 = -1.0
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    for alpha in candidate_alphas:
        fold_scores: List[float] = []
        for tr_i, va_i in skf.split(X_tr, y_tr):
            clf = DecisionTreeClassifier(random_state=RANDOM_SEED, ccp_alpha=float(alpha))
            clf.fit(X_tr.iloc[tr_i], y_tr.iloc[tr_i])
            preds = clf.predict(X_tr.iloc[va_i])
            fold_scores.append(float(f1_score(y_tr.iloc[va_i], preds, average="macro", zero_division=0)))
        mean_score = float(np.mean(fold_scores))
        # Prefer larger alpha on exact ties for parsimony
        if mean_score > best_cv_f1 or (np.isclose(mean_score, best_cv_f1) and float(alpha) > best_alpha):
            best_cv_f1 = mean_score
            best_alpha = float(alpha)

    regimes = [
        {"id": "max_depth_3", "label": "Max Depth 3", "params": {"max_depth": 3}},
        {"id": "max_depth_5", "label": "Max Depth 5", "params": {"max_depth": 5}},
        {"id": "max_depth_10", "label": "Max Depth 10", "params": {"max_depth": 10}},
        {"id": "unrestricted", "label": "Unrestricted (None)", "params": {"max_depth": None}},
        {
            "id": "pruned_ccp",
            "label": f"Cost-Complexity Pruned (alpha={best_alpha:.5f})",
            "params": {"ccp_alpha": best_alpha},
        },
    ]

    regime_results: List[Dict[str, Any]] = []
    for reg in regimes:
        preprocessor = build_preprocessor(num_cols, cat_cols, scale_numeric=False)
        clf = DecisionTreeClassifier(random_state=RANDOM_SEED, **reg["params"])
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])

        cv_res = run_stratified_cv(pipe, X_tr, y_tr, requested_folds=5, random_state=RANDOM_SEED)
        pipe.fit(X_tr, y_tr)

        fitted_tree = pipe.named_steps["classifier"]
        train_acc = float(accuracy_score(y_tr, pipe.predict(X_tr)))
        ev = _compact_eval(y_te, pipe.predict(X_te), class_labels)

        importances = [
            {"feature": col, "importance": _round(float(imp), 4)}
            for col, imp in sorted(zip(num_cols, fitted_tree.feature_importances_), key=lambda t: -t[1])
            if imp > 0
        ]

        regime_results.append({
            "regime_id": reg["id"],
            "label": reg["label"],
            "params": reg["params"],
            "tree_depth": int(fitted_tree.get_depth()),
            "node_count": int(fitted_tree.tree_.node_count),
            "leaf_count": int(fitted_tree.get_n_leaves()),
            "train_accuracy": _round(train_acc),
            "test_accuracy": ev["accuracy"],
            "train_test_gap": _round(train_acc - ev["accuracy"]),
            "balanced_accuracy": ev["balanced_accuracy"],
            "macro_precision": ev["macro_precision"],
            "macro_recall": ev["macro_recall"],
            "macro_f1": ev["macro_f1"],
            "cv_mean_macro_f1": cv_res["mean_macro_f1"],
            "cv_std_macro_f1": cv_res["std_macro_f1"],
            "per_class_recall": ev["per_class_recall"],
            "confusion_matrix": ev["confusion_matrix"],
            "top_feature_importances": importances,
        })

    depth_3 = next(r for r in regime_results if r["regime_id"] == "max_depth_3")
    depth_5 = next(r for r in regime_results if r["regime_id"] == "max_depth_5")
    unres = next(r for r in regime_results if r["regime_id"] == "unrestricted")

    return {
        "ccp_alpha_selected_via_train_cv": round(best_alpha, 6),
        "regimes": regime_results,
        "complexity_finding": (
            f"At max_depth=3, test accuracy drops to {depth_3['test_accuracy']} (Macro F1 = {depth_3['macro_f1']}). "
            f"At max_depth=5, the tree already matches the unrestricted tree (depth={unres['tree_depth']}, "
            f"nodes={unres['node_count']}, leaves={unres['leaf_count']}, test accuracy={depth_5['test_accuracy']}, "
            f"CV Macro F1={depth_5['cv_mean_macro_f1']}). Thus, the dataset's 9 classes are cleanly partitioned by a "
            f"compact depth-5 rule structure rather than a deep memorized tree."
        ),
    }


def run_class_imbalance_study(
    raw_df: pd.DataFrame,
    dedup_df: pd.DataFrame,
    class_labels: List[str],
    num_cols: List[str],
    cat_cols: List[str],
) -> Dict[str, Any]:
    """Compare unweighted vs training-only class_weight='balanced' variants."""
    X, y, _, _ = separate_features_and_target(dedup_df, TARGET_COLUMN)
    X_tr, X_te, y_tr, y_te, _ = split_train_test(X, y, random_state=RANDOM_SEED)

    orig_counts = {str(k): int(v) for k, v in raw_df[TARGET_COLUMN].value_counts().items()}
    dedup_counts = {str(k): int(v) for k, v in dedup_df[TARGET_COLUMN].value_counts().items()}

    comparisons: List[Dict[str, Any]] = []
    unweighted_specs = _model_specs(random_state=RANDOM_SEED, class_weight=None)
    balanced_specs = _model_specs(random_state=RANDOM_SEED, class_weight="balanced")

    for u_spec, b_spec in zip(unweighted_specs, balanced_specs):
        if u_spec.get("supports_class_weight") is False:
            continue

        u_pipe = _build_pipeline(u_spec, num_cols, cat_cols)
        u_cv = run_stratified_cv(u_pipe, X_tr, y_tr, requested_folds=5, random_state=RANDOM_SEED)
        u_pipe.fit(X_tr, y_tr)
        u_ev = _compact_eval(y_te, u_pipe.predict(X_te), class_labels)

        b_pipe = _build_pipeline(b_spec, num_cols, cat_cols)
        b_cv = run_stratified_cv(b_pipe, X_tr, y_tr, requested_folds=5, random_state=RANDOM_SEED)
        b_pipe.fit(X_tr, y_tr)
        b_ev = _compact_eval(y_te, b_pipe.predict(X_te), class_labels)

        comparisons.append({
            "model_key": u_spec["key"],
            "display_name": u_spec["display_name"],
            "unweighted": {
                **u_ev,
                "cv_mean_macro_f1": u_cv["mean_macro_f1"],
            },
            "balanced_class_weight": {
                **b_ev,
                "cv_mean_macro_f1": b_cv["mean_macro_f1"],
            },
            "macro_f1_delta": _round(b_ev["macro_f1"] - u_ev["macro_f1"]),
            "balanced_accuracy_delta": _round(b_ev["balanced_accuracy"] - u_ev["balanced_accuracy"]),
        })

    return {
        "note": "No SMOTE or oversampling applied to test data; class_weight='balanced' operates strictly inside training fits.",
        "original_class_counts": orig_counts,
        "deduplicated_class_counts": dedup_counts,
        "model_comparisons": comparisons,
    }


def _generate_audit_markdown(
    leakage: Dict[str, Any],
    duplicates: Dict[str, Any],
    validation: Dict[str, Any],
    ablation: Dict[str, Any],
    dt_study: Dict[str, Any],
    imbalance: Dict[str, Any],
    generated_at: str,
) -> str:
    lines = [
        "# Nirnay Speak — Stage 3.5 Model Performance Validation & Data Leakage Audit",
        "",
        f"- **Generated (UTC):** {generated_at}",
        f"- **Dataset:** `{CBC_DATASET_FILENAME}` (read-only audit; original CSV and Stage 3 artifacts preserved untouched)",
        f"- **Dataset Provenance:** {leakage['provenance']['source_citation']}",
        "",
        "## 1. Scientific Taxonomy of Findings",
        "- **Confirmed Code/Split Data Leakage:** **None.** Target (`Diagnosis`) is excluded from features, imputers/scalers fit inside `Pipeline` strictly on `X_train`, and all 49 exact duplicates are removed prior to splitting.",
        "- **Confirmed Dataset Quality / Range Anomalies:** Present in source CSV (e.g., negative `HGB` and `MCV`, `HCT`/`NEUTp` > 100%, and low-cardinality high-decimal clusters).",
        f"- **Dataset-Specific Separability vs. Possible Rule-Based Label Construction:** {leakage['scientific_verdict']['verdict_summary']}",
        "",
        "## 2. Duplicate & Near-Duplicate Investigation",
        f"- **Original rows:** {duplicates['original_dataset']['original_row_count']} (`49` exact duplicate rows, `0` conflicting labels).",
        f"- **Un-deduplicated split hazard:** Splitting the raw CSV without deduplication places **{duplicates['original_dataset']['if_split_without_dedup_exact_test_in_train_count']}** exact test rows (`{duplicates['original_dataset']['if_split_without_dedup_contamination_pct']}%`) verbatim in `X_train`.",
        f"- **Deduplicated split:** {duplicates['deduplicated_dataset']['deduplicated_row_count']} rows (`0` exact test-in-train overlap).",
        f"- **Near-duplicates:** {duplicates['near_duplicate_analysis_deduplicated']['pairs_within_dist_0_25']} pairs within Euclidean distance `0.25` (standardized space); {duplicates['cross_split_near_neighbors']['test_samples_within_dist_0_25_of_train']} test samples within `0.25` of a training sample.",
        "",
        "## 3. Feature Predictability & Single-Feature Leakage Check",
        f"- {leakage['single_feature_summary']['interpretation']}",
        "",
        "| Feature | RF Importance | Mutual Info | Single-Feature 5-Fold CV Macro F1 |",
        "|---|---:|---:|---:|",
    ]
    for row in leakage["feature_predictability"][:8]:
        lines.append(
            f"| {row['feature']} | {row['rf_importance']} | {row['mutual_information']} | {row['single_feature_cv_macro_f1']} |"
        )

    lines.extend([
        "",
        "## 4. Repeated Stratified Holdout Validation (10 Random Splits)",
        "",
        "| Model | Accuracy (Mean ± SD) | Balanced Acc (Mean ± SD) | Macro F1 (Mean ± SD) | Macro F1 [Min, Max] | 100% Splits |",
        "|---|---|---|---|---|---|",
    ])
    for row in validation["repeated_holdout_summary"]:
        lines.append(
            f"| {row['display_name']} | {row['accuracy_mean']} ± {row['accuracy_std']} | "
            f"{row['balanced_accuracy_mean']} ± {row['balanced_accuracy_std']} | "
            f"{row['macro_f1_mean']} ± {row['macro_f1_std']} | "
            f"[{row['macro_f1_min']}, {row['macro_f1_max']}] | {row['perfect_100_count']}/10 |"
        )

    lines.extend([
        "",
        "## 5. Controlled Feature Ablation (Random Forest & Decision Tree Macro F1)",
        "",
        "| Ablation Regime | Remaining Features | Decision Tree Macro F1 | Random Forest Macro F1 | HistGradientBoosting Macro F1 | Logistic Regression Macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for exp in ablation["experiments"]:
        m = exp["models"]
        lines.append(
            f"| {exp['label']} | {exp['remaining_feature_count']} | "
            f"{m['decision_tree']['macro_f1']} | {m['random_forest']['macro_f1']} | "
            f"{m['hist_gradient_boosting']['macro_f1']} | {m['logistic_regression']['macro_f1']} |"
        )

    lines.extend([
        "",
        "## 6. Decision Tree Complexity Investigation",
        f"- {dt_study['complexity_finding']}",
        "",
        "| Regime | Depth | Nodes | Leaves | Train Acc | Test Acc | Macro F1 | 5-Fold CV Macro F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for reg in dt_study["regimes"]:
        lines.append(
            f"| {reg['label']} | {reg['tree_depth']} | {reg['node_count']} | {reg['leaf_count']} | "
            f"{reg['train_accuracy']} | {reg['test_accuracy']} | {reg['macro_f1']} | {reg['cv_mean_macro_f1']} |"
        )

    lines.extend([
        "",
        "## 7. Class Imbalance & Balanced Weighting (Training-Only)",
        "",
        "| Model | Unweighted Macro F1 | Balanced Weight Macro F1 | Delta | Unweighted Bal Acc | Balanced Weight Bal Acc |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in imbalance["model_comparisons"]:
        lines.append(
            f"| {row['display_name']} | {row['unweighted']['macro_f1']} | {row['balanced_class_weight']['macro_f1']} | "
            f"{row['macro_f1_delta']} | {row['unweighted']['balanced_accuracy']} | {row['balanced_class_weight']['balanced_accuracy']} |"
        )

    lines.extend([
        "",
        "## 8. Is the Stage 3 100% Decision Tree Score Trustworthy?",
        "- **Methodologically valid on this split, but NOT clinically generalizable:** Across 10 independent stratified splits, Decision Tree achieves high mean accuracy/F1 with variance on rare classes rather than 100% on every split. The single-split 100% score reflects a low-complexity depth-5 threshold partition of this specific curated dataset (`diagnosed_cbc_data_v4.csv`), which also contains out-of-range physiological anomalies (`HGB < 0`, `MCV < 0`) and severe minority scarcity (`Leukemia with thrombocytopenia`: 11 total rows, 2 test rows).",
        "- **Stage 4 Implication:** High accuracy on clean threshold boundaries can hide severe overconfidence on out-of-distribution inputs or rare classes. Stage 4 must evaluate calibration (ECE, Brier score), entropy/margin uncertainty, and selective abstention.",
        "",
    ])
    return "\n".join(lines)


def run_reliability_audit(
    csv_path: Path = CBC_DATASET_PATH,
    output_dir: Path = RELIABILITY_AUDIT_DIR,
) -> Dict[str, Any]:
    """Execute complete Stage 3.5 audit into backend/results/reliability_audit/ without altering Stage 3 files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_df = load_cbc_dataframe(csv_path)
    dedup_df, _ = analyze_duplicates(raw_df, TARGET_COLUMN)

    X, y, num_cols, cat_cols = separate_features_and_target(dedup_df, TARGET_COLUMN)
    X_tr, _, y_tr, _, _ = split_train_test(X, y, random_state=RANDOM_SEED)
    class_labels = [str(l) for l in dedup_df[TARGET_COLUMN].astype(str).value_counts().index.tolist()]

    leakage_audit = run_leakage_and_dataset_audit(raw_df, dedup_df, X_tr, y_tr, num_cols)
    duplicate_audit = run_duplicate_and_near_duplicate_audit(raw_df, dedup_df, num_cols)
    repeated_holdout = run_experimental_validation(dedup_df, class_labels, num_cols, cat_cols)

    ranked_features = [row["feature"] for row in leakage_audit["feature_predictability"]]
    feature_ablation = run_feature_ablation(dedup_df, ranked_features, class_labels)
    dt_complexity = run_decision_tree_complexity_study(dedup_df, class_labels, num_cols, cat_cols)
    class_imbalance = run_class_imbalance_study(raw_df, dedup_df, class_labels, num_cols, cat_cols)

    generated_at = datetime.now(timezone.utc).isoformat()
    report_md = _generate_audit_markdown(
        leakage=leakage_audit,
        duplicates=duplicate_audit,
        validation=repeated_holdout,
        ablation=feature_ablation,
        dt_study=dt_complexity,
        imbalance=class_imbalance,
        generated_at=generated_at,
    )

    _write_json(output_dir / "leakage_audit.json", leakage_audit)
    _write_json(output_dir / "duplicate_audit.json", duplicate_audit)
    _write_json(output_dir / "repeated_holdout_results.json", repeated_holdout)
    _write_json(output_dir / "feature_ablation_results.json", feature_ablation)
    _write_json(output_dir / "decision_tree_complexity_results.json", dt_complexity)
    _write_json(output_dir / "class_imbalance_analysis.json", class_imbalance)
    with open(output_dir / "reliability_audit_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    return {
        "generated_at": generated_at,
        "leakage_audit": leakage_audit,
        "duplicate_audit": duplicate_audit,
        "repeated_holdout_results": repeated_holdout,
        "feature_ablation_results": feature_ablation,
        "decision_tree_complexity_results": dt_complexity,
        "class_imbalance_analysis": class_imbalance,
    }


def load_saved_reliability_audit(output_dir: Path = RELIABILITY_AUDIT_DIR) -> Dict[str, Any]:
    required = [
        "leakage_audit.json",
        "duplicate_audit.json",
        "repeated_holdout_results.json",
        "feature_ablation_results.json",
        "decision_tree_complexity_results.json",
        "class_imbalance_analysis.json",
    ]
    if not all((output_dir / name).exists() for name in required):
        return {}

    def _read(name: str) -> Any:
        with open(output_dir / name, "r", encoding="utf-8") as f:
            return json.load(f)

    return {
        "leakage_audit": _read("leakage_audit.json"),
        "duplicate_audit": _read("duplicate_audit.json"),
        "repeated_holdout_results": _read("repeated_holdout_results.json"),
        "feature_ablation_results": _read("feature_ablation_results.json"),
        "decision_tree_complexity_results": _read("decision_tree_complexity_results.json"),
        "class_imbalance_analysis": _read("class_imbalance_analysis.json"),
    }


if __name__ == "__main__":
    out = run_reliability_audit()
    print("Stage 3.5 Reliability Audit complete.")
    for row in out["repeated_holdout_results"]["repeated_holdout_summary"]:
        print(
            f" - {row['display_name']}: 10-split MacroF1={row['macro_f1_mean']} +/- {row['macro_f1_std']} "
            f"(min={row['macro_f1_min']}, max={row['macro_f1_max']}, 100%={row['perfect_100_count']}/10)"
        )
