from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CBC_DATASET_FILENAME,
    CBC_DATASET_PATH,
    IDENTIFIER_LIKE_COLUMNS,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)


def load_cbc_dataframe(csv_path: Path = CBC_DATASET_PATH) -> pd.DataFrame:
    """Load the bundled CBC CSV without modifying the source file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CBC dataset not found at {csv_path}")
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"CBC dataset at {csv_path} is empty.")
    df.columns = [str(col).strip() for col in df.columns]
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' not found in {csv_path}.")
    return df


def analyze_duplicates(df: pd.DataFrame, target_column: str = TARGET_COLUMN) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Investigate exact duplicates and feature-level duplicates with conflicting labels.
    - If identical feature rows share the same label, remove exact duplicates cleanly.
    - If identical feature rows have conflicting labels, report them explicitly without silently altering labels.
    """
    original_rows = int(len(df))
    feature_cols = [c for c in df.columns if c != target_column]

    exact_dup_mask = df.duplicated(keep="first")
    exact_duplicate_count = int(exact_dup_mask.sum())

    # Group by feature columns to check label consistency across duplicate feature vectors
    grouped = df.groupby(feature_cols, dropna=False)[target_column].nunique(dropna=False)
    conflicting_feature_keys = grouped[grouped > 1]
    conflicting_group_count = int(len(conflicting_feature_keys))

    conflicting_examples: List[Dict[str, Any]] = []
    if conflicting_group_count > 0:
        conflict_idx = conflicting_feature_keys.index
        for key in list(conflict_idx)[:10]:
            if not isinstance(key, tuple):
                key = (key,)
            mask = pd.Series(True, index=df.index)
            for col, val in zip(feature_cols, key):
                if pd.isna(val):
                    mask &= df[col].isna()
                else:
                    mask &= df[col] == val
            subset = df[mask]
            conflicting_examples.append({
                "row_count": int(len(subset)),
                "labels": subset[target_column].value_counts().to_dict(),
            })

    # Duplicate rows with identical labels equal exact duplicates
    identical_label_duplicate_count = exact_duplicate_count

    dedup_df = df.drop_duplicates(keep="first").reset_index(drop=True)
    deduplicated_rows = int(len(dedup_df))

    if conflicting_group_count == 0:
        strategy = (
            "All detected duplicate feature observations carry identical Diagnosis labels "
            f"({identical_label_duplicate_count} exact duplicate rows, 0 conflicting-label groups). "
            "Exact duplicates were dropped prior to train/test splitting to prevent train-test leakage "
            "and inflated evaluation metrics, leaving the original CSV untouched."
        )
    else:
        strategy = (
            f"Removed {identical_label_duplicate_count} exact duplicate rows with identical labels. "
            f"Detected {conflicting_group_count} feature group(s) with conflicting target labels; "
            "conflicting records were preserved and logged for manual clinical/data review rather than "
            "silently relabeling or dropping."
        )

    report = {
        "original_row_count": original_rows,
        "exact_duplicate_count": exact_duplicate_count,
        "duplicate_rows_with_identical_labels": identical_label_duplicate_count,
        "duplicate_feature_groups_with_conflicting_labels": conflicting_group_count,
        "conflicting_examples": conflicting_examples,
        "deduplicated_row_count": deduplicated_rows,
        "rows_removed": original_rows - deduplicated_rows,
        "duplicate_handling_strategy": strategy,
    }
    return dedup_df, report


def _class_distribution(series: pd.Series) -> Tuple[Dict[str, int], Dict[str, float], Dict[str, Any]]:
    counts_series = series.astype(str).value_counts()
    total = int(len(series))
    counts = {str(k): int(v) for k, v in counts_series.items()}
    percentages = {
        str(k): round((int(v) / total) * 100.0, 2) if total else 0.0
        for k, v in counts_series.items()
    }

    if counts_series.empty:
        imbalance = {}
    else:
        maj_label = str(counts_series.index[0])
        maj_count = int(counts_series.iloc[0])
        min_label = str(counts_series.index[-1])
        min_count = int(counts_series.iloc[-1])
        ratio = round(maj_count / min_count, 2) if min_count > 0 else None
        imbalance = {
            "num_classes": int(len(counts_series)),
            "majority_class": {"label": maj_label, "count": maj_count, "percentage": percentages[maj_label]},
            "minority_class": {"label": min_label, "count": min_count, "percentage": percentages[min_label]},
            "imbalance_ratio": ratio,
            "imbalance_severity": (
                "Severe" if ratio is not None and ratio >= 4.0
                else ("Moderate" if ratio is not None and ratio >= 1.5 else "Balanced")
            ),
        }
    return counts, percentages, imbalance


def audit_dataset(df: pd.DataFrame, csv_path: Path = CBC_DATASET_PATH) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run a comprehensive, reproducible audit of the CBC dataset."""
    dedup_df, dup_report = analyze_duplicates(df, TARGET_COLUMN)

    excluded_identifiers = [
        col for col in df.columns
        if col != TARGET_COLUMN and col.strip().lower() in IDENTIFIER_LIKE_COLUMNS
    ]
    feature_columns = [
        col for col in df.columns
        if col != TARGET_COLUMN and col not in excluded_identifiers
    ]

    dtypes = {col: str(df[col].dtype) for col in df.columns}
    missing_values = {col: int(df[col].isna().sum()) for col in df.columns}
    unique_values = {col: int(df[col].nunique(dropna=True)) for col in df.columns}
    constant_features = [col for col in feature_columns if df[col].nunique(dropna=True) <= 1]

    invalid_numerical_values: Dict[str, int] = {}
    numerical_feature_summary: Dict[str, Dict[str, Optional[float]]] = {}

    for col in feature_columns:
        non_null = df[col].dropna()
        coerced = pd.to_numeric(non_null, errors="coerce")
        invalid_count = int(coerced.isna().sum())
        if pd.api.types.is_numeric_dtype(df[col]) or invalid_count < len(non_null):
            invalid_numerical_values[col] = invalid_count
            valid_nums = coerced.dropna()
            if not valid_nums.empty:
                numerical_feature_summary[col] = {
                    "count": int(len(valid_nums)),
                    "mean": round(float(valid_nums.mean()), 4),
                    "std": round(float(valid_nums.std(ddof=1)), 4) if len(valid_nums) > 1 else 0.0,
                    "min": round(float(valid_nums.min()), 4),
                    "q25": round(float(valid_nums.quantile(0.25)), 4),
                    "median": round(float(valid_nums.quantile(0.50)), 4),
                    "q75": round(float(valid_nums.quantile(0.75)), 4),
                    "max": round(float(valid_nums.max()), 4),
                }
        else:
            invalid_numerical_values[col] = int(len(non_null))

    orig_counts, orig_pcts, orig_imbalance = _class_distribution(df[TARGET_COLUMN])
    dedup_counts, dedup_pcts, dedup_imbalance = _class_distribution(dedup_df[TARGET_COLUMN])

    audit_report = {
        "dataset_name": CBC_DATASET_FILENAME,
        "dataset_path": str(csv_path),
        "total_rows": int(len(df)),
        "num_columns": int(df.shape[1]),
        "target_column": TARGET_COLUMN,
        "feature_columns": feature_columns,
        "num_features": int(len(feature_columns)),
        "excluded_identifier_columns": excluded_identifiers,
        "dtypes": dtypes,
        "missing_values": missing_values,
        "total_missing_values": int(sum(missing_values.values())),
        "unique_values": unique_values,
        "constant_features": constant_features,
        "invalid_numerical_values": invalid_numerical_values,
        "total_invalid_numerical_values": int(sum(invalid_numerical_values.values())),
        "numerical_feature_summary": numerical_feature_summary,
        "target_class_counts": orig_counts,
        "target_class_percentages": orig_pcts,
        "class_imbalance_analysis": orig_imbalance,
        "duplicate_analysis": dup_report,
        "post_deduplication_summary": {
            "rows": int(len(dedup_df)),
            "target_class_counts": dedup_counts,
            "target_class_percentages": dedup_pcts,
            "class_imbalance_analysis": dedup_imbalance,
        },
    }
    return dedup_df, audit_report


def separate_features_and_target(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Separate X and y while ensuring target and identifier columns cannot leak into X."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not present in dataframe.")

    feature_cols = [
        col for col in df.columns
        if col != target_column and col.strip().lower() not in IDENTIFIER_LIKE_COLUMNS
    ]
    X = df[feature_cols].copy()
    y = df[target_column].astype(str).copy()

    numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in feature_cols if c not in numerical_features]
    return X, y, numerical_features, categorical_features


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Dict[str, Any]]:
    """Split X and y before any preprocessing fitting, using stratification when feasible."""
    min_class_count = int(y.value_counts().min())
    stratified = min_class_count >= 2
    stratify_arg = y if stratified else None
    limitation_note = None

    if not stratified:
        limitation_note = (
            f"Stratified splitting skipped because smallest class has only {min_class_count} sample(s)."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )

    train_counts = {str(k): int(v) for k, v in y_train.value_counts().items()}
    test_counts = {str(k): int(v) for k, v in y_test.value_counts().items()}

    split_info = {
        "strategy": "Stratified train/test split" if stratified else "Unstratified random split",
        "stratified": stratified,
        "random_seed": random_state,
        "test_size": test_size,
        "train_size": round(1.0 - test_size, 2),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_class_counts": train_counts,
        "test_class_counts": test_counts,
        "limitation_note": limitation_note,
    }
    return X_train, X_test, y_train, y_test, split_info


def build_preprocessor(
    numerical_features: List[str],
    categorical_features: List[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    """
    Build an unfitted ColumnTransformer for safe inside-Pipeline fitting on training data only.
    """
    numeric_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers: List[Tuple[str, Any, List[str]]] = []
    if numerical_features:
        transformers.append(("num", Pipeline(steps=numeric_steps), numerical_features))

    if categorical_features:
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")
