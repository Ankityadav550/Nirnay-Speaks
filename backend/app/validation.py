from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_SEED

# Experimental data-quality bounds (NOT clinically validated reference ranges).
# Designed to detect negative values, impossible percentages, or extreme entry artifacts
# observed during Stage 3.5 auditing (e.g., HGB=-10, MCV=-79.3, HCT=3715, NEUTp=5317).
EXPERIMENTAL_VALIDATION_RULES: Dict[str, Dict[str, Any]] = {
    "WBC": {"hard_min": 0.05, "hard_max": 300.0, "suspicious_min": 1.0, "suspicious_max": 50.0, "unit": "10^3/uL"},
    "LYMp": {"hard_min": 0.0, "hard_max": 100.0, "suspicious_min": 5.0, "suspicious_max": 85.0, "unit": "%"},
    "NEUTp": {"hard_min": 0.0, "hard_max": 100.0, "suspicious_min": 10.0, "suspicious_max": 95.0, "unit": "%"},
    "LYMn": {"hard_min": 0.0, "hard_max": 150.0, "suspicious_min": 0.2, "suspicious_max": 25.0, "unit": "10^3/uL"},
    "NEUTn": {"hard_min": 0.0, "hard_max": 200.0, "suspicious_min": 0.5, "suspicious_max": 40.0, "unit": "10^3/uL"},
    "RBC": {"hard_min": 0.5, "hard_max": 12.0, "suspicious_min": 1.5, "suspicious_max": 8.0, "unit": "10^6/uL"},
    "HGB": {"hard_min": 1.0, "hard_max": 28.0, "suspicious_min": 3.5, "suspicious_max": 21.0, "unit": "g/dL"},
    "HCT": {"hard_min": 5.0, "hard_max": 85.0, "suspicious_min": 12.0, "suspicious_max": 65.0, "unit": "%"},
    "MCV": {"hard_min": 25.0, "hard_max": 180.0, "suspicious_min": 50.0, "suspicious_max": 135.0, "unit": "fL"},
    "MCH": {"hard_min": 5.0, "hard_max": 70.0, "suspicious_min": 12.0, "suspicious_max": 45.0, "unit": "pg"},
    "MCHC": {"hard_min": 15.0, "hard_max": 50.0, "suspicious_min": 22.0, "suspicious_max": 40.0, "unit": "g/dL"},
    "PLT": {"hard_min": 1.0, "hard_max": 2500.0, "suspicious_min": 15.0, "suspicious_max": 1000.0, "unit": "10^3/uL"},
    "PDW": {"hard_min": 1.0, "hard_max": 50.0, "suspicious_min": 7.0, "suspicious_max": 30.0, "unit": "fL"},
    "PCT": {"hard_min": 0.0, "hard_max": 5.0, "suspicious_min": 0.02, "suspicious_max": 1.5, "unit": "%"},
}


def validate_cbc_sample(
    raw_features: Dict[str, Any],
    feature_order: List[str],
    rules: Dict[str, Dict[str, Any]] = EXPERIMENTAL_VALIDATION_RULES,
) -> Dict[str, Any]:
    """
    Validate a single CBC input dictionary without modifying original values.
    Distinguishes missing, invalid numeric, non-finite, out-of-range, and suspicious values.
    """
    preserved_input: Dict[str, Any] = {col: raw_features.get(col) for col in feature_order}
    parsed_numeric: Dict[str, Optional[float]] = {}

    missing_fields: List[str] = []
    invalid_numeric_fields: List[Dict[str, Any]] = []
    non_finite_fields: List[Dict[str, Any]] = []
    out_of_range_fields: List[Dict[str, Any]] = []
    suspicious_fields: List[Dict[str, Any]] = []

    for col in feature_order:
        val = raw_features.get(col)
        if val is None or (isinstance(val, str) and val.strip() == ""):
            missing_fields.append(col)
            parsed_numeric[col] = None
            continue

        try:
            num = float(val)
        except (TypeError, ValueError):
            invalid_numeric_fields.append({"feature": col, "original_value": val})
            parsed_numeric[col] = None
            continue

        if not math.isfinite(num):
            non_finite_fields.append({"feature": col, "original_value": str(val)})
            parsed_numeric[col] = None
            continue

        parsed_numeric[col] = num
        rule = rules.get(col)
        if rule:
            if num < rule["hard_min"] or num > rule["hard_max"]:
                out_of_range_fields.append({
                    "feature": col,
                    "value": num,
                    "experimental_bounds": [rule["hard_min"], rule["hard_max"]],
                    "unit": rule["unit"],
                })
            elif num < rule["suspicious_min"] or num > rule["suspicious_max"]:
                suspicious_fields.append({
                    "feature": col,
                    "value": num,
                    "expected_typical_band": [rule["suspicious_min"], rule["suspicious_max"]],
                    "unit": rule["unit"],
                })

    # Cross-feature consistency check (e.g., LYMp + NEUTp > 105%)
    lymp = parsed_numeric.get("LYMp")
    neutp = parsed_numeric.get("NEUTp")
    if lymp is not None and neutp is not None and (lymp + neutp) > 105.0:
        suspicious_fields.append({
            "feature": "LYMp + NEUTp",
            "value": round(lymp + neutp, 2),
            "expected_typical_band": [0.0, 105.0],
            "unit": "%",
        })

    has_missing = len(missing_fields) > 0
    has_invalid_numeric = len(invalid_numeric_fields) > 0
    has_non_finite = len(non_finite_fields) > 0
    has_out_of_range = len(out_of_range_fields) > 0
    has_suspicious = len(suspicious_fields) > 0

    severe_violation = has_missing or has_invalid_numeric or has_non_finite or has_out_of_range

    flags: List[str] = []
    if has_missing:
        flags.append("MISSING_VALUES")
    if has_invalid_numeric:
        flags.append("INVALID_NUMERIC_VALUES")
    if has_non_finite:
        flags.append("NON_FINITE_VALUES")
    if has_out_of_range:
        flags.append("OUT_OF_RANGE_EXPERIMENTAL_BOUNDS")
    if has_suspicious:
        flags.append("SUSPICIOUS_EXTREME_VALUES")

    return {
        "preserved_input": preserved_input,
        "parsed_numeric": parsed_numeric,
        "valid_for_scoring": not (has_missing or has_invalid_numeric or has_non_finite),
        "severe_violation": severe_violation,
        "has_suspicious": has_suspicious,
        "flags": flags,
        "details": {
            "missing_fields": missing_fields,
            "invalid_numeric_fields": invalid_numeric_fields,
            "non_finite_fields": non_finite_fields,
            "out_of_range_fields": out_of_range_fields,
            "suspicious_fields": suspicious_fields,
        },
        "bounds_note": (
            "Validation bounds are experimental data-quality checks derived for laboratory data sanity "
            "(not clinically validated diagnostic reference intervals)."
        ),
    }


def audit_dataframe_plausibility(df: pd.DataFrame, feature_order: List[str]) -> Dict[str, Any]:
    """Run experimental plausibility validation over an entire dataframe (read-only)."""
    total_rows = int(len(df))
    severe_rows = 0
    suspicious_rows = 0
    out_of_range_counts: Dict[str, int] = {col: 0 for col in feature_order}
    suspicious_counts: Dict[str, int] = {col: 0 for col in feature_order}
    row_severe_flags: List[bool] = []
    row_suspicious_flags: List[bool] = []

    for _, row in df[feature_order].iterrows():
        res = validate_cbc_sample(row.to_dict(), feature_order)
        row_severe_flags.append(res["severe_violation"])
        row_suspicious_flags.append(res["has_suspicious"])
        if res["severe_violation"]:
            severe_rows += 1
        if res["has_suspicious"]:
            suspicious_rows += 1
        for item in res["details"]["out_of_range_fields"]:
            if item["feature"] in out_of_range_counts:
                out_of_range_counts[item["feature"]] += 1
        for item in res["details"]["suspicious_fields"]:
            if item["feature"] in suspicious_counts:
                suspicious_counts[item["feature"]] += 1

    return {
        "total_rows": total_rows,
        "severe_violation_rows": severe_rows,
        "severe_violation_pct": round((severe_rows / total_rows) * 100.0, 2) if total_rows else 0.0,
        "suspicious_only_rows": suspicious_rows,
        "out_of_range_feature_counts": {k: v for k, v in out_of_range_counts.items() if v > 0},
        "suspicious_feature_counts": {k: v for k, v in suspicious_counts.items() if v > 0},
        "row_severe_flags": row_severe_flags,
        "row_suspicious_flags": row_suspicious_flags,
    }


class OutOfDistributionDetector:
    """
    Training-only OOD detector comparing:
      1) Primary: Standardized 1-Nearest-Neighbor Euclidean distance (robust for multimodal tabular clusters)
      2) Secondary: Regularized Mahalanobis distance via Ledoit-Wolf shrinkage covariance
      3) Exploratory: Isolation Forest anomaly score
    """

    def __init__(self, random_state: int = RANDOM_SEED):
        self.random_state = random_state
        self.feature_order: List[str] = []
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.nn_model: Optional[NearestNeighbors] = None
        self.cov_model: Optional[LedoitWolf] = None
        self.iso_forest: Optional[IsolationForest] = None
        self.train_nn_quantiles: Dict[str, float] = {}
        self.train_maha_quantiles: Dict[str, float] = {}
        self.default_ood_threshold: float = 0.0

    def fit(self, X_train: pd.DataFrame) -> "OutOfDistributionDetector":
        self.feature_order = list(X_train.columns)
        X_imp = self.imputer.fit_transform(X_train)
        X_scaled = self.scaler.fit_transform(X_imp)

        # 1-NN distance among training samples (use k=2 and take second neighbor = LOO distance)
        self.nn_model = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(X_scaled)
        dists, _ = self.nn_model.kneighbors(X_scaled)
        train_loo_nn = dists[:, 1]

        # Regularized Mahalanobis distance
        self.cov_model = LedoitWolf(assume_centered=False).fit(X_scaled)
        train_maha = np.sqrt(np.maximum(self.cov_model.mahalanobis(X_scaled), 0.0))

        # Exploratory Isolation Forest
        self.iso_forest = IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=self.random_state,
        ).fit(X_scaled)

        self.train_nn_quantiles = {
            "p50": round(float(np.percentile(train_loo_nn, 50)), 4),
            "p90": round(float(np.percentile(train_loo_nn, 90)), 4),
            "p95": round(float(np.percentile(train_loo_nn, 95)), 4),
            "p99": round(float(np.percentile(train_loo_nn, 99)), 4),
            "max": round(float(np.max(train_loo_nn)), 4),
        }
        self.train_maha_quantiles = {
            "p50": round(float(np.percentile(train_maha, 50)), 4),
            "p90": round(float(np.percentile(train_maha, 90)), 4),
            "p95": round(float(np.percentile(train_maha, 95)), 4),
            "p99": round(float(np.percentile(train_maha, 99)), 4),
            "max": round(float(np.max(train_maha)), 4),
        }
        # Primary threshold selected strictly from training 95th percentile LOO 1-NN distance
        self.default_ood_threshold = self.train_nn_quantiles["p95"]
        return self

    def score_dataframe(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        if self.nn_model is None or self.cov_model is None or self.iso_forest is None:
            raise RuntimeError("OutOfDistributionDetector must be fitted before scoring.")
        X_ordered = X[self.feature_order]
        X_imp = self.imputer.transform(X_ordered)
        X_scaled = self.scaler.transform(X_imp)

        nn_dists, _ = self.nn_model.kneighbors(X_scaled, n_neighbors=1)
        nn_scores = nn_dists[:, 0]
        maha_scores = np.sqrt(np.maximum(self.cov_model.mahalanobis(X_scaled), 0.0))
        # Negate decision_function so higher = more anomalous
        iso_anomaly_scores = -self.iso_forest.decision_function(X_scaled)
        iso_outliers = self.iso_forest.predict(X_scaled) == -1

        return {
            "nn_distance": nn_scores,
            "mahalanobis_distance": maha_scores,
            "isolation_forest_anomaly": iso_anomaly_scores,
            "isolation_forest_flagged": iso_outliers,
        }

    def score_single(self, parsed_numeric: Dict[str, Optional[float]]) -> Dict[str, Any]:
        row_df = pd.DataFrame([{col: parsed_numeric.get(col) for col in self.feature_order}])
        scores = self.score_dataframe(row_df)
        nn_dist = round(float(scores["nn_distance"][0]), 4)
        maha_dist = round(float(scores["mahalanobis_distance"][0]), 4)
        iso_score = round(float(scores["isolation_forest_anomaly"][0]), 4)
        iso_flag = bool(scores["isolation_forest_flagged"][0])
        return {
            "nn_distance": nn_dist,
            "mahalanobis_distance": maha_dist,
            "isolation_forest_anomaly": iso_score,
            "isolation_forest_flagged": iso_flag,
            "default_ood_threshold": self.default_ood_threshold,
            "is_ood_default": nn_dist > self.default_ood_threshold,
        }
