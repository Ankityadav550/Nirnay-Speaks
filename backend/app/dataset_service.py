from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import config
from .api_errors import ApiError

MISSING_TOKENS = {"", "na", "n/a", "null", "none", "nan", "undefined", "?"}

CBC_PARAMETER_META: Dict[str, Dict[str, str]] = {
    "WBC": {"fullName": "White Blood Cell Count", "unit": "10^3/uL"},
    "LYMp": {"fullName": "Lymphocyte Percentage", "unit": "%"},
    "NEUTp": {"fullName": "Neutrophil Percentage", "unit": "%"},
    "LYMn": {"fullName": "Lymphocyte Absolute Count", "unit": "10^3/uL"},
    "NEUTn": {"fullName": "Neutrophil Absolute Count", "unit": "10^3/uL"},
    "RBC": {"fullName": "Red Blood Cell Count", "unit": "10^6/uL"},
    "HGB": {"fullName": "Hemoglobin", "unit": "g/dL"},
    "HCT": {"fullName": "Hematocrit", "unit": "%"},
    "MCV": {"fullName": "Mean Corpuscular Volume", "unit": "fL"},
    "MCH": {"fullName": "Mean Corpuscular Hemoglobin", "unit": "pg"},
    "MCHC": {"fullName": "Mean Corpuscular Hemoglobin Conc.", "unit": "g/dL"},
    "PLT": {"fullName": "Platelet Count", "unit": "10^3/uL"},
    "PDW": {"fullName": "Platelet Distribution Width", "unit": "fL"},
    "PCT": {"fullName": "Plateletcrit", "unit": "%"},
}

DATASET_REGISTRY: List[Dict[str, Any]] = [
    {
        "id": "cbc",
        "filename": "diagnosed_cbc_data_v4.csv",
        "title": "CBC Dataset",
        "shortDescription": "Complete Blood Count laboratory panel with 9 hematological diagnosis classes.",
        "focus": "Primary lab-data experiment",
        "role": "primary",
        "isPrimary": True,
        "badge": "Primary Dataset",
        "target": "Diagnosis",
        "note": "Primary clinical laboratory test dataset with 9 hematological diagnosis labels. Intended for research evaluation only.",
    },
    {
        "id": "ckd",
        "filename": "Chronic_Kidney_Dsease_data.csv",
        "title": "Chronic Kidney Disease Dataset",
        "shortDescription": "Multimodal clinical, lifestyle, and renal biomarker cohort for CKD classification.",
        "focus": "Secondary structured-data experiment",
        "role": "secondary",
        "isPrimary": False,
        "badge": "Secondary Dataset",
        "target": "Diagnosis",
        "note": "Binary target (0/1); verify dataset documentation and label semantics before interpretation.",
    },
    {
        "id": "heart",
        "filename": "heart_cleveland_upload.csv",
        "title": "Cleveland Heart Disease Dataset",
        "shortDescription": "Classic cardiovascular risk indicators and cardiac stress-test measurements.",
        "focus": "Reusable ML evaluation experiment",
        "role": "secondary",
        "isPrimary": False,
        "badge": "Secondary Dataset",
        "target": "condition",
        "note": "Secondary cardiovascular benchmark dataset; not a primary laboratory report dataset.",
    },
]

_analysis_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _get_datasets_dir() -> Path:
    raw = os.getenv("DATASETS_DIR")
    return Path(raw).resolve() if raw else config.DATASETS_DIR.resolve()


def _is_missing_value(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in MISSING_TOKENS


def _parse_numeric(value: Any) -> Optional[float]:
    if _is_missing_value(value):
        return None
    try:
        num = float(str(value).strip())
        return num if math.isfinite(num) else None
    except ValueError:
        return None


def _round_to(value: Optional[float], decimals: int = 4) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(value, decimals)


def _quantile(sorted_vals: List[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    pos = (len(sorted_vals) - 1) * q
    base = int(math.floor(pos))
    rest = pos - base
    if base + 1 < len(sorted_vals):
        return sorted_vals[base] + rest * (sorted_vals[base + 1] - sorted_vals[base])
    return sorted_vals[base]


def _count_duplicate_rows(rows: List[Dict[str, str]], columns: List[str]) -> int:
    seen = set()
    duplicates = 0
    for row in rows:
        key = "\x01".join("" if row.get(col) is None else str(row.get(col, "")) for col in columns)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def _compute_histogram(values: List[float], requested_bins: int = 12) -> List[Dict[str, Any]]:
    if not values:
        return []
    min_val = min(values)
    max_val = max(values)
    if min_val == max_val:
        return [
            {
                "rangeLabel": f"{_round_to(min_val, 2)}",
                "min": _round_to(min_val, 4),
                "max": _round_to(max_val, 4),
                "count": len(values),
            }
        ]
    distinct_count = len(set(values))
    bin_count = max(4, min(requested_bins, distinct_count))
    step = (max_val - min_val) / bin_count
    decimals = 2 if abs(max_val - min_val) < 5 else 1
    bins: List[Dict[str, Any]] = []
    for idx in range(bin_count):
        start = min_val + idx * step
        end = max_val if idx == bin_count - 1 else min_val + (idx + 1) * step
        bins.append(
            {
                "rangeLabel": f"{_round_to(start, decimals)}–{_round_to(end, decimals)}",
                "min": _round_to(start, 4),
                "max": _round_to(end, 4),
                "count": 0,
            }
        )
    for val in values:
        idx = int(math.floor((val - min_val) / step))
        idx = max(0, min(bin_count - 1, idx))
        bins[idx]["count"] += 1
    return bins


def _compute_column_profiles(
    rows: List[Dict[str, str]], columns: List[str], target_column: str
) -> Tuple[List[Dict[str, Any]], int]:
    total_rows = len(rows)
    total_missing_cells = 0
    profiles: List[Dict[str, Any]] = []

    for col in columns:
        missing_count = 0
        numeric_count = 0
        integer_count = 0
        unique_values = set()
        numeric_values: List[float] = []
        sample_values: List[str] = []

        for row in rows:
            raw = row.get(col)
            if _is_missing_value(raw):
                missing_count += 1
                continue
            trimmed = str(raw).strip()
            unique_values.add(trimmed)
            if len(sample_values) < 3 and trimmed not in sample_values:
                sample_values.append(trimmed)
            num = _parse_numeric(trimmed)
            if num is not None:
                numeric_count += 1
                numeric_values.append(num)
                if num.is_integer():
                    integer_count += 1

        total_missing_cells += missing_count
        non_missing = total_rows - missing_count
        is_numeric = non_missing > 0 and numeric_count == non_missing

        data_type = "Categorical"
        sub_type = "string"
        if non_missing == 0:
            data_type = "Empty"
            sub_type = "empty"
        elif len(unique_values) == 1:
            data_type = "Numeric (Constant)" if is_numeric else "Constant"
            sub_type = "constant"
        elif is_numeric:
            if len(unique_values) == 2:
                data_type = "Numeric (Binary)"
                sub_type = "binary"
            elif integer_count == non_missing:
                data_type = "Numeric (Integer)"
                sub_type = "discrete"
            else:
                data_type = "Numeric (Float)"
                sub_type = "continuous"
        elif len(unique_values) == 2:
            data_type = "Categorical (Binary)"
            sub_type = "binary"

        profiles.append(
            {
                "name": col,
                "isTarget": col == target_column,
                "isNumeric": is_numeric,
                "dataType": data_type,
                "subType": sub_type,
                "nonMissingCount": non_missing,
                "missingCount": missing_count,
                "missingPct": _round_to((missing_count / total_rows) * 100, 2) if total_rows else 0,
                "uniqueCount": len(unique_values),
                "sampleValues": sample_values,
                "_numericValues": numeric_values,
            }
        )
    return profiles, total_missing_cells


def _compute_numeric_statistics(profiles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    stats: List[Dict[str, Any]] = []
    for profile in profiles:
        vals: List[float] = profile["_numericValues"]
        if not profile["isNumeric"] or not vals:
            continue
        sorted_vals = sorted(vals)
        count = len(sorted_vals)
        mean = sum(sorted_vals) / count
        variance = sum((v - mean) ** 2 for v in sorted_vals) / (count - 1) if count > 1 else 0.0
        std = math.sqrt(variance)
        q25 = _quantile(sorted_vals, 0.25)
        median = _quantile(sorted_vals, 0.5)
        q75 = _quantile(sorted_vals, 0.75)
        iqr = (q75 - q25) if (q75 is not None and q25 is not None) else None
        stats.append(
            {
                "column": profile["name"],
                "isTarget": profile["isTarget"],
                "count": count,
                "missing": profile["missingCount"],
                "uniqueCount": profile["uniqueCount"],
                "mean": _round_to(mean, 4),
                "std": _round_to(std, 4),
                "min": _round_to(sorted_vals[0], 4),
                "q25": _round_to(q25, 4),
                "median": _round_to(median, 4),
                "q75": _round_to(q75, 4),
                "max": _round_to(sorted_vals[-1], 4),
                "iqr": _round_to(iqr, 4),
                "bins": _compute_histogram(vals, 12),
            }
        )
    return stats


def _compute_target_distribution(rows: List[Dict[str, str]], target_column: str) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for row in rows:
        raw = row.get(target_column)
        label = "(Missing)" if _is_missing_value(raw) else str(raw).strip()
        counts[label] = counts.get(label, 0) + 1

    total_rows = len(rows)
    classes = sorted(
        [
            {
                "label": label,
                "count": count,
                "percentage": _round_to((count / total_rows) * 100, 2) if total_rows else 0,
            }
            for label, count in counts.items()
        ],
        key=lambda c: c["count"],
        reverse=True,
    )
    majority = classes[0] if classes else None
    minority = classes[-1] if classes else None
    ratio = (
        _round_to(majority["count"] / minority["count"], 2)
        if (majority and minority and minority["count"] > 0)
        else None
    )
    gap = _round_to((majority["percentage"] or 0) - (minority["percentage"] or 0), 2) if (majority and minority) else 0
    imbalance_level = "Balanced"
    if ratio is not None:
        if ratio >= 4:
            imbalance_level = "Severe Imbalance"
        elif ratio >= 1.5:
            imbalance_level = "Moderate Imbalance"
    return {
        "targetColumn": target_column,
        "totalRows": total_rows,
        "validCount": total_rows,
        "classCount": len(classes),
        "classes": classes,
        "countsMap": counts,
        "majorityClass": majority,
        "minorityClass": minority,
        "imbalanceRatio": ratio,
        "imbalanceGapPct": gap,
        "imbalanceLevel": imbalance_level,
    }


def _compute_cbc_specific_analysis(
    rows: List[Dict[str, str]],
    target_column: str,
    numeric_stats: List[Dict[str, Any]],
    target_dist: Dict[str, Any],
    duplicates: int,
    missing_cells: int,
) -> Dict[str, Any]:
    stats_by_col = {s["column"]: s for s in numeric_stats}
    cbc_params = [
        {**stats_by_col[col], "fullName": meta["fullName"], "unit": meta["unit"]}
        for col, meta in CBC_PARAMETER_META.items()
        if col in stats_by_col
    ]
    key_biomarkers = [c for c in ["WBC", "RBC", "HGB", "HCT", "MCV", "PLT"] if c in stats_by_col]
    acc: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        label = "(Missing)" if _is_missing_value(row.get(target_column)) else str(row.get(target_column)).strip()
        entry = acc.setdefault(label, {"count": 0, "sums": {}, "counts": {}})
        entry["count"] += 1
        for marker in key_biomarkers:
            num = _parse_numeric(row.get(marker))
            if num is not None:
                entry["sums"][marker] = entry["sums"].get(marker, 0.0) + num
                entry["counts"][marker] = entry["counts"].get(marker, 0) + 1

    per_class_means = []
    for cls in target_dist["classes"]:
        entry = acc.get(cls["label"])
        means = {
            m: (_round_to(entry["sums"][m] / entry["counts"][m], 2) if entry and entry["counts"].get(m) else None)
            for m in key_biomarkers
        }
        per_class_means.append(
            {
                "diagnosis": cls["label"],
                "count": cls["count"],
                "percentage": cls["percentage"],
                "means": means,
            }
        )

    return {
        "totalRecords": len(rows),
        "totalNumericalFeatures": sum(1 for s in numeric_stats if not s["isTarget"]),
        "numberOfTargetClasses": target_dist["classCount"],
        "duplicateRecords": duplicates,
        "missingValues": missing_cells,
        "classDistribution": target_dist["classes"],
        "cbcParameters": cbc_params,
        "keyBiomarkers": key_biomarkers,
        "perClassMeans": per_class_means,
    }


def _compute_secondary_specific_analysis(
    meta: Dict[str, Any],
    profiles: List[Dict[str, Any]],
    numeric_stats: List[Dict[str, Any]],
    target_dist: Dict[str, Any],
    duplicates: int,
    missing_cells: int,
) -> Dict[str, Any]:
    constant_cols = [p["name"] for p in profiles if p["subType"] == "constant"]
    binary_cols = [p["name"] for p in profiles if not p["isTarget"] and p["subType"] == "binary"]
    continuous_cols = [p["name"] for p in profiles if not p["isTarget"] and p["subType"] in ("continuous", "discrete")]
    return {
        "datasetId": meta["id"],
        "totalRecords": target_dist["totalRows"],
        "totalNumericalFeatures": sum(1 for s in numeric_stats if not s["isTarget"]),
        "numberOfTargetClasses": target_dist["classCount"],
        "duplicateRecords": duplicates,
        "missingValues": missing_cells,
        "continuousFeatureCount": len(continuous_cols),
        "binaryFeatureCount": len(binary_cols),
        "constantColumns": constant_cols,
        "classDistribution": target_dist["classes"],
    }


def _load_and_analyze_dataset(meta: Dict[str, Any]) -> Dict[str, Any]:
    file_path = _get_datasets_dir() / meta["filename"]
    if not file_path.exists():
        raise ApiError(f"Dataset file not found: {meta['filename']}", status_code=404)

    mtime = file_path.stat().st_mtime
    cached = _analysis_cache.get(meta["id"])
    if cached and cached[0] == mtime:
        return cached[1]

    try:
        with open(file_path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            column_names = [c.strip() for c in (reader.fieldnames or [])]
            rows: List[Dict[str, str]] = []
            for raw_row in reader:
                if not raw_row or all(v is None or str(v).strip() == "" for v in raw_row.values()):
                    continue
                row = {(k.strip() if isinstance(k, str) else k): (v.strip() if isinstance(v, str) else v) for k, v in raw_row.items() if k is not None}
                rows.append(row)
    except csv.Error as exc:
        raise ApiError(f"Malformed CSV in {meta['filename']}: {exc}", status_code=422) from exc
    except OSError as exc:
        raise ApiError(f"Unable to read dataset file {meta['filename']}: {exc}", status_code=500) from exc

    if not rows:
        raise ApiError(f"Dataset {meta['filename']} contains no data rows.", status_code=422)

    profiles, total_missing = _compute_column_profiles(rows, column_names, meta["target"])
    duplicates = _count_duplicate_rows(rows, column_names)
    numeric_stats = _compute_numeric_statistics(profiles)
    target_dist = _compute_target_distribution(rows, meta["target"])
    clean_columns = [{k: v for k, v in p.items() if k != "_numericValues"} for p in profiles]

    feature_count = max(0, len(column_names) - 1) if meta["target"] in column_names else len(column_names)
    numerical_feature_count = sum(1 for c in clean_columns if c["isNumeric"] and not c["isTarget"])
    categorical_feature_count = sum(1 for c in clean_columns if not c["isNumeric"] and not c["isTarget"])

    specific = (
        _compute_cbc_specific_analysis(rows, meta["target"], numeric_stats, target_dist, duplicates, total_missing)
        if meta["id"] == "cbc"
        else _compute_secondary_specific_analysis(meta, clean_columns, numeric_stats, target_dist, duplicates, total_missing)
    )

    summary = {
        **meta,
        "rows": len(rows),
        "columns": len(column_names),
        "featureCount": feature_count,
        "numericalFeatureCount": numerical_feature_count,
        "categoricalFeatureCount": categorical_feature_count,
        "columnNames": column_names,
        "missingValues": total_missing,
        "duplicateRecords": duplicates,
        "duplicatePct": _round_to((duplicates / len(rows)) * 100, 2) if rows else 0,
        "targetCounts": target_dist["countsMap"],
        "targetClassCount": target_dist["classCount"],
        "imbalanceRatio": target_dist["imbalanceRatio"],
        "imbalanceLevel": target_dist["imbalanceLevel"],
        "available": True,
    }

    full_data = {
        "summary": summary,
        "columns": clean_columns,
        "numericStats": numeric_stats,
        "targetDistribution": target_dist,
        "specificAnalysis": specific,
        "preview": rows[:8],
    }
    _analysis_cache[meta["id"]] = (mtime, full_data)
    return full_data


def _get_dataset_meta(dataset_id: str) -> Optional[Dict[str, Any]]:
    return next((d for d in DATASET_REGISTRY if d["id"] == dataset_id), None)


def list_datasets() -> List[Dict[str, Any]]:
    out = []
    for meta in DATASET_REGISTRY:
        try:
            out.append(_load_and_analyze_dataset(meta)["summary"])
        except Exception as exc:
            out.append(
                {
                    **meta,
                    "rows": 0,
                    "columns": 0,
                    "featureCount": 0,
                    "numericalFeatureCount": 0,
                    "categoricalFeatureCount": 0,
                    "columnNames": [],
                    "missingValues": 0,
                    "duplicateRecords": 0,
                    "duplicatePct": 0,
                    "targetCounts": {},
                    "targetClassCount": 0,
                    "imbalanceRatio": None,
                    "imbalanceLevel": "Unavailable",
                    "available": False,
                    "error": str(exc),
                }
            )
    return out


def get_datasets_overview() -> Dict[str, Any]:
    datasets = list_datasets()
    available = [d for d in datasets if d.get("available")]
    return {
        "totalDatasets": len(available),
        "configuredDatasets": len(datasets),
        "totalRecords": sum(d["rows"] for d in available),
        "totalMissingValues": sum(d["missingValues"] for d in available),
        "totalDuplicates": sum(d["duplicateRecords"] for d in available),
        "primaryDatasetId": next((d["id"] for d in DATASET_REGISTRY if d["isPrimary"]), "cbc"),
        "datasets": datasets,
    }


def get_dataset(dataset_id: str) -> Optional[Dict[str, Any]]:
    meta = _get_dataset_meta(dataset_id)
    if not meta:
        return None
    analyzed = _load_and_analyze_dataset(meta)
    return {**analyzed["summary"], "preview": analyzed["preview"]}


def get_dataset_columns(dataset_id: str) -> Optional[Dict[str, Any]]:
    meta = _get_dataset_meta(dataset_id)
    if not meta:
        return None
    analyzed = _load_and_analyze_dataset(meta)
    return {
        "id": meta["id"],
        "title": meta["title"],
        "target": meta["target"],
        "rows": analyzed["summary"]["rows"],
        "totalColumns": len(analyzed["columns"]),
        "missingValues": analyzed["summary"]["missingValues"],
        "columns": analyzed["columns"],
    }


def get_dataset_stats(dataset_id: str) -> Optional[Dict[str, Any]]:
    meta = _get_dataset_meta(dataset_id)
    if not meta:
        return None
    analyzed = _load_and_analyze_dataset(meta)
    return {
        "id": meta["id"],
        "title": meta["title"],
        "rows": analyzed["summary"]["rows"],
        "numericalColumnCount": len(analyzed["numericStats"]),
        "stats": analyzed["numericStats"],
    }


def get_dataset_target(dataset_id: str) -> Optional[Dict[str, Any]]:
    meta = _get_dataset_meta(dataset_id)
    if not meta:
        return None
    analyzed = _load_and_analyze_dataset(meta)
    return {"id": meta["id"], "title": meta["title"], **analyzed["targetDistribution"]}


def get_dataset_analysis(dataset_id: str) -> Optional[Dict[str, Any]]:
    meta = _get_dataset_meta(dataset_id)
    if not meta:
        return None
    analyzed = _load_and_analyze_dataset(meta)
    return {
        "overview": analyzed["summary"],
        "columns": analyzed["columns"],
        "numericStats": analyzed["numericStats"],
        "targetDistribution": analyzed["targetDistribution"],
        "specificAnalysis": analyzed["specificAnalysis"],
        "preview": analyzed["preview"],
    }
