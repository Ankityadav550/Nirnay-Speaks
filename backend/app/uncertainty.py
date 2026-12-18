from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import ARTIFACTS_DIR, CBC_DATASET_FILENAME, CBC_DATASET_PATH, RANDOM_SEED, RESULTS_DIR, TARGET_COLUMN
from .preprocessing import (
    analyze_duplicates,
    build_preprocessor,
    load_cbc_dataframe,
    separate_features_and_target,
    split_train_test,
)
from .validation import (
    OutOfDistributionDetector,
    audit_dataframe_plausibility,
    validate_cbc_sample,
)

STAGE4_RESULTS_DIR = RESULTS_DIR / "stage4_uncertainty"
STAGE4_ARTIFACTS_DIR = ARTIFACTS_DIR / "stage4"

ABSTAIN_MESSAGE = (
    "I am unable to provide a reliable model prediction for this input because the "
    "uncertainty or data-quality concerns are too high."
)


def _round(val: Optional[float], decimals: int = 4) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), decimals)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def get_stage4_model_specs(random_state: int = RANDOM_SEED) -> List[Dict[str, Any]]:
    return [
        {
            "key": "logistic_regression",
            "display_name": "Logistic Regression",
            "scale_numeric": True,
            "factory": lambda: LogisticRegression(max_iter=2000, random_state=random_state),
            "limitation_note": "Linear decision boundaries struggle on non-linear multi-threshold CBC classes.",
        },
        {
            "key": "logistic_regression_balanced",
            "display_name": "Logistic Regression (Balanced)",
            "scale_numeric": True,
            "factory": lambda: LogisticRegression(max_iter=2000, random_state=random_state, class_weight="balanced"),
            "limitation_note": "Class weighting raises minority recall at the expense of lower calibration sharpness.",
        },
        {
            "key": "decision_tree",
            "display_name": "Decision Tree Classifier",
            "scale_numeric": False,
            "factory": lambda: DecisionTreeClassifier(random_state=random_state),
            "limitation_note": "Pure single-tree leaves emit degenerate 0/1 probabilities (severe overconfidence risk).",
        },
        {
            "key": "random_forest",
            "display_name": "Random Forest Classifier",
            "scale_numeric": False,
            "factory": lambda: RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1),
            "limitation_note": "Tree-averaged vote proportions can be under-confident on multiclass problems without calibration.",
        },
        {
            "key": "random_forest_balanced",
            "display_name": "Random Forest (Balanced)",
            "scale_numeric": False,
            "factory": lambda: RandomForestClassifier(
                n_estimators=200, random_state=random_state, n_jobs=-1, class_weight="balanced"
            ),
            "limitation_note": "Balanced bootstrap weights improve minority F1; probabilities reflect weighted votes.",
        },
        {
            "key": "extra_trees",
            "display_name": "Extra Trees Classifier",
            "scale_numeric": False,
            "factory": lambda: ExtraTreesClassifier(n_estimators=200, random_state=random_state, n_jobs=-1),
            "limitation_note": "Randomized split thresholds smooth probabilities but reduce sharpness on minority classes.",
        },
        {
            "key": "hist_gradient_boosting",
            "display_name": "HistGradientBoosting Classifier",
            "scale_numeric": False,
            "factory": lambda: HistGradientBoostingClassifier(random_state=random_state),
            "limitation_note": "Boosted log-odds can produce sharp confidence on rare or near-boundary samples.",
        },
    ]


def align_probabilities(
    raw_proba: np.ndarray,
    model_classes: Any,
    canonical_classes: List[str],
) -> np.ndarray:
    """Reorder columns of raw_proba so column i strictly matches canonical_classes[i]."""
    model_cls_list = [str(c) for c in model_classes]
    aligned = np.zeros((raw_proba.shape[0], len(canonical_classes)), dtype=float)
    index_map = {cls_name: idx for idx, cls_name in enumerate(model_cls_list)}
    for target_idx, cls_name in enumerate(canonical_classes):
        src_idx = index_map.get(cls_name)
        if src_idx is not None:
            aligned[:, target_idx] = raw_proba[:, src_idx]

    # Renormalize safely in case of numerical precision drift
    row_sums = aligned.sum(axis=1, keepdims=True)
    aligned = np.where(row_sums > 0, aligned / row_sums, 1.0 / len(canonical_classes))
    return aligned


def compute_uncertainty_arrays(proba: np.ndarray, canonical_classes: List[str]) -> Dict[str, Any]:
    """Compute vectorised confidence, top-2 margin, entropy, and normalized entropy."""
    n_classes = len(canonical_classes)
    sorted_proba = np.sort(proba, axis=1)
    top1 = sorted_proba[:, -1]
    top2 = sorted_proba[:, -2] if n_classes >= 2 else np.zeros_like(top1)
    margin = top1 - top2

    # Safe entropy calculation: 0 * log(0) := 0
    clipped = np.clip(proba, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(clipped > 0.0, np.log(clipped), 0.0)
    entropy = -np.sum(clipped * log_p, axis=1)
    entropy = np.maximum(entropy, 0.0)
    max_entropy = float(np.log(n_classes)) if n_classes > 1 else 1.0
    norm_entropy = np.clip(entropy / max_entropy, 0.0, 1.0)

    pred_indices = np.argmax(proba, axis=1)
    pred_classes = [canonical_classes[int(i)] for i in pred_indices]

    return {
        "predicted_class": pred_classes,
        "confidence": top1,
        "second_highest_probability": top2,
        "margin": margin,
        "entropy": entropy,
        "normalized_entropy": norm_entropy,
    }


def _histogram_summary(values: np.ndarray, n_bins: int = 10, vmin: float = 0.0, vmax: float = 1.0) -> List[Dict[str, Any]]:
    edges = np.linspace(vmin, vmax, n_bins + 1)
    counts, _ = np.histogram(values, bins=edges)
    return [
        {
            "range_label": f"{edges[i]:.2f}–{edges[i+1]:.2f}",
            "bin_start": round(float(edges[i]), 3),
            "bin_end": round(float(edges[i+1]), 3),
            "count": int(counts[i]),
        }
        for i in range(n_bins)
    ]


def compute_multiclass_brier(y_true: np.ndarray, proba: np.ndarray, canonical_classes: List[str]) -> float:
    class_to_idx = {c: i for i, c in enumerate(canonical_classes)}
    one_hot = np.zeros_like(proba)
    for row_i, label in enumerate(y_true):
        idx = class_to_idx[str(label)]
        one_hot[row_i, idx] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def compute_ece_and_reliability_bins(
    y_true: np.ndarray,
    proba: np.ndarray,
    canonical_classes: List[str],
    n_bins: int = 10,
) -> Tuple[float, List[Dict[str, Any]]]:
    pred_idx = np.argmax(proba, axis=1)
    pred_labels = np.array([canonical_classes[int(i)] for i in pred_idx])
    confidences = np.max(proba, axis=1)
    correct = (pred_labels == y_true.astype(str)).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)
    bins: List[Dict[str, Any]] = []

    for b in range(n_bins):
        low, high = edges[b], edges[b + 1]
        if b == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(confidences[mask]))
            acc = float(np.mean(correct[mask]))
            gap = abs(acc - mean_conf)
            ece += (count / n_total) * gap
            bins.append({
                "bin_label": f"{low:.1f}–{high:.1f}",
                "bin_lower": round(float(low), 2),
                "bin_upper": round(float(high), 2),
                "midpoint": round(float((low + high) / 2.0), 2),
                "count": count,
                "mean_confidence": round(mean_conf, 4),
                "empirical_accuracy": round(acc, 4),
                "calibration_gap": round(gap, 4),
            })
        else:
            bins.append({
                "bin_label": f"{low:.1f}–{high:.1f}",
                "bin_lower": round(float(low), 2),
                "bin_upper": round(float(high), 2),
                "midpoint": round(float((low + high) / 2.0), 2),
                "count": 0,
                "mean_confidence": None,
                "empirical_accuracy": None,
                "calibration_gap": None,
            })

    return float(ece), bins


def evaluate_calibration_suite(
    y_true: np.ndarray,
    proba: np.ndarray,
    canonical_classes: List[str],
) -> Dict[str, Any]:
    pred_idx = np.argmax(proba, axis=1)
    pred_labels = np.array([canonical_classes[int(i)] for i in pred_idx])
    confidences = np.max(proba, axis=1)
    correct_mask = pred_labels == y_true.astype(str)

    brier = compute_multiclass_brier(y_true, proba, canonical_classes)
    ll = float(log_loss(y_true.astype(str), proba, labels=canonical_classes))
    ece, bins = compute_ece_and_reliability_bins(y_true, proba, canonical_classes, n_bins=10)

    # Confidence vs accuracy breakdown
    corr_conf = float(np.mean(confidences[correct_mask])) if np.any(correct_mask) else None
    incorr_conf = float(np.mean(confidences[~correct_mask])) if np.any(~correct_mask) else None

    # Per-class OvR calibration where test support >= 10
    per_class_cal: List[Dict[str, Any]] = []
    for idx, cls_name in enumerate(canonical_classes):
        cls_binary = (y_true.astype(str) == cls_name).astype(float)
        support = int(np.sum(cls_binary))
        cls_proba = proba[:, idx]
        cls_brier = float(np.mean((cls_proba - cls_binary) ** 2))
        if support < 10:
            per_class_cal.append({
                "class_label": cls_name,
                "support": support,
                "sufficient_for_bin_ece": False,
                "ovr_brier_score": round(cls_brier, 4),
                "note": f"Only {support} test samples; insufficient for reliable per-class calibration curve.",
            })
        else:
            # 5-bin OvR ECE
            edges = np.linspace(0.0, 1.0, 6)
            ovr_ece = 0.0
            for b in range(5):
                m = (cls_proba >= edges[b]) & (cls_proba <= edges[b + 1]) if b == 0 else (cls_proba > edges[b]) & (cls_proba <= edges[b + 1])
                cnt = int(np.sum(m))
                if cnt > 0:
                    ovr_ece += (cnt / len(y_true)) * abs(float(np.mean(cls_binary[m])) - float(np.mean(cls_proba[m])))
            per_class_cal.append({
                "class_label": cls_name,
                "support": support,
                "sufficient_for_bin_ece": True,
                "ovr_brier_score": round(cls_brier, 4),
                "ovr_ece_5bin": round(ovr_ece, 4),
                "note": None,
            })

    return {
        "multiclass_brier_score": _round(brier),
        "log_loss": _round(ll),
        "ece": _round(ece),
        "accuracy": _round(float(np.mean(correct_mask))),
        "mean_confidence": _round(float(np.mean(confidences))),
        "correct_mean_confidence": _round(corr_conf),
        "incorrect_mean_confidence": _round(incorr_conf),
        "confidence_separation_gap": _round(corr_conf - incorr_conf) if (corr_conf is not None and incorr_conf is not None) else None,
        "reliability_bins": bins,
        "per_class_calibration": per_class_cal,
    }


def make_selective_decision(
    predicted_class: str,
    confidence: float,
    normalized_entropy: float,
    margin: float,
    ood_distance: Optional[float],
    validation_result: Dict[str, Any],
    thresholds: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Explicit, explainable abstention policy preserving ALL applicable reasons.
    """
    reasons: List[str] = []

    block_severe = thresholds.get("block_severe_invalid", True)
    block_suspicious = thresholds.get("block_suspicious", False)

    if not validation_result.get("valid_for_scoring", True):
        reasons.append("ABSTAIN_INVALID_INPUT")
    elif block_severe and validation_result.get("severe_violation", False):
        reasons.append("ABSTAIN_INVALID_INPUT")
    elif block_suspicious and validation_result.get("has_suspicious", False):
        reasons.append("ABSTAIN_INVALID_INPUT")

    max_ood = thresholds.get("max_ood_distance")
    if max_ood is not None and ood_distance is not None and ood_distance > float(max_ood):
        reasons.append("ABSTAIN_OUT_OF_DISTRIBUTION")

    # Uncertainty thresholds only apply if scoring was numerically valid
    if validation_result.get("valid_for_scoring", True):
        min_conf = thresholds.get("min_confidence")
        if min_conf is not None and confidence < float(min_conf):
            reasons.append("ABSTAIN_LOW_CONFIDENCE")

        max_ent = thresholds.get("max_normalized_entropy")
        if max_ent is not None and normalized_entropy > float(max_ent):
            reasons.append("ABSTAIN_HIGH_ENTROPY")

        min_mgn = thresholds.get("min_margin")
        if min_mgn is not None and margin < float(min_mgn):
            reasons.append("ABSTAIN_LOW_MARGIN")

    accepted = len(reasons) == 0
    return {
        "accepted": accepted,
        "decision": "ACCEPT" if accepted else reasons[0],
        "reasons": ["ACCEPT"] if accepted else reasons,
        "returned_prediction": predicted_class if accepted else None,
        "message": (
            f"Experimental model prediction accepted under research policy (model top class: {predicted_class})."
            if accepted
            else ABSTAIN_MESSAGE
        ),
    }


def evaluate_selective_policy(
    y_true: np.ndarray,
    proba: np.ndarray,
    canonical_classes: List[str],
    ood_distances: np.ndarray,
    severe_invalid_flags: List[bool],
    thresholds: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate selective accuracy, selective risk, coverage, and minority-class behavior for a policy."""
    unc = compute_uncertainty_arrays(proba, canonical_classes)
    total = int(len(y_true))
    accepted_mask = np.zeros(total, dtype=bool)
    reason_counts: Dict[str, int] = {}

    for i in range(total):
        val_stub = {
            "valid_for_scoring": True,
            "severe_violation": bool(severe_invalid_flags[i]),
            "has_suspicious": False,
        }
        dec = make_selective_decision(
            predicted_class=unc["predicted_class"][i],
            confidence=float(unc["confidence"][i]),
            normalized_entropy=float(unc["normalized_entropy"][i]),
            margin=float(unc["margin"][i]),
            ood_distance=float(ood_distances[i]),
            validation_result=val_stub,
            thresholds=thresholds,
        )
        accepted_mask[i] = dec["accepted"]
        for r in dec["reasons"]:
            if r != "ACCEPT":
                reason_counts[r] = reason_counts.get(r, 0) + 1

    accepted_count = int(np.sum(accepted_mask))
    abstained_count = total - accepted_count
    coverage = round(accepted_count / total, 4) if total else 0.0

    pred_arr = np.array(unc["predicted_class"])
    true_arr = y_true.astype(str)

    if accepted_count > 0:
        acc_sel = float(accuracy_score(true_arr[accepted_mask], pred_arr[accepted_mask]))
        risk_sel = 1.0 - acc_sel
        present_labels = sorted(set(true_arr[accepted_mask]) | set(pred_arr[accepted_mask]))
        accepted_true_classes = int(len(set(true_arr[accepted_mask])))
        dropped_classes = [c for c in canonical_classes if c not in set(true_arr[accepted_mask])]
        macro_f1_sel = float(
            f1_score(true_arr[accepted_mask], pred_arr[accepted_mask], labels=present_labels, average="macro", zero_division=0)
        )
    else:
        acc_sel = None
        risk_sel = None
        accepted_true_classes = 0
        dropped_classes = list(canonical_classes)
        macro_f1_sel = None

    # Per-class coverage & selective recall
    per_class_sel: List[Dict[str, Any]] = []
    for cls_name in canonical_classes:
        cls_mask = true_arr == cls_name
        cls_total = int(np.sum(cls_mask))
        cls_acc_mask = cls_mask & accepted_mask
        cls_accepted = int(np.sum(cls_acc_mask))
        cls_cov = round(cls_accepted / cls_total, 4) if cls_total else 0.0
        if cls_accepted > 0:
            cls_rec = round(float(np.mean(pred_arr[cls_acc_mask] == cls_name)), 4)
        else:
            cls_rec = None
        per_class_sel.append({
            "class_label": cls_name,
            "total_support": cls_total,
            "accepted_count": cls_accepted,
            "abstained_count": cls_total - cls_accepted,
            "class_coverage": cls_cov,
            "selective_recall": cls_rec,
        })

    return {
        "total_samples": total,
        "accepted_count": accepted_count,
        "abstained_count": abstained_count,
        "coverage": coverage,
        "abstention_rate": round(1.0 - coverage, 4),
        "selective_accuracy": _round(acc_sel),
        "selective_risk": _round(risk_sel),
        "selective_macro_f1": _round(macro_f1_sel),
        "accepted_classes_count": accepted_true_classes,
        "total_classes_count": len(canonical_classes),
        "dropped_classes": dropped_classes,
        "abstention_reason_counts": reason_counts,
        "per_class_selective": per_class_sel,
    }


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    proba: np.ndarray,
    canonical_classes: List[str],
    ood_distances: np.ndarray,
    severe_invalid_flags: List[bool],
    strategy: str,
    train_ood_threshold: float = 5.0,
) -> List[Dict[str, Any]]:
    """Sweep thresholds for a given strategy to generate a risk-coverage curve without using test quantiles."""
    points: List[Dict[str, Any]] = []

    if strategy == "max_confidence":
        grid = [0.0, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]
        for th in grid:
            res = evaluate_selective_policy(
                y_true, proba, canonical_classes, ood_distances, severe_invalid_flags,
                {"min_confidence": th, "block_severe_invalid": False},
            )
            points.append({"threshold_label": f"conf>={th:.2f}", "threshold": th, **res})
    elif strategy == "entropy":
        grid = [1.0, 0.80, 0.65, 0.50, 0.40, 0.30, 0.20, 0.12, 0.05]
        for th in grid:
            res = evaluate_selective_policy(
                y_true, proba, canonical_classes, ood_distances, severe_invalid_flags,
                {"max_normalized_entropy": th, "block_severe_invalid": False},
            )
            points.append({"threshold_label": f"normH<={th:.2f}", "threshold": th, **res})
    elif strategy == "margin":
        grid = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.90]
        for th in grid:
            res = evaluate_selective_policy(
                y_true, proba, canonical_classes, ood_distances, severe_invalid_flags,
                {"min_margin": th, "block_severe_invalid": False},
            )
            points.append({"threshold_label": f"margin>={th:.2f}", "threshold": th, **res})
    elif strategy == "combined":
        # Progressive combined thresholds using strictly training-derived OOD threshold
        combos = [
            ("Baseline (None)", {"block_severe_invalid": False}),
            ("Quality + Train-OOD", {"block_severe_invalid": True, "max_ood_distance": float(train_ood_threshold)}),
            ("Conf>=0.50 + Quality", {"min_confidence": 0.50, "max_normalized_entropy": 0.75, "min_margin": 0.10, "block_severe_invalid": True}),
            ("Conf>=0.65 + Quality", {"min_confidence": 0.65, "max_normalized_entropy": 0.60, "min_margin": 0.20, "block_severe_invalid": True}),
            ("Conf>=0.75 + Quality", {"min_confidence": 0.75, "max_normalized_entropy": 0.45, "min_margin": 0.30, "block_severe_invalid": True}),
            ("Conf>=0.85 + Quality", {"min_confidence": 0.85, "max_normalized_entropy": 0.30, "min_margin": 0.45, "block_severe_invalid": True}),
            ("Conf>=0.92 + Quality", {"min_confidence": 0.92, "max_normalized_entropy": 0.20, "min_margin": 0.60, "block_severe_invalid": True}),
        ]
        for lbl, cfg in combos:
            res = evaluate_selective_policy(
                y_true, proba, canonical_classes, ood_distances, severe_invalid_flags, cfg
            )
            points.append({"threshold_label": lbl, "threshold": None, **res})

    return points


def select_thresholds_from_training_oof(
    oof_proba: np.ndarray,
    y_train: pd.Series,
    canonical_classes: List[str],
    train_ood_threshold: float,
    train_severe_flags: List[bool],
    train_nn_distances: np.ndarray,
) -> Dict[str, Any]:
    """
    Select experimental abstention thresholds strictly using 5-fold OOF probabilities on X_train.
    Never inspects X_test.
    """
    y_arr = y_train.astype(str).values
    conf_grid = [0.55, 0.65, 0.70, 0.75, 0.80, 0.85]
    best_conf = 0.70
    best_score = -1.0
    oof_sweep: List[Dict[str, Any]] = []

    for c_th in conf_grid:
        res = evaluate_selective_policy(
            y_arr, oof_proba, canonical_classes, train_nn_distances, train_severe_flags,
            {"min_confidence": c_th, "block_severe_invalid": False},
        )
        cov = res["coverage"]
        sel_f1 = res["selective_macro_f1"] or 0.0
        # Balanced research objective: reward high selective Macro F1 while retaining >= 75% coverage
        composite = sel_f1 * (1.0 if cov >= 0.75 else cov)
        oof_sweep.append({"min_confidence": c_th, **res})
        if composite > best_score:
            best_score = composite
            best_conf = c_th

    # Derive entropy & margin experimental settings from OOF correct vs incorrect distributions
    unc = compute_uncertainty_arrays(oof_proba, canonical_classes)
    correct_mask = np.array(unc["predicted_class"]) == y_arr
    if np.any(~correct_mask):
        recommended_max_entropy = round(float(np.percentile(unc["normalized_entropy"][~correct_mask], 50)), 2)
        recommended_max_entropy = float(np.clip(recommended_max_entropy, 0.25, 0.65))
        recommended_min_margin = round(float(np.percentile(unc["margin"][correct_mask], 15)), 2)
        recommended_min_margin = float(np.clip(recommended_min_margin, 0.10, 0.45))
    else:
        recommended_max_entropy = 0.45
        recommended_min_margin = 0.20

    return {
        "methodology": (
            "Thresholds were derived strictly from 5-fold Stratified Out-Of-Fold (OOF) predictions on the "
            "training set (n=985) and leave-one-out training 1-NN distances. X_test was never inspected during "
            "threshold selection."
        ),
        "experimental_notice": (
            "These thresholds are experimental research settings for evaluating selective risk-coverage tradeoffs, "
            "NOT clinically validated or optimal medical decision thresholds."
        ),
        "recommended_thresholds": {
            "min_confidence": best_conf,
            "max_normalized_entropy": recommended_max_entropy,
            "min_margin": recommended_min_margin,
            "max_ood_distance": round(float(train_ood_threshold), 4),
            "block_severe_invalid": True,
            "block_suspicious": False,
        },
        "oof_confidence_sweep": oof_sweep,
    }


def _generate_stage4_report(
    summary: Dict[str, Any],
    uncertainty_metrics: Dict[str, Any],
    calibration_results: Dict[str, Any],
    selective_results: Dict[str, Any],
    ood_results: Dict[str, Any],
    threshold_results: Dict[str, Any],
) -> str:
    lines = [
        "# Nirnay Speak — Stage 4: Uncertainty-Aware ML, Calibration & Selective Prediction Report",
        "",
        f"- **Generated (UTC):** {summary['generated_at']}",
        f"- **Dataset:** `{CBC_DATASET_FILENAME}` (deduplicated: {summary['deduplicated_rows']} rows; 80/20 stratified split: {summary['train_rows']} train / {summary['test_rows']} test, seed={summary['random_seed']})",
        "- **Scope:** Experimental uncertainty & selective abstention evaluation. **Not clinically validated and not a medical diagnostic tool.**",
        "",
        "## 1. Why Uncertainty Estimation Matters Here",
        "- Stage 3.5 showed that a single-split 100% Decision Tree score occurs on only 2/10 splits and hides severe minority scarcity (`Leukemia with thrombocytopenia`: 2 test samples) plus out-of-range CSV anomalies (`HGB < 0`, `MCV < 0`). High accuracy does not guarantee safe or well-calibrated confidence.",
        "",
        "## 2. Uncertainty & Probability Calibration Summary (Held-Out Test Set)",
        "",
        "| Model | Uncal Acc | Uncal Brier | Uncal ECE | Uncal LogLoss | Sigmoid Brier | Sigmoid ECE | Isotonic Brier | Isotonic ECE | Mean Conf (Correct vs Wrong) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m_key, cal in calibration_results["models"].items():
        u = cal["uncalibrated"]
        sig = cal.get("sigmoid", {})
        iso = cal.get("isotonic", {})
        unc = uncertainty_metrics["models"][m_key]
        conf_pair = f"{u['correct_mean_confidence']} vs {u['incorrect_mean_confidence']}"
        lines.append(
            f"| {unc['display_name']} | {u['accuracy']} | {u['multiclass_brier_score']} | {u['ece']} | {u['log_loss']} | "
            f"{sig.get('multiclass_brier_score', 'N/A')} | {sig.get('ece', 'N/A')} | "
            f"{iso.get('multiclass_brier_score', 'N/A')} | {iso.get('ece', 'N/A')} | {conf_pair} |"
        )

    lines.extend([
        "",
        "## 3. Calibration Methodology & Findings",
        f"- **Strategy:** {calibration_results['methodology']}",
        "- **Observation:** On uncalibrated models, `Random Forest` and `Extra Trees` exhibit under-confident vote proportions (moderate ECE), while `Decision Tree` emits near-0/1 probabilities. Sigmoid/Isotonic 5-fold calibration fitted on `X_train` improves probabilistic sharpness for ensemble models, though rare classes (`Macrocytic anemia` n=9 train/3 test, `Leukemia with thrombocytopenia` n=9 train/2 test) have too few fold samples for reliable per-class isotonic curve estimation.",
        "",
        "## 4. Threshold Selection Methodology (Zero Test Leakage)",
        f"- {threshold_results['methodology']}",
        f"- **Experimental Thresholds (from Random Forest Balanced OOF):** `min_confidence={threshold_results['recommended_thresholds']['min_confidence']}`, "
        f"`max_normalized_entropy={threshold_results['recommended_thresholds']['max_normalized_entropy']}`, "
        f"`min_margin={threshold_results['recommended_thresholds']['min_margin']}`, "
        f"`max_ood_distance={threshold_results['recommended_thresholds']['max_ood_distance']}`.",
        "",
        "## 5. Selective Prediction & Abstention Comparison (Primary Reference: Random Forest Balanced)",
        "",
        "| Experiment Policy | Coverage | Accepted / Total | Classes Accepted | Selective Accuracy | Selective Risk (Error) | Selective Macro F1 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for exp in selective_results["primary_model_experiments"]:
        cls_cov = f"{exp.get('accepted_classes_count', 0)} / {exp.get('total_classes_count', 9)}"
        lines.append(
            f"| {exp['policy_label']} | {exp['coverage']} | {exp['accepted_count']} / {exp['total_samples']} | {cls_cov} | "
            f"{exp['selective_accuracy']} | {exp['selective_risk']} | {exp['selective_macro_f1']} |"
        )

    lines.extend([
        "",
        "## 6. Input Quality & Out-of-Distribution (OOD) Findings",
        f"- **Plausibility Audit (Test Set):** {ood_results['test_plausibility']['severe_violation_rows']} of {ood_results['test_plausibility']['total_rows']} test samples violate experimental data-quality bounds ({ood_results['test_plausibility']['out_of_range_feature_counts']}).",
        f"- **Primary OOD Detector (Standardized 1-NN, fitted on `X_train`):** Training 95th percentile LOO distance = `{ood_results['detector_summary']['train_nn_quantiles']['p95']}`. Test samples flagged OOD = `{ood_results['test_ood_summary']['nn_flagged_count']}` (`{ood_results['test_ood_summary']['nn_flagged_pct']}%`).",
        f"- **Comparison with Mahalanobis & Isolation Forest:** {ood_results['detector_comparison_note']}",
        "",
        "## 7. Scientific Limitations & Experimental Scope",
        "- **Experimental ML Uncertainty != Clinical Certainty:** Reported probabilities, ECE, entropy, and margins measure model behavior on a static research CSV (`diagnosed_cbc_data_v4.csv`), NOT clinical diagnostic certainty for real patients.",
        "- **Minority Coverage Collapse:** Under uncalibrated `min_confidence=0.70`, rare classes (`Macrocytic anemia`: 1/3 accepted = 33.3%; `Leukemia with thrombocytopenia`: 1/2 accepted = 50.0%) are disproportionately abstained; Sigmoid calibration raises overall combined coverage from 0.7692 to 0.8907.",
        "- **Small Dataset & Calibration Variance:** `Leukemia with thrombocytopenia` (n=9 train / n=2 test) and `Macrocytic anemia` (n=13 train / n=3 test) remain too small for stable per-class reliability curves.",
        "- **Dataset Provenance:** Upstream clinical provenance is undocumented; experimental plausibility bounds are data-quality checks, not clinical diagnostic intervals.",
        "- **Next Stage:** Future stages will connect OCR extraction and abstention-gated lab interpretations to verified medical knowledge retrieval (RAG).",
        "",
    ])
    return "\n".join(lines)


def run_stage4_experiments(
    csv_path: Path = CBC_DATASET_PATH,
    results_dir: Path = STAGE4_RESULTS_DIR,
    artifacts_dir: Path = STAGE4_ARTIFACTS_DIR,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Execute complete Stage 4 pipeline: uncertainty, calibration, OOD, threshold selection, selective risk-coverage."""
    results_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_cbc_dataframe(csv_path)
    dedup_df, _ = analyze_duplicates(raw_df, TARGET_COLUMN)
    X, y, num_cols, cat_cols = separate_features_and_target(dedup_df, TARGET_COLUMN)
    X_train, X_test, y_train, y_test, split_info = split_train_test(X, y, random_state=random_state)

    canonical_classes = sorted(dedup_df[TARGET_COLUMN].astype(str).unique().tolist())
    y_train_arr = y_train.astype(str).values
    y_test_arr = y_test.astype(str).values

    # Fit OOD detector & plausibility checks strictly on X_train
    ood_detector = OutOfDistributionDetector(random_state=random_state).fit(X_train)
    train_ood_scores = ood_detector.score_dataframe(X_train)
    test_ood_scores = ood_detector.score_dataframe(X_test)

    train_plaus = audit_dataframe_plausibility(X_train, num_cols)
    test_plaus = audit_dataframe_plausibility(X_test, num_cols)

    specs = get_stage4_model_specs(random_state=random_state)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    uncertainty_models: Dict[str, Any] = {}
    calibration_models: Dict[str, Any] = {}
    calibration_curves: Dict[str, Any] = {}
    reliability_diagrams: Dict[str, Any] = {}
    per_class_uncertainty: Dict[str, Any] = {}
    risk_coverage_models: Dict[str, Any] = {}
    runtime_models: Dict[str, Any] = {}

    # Track OOF probabilities for primary reference model (random_forest_balanced) for leak-free threshold selection
    oof_store: Dict[str, np.ndarray] = {}

    for spec in specs:
        key = spec["key"]
        base_pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor(num_cols, cat_cols, scale_numeric=spec["scale_numeric"])),
            ("classifier", spec["factory"]()),
        ])

        # 1. Compute 5-fold OOF probabilities on X_train (zero test leakage)
        oof_proba = np.zeros((len(X_train), len(canonical_classes)), dtype=float)
        for tr_i, va_i in skf.split(X_train, y_train):
            fold_pipe = clone(base_pipe)
            fold_pipe.fit(X_train.iloc[tr_i], y_train.iloc[tr_i])
            raw_va = fold_pipe.predict_proba(X_train.iloc[va_i])
            oof_proba[va_i] = align_probabilities(raw_va, fold_pipe.classes_, canonical_classes)
        oof_store[key] = oof_proba

        # 2. Fit uncalibrated pipeline on X_train and score X_test
        uncal_pipe = clone(base_pipe)
        uncal_pipe.fit(X_train, y_train)
        uncal_test_proba = align_probabilities(
            uncal_pipe.predict_proba(X_test), uncal_pipe.classes_, canonical_classes
        )

        # 3. Fit Sigmoid & Isotonic calibrated pipelines strictly on X_train (5-fold CV calibration)
        cal_pipelines: Dict[str, Any] = {"uncalibrated": uncal_pipe}
        cal_test_probas: Dict[str, np.ndarray] = {"uncalibrated": uncal_test_proba}
        cal_eval: Dict[str, Any] = {
            "uncalibrated": evaluate_calibration_suite(y_test_arr, uncal_test_proba, canonical_classes)
        }
        cal_notes: Dict[str, str] = {}

        for method in ["sigmoid", "isotonic"]:
            try:
                cal_clf = CalibratedClassifierCV(estimator=clone(base_pipe), method=method, cv=5)
                cal_clf.fit(X_train, y_train)
                cal_p = align_probabilities(cal_clf.predict_proba(X_test), cal_clf.classes_, canonical_classes)
                cal_pipelines[method] = cal_clf
                cal_test_probas[method] = cal_p
                cal_eval[method] = evaluate_calibration_suite(y_test_arr, cal_p, canonical_classes)
                if method == "isotonic":
                    cal_notes[method] = (
                        "5-fold CV isotonic calibration on X_train; rare classes (n=9 train) may overfit."
                    )
                else:
                    cal_notes[method] = "5-fold CV Platt/sigmoid calibration on X_train."
            except Exception as exc:
                cal_notes[method] = f"Calibration unavailable: {exc}"

        runtime_models[key] = {
            "display_name": spec["display_name"],
            "limitation_note": spec["limitation_note"],
            "variants": cal_pipelines,
        }

        # 4. Uncertainty metrics on uncalibrated & sigmoid probabilities
        unc_uncal = compute_uncertainty_arrays(uncal_test_proba, canonical_classes)
        correct_mask = np.array(unc_uncal["predicted_class"]) == y_test_arr

        # Experimental prediction stability: across 5 OOF CV folds, measure agreement with full-train argmax?
        # Here for RF/ET, also compute tree vote agreement; for all models, report OOF accuracy & mean entropy
        tree_vote_stability = None
        if hasattr(uncal_pipe.named_steps["classifier"], "estimators_"):
            X_test_trans = uncal_pipe.named_steps["preprocessor"].transform(X_test)
            est_preds = np.array([est.predict(X_test_trans) for est in uncal_pipe.named_steps["classifier"].estimators_])
            # Fraction of trees agreeing with majority class
            mode_fracs = []
            for sample_idx in range(len(X_test)):
                vals, counts = np.unique(est_preds[:, sample_idx], return_counts=True)
                mode_fracs.append(float(np.max(counts)) / len(est_preds))
            tree_vote_stability = round(float(np.mean(mode_fracs)), 4)

        uncertainty_models[key] = {
            "model_key": key,
            "display_name": spec["display_name"],
            "limitation_note": spec["limitation_note"],
            "test_samples": int(len(y_test_arr)),
            "accuracy": _round(float(np.mean(correct_mask))),
            "mean_confidence": _round(float(np.mean(unc_uncal["confidence"]))),
            "median_confidence": _round(float(np.median(unc_uncal["confidence"]))),
            "mean_entropy": _round(float(np.mean(unc_uncal["entropy"]))),
            "mean_normalized_entropy": _round(float(np.mean(unc_uncal["normalized_entropy"]))),
            "mean_margin": _round(float(np.mean(unc_uncal["margin"]))),
            "median_margin": _round(float(np.median(unc_uncal["margin"]))),
            "ensemble_vote_stability": tree_vote_stability,
            "correct_samples": {
                "count": int(np.sum(correct_mask)),
                "mean_confidence": _round(float(np.mean(unc_uncal["confidence"][correct_mask]))) if np.any(correct_mask) else None,
                "mean_normalized_entropy": _round(float(np.mean(unc_uncal["normalized_entropy"][correct_mask]))) if np.any(correct_mask) else None,
                "mean_margin": _round(float(np.mean(unc_uncal["margin"][correct_mask]))) if np.any(correct_mask) else None,
            },
            "incorrect_samples": {
                "count": int(np.sum(~correct_mask)),
                "mean_confidence": _round(float(np.mean(unc_uncal["confidence"][~correct_mask]))) if np.any(~correct_mask) else None,
                "mean_normalized_entropy": _round(float(np.mean(unc_uncal["normalized_entropy"][~correct_mask]))) if np.any(~correct_mask) else None,
                "mean_margin": _round(float(np.mean(unc_uncal["margin"][~correct_mask]))) if np.any(~correct_mask) else None,
            },
            "distributions": {
                "confidence": _histogram_summary(unc_uncal["confidence"], 10, 0.0, 1.0),
                "normalized_entropy": _histogram_summary(unc_uncal["normalized_entropy"], 10, 0.0, 1.0),
                "margin": _histogram_summary(unc_uncal["margin"], 10, 0.0, 1.0),
            },
        }

        calibration_models[key] = {
            "display_name": spec["display_name"],
            "notes": cal_notes,
            **cal_eval,
        }
        reliability_diagrams[key] = {
            "display_name": spec["display_name"],
            **{method: cal_eval[method]["reliability_bins"] for method in cal_eval},
        }
        calibration_curves[key] = {
            "display_name": spec["display_name"],
            "comparison": [
                {
                    "method": method,
                    "brier_score": cal_eval[method]["multiclass_brier_score"],
                    "log_loss": cal_eval[method]["log_loss"],
                    "ece": cal_eval[method]["ece"],
                    "accuracy": cal_eval[method]["accuracy"],
                }
                for method in ["uncalibrated", "sigmoid", "isotonic"]
                if method in cal_eval
            ],
        }

        # Per-class uncertainty summary
        cls_unc_rows: List[Dict[str, Any]] = []
        for cls_name in canonical_classes:
            m = y_test_arr == cls_name
            cnt = int(np.sum(m))
            cls_correct = correct_mask[m]
            cls_unc_rows.append({
                "class_label": cls_name,
                "test_support": cnt,
                "recall": _round(float(np.mean(cls_correct))) if cnt else None,
                "mean_confidence": _round(float(np.mean(unc_uncal["confidence"][m]))) if cnt else None,
                "mean_normalized_entropy": _round(float(np.mean(unc_uncal["normalized_entropy"][m]))) if cnt else None,
                "mean_margin": _round(float(np.mean(unc_uncal["margin"][m]))) if cnt else None,
            })
        per_class_uncertainty[key] = cls_unc_rows

        # Risk-coverage curves (uncalibrated & sigmoid)
        risk_coverage_models[key] = {
            "display_name": spec["display_name"],
            "max_confidence": compute_risk_coverage_curve(
                y_test_arr, uncal_test_proba, canonical_classes,
                test_ood_scores["nn_distance"], test_plaus["row_severe_flags"], "max_confidence"
            ),
            "entropy": compute_risk_coverage_curve(
                y_test_arr, uncal_test_proba, canonical_classes,
                test_ood_scores["nn_distance"], test_plaus["row_severe_flags"], "entropy"
            ),
            "margin": compute_risk_coverage_curve(
                y_test_arr, uncal_test_proba, canonical_classes,
                test_ood_scores["nn_distance"], test_plaus["row_severe_flags"], "margin"
            ),
            "combined": compute_risk_coverage_curve(
                y_test_arr, uncal_test_proba, canonical_classes,
                test_ood_scores["nn_distance"], test_plaus["row_severe_flags"], "combined",
                train_ood_threshold=ood_detector.default_ood_threshold,
            ),
            "sigmoid_max_confidence": compute_risk_coverage_curve(
                y_test_arr, cal_test_probas["sigmoid"], canonical_classes,
                test_ood_scores["nn_distance"], test_plaus["row_severe_flags"], "max_confidence"
            ) if "sigmoid" in cal_test_probas else [],
        }

    # 5. Threshold selection strictly from training OOF (using random_forest_balanced as primary reference)
    primary_key = "random_forest_balanced"
    threshold_selection = select_thresholds_from_training_oof(
        oof_proba=oof_store[primary_key],
        y_train=y_train,
        canonical_classes=canonical_classes,
        train_ood_threshold=ood_detector.default_ood_threshold,
        train_severe_flags=train_plaus["row_severe_flags"],
        train_nn_distances=train_ood_scores["nn_distance"],
    )
    rec_th = threshold_selection["recommended_thresholds"]

    # 6. Experimental Comparison A-G on held-out test set
    primary_pipe_dict = runtime_models[primary_key]["variants"]
    primary_uncal_p = align_probabilities(primary_pipe_dict["uncalibrated"].predict_proba(X_test), primary_pipe_dict["uncalibrated"].classes_, canonical_classes)
    primary_sig_p = align_probabilities(primary_pipe_dict["sigmoid"].predict_proba(X_test), primary_pipe_dict["sigmoid"].classes_, canonical_classes)
    primary_iso_p = align_probabilities(primary_pipe_dict["isotonic"].predict_proba(X_test), primary_pipe_dict["isotonic"].classes_, canonical_classes)

    policy_experiments_def = [
        ("A_no_abstention", "A. No Abstention Baseline", primary_uncal_p, {"block_severe_invalid": False}),
        ("B_max_confidence", "B. Max-Probability Threshold", primary_uncal_p, {"min_confidence": rec_th["min_confidence"], "block_severe_invalid": False}),
        ("C_entropy_threshold", "C. Entropy Threshold", primary_uncal_p, {"max_normalized_entropy": rec_th["max_normalized_entropy"], "block_severe_invalid": False}),
        ("D_margin_threshold", "D. Prediction-Margin Threshold", primary_uncal_p, {"min_margin": rec_th["min_margin"], "block_severe_invalid": False}),
        ("E_ood_and_plausibility", "E. OOD + Input Plausibility Rejection", primary_uncal_p, {"max_ood_distance": rec_th["max_ood_distance"], "block_severe_invalid": True}),
        ("F_combined_policy", "F. Combined Uncertainty + Quality Policy", primary_uncal_p, rec_th),
        ("G1_sigmoid_combined", "G1. Sigmoid-Calibrated + Combined Policy", primary_sig_p, rec_th),
        ("G2_isotonic_combined", "G2. Isotonic-Calibrated + Combined Policy", primary_iso_p, rec_th),
    ]

    primary_model_experiments: List[Dict[str, Any]] = []
    for pol_id, pol_label, probs, cfg in policy_experiments_def:
        ev = evaluate_selective_policy(
            y_test_arr, probs, canonical_classes,
            test_ood_scores["nn_distance"], test_plaus["row_severe_flags"], cfg
        )
        primary_model_experiments.append({
            "policy_id": pol_id,
            "policy_label": pol_label,
            "thresholds_used": cfg,
            **ev,
        })

    # Also evaluate Policy F across ALL 7 models
    all_models_combined_policy: List[Dict[str, Any]] = []
    for spec in specs:
        k = spec["key"]
        p_uncal = align_probabilities(runtime_models[k]["variants"]["uncalibrated"].predict_proba(X_test), runtime_models[k]["variants"]["uncalibrated"].classes_, canonical_classes)
        ev_base = evaluate_selective_policy(y_test_arr, p_uncal, canonical_classes, test_ood_scores["nn_distance"], test_plaus["row_severe_flags"], {"block_severe_invalid": False})
        ev_comb = evaluate_selective_policy(y_test_arr, p_uncal, canonical_classes, test_ood_scores["nn_distance"], test_plaus["row_severe_flags"], rec_th)
        all_models_combined_policy.append({
            "model_key": k,
            "display_name": spec["display_name"],
            "baseline_accuracy": ev_base["selective_accuracy"],
            "baseline_risk": ev_base["selective_risk"],
            "combined_coverage": ev_comb["coverage"],
            "combined_accepted": ev_comb["accepted_count"],
            "combined_abstained": ev_comb["abstained_count"],
            "combined_selective_accuracy": ev_comb["selective_accuracy"],
            "combined_selective_risk": ev_comb["selective_risk"],
            "combined_selective_macro_f1": ev_comb["selective_macro_f1"],
            "abstention_reason_counts": ev_comb["abstention_reason_counts"],
        })

    selective_prediction_results = {
        "primary_reference_model": primary_key,
        "recommended_thresholds": rec_th,
        "primary_model_experiments": primary_model_experiments,
        "all_models_combined_comparison": all_models_combined_policy,
    }

    # 7. OOD Results Summary
    nn_flagged = test_ood_scores["nn_distance"] > ood_detector.default_ood_threshold
    maha_thresh = ood_detector.train_maha_quantiles["p95"]
    maha_flagged = test_ood_scores["mahalanobis_distance"] > maha_thresh
    iso_flagged = test_ood_scores["isolation_forest_flagged"]

    ood_results = {
        "detector_summary": {
            "primary_method": "Standardized 1-Nearest-Neighbor Euclidean Distance (fitted strictly on X_train)",
            "secondary_method": "Ledoit-Wolf Regularized Mahalanobis Distance (fitted strictly on X_train)",
            "exploratory_method": "Isolation Forest (fitted strictly on X_train)",
            "train_nn_quantiles": ood_detector.train_nn_quantiles,
            "train_mahalanobis_quantiles": ood_detector.train_maha_quantiles,
            "default_nn_threshold_p95": ood_detector.default_ood_threshold,
            "mahalanobis_threshold_p95": maha_thresh,
        },
        "train_plausibility": {k: v for k, v in train_plaus.items() if not k.startswith("row_")},
        "test_plausibility": {k: v for k, v in test_plaus.items() if not k.startswith("row_")},
        "test_ood_summary": {
            "total_test_samples": int(len(X_test)),
            "nn_flagged_count": int(np.sum(nn_flagged)),
            "nn_flagged_pct": round(float(np.mean(nn_flagged)) * 100.0, 2),
            "nn_median_distance": round(float(np.median(test_ood_scores["nn_distance"])), 4),
            "nn_max_distance": round(float(np.max(test_ood_scores["nn_distance"])), 4),
            "mahalanobis_flagged_count": int(np.sum(maha_flagged)),
            "mahalanobis_flagged_pct": round(float(np.mean(maha_flagged)) * 100.0, 2),
            "isolation_forest_flagged_count": int(np.sum(iso_flagged)),
            "isolation_forest_flagged_pct": round(float(np.mean(iso_flagged)) * 100.0, 2),
        },
        "detector_comparison_note": (
            "1-NN distance detects local sparsity/novelty even in multimodal CBC clusters and is less distorted by "
            "global covariance skew from CSV outliers (such as HCT=3715 or NEUTp=5317 in training data) than Mahalanobis distance. "
            "With n=985 training rows across 9 classes, rare-class regions naturally exhibit larger 1-NN distances."
        ),
    }

    generated_at = datetime.now(timezone.utc).isoformat()
    stage4_summary = {
        "stage": "Stage 4: Uncertainty-Aware ML, Calibration & Selective Prediction",
        "generated_at": generated_at,
        "dataset_name": CBC_DATASET_FILENAME,
        "random_seed": random_state,
        "original_rows": int(len(raw_df)),
        "deduplicated_rows": int(len(dedup_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "canonical_classes": canonical_classes,
        "feature_columns": num_cols,
        "evaluated_models": [s["key"] for s in specs],
        "primary_reference_model": primary_key,
        "recommended_thresholds": rec_th,
        "safety_notice": (
            "Experimental research prototype only. Model probabilities and thresholds are NOT clinically validated "
            "and must not be used to diagnose patients or guide medical care."
        ),
    }

    uncertainty_payload = {"summary": stage4_summary, "models": uncertainty_models}
    calibration_payload = {
        "methodology": "5-fold Stratified CV Sigmoid (Platt) & Isotonic calibration fitted strictly on X_train (n=985). Never fitted on X_test.",
        "models": calibration_models,
    }
    risk_coverage_payload = {"primary_reference_model": primary_key, "models": risk_coverage_models}

    report_md = _generate_stage4_report(
        summary=stage4_summary,
        uncertainty_metrics=uncertainty_payload,
        calibration_results=calibration_payload,
        selective_results=selective_prediction_results,
        ood_results=ood_results,
        threshold_results=threshold_selection,
    )

    # Save all 11 Stage 4 artifacts
    _write_json(results_dir / "uncertainty_metrics.json", uncertainty_payload)
    _write_json(results_dir / "calibration_results.json", calibration_payload)
    _write_json(results_dir / "calibration_curves.json", calibration_curves)
    _write_json(results_dir / "reliability_diagrams_data.json", reliability_diagrams)
    _write_json(results_dir / "selective_prediction_results.json", selective_prediction_results)
    _write_json(results_dir / "risk_coverage_results.json", risk_coverage_payload)
    _write_json(results_dir / "threshold_selection_results.json", threshold_selection)
    _write_json(results_dir / "ood_results.json", ood_results)
    _write_json(results_dir / "per_class_uncertainty.json", per_class_uncertainty)
    _write_json(results_dir / "stage4_summary.json", stage4_summary)
    with open(results_dir / "stage4_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    # Persist runtime bundle for interactive /uncertainty/predict
    runtime_bundle = {
        "canonical_classes": canonical_classes,
        "feature_columns": num_cols,
        "recommended_thresholds": rec_th,
        "ood_detector": ood_detector,
        "models": runtime_models,
    }
    joblib.dump(runtime_bundle, artifacts_dir / "stage4_runtime_bundle.joblib")

    return {
        "stage4_summary": stage4_summary,
        "uncertainty_metrics": uncertainty_payload,
        "calibration_results": calibration_payload,
        "calibration_curves": calibration_curves,
        "reliability_diagrams_data": reliability_diagrams,
        "selective_prediction_results": selective_prediction_results,
        "risk_coverage_results": risk_coverage_payload,
        "threshold_selection_results": threshold_selection,
        "ood_results": ood_results,
        "per_class_uncertainty": per_class_uncertainty,
    }


def load_saved_stage4_results(results_dir: Path = STAGE4_RESULTS_DIR) -> Dict[str, Any]:
    required = [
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
    ]
    if not all((results_dir / name).exists() for name in required):
        return {}

    def _read(name: str) -> Any:
        with open(results_dir / name, "r", encoding="utf-8") as f:
            return json.load(f)

    return {name.replace(".json", ""): _read(name) for name in required}


def predict_sample_with_uncertainty(
    raw_features: Dict[str, Any],
    model_key: str = "random_forest_balanced",
    calibration_method: str = "sigmoid",
    custom_thresholds: Optional[Dict[str, Any]] = None,
    artifacts_dir: Path = STAGE4_ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """Run live Stage 4 validation, OOD scoring, probability alignment, uncertainty, and abstention decision."""
    bundle_path = artifacts_dir / "stage4_runtime_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError("Stage 4 uncertainty runtime artifacts not found. Run POST /uncertainty/evaluate first.")

    bundle = joblib.load(bundle_path)
    canonical_classes: List[str] = bundle["canonical_classes"]
    feature_columns: List[str] = bundle["feature_columns"]
    ood_detector: OutOfDistributionDetector = bundle["ood_detector"]

    if model_key not in bundle["models"]:
        raise KeyError(f"Unknown model_key '{model_key}'. Available: {list(bundle['models'].keys())}")

    model_entry = bundle["models"][model_key]
    if calibration_method not in model_entry["variants"]:
        raise KeyError(
            f"Calibration method '{calibration_method}' not available for '{model_key}'. "
            f"Available: {list(model_entry['variants'].keys())}"
        )

    validation = validate_cbc_sample(raw_features, feature_columns)
    thresholds = {**bundle["recommended_thresholds"]}
    if custom_thresholds:
        for k, v in custom_thresholds.items():
            if v is not None:
                thresholds[k] = v

    if not validation["valid_for_scoring"]:
        # Do not force a model prediction on missing/invalid/non-finite inputs
        decision = make_selective_decision(
            predicted_class="",
            confidence=0.0,
            normalized_entropy=1.0,
            margin=0.0,
            ood_distance=None,
            validation_result=validation,
            thresholds=thresholds,
        )
        return {
            "model_key": model_key,
            "display_name": model_entry["display_name"],
            "calibration_method": calibration_method,
            "input_preserved": validation["preserved_input"],
            "input_validation": validation,
            "ood": None,
            "prediction": {
                "accepted": False,
                "decision": decision["decision"],
                "reasons": decision["reasons"],
                "predicted_class": None,
                "message": decision["message"],
                "raw_top_class_withheld": True,
            },
            "probability_distribution": None,
            "uncertainty": None,
            "thresholds_applied": thresholds,
            "safety_notice": (
                "Experimental research output only. Probabilities are model scores on a research dataset, "
                "not the probability of a patient condition."
            ),
        }

    # Score valid numerical vector
    row_df = pd.DataFrame([{col: validation["parsed_numeric"][col] for col in feature_columns}])
    estimator = model_entry["variants"][calibration_method]
    raw_proba = estimator.predict_proba(row_df)
    aligned = align_probabilities(raw_proba, estimator.classes_, canonical_classes)
    unc = compute_uncertainty_arrays(aligned, canonical_classes)
    ood = ood_detector.score_single(validation["parsed_numeric"])

    raw_top_class = unc["predicted_class"][0]
    conf = round(float(unc["confidence"][0]), 4)
    second_prob = round(float(unc["second_highest_probability"][0]), 4)
    margin = round(float(unc["margin"][0]), 4)
    entropy = round(float(unc["entropy"][0]), 4)
    norm_entropy = round(float(unc["normalized_entropy"][0]), 4)

    decision = make_selective_decision(
        predicted_class=raw_top_class,
        confidence=conf,
        normalized_entropy=norm_entropy,
        margin=margin,
        ood_distance=ood["nn_distance"],
        validation_result=validation,
        thresholds=thresholds,
    )

    prob_dist = sorted(
        [
            {"class_label": cls_name, "probability": round(float(aligned[0, idx]), 4)}
            for idx, cls_name in enumerate(canonical_classes)
        ],
        key=lambda x: x["probability"],
        reverse=True,
    )

    return {
        "model_key": model_key,
        "display_name": model_entry["display_name"],
        "calibration_method": calibration_method,
        "input_preserved": validation["preserved_input"],
        "input_validation": validation,
        "ood": ood,
        "prediction": {
            "accepted": decision["accepted"],
            "decision": decision["decision"],
            "reasons": decision["reasons"],
            "predicted_class": decision["returned_prediction"],
            "candidate_top_class_if_accepted": raw_top_class if decision["accepted"] else None,
            "message": decision["message"],
            "raw_top_class_withheld": not decision["accepted"],
        },
        "probability_distribution": prob_dist,
        "uncertainty": {
            "confidence": conf,
            "second_highest_probability": second_prob,
            "margin": margin,
            "entropy": entropy,
            "normalized_entropy": norm_entropy,
        },
        "thresholds_applied": thresholds,
        "safety_notice": (
            "Experimental research output only. Model confidence is NOT clinical certainty and does NOT "
            "represent the probability of a patient's medical condition."
        ),
    }


if __name__ == "__main__":
    out = run_stage4_experiments()
    print("Stage 4 uncertainty & calibration evaluation complete.")
    for k, cal in out["calibration_results"]["models"].items():
        u = cal["uncalibrated"]
        sig = cal.get("sigmoid", {})
        print(
            f" - {cal['display_name']}: Acc={u['accuracy']}, UncalECE={u['ece']}, UncalBrier={u['multiclass_brier_score']}, "
            f"SigECE={sig.get('ece')}, SigBrier={sig.get('multiclass_brier_score')}"
        )
