from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .config import DEFAULT_CV_FOLDS, RANDOM_SEED


def _round_float(val: Optional[float], decimals: int = 4) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), decimals)


def evaluate_model_on_test(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_labels: List[str],
) -> Dict[str, Any]:
    """Evaluate a fitted pipeline on the held-out test set."""
    y_pred = pipeline.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_test, y_pred))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )

    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_test, y_pred, labels=class_labels, average=None, zero_division=0
    )

    per_class_report = [
        {
            "label": str(label),
            "precision": _round_float(p),
            "recall": _round_float(r),
            "f1": _round_float(f),
            "support": int(sup),
        }
        for label, p, r, f, sup in zip(class_labels, per_p, per_r, per_f1, per_support)
    ]

    cm = confusion_matrix(y_test, y_pred, labels=class_labels)

    roc_auc_ovr: Optional[float] = None
    roc_auc_note: Optional[str] = None
    logloss_val: Optional[float] = None
    log_loss_note: Optional[str] = None

    if hasattr(pipeline, "predict_proba"):
        try:
            y_proba = pipeline.predict_proba(X_test)
            model_classes = [str(c) for c in pipeline.classes_]
            present_test_classes = set(y_test.astype(str).unique())

            if set(model_classes).issubset(present_test_classes) and len(model_classes) >= 2:
                roc_auc_ovr = _round_float(
                    roc_auc_score(
                        y_test.astype(str),
                        y_proba,
                        multi_class="ovr",
                        average="macro",
                        labels=model_classes,
                    )
                )
            else:
                roc_auc_note = "ROC-AUC (OvR) skipped because not all trained classes appeared in y_test."

            logloss_val = _round_float(log_loss(y_test.astype(str), y_proba, labels=model_classes))
        except Exception as exc:
            if roc_auc_ovr is None and roc_auc_note is None:
                roc_auc_note = f"ROC-AUC (OvR) unavailable: {exc}"
            if logloss_val is None and log_loss_note is None:
                log_loss_note = f"Log loss unavailable: {exc}"
    else:
        roc_auc_note = "Model does not implement predict_proba."
        log_loss_note = "Model does not implement predict_proba."

    return {
        "metrics": {
            "accuracy": _round_float(accuracy),
            "balanced_accuracy": _round_float(balanced_acc),
            "macro_precision": _round_float(macro_p),
            "macro_recall": _round_float(macro_r),
            "macro_f1": _round_float(macro_f1),
            "weighted_precision": _round_float(weighted_p),
            "weighted_recall": _round_float(weighted_r),
            "weighted_f1": _round_float(weighted_f1),
            "roc_auc_ovr": roc_auc_ovr,
            "roc_auc_note": roc_auc_note,
            "log_loss": logloss_val,
            "log_loss_note": log_loss_note,
            "test_samples": int(len(y_test)),
        },
        "classification_report": per_class_report,
        "confusion_matrix": {
            "labels": [str(l) for l in class_labels],
            "matrix": cm.astype(int).tolist(),
        },
    }


def run_stratified_cv(
    pipeline_template: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    requested_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Run StratifiedKFold cross-validation strictly on the training split."""
    min_train_class_count = int(y_train.value_counts().min())
    if min_train_class_count < 2:
        return {
            "cv_method": "StratifiedKFold",
            "requested_folds": requested_folds,
            "n_folds": 0,
            "min_train_class_count": min_train_class_count,
            "fold_macro_f1": [],
            "mean_macro_f1": None,
            "std_macro_f1": None,
            "note": (
                f"Stratified CV cannot run because the smallest training class has only "
                f"{min_train_class_count} sample(s)."
            ),
        }

    actual_folds = min(requested_folds, min_train_class_count)
    note = (
        f"Executed {actual_folds}-fold StratifiedKFold on training split only "
        f"(smallest training class has {min_train_class_count} samples)."
    )
    if actual_folds < requested_folds:
        note = (
            f"Reduced folds from {requested_folds} to {actual_folds} because the smallest "
            f"training class has only {min_train_class_count} sample(s)."
        )

    skf = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=random_state)
    fold_scores: List[float] = []

    for train_idx, val_idx in skf.split(X_train, y_train):
        fold_pipe = clone(pipeline_template)
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        fold_pipe.fit(X_tr, y_tr)
        y_val_pred = fold_pipe.predict(X_val)
        score = float(f1_score(y_val, y_val_pred, average="macro", zero_division=0))
        fold_scores.append(round(score, 4))

    return {
        "cv_method": "StratifiedKFold",
        "requested_folds": requested_folds,
        "n_folds": actual_folds,
        "min_train_class_count": min_train_class_count,
        "fold_macro_f1": fold_scores,
        "mean_macro_f1": _round_float(float(np.mean(fold_scores))),
        "std_macro_f1": _round_float(float(np.std(fold_scores, ddof=0))),
        "note": note,
    }
