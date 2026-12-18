# Nidaan Speaks — Stage 3 Baseline Experiment Report

- **Generated (UTC):** 2026-11-29T12:02:51.588219+00:00
- **Dataset:** `diagnosed_cbc_data_v4.csv`
- **Target Column:** `Diagnosis` (9 classes)
- **Random Seed:** `42`
- **Purpose:** Exploratory multiclass dataset classification baselines for Stage 3 research. **Not a clinical diagnostic system.**

## 1. Dataset Characteristics & Audit
- **Original rows:** 1281 across 15 columns (14 numeric CBC features + target).
- **Missing values:** 0 missing cells across all columns.
- **Invalid numerical values:** 0 invalid entries.
- **Constant features:** 0

## 2. Duplicate Analysis & Handling
- **Original row count:** 1281
- **Exact duplicate rows:** 49
- **Duplicates with identical labels:** 49
- **Feature groups with conflicting labels:** 0
- **Deduplicated row count:** 1232
- **Decision:** All detected duplicate feature observations carry identical Diagnosis labels (49 exact duplicate rows, 0 conflicting-label groups). Exact duplicates were dropped prior to train/test splitting to prevent train-test leakage and inflated evaluation metrics, leaving the original CSV untouched.

## 3. Preprocessing & Leakage-Free Split
- **Split Strategy:** Stratified train/test split (80% train = 985 rows / 20% test = 247 rows).
- **Leakage Prevention:** Train/test split is performed prior to fitting any imputer, scaler, or encoder. Each model wraps its preprocessing inside a `scikit-learn` `Pipeline` fitted strictly on `X_train`.
- **Model-Specific Scaling:** `LogisticRegression` applies `StandardScaler` after median imputation; tree-based models apply median imputation without feature scaling.

## 4. Class Imbalance (Deduplicated Dataset)
- **Majority class:** `Healthy` (323 rows, 26.22%)
- **Minority class:** `Leukemia with thrombocytopenia` (11 rows, 0.89%)
- **Imbalance ratio:** 29.36 : 1 (Severe)

## 5. Held-Out Test Set Model Comparison

| Model | Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Log Loss | CV Mean Macro F1 |
|---|---|---|---|---|---|---|---|
| Decision Tree Classifier | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.9672 ± 0.0238 |
| Random Forest Classifier | 0.9798 | 0.8911 | 0.9201 | 0.9773 | 1.0 | 0.1757 | 0.9265 ± 0.0166 |
| HistGradientBoosting Classifier | 0.9757 | 0.8614 | 0.8881 | 0.9732 | 0.9987 | 0.1105 | 0.9229 ± 0.0187 |
| Extra Trees Classifier | 0.8947 | 0.7541 | 0.7914 | 0.8941 | 0.99 | 0.4361 | 0.8023 ± 0.0585 |
| Logistic Regression | 0.753 | 0.5328 | 0.5175 | 0.7462 | 0.9205 | 1.1511 | 0.6099 ± 0.0429 |

Top held-out **Macro F1** in this baseline run: **Decision Tree Classifier** (`1.0`). Note that higher dataset accuracy or Macro F1 does **not** establish clinical safety or suitability for patient care.

## 6. Cross-Validation Summary (Training Split Only)
- **Logistic Regression:** 5-fold StratifiedKFold -> Mean Macro F1 = `0.6099`, Std = `0.0429`, Folds = `[0.6448, 0.6195, 0.561, 0.5598, 0.6644]`. (Executed 5-fold StratifiedKFold on training split only (smallest training class has 9 samples).)
- **Decision Tree Classifier:** 5-fold StratifiedKFold -> Mean Macro F1 = `0.9672`, Std = `0.0238`, Folds = `[0.989, 0.9868, 0.9271, 0.9528, 0.9802]`. (Executed 5-fold StratifiedKFold on training split only (smallest training class has 9 samples).)
- **Random Forest Classifier:** 5-fold StratifiedKFold -> Mean Macro F1 = `0.9265`, Std = `0.0166`, Folds = `[0.9452, 0.9478, 0.9127, 0.9177, 0.9089]`. (Executed 5-fold StratifiedKFold on training split only (smallest training class has 9 samples).)
- **Extra Trees Classifier:** 5-fold StratifiedKFold -> Mean Macro F1 = `0.8023`, Std = `0.0585`, Folds = `[0.8578, 0.8552, 0.7655, 0.827, 0.706]`. (Executed 5-fold StratifiedKFold on training split only (smallest training class has 9 samples).)
- **HistGradientBoosting Classifier:** 5-fold StratifiedKFold -> Mean Macro F1 = `0.9229`, Std = `0.0187`, Folds = `[0.9474, 0.8981, 0.9116, 0.9418, 0.9156]`. (Executed 5-fold StratifiedKFold on training split only (smallest training class has 9 samples).)

## 7. Per-Class Performance Highlight (Decision Tree Classifier)

| Diagnosis Class | Precision | Recall | F1 | Test Support |
|---|---|---|---|---|
| Healthy | 1.0 | 1.0 | 1.0 | 65 |
| Normocytic hypochromic anemia | 1.0 | 1.0 | 1.0 | 54 |
| Normocytic normochromic anemia | 1.0 | 1.0 | 1.0 | 51 |
| Iron deficiency anemia | 1.0 | 1.0 | 1.0 | 37 |
| Thrombocytopenia | 1.0 | 1.0 | 1.0 | 15 |
| Other microcytic anemia | 1.0 | 1.0 | 1.0 | 11 |
| Leukemia | 1.0 | 1.0 | 1.0 | 9 |
| Macrocytic anemia | 1.0 | 1.0 | 1.0 | 3 |
| Leukemia with thrombocytopenia | 1.0 | 1.0 | 1.0 | 2 |

## 8. Scientific Limitations & Scope
- **Class Imbalance & Minority Support:** Rare classes such as `Leukemia with thrombocytopenia` (11 deduplicated rows; 2 held-out test samples) yield noisy per-class estimates.
- **Duplicate Records:** 49 exact duplicate rows existed in the source CSV; removing them reduces optimism bias, though hidden near-duplicates or cohort artifacts may still exist.
- **No External Clinical Validation:** Labels reflect dataset annotations rather than adjudicated clinical ground truth. Models have not been calibrated or evaluated for real-world hospital generalization.
- **Future Stage 4 Work:** Calibration, predictive uncertainty estimation, selective prediction, and abstention policies will build directly on these saved `Pipeline` probability outputs.

## 9. Reproducibility
- Fixed random seed: `42`
- Run `python -m app.train` inside `ml-service/` (or `POST /train`) to regenerate all artifacts and JSON/Markdown reports deterministically.
