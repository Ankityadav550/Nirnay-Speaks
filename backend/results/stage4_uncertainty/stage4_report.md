# Nidaan Speaks — Stage 4: Uncertainty-Aware ML, Calibration & Selective Prediction Report

- **Generated (UTC):** 2026-11-29T12:04:53.218384+00:00
- **Dataset:** `diagnosed_cbc_data_v4.csv` (deduplicated: 1232 rows; 80/20 stratified split: 985 train / 247 test, seed=42)
- **Scope:** Experimental uncertainty & selective abstention evaluation. **Not clinically validated and not a medical diagnostic tool.**

## 1. Why Uncertainty Estimation Matters Here
- Stage 3.5 showed that a single-split 100% Decision Tree score occurs on only 2/10 splits and hides severe minority scarcity (`Leukemia with thrombocytopenia`: 2 test samples) plus out-of-range CSV anomalies (`HGB < 0`, `MCV < 0`). High accuracy does not guarantee safe or well-calibrated confidence.

## 2. Uncertainty & Probability Calibration Summary (Held-Out Test Set)

| Model | Uncal Acc | Uncal Brier | Uncal ECE | Uncal LogLoss | Sigmoid Brier | Sigmoid ECE | Isotonic Brier | Isotonic ECE | Mean Conf (Correct vs Wrong) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression | 0.753 | 0.4025 | 0.1537 | 1.1511 | 0.6434 | 0.2664 | 0.442 | 0.1756 | 0.6865 vs 0.5335 |
| Logistic Regression (Balanced) | 0.668 | 0.526 | 0.1424 | 1.4784 | 0.658 | 0.2331 | 0.462 | 0.1922 | 0.6433 vs 0.5496 |
| Decision Tree Classifier | 1.0 | 0.0 | 0.0 | 0.0 | 0.0053 | 0.0606 | 0.0016 | 0.0173 | 1.0 vs None |
| Random Forest Classifier | 0.9798 | 0.073 | 0.1123 | 0.1757 | 0.0477 | 0.0658 | 0.0362 | 0.0182 | 0.8738 vs 0.56 |
| Random Forest (Balanced) | 0.9838 | 0.081 | 0.1431 | 0.2032 | 0.0453 | 0.0841 | 0.0366 | 0.0233 | 0.8469 vs 0.4688 |
| Extra Trees Classifier | 0.8947 | 0.2118 | 0.1491 | 0.4361 | 0.1753 | 0.078 | 0.172 | 0.0364 | 0.7752 vs 0.4948 |
| HistGradientBoosting Classifier | 0.9757 | 0.0442 | 0.0227 | 0.1105 | 0.049 | 0.0719 | 0.0492 | 0.0187 | 0.9964 vs 0.9228 |

## 3. Calibration Methodology & Findings
- **Strategy:** 5-fold Stratified CV Sigmoid (Platt) & Isotonic calibration fitted strictly on X_train (n=985). Never fitted on X_test.
- **Observation:** On uncalibrated models, `Random Forest` and `Extra Trees` exhibit under-confident vote proportions (moderate ECE), while `Decision Tree` emits near-0/1 probabilities. Sigmoid/Isotonic 5-fold calibration fitted on `X_train` improves probabilistic sharpness for ensemble models, though rare classes (`Macrocytic anemia` n=9 train/3 test, `Leukemia with thrombocytopenia` n=9 train/2 test) have too few fold samples for reliable per-class isotonic curve estimation.

## 4. Threshold Selection Methodology (Zero Test Leakage)
- Thresholds were derived strictly from 5-fold Stratified Out-Of-Fold (OOF) predictions on the training set (n=985) and leave-one-out training 1-NN distances. X_test was never inspected during threshold selection.
- **Experimental Thresholds (from Random Forest Balanced OOF):** `min_confidence=0.7`, `max_normalized_entropy=0.62`, `min_margin=0.45`, `max_ood_distance=1.779`.

## 5. Selective Prediction & Abstention Comparison (Primary Reference: Random Forest Balanced)

| Experiment Policy | Coverage | Accepted / Total | Classes Accepted | Selective Accuracy | Selective Risk (Error) | Selective Macro F1 |
|---|---:|---|---:|---:|---:|---:|
| A. No Abstention Baseline | 1.0 | 247 / 247 | 9 / 9 | 0.9838 | 0.0162 | 0.9522 |
| B. Max-Probability Threshold | 0.7895 | 195 / 247 | 9 / 9 | 1.0 | 0.0 | 1.0 |
| C. Entropy Threshold | 0.9676 | 239 / 247 | 9 / 9 | 0.9833 | 0.0167 | 0.9508 |
| D. Prediction-Margin Threshold | 0.8462 | 209 / 247 | 9 / 9 | 1.0 | 0.0 | 1.0 |
| E. OOD + Input Plausibility Rejection | 0.9474 | 234 / 247 | 9 / 9 | 0.9872 | 0.0128 | 0.9528 |
| F. Combined Uncertainty + Quality Policy | 0.7692 | 190 / 247 | 9 / 9 | 1.0 | 0.0 | 1.0 |
| G1. Sigmoid-Calibrated + Combined Policy | 0.8907 | 220 / 247 | 9 / 9 | 0.9909 | 0.0091 | 0.9527 |
| G2. Isotonic-Calibrated + Combined Policy | 0.9028 | 223 / 247 | 9 / 9 | 0.9865 | 0.0135 | 0.9341 |

## 6. Input Quality & Out-of-Distribution (OOD) Findings
- **Plausibility Audit (Test Set):** 5 of 247 test samples violate experimental data-quality bounds ({'RBC': 1, 'HGB': 1, 'HCT': 1, 'MCH': 3, 'MCHC': 2, 'PCT': 1}).
- **Primary OOD Detector (Standardized 1-NN, fitted on `X_train`):** Training 95th percentile LOO distance = `1.779`. Test samples flagged OOD = `13` (`5.26%`).
- **Comparison with Mahalanobis & Isolation Forest:** 1-NN distance detects local sparsity/novelty even in multimodal CBC clusters and is less distorted by global covariance skew from CSV outliers (such as HCT=3715 or NEUTp=5317 in training data) than Mahalanobis distance. With n=985 training rows across 9 classes, rare-class regions naturally exhibit larger 1-NN distances.

## 7. Scientific Limitations & Experimental Scope
- **Experimental ML Uncertainty != Clinical Certainty:** Reported probabilities, ECE, entropy, and margins measure model behavior on a static research CSV (`diagnosed_cbc_data_v4.csv`), NOT clinical diagnostic certainty for real patients.
- **Minority Coverage Collapse:** Under uncalibrated `min_confidence=0.70`, rare classes (`Macrocytic anemia`: 1/3 accepted = 33.3%; `Leukemia with thrombocytopenia`: 1/2 accepted = 50.0%) are disproportionately abstained; Sigmoid calibration raises overall combined coverage from 0.7692 to 0.8907.
- **Small Dataset & Calibration Variance:** `Leukemia with thrombocytopenia` (n=9 train / n=2 test) and `Macrocytic anemia` (n=13 train / n=3 test) remain too small for stable per-class reliability curves.
- **Dataset Provenance:** Upstream clinical provenance is undocumented; experimental plausibility bounds are data-quality checks, not clinical diagnostic intervals.
- **Next Stage:** Future stages will connect OCR extraction and abstention-gated lab interpretations to verified medical knowledge retrieval (RAG).
