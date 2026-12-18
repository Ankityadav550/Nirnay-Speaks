# Nidaan Speaks — Stage 3.5 Model Performance Validation & Data Leakage Audit

- **Generated (UTC):** 2026-11-29T11:13:41.551157+00:00
- **Dataset:** `diagnosed_cbc_data_v4.csv` (read-only audit; original CSV and Stage 3 artifacts preserved untouched)
- **Dataset Provenance:** Unknown locally (bundled CSV without upstream metadata/paper in repository).

## 1. Scientific Taxonomy of Findings
- **Confirmed Code/Split Data Leakage:** **None.** Target (`Diagnosis`) is excluded from features, imputers/scalers fit inside `Pipeline` strictly on `X_train`, and all 49 exact duplicates are removed prior to splitting.
- **Confirmed Dataset Quality / Range Anomalies:** Present in source CSV (e.g., negative `HGB` and `MCV`, `HCT`/`NEUTp` > 100%, and low-cardinality high-decimal clusters).
- **Dataset-Specific Separability vs. Possible Rule-Based Label Construction:** No pipeline/split/target-column leakage was found in Stage 3 code. However, label separability is unusually clean for a small 14-feature medical dataset: a depth-5 tree nearly/completely partitions the classes via MCV, HGB, MCHC, PLT, and WBC thresholds, consistent with hematological rule-based diagnosis labeling or curated/post-processed dataset construction, alongside out-of-range physiological anomalies.

## 2. Duplicate & Near-Duplicate Investigation
- **Original rows:** 1281 (`49` exact duplicate rows, `0` conflicting labels).
- **Un-deduplicated split hazard:** Splitting the raw CSV without deduplication places **22** exact test rows (`8.56%`) verbatim in `X_train`.
- **Deduplicated split:** 1232 rows (`0` exact test-in-train overlap).
- **Near-duplicates:** 440 pairs within Euclidean distance `0.25` (standardized space); 81 test samples within `0.25` of a training sample.

## 3. Feature Predictability & Single-Feature Leakage Check
- No individual feature alone predicts the 9 Diagnosis classes (highest single-feature 5-fold CV Macro F1 is MCV at 0.4816). Instead, high tree accuracy emerges from multi-feature axis-aligned thresholds combining MCV, HGB, MCHC, PLT, and WBC.

| Feature | RF Importance | Mutual Info | Single-Feature 5-Fold CV Macro F1 |
|---|---:|---:|---:|
| HGB | 0.1852 | 0.803 | 0.3083 |
| MCV | 0.1533 | 0.8851 | 0.4816 |
| MCHC | 0.1462 | 0.5873 | 0.2423 |
| MCH | 0.1379 | 0.8183 | 0.3952 |
| PLT | 0.1036 | 0.6022 | 0.3152 |
| RBC | 0.0817 | 0.6063 | 0.358 |
| WBC | 0.0611 | 0.436 | 0.3101 |
| HCT | 0.0398 | 0.4079 | 0.2187 |

## 4. Repeated Stratified Holdout Validation (10 Random Splits)

| Model | Accuracy (Mean ± SD) | Balanced Acc (Mean ± SD) | Macro F1 (Mean ± SD) | Macro F1 [Min, Max] | 100% Splits |
|---|---|---|---|---|---|
| Logistic Regression | 0.7789 ± 0.0334 | 0.5835 ± 0.0579 | 0.5927 ± 0.0589 | [0.5164, 0.7044] | 0/10 |
| Decision Tree Classifier | 0.9915 ± 0.0066 | 0.9721 ± 0.0283 | 0.9748 ± 0.0264 | [0.9172, 1.0] | 2/10 |
| Random Forest Classifier | 0.9802 ± 0.0088 | 0.8993 ± 0.0727 | 0.898 ± 0.0669 | [0.7468, 0.9933] | 0/10 |
| Extra Trees Classifier | 0.8919 ± 0.0119 | 0.7713 ± 0.0631 | 0.7991 ± 0.0479 | [0.7165, 0.8815] | 0/10 |
| HistGradientBoosting Classifier | 0.9778 ± 0.0055 | 0.9125 ± 0.0458 | 0.9143 ± 0.0352 | [0.8462, 0.9638] | 0/10 |

## 5. Controlled Feature Ablation (Random Forest & Decision Tree Macro F1)

| Ablation Regime | Remaining Features | Decision Tree Macro F1 | Random Forest Macro F1 | HistGradientBoosting Macro F1 | Logistic Regression Macro F1 |
|---|---:|---:|---:|---:|---:|
| All 14 Features | 14 | 1.0 | 0.9201 | 0.8881 | 0.5175 |
| Remove Top 1 (HGB) | 13 | 0.8572 | 0.7817 | 0.8235 | 0.441 |
| Remove Top 2 (HGB, MCV) | 12 | 0.7845 | 0.7444 | 0.8027 | 0.3516 |
| Remove Top 3 (HGB, MCV, MCHC) | 11 | 0.6459 | 0.7591 | 0.7518 | 0.2859 |

## 6. Decision Tree Complexity Investigation
- At max_depth=3, test accuracy drops to 0.9474 (Macro F1 = 0.8338). At max_depth=5, the tree already matches the unrestricted tree (depth=5, nodes=35, leaves=18, test accuracy=1.0, CV Macro F1=0.9672). Thus, the dataset's 9 classes are cleanly partitioned by a compact depth-5 rule structure rather than a deep memorized tree.

| Regime | Depth | Nodes | Leaves | Train Acc | Test Acc | Macro F1 | 5-Fold CV Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Max Depth 3 | 3 | 15 | 8 | 0.9645 | 0.9474 | 0.8338 | 0.8406 |
| Max Depth 5 | 5 | 35 | 18 | 1.0 | 1.0 | 1.0 | 0.9672 |
| Max Depth 10 | 5 | 35 | 18 | 1.0 | 1.0 | 1.0 | 0.9672 |
| Unrestricted (None) | 5 | 35 | 18 | 1.0 | 1.0 | 1.0 | 0.9672 |
| Cost-Complexity Pruned (alpha=0.00102) | 5 | 33 | 17 | 0.999 | 1.0 | 1.0 | 0.9672 |

## 7. Class Imbalance & Balanced Weighting (Training-Only)

| Model | Unweighted Macro F1 | Balanced Weight Macro F1 | Delta | Unweighted Bal Acc | Balanced Weight Bal Acc |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5175 | 0.5544 | 0.0369 | 0.5328 | 0.6418 |
| Decision Tree Classifier | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| Random Forest Classifier | 0.9201 | 0.9522 | 0.0321 | 0.8911 | 0.949 |
| Extra Trees Classifier | 0.7914 | 0.8112 | 0.0198 | 0.7541 | 0.793 |

## 8. Is the Stage 3 100% Decision Tree Score Trustworthy?
- **Methodologically valid on this split, but NOT clinically generalizable:** Across 10 independent stratified splits, Decision Tree achieves high mean accuracy/F1 with variance on rare classes rather than 100% on every split. The single-split 100% score reflects a low-complexity depth-5 threshold partition of this specific curated dataset (`diagnosed_cbc_data_v4.csv`), which also contains out-of-range physiological anomalies (`HGB < 0`, `MCV < 0`) and severe minority scarcity (`Leukemia with thrombocytopenia`: 11 total rows, 2 test rows).
- **Stage 4 Implication:** High accuracy on clean threshold boundaries can hide severe overconfidence on out-of-distribution inputs or rare classes. Stage 4 must evaluate calibration (ECE, Brier score), entropy/margin uncertainty, and selective abstention.
