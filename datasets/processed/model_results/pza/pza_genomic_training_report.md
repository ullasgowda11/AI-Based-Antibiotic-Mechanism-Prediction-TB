# PZA Model B — Genomic XGBoost Model Training Report

## 1. Executive Summary
PZA (Pyrazinamide) Model B — Genomic XGBoost has been trained and evaluated strictly according to the approved multimodal pipeline methodology.
The model utilizes binary logistic classification (`objective="binary:logistic"`, `eval_metric="logloss"`) over 36 approved genomic features.

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Split Summary
- **Total Conditions**: 906
- **Unique Patients**: 906
- **Train Partition**: 644 conditions (644 unique patients)
- **Validation Partition**: 94 conditions (94 unique patients)
- **Test Partition**: 168 conditions (168 unique patients)
- **Resistant Count (Target = 1)**: 409 (45.14%)
- **Sensitive Count (Target = 0)**: 497 (54.86%)
- **Train Class Balance**: 287 Resistant / 357 Sensitive
- **Class Weighting (`scale_pos_weight`)**: `None` (Consistent with project design; empirical baseline calibration preserved)
- **Feature Count**: 36 approved genomic predictor features (including `mut_gene_pnca`)
- **Patient Overlap across Global Partitions**: ZERO (Verified)

---

## 3. Five-Fold Patient-Level OOF Methodology
- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Group Identifier**: `patient_id`
- **Stratification Target**: PZA Binary Target (`target`)
- **Fold-Specific Scaling**: `StandardScaler` fitted strictly on fold-training data only. Held-out fold data transformed using fold scaler.
- **Early Stopping**: Inner patient-grouped validation split inside fold-train using `eval_metric="logloss"`. Outer holdout remained completely unseen until final prediction.
- **OOF Coverage**: Exactly 644 predictions (100% of train conditions), 0 duplicates, 0 missing, 0 patient/target mismatches.

### Fold Summaries
- **Fold 1**: Train=515 rows, Holdout=129 rows | Holdout ROC-AUC = 0.9277
- **Fold 2**: Train=515 rows, Holdout=129 rows | Holdout ROC-AUC = 0.8797
- **Fold 3**: Train=515 rows, Holdout=129 rows | Holdout ROC-AUC = 0.8941
- **Fold 4**: Train=515 rows, Holdout=129 rows | Holdout ROC-AUC = 0.9201
- **Fold 5**: Train=516 rows, Holdout=128 rows | Holdout ROC-AUC = 0.8951

---

## 4. Model Evaluation Results

### Out-Of-Fold (OOF) Metrics (N = 644)
```
ROC-AUC:           0.9034
PR-AUC:            0.8261
Accuracy:          0.8758
Balanced Accuracy: 0.8750
Precision:         0.8557
Sensitivity:       0.8676
Specificity:       0.8824
F1:                0.8616
Brier Score:       0.1058
Log Loss:          0.3631
Confusion Matrix:  TN=315 FP=42 FN=38 TP=249

```
- **Probability Range**: [0.0278, 0.9499]

---

### Primary Validation Metrics (N = 94)
```
ROC-AUC:           0.9532
PR-AUC:            0.9407
Accuracy:          0.9149
Balanced Accuracy: 0.9132
Precision:         0.9286
Sensitivity:       0.8864
Specificity:       0.9400
F1:                0.9070
Brier Score:       0.0742
Log Loss:          0.2655
Confusion Matrix:  TN=47 FP=3 FN=5 TP=39

```
- **Probability Range**: [0.0200, 0.9293]

---

### Primary Test Metrics (Untouched, N = 168)
```
ROC-AUC:           0.9390
PR-AUC:            0.9263
Accuracy:          0.9226
Balanced Accuracy: 0.9209
Precision:         0.9333
Sensitivity:       0.8974
Specificity:       0.9444
F1:                0.9150
Brier Score:       0.0722
Log Loss:          0.2762
Confusion Matrix:  TN=85 FP=5 FN=8 TP=70

```
- **Probability Range**: [0.0192, 0.9340]

---

## 5. Protected Artifact Integrity
- Verified 197 protected artifacts across RIF, INH, EMB, STR, and PZA Model A.
- **Hash Mismatches**: 0 / 197 (100% UNCHANGED)

---

## 6. Model Hyperparameters & Selection
- **Objective**: `binary:logistic`
- **Eval Metric**: `logloss`
- **Selected Best Hyperparameters**: {'max_depth': 3, 'learning_rate': 0.03, 'n_estimators': 200, 'subsample': 0.8}
- **Validation ROC-AUC**: 0.9532
- **Primary Model Checkpoint**: `backend/models/pza/pza_xgboost_best.json`
- **Primary Scaler Checkpoint**: `backend/models/pza/pza_xgboost_scaler.joblib`

---

## 7. Artifact Locations
- **OOF Predictions**: [`pza_genomic_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_genomic_oof_preds.csv)
- **Primary Val Predictions**: [`pza_genomic_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_genomic_primary_val_preds.csv)
- **Primary Test Predictions**: [`pza_genomic_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_genomic_primary_test_preds.csv)
- **Primary Model Checkpoint**: [`pza_xgboost_best.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_xgboost_best.json)
- **Primary Scaler Checkpoint**: [`pza_xgboost_scaler.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_xgboost_scaler.joblib)
- **Training Log**: [`pza_genomic_training.log`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_genomic_training.log)

---

## 8. Limitations & Scope Notice
1. Genomic features are fixed to the 36 approved predictors.
2. The classification threshold of 0.5 is provisional; decision-threshold optimization will be performed during multimodal fusion (Model C).
3. Clinical validation is required prior to real-world diagnostic deployment.
