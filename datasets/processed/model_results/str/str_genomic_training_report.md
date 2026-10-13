# STR Model B — Genomic XGBoost Model Training Report

## 1. Executive Summary
STR (Streptomycin) Model B — Genomic XGBoost has been trained and evaluated strictly according to the approved multimodal pipeline methodology.
The model utilizes binary logistic classification (`objective="binary:logistic"`, `eval_metric="logloss"`) over 36 approved genomic features.

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Split Summary
- **Total Conditions**: 970
- **Unique Patients**: 969
- **Train Partition**: 680 conditions (679 unique patients)
- **Validation Partition**: 110 conditions (110 unique patients)
- **Test Partition**: 180 conditions (180 unique patients)
- **Resistant Count (Target = 1)**: 604 (62.27%)
- **Sensitive Count (Target = 0)**: 366 (37.73%)
- **Train Class Balance**: 425 Resistant / 255 Sensitive
- **Class Weighting (`scale_pos_weight`)**: `None` (Consistent with project design; empirical baseline calibration preserved)
- **Feature Count**: 36 approved genomic predictor features
- **Patient Overlap across Global Partitions**: ZERO (Verified)

---

## 3. Five-Fold Patient-Level OOF Methodology
- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Group Identifier**: `patient_id`
- **Stratification Target**: STR Binary Target (`target`)
- **Fold-Specific Scaling**: `StandardScaler` fitted strictly on fold-training data only. Held-out fold data transformed using fold scaler.
- **Early Stopping**: Inner patient-grouped validation split inside fold-train using `eval_metric="logloss"`. Outer holdout remained completely unseen until final prediction.
- **OOF Coverage**: Exactly 680 predictions (100% of train conditions), 0 duplicates, 0 missing, 0 patient/target mismatches.

### Fold Summaries
- **Fold 1**: Train=543 rows, Holdout=137 rows | Holdout ROC-AUC = 0.9556
- **Fold 2**: Train=544 rows, Holdout=136 rows | Holdout ROC-AUC = 0.9501
- **Fold 3**: Train=545 rows, Holdout=135 rows | Holdout ROC-AUC = 0.9298
- **Fold 4**: Train=544 rows, Holdout=136 rows | Holdout ROC-AUC = 0.9004
- **Fold 5**: Train=544 rows, Holdout=136 rows | Holdout ROC-AUC = 0.9637

---

## 4. Model Evaluation Results

### Out-Of-Fold (OOF) Metrics (N = 680)
```
ROC-AUC:           0.9379
PR-AUC:            0.9568
Accuracy:          0.9029
Balanced Accuracy: 0.8981
Precision:         0.9292
Sensitivity:       0.9163
Specificity:       0.8800
F1:                0.9227
Brier Score:       0.0826
Log Loss:          0.2896
Confusion Matrix:  TN=220 FP=30 FN=36 TP=394

```
- **Probability Range**: [0.0456, 0.9933]

---

### Primary Validation Metrics (N = 110)
```
ROC-AUC:           0.9336
PR-AUC:            0.9548
Accuracy:          0.8636
Balanced Accuracy: 0.8533
Precision:         0.8841
Sensitivity:       0.8971
Specificity:       0.8095
F1:                0.8905
Brier Score:       0.0956
Log Loss:          0.3237
Confusion Matrix:  TN=34 FP=8 FN=7 TP=61

```
- **Probability Range**: [0.0930, 0.9825]

---

### Primary Test Metrics (Untouched, N = 180)
```
ROC-AUC:           0.9341
PR-AUC:            0.9624
Accuracy:          0.8889
Balanced Accuracy: 0.8853
Precision:         0.9057
Sensitivity:       0.9057
Specificity:       0.8649
F1:                0.9057
Brier Score:       0.0848
Log Loss:          0.2919
Confusion Matrix:  TN=64 FP=10 FN=10 TP=96

```
- **Probability Range**: [0.0927, 0.9828]

---

## 5. Protected Artifact Integrity
- Verified 52 protected artifacts across RIF, INH, EMB, and STR Model A.
- **Hash Mismatches**: 0 / 52 (100% UNCHANGED)

---

## 6. Model Hyperparameters & Selection
- **Objective**: `binary:logistic`
- **Eval Metric**: `logloss`
- **Selected Best Hyperparameters**: {'max_depth': 4, 'learning_rate': 0.05, 'n_estimators': 150, 'subsample': 0.7}
- **Validation ROC-AUC**: 0.9336
- **Primary Model Checkpoint**: `backend/models/str/str_xgboost_best.json`
- **Primary Scaler Checkpoint**: `backend/models/str/str_xgboost_scaler.joblib`

---

## 7. Limitations & Scope Notice
1. Genomic features are fixed to the 36 approved predictors.
2. The classification threshold of 0.5 is provisional; decision-threshold optimization will be performed during multimodal fusion (Model C).
3. Clinical validation is required prior to real-world diagnostic deployment.
