# EMB Model B — Genomic XGBoost Model Training Report

## 1. Executive Summary
EMB (Ethambutol) Model B — Genomic XGBoost has been trained and evaluated strictly according to the approved project methodology.
The model utilizes binary logistic classification (`eval_metric="logloss"`) over 36 approved genomic features.

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic system.

---

## 2. Dataset & Split Summary
- **Total Conditions**: 2172
- **Unique Patients**: 2171
- **Train Partition**: 1505 conditions
- **Validation Partition**: 224 conditions
- **Test Partition**: 443 conditions
- **Resistant Count (Target = 1)**: 769 (35.41%)
- **Sensitive Count (Target = 0)**: 1403 (64.59%)
- **Feature Count**: 36 approved genomic predictor features
- **Patient Overlap across Global Partitions**: ZERO (Verified)


---

## 3. Five-Fold Patient-Level OOF Methodology
- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Group Identifier**: `patient_id`
- **Stratification Target**: EMB Binary Target (`target`)
- **Fold-Specific Scaling**: `StandardScaler` fitted strictly on fold-training data only. Held-out fold data transformed using fold scaler.
- **Early Stopping**: Inner patient-grouped validation split inside fold-train using `eval_metric="logloss"`. Outer holdout remained completely unseen until final prediction.
- **OOF Coverage**: Exactly 1,505 predictions (100% of train conditions), 0 duplicates, 0 missing, 0 patient/target mismatches.

---

## 4. Model Evaluation Results

### Out-Of-Fold (OOF) Metrics (N = 1,505)
```
ROC-AUC:           0.9115
PR-AUC:            0.8126
Accuracy:          0.8658
Balanced Accuracy: 0.8701
Precision:         0.7801
Sensitivity:       0.8867
Specificity:       0.8535
F1:                0.8300
Brier Score:       0.1034
Log Loss:          0.3393
Confusion Matrix:  TN=810 FP=139 FN=63 TP=493

```
- **Probability Range**: [0.0180, 0.9280]

---

### Primary Validation Metrics (N = 224)
```
ROC-AUC:           0.9001
PR-AUC:            0.7469
Accuracy:          0.8348
Balanced Accuracy: 0.8561
Precision:         0.6869
Sensitivity:       0.9189
Specificity:       0.7933
F1:                0.7861
Brier Score:       0.1165
Log Loss:          0.3610
Confusion Matrix:  TN=119 FP=31 FN=6 TP=68

```
- **Probability Range**: [0.0342, 0.8825]

---

### Primary Test Metrics (N = 443)
```
ROC-AUC:           0.9245
PR-AUC:            0.7963
Accuracy:          0.8691
Balanced Accuracy: 0.8851
Precision:         0.7288
Sensitivity:       0.9281
Specificity:       0.8421
F1:                0.8165
Brier Score:       0.0925
Log Loss:          0.3050
Confusion Matrix:  TN=256 FP=48 FN=10 TP=129

```
- **Probability Range**: [0.0342, 0.8853]

---

## 5. Protected Artifact Integrity
- **EMB Genomic Dataset (`genomic_features_emb.csv`)**: UNCHANGED
- **EMB Split File (`splits_emb.csv`)**: UNCHANGED
- **EMB CXR Model A OOF Predictions (`emb_cxr_oof_preds.csv`)**: UNCHANGED
- **EMB CXR Model A Validation Predictions**: UNCHANGED
- **EMB CXR Model A Test Predictions**: UNCHANGED
- **INH Final Artifacts**: UNCHANGED (All hashes verified)
- **Hash Mismatches**: 0 / 22

---

## 6. Model Hyperparameters & Selection
- **Objective**: `binary:logistic`
- **Eval Metric**: `logloss`
- **Best Hyperparameters**: {'max_depth': 3, 'learning_rate': 0.03, 'n_estimators': 200, 'subsample': 0.8}
- **Primary Model Checkpoint**: `backend/models/emb/emb_xgboost_best.json`
- **Primary Scaler Checkpoint**: `backend/models/emb/emb_xgboost_scaler.joblib`

---

## 7. Limitations
1. Genomic features are fixed to the 36 approved predictors.
2. Threshold of 0.5 is provisional; decision-threshold optimization should be performed during multimodal fusion (Model C).
3. Clinical validation is required prior to real-world diagnostic deployment.
