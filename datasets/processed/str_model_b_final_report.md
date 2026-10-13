# STR Model B — Genomic XGBoost Production Training Report

## 1. Executive Summary
STR (Streptomycin) Model B — Genomic XGBoost has been trained and evaluated strictly according to the approved multimodal pipeline methodology:
- **Objective**: `binary:logistic`
- **Evaluation Metric**: `logloss` (used for early stopping to guarantee uncompressed, calibrated probabilities)
- **Class Weighting (`scale_pos_weight`)**: `None` (Consistent with project design; empirical baseline calibration preserved)
- **Predictors**: Exactly 36 approved genomic predictor features
- **OOF Scheme**: 5-Fold `StratifiedGroupKFold` grouped by `patient_id` with fold-specific `StandardScaler` fitting
- **Primary Model**: Trained on 680 training conditions, early-stopped on 110 validation conditions
- **Single-pass Final Test Evaluation**: 180 untouched conditions

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Split Summary
- **Total Conditions**: 970
- **Total Unique Patients**: 969
- **Training Partition**: 680 conditions (679 unique patients)
- **Validation Partition**: 110 conditions (110 unique patients)
- **Test Partition**: 180 conditions (180 unique patients)
- **Class Distribution**: 604 Resistant (62.27%) / 366 Sensitive (37.73%)
- **Train Class Balance**: 430 Resistant / 250 Sensitive
- **Patient Overlap between Partitions**: ZERO (Verified)

---

## 3. Five-Fold Patient-Level OOF Methodology
- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Group Identifier**: `patient_id`
- **Stratification Target**: STR Binary Target (`target`)
- **Fold-Specific Scaling**: `StandardScaler` fitted strictly on fold-training data only. Held-out fold data transformed using fold scaler.
- **Early Stopping**: Inner patient-grouped validation split inside fold-train using `eval_metric="logloss"`. Outer holdout remained completely unseen until final prediction.
- **OOF Coverage**: Exactly 680 predictions (100% of train conditions), 0 duplicates, 0 missing, 0 patient/target mismatches.

### Fold Summaries
- **Fold 1**: Train = 543 rows, Holdout = 137 rows | Holdout ROC-AUC = **0.9556**
- **Fold 2**: Train = 544 rows, Holdout = 136 rows | Holdout ROC-AUC = **0.9501**
- **Fold 3**: Train = 545 rows, Holdout = 135 rows | Holdout ROC-AUC = **0.9298**
- **Fold 4**: Train = 544 rows, Holdout = 136 rows | Holdout ROC-AUC = **0.9004**
- **Fold 5**: Train = 544 rows, Holdout = 136 rows | Holdout ROC-AUC = **0.9637**

### Overall OOF Evaluation (N = 680)
- **ROC-AUC**: **0.9379**
- **PR-AUC**: **0.9568**
- **Accuracy (0.5 threshold)**: **0.9029**
- **Balanced Accuracy**: **0.8981**
- **Precision (0.5 threshold)**: **0.9292**
- **Sensitivity (Recall)**: **0.9163**
- **Specificity**: **0.8800**
- **F1-Score**: **0.9227**
- **Brier Score**: **0.0826**
- **Log Loss**: **0.2896**
- **Confusion Matrix (0.5)**: TN=220, FP=30, FN=36, TP=394
- **Probability Range**: [0.0163, 0.9904]

---

## 4. Primary Model Training & Performance
- **Primary Scaler**: Fitted strictly on all 680 training rows.
- **Hyperparameter Tuning on Global Validation Partition**:
  - `{'max_depth': 3, 'learning_rate': 0.03, 'n_estimators': 200, 'subsample': 0.8}` -> Val ROC-AUC: 0.9219
  - `{'max_depth': 4, 'learning_rate': 0.03, 'n_estimators': 200, 'subsample': 0.8}` -> Val ROC-AUC: 0.9326
  - `{'max_depth': 4, 'learning_rate': 0.05, 'n_estimators': 150, 'subsample': 0.7}` -> **Val ROC-AUC: 0.9336 (Selected)**
- **Primary Model Checkpoints**:
  - Model: [`str_xgboost_best.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_xgboost_best.json)
  - Scaler: [`str_xgboost_scaler.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_xgboost_scaler.joblib)

### Final Validation Metrics (N = 110)
- **ROC-AUC**: **0.9336**
- **PR-AUC**: **0.9548**
- **Accuracy (0.5 threshold)**: **0.8636**
- **Balanced Accuracy**: **0.8533**
- **Precision (0.5 threshold)**: **0.8841**
- **Sensitivity (Recall)**: **0.8971**
- **Specificity**: **0.8095**
- **F1-Score**: **0.8905**
- **Brier Score**: **0.0956**
- **Log Loss**: **0.3237**
- **Confusion Matrix (0.5)**: TN=34, FP=8, FN=7, TP=61
- **Probability Range**: [0.0270, 0.9837]

### Untouched Test Set Metrics (N = 180)
- **ROC-AUC**: **0.9341**
- **PR-AUC**: **0.9624**
- **Accuracy (0.5 threshold)**: **0.8889**
- **Balanced Accuracy**: **0.8853**
- **Precision (0.5 threshold)**: **0.9057**
- **Sensitivity (Recall)**: **0.9057**
- **Specificity**: **0.8649**
- **F1-Score**: **0.9057**
- **Brier Score**: **0.0848**
- **Log Loss**: **0.2919**
- **Confusion Matrix (0.5)**: TN=64, FP=10, FN=10, TP=96
- **Probability Range**: [0.0245, 0.9840]

---

## 5. Artifact Locations
- **OOF Predictions**: [`str_genomic_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_genomic_oof_preds.csv)
- **Primary Val Predictions**: [`str_genomic_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_genomic_primary_val_preds.csv)
- **Primary Test Predictions**: [`str_genomic_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_genomic_primary_test_preds.csv)
- **Primary Model Checkpoint**: [`str_xgboost_best.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_xgboost_best.json)
- **Primary Scaler Checkpoint**: [`str_xgboost_scaler.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_xgboost_scaler.joblib)
- **Fold Scalers & Models**: [`datasets/processed/model_results/str/checkpoints/`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/checkpoints/)
- **Training Report**: [`str_genomic_training_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_genomic_training_report.md)
- **Training Log**: [`str_genomic_training.log`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_genomic_training.log)

---

## 6. Protected Artifact Integrity Verification
- Verified 52 protected artifacts across RIF, INH, EMB, and STR Model A.
- **Hash Mismatches**: **0 / 52** (100% UNCHANGED).

---

## 7. Scope Boundaries & Next Steps
- STR Model B is **COMPLETED and FROZEN**.
- STR Model C (Late Fusion): **NOT STARTED**.
- PZA Pipeline: **NOT STARTED**.

**Awaiting user instructions before proceeding to STR Model C.**
