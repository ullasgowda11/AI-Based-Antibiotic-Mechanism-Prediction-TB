# EMB Model B — Genomic XGBoost Production Training Report

## Executive Summary
EMB (Ethambutol) Model B — Genomic XGBoost production training has been completed strictly following the approved methodology:
- **Objective**: `binary:logistic`
- **Evaluation Metric**: `logloss`
- **Genomic Predictors**: 36 approved genomic features
- **OOF Scheme**: 5-Fold `StratifiedGroupKFold` grouped by `patient_id` with fold-specific `StandardScaler` fitting.

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 1. Dataset & Partition Summary
- **Total EMB Conditions**: 2,172
- **Unique Patients**: 2,171
- **Train Partition**: 1,505 conditions
- **Validation Partition**: 224 conditions
- **Test Partition**: 443 conditions
- **Resistant Count (Target = 1)**: 769 (35.40%)
- **Sensitive Count (Target = 0)**: 1,403 (64.60%)
- **Feature Count**: 36 approved genomic predictor features
- **Patient Isolation across Global Partitions**: ZERO patient overlap (Verified)

---

## 2. Production OOF Generation & Patient Isolation Verification
- **Fold Construction**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `patient_id`
- **Patient Overlap Checks**:
  - Fold 1: 1,203 train rows, 302 holdout rows | Patient Overlap: **0**
  - Fold 2: 1,204 train rows, 301 holdout rows | Patient Overlap: **0**
  - Fold 3: 1,204 train rows, 301 holdout rows | Patient Overlap: **0**
  - Fold 4: 1,205 train rows, 300 holdout rows | Patient Overlap: **0**
  - Fold 5: 1,204 train rows, 301 holdout rows | Patient Overlap: **0**
- **Scaler Fit Scope**: `StandardScaler` fitted strictly on each fold's training rows only. Held-out fold transformed using that fold's scaler.
- **OOF Row Alignment**:
  - Exactly 1,505 OOF rows generated (100% of EMB training conditions)
  - 0 missing `condition_id`, 0 duplicate `condition_id`
  - Exact condition_id match with global train split
  - 0 target mismatches, 0 patient ID mismatches.

---

## 3. Performance Metrics Summary

| Metric | OOF Predictions (N=1,505) | Primary Validation (N=224) | Primary Test (N=443) |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | **0.9115** | **0.9001** | **0.9245** |
| **PR-AUC** | **0.8126** | **0.7469** | **0.7963** |
| **Accuracy (0.5)** | **0.8658** | **0.8348** | **0.8691** |
| **Balanced Accuracy** | **0.8701** | **0.8561** | **0.8851** |
| **Precision (0.5)** | **0.7801** | **0.6869** | **0.7288** |
| **Sensitivity (Recall)** | **0.8867** | **0.9189** | **0.9281** |
| **Specificity** | **0.8535** | **0.7933** | **0.8421** |
| **F1-Score** | **0.8300** | **0.7861** | **0.8165** |
| **Brier Score** | **0.1034** | **0.1165** | **0.0925** |
| **Log Loss** | **0.3393** | **0.3610** | **0.3050** |
| **Confusion Matrix (0.5)** | TN=810, FP=139, FN=63, TP=493 | TN=119, FP=31, FN=6, TP=68 | TN=256, FP=48, FN=10, TP=129 |
| **Probability Range** | [0.0384, 0.9934] | [0.0384, 0.9859] | [0.0384, 0.9904] |

---

## 4. Protected Artifact Verification Results
MD5 hashes of 22 protected files were recorded prior to execution and verified post-execution:
- [`genomic_features_emb.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/genomic_features_emb.csv): **MD5 UNCHANGED** (`ea32b405bb5a1c694442accebedaee7a`)
- [`splits_emb.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/splits_emb.csv): **MD5 UNCHANGED** (`becec96d4a4319b963f9c35041caba67`)
- [`emb_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_oof_preds.csv): **MD5 UNCHANGED** (`57dd01318dc1272194c2f0c3930580c7`)
- [`emb_cxr_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_primary_val_preds.csv): **MD5 UNCHANGED** (`a57ed46a507a3723548f484866513d67`)
- [`emb_cxr_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_primary_test_preds.csv): **MD5 UNCHANGED** (`81d419b81f9d145471c9df4e9503832d`)
- [`emb_cxr_training_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_training_report.md): **MD5 UNCHANGED** (`be3b23ea79d999d32eb630c9190aa484`)
- All 16 INH protected artifacts in [`model_results/inh/`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/inh/): **MD5 UNCHANGED**

**Hash Mismatches**: **0 / 22**

---

## 5. Saved Production Artifacts
- **EMB Genomic OOF Predictions**: [`emb_genomic_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_genomic_oof_preds.csv)
- **EMB Genomic Primary Val Predictions**: [`emb_genomic_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_genomic_primary_val_preds.csv)
- **EMB Genomic Primary Test Predictions**: [`emb_genomic_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_genomic_primary_test_preds.csv)
- **EMB Genomic Model Training Report**: [`emb_genomic_training_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_genomic_training_report.md)
- **EMB Primary Scaler Checkpoint**: [`emb_xgboost_scaler.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/emb/emb_xgboost_scaler.joblib)
- **EMB Primary Model Checkpoint**: [`emb_xgboost_best.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/emb/emb_xgboost_best.json)

---

## 6. Execution Control & Next Steps
EMB Model B production training is complete and fully verified.

- EMB Model C (Fusion) HAS NOT been started.
- STR and PZA HAVE NOT been started.

**Awaiting explicit user approval before proceeding to any next stage.**
