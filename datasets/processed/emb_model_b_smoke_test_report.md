# EMB Model B — Genomic XGBoost Smoke Test & Pre-Flight Report

## 1. Inspection & Workspace Audit
The workspace was thoroughly inspected before modifying or creating code:
- **EMB Genomic Dataset**: Verified [`genomic_features_emb.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/genomic_features_emb.csv)
- **EMB Split Definitions**: Verified [`splits_emb.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/splits_emb.csv)
- **EMB Model A (CXR) Artifacts**: Inspected [`emb_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_oof_preds.csv), [`emb_cxr_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_primary_val_preds.csv), and [`emb_cxr_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_primary_test_preds.csv)
- **Reference Code**: Reviewed corrected INH Model B implementation ([`train_inh_genomics.py`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/scratch/train_inh_genomics.py)) utilizing `eval_metric="logloss"`.

---

## 2. Dataset & Split Integrity
- **Total EMB Conditions**: 2,172
- **Unique Patients**: 2,171
- **Train Partition**: 1,505 conditions
- **Validation Partition**: 224 conditions
- **Test Partition**: 443 conditions
- **Target Distribution**: 769 Resistant (Target=1), 1,403 Sensitive (Target=0)
- **Predictor Features**: Exactly 36 approved genomic features
- **Leakage Audit**: 0 leakage columns in predictor feature set
- **Missing / Infinite Values**: 0 NaN, 0 Infinite values
- **Patient Isolation across Global Partitions**: Zero patient overlap between train, validation, and test splits (PASSED)

---

## 3. Five-Fold Patient-Level OOF & Scaler Verification
- **Methodology**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `patient_id`
- **Patient Isolation**:
  - Fold 1: 1,203 train rows, 302 holdout rows | Patient Overlap: 0
  - Fold 2: 1,204 train rows, 301 holdout rows | Patient Overlap: 0
  - Fold 3: 1,204 train rows, 301 holdout rows | Patient Overlap: 0
  - Fold 4: 1,205 train rows, 300 holdout rows | Patient Overlap: 0
  - Fold 5: 1,204 train rows, 301 holdout rows | Patient Overlap: 0
- **Scaler Fit Scope**: `StandardScaler` fitted strictly on each fold's training rows only. Held-out fold transformed using that fold's scaler.
- **OOF Row Alignment**:
  - Exactly 1,505 OOF prediction rows generated
  - Exactly 1,505 unique `condition_id`s (0 duplicates, 0 missing)
  - 100% exact match with global EMB train set condition IDs
  - Zero target mismatches and zero patient ID mismatches.

---

## 4. Smoke Test Results
- **Execution Script**: [`scratch/emb_genomic_smoke_test.py`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/scratch/emb_genomic_smoke_test.py)
- **Automated Check Results**: **29 / 29 CHECKS PASSED (0 FAILED)**
- **XGBoost Objective**: `binary:logistic`
- **Eval Metric**: `logloss`
- **Probability Output**:
  - OOF Smoke Test Probability Range: [0.3296, 0.4231]
  - Primary Validation Smoke Test Probability Range: [0.3371, 0.4174]
  - Primary Test Smoke Test Probability Range: [0.3371, 0.4174]
- **Artifact Checkpointing**: Scalers and XGBoost models saved and reloaded successfully.

---

## 5. Protected Artifact Verification
MD5 hashes of 22 protected files were recorded prior to execution and verified post-execution:
- [`genomic_features_emb.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/genomic_features_emb.csv): **MD5 UNCHANGED** (`ea32b405bb5a1c694442accebedaee7a`)
- [`splits_emb.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/splits_emb.csv): **MD5 UNCHANGED** (`becec96d4a4319b963f9c35041caba67`)
- [`emb_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_oof_preds.csv): **MD5 UNCHANGED** (`57dd01318dc1272194c2f0c3930580c7`)
- [`emb_cxr_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_primary_val_preds.csv): **MD5 UNCHANGED** (`a57ed46a507a3723548f484866513d67`)
- [`emb_cxr_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_primary_test_preds.csv): **MD5 UNCHANGED** (`81d419b81f9d145471c9df4e9503832d`)
- All 16 INH protected artifacts in [`model_results/inh/`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/inh/): **MD5 UNCHANGED**

> [!NOTE]
> Smoke-test output prediction files were saved separately as `*_SMOKE_TEST.csv` to ensure no production artifacts were overwritten.

---

## 6. Full Training Readiness & Next Steps
The complete production training script [`scratch/train_emb_genomics.py`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/scratch/train_emb_genomics.py) has been prepared and verified.

**Exact Next Step Required**:
Await explicit user approval to execute full EMB Model B (Genomic XGBoost) training (`python scratch/train_emb_genomics.py`).
