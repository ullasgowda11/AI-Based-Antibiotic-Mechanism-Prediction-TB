# GLOBAL MULTI-ANTIBIOTIC READ-ONLY AUDIT REPORT

**Date & Time**: 2026-09-30 (Local)  
**Audit Scope**: Complete 5-Antibiotic Portfolio (**RIF, INH, EMB, STR, PZA**) across **Models A, B, and C**  
**Audit Protocol**: Strict Read-Only Inventory, Structural Alignment, Partition Isolation, and Cryptographic Hash Verification  
**Audit Result**: **281 / 281 Automated Checks Passed (100% Success, 0 Failures, 0 Mismatches)**

---

## A. Five-Antibiotic Completion Matrix

| Antibiotic Target | Model A (CXR ResNet-18) | Model B (Genomic XGBoost) | Model C (Multimodal Late Fusion) | Overall Status |
| :--- | :---: | :---: | :---: | :---: |
| **RIF** (Rifampicin) | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **100% COMPLETE** |
| **INH** (Isoniazid) | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **100% COMPLETE** |
| **EMB** (Ethambutol) | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **100% COMPLETE** |
| **STR** (Streptomycin) | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **100% COMPLETE** |
| **PZA** (Pyrazinamide) | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **COMPLETE (FROZEN)** | **100% COMPLETE** |

---

## B. Dataset & Partition Verification Table

Every antibiotic pipeline operates strictly on its own patient-level grouped partition, with **zero patient overlap** across Train, Validation, and Test subsets.

| Antibiotic | DST Target Field | Total Conditions | Unique Patients | Train Split (Conditions) | Validation Split (Conditions) | Test Split (Conditions) | Patient Overlap Across Splits | Target Domain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RIF** | `dst_pheno_rifampicin` | **2,284** | **2,284** | 1,598 | 229 | 457 | **0 (ZERO)** | Binary {0, 1} / {S, R} |
| **INH** | `dst_pheno_isoniazid` | **2,251** | **2,250** | 1,572 | 227 | 452 | **0 (ZERO)** | Binary {0, 1} / {S, R} |
| **EMB** | `dst_pheno_ethambutol` | **2,172** | **2,171** | 1,505 | 224 | 443 | **0 (ZERO)** | Binary {0, 1} / {S, R} |
| **STR** | `dst_pheno_streptomycin` | **970** | **969** | 680 | 110 | 180 | **0 (ZERO)** | Binary {0, 1} / {S, R} |
| **PZA** | `dst_pheno_pyrazinamide` | **906** | **906** | 644 | 94 | 168 | **0 (ZERO)** | Binary {0, 1} / {S, R} |

---

## C. Artifact Inventory & Integrity Audit

For all 5 antibiotics, every required artifact has been verified on disk for existence, exact row count, unique IDs, absence of nulls/NaNs, valid probability bounds in $[0, 1]$, and exact cross-modality condition alignment.

### 1. RIF (Rifampicin)
- **Model A (CXR ResNet-18)**:
  - Predictions: [`exp01_cxr_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_predictions/exp01_cxr_preds.csv) (2,284 rows: 1,598 train, 229 val, 457 test)
  - Primary Checkpoint: [`exp01_resnet18_best.pt`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/checkpoints/exp01_resnet18_best.pt) (44.8 MB)
  - Evaluation Report: [`final_model_evaluation_report.txt`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/final_model_evaluation_report.txt)
- **Model B (Genomics XGBoost)**:
  - Predictions: [`exp02a_genomics_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_predictions/exp02a_genomics_preds.csv) (2,284 rows: 1,598 train, 229 val, 457 test)
  - Primary Model: [`exp02a_xgboost_best.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/checkpoints/exp02a_xgboost_best.json) (154.9 KB)
  - Primary Scaler: [`exp02a_scaler.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/checkpoints/exp02a_scaler.joblib) (975 B)
- **Model C (Multimodal Late Fusion)**:
  - Predictions: [`exp03a_late_fusion_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_predictions/exp03a_late_fusion_preds.csv) (2,284 rows: 1,598 train, 229 val, 457 test)
  - Model: [`exp03a_late_fusion_meta.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/checkpoints/exp03a_late_fusion_meta.joblib) (847 B)
  - Consolidated Benchmark: [`final_model_comparison.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/results/final_model_comparison.csv)

### 2. INH (Isoniazid)
- **Model A (CXR ResNet-18)**:
  - OOF Predictions: [`inh_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/inh/inh_cxr_oof_preds.csv) (1,572 rows)
  - Val / Test Predictions: `inh_cxr_primary_val_preds.csv` (227 rows), `inh_cxr_primary_test_preds.csv` (452 rows)
  - Checkpoints: `primary_best.pt` (44.8 MB), `fold_1_best.pt` through `fold_5_best.pt`
  - Training Report: `INH_FINAL_COMPLETION_REPORT.md`
- **Model B (Genomics XGBoost)**:
  - OOF Predictions: [`inh_genomic_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/inh/inh_genomic_oof_preds.csv) (1,572 rows)
  - Val / Test Predictions: `inh_genomic_primary_val_preds.csv` (227 rows), `inh_genomic_primary_test_preds.csv` (452 rows)
  - Primary Model: [`inh_xgboost_best.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/inh/inh_xgboost_best.json) (219.5 KB)
  - Primary Scaler: [`inh_xgboost_scaler.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/inh/inh_xgboost_scaler.joblib) (2.3 KB)
  - Fold Checkpoints: `genomic_xgb_fold_{1-5}.json`, `genomic_scaler_fold_{1-5}.joblib`
  - Training Report: `inh_genomic_training_report.txt`
- **Model C (Multimodal Late Fusion)**:
  - OOF Predictions: [`inh_fusion_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/inh/inh_fusion_oof_preds.csv) (1,572 rows)
  - Val / Test Predictions: `inh_fusion_val_preds.csv` (227 rows), `inh_fusion_test_preds.csv` (452 rows)
  - Model: [`inh_fusion_logistic_regression.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/inh/inh_fusion_logistic_regression.json)
  - Training Report: `inh_fusion_training_report.md`

### 3. EMB (Ethambutol)
- **Model A (CXR ResNet-18)**:
  - OOF Predictions: [`emb_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_cxr_oof_preds.csv) (1,505 rows)
  - Val / Test Predictions: `emb_cxr_primary_val_preds.csv` (224 rows), `emb_cxr_primary_test_preds.csv` (443 rows)
  - Checkpoints: `primary_best.pt` (44.8 MB), `fold_1_best.pt` through `fold_5_best.pt`
  - Training Report: `emb_cxr_training_report.md`
- **Model B (Genomics XGBoost)**:
  - OOF Predictions: [`emb_genomic_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_genomic_oof_preds.csv) (1,505 rows)
  - Val / Test Predictions: `emb_genomic_primary_val_preds.csv` (224 rows), `emb_genomic_primary_test_preds.csv` (443 rows)
  - Primary Model: [`emb_xgboost_best.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/emb/emb_xgboost_best.json) (146.0 KB)
  - Primary Scaler: [`emb_xgboost_scaler.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/emb/emb_xgboost_scaler.joblib) (2.3 KB)
  - Fold Checkpoints: `emb_genomic_xgb_fold_{1-5}.json`, `emb_genomic_scaler_fold_{1-5}.joblib`
  - Training Report: `emb_model_b_final_report.md`
- **Model C (Multimodal Late Fusion)**:
  - OOF Predictions: [`emb_fusion_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_fusion_oof_preds.csv) (1,505 rows)
  - Val / Test Predictions: `emb_fusion_primary_val_preds.csv` (224 rows), `emb_fusion_test_preds.csv` (443 rows)
  - Model: [`emb_fusion_logistic_regression.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/emb/emb_fusion_logistic_regression.joblib) (295 B) & `.json` (389 B)
  - Training Report: `emb_model_c_fusion_report.md`

### 4. STR (Streptomycin)
- **Model A (CXR ResNet-18)**:
  - OOF Predictions: [`str_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_cxr_oof_preds.csv) (680 rows)
  - Val / Test Predictions: `str_cxr_primary_val_preds.csv` (110 rows), `str_cxr_primary_test_preds.csv` (180 rows)
  - Checkpoints: [`str_resnet18_best.pt`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_resnet18_best.pt) (44.8 MB), `fold_1_best.pt` through `fold_5_best.pt`
  - Training Report: [`str_model_a_final_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/str_model_a_final_report.md)
- **Model B (Genomics XGBoost)**:
  - OOF Predictions: [`str_genomic_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_genomic_oof_preds.csv) (680 rows)
  - Val / Test Predictions: `str_genomic_primary_val_preds.csv` (110 rows), `str_genomic_primary_test_preds.csv` (180 rows)
  - Primary Model: [`str_xgboost_best.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_xgboost_best.json) (127.6 KB)
  - Primary Scaler: [`str_xgboost_scaler.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_xgboost_scaler.joblib) (2.3 KB)
  - Fold Checkpoints: `str_genomic_xgb_fold_{1-5}.json`, `str_genomic_scaler_fold_{1-5}.joblib`
  - Training Report: [`str_model_b_final_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/str_model_b_final_report.md)
- **Model C (Multimodal Late Fusion)**:
  - OOF Predictions: [`str_fusion_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_fusion_oof_preds.csv) (680 rows)
  - Val / Test Predictions: `str_fusion_primary_val_preds.csv` (110 rows), `str_fusion_test_preds.csv` (180 rows)
  - Model: [`str_fusion_logistic_regression.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_fusion_logistic_regression.joblib) (879 B) & `.json` (357 B)
  - Training Report: [`str_model_c_fusion_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/str_model_c_fusion_report.md)

### 5. PZA (Pyrazinamide)
- **Model A (CXR ResNet-18)**:
  - OOF Predictions: [`pza_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_cxr_oof_preds.csv) (644 rows)
  - Val / Test Predictions: [`pza_cxr_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_cxr_primary_val_preds.csv) (94 rows), [`pza_cxr_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_cxr_primary_test_preds.csv) (168 rows)
  - Checkpoints: [`pza_resnet18_best.pt`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_resnet18_best.pt) (44.8 MB), `fold_1_best.pt` through `fold_5_best.pt`
  - Training Report: [`pza_model_a_final_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/pza_model_a_final_report.md)
- **Model B (Genomics XGBoost)**:
  - OOF Predictions: [`pza_genomic_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_genomic_oof_preds.csv) (644 rows)
  - Val / Test Predictions: [`pza_genomic_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_genomic_primary_val_preds.csv) (94 rows), [`pza_genomic_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_genomic_primary_test_preds.csv) (168 rows)
  - Primary Model: [`pza_xgboost_best.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_xgboost_best.json) (197.9 KB)
  - Primary Scaler: [`pza_xgboost_scaler.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_xgboost_scaler.joblib) (2.3 KB)
  - Fold Checkpoints: `pza_genomic_xgb_fold_{1-5}.json`, `pza_genomic_scaler_fold_{1-5}.joblib`
  - Training Report: [`pza_model_b_final_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/pza_model_b_final_report.md)
- **Model C (Multimodal Late Fusion)**:
  - OOF Predictions: [`pza_fusion_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_oof_preds.csv) (644 rows)
  - Val / Test Predictions: [`pza_fusion_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_primary_val_preds.csv) (94 rows), [`pza_fusion_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_test_preds.csv) (168 rows)
  - Model: [`pza_fusion_logistic_regression.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_fusion_logistic_regression.joblib) (879 B) & `.json` (356 B)
  - Training Report: [`pza_model_c_fusion_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/pza_model_c_fusion_report.md)

---

## D. Cryptographic Hash Integrity Audit

Pre- and post-audit MD5 hashes were verified for all **228 protected project artifacts**:

| Module | File Count Audited | Cryptographic Hash Status | Integrity Status |
| :--- | :---: | :---: | :---: |
| **RIF** (Source, Models, Benchmarks) | 9 | 100% Match | **UNCHANGED** |
| **INH** (Checkpoints, Preds, Reports) | 73 | 100% Match | **UNCHANGED** |
| **EMB** (Checkpoints, Preds, Reports) | 58 | 100% Match | **UNCHANGED** |
| **STR** (Checkpoints, Preds, Reports) | 44 | 100% Match | **UNCHANGED** |
| **PZA** (Checkpoints, Preds, Reports) | 44 | 100% Match | **UNCHANGED** |
| **TOTAL** | **228** | **0 MISMATCHES (100% MATCH)** | **PERFECT INTEGRITY** |

---

## E. Inconsistencies or Missing Components

- **Missing Artifacts**: **0**
- **Incomplete Rows**: **0**
- **Missing Predictions / NaNs**: **0**
- **Duplicate Identifiers**: **0**
- **Cross-Split Patient Leakage**: **0**
- **Multiclass / Softmax Leakage**: **0** (All models produce independent marginal probabilities via Sigmoid / Logistic)
- **Corrupted Artifacts**: **0**

---

## F. Final Recommendation

# **READY FOR FINAL INTEGRATION**

The full five-antibiotic portfolio (**RIF, INH, EMB, STR, PZA**) across all three tiers (**CXR Model A, Genomics Model B, Multimodal Fusion Model C**) is structurally complete, mathematically aligned, patient-isolated, and cryptographically verified.
