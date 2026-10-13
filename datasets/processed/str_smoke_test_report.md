# STR (Streptomycin) Pipeline — Pre-Training Verification & Smoke Test Report

## Executive Summary
The pre-training verification and Model A smoke test for the **STR (Streptomycin)** pipeline has completed with **131 / 131 automated checks passing (100% success, 0 failures)**.

- **STR Dataset**: 970 conditions, 969 unique patients, 604 resistant (62.27%), 366 sensitive (37.73%).
- **Predictor Features**: Exactly 36 approved genomic features, zero leakage columns, zero NaN / infinite values.
- **Global Splits**: Train = 680 (679 patients), Validation = 110 (110 patients), Test = 180 (180 patients). Zero patient overlap across partitions.
- **CXR Image Coverage**: All 970 STR CXR images exist in the workspace (0 missing).
- **OOF & Patient Isolation**: 5-fold `StratifiedGroupKFold` grouped by `patient_id` and stratified by STR target verified with 0 patient overlap across all folds and inner validation splits.
- **Frozen Artifact Preservation**: All 45 protected artifacts across RIF, INH, and EMB verified **100% unchanged**.
- **Scope Compliance**: No full models were trained. STR Models A, B, and C have not been started.

---

## 1. Dataset Verification & Class Distribution

| Metric / Dimension | Verified Value | Specification | Status |
| :--- | :---: | :---: | :---: |
| **Total Conditions** | 970 | 970 | **PASS** |
| **Unique Patients** | 969 | 969 | **PASS** |
| **Resistant Conditions ($y=1$)** | 604 (62.27%) | 604 | **PASS** |
| **Sensitive Conditions ($y=0$)** | 366 (37.73%) | 366 | **PASS** |
| **Genomic Predictors** | Exactly 36 | Exactly 36 | **PASS** |
| **Leakage Fields in Predictors** | 0 | 0 | **PASS** |
| **Missing / Infinite Values** | 0 / 0 | 0 / 0 | **PASS** |

### Verified 36 Genomic Predictor Features
`lin_Conflicting`, `lin_La1`, `lin_La2`, `lin_lineage2`, `lin_lineage2;lineage4`, `lin_lineage3`, `lin_lineage4`, `n_genomic_specimens`, `n_sequencing_runs`, `sex_Female`, `sex_Male`, `age_of_onset`, `mut_gene_katg`, `mut_gene_rpob`, `mut_gene_embb`, `mut_gene_rpsl`, `mut_gene_pnca`, `mut_gene_fabg1`, `mut_gene_gyra`, `mut_gene_rrs`, `mut_gene_eis`, `mut_gene_etha`, `mut_gene_emba`, `mut_gene_gid`, `mut_gene_rpoc`, `mut_gene_inha`, `mut_gene_alr`, `mut_gene_gyrb`, `mut_gene_folc`, `mut_gene_thyx`, `mut_gene_tlya`, `mut_gene_thya`, `mut_gene_ahpc`, `mut_gene_ald`, `mut_gene_ddn`, `mut_gene_rplc`.

---

## 2. Partition & Patient-Level Isolation

| Partition | Conditions | Patients | Resistant ($y=1$) | Sensitive ($y=0$) |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 680 | 679 | 425 | 255 |
| **Validation** | 110 | 110 | 68 | 42 |
| **Test** | 180 | 180 | 111 | 69 |
| **Total** | **970** | **969** | **604** | **366** |

### Patient Overlap Checks
- **Train $\cap$ Validation**: 0 patients (**PASS**)
- **Train $\cap$ Test**: 0 patients (**PASS**)
- **Validation $\cap$ Test**: 0 patients (**PASS**)

---

## 3. CXR Image Availability
- **Expected CXR Images**: 970
- **Found in `datasets/processed/cxr/`**: 970
- **Missing Images**: **0** (**PASS**)

---

## 4. Five-Fold StratifiedGroupKFold OOF & Inner Isolation

- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Grouping**: `patient_id`
- **Stratification**: STR resistance target

| Fold | Training Conditions (Patients) | Holdout Conditions (Patients) | Patient Overlap | Status |
| :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 543 (543) | 137 (136) | **0** | **PASS** |
| **Fold 2** | 544 (543) | 136 (136) | **0** | **PASS** |
| **Fold 3** | 545 (544) | 135 (135) | **0** | **PASS** |
| **Fold 4** | 544 (543) | 136 (136) | **0** | **PASS** |
| **Fold 5** | 544 (543) | 136 (136) | **0** | **PASS** |

### Fold 1 Inner Validation Leakage Checks
- **Inner-Train conditions**: 434
- **Inner-Val conditions**: 109
- **Outer-Holdout conditions**: 137
- **Inner-Train $\cap$ Inner-Val patient overlap**: **0** (**PASS**)
- **Inner-Train $\cap$ Outer-Holdout patient overlap**: **0** (**PASS**)
- **Inner-Val $\cap$ Outer-Holdout patient overlap**: **0** (**PASS**)

---

## 5. Model A Smoke Test Execution
- **Architecture**: ResNet-18 (`models.resnet18(weights=DEFAULT)`) with modified classification head (`nn.Linear(512, 1)`).
- **Forward / Backward Pass**: Executed cleanly (Batch size = 8, Loss = `0.6859`).
- **Validation & Holdout Inference**: Executed cleanly.
- **Checkpoint Persistence**: Checkpoint saved (`smoke_test_model_fold_1.pt`) and reloaded with 100% parameter integrity.
- **Temporary Output**: Saved dummy predictions as `str_cxr_oof_preds_SMOKE_TEST.csv`.

---

## 6. Protected Artifact Hash Verification

Pre- and post-test MD5 hashes were verified for 45 protected files across RIF, INH, and EMB modules:
- **RIF Source Files** (`splits.csv`, `genomic_features.csv`): **UNCHANGED**
- **INH Artifacts** (16 files in `model_results/inh/`): **UNCHANGED**
- **EMB Source Files** (`splits_emb.csv`, `genomic_features_emb.csv`): **UNCHANGED**
- **EMB Model Results** (21 files in `model_results/emb/`): **UNCHANGED**
- **EMB Backend Models** (6 files in `backend/models/emb/`): **UNCHANGED**
- **Hash Mismatches**: **0 / 45** (100% preserved)

---

## 7. Current Status & Readiness

- **Smoke Test Status**: **PASSED (131/131 Checks)**
- **Pipeline Stage**: **PRE-TRAINING COMPLETE**
- **STR Models A, B, and C**: **NOT STARTED**
- **Awaiting Approval**: Full training for STR Model A (CXR ResNet-18) will only proceed upon explicit user confirmation.
