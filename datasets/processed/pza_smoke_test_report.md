# PZA (Pyrazinamide) Pipeline — Pre-Training Verification & Smoke Test Report

## Executive Summary
The pre-training verification and Model A smoke test for the **PZA (Pyrazinamide)** pipeline has completed with **243 / 243 automated checks passing (100% success, 0 failures)**.

- **PZA Dataset**: Exactly 906 conditions, 906 unique patients, 409 resistant (45.14%), 497 sensitive (54.86%).
- **Predictor Features**: Exactly 36 approved genomic features, zero leakage columns, zero NaN / infinite values.
- **Global Splits**: Train = 644 (644 patients), Validation = 94 (94 patients), Test = 168 (168 patients). Zero patient overlap across partitions.
- **CXR Image Coverage**: All 906 PZA CXR images exist in the workspace (0 missing).
- **OOF & Patient Isolation**: 5-fold `StratifiedGroupKFold` grouped by `patient_id` and stratified by PZA target verified with 0 patient overlap across all folds and inner validation splits.
- **Frozen Artifact Preservation**: All 184 protected artifacts across RIF, INH, EMB, and STR verified **100% unchanged**.
- **Scope Compliance**: No full models were trained. PZA Models A, B, and C have not been started.

---

## 1. Dataset Verification & Class Distribution

| Metric / Dimension | Verified Value | Specification | Status |
| :--- | :---: | :---: | :---: |
| **Total Conditions** | 906 | 906 | **PASS** |
| **Unique Patients** | 906 | 906 | **PASS** |
| **Resistant Conditions ($y=1$)** | 409 (45.14%) | 409 | **PASS** |
| **Sensitive Conditions ($y=0$)** | 497 (54.86%) | 497 | **PASS** |
| **Genomic Predictors** | Exactly 36 | Exactly 36 | **PASS** |
| **Leakage Fields in Predictors** | 0 | 0 | **PASS** |
| **Missing / Infinite Values** | 0 / 0 | 0 / 0 | **PASS** |

### Verified 36 Genomic Predictor Features
`lin_Conflicting`, `lin_La1`, `lin_La2`, `lin_lineage2`, `lin_lineage2;lineage4`, `lin_lineage3`, `lin_lineage4`, `n_genomic_specimens`, `n_sequencing_runs`, `sex_Female`, `sex_Male`, `age_of_onset`, `mut_gene_katg`, `mut_gene_rpob`, `mut_gene_embb`, `mut_gene_rpsl`, `mut_gene_pnca`, `mut_gene_fabg1`, `mut_gene_gyra`, `mut_gene_rrs`, `mut_gene_eis`, `mut_gene_etha`, `mut_gene_emba`, `mut_gene_gid`, `mut_gene_rpoc`, `mut_gene_inha`, `mut_gene_alr`, `mut_gene_gyrb`, `mut_gene_folc`, `mut_gene_thyx`, `mut_gene_tlya`, `mut_gene_thya`, `mut_gene_ahpc`, `mut_gene_ald`, `mut_gene_ddn`, `mut_gene_rplc`.

*(Includes canonical pyrazinamide resistance gene: `mut_gene_pnca`)*

---

## 2. Partition & Patient-Level Isolation

| Partition | Conditions | Patients | Resistant ($y=1$) | Sensitive ($y=0$) | Resistance Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 644 | 644 | 287 | 357 | 44.57% |
| **Validation** | 94 | 94 | 44 | 50 | 46.81% |
| **Test** | 168 | 168 | 78 | 90 | 46.43% |
| **Total** | **906** | **906** | **409** | **497** | **45.14%** |

### Patient Overlap Checks
- **Train $\cap$ Validation**: 0 patients (**PASS**)
- **Train $\cap$ Test**: 0 patients (**PASS**)
- **Validation $\cap$ Test**: 0 patients (**PASS**)

---

## 3. CXR Image Availability
- **Expected CXR Images**: 906
- **Found in `datasets/processed/cxr/`**: 906
- **Missing Images**: **0** (**PASS**)

---

## 4. Five-Fold StratifiedGroupKFold OOF & Inner Isolation

- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Grouping**: `patient_id`
- **Stratification**: PZA resistance target

| Fold | Training Conditions (Patients) | Holdout Conditions (Patients) | Train R / S | Holdout R / S | Patient Overlap | Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | 515 (515) | 129 (129) | 221 / 294 (42.91%) | 66 / 63 (51.16%) | **0** | **PASS** |
| **Fold 2** | 515 (515) | 129 (129) | 232 / 283 (45.05%) | 55 / 74 (42.64%) | **0** | **PASS** |
| **Fold 3** | 515 (515) | 129 (129) | 229 / 286 (44.47%) | 58 / 71 (44.96%) | **0** | **PASS** |
| **Fold 4** | 515 (515) | 129 (129) | 239 / 276 (46.41%) | 48 / 81 (37.21%) | **0** | **PASS** |
| **Fold 5** | 516 (516) | 128 (128) | 227 / 289 (43.99%) | 60 / 68 (46.88%) | **0** | **PASS** |

### Fold 1 Inner Validation Leakage Checks
- **Inner-Train conditions**: 412 patients
- **Inner-Val conditions**: 103 patients
- **Outer-Holdout conditions**: 129 patients
- **Inner-Train $\cap$ Inner-Val patient overlap**: **0** (**PASS**)
- **Inner-Train $\cap$ Outer-Holdout patient overlap**: **0** (**PASS**)
- **Inner-Val $\cap$ Outer-Holdout patient overlap**: **0** (**PASS**)

---

## 5. Model A Smoke Test Execution
- **Architecture**: ResNet-18 (`models.resnet18(weights=DEFAULT)`) with modified classification head (`nn.Linear(512, 1)`).
- **Forward / Backward Pass**: Executed cleanly (Loss = `0.7944`).
- **Validation & Holdout Inference**: Executed cleanly with sigmoid probabilities strictly bounded in `[0, 1]`.
- **Checkpoint Persistence**: Checkpoint saved (`smoke_test_model_fold_1.pt`) and reloaded with 100% parameter integrity (`torch.allclose == True`).
- **Temporary Output**: Saved dummy predictions as `pza_cxr_oof_preds_SMOKE_TEST.csv`.

---

## 6. Protected Artifact Hash Verification

Pre- and post-test MD5 hashes were verified for **184 protected files** across RIF, INH, EMB, and STR modules:
- **RIF Source & Model Artifacts** (9 files): **UNCHANGED**
- **INH Artifacts & Checkpoints** (73 files): **UNCHANGED**
- **EMB Source, Results & Checkpoints** (58 files): **UNCHANGED**
- **STR Source, Results & Checkpoints** (44 files): **UNCHANGED**
- **Hash Mismatches**: **0 / 184** (100% preserved)

---

## 7. Current Status & Readiness

- **Smoke Test Status**: **PASSED (243/243 Checks)**
- **Pipeline Stage**: **PRE-TRAINING VERIFICATION COMPLETE**
- **PZA Models A, B, and C**: **NOT STARTED**
- **Awaiting Approval**: Full training for PZA Model A (CXR ResNet-18) will only proceed upon explicit user confirmation.
