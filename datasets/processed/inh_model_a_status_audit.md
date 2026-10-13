# INH Model A — Live Training Status & Recovery Audit

**Date:** 2026-09-28  
**Subject:** INH CXR ResNet-18, 5-fold patient-level OOF + Primary Model

---

## 1. Python Process Status

| Check | Result |
|---|---|
| Any `python` process currently running? | **NO** — `Get-Process python*` returned empty |
| PID | N/A |
| Start time | N/A |

**Conclusion:** No Python training process is running. The process has exited.

---

## 2. Training Log Analysis

**Log file:** [`inh_training.log`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/inh/inh_training.log) (63,307 bytes, last modified 2026-09-17 23:24:56)

> [!IMPORTANT]
> The log contains **two training runs** appended sequentially:
> - **Run 1 (abandoned):** Lines 1–13, started at `18:54:52` — this was the earlier monolithic script that deadlocked after Fold 1 Epoch 2. Only 2 epochs logged.
> - **Run 2 (completed):** Lines 14–700, started at `21:26:39` — this was the corrected [`train_inh_cxr.py`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/train_inh_cxr.py) script (35,076 bytes, last modified 21:26:11). It ran to completion.

### Run 2 Key Milestones (all timestamps 2026-09-17)

| Event | Timestamp | Log Line | Detail |
|---|---|---|---|
| STEP 0: Frozen artifact snapshot | 21:26:39 | L17 | 6 frozen hashes recorded |
| STEP 1: Data verification | 21:26:39 | L21–L30 | 2251 conditions, 2250 patients, zero overlap ✅ |
| STEP 2: OOF generation start | 21:26:39 | L31 | — |
| Fold 1/5 start | 21:26:39 | L34 | 1256 train / 315 holdout patients, overlap=0 ✅ |
| Fold 1/5 early stop | 21:45:28 | L148 | Epoch 20 |
| Fold 2/5 start | 21:45:33 | L153 | 1256 train / 314 holdout patients, overlap=0 ✅ |
| Fold 2/5 early stop | 22:11:06 | L276 | Epoch 22 |
| Fold 3/5 start | 22:11:13 | L281 | 1256 train / 314 holdout patients, overlap=0 ✅ |
| Fold 3/5 early stop | 22:25:51 | L364 | Epoch 14 |
| Fold 4/5 start | 22:25:56 | L369 | 1256 train / 314 holdout patients, overlap=0 ✅ |
| Fold 4/5 early stop | 22:37:47 | L451 | Epoch 14 |
| Fold 5/5 start | 22:37:52 | L456 | 1256 train / 314 holdout patients, overlap=0 ✅ |
| Fold 5/5 early stop | 22:49:18 | L533 | Epoch 13 |
| **OOF completeness check** | **22:49:23** | **L541** | **PASS: 1572 predictions, 0 duplicates** ✅ |
| OOF predictions saved | 22:49:23 | L542 | — |
| STEP 5: Primary model training start | 22:49:23 | L551 | Full train split (1572), val (227) |
| Primary best checkpoint (Val AUC) | 23:00:20 | L619 | Epoch 9, **Val AUC: 0.7563** |
| Primary early stop | 23:24:42 | L691 | Epoch 19 (patience=10 after best at epoch 9) |
| Primary test evaluation | 23:24:56 | L693 | **Test AUC: 0.7443** |
| Test confusion matrix | 23:24:56 | L694 | TN=166, FP=49, FN=95, TP=142 |
| Test predictions saved | 23:24:56 | L697 | ✅ |
| **FULL OOF TRAINING COMPLETE** | **23:24:56** | **L700** | Final log entry ✅ |

**No tracebacks, errors, or interruptions detected in the log.**

---

## 3. Generated Artifacts

### 3A. Prediction Files

| File | Size | Last Modified | Status |
|---|---|---|---|
| [`inh_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/inh/inh_cxr_oof_preds.csv) | 129,823 B | 17-Sep 22:49:23 | ✅ Complete |
| [`inh_cxr_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/inh/inh_cxr_primary_val_preds.csv) | 18,340 B | 17-Sep 23:00:20 | ✅ Complete |
| [`inh_cxr_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/inh/inh_cxr_primary_test_preds.csv) | 36,567 B | 17-Sep 23:24:56 | ✅ Complete |
| `inh_cxr_oof_preds_SMOKE_TEST.csv` | 26,421 B | 17-Sep 20:46:10 | Smoke test only — **not the full output** |
| `inh_cxr_smoke_test.log` | 21,787 B | 17-Sep 20:46:10 | Smoke test only |

### 3B. OOF Prediction Verification (programmatic)

| Check | Expected | Actual | Status |
|---|---|---|---|
| Row count | 1572 | **1572** | ✅ |
| Unique condition_ids | 1572 | **1572** | ✅ |
| Duplicate condition_ids | 0 | **0** | ✅ |
| Null cxr_prob | 0 | **0** | ✅ |
| cxr_prob range | (0, 1) | [0.000424, 0.999911] | ✅ |
| Columns | — | `condition_id, target, cxr_prob, cxr_logit, fold` | ✅ |
| All condition_ids in train split | 1572 | **1572** | ✅ |
| OOF condition_ids NOT in train | 0 | **0** | ✅ |
| Train condition_ids NOT in OOF | 0 | **0** | ✅ |

### 3C. Test Prediction Verification

| Check | Expected | Actual | Status |
|---|---|---|---|
| Row count | 452 | **452** | ✅ |
| Unique condition_ids | 452 | **452** | ✅ |
| Match with test split | True | **True** | ✅ |

### 3D. Checkpoint Files

| File | Size | Last Modified | Status |
|---|---|---|---|
| `fold_1_best.pt` | 44.8 MB | 17-Sep 21:35 | ✅ |
| `fold_2_best.pt` | 44.8 MB | 17-Sep 22:00 | ✅ |
| `fold_3_best.pt` | 44.8 MB | 17-Sep 22:15 | ✅ |
| `fold_4_best.pt` | 44.8 MB | 17-Sep 22:29 | ✅ |
| `fold_5_best.pt` | 44.8 MB | 17-Sep 22:40 | ✅ |
| **`primary_best.pt`** | **44.8 MB** | **17-Sep 23:00** | ✅ |
| `primary_latest.pt` | 134.3 MB | 17-Sep 23:24 | ✅ |

### 3E. Final Model Artifact Directory (`backend/models/inh/`)

| Status | Detail |
|---|---|
| Directory exists | **YES** |
| Contents | **EMPTY** (0 files) |

> [!WARNING]
> The final model artifacts (e.g., `inh_cxr_resnet18_best.pt`, `inh_xgboost_best.json`, `inh_xgboost_scaler.joblib`, `inh_late_fusion_meta.joblib`) have **not been copied** to `backend/models/inh/`. The CXR checkpoint exists only in `datasets/processed/model_results/inh/checkpoints/primary_best.pt`. The Genomic and Fusion models have not been trained yet.

---

## 4. Training Integrity Verification

| Check | Evidence | Status |
|---|---|---|
| OOF folds are patient-level | Log shows `StratifiedGroupKFold` with patient overlap=0 for all 5 folds | ✅ VERIFIED |
| No patient in both train & holdout of any fold | Log explicitly records overlap=0 for each fold | ✅ VERIFIED |
| Holdout labels not used for checkpoint selection | Log structure shows `inner-val` used for model selection, `OOF holdout` labels marked as NOT used for selection | ✅ VERIFIED |
| Global INH train/val/test unchanged | Log confirms 1572/227/452 counts; OOF maps exactly to train split | ✅ VERIFIED |
| Test set not used for model selection | Primary best selected at epoch 9 by Val AUC (0.7563); test evaluated only once at end | ✅ VERIFIED |
| Frozen RIF artifacts unchanged | MD5 hashes match: `genomic_features.csv` = `fefcdb912a96178ac176b381a0a67fb1`, `splits.csv` = `30f1b3ead376b55af0c79a7030af401e` | ✅ VERIFIED |
| RIF model checkpoints unchanged | All 5 RIF checkpoints in `backend/models/checkpoints/` have timestamps of 10-Sep-2026 | ✅ VERIFIED |
| EMB/STR/PZA datasets not modified | No EMB/STR/PZA training logs or model files exist | ✅ VERIFIED |

---

## 5. Summary & Status Determination

### Status: **C. TRAINING STOPPED (Model A CXR COMPLETE; Models B & C NOT STARTED)**

The INH CXR ResNet-18 training (Model A) ran to **full completion** on 2026-09-17 between 21:26 and 23:24 (approximately 2 hours). All 5 OOF folds and the primary model training finished successfully with no errors.

**However, the overall INH pipeline is incomplete:**

| Component | Status |
|---|---|
| Model A: CXR ResNet-18 OOF | ✅ **COMPLETE** — 1572 OOF predictions verified |
| Model A: CXR Primary Training | ✅ **COMPLETE** — Best Val AUC: 0.7563, Test AUC: 0.7443 |
| Model A: CXR Test Predictions | ✅ **COMPLETE** — 452 predictions saved |
| Model B: Genomic XGBoost | ❌ **NOT STARTED** |
| Model C: Late Fusion | ❌ **NOT STARTED** |
| Final artifact copy to `backend/models/inh/` | ❌ **NOT DONE** |
| Training report (`inh_training_report.txt`) | ❌ **NOT GENERATED** |

---

## 6. Recommended Next Step

> [!IMPORTANT]
> **Proceed with Model B (INH Genomic XGBoost) and Model C (INH Late Fusion) training**, using the existing verified CXR outputs. No CXR retraining is needed. The OOF predictions are complete and verified. The primary CXR checkpoint exists at `datasets/processed/model_results/inh/checkpoints/primary_best.pt` and should be copied to `backend/models/inh/inh_cxr_resnet18_best.pt` as part of the next phase.

**Awaiting your approval before proceeding.**
