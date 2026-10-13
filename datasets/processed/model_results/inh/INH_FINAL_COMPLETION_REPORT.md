# INH (Isoniazid) — FINAL COMPLETION REPORT

**Date Frozen:** 2026-09-29
**Automated Audit:** 74/74 checks PASSED, 0 FAILED

---

## 1. INH Dataset / Cohort

| Attribute | Count |
|---|---|
| Total INH conditions | 2,251 |
| Unique patients | 2,250 |
| Target encoding | 1 = Resistant, 0 = Sensitive |
| Target distribution (full) | R = 1,256, S = 995 |
| Genomic predictor features | 36 |

## 2. Train / Validation / Test Split

| Partition | Conditions | Purpose |
|---|---|---|
| Train | 1,572 | OOF generation, model training |
| Validation | 227 | Hyperparameter / model selection |
| Test | 452 | Final evaluation (used once) |

- Patient-level split: **Verified** (zero patient overlap across all three partitions)
- Split file: `datasets/processed/splits_inh.csv`

---

## 3. Model A — CXR ResNet-18

**Methodology:**
- Architecture: ResNet-18 pretrained on ImageNet, final FC layer replaced for binary classification.
- Input: 224x224 CXR images.
- Training: BCEWithLogitsLoss, Adam optimizer, ReduceLROnPlateau scheduler.
- OOF: 5-fold patient-level StratifiedGroupKFold. Inner validation (not outer holdout) used for checkpoint selection and early stopping.
- Primary model: Trained on full training set, validated on global validation partition.

**Results:**

| Metric | Test Value |
|---|---|
| ROC-AUC | 0.7443 |
| Accuracy (at 0.5) | 0.6814 |
| Sensitivity | 0.5992 |
| Specificity | 0.7721 |
| F1 | 0.6636 |

**Artifacts:**
- OOF predictions: `inh_cxr_oof_preds.csv` (1,572 rows)
- Primary checkpoint: `checkpoints/primary_best.pt`
- 5 fold checkpoints: `checkpoints/fold_{1-5}_best.pt`
- Val predictions: `inh_cxr_primary_val_preds.csv` (227 rows)
- Test predictions: `inh_cxr_primary_test_preds.csv` (452 rows)

---

## 4. Model B — Corrected Genomic XGBoost

**Methodology:**
- Algorithm: XGBoost binary classifier (binary:logistic objective).
- Features: 36 approved genomic predictors (lineage, mutations, demographics).
- Early stopping: `eval_metric="logloss"`, `early_stopping_rounds=15`.
- OOF: 5-fold patient-level StratifiedGroupKFold. Inner validation within each fold for early stopping. Outer holdout NOT used for model selection.
- Scaling: Fold-specific StandardScaler (fitted only on fold-train, never on holdout).
- Primary model: Trained on full training set, hyperparameters selected by validation ROC-AUC. Best config: max_depth=3, learning_rate=0.03, n_estimators=200, subsample=0.8.

**Correction History:**
- Original Model B used eval_metric="auc", causing the primary model to stop at ~1 tree with collapsed test probabilities. The old artifacts are preserved at `model_b_auc_backup/`.
- Corrected Model B uses eval_metric="logloss", producing properly spread probabilities.

**Results:**

| Metric | Test Value |
|---|---|
| ROC-AUC | 0.9739 |
| PR-AUC | 0.9780 |
| Accuracy (at 0.5) | 0.9602 |
| Sensitivity | 0.9409 |
| Specificity | 0.9814 |
| F1 | 0.9612 |
| Brier Score | 0.0361 |
| Log Loss | 0.1516 |

**Artifacts:**
- OOF predictions: `inh_genomic_oof_preds.csv` (1,572 rows)
- Primary model: `backend/models/inh/inh_xgboost_best.json`
- Primary scaler: `backend/models/inh/inh_xgboost_scaler.joblib`
- 5 fold models: `checkpoints/genomic_xgb_fold_{1-5}.json`
- 5 fold scalers: `checkpoints/genomic_scaler_fold_{1-5}.joblib`
- Val predictions: `inh_genomic_primary_val_preds.csv` (227 rows)
- Test predictions: `inh_genomic_primary_test_preds.csv` (452 rows)

---

## 5. Model C — CXR + Genomics Late Fusion

**Methodology:**
- Meta-learner: Logistic Regression (L2-regularized, L-BFGS-B optimizer via scipy).
- Features: 2 logits: logit(CXR_prob) and logit(Genomic_prob), with epsilon=1e-6 clipping.
- Training data: 1,572 OOF training rows (leakage-safe patient-level predictions from Models A and B).
- Hyperparameter selection: C selected from [0.001, 0.01, 0.1, 1.0, 10.0, 100.0] using validation ROC-AUC.
- Selected C: 1.0 (Validation ROC-AUC: 0.9923).
- Test set: Used once for final evaluation only.

**Coefficients:**
- CXR logit coefficient: 0.078151
- Genomic logit coefficient: 0.449218
- Intercept: -0.007865

**Results:**

| Metric | Test Value |
|---|---|
| ROC-AUC | 0.9751 |
| PR-AUC | 0.9778 |
| Accuracy (at 0.5) | 0.9602 |
| Balanced Accuracy | 0.9612 |
| Precision | 0.9824 |
| Sensitivity | 0.9409 |
| Specificity | 0.9814 |
| F1 | 0.9612 |
| Brier Score | 0.0581 |
| Log Loss | 0.2524 |
| TN | 211 |
| FP | 4 |
| FN | 14 |
| TP | 223 |

**Artifacts:**
- Fusion model: `backend/models/inh/inh_fusion_logistic_regression.json`
- OOF predictions: `inh_fusion_oof_preds.csv` (1,572 rows)
- Val predictions: `inh_fusion_val_preds.csv` (227 rows)
- Test predictions: `inh_fusion_test_preds.csv` (452 rows)
- Training report: `inh_fusion_training_report.md`

---

## 6. OOF Integrity Verification

| Check | Model A | Model B | Model C |
|---|---|---|---|
| OOF rows | 1,572 | 1,572 | 1,572 |
| Unique condition_id | 1,572 | 1,572 | 1,572 |
| Duplicates | 0 | 0 | 0 |
| Exact match to train split | Yes | Yes | Yes |
| Val/Test contamination | None | None | None |

## 7. Patient-Level Leakage Verification

- All three models used 5-fold patient-level StratifiedGroupKFold.
- Zero patient overlap between fold-train and fold-holdout in every fold.
- Zero patient overlap between global train/val/test partitions.
- Outer holdout labels were never used for model selection or early stopping.
- Test labels were never used for model selection or threshold tuning.

## 8. Three-Model Test Comparison (INH Test Set, N=452)

| Metric | Model A (CXR) | Model B (Genomics) | Model C (Fusion) |
|---|---|---|---|
| ROC-AUC | 0.7443 | 0.9739 | **0.9751** |
| PR-AUC | 0.7731 | 0.9780 | 0.9778 |
| Accuracy | 0.6814 | 0.9602 | 0.9602 |
| Balanced Accuracy | 0.6856 | 0.9612 | 0.9612 |
| Precision | 0.7435 | 0.9824 | 0.9824 |
| Sensitivity | 0.5992 | 0.9409 | 0.9409 |
| Specificity | 0.7721 | 0.9814 | 0.9814 |
| F1 | 0.6636 | 0.9612 | 0.9612 |
| Brier Score | 0.2283 | **0.0361** | 0.0581 |
| Log Loss | 0.7474 | **0.1516** | 0.2524 |

**Observation:** Fusion marginally improves ROC-AUC over standalone Genomics, while its Brier Score and Log Loss are slightly worse. This is an honest experimental finding.

## 9. Frozen Artifact Integrity

- `datasets/processed/genomic_features.csv` — MD5: fefcdb912a96178ac176b381a0a67fb1 (UNCHANGED)
- `datasets/processed/splits.csv` — MD5: 30f1b3ead376b55af0c79a7030af401e (UNCHANGED)
- All RIF model checkpoints: Unchanged (timestamps 10-Sep-2026)
- No EMB/STR/PZA model artifacts created.

## 10. Limitations

1. The 0.5 classification threshold is a **provisional research threshold** and is **NOT clinically validated**.
2. **Formal clinical calibration** (e.g., Platt scaling, isotonic regression, calibration curve analysis) has **NOT been performed**. Brier Score and Log Loss are reported but do not constitute a formal calibration assertion.
3. This system is a **research prototype** and is **NOT a clinical diagnostic or treatment recommendation system**. The predicted probabilities should not be interpreted as clinically validated risk estimates or used to make clinical treatment decisions.
4. The CXR model operates on chest X-ray images, which reflect disease presentation but do not directly measure drug resistance mechanisms. Its utility for INH resistance prediction is limited compared to genomic markers.
5. The genomic model relies on known resistance-associated mutations. Novel or unknown resistance mechanisms may not be captured.

---

**STATUS: INH COMPLETE AND FROZEN**
