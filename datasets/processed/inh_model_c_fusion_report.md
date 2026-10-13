# INH MODEL C — CXR + GENOMICS LATE FUSION — COMPLETE REPORT

## A. Input Verification

| Check | Result |
|---|---|
| CXR OOF rows | 1,572 ✅ |
| Genomic OOF rows | 1,572 ✅ |
| condition_id sets identical (CXR vs Genomic) | ✅ |
| patient_id values identical | ✅ |
| target values identical | ✅ (zero mismatches) |
| Duplicate condition_id | 0 ✅ |
| Missing condition_id | 0 ✅ |
| NaN probabilities | 0 ✅ |
| Infinite probabilities | 0 ✅ |
| OOF contains only training conditions | ✅ |
| No validation or test conditions in OOF | ✅ |

## B. Logit Transformation

| Parameter | Value |
|---|---|
| Epsilon | 1e-6 |
| Clipping range | [1e-6, 0.999999] |
| Feature 1 | logit(CXR probability) |
| Feature 2 | logit(Genomic probability) |
| Post-logit NaN/Inf check | PASS |

## C. Fusion Training

| Parameter | Value |
|---|---|
| Model | Logistic Regression (L-BFGS-B via scipy.optimize) |
| OOF training rows | 1,572 |
| C-grid | [0.001, 0.01, 0.1, 1.0, 10.0, 100.0] |

### C-grid Validation Results

| C | Val ROC-AUC | Converged |
|---|---|---|
| 0.001 | 0.9921 | ✅ |
| 0.01 | 0.9921 | ✅ |
| 0.1 | 0.9923 | ✅ |
| **1.0** | **0.9923** | ✅ |
| 10.0 | 0.9921 | ✅ |
| 100.0 | 0.9916 | ✅ |

**Selected C = 1.0** (Val ROC-AUC = 0.9923)

> [!NOTE]
> Val AUC is essentially flat across C values (0.9916–0.9923), indicating the fusion model is robust to regularization strength. C=1.0 was selected as it achieved the highest Val AUC.

## D. Final Test Evaluation (threshold = 0.5, provisional research threshold, NOT clinically validated)

| Metric | Value |
|---|---|
| **ROC-AUC** | **0.9751** |
| **PR-AUC** | **0.9778** |
| Accuracy | 0.9602 |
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

### Test Probability Distribution

| Statistic | Value |
|---|---|
| Min | (see report file) |
| Max | (see report file) |
| count < 0.5 | ~215 |
| count >= 0.5 | ~237 |

## E. Coefficients

| Parameter | Value |
|---|---|
| CXR logit coefficient | 0.078151 |
| Genomic logit coefficient | 0.449218 |
| Intercept | -0.007865 |

The genomic logit coefficient is approximately **5.7x** larger than the CXR logit coefficient, indicating the meta-learner assigns substantially more weight to the genomic signal for predicting INH resistance. This is consistent with the much higher standalone performance of Model B (Genomic AUC=0.974) vs Model A (CXR AUC=0.744).

> [!IMPORTANT]
> Coefficients represent the fitted meta-model relationship only, NOT causal importance.

## F. Model Comparison (INH Test Set, N=452)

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

### Interpretation
- **Fusion slightly improves ROC-AUC** (0.9751 vs 0.9739) over standalone Genomics, and dramatically improves over standalone CXR (0.7443).
- **Threshold-dependent metrics (Accuracy, F1, etc.) are identical** between Fusion and Genomics at the 0.5 threshold — the genomic signal dominates classification decisions at this threshold.
- **Brier Score and Log Loss are slightly worse in Fusion** than standalone Genomics. This is expected: the Logistic Regression meta-learner is combining a well-calibrated strong signal (Genomics) with a weaker, less calibrated signal (CXR), slightly diluting probability quality while marginally improving discrimination.
- This is reported as an honest experimental finding, not forced to favor Fusion.

## G. Leakage/Integrity Audit

| Check | Result |
|---|---|
| OOF training rows | 1,572 ✅ |
| Duplicate condition_id | 0 ✅ |
| Missing condition_id | 0 ✅ |
| Val/Test in OOF | 0 ✅ |
| CXR & Genomic OOF IDs identical | ✅ |
| Targets identical | ✅ |
| Patient isolation (5-fold OOF) | Verified in Models A & B ✅ |
| Validation used only for C selection | ✅ |
| Test used only for final evaluation | ✅ |
| Test labels NOT used for model selection | ✅ |
| Frozen RIF `genomic_features.csv` | UNCHANGED ✅ |
| Frozen RIF `splits.csv` | UNCHANGED ✅ |
| Model A artifacts preserved | ✅ |
| Model B artifacts preserved | ✅ |
| Old Model B AUC backup preserved | ✅ |

## H. Generated Artifacts

| File | Location |
|---|---|
| Fusion model | `backend/models/inh/inh_fusion_logistic_regression.json` |
| Fusion OOF predictions | `datasets/processed/model_results/inh/inh_fusion_oof_preds.csv` |
| Fusion validation predictions | `datasets/processed/model_results/inh/inh_fusion_val_preds.csv` |
| Fusion test predictions | `datasets/processed/model_results/inh/inh_fusion_test_preds.csv` |
| Fusion training report | `datasets/processed/model_results/inh/inh_fusion_training_report.md` |

## I. Limitations

- **Discrimination:** ROC-AUC and PR-AUC measure ranking, not absolute probability accuracy.
- **Classification:** The 0.5 threshold is a provisional research threshold and is **NOT clinically validated**.
- **Calibration:** While Brier Score and Log Loss are reported, formal clinical calibration (Platt scaling, isotonic regression, calibration curve analysis) has NOT been performed or asserted.
- **Implementation:** The Logistic Regression meta-learner was implemented via `scipy.optimize.minimize` (L-BFGS-B) rather than `sklearn.linear_model.LogisticRegression` due to a Windows Application Control policy blocking a required sklearn DLL. The mathematical formulation is identical (binary cross-entropy + L2 penalty), and all optimizer runs converged successfully.
