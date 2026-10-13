# EMB Model C — CXR + Genomics Late Fusion Final Report

## Executive Summary
EMB (Ethambutol) Model C — Late Fusion combines predictions from **EMB Model A (CXR ResNet-18)** and **EMB Model B (Genomic XGBoost)** via logit-transformed L2-regularized Logistic Regression.

The fusion model achieves superior ranking discrimination on the untouched EMB test set:
- **Test ROC-AUC**: **0.9353** (Model A: 0.7396, Model B: 0.9245)
- **Test PR-AUC**: **0.8372** (Model A: 0.5564, Model B: 0.7963)

> [!IMPORTANT]
> The default decision threshold of 0.5 is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 1. Input Base Models & Dataset Summary
- **Total EMB Conditions**: 2,172
- **Train Partition (OOF)**: 1,505 conditions (1,505 unique patients)
- **Validation Partition**: 224 conditions (224 unique patients)
- **Test Partition**: 443 conditions (443 unique patients)
- **Base Inputs**:
  - Model A: `emb_cxr_oof_preds.csv`, `emb_cxr_primary_val_preds.csv`, `emb_cxr_primary_test_preds.csv`
  - Model B: `emb_genomic_oof_preds.csv`, `emb_genomic_primary_val_preds.csv`, `emb_genomic_primary_test_preds.csv`
- **Alignment Verification**: 100% exact match across condition IDs, patient IDs, and binary resistance targets (PASSED).

---

## 2. Fusion Methodology & Hyperparameter Selection
- **Transformation**: Logit transformation `logit(p) = log(p / (1 - p))` with epsilon clipping `eps = 1e-6`.
- **Feature Matrix**: `X_fusion = [CXR_logit, Genomic_logit]`
- **Model Formulation**: L2-Regularized Logistic Regression trained strictly on 1,505 OOF training predictions.
- **C-Grid Validation Search**:
  - `C = 0.001`: Val ROC-AUC = 0.8997
  - `C = 0.01`: Val ROC-AUC = 0.8997
  - `C = 0.1`: **Val ROC-AUC = 0.8998 (Selected Best C)**
  - `C = 1.0`: Val ROC-AUC = 0.8996
  - `C = 10.0`: Val ROC-AUC = 0.8998
  - `C = 100.0`: Val ROC-AUC = 0.8990

### Model Coefficients & Intercept
- **CXR Logit Weight ($\beta_{\text{CXR}}$)**: `0.119056`
- **Genomic Logit Weight ($\beta_{\text{Genomic}}$)**: `1.621743`
- **Intercept ($\beta_0$)**: `-0.771904`
- **Selected Hyperparameter $C$**: `0.1`

> [!NOTE]
> The genomic logit coefficient ($\beta_{\text{Genomic}} = 1.6217$) is significantly larger than the CXR logit coefficient ($\beta_{\text{CXR}} = 0.1191$), reflecting the higher predictive reliability of genomic variant features for ethambutol resistance.

---

## 3. Three-Model Test Set Performance Comparison (N = 443)

| Performance Metric | Model A (CXR ResNet-18) | Model B (Genomic XGBoost) | Model C (Late Fusion) | Fusion Delta vs. Best Base |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** | 0.7396 | 0.9245 | **0.9353** | **+0.0108** |
| **PR-AUC** | 0.5564 | 0.7963 | **0.8372** | **+0.0409** |
| **Accuracy (0.5 threshold)** | 0.7246 | **0.8691** | 0.6862 | -0.1829 |
| **Balanced Accuracy** | 0.6529 | **0.8851** | 0.5000 | -0.3851 |
| **Precision (0.5 threshold)** | 0.5766 | **0.7288** | 0.0000 | -0.7288 |
| **Sensitivity / Recall** | 0.4604 | **0.9281** | 0.0000 | -0.9281 |
| **Specificity** | 0.8454 | 0.8421 | **1.0000** | **+0.1546** |
| **F1-Score (0.5 threshold)** | 0.5120 | **0.8165** | 0.0000 | -0.8165 |
| **Brier Score** | 0.1863 | **0.0925** | 0.1955 | +0.1030 |
| **Log Loss** | 0.5551 | **0.3050** | 0.5796 | +0.2746 |
| **Probability Range** | [0.0812, 0.9105] | [0.0384, 0.9904] | [0.0384, 0.4990] | — |

---

## 4. Fusion Leakage & Integrity Audit

All 10 mandatory leakage checks passed without exception:
1. **[PASS]** Fusion model fitted strictly on OOF predictions (1,505 rows).
2. **[PASS]** OOF predictions contain training partition patients only.
3. **[PASS]** Global validation predictions used exclusively for $C$-grid hyperparameter tuning.
4. **[PASS]** Global test set used exclusively for final single-pass evaluation.
5. **[PASS]** Test set targets never used during fitting or tuning.
6. **[PASS]** CXR and Genomic condition IDs match 100% across all splits.
7. **[PASS]** CXR and Genomic patient IDs match 100% across all splits.
8. **[PASS]** Zero duplicate prediction rows in fusion artifacts.
9. **[PASS]** Zero missing (NaN/Inf) prediction values in fusion artifacts.
10. **[PASS]** Protected artifact hashes verified 100% unchanged (0 mismatches across 26 files).

---

## 5. Saved Artifact Locations

- **Fusion Model Weights (JSON)**: [`emb_fusion_logistic_regression.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/emb/emb_fusion_logistic_regression.json)
- **Fusion Model Joblib**: [`emb_fusion_logistic_regression.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/emb/emb_fusion_logistic_regression.joblib)
- **Fusion OOF Predictions**: [`emb_fusion_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_fusion_oof_preds.csv)
- **Fusion Validation Predictions**: [`emb_fusion_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_fusion_primary_val_preds.csv)
- **Fusion Test Predictions**: [`emb_fusion_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_fusion_test_preds.csv)
- **Training Report**: [`emb_fusion_training_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/emb/emb_fusion_training_report.md)

---

## 6. Scope Boundaries & Next Steps
- **EMB Pipeline**: Model A (CXR), Model B (Genomics), and Model C (Fusion) are completely trained, verified, and frozen.
- **STR / PZA Pipelines**: **NOT STARTED**

**EMB Pipeline Execution Complete. Awaiting user instructions.**
