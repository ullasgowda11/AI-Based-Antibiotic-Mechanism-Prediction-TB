# PZA Model C — CXR + Genomics Late Fusion Training Report

## 1. Executive Summary
PZA (Pyrazinamide) Model C — CXR + Genomics Late Fusion has been implemented and evaluated.
The fusion model integrates logit-transformed predictions from PZA Model A (CXR ResNet-18) and PZA Model B (Genomic XGBoost) using L2-regularized Logistic Regression (`C=0.001`).

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Input Summary
- **Total PZA Conditions**: 906
- **Train Partition (OOF)**: 644 conditions (644 unique patients)
- **Validation Partition**: 94 conditions (94 unique patients)
- **Test Partition**: 168 conditions (168 unique patients)
- **Base Models**: PZA Model A (CXR ResNet-18) & PZA Model B (Genomic XGBoost)
- **Alignment**: 100% exact `condition_id`, `patient_id`, and `target` alignment across all splits.

---

## 3. Logit Transformation & Fusion Model Configuration
- **Feature Formula**: `X_fusion = [logit(p_CXR), logit(p_Genomic)]`
- **Epsilon Clipping**: `1e-6`
- **Model Type**: L2-Regularized Logistic Regression
- **Grid Search**: `C in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]`
- **C Grid Validation Results**:
  - `C = 0.001 `: Validation ROC-AUC = 0.9545
  - `C = 0.01  `: Validation ROC-AUC = 0.9536
  - `C = 0.1   `: Validation ROC-AUC = 0.9532
  - `C = 1.0   `: Validation ROC-AUC = 0.9532
  - `C = 10.0  `: Validation ROC-AUC = 0.9532
  - `C = 100.0 `: Validation ROC-AUC = 0.9532

- **Selected Hyperparameter**: `C = 0.001` (Best Validation ROC-AUC = 0.9545)
- **Model Coefficients**:
  - `CXR logit coefficient`: `0.019691`
  - `Genomic logit coefficient`: `0.293200`
  - `Intercept`: `-0.108893`

---

## 4. Evaluation Results

### Out-Of-Fold (OOF) Metrics (N = 644)
```
ROC-AUC:           0.9045
PR-AUC:            0.8245
Accuracy:          0.8727
Balanced Accuracy: 0.8694
Precision:         0.8700
Sensitivity:       0.8397
Specificity:       0.8992
F1:                0.8546
Brier Score:       0.1633
Log Loss:          0.5129
Confusion Matrix:  TN=321 FP=36 FN=46 TP=241

```
- **Probability Range**: [0.2353, 0.6784]

---

### Primary Validation Metrics (N = 94)
```
ROC-AUC:           0.9545
PR-AUC:            0.9407
Accuracy:          0.9043
Balanced Accuracy: 0.9018
Precision:         0.9268
Sensitivity:       0.8636
Specificity:       0.9400
F1:                0.8941
Brier Score:       0.1376
Log Loss:          0.4554
Confusion Matrix:  TN=47 FP=3 FN=6 TP=38

```
- **Probability Range**: [0.2140, 0.6510]

---

### Primary Test Metrics (Untouched, N = 168)
```
ROC-AUC:           0.9402
PR-AUC:            0.9279
Accuracy:          0.9167
Balanced Accuracy: 0.9137
Precision:         0.9444
Sensitivity:       0.8718
Specificity:       0.9556
F1:                0.9067
Brier Score:       0.1417
Log Loss:          0.4653
Confusion Matrix:  TN=86 FP=4 FN=10 TP=68

```
- **Probability Range**: [0.2144, 0.6567]

---

## 5. Three-Model Test Set Comparison (N = 168)

| Metric | Model A (CXR ResNet-18) | Model B (Genomic XGBoost) | Model C (Late Fusion) | Fusion Delta vs. Best Base |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** | `0.6781` | `0.9390` | `0.9402` | `+0.0012` |
| **PR-AUC** | `0.6042` | `0.9263` | `0.9279` | `+0.0016` |
| **Accuracy (0.5)** | `0.5298` | `0.9226` | `0.9167` | `-0.0060` |
| **Balanced Accuracy** | `0.4953` | `0.9209` | `0.9137` | `-0.0073` |
| **Precision (0.5)** | `0.3333` | `0.9333` | `0.9444` | `+0.0111` |
| **Sensitivity** | `0.0128` | `0.8974` | `0.8718` | `-0.0256` |
| **Specificity** | `0.9778` | `0.9444` | `0.9556` | `-0.0222` |
| **F1-Score** | `0.0247` | `0.9150` | `0.9067` | `-0.0084` |
| **Brier Score** | `0.2936` | `0.0722` | `0.1417` | `+0.0695` |
| **Log Loss** | `0.8026` | `0.2762` | `0.4653` | `+0.1891` |

---

## 6. Fusion Leakage Audit
- **[PASS]** 1. Fusion training uses OOF predictions only
- **[PASS]** 2. OOF predictions contain training patients only
- **[PASS]** 3. Validation predictions used only for C grid selection
- **[PASS]** 4. Test predictions used only for final evaluation
- **[PASS]** 5. Test labels never used for model fitting or hyperparameter selection
- **[PASS]** 6. CXR and Genomic condition_ids align exactly
- **[PASS]** 7. CXR and Genomic patient_ids align exactly
- **[PASS]** 8. No duplicate fusion prediction rows exist
- **[PASS]** 9. No missing fusion predictions exist
- **[PASS]** 10. No protected artifacts modified

- **Protected Artifact Hashes Verified**: 0 / 215 modified.

---

## 7. Artifact Locations
- **OOF Fusion Predictions**: [`pza_fusion_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_oof_preds.csv)
- **Primary Val Fusion Predictions**: [`pza_fusion_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_primary_val_preds.csv)
- **Primary Test Fusion Predictions**: [`pza_fusion_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_test_preds.csv)
- **Fusion Model Checkpoint**: [`pza_fusion_logistic_regression.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_fusion_logistic_regression.joblib)
- **Fusion Model Metadata**: [`pza_fusion_logistic_regression.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_fusion_logistic_regression.json)
- **Fusion Training Log**: [`pza_fusion_training.log`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_training.log)

---

## 8. Limitations & Scientific Scope
1. Threshold of 0.5 is provisional; formal clinical decision curve analysis is required.
2. Model C coefficients indicate relative predictive weighting on logit scales, NOT biological causality.
3. Clinical validation is mandatory prior to real-world diagnostic deployment.
