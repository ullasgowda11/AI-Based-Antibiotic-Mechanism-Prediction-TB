# STR Model C — CXR + Genomics Late Fusion Training Report

## 1. Executive Summary
STR (Streptomycin) Model C — CXR + Genomics Late Fusion has been implemented and evaluated.
The fusion model integrates logit-transformed predictions from STR Model A (CXR ResNet-18) and STR Model B (Genomic XGBoost) using L2-regularized Logistic Regression (`C=0.001`).

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Input Summary
- **Total STR Conditions**: 970
- **Train Partition (OOF)**: 680 conditions (679 unique patients)
- **Validation Partition**: 110 conditions (110 unique patients)
- **Test Partition**: 180 conditions (180 unique patients)
- **Base Models**: STR Model A (CXR) & STR Model B (Genomic XGBoost)
- **Alignment**: 100% exact `condition_id`, `patient_id`, and `target` alignment across all splits.

---

## 3. Logit Transformation & Fusion Model Configuration
- **Feature Formula**: `X_fusion = [logit(p_CXR), logit(p_Genomic)]`
- **Epsilon Clipping**: `1e-6`
- **Model Type**: L2-Regularized Logistic Regression
- **Grid Search**: `C in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]`
- **C Grid Validation Results**:
  - `C = 0.001 `: Validation ROC-AUC = 0.9345
  - `C = 0.01  `: Validation ROC-AUC = 0.9342
  - `C = 0.1   `: Validation ROC-AUC = 0.9321
  - `C = 1.0   `: Validation ROC-AUC = 0.9324
  - `C = 10.0  `: Validation ROC-AUC = 0.9324
  - `C = 100.0 `: Validation ROC-AUC = 0.9324

- **Selected Hyperparameter**: `C = 0.001` (Best Validation ROC-AUC = 0.9345)
- **Model Coefficients**:
  - `CXR logit coefficient`: `0.011007`
  - `Genomic logit coefficient`: `0.328513`
  - `Intercept`: `0.263049`

---

## 4. Evaluation Results

### Out-Of-Fold (OOF) Metrics (N = 680)
```
ROC-AUC:           0.9371
PR-AUC:            0.9563
Accuracy:          0.8956
Balanced Accuracy: 0.8764
Precision:         0.8928
Sensitivity:       0.9488
Specificity:       0.8040
F1:                0.9200
Brier Score:       0.1308
Log Loss:          0.4334
Confusion Matrix:  TN=201 FP=49 FN=22 TP=408

```
- **Probability Range**: [0.3246, 0.8724]

---

### Primary Validation Metrics (N = 110)
```
ROC-AUC:           0.9345
PR-AUC:            0.9553
Accuracy:          0.8727
Balanced Accuracy: 0.8561
Precision:         0.8750
Sensitivity:       0.9265
Specificity:       0.7857
F1:                0.9000
Brier Score:       0.1362
Log Loss:          0.4458
Confusion Matrix:  TN=33 FP=9 FN=5 TP=63

```
- **Probability Range**: [0.3799, 0.8315]

---

### Primary Test Metrics (Untouched, N = 180)
```
ROC-AUC:           0.9360
PR-AUC:            0.9631
Accuracy:          0.8889
Balanced Accuracy: 0.8771
Precision:         0.8772
Sensitivity:       0.9434
Specificity:       0.8108
F1:                0.9091
Brier Score:       0.1342
Log Loss:          0.4407
Confusion Matrix:  TN=60 FP=14 FN=6 TP=100

```
- **Probability Range**: [0.3801, 0.8337]

---

## 5. Three-Model Test Set Comparison (N = 180)

| Metric | Model A (CXR ResNet-18) | Model B (Genomic XGBoost) | Model C (Late Fusion) | Fusion Delta vs. Best Base |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** | `0.6376` | `0.9341` | `0.9360` | `+0.0019` |
| **PR-AUC** | `0.7280` | `0.9624` | `0.9631` | `+0.0007` |
| **Accuracy (0.5)** | `0.6000` | `0.8889` | `0.8889` | `+0.0000` |
| **Balanced Accuracy** | `0.5441` | `0.8853` | `0.8771` | `-0.0082` |
| **Precision (0.5)** | `0.6149` | `0.9057` | `0.8772` | `-0.0285` |
| **Sensitivity** | `0.8585` | `0.9057` | `0.9434` | `+0.0377` |
| **Specificity** | `0.2297` | `0.8649` | `0.8108` | `-0.0541` |
| **F1-Score** | `0.7165` | `0.9057` | `0.9091` | `+0.0034` |
| **Brier Score** | `0.2459` | `0.0848` | `0.1342` | `+0.0494` |
| **Log Loss** | `0.6906` | `0.2919` | `0.4407` | `+0.1488` |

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

- **Protected Artifact Hashes Verified**: 0 / 60 modified.

---

## 7. Limitations & Scientific Scope
1. Threshold of 0.5 is provisional; formal clinical decision curve analysis is required.
2. Model C coefficients indicate relative predictive weighting on logit scales, NOT biological causality.
3. Clinical validation is mandatory prior to real-world diagnostic deployment.
