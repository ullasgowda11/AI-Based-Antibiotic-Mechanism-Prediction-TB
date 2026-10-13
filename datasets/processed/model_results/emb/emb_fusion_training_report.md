# EMB Model C — CXR + Genomics Late Fusion Training Report

## 1. Executive Summary
EMB (Ethambutol) Model C — CXR + Genomics Late Fusion has been implemented and evaluated.
The fusion model integrates logit-transformed predictions from EMB Model A (CXR ResNet-18) and EMB Model B (Genomic XGBoost) using L2-regularized Logistic Regression (`C=0.1`).

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Input Summary
- **Total EMB Conditions**: 2172
- **Train Partition (OOF)**: 1505 conditions (1,505 unique patients)
- **Validation Partition**: 224 conditions (224 unique patients)
- **Test Partition**: 443 conditions (443 unique patients)
- **Base Models**: EMB Model A (CXR) & EMB Model B (Genomic XGBoost)
- **Alignment**: 100% exact `condition_id`, `patient_id`, and `target` alignment across all splits.

---

## 3. Logit Transformation & Fusion Model Configuration
- **Feature Formula**: `X_fusion = [logit(p_CXR), logit(p_Genomic)]`
- **Epsilon Clipping**: `1e-6`
- **Model Type**: L2-Regularized Logistic Regression (Optimized via L-BFGS-B)
- **Grid Search**: `C in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]`
- **C Grid Validation Results**:
  - `C = 0.001 `: Validation ROC-AUC = 0.8997 (Converged: True)
  - `C = 0.01  `: Validation ROC-AUC = 0.8997 (Converged: True)
  - `C = 0.1   `: Validation ROC-AUC = 0.8998 (Converged: True)
  - `C = 1.0   `: Validation ROC-AUC = 0.8996 (Converged: True)
  - `C = 10.0  `: Validation ROC-AUC = 0.8998 (Converged: True)
  - `C = 100.0 `: Validation ROC-AUC = 0.8990 (Converged: True)

- **Selected Hyperparameter**: `C = 0.1` (Best Validation ROC-AUC = 0.8998)
- **Model Coefficients**:
  - `CXR logit coefficient`: `0.016043`
  - `Genomic logit coefficient`: `0.066377`
  - `Intercept`: `-0.453998`

---

## 4. Evaluation Results

### Out-Of-Fold (OOF) Metrics (N = 1,505)
```
ROC-AUC:           0.9160
PR-AUC:            0.8177
Accuracy:          0.6306
Balanced Accuracy: 0.5000
Precision:         0.0000
Sensitivity:       0.0000
Specificity:       1.0000
F1:                0.0000
Brier Score:       0.2101
Log Loss:          0.6096
Confusion Matrix:  TN=949 FP=0 FN=556 TP=0

```
- **Probability Range**: [0.3166, 0.4342]

---

### Primary Validation Metrics (N = 224)
```
ROC-AUC:           0.8998
PR-AUC:            0.7441
Accuracy:          0.6696
Balanced Accuracy: 0.5000
Precision:         0.0000
Sensitivity:       0.0000
Specificity:       1.0000
F1:                0.0000
Brier Score:       0.2014
Log Loss:          0.5918
Confusion Matrix:  TN=150 FP=0 FN=74 TP=0

```
- **Probability Range**: [0.3200, 0.4250]

---

### Primary Test Metrics (N = 443)
```
ROC-AUC:           0.9353
PR-AUC:            0.8372
Accuracy:          0.6862
Balanced Accuracy: 0.5000
Precision:         0.0000
Sensitivity:       0.0000
Specificity:       1.0000
F1:                0.0000
Brier Score:       0.1955
Log Loss:          0.5796
Confusion Matrix:  TN=304 FP=0 FN=139 TP=0

```
- **Probability Range**: [0.3213, 0.4255]

---

## 5. Three-Model Test Set Comparison (N = 443)

| Metric | Model A (CXR ResNet-18) | Model B (Genomic XGBoost) | Model C (Late Fusion) |
| :--- | :---: | :---: | :---: |
| **ROC-AUC** | `0.7396` | `0.9245` | `0.9353` |
| **PR-AUC** | `0.5564` | `0.7963` | `0.8372` |
| **Accuracy (0.5)** | `0.7246` | `0.8691` | `0.6862` |
| **Balanced Accuracy** | `0.6529` | `0.8851` | `0.5000` |
| **Precision (0.5)** | `0.5766` | `0.7288` | `0.0000` |
| **Sensitivity** | `0.4604` | `0.9281` | `0.0000` |
| **Specificity** | `0.8454` | `0.8421` | `1.0000` |
| **F1-Score** | `0.5120` | `0.8165` | `0.0000` |
| **Brier Score** | `0.1863` | `0.0925` | `0.1955` |
| **Log Loss** | `0.5551` | `0.3050` | `0.5796` |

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

- **Protected Artifact Hashes Verified**: 0 / 26 modified.

---

## 7. Limitations & Scientific Scope
1. Threshold of 0.5 is provisional; formal clinical decision curve analysis is required.
2. Model C coefficients indicate relative predictive weighting on logit scales, NOT biological causality.
3. Clinical validation is mandatory prior to real-world diagnostic deployment.
