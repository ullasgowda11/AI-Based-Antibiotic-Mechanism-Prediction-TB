# Comprehensive Evaluation & Generalization Summary Report

**System Name**: Tuberculosis Multimodal AI Detection System
**Dataset Evaluated**: Primary Dataset (External Framework Ready)
**Evaluation Timestamp**: 2026-08-16 16:52:14

---

## 1. Key Performance Indicators

- **Generalization Score**: `93.1 / 100`
- **Production Readiness Score**: `94.4 / 100`
- **Overall Accuracy**: `97.50%`
- **ROC-AUC**: `0.9706`
- **F1 Score**: `0.8663`
- **Precision**: `0.9310`
- **Recall (Sensitivity)**: `0.8100`
- **Specificity**: `0.9933`
- **Balanced Accuracy**: `0.9017`
- **Matthews Correlation Coefficient (MCC)**: `0.8551`
- **Cohen's Kappa**: `0.8526`
- **Brier Score**: `0.0217`
- **Expected Calibration Error (ECE)**: `0.0237`

---

## 2. Confusion Matrix

| | Predicted Negative | Predicted Positive |
|---|---|---|
| **Actual Negative** | **TN: 894** | FP: 6 |
| **Actual Positive** | FN: 19 | **TP: 81** |

---

## 3. Misclassification Deep-Dive

- **Total Misclassifications**: `25`
- **False Positives**: `6`
- **False Negatives**: `19`

---

## 4. Probability Calibration & Stress Testing

- **Calibration Status**: `Requires Calibration Adjustment`
- **Determinism Check**: `PASS`
- **Iterations Tested**: `50` (Zero variance observed)
