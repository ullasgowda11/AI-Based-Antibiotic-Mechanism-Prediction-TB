# INH MODEL C — LATE FUSION TRAINING REPORT

## A. Input verification
- CXR OOF count: 1572
- Genomic OOF count: 1572
- ID alignment: PASS (Identical condition_id sets)
- Target alignment: PASS (Zero mismatches)
- Patient ID alignment: PASS (Zero mismatches)
- Duplicate checks: PASS (0 duplicates)
- Missing checks: PASS (0 missing)
- NaN/Inf checks: PASS (0 NaN, 0 Inf in any probability)
- OOF contains only training conditions: PASS

## B. Logit transformation
- Epsilon: 1e-06
- Clipping: Probabilities clipped to [1e-06, 0.999999] before logit transform.
- Feature 1: logit(CXR probability)
- Feature 2: logit(Genomic probability)
- Post-logit NaN/Inf check: PASS

## C. Fusion training
- Model: Logistic Regression (L-BFGS-B via scipy.optimize)
- OOF row count: 1572
- C-grid: [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
- C-grid results:
  - C=0.001: Val AUC=0.9921 (converged=True)
  - C=0.01: Val AUC=0.9921 (converged=True)
  - C=0.1: Val AUC=0.9923 (converged=True)
  - C=1.0: Val AUC=0.9923 (converged=True)
  - C=10.0: Val AUC=0.9921 (converged=True)
  - C=100.0: Val AUC=0.9916 (converged=True)
- Selected C: 1.0 (Validation ROC-AUC: 0.9923)

## D. Final test evaluation (threshold=0.5, provisional research threshold, NOT clinically validated)
- ROC-AUC: 0.9751
- PR-AUC: 0.9778
- Accuracy: 0.9602
- Balanced Accuracy: 0.9612
- Precision: 0.9824
- Sensitivity: 0.9409
- Specificity: 0.9814
- F1: 0.9612
- Brier Score: 0.0581
- Log Loss: 0.2524
- Confusion Matrix: TN=211, FP=4, FN=14, TP=223
- Probability Stats:
  - Min: 0.1116
  - Max: 0.9363
  - Mean: 0.5305
  - Median: 0.5509
  - Std: 0.3212
  - 25th percentile: 0.2081
  - 75th percentile: 0.8622
  - count < 0.5: 225
  - count >= 0.5: 227

## E. Coefficients
- CXR logit coefficient: 0.078151
- Genomic logit coefficient: 0.449218
- Intercept: -0.007865
- Selected C: 1.0
(Coefficients represent the fitted meta-model relationship, NOT causal importance.)

## F. Model comparison (INH Test Set, N=452)
```
Metric               | Model A (CXR)   | Model B (Gen)   | Model C (Fus)  
----------------------------------------------------------------------
roc_auc              | 0.7443          | 0.9739          | 0.9751         
pr_auc               | 0.7731          | 0.9780          | 0.9778         
accuracy             | 0.6814          | 0.9602          | 0.9602         
balanced_accuracy    | 0.6856          | 0.9612          | 0.9612         
precision            | 0.7435          | 0.9824          | 0.9824         
sensitivity          | 0.5992          | 0.9409          | 0.9409         
specificity          | 0.7721          | 0.9814          | 0.9814         
f1                   | 0.6636          | 0.9612          | 0.9612         
brier                | 0.2283          | 0.0361          | 0.0581         
log_loss             | 0.7474          | 0.1516          | 0.2524         
```

## G. Leakage/integrity audit
- OOF training rows: 1572 (expected 1572)
- Duplicate condition_id in OOF: 0
- Missing training condition_id: 0
- Val/Test conditions in OOF: 0
- CXR and Genomic OOF IDs identical: True
- OOF targets identical: True
- Patient isolation: OOF predictions from Models A and B maintained strict 5-fold patient-level isolation.
- Validation isolation: Validation set used ONLY for selecting C. Test labels NOT used.
- Test isolation: Test set strictly held out until final evaluation.
- Artifact preservation: All Model A and Model B artifacts unchanged.
- Frozen RIF artifacts: UNCHANGED

## H. Limitations
- Discrimination: ROC-AUC and PR-AUC measure ranking discrimination only.
- Classification: The 0.5 threshold is a provisional research threshold and is NOT clinically validated.
- Formal calibration: While Brier Score and Log Loss are reported, formal clinical calibration
  (e.g., Platt scaling, isotonic regression, calibration curve analysis) has NOT been asserted.
  The probabilities should not be interpreted as clinically validated risk estimates.
