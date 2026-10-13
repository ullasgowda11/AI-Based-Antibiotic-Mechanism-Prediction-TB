# INH MODEL B — OLD vs CORRECTED METHODOLOGY COMPARISON

## Exact Code Change
The only change made to `scratch/train_inh_genomics.py` was swapping the XGBoost early stopping metric in both the OOF loop and the Primary model loop.

**Old Code:**
```python
model = xgb.XGBClassifier(**params, eval_metric="auc", early_stopping_rounds=15, random_state=SEED)
```
**Corrected Code:**
```python
model = xgb.XGBClassifier(**params, eval_metric="logloss", early_stopping_rounds=15, random_state=SEED)
```

---

## Comparison of Results

| Metric / Attribute | Old Model (AUC-stopped) | Corrected Model (Logloss-stopped) |
|---|---|---|
| Early-stopping Metric | `auc` | `logloss` |
| Primary Validation AUC | 0.9860 | 0.9883 |
| Test Probability Min | 0.5431 | 0.0280 |
| Test Probability Max | 0.5971 | 0.9943 |
| Test Predictions < 0.5 | 0 | 225 |
| Test Predictions >= 0.5 | 452 | 227 |
| Test ROC-AUC | 0.9686 | 0.9739 |
| Test PR-AUC | 0.9639 | 0.9780 |
| Test Accuracy (at 0.5) | 0.5243 | 0.9602 |
| Test Balanced Accuracy | 0.5000 | 0.9612 |
| Test Precision | 0.5243 | 0.9824 |
| Test Sensitivity | 1.0000 | 0.9409 |
| Test Specificity | 0.0000 | 0.9814 |
| Test F1 | 0.6880 | 0.9612 |
| Brier Score | 0.2276 | 0.0361 |
| Log Loss | 0.6474 | 0.1516 |
| Confusion Matrix | TN=0, FP=215, FN=0, TP=237 | TN=211, FP=4, FN=14, TP=223 |

---

## Conclusion & Evaluation
The corrected methodology mathematically forces the XGBoost model to minimize probability errors, rather than stopping the moment perfectly-ranked trees are found. 

This resolved the probability-collapse problem immediately. The probabilities are now beautifully spread between 0.02 and 0.99, resulting in standard-threshold metrics jumping from a trivial ~52% to a massive **96% accuracy**. Brier score and log loss have both decreased dramatically, confirming the probabilities are far more calibrated. Ranking metrics (AUC) also slightly improved.

**The corrected Model B is now safe, interpretable, and ready to serve as a base model for Fusion Model C.**
