# EMB MODEL A — CXR RESNET-18 TRAINING REPORT

## 1. Dataset & Splits
- Total conditions: 2172
- Train split: 1505 conditions
- Validation split: 224 conditions
- Test split: 443 conditions

## 2. 5-Fold OOF Methodology
- Split: StratifiedGroupKFold(n_splits=5, group=patient_id)
- Patient Isolation: Verified. 0 patient overlap between fold-train and outer-holdout.
- Inner Validation Isolation: Verified. 0 patient overlap between inner-train, inner-val, and outer-holdout.
- Checkpoint Selection: Best validation ROC-AUC on inner-validation fold. Outer holdout untouched.
- OOF Completeness: 1505 rows exactly matched to training split. 0 missing. 0 duplicates.

## 3. Primary Model Training
- Architecture: ResNet-18 (ImageNet pretrained weights)
- Input: 224x224 RGB CXR
- Loss: BCEWithLogitsLoss
- Optimizer: AdamW (LR=1e-4)
- Early Stopping: Best validation ROC-AUC on global validation set (patience=3)
- Primary Best Val ROC-AUC: 0.7073

## 4. Final Test Results (N=443)
- ROC-AUC: 0.7396
- PR-AUC: 0.5564
- Accuracy: 0.7246
- Balanced Accuracy: 0.6529
- Precision: 0.5766
- Sensitivity: 0.4604
- Specificity: 0.8454
- F1: 0.5120
- Brier Score: 0.1863
- Log Loss: 0.5551
- Confusion Matrix: TN=257, FP=47, FN=75, TP=64

## 5. Artifacts
- Checkpoints: `datasets/processed/model_results/emb/checkpoints/` (primary_best.pt, fold_1_best.pt to fold_5_best.pt)
- OOF Preds: `datasets/processed/model_results/emb/emb_cxr_oof_preds.csv`
- Val Preds: `datasets/processed/model_results/emb/emb_cxr_primary_val_preds.csv`
- Test Preds: `datasets/processed/model_results/emb/emb_cxr_primary_test_preds.csv`

## 6. Integrity
- Protected INH and RIF artifacts: Verified unchanged via MD5 hashes.

## 7. Limitations
- The 0.5 classification threshold is a provisional research threshold and is NOT clinically validated.
- Formal clinical calibration has NOT been performed.
- This is a research prototype, NOT a clinical diagnostic or treatment recommendation system.
