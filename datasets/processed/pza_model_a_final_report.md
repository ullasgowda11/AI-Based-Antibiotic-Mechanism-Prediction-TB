# PZA Model A — CXR ResNet-18 Model Training Report

## 1. Executive Summary
PZA (Pyrazinamide) Model A — CXR ResNet-18 has been trained and evaluated strictly according to the approved multimodal pipeline methodology:
- **Architecture**: Pretrained ResNet-18 with custom binary classification head (`nn.Linear(512, 1)`)
- **Patient-Level 5-Fold OOF Phase**: 644 conditions (644 unique patients), fully completed with patient-level isolation
- **Primary Model Training**: Trained from scratch on the full 644 training conditions, early-stopped on 94 validation conditions
- **Single-Pass Final Test Evaluation**: 168 untouched conditions

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Splits Summary
- **Total Conditions**: 906
- **Total Unique Patients**: 906
- **Training Partition**: 644 conditions (644 patients)
- **Validation Partition**: 94 conditions (94 patients)
- **Test Partition**: 168 conditions (168 patients)
- **Resistant / Sensitive Overall**: 409 (45.14%) / 497 (54.86%)
- **Patient Overlap between Partitions**: ZERO (Verified)

---

## 3. Five-Fold Patient-Level OOF Evaluation
- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Group**: `patient_id` | **Stratification**: PZA Resistance Target
- **Patient Isolation**: Verified 0 patient overlap across all 5 folds
- **Holdout Execution**: Strictly unseen during each fold's inner training and checkpoint selection

### Overall OOF Metrics (N = 644)
- **ROC-AUC**: **0.5682**
- **PR-AUC**: **0.4832**
- **Accuracy (0.5 threshold)**: 0.5466
- **Balanced Accuracy**: 0.5220
- **Sensitivity**: 0.2962
- **Specificity**: 0.7479
- **Precision**: 0.4857
- **F1-Score**: 0.3680
- **Brier Score**: 0.2800
- **Log Loss**: 0.8193
- **Confusion Matrix (0.5)**: TN=267, FP=90, FN=202, TP=85
- **Probability Range**: [0.0018, 0.9886]

---

## 4. Primary Model Training & Performance
- **Optimizer**: AdamW (`lr=1e-4`, `weight_decay=1e-5`)
- **Scheduler**: ReduceLROnPlateau (`factor=0.5`, `patience=1`)
- **Early Stopping**: Best validation ROC-AUC on global validation set (`patience=3`)
- **Best Primary Validation Epoch**: Epoch 1 (**Val ROC-AUC: 0.5968**)

### Final Validation Metrics (N = 94)
- **ROC-AUC**: **0.5968**
- **PR-AUC**: **0.5806**
- **Accuracy (0.5 threshold)**: 0.5319
- **Balanced Accuracy**: 0.5000
- **Sensitivity**: 0.0000
- **Specificity**: 1.0000
- **Precision**: 0.0000
- **F1-Score**: 0.0000
- **Brier Score**: 0.3065
- **Log Loss**: 0.8432
- **Confusion Matrix (0.5)**: TN=50, FP=0, FN=44, TP=0
- **Probability Range**: [0.0478, 0.4296]

### Untouched Test Set Metrics (N = 168)
- **ROC-AUC**: **0.6781**
- **PR-AUC**: **0.6042**
- **Accuracy (0.5 threshold)**: 0.5298
- **Balanced Accuracy**: 0.4953
- **Sensitivity**: 0.0128
- **Specificity**: 0.9778
- **Precision**: 0.3333
- **F1-Score**: 0.0247
- **Brier Score**: 0.2936
- **Log Loss**: 0.8026
- **Confusion Matrix (0.5)**: TN=88, FP=2, FN=77, TP=1
- **Probability Range**: [0.0545, 0.5604]

---

## 5. Artifact Locations
- **OOF Predictions**: [`pza_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_cxr_oof_preds.csv)
- **Primary Val Predictions**: [`pza_cxr_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_cxr_primary_val_preds.csv)
- **Primary Test Predictions**: [`pza_cxr_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_cxr_primary_test_preds.csv)
- **Primary Model Checkpoint (Results)**: [`primary_best.pt`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/checkpoints/primary_best.pt)
- **Primary Model Checkpoint (Backend)**: [`pza_resnet18_best.pt`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_resnet18_best.pt)
- **Fold Checkpoints**: [`datasets/processed/model_results/pza/checkpoints/`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/checkpoints/)
- **Training Log**: [`pza_cxr_training.log`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_cxr_training.log)

---

## 6. Protected Artifact Integrity Verification
- Verified 6 completed PZA OOF/fold artifacts: **100% UNCHANGED**
- Verified 184 protected artifacts across RIF, INH, EMB, and STR modules: **100% UNCHANGED**
- **Hash Mismatches**: **0 / 190 total checked files**

---

## 7. Scope Boundaries & Next Steps
- PZA Model A is **COMPLETED and FROZEN**.
- PZA Model B (Genomic XGBoost): **NOT STARTED**.
- PZA Model C (Late Fusion): **NOT STARTED**.

**Awaiting user instructions before starting PZA Model B.**
