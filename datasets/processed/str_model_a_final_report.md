# STR Model A — CXR ResNet-18 Model Training Report

## 1. Executive Summary
STR (Streptomycin) Model A — CXR ResNet-18 has been trained and evaluated strictly according to the approved multimodal pipeline methodology:
- **Architecture**: Pretrained ResNet-18 with binary classification head (`nn.Linear(512, 1)`)
- **Patient-Level 5-Fold OOF training**: 680 conditions (679 unique patients)
- **Primary Model**: Trained on 680 training conditions, early-stopped on 110 validation conditions
- **Single-pass Final Test Evaluation**: 180 untouched conditions

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Splits Summary
- **Total Conditions**: 970
- **Total Unique Patients**: 969
- **Training Partition**: 680 conditions (679 patients)
- **Validation Partition**: 110 conditions (110 patients)
- **Test Partition**: 180 conditions (180 patients)
- **Resistant / Sensitive Overall**: 604 (62.27%) / 366 (37.73%)
- **Patient Overlap between Partitions**: ZERO (Verified)

---

## 3. Five-Fold Patient-Level OOF Methodology
- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Group**: `patient_id` | **Stratification**: STR Resistance Target
- **Patient Isolation**: Verified 0 patient overlap across all 5 folds
- **Inner Validation Isolation**: Fold-train split into inner-train and inner-val with zero patient leakage to outer holdout
- **Outer Holdout**: Strictly unseen during fold training and checkpoint selection

### Fold Summaries
- **Fold 1**: Train=543 rows, Holdout=137 rows | Best Epoch=3 | Best Inner Val AUC=0.7500 | Holdout AUC=0.5177
- **Fold 2**: Train=544 rows, Holdout=136 rows | Best Epoch=10 | Best Inner Val AUC=0.6359 | Holdout AUC=0.5985
- **Fold 3**: Train=545 rows, Holdout=135 rows | Best Epoch=3 | Best Inner Val AUC=0.6110 | Holdout AUC=0.6189
- **Fold 4**: Train=544 rows, Holdout=136 rows | Best Epoch=3 | Best Inner Val AUC=0.5444 | Holdout AUC=0.5649
- **Fold 5**: Train=544 rows, Holdout=136 rows | Best Epoch=2 | Best Inner Val AUC=0.6732 | Holdout AUC=0.5820

### Overall OOF Evaluation (N = 680)
- **ROC-AUC**: **0.5724**
- **PR-AUC**: **0.6835**
- **Accuracy (0.5 threshold)**: 0.6191
- **Balanced Accuracy**: 0.5247
- **Sensitivity**: 0.8814
- **Specificity**: 0.1680
- **Precision**: 0.6457
- **F1-Score**: 0.7453
- **Brier Score**: 0.2579
- **Log Loss**: 0.7763
- **Confusion Matrix (0.5)**: TN=42, FP=208, FN=51, TP=379
- **Probability Range**: [0.0083, 0.9995]

---

## 4. Primary Model Training & Performance
- **Optimizer**: AdamW (`lr=1e-4`, `weight_decay=1e-5`)
- **Scheduler**: ReduceLROnPlateau (`factor=0.5`, `patience=1`)
- **Early Stopping**: Best validation ROC-AUC on global validation set (`patience=3`)
- **Best Primary Validation Epoch**: 3 (**Val ROC-AUC: 0.6733**)

### Final Validation Metrics (N = 110)
- **ROC-AUC**: **0.6733**
- **PR-AUC**: **0.7714**
- **Accuracy (0.5 threshold)**: 0.6727
- **Balanced Accuracy**: 0.5987
- **Sensitivity**: 0.9118
- **Specificity**: 0.2857
- **Precision**: 0.6739
- **F1-Score**: 0.7750
- **Brier Score**: 0.2199
- **Log Loss**: 0.6317
- **Confusion Matrix (0.5)**: TN=12, FP=30, FN=6, TP=62
- **Probability Range**: [0.2081, 0.9120]

### Untouched Test Set Metrics (N = 180)
- **ROC-AUC**: **0.6376**
- **PR-AUC**: **0.7280**
- **Accuracy (0.5 threshold)**: 0.6000
- **Balanced Accuracy**: 0.5441
- **Sensitivity**: 0.8585
- **Specificity**: 0.2297
- **Precision**: 0.6149
- **F1-Score**: 0.7165
- **Brier Score**: 0.2459
- **Log Loss**: 0.6906
- **Confusion Matrix (0.5)**: TN=17, FP=57, FN=15, TP=91
- **Probability Range**: [0.1371, 0.9340]

---

## 5. Artifact Locations
- **OOF Predictions**: [`str_cxr_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_cxr_oof_preds.csv)
- **Primary Val Predictions**: [`str_cxr_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_cxr_primary_val_preds.csv)
- **Primary Test Predictions**: [`str_cxr_primary_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_cxr_primary_test_preds.csv)
- **Primary Model Checkpoint**: [`str_resnet18_best.pt`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_resnet18_best.pt)
- **Fold Checkpoints**: [`datasets/processed/model_results/str/checkpoints/`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/checkpoints/)
- **Training Log**: [`str_cxr_training.log`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_cxr_training.log)

---

## 6. Protected Artifact Integrity Verification
- Verified 45 protected artifacts across RIF, INH, and EMB modules.
- **Hash Mismatches**: **0 / 45** (100% UNCHANGED).

---

## 7. Scope Boundaries & Next Steps
- STR Model A is **COMPLETED and FROZEN**.
- STR Model B (Genomic XGBoost): **NOT STARTED**.
- STR Model C (Late Fusion): **NOT STARTED**.
- PZA Pipeline: **NOT STARTED**.

**Awaiting user instructions before starting STR Model B.**
