# MODEL TRAINING IMPLEMENTATION PLAN
## AI-Based Multimodal Antibiotic Susceptibility Prediction for Tuberculosis (TB Portals Cohort)

**Document Version**: 1.0  
**Date**: September 2026  
**Status**: APPROVED SPECIFICATION — READY FOR IMPLEMENTATION  
**Primary Target**: `dst_pheno_rifampicin` (Phenotypic Culture DST: Resistant `R` vs Sensitive `S`)  
**Dataset Cohort Size**: 2,284 Conditions (2,283 Unique Patients)  
**Data Splits**: Train = 1,598 conditions (70%), Validation = 229 conditions (10%), Test = 457 conditions (20%) — Zero Patient Overlap  

---

## 1. EXECUTIVE OVERVIEW & SCIENTIFIC OBJECTIVES

This document specifies the exact engineering and methodological plan for training, validating, and evaluating machine learning models to predict culture-based phenotypic Rifampicin resistance in *Mycobacterium tuberculosis* using Chest X-Rays (CXR) and Whole Genome Sequencing (WGS) features.

### Core Experiments
1. **EXP-01 (Model A - CXR Only)**: ResNet-18 convolutional neural network predicting Rifampicin DST directly from 224x224 chest radiograph images.
2. **EXP-02A (Model B1 - Raw Genomics Primary)**: Gradient-boosted decision tree (XGBoost) predicting Rifampicin DST from raw strain lineages, parsed gene mutation profiles, and baseline demographics (`wgs_rifampicin` strictly excluded).
3. **EXP-02B (Model B2 - Genotype Call Benchmark)**: XGBoost model incorporating the automated bioinformatic call `wgs_rifampicin` alongside raw features as a standalone benchmark comparator.
4. **EXP-03 (Model C1 - PRIMARY Multimodal Fusion)**: Late probability fusion meta-learner combining out-of-fold / validation logits from EXP-01 (CXR) and EXP-02A (Raw Genomics).
5. **EXP-03B (Model C2 - Secondary Early Fusion)**: Joint neural network head concatenating ResNet-18 image embeddings (512-dim) with dense genomic feature projections (exploratory secondary experiment).

---

## 2. STRICT LEAKAGE PREVENTION & SCIENTIFIC SAFEGUARDS

To uphold strict scientific integrity and avoid data contamination:

1. **Target Feature Isolation**:
   - `dst_pheno_rifampicin` is used **EXCLUSIVELY** as the target label ($R=1, S=0$).
   - All other drug DST labels (`dst_pheno_*`) are **STRICTLY EXCLUDED** from model input features.
2. **Clinical Metadata Leakage Protection**:
   - `type_of_resistance` (clinical category from imaging metadata) is **EXCLUDED**.
   - `genomic_drug_resistance_type` (WGS bioinformatic summary) is **EXCLUDED**.
   - `outcome` and `treatment_outcome` (downstream post-treatment results) are **EXCLUDED**.
   - `patient_id` and `condition_id` are used **ONLY** for patient grouping and tracking, never as feature inputs.
3. **Isolation of `wgs_rifampicin`**:
   - `wgs_rifampicin` bioinformatic call is **STRICTLY EXCLUDED** from EXP-01, EXP-02A, and EXP-03.
   - `wgs_rifampicin` is included **ONLY** in EXP-02B as a standalone benchmark comparator.
4. **Split Integrity Safeguards**:
   - The existing patient-grouped train (1,598), validation (229), and test (457) splits in `datasets/processed/splits.csv` and `genomic_features.csv` will be used **WITHOUT MODIFICATION**.
   - Preprocessing transformers (e.g., standard scalers, imputation) must be fit **SOLELY on the Train set** and applied to Validation and Test sets without refitting.
   - Hyperparameter selection and model selection will be conducted **EXCLUSIVELY using Train and Validation sets**.
   - The Test set (457 conditions) will remain **COMPLETELY UNTOUCHED** until the single final evaluation run.
5. **No Scope Creep**:
   - No addition of Mechanism of Action (MoA), metabolomics, or sputum microscopy.
   - No re-extraction or modification of DICOM archives.

---

## 3. DATA PROCESSING & PREPROCESSING SPECIFICATION

### 3.1 CXR Modality Preprocessing (`EXP-01` & `EXP-03`)
- **Input Source**: Pre-extracted 224x224 RGB PNG images located in `datasets/processed/cxr/`.
- **Normalization**: Pixel values rescaled to $[0, 1]$, then standardized using ImageNet mean ($\mu = [0.485, 0.456, 0.406]$) and standard deviation ($\sigma = [0.229, 0.224, 0.225]$).
- **Data Augmentation (Train Set Only)**:
  - Random Horizontal Flip ($p = 0.5$)
  - Random Rotation ($\pm 10^\circ$)
  - Color Jitter (Brightness $\pm 0.1$, Contrast $\pm 0.1$)
- **Validation/Test Transform**: Center cropping / deterministic resize and normalization only (no augmentations).

### 3.2 Genomic Modality Preprocessing (`EXP-02A`, `EXP-02B`, `EXP-03`)
- **Input Source**: `datasets/processed/genomic_features.csv` (36 predictor features for EXP-02A) and `genomic_features_benchmark.csv` (for EXP-02B).
- **Predictor Categories**:
  - One-hot encoded strain lineages (`lin_lineage2`, `lin_lineage4`, `lin_lineage3`, `lin_La1`, `lin_La2`, etc.)
  - Binary mutation indicators for top genes (`mut_gene_rpob`, `mut_gene_katg`, `mut_gene_pnca`, `mut_gene_embb`, `mut_gene_gyra`, `mut_gene_inha`, etc.)
  - Sequencing run metadata (`n_genomic_specimens`, `n_sequencing_runs`)
  - Demographics (`age_of_onset`, `sex_Female`, `sex_Male`)
- **Scaling**: Continuous features (`age_of_onset`, specimen counts) standard-scaled ($\mu=0, \sigma=1$) fit strictly on the Train set. Binary features passed directly.

---

## 4. DETAILED MODEL ARCHITECTURES

### 4.1 EXP-01: Model A (CXR Deep Learning Pipeline)
- **Backbone**: **ResNet-18** pre-trained on ImageNet.
- **Classification Head**: Global Average Pooling $\rightarrow$ Dropout ($p=0.3$) $\rightarrow$ Linear Layer ($512 \rightarrow 1$).
- **Loss Function**: Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`).
- **Optimizer**: AdamW (Learning Rate: $1 \times 10^{-4}$, Weight Decay: $1 \times 10^{-4}$).
- **Scheduler**: Cosine Annealing LR scheduler or ReduceLROnPlateau (patience=5, factor=0.5).
- **Batch Size**: 32.
- **Epochs**: Up to 50 epochs with Early Stopping (patience=10 based on Validation ROC-AUC).

### 4.2 EXP-02A: Model B1 (Raw Genomics XGBoost Pipeline)
- **Algorithm**: **XGBoost Classifier** (`xgboost.XGBClassifier`).
- **Input Features**: 36 biological mutation, lineage, and demographic features (`wgs_rifampicin` excluded).
- **Objective Function**: `binary:logistic`.
- **Hyperparameter Grid Search (Tuned on Validation Set)**:
  - `max_depth`: $[3, 4, 5, 6]$
  - `learning_rate`: $[0.01, 0.03, 0.05, 0.1]$
  - `n_estimators`: $[100, 200, 300]$
  - `subsample`: $[0.7, 0.8, 0.9]$
  - `colsample_bytree`: $[0.7, 0.8, 0.9]$
  - `scale_pos_weight`: $1.0$ (due to balanced target distribution: 53.1% R / 46.9% S in train).
- **Early Stopping**: 20 rounds evaluated on Validation logloss/ROC-AUC.

### 4.3 EXP-02B: Model B2 (Genotype Call Benchmark Pipeline)
- **Algorithm**: **XGBoost Classifier**.
- **Input Features**: 36 raw genomic features + dummy encoded `wgs_rif_call` indicators.
- **Tuning Strategy**: Identical search space to EXP-02A evaluated on Validation set to allow direct comparison of incremental diagnostic value of bioinformatic call versus raw mutation markers.

### 4.4 EXP-03A: Model C1 (PRIMARY Multimodal Late Probability Fusion)
- **Architecture**: **Logistic Regression Meta-Learner** / Weighted Probability Stacking.
- **Meta-Features**: Out-of-fold (or validation) predicted logits/probabilities from EXP-01 ($\hat{y}_{\text{CXR}}$) and EXP-02A ($\hat{y}_{\text{Genomics}}$).
- **Formulation**:
  $$\hat{p}_{\text{multimodal}} = \sigma \left( w_1 \cdot \text{logit}(\hat{p}_{\text{CXR}}) + w_2 \cdot \text{logit}(\hat{p}_{\text{Genomics}}) + b \right)$$
- **Regularization**: $L_2$ penalty tuned via cross-validation / validation set performance.
- **Rationale**: Extreme parameter efficiency ($<5$ parameters to estimate), providing robust regularization and preventing multimodal overfitting on $N=2,284$ samples.

### 4.5 EXP-03B: Model C2 (Secondary Early Feature Fusion)
- **Architecture**: Dual-branch PyTorch Neural Network.
  - Branch 1 (CXR): ResNet-18 bottleneck feature extractor (512-dim).
  - Branch 2 (Genomics): 2-layer MLP projection head ($36 \rightarrow 128 \rightarrow 64$-dim).
  - Fusion Layer: Concatenation of embeddings ($512 + 64 = 576$-dim) $\rightarrow$ Dropout ($p=0.4$) $\rightarrow$ Linear ($576 \rightarrow 64$) $\rightarrow$ ReLU $\rightarrow$ Output Linear ($64 \rightarrow 1$).
- **Loss Function**: `BCEWithLogitsLoss`.
- **Training**: End-to-end training with differential learning rates ($1 \times 10^{-5}$ for backbone, $1 \times 10^{-3}$ for fusion head).

---

## 5. EXPERIMENT MATRIX & MODALITY COMPARISON

| Exp ID | Experiment Name | Modality Inputs | Excluded Features | Model Architecture | Fusion Type | Primary Evaluation Metric |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-01** | CXR Only (Model A) | Rescaled 224x224 CXR PNGs | Genomics, WGS calls, clinical metadata | ResNet-18 (ImageNet Pretrained) | None (Single Modality) | ROC-AUC |
| **EXP-02A** | Raw Genomics Primary (Model B1) | Strain Lineages + Gene Mutations + Demographics | `wgs_rifampicin`, clinical metadata, CXR | XGBoost Classifier | None (Single Modality) | ROC-AUC |
| **EXP-02B** | Genotype Call Benchmark (Model B2) | Raw Genomics + `wgs_rifampicin` Call | Clinical metadata, CXR | XGBoost Classifier | Feature-level Benchmark | ROC-AUC |
| **EXP-03A** | **PRIMARY Multimodal Fusion (Model C1)** | CXR Logits (EXP-01) + Genomic Logits (EXP-02A) | `wgs_rifampicin`, clinical metadata | Logistic Meta-Learner | **Late Probability Fusion** | **ROC-AUC** |
| **EXP-03B** | Secondary Multimodal Fusion (Model C2) | ResNet Image Embedding + Genomic Projection Vector | `wgs_rifampicin`, clinical metadata | Joint PyTorch MLP | Early Feature Concatenation | ROC-AUC |

---

## 6. EVALUATION METRICS & STATISTICAL RIGOR

### 6.1 Comprehensive Metric Suite
Every model will be evaluated on the held-out test set ($N = 457$) across 9 quantitative metrics:

1. **ROC-AUC**: Area Under the Receiver Operating Characteristic Curve (Primary Discriminatory Metric).
2. **PR-AUC**: Area Under the Precision-Recall Curve.
3. **Sensitivity (Recall)**: $\text{TP} / (\text{TP} + \text{FN})$ (Resistant class sensitivity).
4. **Specificity**: $\text{TN} / (\text{TN} + \text{FP})$ (Sensitive class specificity).
5. **Precision**: $\text{TP} / (\text{TP} + \text{FP})$.
6. **F1-Score**: $2 \cdot \frac{\text{Precision} \cdot \text{Sensitivity}}{\text{Precision} + \text{Sensitivity}}$.
7. **Balanced Accuracy**: $\frac{1}{2} (\text{Sensitivity} + \text{Specificity})$.
8. **Overall Accuracy**: $(\text{TP} + \text{TN}) / N$.
9. **Confusion Matrix**: Absolute counts of TP, FP, TN, FN.

### 6.2 Statistical Confidence Intervals
- **Methodology**: 1,000 non-parametric bootstrap samples drawn with replacement from the Test set ($N = 457$).
- **Reporting**: 95% Confidence Intervals calculated via the percentile method ($2.5^{\text{th}}$ and $97.5^{\text{th}}$ percentiles) for ROC-AUC, PR-AUC, F1-Score, and Balanced Accuracy.

---

## 7. EXPLAINABILITY (XAI) PLAN (TO BE EXECUTED AFTER MODEL VALIDATION)

Explainability analysis will be generated post-training for all primary model components:

1. **CXR Visual Explainability (Grad-CAM)**:
   - Apply Grad-CAM to the final convolutional layer (`layer4`) of ResNet-18 (EXP-01).
   - Generate diagnostic heatmaps superimposed on CXR images to identify visual attention regions.
   - *Scientific Note*: Heatmaps highlight model-associated visual patterns and are non-causal regarding bacterial mutation dynamics.
2. **Genomic Feature Explainability (TreeSHAP)**:
   - Compute TreeSHAP values for EXP-02A to rank relative feature importances of individual gene mutations (`rpoB`, `katG`, `pncA`, etc.) and strain lineages.
   - Plot summary SHAP bar plots and dependency plots for top 15 features.
3. **Multimodal Fusion Weighting**:
   - Analyze meta-learner coefficient weights ($w_1$ for CXR vs $w_2$ for Genomics) in EXP-03A to quantify modality contribution to final probability outputs.

---

## 8. REPRODUCIBILITY, ARTIFACTS & LOGGING STRUCTURE

### 8.1 Random Seeds & Determinism
- Fixed global random seed = `42` across Python `random`, `numpy`, `torch`, `xgboost`, and `scikit-learn`.
- PyTorch backend settings: `torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`.

### 8.2 File Organization & Artifact Directories
```
backend/
├── models/
│   └── checkpoints/
│       ├── exp01_resnet18_best.pt
│       ├── exp02a_xgboost_best.json
│       ├── exp02b_xgboost_benchmark.json
│       ├── exp03a_late_fusion_meta.joblib
│       └── exp03b_early_fusion_best.pt
├── logs/
│   ├── exp01_cxr_training.log
│   ├── exp02a_genomics_training.log
│   ├── exp02b_benchmark_training.log
│   ├── exp03a_late_fusion_training.log
│   └── exp03b_early_fusion_training.log
└── results/
    ├── experiment_comparison_table.csv
    ├── test_metrics_summary.json
    ├── confusion_matrices.png
    ├── roc_curves_comparison.png
    └── pr_curves_comparison.png
```

---

## 9. IMPLEMENTATION CHECKLIST & NEXT STEPS

- [x] Data preparation and cohort selection complete ($N=2,284$).
- [x] Zero patient overlap train/val/test split verified (`splits.csv`).
- [x] Feature leakage audit and strict isolation rules established.
- [x] Model training implementation plan drafted and submitted for user review.
- [ ] **AWAIT USER APPROVAL OF IMPLEMENTATION PLAN**.
- [ ] Implement training script for EXP-01 (CXR ResNet-18).
- [ ] Implement training script for EXP-02A (Raw Genomics XGBoost) and EXP-02B (Benchmark).
- [ ] Implement training script for EXP-03A (Late Fusion Meta-Learner) and EXP-03B (Early Fusion).
- [ ] Perform unified evaluation on held-out test set with bootstrap 95% CIs.
- [ ] Execute XAI pipeline (Grad-CAM, SHAP, Fusion Weights).
- [ ] Generate final results report and comparison visualizations.
