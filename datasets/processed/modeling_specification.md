# FINAL MODELING SPECIFICATION
## AI-Based Multimodal Antibiotic Susceptibility Prediction for Tuberculosis (TB Portals Cohort)

**Document Version**: 1.1 (Scientific Corrections Applied)  
**Date**: March 2025 Data / September 2026 Audit  
**Input Dataset**: [`datasets/processed/master_cohort.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/master_cohort.csv) (14,851 conditions, 81 columns)  
**Primary Target**: `dst_pheno_rifampicin` (Culture-Based Phenotypic DST: Resistant vs Sensitive)  
**Final Eligible Multimodal Cohort**: 2,284 Conditions (2,283 Unique Patients)

---

## 1. COHORT PROGRESSION & TARGET DEFINITION

### 1.1 Cohort Progression Breakdown
The cohort selection follows a strictly verified 3-stage funnel:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Original Linked Multimodal Cohort                                        │
│    Conditions with linked CXR + Genomics + DST metadata    N = 3,079         │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼ Quality & Modality Filter (cxr_outlier == 'normal')
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. Usable Imaging Cohort                                                    │
│    Conditions with >= 1 non-outlier chest radiograph       N = 2,423 (78.7%) │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼ Phenotypic Label Filter (dst_pheno_rifampicin in [R, S])
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Final Eligible Multimodal Cohort                                         │
│    Complete Usable CXR + Usable Genomics + Valid Phenotypic N = 2,284 (74.2%) │
│    Rifampicin DST (1,184 Resistant / 1,100 Sensitive)                      │
└─────────────────────────────────────────────────────────────────────────────┘
```

1. **Stage 1 (Linked Cohort, $N = 3,079$)**: Original master cohort conditions possessing linked metadata across CXR imaging, genomic sequencing, and DST records.
2. **Stage 2 (Usable Imaging Cohort, $N = 2,423$)**: Conditions with at least one non-outlier chest radiograph (`cxr_outlier == 'normal'`) after quality and chest-modality filtering.
3. **Stage 3 (Final Eligible Multimodal Cohort, $N = 2,284$)**: Conditions possessing complete usable CXR, usable genomic metadata, and a valid phenotypic culture DST call (`R` or `S`) for Rifampicin.

---

### 1.2 Target Definition & Phenotypic DST Methodology
* **Primary Ground Truth Target**: Culture-based phenotypic Drug Susceptibility Testing (`dst_pheno_rifampicin`).
  * `R` (Resistant): Class 1 ($N = 1,184$, 51.8%)
  * `S` (Sensitive): Class 0 ($N = 1,100$, 48.2%)
* **Phenotypic DST Data Source**: Phenotypic DST results recorded from culture-based laboratory methods represented in the TB Portals dataset (e.g., BactEC liquid culture, Lowenstein-Jensen solid culture, and MGIT assays).
* **DST Method Clarification**: Rapid molecular tests (such as GeneXpert MTB/RIF) are nucleic acid amplification assays rather than culture-based phenotypic DST methods. The target variable in this study represents the culture-based phenotypic DST ground truth recorded in the TB Portals Sequenced DST database.
* **Explicit Target Exclusions**:
  * `type_of_resistance` (clinical category from imaging metadata) is **NOT** used as a target.
  * WGS bioinformatic calls (`wgs_rifampicin`) are **NOT** used as the ground truth target.

---

## 2. EXPERIMENTAL BRANCHES & MODEL COMPARISON

The project establishes three experimental branches to test whether combining radiology and genomics improves phenotypic resistance prediction compared to single-modality baselines:

```
                               ┌──────────────────────────────────────────────┐
                               │  Final Eligible Cohort (N = 2,284)            │
                               │  Split by patient_id (70% / 10% / 20%)       │
                               └──────────────────────┬───────────────────────┘
                                                      │
         ┌────────────────────────────────────────────┼────────────────────────────────────────────┐
         │                                            │                                            │
         ▼                                            ▼                                            ▼
┌─────────────────────────┐              ┌─────────────────────────┐              ┌─────────────────────────┐
│       MODEL A           │              │       MODEL B1          │              │       MODEL C1          │
│   (CXR Modality Only)   │              │ (Raw Genomics Modality) │              │(PRIMARY Multimodal Fusion)│
│                         │              │                         │              │                         │
│ CXR Image → ResNet-18   │              │ Lineage + Mutations →   │              │ Late Probability        │
│ → P(Rifampicin R)       │              │ XGBoost Classifier      │              │ Meta-Learner Ensemble   │
└─────────────────────────┘              └─────────────────────────┘              └─────────────────────────┘
                                                      │                                        │
                                                      ▼ Benchmark                              ▼ Secondary / Optional
                                         ┌─────────────────────────┐              ┌─────────────────────────┐
                                         │       MODEL B2          │              │       MODEL C2          │
                                         │(Genotype Call Benchmark)│              │  (Early Feature Fusion) │
                                         │ Raw Gen + wgs_rif call  │              │ Bottleneck Embedding    │
                                         │ → XGBoost Classifier    │              │ Concatenation Head      │
                                         └─────────────────────────┘              └─────────────────────────┘
```

1. **Model A (CXR Only)**: Evaluates structural radiological image features for predicting phenotypic Rifampicin DST.
2. **Model B1 (Raw Genomics Only — Primary Genomic Model)**: Predicts phenotypic DST using biological lineage and raw gene mutation profiles. (`wgs_rifampicin` is **EXCLUDED** from Model B1).
3. **Model B2 (Genotype Call Benchmark — Standalone Comparator)**: Includes the automated WGS bioinformatic call `wgs_rifampicin` alongside raw genomic features as a standalone benchmark to compare model performance against routine bioinformatic pipeline calls.
4. **Model C1 (CXR + Raw Genomics Late Fusion — PRIMARY Multimodal Model)**: Combines predicted probability outputs from Model A and Model B1 using a late-fusion meta-learner (e.g., Logistic Regression / Weighted Probability Ensemble).
5. **Model C2 (CXR + Raw Genomics Early Feature Fusion — SECONDARY / OPTIONAL)**: Concatenates ResNet-18 image feature embeddings with dense genomic embeddings into a joint neural network head. Retained as a secondary experiment due to higher risk of overfitting given $N = 2,284$.

---

## 3. GENOMIC FEATURE LEAKAGE AUDIT & `wgs_rifampicin` REGULATION

### 3.1 Strict Isolation of `wgs_rifampicin`
* **Primary Raw-Genomics Model (Model B1)**: `wgs_rifampicin` is **STRICTLY EXCLUDED**. Model B1 relies solely on raw biological inputs: strain lineage (`genomic_main_lineage`, `genomic_sub_lineage`) and parsed high-confidence gene mutation indicators (`rpoB`, `katG`, `pncA`, `embB`, `gyrA`, etc.).
* **Primary Multimodal Model (Model C1 / C2)**: `wgs_rifampicin` is **STRICTLY EXCLUDED**. Multimodal fusion combines CXR images with Model B1 raw genomic features.
* **Genotype Benchmark Model (Model B2 Only)**: `wgs_rifampicin` is included exclusively in EXP-02B to evaluate sequence-call accuracy against culture DST.

### 3.2 Feature Classification & Leakage Audit Matrix

| Feature / Column Name | Data Domain | Leakage Status | Decision | Scientific Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `dst_pheno_rifampicin` | DST Label | **PRIMARY TARGET** | **Target Label** | Culture-based phenotypic DST ground truth (R vs S). Excluded from inputs. |
| `dst_pheno_isoniazid`, `dst_pheno_ethambutol` | DST Label | **SECONDARY TARGET** | **Excluded from Features** | Phenotypic DST labels for secondary experiments. Excluded to prevent cross-drug label leakage. |
| `dst_pheno_*` (all other 24 drugs) | DST Label | **DIRECT LEAKAGE** | **EXCLUDED** | Culture DST results for other drugs. Excluded to prevent clinical assay metadata leakage. |
| `genomic_drug_resistance_type` | Genomics Summary | **DIRECT LEAKAGE** | **EXCLUDED** | WGS pipeline summary (MDR-TB, Pre-XDR-TB, Sensitive). MDR-TB by definition implies Rifampicin resistance; causes 100% target leakage. |
| `type_of_resistance` | Imaging Metadata | **INDIRECT LEAKAGE** | **EXCLUDED** | Clinical classification (Sensitive, MDR, XDR) from imaging records derived from culture DST results. |
| `outcome`, `treatment_outcome` | Clinical Outcome | **TEMPORAL LEAKAGE** | **EXCLUDED** | Post-treatment clinical outcome (Cured, Died, Failure). Temporally downstream of baseline susceptibility testing. |
| `wgs_rifampicin` | WGS Call | **BENCHMARK ONLY** | **EXCLUDED from Primary; EXP-02B Only** | Automated WGS bioinformatic call for Rifampicin. Excluded from primary models B1 and C1/C2. Included ONLY in standalone benchmark EXP-02B. |
| `wgs_*` (other 19 drugs) | WGS Call | **LEGITIMATE FEATURE** | **INCLUDED (MODEL B1)** | Sequence-derived calls for non-Rifampicin drugs. Independent of Rifampicin phenotypic DST. |
| `genomic_main_lineage`, `genomic_sub_lineage` | Raw Genomics | **LEGITIMATE FEATURE** | **INCLUDED (MODEL B1)** | Biological strain lineage (Lineage 2 Beijing, Lineage 4 Euro-American, etc.). |
| `gene_snp_mutations` | Raw Genomics | **LEGITIMATE FEATURE** | **INCLUDED (MODEL B1)** | Multi-gene mutation strings (`rpoB`, `katG`, `pncA`, `embB`, `gyrA`, etc.). One-hot encoded per named mutation. |
| `age_of_onset`, `patient_sex` | Demographic | **LEGITIMATE FEATURE** | **INCLUDED (ALL)** | Baseline patient clinical demographics. |
| `patient_id`, `condition_id` | Linkage Metadata | **IDENTIFIER** | **GROUPING ONLY** | Used exclusively for patient-grouped data splitting. |

---

## 4. CXR INPUT SPECIFICATION & SELECTION RULE

### 4.1 Cohort Image Filtering & Selection Rule
Images are selected according to the following **reproducible 4-step selection rule**:

1. **Quality Outlier Filter**: Include ONLY imaging series where `cxr_outlier == 'normal'`. (Excludes 24.2% unusable outlier/corrupted series).
2. **Modality Selection**: Filter for chest radiograph modalities in priority order: `XC` (Chest X-Ray) $\rightarrow$ `CR` (Computed Radiography) $\rightarrow$ `DX` (Digital Radiography). Exclude `XA` (fluoroscopy) and `RG`.
3. **Study Chronology Rule**: For conditions with multiple longitudinal imaging studies (mean = 1.25 studies/condition), select the **first chronological study** (`study_date` / earliest `imagingstudy_id`).
4. **Single-Image Determinism**: Select the first `series_instance_content_url` relative DICOM path within the selected study:
   `format: patient_id / StudyInstanceUID / SeriesInstanceUID / SOPInstanceUID.dcm`

### 4.2 Eligible CXR Count
Applying this rule yields exactly **2,423 conditions** with usable chest radiographs, of which **2,284 conditions** have valid phenotypic Rifampicin DST ground truth.

---

## 5. DATA SPLITTING & PATIENT GROUPING

### 5.1 Patient-Level Leakage Prevention
The eligible cohort contains 2,284 conditions representing 2,283 unique patients (1 patient has 2 condition episodes). 

* **Mandatory Split Rule**: Data MUST be split at the `patient_id` level using `GroupShuffleSplit` or `GroupKFold`.
* **Zero-Overlap Constraint**: $\text{Patients}(\text{Train}) \cap \text{Patients}(\text{Val}) = \emptyset$, $\text{Patients}(\text{Train}) \cap \text{Patients}(\text{Test}) = \emptyset$, $\text{Patients}(\text{Val}) \cap \text{Patients}(\text{Test}) = \emptyset$.

### 5.2 Split Proportions & Sample Counts (`random_state = 42`)

| Split Set | Ratio | Patient Count | Condition Count | Resistant (`R`) | Sensitive (`S`) | Class Balance (% R) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Train Set** | 70% | 1,597 | 1,598 | 849 | 749 | 53.1% |
| **Validation Set** | 10% | 229 | 229 | 117 | 112 | 51.1% |
| **Test Set** | 20% | 457 | 457 | 218 | 239 | 47.7% |
| **Total Cohort** | 100% | 2,283 | 2,284 | 1,184 | 1,100 | 51.8% |

---

## 6. BASELINE MODELS & MULTIMODAL FUSION HIERARCHY

### 6.1 Model A (CXR Architecture)
* **Architecture**: **ResNet-18** / **EfficientNet-B0** pre-trained on ImageNet.
* **Input Preprocessing**: DICOM windowing/normalization to $224 \times 224 \times 3$, random rotation ($\pm 10^\circ$), horizontal flip ($p=0.5$), contrast jittering.
* **Loss Function**: Binary Cross-Entropy with Logits Loss (`BCEWithLogitsLoss`).

### 6.2 Model B1 (Raw Genomics Architecture)
* **Architecture**: **XGBoost Classifier** / **LightGBM**.
* **Features**: One-hot encoded strain lineage + binary indicators for high-confidence gene mutations (`rpoB`, `katG`, `pncA`, `embB`, `gyrA`, etc.) + patient demographics.

### 6.3 Multimodal Fusion Hierarchy
1. **PRIMARY MULTIMODAL FUSION: Late Probability Fusion (Model C1 / EXP-03A)**:
   $$\hat{p}_{\text{multimodal}} = \sigma \left( w_1 \cdot \text{logit}(P_{\text{CXR}}) + w_2 \cdot \text{logit}(P_{\text{Genomics}}) + b \right)$$
   * **Rationale**: Late probability fusion operates on calibrated probability scores from independently trained single-modality models. With $N = 2,284$ conditions, late fusion severely reduces parameters to optimize, providing strong regularization and low overfitting risk.
2. **SECONDARY / OPTIONAL FUSION: Early Feature Concatenation (Model C2 / EXP-03B)**:
   * Concatenates 512-dim embedding from ResNet-18 bottleneck with dense genomic embedding through a joint projection MLP.
   * **Cautionary Note**: Feature-level early fusion introduces additional trainable parameters across modalities and is treated as a secondary exploratory baseline due to overfitting risk on $N = 2,284$ samples.

---

## 7. EVALUATION METRICS

### 7.1 Primary Metric
* **ROC-AUC (Area Under the Receiver Operating Characteristic Curve)**: Primary threshold-agnostic metric for evaluating overall diagnostic discrimination.

### 7.2 Secondary Metrics
* **Balanced Accuracy**: $\frac{1}{2} (\text{Sensitivity} + \text{Specificity})$.
* **F1-Score**: Harmonic mean of Precision and Recall for the Resistant (`R`) class.
* **Sensitivity / Recall (Resistant Class)**: Proportion of true resistant cases correctly identified.
* **Specificity (Sensitive Class)**: Proportion of true sensitive cases correctly identified.
* **PR-AUC**: Area Under Precision-Recall Curve.
* **Confusion Matrix**: Absolute counts of TP, FP, TN, FN.

---

## 8. EXPERIMENT MATRIX

| Exp ID | Experiment Name | Inputs | Target Label | Sample Count | Model Architecture | Primary Metric |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-01** | Model A (CXR Only) | First Normal CXR Image | `dst_pheno_rifampicin` | 2,284 | ResNet-18 | ROC-AUC |
| **EXP-02A** | Model B1 (Raw Genomics Primary) | Lineage + Gene Mutations | `dst_pheno_rifampicin` | 2,284 | XGBoost | ROC-AUC |
| **EXP-02B** | Model B2 (WGS Call Benchmark) | Raw Genomics + `wgs_rif` Call | `dst_pheno_rifampicin` | 2,284 | XGBoost | ROC-AUC |
| **EXP-03A** | **Model C1 (PRIMARY Late Fusion)** | CXR Prob + Raw Gen Prob | `dst_pheno_rifampicin` | 2,284 | Logistic Meta-Learner | ROC-AUC |
| **EXP-03B** | Model C2 (Secondary Early Fusion) | ResNet Vector + Gen Dense Vector | `dst_pheno_rifampicin` | 2,284 | PyTorch Joint MLP | ROC-AUC |
| **EXP-04** | Secondary: Isoniazid | CXR + Raw Genomics | `dst_pheno_isoniazid` | 2,260 | ResNet-18 + XGBoost (Late) | ROC-AUC |
| **EXP-05** | Secondary: Ethambutol | CXR + Raw Genomics | `dst_pheno_ethambutol` | 2,168 | ResNet-18 + XGBoost (Late) | ROC-AUC |

---

## 9. EXPLAINABLE AI (XAI) SCIENTIFIC RIGOR

1. **CXR Visual XAI (Grad-CAM / Grad-CAM++)**:
   * **Scientific Guidance**: Grad-CAM visual heatmaps identify image regions that contribute mathematically to the neural network's classification decision.
   * **Causal Caveat**: Grad-CAM heatmaps highlight **model-associated visual findings** (e.g., localized parenchymal consolidation or apical opacities). They must **NOT** be assumed to represent causal radiological biomarkers of gene-mediated drug resistance, as phenotypic resistance is driven by bacterial genome mutations rather than gross pulmonary anatomical changes.
2. **Genomic Feature XAI (TreeSHAP)**:
   * Computes Shapley values ranking feature contributions of specific gene mutations (e.g., `rpoB`, `katG`) and strain lineages.
3. **Multimodal Fusion Contribution**:
   * Measures relative weight assigned to CXR probability vs Genomic probability in the late fusion meta-learner.

---

## 10. SECONDARY TARGETS ASSESSMENT

1. `dst_pheno_isoniazid`: **2,260 eligible multimodal conditions** (1,263 R / 997 S — 55.9% R / 44.1% S).
2. `dst_pheno_ethambutol`: **2,168 eligible multimodal conditions** (761 R / 1,407 S — 35.1% R / 64.9% S).

---

## 11. SCIENTIFIC SAFETY STATEMENT

> **CLINICAL DISCLAIMER**:  
> This machine learning framework is designed strictly as a **research decision-support tool** to evaluate multimodal genotype-phenotype-radiology associations in *Mycobacterium tuberculosis*. The models developed under this specification do **NOT** constitute a clinical diagnostic test, do **NOT** replace WHO-endorsed phenotypic culture DST or rapid molecular assays, and must **NEVER** be used for clinical patient management or antibiotic prescription without prospective clinical validation.
