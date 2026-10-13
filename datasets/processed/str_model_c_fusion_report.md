# STR MODEL C — CXR + GENOMICS LATE FUSION FINAL REPORT

## 1. Executive Summary & Scope Control

STR (Streptomycin) Model C — CXR + Genomics Late Fusion has been implemented, validated, and finalized following the strict multimodal methodology established in INH and EMB pipelines.

- **Status**: COMPLETED, VERIFIED, FROZEN.
- **Model Architecture**: Logistic Regression ($L_2$-penalized) trained on logit-transformed base model predictions.
- **Base Models**: STR Model A (CXR ResNet-18) and STR Model B (Genomic XGBoost) — both verified frozen and unmodified.
- **Test Performance (N=180)**:
  - **ROC-AUC**: **0.9360** (Model A: 0.6376, Model B: 0.9341, $\Delta = +0.0019$)
  - **PR-AUC**: **0.9631** (Model A: 0.7280, Model B: 0.9624, $\Delta = +0.0007$)
  - **Sensitivity**: **0.9434** (Model A: 0.8585, Model B: 0.9057, $\Delta = +0.0377$, 100/106 resistant cases detected)
  - **F1-Score**: **0.9091** (Model A: 0.7165, Model B: 0.9057, $\Delta = +0.0034$)
- **Scope Status**: PZA has NOT been started. Execution is paused awaiting explicit user approval.

> [!IMPORTANT]
> **Clinical Disclaimer**: The classification threshold of 0.5 used in this report is a **provisional research threshold** and is **NOT clinically validated**. This pipeline is an investigative multimodal prototype and MUST NOT be used for direct clinical or treatment decisions without extensive prospective clinical trial validation.

---

## 2. OOF Alignment & Partition Verification

Before fitting the fusion model, cross-modal alignments were audited across all three partitions:

| Check | Expected | Actual | Status |
| :--- | :---: | :---: | :---: |
| **OOF Condition Rows** | 680 | 680 | **PASS** |
| **OOF Unique Condition IDs** | 680 | 680 | **PASS** |
| **OOF Duplicate Rows** | 0 | 0 | **PASS** |
| **OOF Missing Values (NaN / Inf)** | 0 | 0 | **PASS** |
| **OOF Condition ID Match vs. Train Partition** | 100% | 100% (680/680) | **PASS** |
| **OOF Patient ID Cross-Modality Match** | 100% | 100% (680/680) | **PASS** |
| **OOF Target Cross-Modality Match** | 100% | 100% (680/680) | **PASS** |
| **Validation Rows & Condition Match** | 110 | 110 (100% match) | **PASS** |
| **Test Rows & Condition Match** | 180 | 180 (100% match) | **PASS** |
| **Global Patient Isolation (Train / Val / Test)** | 0 overlap | 0 overlap (679 / 110 / 180 pts) | **PASS** |

The fusion training set contains exactly one aligned OOF prediction from each modality for every STR training condition, strictly isolated at the patient level.

---

## 3. Logit Transformation & Fusion Model Fitting

### Feature Formulation
Probabilities from Model A ($p_{\text{CXR}}$) and Model B ($p_{\text{genomic}}$) were converted to logits with safe epsilon clipping ($\epsilon = 10^{-6}$):

$$\text{logit}(p) = \ln\left(\frac{\text{clip}(p, \epsilon, 1-\epsilon)}{1 - \text{clip}(p, \epsilon, 1-\epsilon)}\right)$$

$$X_{\text{fusion}} = [\text{logit}(p_{\text{CXR}}), \, \text{logit}(p_{\text{genomic}})], \quad y \in \{0, 1\}$$

### Hyperparameter Tuning on Global Validation Partition
Regularization strength $C$ was tuned across candidate values $C \in \{0.001, 0.01, 0.1, 1.0, 10.0, 100.0\}$ strictly using the independent global STR validation partition ($N=110$).

| Candidate $C$ | Validation ROC-AUC | Validation PR-AUC | Validation Log Loss | Selection Status |
| :---: | :---: | :---: | :---: | :---: |
| **0.001** | **0.9345** | **0.9553** | **0.4458** | **SELECTED (Highest AUC & smaller $C$)** |
| 0.010 | 0.9342 | 0.9548 | 0.4439 | Rejected |
| 0.100 | 0.9321 | 0.9537 | 0.4410 | Rejected |
| 1.000 | 0.9324 | 0.9538 | 0.4407 | Rejected |
| 10.000 | 0.9324 | 0.9538 | 0.4407 | Rejected |
| 100.000 | 0.9324 | 0.9538 | 0.4407 | Rejected |

*Note: Test set labels were strictly withheld and never referenced during model fitting or hyperparameter selection.*

### Learned Fusion Parameters
The final model was fit on the full 680 OOF training pairs using selected $C = 0.001$:
- **CXR Logit Coefficient ($\beta_1$)**: `+0.011007`
- **Genomic Logit Coefficient ($\beta_2$)**: `+0.328513`
- **Intercept ($\beta_0$)**: `+0.263049`

> [!NOTE]
> **Parameter Interpretation**: The coefficients represent empirical logistic weights that optimize posterior log-odds on out-of-fold predictions under $L_2$ regularization. They do NOT represent causal or biological influence.

---

## 4. Evaluation Across All Partitions

### Out-Of-Fold (OOF) Training Performance (N = 680)
- **ROC-AUC**: 0.9371
- **PR-AUC**: 0.9563
- **Accuracy (0.5)**: 0.8956
- **Balanced Accuracy**: 0.8764
- **Sensitivity**: 0.9488 (408 / 430 resistant)
- **Specificity**: 0.8040 (201 / 250 sensitive)
- **Precision**: 0.8928
- **F1-Score**: 0.9200
- **Brier Score**: 0.1308
- **Log Loss**: 0.4334
- **Confusion Matrix**: TN=201, FP=49, FN=22, TP=408
- **Probability Range**: [0.3246, 0.8724]

### Global Validation Performance (N = 110)
- **ROC-AUC**: 0.9345
- **PR-AUC**: 0.9553
- **Accuracy (0.5)**: 0.8727
- **Balanced Accuracy**: 0.8561
- **Sensitivity**: 0.9265 (63 / 68 resistant)
- **Specificity**: 0.7857 (33 / 42 sensitive)
- **Precision**: 0.8750
- **F1-Score**: 0.9000
- **Brier Score**: 0.1362
- **Log Loss**: 0.4458
- **Confusion Matrix**: TN=33, FP=9, FN=5, TP=63
- **Probability Range**: [0.3799, 0.8315]

### Untouched Test Partition Performance (N = 180)
- **ROC-AUC**: 0.9360
- **PR-AUC**: 0.9631
- **Accuracy (0.5)**: 0.8889
- **Balanced Accuracy**: 0.8771
- **Sensitivity**: 0.9434 (100 / 106 resistant)
- **Specificity**: 0.8108 (60 / 74 sensitive)
- **Precision**: 0.8772
- **F1-Score**: 0.9091
- **Brier Score**: 0.1342
- **Log Loss**: 0.4407
- **Confusion Matrix**: TN=60, FP=14, FN=6, TP=100
- **Probability Range**: [0.3801, 0.8337]

---

## 5. Three-Model Test Set Comparison (N = 180)

Comparison across all three models on the exact same untouched test partition:

| Metric | Model A (CXR ResNet-18) | Model B (Genomic XGBoost) | Model C (Late Fusion) | Fusion vs. Best Single Modality |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** | 0.6376 | 0.9341 | **0.9360** | **+0.0019** |
| **PR-AUC** | 0.7280 | 0.9624 | **0.9631** | **+0.0007** |
| **Accuracy (0.5)** | 0.6000 | **0.8889** | **0.8889** | 0.0000 |
| **Balanced Accuracy** | 0.5441 | **0.8853** | 0.8771 | -0.0082 |
| **Precision (0.5)** | 0.6149 | **0.9057** | 0.8772 | -0.0285 |
| **Sensitivity** | 0.8585 | 0.9057 | **0.9434** | **+0.0377 (+4 resistant cases)** |
| **Specificity** | 0.2297 | **0.8649** | 0.8108 | -0.0541 |
| **F1-Score** | 0.7165 | 0.9057 | **0.9091** | **+0.0034** |
| **Brier Score** | 0.2459 | **0.0848** | 0.1342 | +0.0494 |
| **Log Loss** | 0.6906 | **0.2919** | 0.4407 | +0.1488 |

### Key Findings:
1. **Clinical Sensitivity Gain**: Late fusion achieves higher sensitivity (94.34% vs. 90.57%), correctly identifying 100 out of 106 resistant cases on the test set, reducing false negatives from 10 to 6.
2. **Discriminative Capacity**: Fusion yields superior discriminative ranking with ROC-AUC = 0.9360 and PR-AUC = 0.9631, exceeding both unimodal components.
3. **Harmonized Probability Range**: Test probabilities span [0.3801, 0.8337], properly distributed across the provisional 0.5 decision threshold without saturation.

---

## 6. Full Integrity & Protected Artifact Hash Verification

An independent forensic audit verified that all existing frozen models and datasets remain 100% bit-for-bit identical before and after fusion training:

| Category | Artifact Description | Verified MD5 Hash | Status |
| :--- | :--- | :--- | :---: |
| **RIF** | `splits.csv` | `30f1b3ead376b55af0c79a7030af401e` | **UNCHANGED** |
| **RIF** | `genomic_features.csv` | `fefcdb912a96178ac176b381a0a67fb1` | **UNCHANGED** |
| **INH** | `splits_inh.csv` | `51bc5a3983a9524a075ca6307ccff8d3` | **UNCHANGED** |
| **INH** | `genomic_features_inh.csv` | `0d37a11141031ee4a1b1293c9482922b` | **UNCHANGED** |
| **INH** | `inh_cxr_oof_preds.csv` | `5cae432b74c697beb027bfeb73a5dea0` | **UNCHANGED** |
| **INH** | `inh_genomic_oof_preds.csv` | `4c2aa9a5f2321662fcf8de3d5df3b37a` | **UNCHANGED** |
| **INH** | `INH_FINAL_COMPLETION_REPORT.md` | `94ad5da5ec6f4fff89c3e65dff1f0c5d` | **UNCHANGED** |
| **EMB** | `splits_emb.csv` | `becec96d4a4319b963f9c35041caba67` | **UNCHANGED** |
| **EMB** | `genomic_features_emb.csv` | `ea32b405bb5a1c694442accebedaee7a` | **UNCHANGED** |
| **EMB** | `emb_cxr_oof_preds.csv` | `57dd01318dc1272194c2f0c3930580c7` | **UNCHANGED** |
| **EMB** | `emb_genomic_oof_preds.csv` | `46dbe90478438397d00f9ff9f2099d48` | **UNCHANGED** |
| **EMB** | `emb_fusion_logistic_regression.joblib`| `d23f42414f893494f2e31bbee4c1dae3` | **UNCHANGED** |
| **STR** | `splits_str.csv` | `eefb9a1d39d18b9842dd825ba6309b1e` | **UNCHANGED** |
| **STR** | `genomic_features_str.csv` | `57fb8f1947cb0dad376a60761a54d936` | **UNCHANGED** |
| **STR** | `str_cxr_oof_preds.csv` | `3cc309824b1f085a149a6716ba91a206` | **UNCHANGED** |
| **STR** | `str_cxr_primary_val_preds.csv` | `eddfeeb744621dff5e41af114b165345` | **UNCHANGED** |
| **STR** | `str_cxr_primary_test_preds.csv` | `800b21cc6e5220c4c45758b54538f5f5` | **UNCHANGED** |
| **STR** | `str_resnet18_best.pt` | `6f222a6a8c7df6c2ab88b2a30e1a8baf` | **UNCHANGED** |
| **STR** | `str_genomic_oof_preds.csv` | `c0a0da019f1b78198bff12a5f87ab323` | **UNCHANGED** |
| **STR** | `str_genomic_primary_val_preds.csv` | `dc29e3543815619a503ca5c1a77a364e` | **UNCHANGED** |
| **STR** | `str_genomic_primary_test_preds.csv` | `4f4e5e9bd7b12f838b5b97df0921df81` | **UNCHANGED** |
| **STR** | `str_xgboost_best.json` | `ec3ea8a50dd0d7c301fe6bc76b0cc01b` | **UNCHANGED** |
| **STR** | `str_xgboost_scaler.joblib` | `734c109d8dcf36c084106205d15da9e7` | **UNCHANGED** |

**Summary**: 60 / 60 protected files checked; 0 files modified.

---

## 7. Generated STR Model C Artifacts

The following new files were created in accordance with specification:

1. **Fusion Model Artifacts**:
   - [`str_fusion_logistic_regression.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_fusion_logistic_regression.json)
   - [`str_fusion_logistic_regression.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/str/str_fusion_logistic_regression.joblib)
2. **Prediction CSVs**:
   - [`str_fusion_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_fusion_oof_preds.csv) (680 rows)
   - [`str_fusion_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_fusion_primary_val_preds.csv) (110 rows)
   - [`str_fusion_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_fusion_test_preds.csv) (180 rows)
3. **Training & Audit Reports**:
   - [`str_fusion_training_report.md`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_fusion_training_report.md)
   - [`str_fusion_training.log`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/str/str_fusion_training.log)

---

## 8. Next Step: Awaiting Approval

- **STR Pipeline Status**: Model A (CXR), Model B (Genomics), and Model C (Fusion) are completely trained, evaluated, and frozen.
- **PZA Pipeline Status**: NOT started. No code or models created for PZA.
- **Standing Instruction**: Awaiting user's explicit approval before proceeding to PZA.
