# PHASE 2: FIVE-ANTIBIOTIC BACKEND INFERENCE ENGINE REPORT

**Date**: 2026-09-30  
**Phase**: Phase 2 — Backend-Only Five-Antibiotic Inference Engine Implementation  
**Status**: **15 / 15 Verification Checks Passed (100% Success)**  
**Artifact Integrity**: **20 / 20 Protected Artifacts 100% Unchanged (0 Mismatches)**  

---

## 1. Implementation Status
The core backend inference engine for the complete five-antibiotic portfolio (**RIF, INH, EMB, STR, PZA**) has been successfully implemented and verified. The engine integrates all **15 frozen models** (5 CXR ResNet-18 models, 5 Genomic XGBoost models, and 5 Multimodal Late-Fusion heads) along with their respective feature scalers.

- **Engine Location**: [`backend/utils/multi_antibiotic_engine.py`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/utils/multi_antibiotic_engine.py)
- **Primary Class**: `MultiAntibioticEngine`
- **Singleton Accessor**: `get_multi_antibiotic_engine(device=None)`

---

## 2. Files Created
1. `backend/utils/multi_antibiotic_engine.py`: Core inference engine orchestrating all 15 models.
2. `scratch/verify_phase2_engine.py`: Comprehensive 15-check verification and determinism test script.
3. `datasets/processed/pre_phase2_hashes.json`: Pre-implementation cryptographic MD5 checksum ledger.
4. `datasets/processed/multi_antibiotic_engine_phase2_report.md`: This completion and verification report.

*Note: No existing files were modified. `backend/app.py`, `backend/inference_config.py`, `backend/utils/clinical_guidance_engine.py`, `backend/models/tb_knowledge_base.json`, and all frontend files remain 100% untouched.*

---

## 3. Models Loaded

| Antibiotic | Target Field | Model A (CXR ResNet-18) | Model B (Genomic XGBoost) | Model C (Late Fusion) | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **RIF** | `dst_pheno_rifampicin` | `exp01_resnet18_best.pt` | `exp02a_xgboost_best.json` | `exp03a_late_fusion_meta.joblib` | **LOADED** |
| **INH** | `dst_pheno_isoniazid` | `primary_best.pt` | `inh_xgboost_best.json` | `inh_fusion_logistic_regression.json` | **LOADED** |
| **EMB** | `dst_pheno_ethambutol` | `primary_best.pt` | `emb_xgboost_best.json` | `emb_fusion_logistic_regression.joblib` | **LOADED** |
| **STR** | `dst_pheno_streptomycin` | `str_resnet18_best.pt` | `str_xgboost_best.json` | `str_fusion_logistic_regression.joblib` | **LOADED** |
| **PZA** | `dst_pheno_pyrazinamide` | `pza_resnet18_best.pt` | `pza_xgboost_best.json` | `pza_fusion_logistic_regression.joblib` | **LOADED** |

- **ResNet-18 Adaptive Head Loading**:
  - RIF & INH: Custom FC layer with `nn.Sequential(nn.Dropout(p=0.3), nn.Linear(512, 1))` loaded via `fc.1.weight`.
  - EMB, STR & PZA: Direct `nn.Linear(512, 1)` head loaded via `fc.weight`.
- **Model State**: All PyTorch models permanently set to `.eval()` mode and executed strictly within `torch.no_grad()`.

---

## 4. Scalers Loaded
- **RIF Scaler (`exp02a_scaler.joblib`)**: Correctly verified to transform **strictly the 3 continuous features** (`age_of_onset`, `n_genomic_specimens`, `n_sequencing_runs`), leaving the remaining 33 binary indicators unscaled.
- **INH Scaler (`inh_xgboost_scaler.joblib`)**: Verified to transform all 36 genomic features.
- **EMB Scaler (`emb_xgboost_scaler.joblib`)**: Verified to transform all 36 genomic features.
- **STR Scaler (`str_xgboost_scaler.joblib`)**: Verified to transform all 36 genomic features.
- **PZA Scaler (`pza_xgboost_scaler.joblib`)**: Verified to transform all 36 genomic features.

---

## 5. Fusion Heads Loaded & Mathematical Verification

For each antibiotic, the frozen late-fusion parameters were extracted and mathematically verified:

$$z = \beta_0 + \beta_{\text{CXR}} \cdot \text{logit}(p_{\text{CXR}}) + \beta_{\text{gen}} \cdot \text{logit}(p_{\text{gen}})$$
$$p_{\text{fused}} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

Where $p = \text{clip}(p, 10^{-6}, 1 - 10^{-6})$ and $\text{logit}(p) = \ln(p / (1 - p))$.

| Antibiotic | Intercept $\beta_0$ | CXR Weight $\beta_{\text{CXR}}$ | Genomic Weight $\beta_{\text{gen}}$ | Regularization $C$ | Mathematical Match |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RIF** | `-0.260561` | `+0.356148` | `+0.354061` | $0.001$ | **EXACT MATCH** |
| **INH** | `-0.007865` | `+0.078151` | `+0.449218` | $1.0$ | **EXACT MATCH** |
| **EMB** | `-0.453998` | `+0.016043` | `+0.066377` | $0.1$ | **EXACT MATCH** |
| **STR** | `+0.263049` | `+0.011007` | `+0.328513` | $0.001$ | **EXACT MATCH** |
| **PZA** | `-0.108893` | `+0.019691` | `+0.293200` | $0.001$ | **EXACT MATCH** |

---

## 6. Preprocessing Verification
- **CXR Transform**: Resized to $(224, 224)$, converted to 3-channel RGB, normalized with ImageNet parameters ($\mu=[0.485, 0.456, 0.406]$, $\sigma=[0.229, 0.224, 0.225]$).
- **Genomic Alignment**: Input features strictly ordered to the canonical `GENOMIC_FEATURES_36` list. Missing demographic features imputed with standard medians (`age_of_onset: 35.0`, `specimens: 1.0`, `runs: 1.0`); missing binary flags imputed with `0.0`.

---

## 7. Deterministic Inference Verification
Repeated inference on identical inputs confirmed exact float equality across all 5 antibiotic predictions:

```
Sample Test Inference Output:
  RIF  (Rifampicin  ): P(Resistant) = 0.8769 ( 87.7%) -> Resistant
  INH  (Isoniazid   ): P(Resistant) = 0.8636 ( 86.4%) -> Resistant
  EMB  (Ethambutol  ): P(Resistant) = 0.3677 ( 36.8%) -> Sensitive
  STR  (Streptomycin): P(Resistant) = 0.5899 ( 59.0%) -> Resistant
  PZA  (Pyrazinamide): P(Resistant) = 0.3500 ( 35.0%) -> Sensitive
  Highest Resistance: RIF (0.8769)
```

- **Output Bounds**: All probabilities strictly bounded in $[0.0, 1.0]$.
- **Independent Marginals**: No Softmax or probability competition; probabilities do NOT sum to 1.
- **Highest Predicted Resistance**: Computed solely as `max(probability)` for descriptive ranking display.

---

## 8. Protected Artifact Integrity Audit

Pre- and post-implementation MD5 checksums were verified across all 20 required artifact files:

| Artifact Path | Pre-Implementation MD5 | Post-Implementation MD5 | Integrity Status |
| :--- | :--- | :--- | :---: |
| `backend/models/checkpoints/exp01_resnet18_best.pt` | `4ac9004dbf24da848d0bb79e371efa80` | `4ac9004dbf24da848d0bb79e371efa80` | **MATCH (UNCHANGED)** |
| `backend/models/checkpoints/exp02a_xgboost_best.json` | `9028d8ef858e017d1be176a11e9ff89b` | `9028d8ef858e017d1be176a11e9ff89b` | **MATCH (UNCHANGED)** |
| `backend/models/checkpoints/exp02a_scaler.joblib` | `97f4fc0970ba06b914f38e0e7601193e` | `97f4fc0970ba06b914f38e0e7601193e` | **MATCH (UNCHANGED)** |
| `backend/models/checkpoints/exp03a_late_fusion_meta.joblib` | `2440ec8eeb79b3e54088f5856e6969c8` | `2440ec8eeb79b3e54088f5856e6969c8` | **MATCH (UNCHANGED)** |
| `datasets/processed/model_results/inh/checkpoints/primary_best.pt` | `72eb17e1584be3f65e492ccade956615` | `72eb17e1584be3f65e492ccade956615` | **MATCH (UNCHANGED)** |
| `backend/models/inh/inh_xgboost_best.json` | `c20ca9017bd267fa0c0d2e62be89a608` | `c20ca9017bd267fa0c0d2e62be89a608` | **MATCH (UNCHANGED)** |
| `backend/models/inh/inh_xgboost_scaler.joblib` | `8bae5fc3f4966853f0e9fea32d87f336` | `8bae5fc3f4966853f0e9fea32d87f336` | **MATCH (UNCHANGED)** |
| `backend/models/inh/inh_fusion_logistic_regression.json` | `8e3c8617ae52a18d218edddc3f13b151` | `8e3c8617ae52a18d218edddc3f13b151` | **MATCH (UNCHANGED)** |
| `datasets/processed/model_results/emb/checkpoints/primary_best.pt` | `39bece9aa81a37e9284448d01c9c54d3` | `39bece9aa81a37e9284448d01c9c54d3` | **MATCH (UNCHANGED)** |
| `backend/models/emb/emb_xgboost_best.json` | `84742c34782758097697bcc52a7bb9ab` | `84742c34782758097697bcc52a7bb9ab` | **MATCH (UNCHANGED)** |
| `backend/models/emb/emb_xgboost_scaler.joblib` | `07bdd877d2d0b60c64ef7da5c9d93c15` | `07bdd877d2d0b60c64ef7da5c9d93c15` | **MATCH (UNCHANGED)** |
| `backend/models/emb/emb_fusion_logistic_regression.joblib` | `d23f42414f893494f2e31bbee4c1dae3` | `d23f42414f893494f2e31bbee4c1dae3` | **MATCH (UNCHANGED)** |
| `backend/models/str/str_resnet18_best.pt` | `6f222a6a8c7df6c2ab88b2a30e1a8baf` | `6f222a6a8c7df6c2ab88b2a30e1a8baf` | **MATCH (UNCHANGED)** |
| `backend/models/str/str_xgboost_best.json` | `ec3ea8a50dd0d7c301fe6bc76b0cc01b` | `ec3ea8a50dd0d7c301fe6bc76b0cc01b` | **MATCH (UNCHANGED)** |
| `backend/models/str/str_xgboost_scaler.joblib` | `734c109d8dcf36c084106205d15da9e7` | `734c109d8dcf36c084106205d15da9e7` | **MATCH (UNCHANGED)** |
| `backend/models/str/str_fusion_logistic_regression.joblib` | `a5793ab49aea360f5ab86b29caf59458` | `a5793ab49aea360f5ab86b29caf59458` | **MATCH (UNCHANGED)** |
| `backend/models/pza/pza_resnet18_best.pt` | `5bfac8a711c0a4f4b61e77bd5bd7254b` | `5bfac8a711c0a4f4b61e77bd5bd7254b` | **MATCH (UNCHANGED)** |
| `backend/models/pza/pza_xgboost_best.json` | `1f7f6732dee2c90854378749dbaaa6bc` | `1f7f6732dee2c90854378749dbaaa6bc` | **MATCH (UNCHANGED)** |
| `backend/models/pza/pza_xgboost_scaler.joblib` | `3b1ec4544cece0d44909f7b5f9309236` | `3b1ec4544cece0d44909f7b5f9309236` | **MATCH (UNCHANGED)** |
| `backend/models/pza/pza_fusion_logistic_regression.joblib` | `b71583cbf9daed2acaca3444688df1ca` | `b71583cbf9daed2acaca3444688df1ca` | **MATCH (UNCHANGED)** |

---

## 9. Warnings & Observations
- **Warnings**: None.
- **Blockers**: None.
- **Zero Retraining**: All models evaluated strictly from frozen parameters.
- **Zero Recalibration**: RIF, INH, EMB, STR, and PZA utilize their uncalibrated frozen Model C outputs directly.

---

## 10. Final Status
**PHASE 2 IS FULLY VERIFIED AND COMPLETE.**  
Awaiting user review before proceeding to Phase 3.
