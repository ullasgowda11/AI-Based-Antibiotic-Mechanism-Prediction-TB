# FINAL FIVE-ANTIBIOTIC INTEGRATION — PHASE 1
# READ-ONLY ARCHITECTURE & IMPLEMENTATION PLAN

**Document Version**: 1.0.0  
**Date**: 2026-09-30  
**Target Scope**: 5 Antibiotics (RIF, INH, EMB, STR, PZA) $\times$ 3 Model Tiers = **15 Frozen Models**  
**Execution Mode**: **STRICTLY READ-ONLY (No Code or Model Artifacts Modified)**  
**Target System**: TB-OS Multimodal Decision Support System  

---

## 1. CURRENT BACKEND ARCHITECTURE

### 1.1 Backend Framework
- **Web Framework**: Flask 2.x (Python 3.11) with `flask_cors` for cross-origin frontend communication.
- **ORM / Persistence**: `Flask-SQLAlchemy` managing SQLite database instances (`instance/tb_system.db`).
- **Core Entities** (`backend/models.py`):
  - `Prediction`: Stores timestamp, input filenames, raw prediction JSON, confidence score, processing time, reviewer notes, and approval flags.
  - `SystemMetrics`: Tracks operational telemetry, uptime, error rates, and request volumes.
- **Determinism Contract**: Global random seeds set to `42` (`random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`) at startup.

### 1.2 Current API Entry Points (`backend/app.py`)
| Endpoint | Method | Input Parameters | Output / Purpose |
| :--- | :---: | :--- | :--- |
| `/predict` | `POST` | `multipart/form-data`: `image`, `metabolomics` | Multimodal TB presence detection (ViT + Metabolomics) |
| `/predict/image` | `POST` | `multipart/form-data`: `image` | Microscopy image-only TB presence prediction |
| `/predict/csv` | `POST` | `multipart/form-data`: `metabolomics` | Tabular metabolomics-only prediction |
| `/predict/manual` | `POST` | Form fields: `glucose`, `lactate`, etc. + `image` | Manual numeric metabolomics input + image |
| `/fusion/predict` | `POST` | `image` + optional `metabolomics` | Decision fusion & consistency safety gating |
| `/validate/image` | `POST` | `multipart/form-data`: `image` | Standalone Image Quality Assessment (IQA) |
| `/explain/image` | `POST` | `image`, `colormap`, `alpha` | XAI visual occlusion sensitivity & patch attention |
| `/explain/features` | `GET`, `POST`| None | Global feature importance rankings |
| `/cdss/evaluate` | `POST` | Prediction JSON | Clinical decision support guidance & WHO/CDC notes |
| `/cdss/knowledge` | `GET` | None | Public health knowledge base retrieval |
| `/cdss/disclaimer` | `GET` | None | Mandatory clinical safety disclaimer text |
| `/reports/compile`| `POST` | Prediction JSON + patient metadata | Structured clinical diagnostic report JSON |
| `/reports/history`| `GET` | Search filters (`query`, `diagnosis`, `limit`) | Analysis history ledger |
| `/reports/export/<fmt>/<id>` | `GET` | Format (`csv`, `json`), record ID | Export clinical record |
| `/assistant/chat` | `POST` | `message`, `current_view`, `result` | Educational conversational assistant |
| `/telemetry` | `GET` | None | System hardware telemetry (CPU, RAM, disk) |
| `/health` | `GET` | None | Health check and loaded model registry status |

### 1.3 Current Inference Flow
Currently, the runtime inference pipeline in `backend/app.py` is configured exclusively for **TB presence vs. absence detection** using:
1. Sputum smear microscopy analyzed by an ensemble (`image_model.pkl` / `vit_image_model.pkl`).
2. Sputum metabolomics analyzed by an ensemble (`metabolomics_model.pkl`).
3. Linear weighted fusion: $P_{\text{TB}} = 0.60 \cdot P_{\text{image}} + 0.40 \cdot P_{\text{meta}}$.

The antibiotic resistance models for RIF, INH, EMB, STR, and PZA currently exist as verified standalone experiment pipelines and saved weights/JSON files. There is currently no multi-antibiotic resistance prediction endpoint exposed in `app.py`.

### 1.4 Relevant Directories & Files
- `backend/app.py`: Central Flask application routing and request orchestration.
- `backend/inference_config.py`: Central inference constants, thresholds, and paths.
- `backend/models.py`: Database models for prediction ledger and metrics.
- `backend/utils/`:
  - `iqa_engine.py`: Image quality filtering (blur, brightness, contrast, noise, relevance).
  - `decision_fusion_engine.py`: Modality agreement and safety gating logic.
  - `clinical_guidance_engine.py`: CDSS protocol engine.
  - `report_engine.py`: Formal diagnostic report generator.
  - `xai_engine.py`: Visual and tabular model explainability.
  - `assistant_engine.py`: Knowledge assistant with safety guardrails.
- `backend/models/`: Checkpoints and metadata for models (`checkpoints/`, `inh/`, `emb/`, `str/`, `pza/`).
- `datasets/processed/model_results/`: Secondary model checkpoints and prediction ledgers.

---

## 2. EXISTING MODEL LOADING

For each of the five antibiotics, the complete three-tier model portfolio is frozen and located at the following exact paths:

### 2.1 RIF (Rifampicin)
- **Model A (CXR ResNet-18)**:  
  `backend/models/checkpoints/exp01_resnet18_best.pt` (44.8 MB)
- **Model B (Genomic XGBoost)**:  
  `backend/models/checkpoints/exp02a_xgboost_best.json` (154.9 KB)
- **Model B Scaler**:  
  `backend/models/checkpoints/exp02a_scaler.joblib` (975 B)
- **Model C (Late Fusion)**:  
  `backend/models/checkpoints/exp03a_late_fusion_meta.joblib` (847 B)
- **Existing Loading Utility**:
  - Model A: `torchvision.models.resnet18(weights=None)` with custom FC `nn.Sequential(nn.Dropout(p=0.3), nn.Linear(512, 1))` loaded via `torch.load(..., map_location=DEVICE, weights_only=True)` (reference: `backend/run_exp01_test_eval.py`).
  - Model B: `xgb.Booster().load_model(...)` or `xgb.XGBClassifier()` (reference: `backend/run_exp02_genomics.py`).
  - Scaler & Model C: `joblib.load(...)` (reference: `backend/run_exp03a_fusion.py`).

### 2.2 INH (Isoniazid)
- **Model A (CXR ResNet-18)**:  
  `datasets/processed/model_results/inh/checkpoints/primary_best.pt` (44.8 MB)
- **Model B (Genomic XGBoost)**:  
  `backend/models/inh/inh_xgboost_best.json` (219.5 KB)
- **Model B Scaler**:  
  `backend/models/inh/inh_xgboost_scaler.joblib` (2.3 KB)
- **Model C (Late Fusion)**:  
  `backend/models/inh/inh_fusion_logistic_regression.json` (230 B)
- **Existing Loading Utility**:
  - Model A: Loaded via `torch.load` into ResNet-18 architecture (`backend/train_inh_cxr.py`).
  - Model B: `xgb.Booster().load_model(...)`.
  - Scaler: `joblib.load(...)`.
  - Model C: JSON parser loading exact logistic regression parameters:
    `weights: [0.07815143, 0.44921833]`, `intercept: -0.00786462`, `epsilon: 1e-6`.

### 2.3 EMB (Ethambutol)
- **Model A (CXR ResNet-18)**:  
  `datasets/processed/model_results/emb/checkpoints/primary_best.pt` (44.8 MB)
- **Model B (Genomic XGBoost)**:  
  `backend/models/emb/emb_xgboost_best.json` (146.0 KB)
- **Model B Scaler**:  
  `backend/models/emb/emb_xgboost_scaler.joblib` (2.3 KB)
- **Model C (Late Fusion)**:  
  `backend/models/emb/emb_fusion_logistic_regression.joblib` (295 B) & `.json` (389 B)
- **Existing Loading Utility**:
  - Model A: `torch.load` into ResNet-18 (`scratch/train_emb_cxr.py`).
  - Model B: `xgb.Booster().load_model(...)`.
  - Scaler: `joblib.load(...)`.
  - Model C: `joblib.load(...)` or JSON parser (`cxr_logit_coef: 0.0160432`, `genomic_logit_coef: 0.0663772`, `intercept: -0.4539979`).

### 2.4 STR (Streptomycin)
- **Model A (CXR ResNet-18)**:  
  `backend/models/str/str_resnet18_best.pt` (44.8 MB)  
  *(Mirrored at `datasets/processed/model_results/str/checkpoints/primary_best.pt`)*
- **Model B (Genomic XGBoost)**:  
  `backend/models/str/str_xgboost_best.json` (127.6 KB)
- **Model B Scaler**:  
  `backend/models/str/str_xgboost_scaler.joblib` (2.3 KB)
- **Model C (Late Fusion)**:  
  `backend/models/str/str_fusion_logistic_regression.joblib` (879 B) & `.json` (357 B)
- **Existing Loading Utility**:
  - Model A: `torch.load` into ResNet-18 (`scratch/train_str_cxr.py`).
  - Model B: `xgb.Booster().load_model(...)`.
  - Scaler: `joblib.load(...)`.
  - Model C: `joblib.load(...)` or JSON parser (`cxr_logit_coef: 0.0110071`, `genomic_logit_coef: 0.3285132`, `intercept: 0.2630486`).

### 2.5 PZA (Pyrazinamide)
- **Model A (CXR ResNet-18)**:  
  `backend/models/pza/pza_resnet18_best.pt` (44.8 MB)  
  *(Mirrored at `datasets/processed/model_results/pza/checkpoints/primary_best.pt`)*
- **Model B (Genomic XGBoost)**:  
  `backend/models/pza/pza_xgboost_best.json` (197.9 KB)
- **Model B Scaler**:  
  `backend/models/pza/pza_xgboost_scaler.joblib` (2.3 KB)
- **Model C (Late Fusion)**:  
  `backend/models/pza/pza_fusion_logistic_regression.joblib` (879 B) & `.json` (356 B)
- **Existing Loading Utility**:
  - Model A: `torch.load` into ResNet-18 (`scratch/train_pza_cxr.py`).
  - Model B: `xgb.Booster().load_model(...)`.
  - Scaler: `joblib.load(...)`.
  - Model C: `joblib.load(...)` or JSON parser (`cxr_logit_coef: 0.0196906`, `genomic_logit_coef: 0.2932000`, `intercept: -0.1088928`).

---

## 3. CXR PREPROCESSING

Across all five antibiotic CXR models, the evaluation preprocessing pipeline is completely standardized:

- **Target Image Size**: $224 \times 224$ pixels.
- **Color Mode**: 3-channel RGB (`PIL.Image.open(file).convert("RGB")`).
- **Normalization Constants**: ImageNet channel statistics:
  - Mean: `[0.485, 0.456, 0.406]`
  - Standard Deviation: `[0.229, 0.224, 0.225]`
- **Exact Transform Pipeline**:
  ```python
  import torchvision.transforms as transforms

  eval_tfm = transforms.Compose([
      transforms.Resize((224, 224)),
      transforms.ToTensor(),
      transforms.Normalize(
          mean=[0.485, 0.456, 0.406],
          std=[0.229, 0.224, 0.225]
      )
  ])
  ```
- **Forward Pass**:
  ```python
  with torch.no_grad():
      logit_out = model(img_tensor).squeeze(-1)  # shape: (1,)
      p_cxr = torch.sigmoid(logit_out).item()    # float in [0.0, 1.0]
  ```
- **Existing Reference Files**:
  - `backend/run_exp01_test_eval.py` (lines 79–82)
  - `scratch/train_str_cxr.py` (lines 95–99)
  - `scratch/train_pza_cxr.py` (lines 96–100)

---

## 4. GENOMIC PREPROCESSING

### 4.1 Expected 36 Genomic Features
All five models expect exactly the following **36 approved genomic predictor features** in identical column order:

```python
GENOMIC_FEATURES_36 = [
    'lin_Conflicting', 'lin_La1', 'lin_La2', 'lin_lineage2', 'lin_lineage2;lineage4',
    'lin_lineage3', 'lin_lineage4', 'n_genomic_specimens', 'n_sequencing_runs',
    'sex_Female', 'sex_Male', 'age_of_onset', 'mut_gene_katg', 'mut_gene_rpob',
    'mut_gene_embb', 'mut_gene_rpsl', 'mut_gene_pnca', 'mut_gene_fabg1',
    'mut_gene_gyra', 'mut_gene_rrs', 'mut_gene_eis', 'mut_gene_etha',
    'mut_gene_emba', 'mut_gene_gid', 'mut_gene_rpoc', 'mut_gene_inha',
    'mut_gene_alr', 'mut_gene_gyrb', 'mut_gene_folc', 'mut_gene_thyx',
    'mut_gene_tlya', 'mut_gene_thya', 'mut_gene_ahpc', 'mut_gene_ald',
    'mut_gene_ddn', 'mut_gene_rplc'
]
```

### 4.2 Feature Ordering Source
The feature ordering is frozen and verified identically across:
- `joblib.load('backend/models/inh/inh_xgboost_scaler.joblib').feature_names_in_`
- `backend/models/checkpoints/exp02a_xgboost_best.json` (`learner.feature_names`)
- All 5 fold scalers for INH, EMB, STR, and PZA.

### 4.3 Scaler Handling & Modality Difference
- **RIF Scaler (`exp02a_scaler.joblib`)**:
  - Fitted on **only the 3 continuous numeric columns**: `['age_of_onset', 'n_genomic_specimens', 'n_sequencing_runs']`.
  - The remaining 33 lineage and gene mutation indicator columns remain unscaled in $\{0, 1\}$.
  - Transformation logic:
    ```python
    X_scaled = X_df[GENOMIC_FEATURES_36].copy()
    X_scaled[NUM_COLS] = rif_scaler.transform(X_scaled[NUM_COLS])
    ```
- **INH, EMB, STR, PZA Scalers**:
  - `StandardScaler` fitted on **all 36 features**.
  - Transformation logic:
    ```python
    X_scaled = drug_scaler.transform(X_df[GENOMIC_FEATURES_36])
    ```

### 4.4 Missing-Value Handling
- Missing binary lineage/mutation flags are imputed with `0.0`.
- Missing demographic features (`age_of_onset`, `n_genomic_specimens`, `n_sequencing_runs`) are imputed with baseline population median values (`age_of_onset: 35.0`, `specimens: 1.0`, `runs: 1.0`).

### 4.5 Existing Reference Files
- RIF: `backend/run_exp02_genomics.py` (lines 85–87, 112–125)
- INH: `scratch/train_inh_genomics.py`
- EMB: `scratch/train_emb_genomics.py`
- STR: `scratch/train_str_genomics.py`
- PZA: `scratch/train_pza_genomics.py`

---

## 5. MODEL C INFERENCE FLOW

For each antibiotic independently, Model C late probability fusion combines the predictions of Model A and Model B using the verified frozen meta-learner parameters:

```
          CXR Image                     Genomic Feature Vector
              │                                    │
              ▼                                    ▼
       Frozen Model A                       Frozen Model B
       (ResNet-18 CXR)                     (XGBoost Genomics)
              │                                    │
              ▼                                    ▼
       CXR Probability                    Genomic Probability
           (p_CXR)                              (p_gen)
              │                                    │
              └───────────────────┬────────────────┘
                                  │
                                  ▼
                   Numerical Clipping (ε = 10⁻⁶)
                   p = clip(p, 1e-6, 1.0 - 1e-6)
                                  │
                                  ▼
                         Logit Transform
                     l_CXR = ln(p_CXR / (1 - p_CXR))
                     l_gen = ln(p_gen / (1 - p_gen))
                                  │
                                  ▼
                   Frozen Logistic Regression Head
               z = β₀ + β_CXR · l_CXR + β_gen · l_gen
                                  │
                                  ▼
                        Sigmoid Activation
                    p_multimodal = 1 / (1 + e⁻ᶻ)
```

### Exact Frozen Model C Parameters

| Antibiotic | Intercept $\beta_0$ | CXR Coef $\beta_{\text{CXR}}$ | Genomic Coef $\beta_{\text{gen}}$ | Regularization $C$ | Source Artifact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **RIF** | `-0.260561` | `+0.356148` | `+0.354061` | $0.001$ | `backend/models/checkpoints/exp03a_late_fusion_meta.joblib` |
| **INH** | `-0.007865` | `+0.078151` | `+0.449218` | $1.0$ | `backend/models/inh/inh_fusion_logistic_regression.json` |
| **EMB** | `-0.453998` | `+0.016043` | `+0.066377` | $0.1$ | `backend/models/emb/emb_fusion_logistic_regression.joblib` |
| **STR** | `+0.263049` | `+0.011007` | `+0.328513` | $0.001$ | `backend/models/str/str_fusion_logistic_regression.joblib` |
| **PZA** | `-0.108893` | `+0.019691` | `+0.293200` | $0.001$ | `backend/models/pza/pza_fusion_logistic_regression.joblib` |

---

## 6. FIVE-ANTIBIOTIC MAPPING

Each antibiotic targets an independent phenotypic Drug Susceptibility Testing (DST) ground truth:

```
RIF → dst_pheno_rifampicin
INH → dst_pheno_isoniazid
EMB → dst_pheno_ethambutol
STR → dst_pheno_streptomycin
PZA → dst_pheno_pyrazinamide
```

### Prevention of Model Cross-Loading
To guarantee zero cross-loading:
1. Every model path is strictly keyed under its own drug token in a frozen dictionary `ANTIBIOTIC_CONFIG[drug_id]`.
2. Model instances are held in separate namespace objects (`self.models['RIF']['cxr']`, `self.models['INH']['cxr']`, etc.).
3. The inference dispatch loop iterates over the explicit tuple `('RIF', 'INH', 'EMB', 'STR', 'PZA')` and maps each drug strictly to its designated weights and scalers.

---

## 7. PROPOSED INTEGRATION ARCHITECTURE

```
                               Incoming HTTP Request
                          (POST /api/antibiotics/predict)
                                        │
                         ┌──────────────┴──────────────┐
                         ▼                             ▼
                     CXR Image                   Genomic CSV / JSON
                         │                             │
                         ▼                             ▼
                 CXR Preprocessor             Genomic Preprocessor
                 (Resize 224x224,             (36 Feature Alignment,
                 ImageNet Normalize)          Imputation & Validation)
                         │                             │
                         ▼                             ▼
                    img_tensor                    X_genomic_df
                   [1, 3, 224, 224]                 [1, 36]
                         │                             │
    ┌────────────────────┼─────────────────────────────┼────────────────────┐
    │                    │                             │                    │
    ▼                    ▼                             ▼                    ▼
┌──────────────────┐ ┌──────────────────┐       ┌──────────────────┐ ┌──────────────────┐
│   INH Pipeline   │ │   RIF Pipeline   │  ···  │   STR Pipeline   │ │   PZA Pipeline   │
├──────────────────┤ ├──────────────────┤       ├──────────────────┤ ├──────────────────┤
│ Model A (CXR)    │ │ Model A (CXR)    │       │ Model A (CXR)    │ │ Model A (CXR)    │
│ Model B (XGB)    │ │ Model B (XGB)    │       │ Model B (XGB)    │ │ Model B (XGB)    │
│ Model C (Fusion) │ │ Model C (Fusion) │       │ Model C (Fusion) │ │ Model C (Fusion) │
└────────┬─────────┘ └────────┬─────────┘       └────────┬─────────┘ └────────┬─────────┘
         │                    │                          │                    │
         ▼                    ▼                          ▼                    ▼
     p_INH (C)            p_RIF (C)                  p_STR (C)            p_PZA (C)
    [0.00 - 1.00]        [0.00 - 1.00]              [0.00 - 1.00]        [0.00 - 1.00]
         │                    │                          │                    │
         └────────────────────┼──────────────────────────┴────────────────────┘
                              │
                              ▼
                 Response Builder & Formatter
                 - Independent Probabilities
                 - Percentage Conversions
                 - Provisional 0.5 Status
                 - Highest Resistance Ranking
                 - Clinical Research Disclaimers
                              │
                              ▼
                      Unified JSON Output
```

---

## 8. PROPOSED UNIFIED API RESPONSE

The unified response adheres strictly to the existing API conventions while delivering independent resistance predictions:

```json
{
  "status": "success",
  "patient_id": "PT-ANON-1042",
  "condition_id": "COND-ANON-1042",
  "timestamp": "2026-09-30T15:45:00.000Z",
  "processing_time_ms": 142,
  "threshold": 0.50,
  "threshold_type": "Provisional Research Threshold (Not Clinically Validated)",
  "disclaimer": "RESEARCH PROTOTYPE ONLY: This software is an investigational decision-support tool. It does not provide medical diagnoses, treatment recommendations, or clinical prescriptions. All predictions require clinical evaluation by a licensed healthcare professional.",
  "predictions": {
    "INH": {
      "antibiotic_name": "Isoniazid",
      "target_field": "dst_pheno_isoniazid",
      "probability": 0.7241,
      "percentage": 72.4,
      "prediction": "Resistant",
      "model_breakdown": {
        "cxr_probability": 0.5820,
        "genomic_probability": 0.8140,
        "fusion_probability": 0.7241
      }
    },
    "RIF": {
      "antibiotic_name": "Rifampicin",
      "target_field": "dst_pheno_rifampicin",
      "probability": 0.8125,
      "percentage": 81.2,
      "prediction": "Resistant",
      "model_breakdown": {
        "cxr_probability": 0.6410,
        "genomic_probability": 0.8950,
        "fusion_probability": 0.8125
      }
    },
    "EMB": {
      "antibiotic_name": "Ethambutol",
      "target_field": "dst_pheno_ethambutol",
      "probability": 0.3412,
      "percentage": 34.1,
      "prediction": "Sensitive",
      "model_breakdown": {
        "cxr_probability": 0.4910,
        "genomic_probability": 0.3120,
        "fusion_probability": 0.3412
      }
    },
    "STR": {
      "antibiotic_name": "Streptomycin",
      "target_field": "dst_pheno_streptomycin",
      "probability": 0.6133,
      "percentage": 61.3,
      "prediction": "Resistant",
      "model_breakdown": {
        "cxr_probability": 0.5120,
        "genomic_probability": 0.7300,
        "fusion_probability": 0.6133
      }
    },
    "PZA": {
      "antibiotic_name": "Pyrazinamide",
      "target_field": "dst_pheno_pyrazinamide",
      "probability": 0.4819,
      "percentage": 48.2,
      "prediction": "Sensitive",
      "model_breakdown": {
        "cxr_probability": 0.5210,
        "genomic_probability": 0.4420,
        "fusion_probability": 0.4819
      }
    }
  },
  "highest_predicted_resistance": {
    "antibiotic": "RIF",
    "antibiotic_name": "Rifampicin",
    "probability": 0.8125,
    "percentage": 81.2
  }
}
```

### Key Properties of the Unified Response:
1. **Independent Marginal Probabilities**: All five antibiotic probabilities are independent marginal outputs from their respective Model C late-fusion pipelines. They do **NOT** sum to 1, and no Softmax normalization is applied.
2. **Purely Numerical Highest Resistance Field**: The `highest_predicted_resistance` field is strictly a descriptive sorting/ranking display field based on `max(probability)` across the five independent predictions. It must **NOT** be described, interpreted, or presented as a clinical recommendation, diagnosis, MDR alert, treatment recommendation, or medical decision.
3. **Provisional 0.5 Research Threshold**: The `prediction` classification ("Resistant" vs. "Sensitive") is based strictly on the uncalibrated, provisional research threshold of 0.50, provided solely for investigational exploration.

---

## 9. EXISTING FILES THAT SHOULD BE MODIFIED

1. `backend/inference_config.py`:
   - Add `ANTIBIOTIC_CONFIG` dictionary defining model paths, target mappings, and scaler configurations for all 5 drugs.
   - Define canonical `GENOMIC_FEATURES_36` list and `PROVISIONAL_RESEARCH_THRESHOLD = 0.50`.
2. `backend/app.py`:
   - Initialize and warm the `MultiAntibioticEngine` singleton at startup.
   - Register route `POST /api/antibiotics/predict`.
   - Update `GET /health` to report multi-antibiotic engine readiness.
3. `frontend/src/App.jsx`:
   - Add a "5-Antibiotic Resistance Profile" panel in the Live Diagnostics view.
4. `frontend/src/MultimodalDecisionPanel.jsx`:
   - Integrate multi-antibiotic resistance tabs / visual status badges alongside decision fusion.

---

## 10. NEW FILES THAT SHOULD BE CREATED

1. `backend/utils/multi_antibiotic_engine.py`:
   - Core inference engine loading all 15 models + 5 scalers into memory, performing preprocessing, logit projection, and late-fusion inference.
2. `backend/test_multi_antibiotic_integration.py`:
   - Automated integration and determinism test suite verifying API contracts, probability ranges, and mathematical reproducibility.
3. `frontend/src/AntibioticResistancePanel.jsx`:
   - React UI component presenting the 5-drug resistance panel, progress meters, and research disclaimer badges.
4. `datasets/processed/five_antibiotic_integration_verification.json`:
   - Machine-readable verification record archiving post-integration test runs and cryptographic checksums.

---

## 11. FILES THAT MUST REMAIN FROZEN

The following **228 project artifacts** verified during the Global Audit must remain **100% FROZEN and UNTOUCHED**:

1. **PyTorch Checkpoints (`.pt`)**:
   - `backend/models/checkpoints/exp01_resnet18_best.pt`
   - `datasets/processed/model_results/inh/checkpoints/primary_best.pt`
   - `datasets/processed/model_results/emb/checkpoints/primary_best.pt`
   - `backend/models/str/str_resnet18_best.pt`
   - `backend/models/pza/pza_resnet18_best.pt`
   - All fold checkpoints (`fold_1_best.pt` through `fold_5_best.pt` for INH, EMB, STR, PZA).
2. **XGBoost Model Files (`.json`)**:
   - `backend/models/checkpoints/exp02a_xgboost_best.json`
   - `backend/models/inh/inh_xgboost_best.json`
   - `backend/models/emb/emb_xgboost_best.json`
   - `backend/models/str/str_xgboost_best.json`
   - `backend/models/pza/pza_xgboost_best.json`
   - All fold XGBoost JSON checkpoints.
3. **Scaler Files (`.joblib`)**:
   - `backend/models/checkpoints/exp02a_scaler.joblib`
   - `backend/models/inh/inh_xgboost_scaler.joblib`
   - `backend/models/emb/emb_xgboost_scaler.joblib`
   - `backend/models/str/str_xgboost_scaler.joblib`
   - `backend/models/pza/pza_xgboost_scaler.joblib`
4. **Logistic Regression Fusion Artifacts (`.joblib`, `.json`)**:
   - `backend/models/checkpoints/exp03a_late_fusion_meta.joblib`
   - `backend/models/inh/inh_fusion_logistic_regression.json`
   - `backend/models/emb/emb_fusion_logistic_regression.joblib` & `.json`
   - `backend/models/str/str_fusion_logistic_regression.joblib` & `.json`
   - `backend/models/pza/pza_fusion_logistic_regression.joblib` & `.json`
5. **Prediction Ledgers & Datasets (`.csv`)**:
   - All OOF, primary validation, and test prediction CSVs across RIF, INH, EMB, STR, and PZA.
   - All training splits (`splits.csv`, `genomic_features.csv`, etc.).
6. **Training Logs & Reports (`.md`, `.txt`, `.log`)**:
   - All completion reports, audit summaries, and training logs.
7. **Clinical Guidance & Knowledge Base Files**:
   - `backend/models/tb_knowledge_base.json` (remains 100% FROZEN; no clinical guidance or medication changes)
   - `backend/utils/clinical_guidance_engine.py` (remains 100% FROZEN; no clinical interpretation modifications)

---

## 12. MODEL CACHING STRATEGY

To ensure low latency ($<200$ ms per inference request) and avoid repeated disk I/O:

1. **Singleton Class Initialization**:
   - `MultiAntibioticEngine` instantiated during Flask startup.
   - Pre-loads all 5 PyTorch ResNet-18 models, 5 XGBoost boosters, 5 scalers, and 5 Logistic Regression heads.
2. **Memory Footprint**:
   - 5 PyTorch models $\times$ 44.8 MB $\approx$ 224 MB.
   - 5 XGBoost models $\times$ 0.2 MB $\approx$ 1 MB.
   - 5 Scalers + Fusion models $\approx$ 0.1 MB.
   - **Total Memory Overhead**: $\approx 226$ MB RAM (lightweight and safe for server deployment).
3. **Execution Safety**:
   - PyTorch models set permanently to `.eval()` mode.
   - Inference wrapped strictly inside `torch.no_grad()`.
   - Booster and PyTorch objects are stateless during evaluation, ensuring thread-safe concurrent inference.

---

## 13. ERROR HANDLING

1. **Missing CXR Image**:
   - Return HTTP `400 Bad Request`: `{"error": "CXR image file is required for multi-antibiotic analysis."}`.
2. **Corrupted or Unreadable Image**:
   - Catch PIL/Torchvision exceptions and return HTTP `400 Bad Request`: `{"error": "Failed to decode CXR image file."}`.
3. **Missing Genomic Input**:
   - If genomics file/payload is missing entirely, return HTTP `400 Bad Request`.
4. **Missing Features / Wrong Feature Count**:
   - Re-index incoming columns against `GENOMIC_FEATURES_36`.
   - Impute missing columns with baseline medians/zeros and append an informational warning array in the JSON response:  
     `"warnings": ["Imputed 3 missing genomic features with baseline values."]`
5. **Wrong Feature Ordering**:
   - Enforce explicit column reordering: `X_genomic_df = X_genomic_df[GENOMIC_FEATURES_36]`.
6. **Model Loading Failure**:
   - In `MultiAntibioticEngine.__init__`, verify existence of every artifact. Raise `RuntimeError` immediately at startup if any frozen model file is inaccessible.
7. **Invalid Probability Range**:
   - Enforce hard bounds via `np.clip(prob, 0.0, 1.0)` on all intermediate and final outputs.

---

## 14. TEST PLAN

The integration test suite (`backend/test_multi_antibiotic_integration.py`) will execute:

1. **Individual Antibiotic Unit Tests**:
   - Test RIF, INH, EMB, STR, and PZA individually with synthetic inputs.
   - Verify that Model A, Model B, and Model C produce valid outputs.
2. **Full Multi-Antibiotic Inference Test**:
   - Run a test condition through all five pipelines simultaneously.
   - Verify that 5 distinct float probabilities in $[0.0, 1.0]$ are returned.
3. **Model Mapping Isolation Test**:
   - Assert that changing RIF mutations impacts only RIF predictions and does not leak into INH, EMB, STR, or PZA.
4. **Probability Range & Logit Clipping Test**:
   - Test extreme edge cases ($p = 0.0, p = 1.0$) to verify that logit clipping with $\epsilon = 10^{-6}$ never produces `NaN` or `Inf`.
5. **Deterministic Inference Test**:
   - Run the exact same image and genomic vector 10 consecutive times.
   - Assert that output probabilities match to 6 decimal places across all runs.
6. **Invalid Input Handling Test**:
   - Verify that corrupted images, non-numeric genomic values, and missing fields return HTTP 400.
7. **Cryptographic Integrity Hash Regression Test**:
   - Compute MD5 hashes of all 228 frozen artifacts before and after tests to prove zero file modification.

---

## 15. RIF CALIBRATION HANDLING

### Actual Inspection Findings
1. Inspection of `backend/run_final_comparison.py` (lines 199–202) reveals:
   ```
   SECTION 4: CALIBRATION
   Status: NOT IMPLEMENTED (pending)
   ```
2. Inspection of `backend/run_exp03a_fusion.py` confirms that `exp03a_late_fusion_meta.joblib` outputs the raw meta-learner probability (`multimodal_late_prob`).
3. Inspection of `datasets/processed/model_predictions/exp03a_late_fusion_preds.csv` confirms that the archived RIF fusion predictions are the uncalibrated meta-learner probabilities.

### Resolution & Protocol
- **Decision**: The integration will use the **frozen uncalibrated Model C probability output** directly from `exp03a_late_fusion_meta.joblib`.
- This ensures **100% methodological parity** across all five drugs (RIF, INH, EMB, STR, PZA), as all five use identical logistic regression late fusion on uncalibrated Model A and Model B logits.
- **Rule**: NO new calibration or probability scaling will be performed during this integration phase.

---

## 16. SAFETY / SCOPE

1. **Independence of Probabilities**:
   - Each antibiotic prediction is an independent marginal posterior probability.
   - **Softmax is strictly prohibited**: Probabilities do NOT sum to 1.
2. **Provisional Research Threshold**:
   - The $0.50$ threshold is an arbitrary, provisional research cutoff. It is **NOT clinically validated**.
3. **Research Prototype Scope**:
   - The platform is strictly an investigational research prototype for academic decision support.
   - It does **NOT** provide clinical diagnoses, treatment recommendations, or medical prescriptions.
   - All UI panels and API responses will maintain prominent, non-dismissible clinical safety banners.

---

## 17. FINAL READINESS ASSESSMENT

```
================================================================================
FINAL READINESS STATUS: READY FOR IMPLEMENTATION
================================================================================
Blockers: NONE (0)
Missing Artifacts: NONE (0)
Mismatched Shapes: NONE (0)
Architectural Ambiguities: RESOLVED (100%)
================================================================================
```

All 15 frozen models across RIF, INH, EMB, STR, and PZA are accounted for, verified on disk, mathematically characterized, and ready to be integrated into the unified inference pipeline.

---
*Report archived at `datasets/processed/final_integration_phase1_architecture_report.md`.*
