# TB-OS V2.0 — Multimodal Tuberculosis Antibiotic Resistance Prediction Research Prototype

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-189FDD)](https://xgboost.readthedocs.io/)
[![Flask](https://img.shields.io/badge/Flask-2.3.3-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![React 18](https://img.shields.io/badge/React-18.3.1-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8.0.10-646CFF?logo=vite&logoColor=white)](https://vitejs.dev/)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-F59E0B)]()

> **CRITICAL SCIENTIFIC & MEDICAL DISCLAIMER**  
> **TB-OS V2.0 is an investigational research prototype developed strictly for educational and scientific research.**  
> It is **NOT** a clinically validated medical device, has **NOT** received regulatory clearance (FDA, CE-IVD, CDSCO, or WHO), and must **NEVER** be used as a substitute for professional clinical diagnosis, laboratory drug susceptibility testing (DST), or medical treatment decisions.

---

## 1. Project Overview

**TB-OS V2.0** is a multimodal artificial intelligence research prototype designed to predict drug resistance in *Mycobacterium tuberculosis* across five first- and second-line antibiotics. By integrating patient **Chest Radiographs (CXR)** with **processed 36-feature genomic profiles** extracted from whole-genome sequencing (WGS), TB-OS investigates whether multimodal late fusion improves resistance classification compared to unimodal imaging or genomics alone.

The system features **15 frozen machine learning models** organized into five antibiotic-specific binary classification pipelines, a production-grade Flask REST API with cached singleton inference, and an interactive dark-mode neural dashboard built with React and Vite.

---

## 2. Research Objective & Scope Boundaries

### Core Research Objective
To evaluate whether combining macroscopic anatomical pathology from chest X-rays with microscopic genomic variant markers via mathematical late fusion enhances predictive performance for individual antibiotic resistance targets compared to single-modality baselines.

### Architectural & Scope Guarantees
- **Five Independent Binary Targets**: Predicts resistance for **RIF, INH, EMB, STR, and PZA** independently using separate Sigmoid-activated pipelines.
- **NO Softmax Multiclass Competition**: The five predicted probabilities represent independent marginal risks. They **do not sum to 100%**, and no drug competes with another for probability mass.
- **No Proxy Assumptions**: Rifampicin (RIF) resistance is evaluated solely as a marker for RIF resistance; it is **never** used as a proxy for multi-drug resistance across all agents.
- **No Mechanism of Action (MoA) Module**: The experimental MoA module was deprecated and is **not** present in the V2.0 inference pipeline.
- **No Clinical Prescriptions or Regimen Selection**: The system does **not** generate MDR/XDR diagnoses, treatment regimens, dosages, or therapeutic decisions.
- **Single Source of Truth**: All predictions are computed exclusively by the backend inference engine (`MultiAntibioticEngine`). The frontend performs zero machine learning calculations or probability normalization.

---

## 3. Supported Antibiotics & Phenotypic Targets

The system predicts resistance probabilities against five distinct anti-tubercular agents based on standardized phenotypic Drug Susceptibility Testing (DST) ground-truth labels from the TB Portals consortium:

| Code | Antibiotic Name | Drug Class | Phenotypic DST Target Field | Primary Resistance Genes Sampled |
|:---:|:---|:---|:---|:---|
| **RIF** | Rifampicin | Rifamycins (First-line) | `dst_pheno_rifampicin` | *rpoB*, *rpoC* |
| **INH** | Isoniazid | Hydrazides (First-line) | `dst_pheno_isoniazid` | *katG*, *inhA*, *fabG1*, *ahpC* |
| **EMB** | Ethambutol | Arabinogalactan inhibitor | `dst_pheno_ethambutol` | *embB*, *embA* |
| **STR** | Streptomycin | Aminoglycosides (Second-line) | `dst_pheno_streptomycin` | *rpsL*, *rrs*, *gid* |
| **PZA** | Pyrazinamide | Pyrazinoic acid prodrug | `dst_pheno_pyrazinamide` | *pncA* |

---

## 4. Cohort Composition & Patient-Level Splits

Each antibiotic pipeline is trained, validated, and evaluated on an **antibiotic-specific cohort** derived from genuine patient clinical encounters in the TB Portals March 2025 release.

### Verified Cohort Summary

| Antibiotic | Total Conditions | Unique Patients | Train Cohort (Cond / Pt) | Validation Cohort (Cond / Pt) | Held-Out Test Set (Cond / Pt) | Cross-Split Patient Overlap |
|:---:|---:|---:|---:|---:|---:|:---:|
| **RIF** | 2,284 | 2,283 | 1,598 / 1,597 | 229 / 229 | 457 / 457 | **0 (Zero)** |
| **INH** | 2,251 | 2,250 | 1,572 / 1,571 | 227 / 227 | 452 / 452 | **0 (Zero)** |
| **EMB** | 2,172 | 2,171 | 1,505 / 1,504 | 224 / 224 | 443 / 443 | **0 (Zero)** |
| **STR** | 970 | 969 | 680 / 679 | 110 / 110 | 180 / 180 | **0 (Zero)** |
| **PZA** | 906 | 906 | 644 / 644 | 94 / 94 | 168 / 168 | **0 (Zero)** |

> [!NOTE]
> **Data Integrity Notice**: Cohort sizes vary between antibiotics due to laboratory testing availability in the underlying clinical database. These figures represent antibiotic-specific clinical conditions and must **never** be summed together as a count of unique patients. All splits strictly enforce zero patient overlap between train, validation, and test subsets.

---

## 5. Model Architecture & Mathematical Methodology

The system deploys **15 frozen models** (3 tiers $\times$ 5 antibiotics):

```mermaid
graph TD
    A[Patient Inputs] --> B[CXR Image: 224x224 RGB]
    A --> C[Genomic Profile: 36 Features]
    
    subgraph "Per-Antibiotic Binary Pipeline (x5)"
        B --> D[Model A: CXR ResNet-18]
        C --> E[Model B: Genomic XGBoost]
        
        D -->|p_cxr| F[Logit Transform: logit(p_cxr)]
        E -->|p_gen| G[Logit Transform: logit(p_gen)]
        
        F --> H[Model C: Late Fusion Meta-Learner]
        G --> H
        H -->|Sigmoid| I[Independent Resistance Probability]
    end
    
    I --> J[Unified Response Payload]
```

### 1. Model A — Chest Radiograph Model (CXR)
- **Architecture**: Pretrained `ResNet-18` feature backbone adapted for binary single-logit output.
- **Input Preprocessing**: Resized to $224 \times 224$ RGB, normalized with standard ImageNet parameters ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$).
- **Inference**: Produces raw logit output mapped via Sigmoid to $p_{\text{CXR}} \in [0.0, 1.0]$.

### 2. Model B — Genomic Feature Model
- **Architecture**: Gradient Boosted Trees via `XGBoost`.
- **Input Representation**: A canonical **36-feature vector** containing:
  - Lineage markers (*lin_lineage2*, *lin_lineage4*, *lin_lineage3*, *lin_La1*, etc.)
  - Binary mutation status for 24 high-frequency resistance-associated genes (*rpoB*, *katG*, *pncA*, *embB*, *gyrA*, *rpsL*, etc.)
  - Specimen and sequencing counts (*n_genomic_specimens*, *n_sequencing_runs*)
  - Baseline patient demographics (*age_of_onset*, *sex_Male*, *sex_Female*)
- **Scaling**: Scikit-learn `StandardScaler` fitted on training partitions (RIF scales 3 continuous features; INH/EMB/STR/PZA scale all 36 features).
- **Inference**: Evaluates feature matrix to output $p_{\text{genomic}} \in [0.0, 1.0]$.

### 3. Model C — Multimodal Late Fusion
- **Architecture**: Regularized Logistic Regression meta-learner fit on Out-Of-Fold (OOF) cross-validation training predictions.
- **Mathematical Formulation**:
  1. Epsilon-clipped logit transform ($\epsilon = 10^{-6}$):
     $$\text{logit}(p) = \ln\left(\frac{\text{clip}(p, \epsilon, 1-\epsilon)}{1 - \text{clip}(p, \epsilon, 1-\epsilon)}\right)$$
  2. Linear meta-combination:
     $$z = \beta_0 + \beta_{\text{CXR}} \cdot \text{logit}(p_{\text{CXR}}) + \beta_{\text{gen}} \cdot \text{logit}(p_{\text{genomic}})$$
  3. Sigmoid activation:
     $$p_{\text{fusion}} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

---

## 6. Model Benchmark & Evaluation Results

All performance metrics below are recorded from the **held-out, untouched test sets** using the frozen model checkpoints:

| Antibiotic | Modality | Test Set Size ($N$) | ROC-AUC | PR-AUC | Accuracy ($p \ge 0.50$) | Sensitivity | Specificity | F1-Score |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **RIF** | Model A (CXR ResNet-18) | 457 | 0.7589 | 0.7371 | 0.6608 | 0.7661 | 0.5649 | 0.6830 |
| | Model B (Genomics XGBoost) | 457 | 0.9623 | 0.9470 | 0.9628 | 0.9495 | 0.9749 | 0.9606 |
| | **Model C (Late Fusion)** | 457 | **0.9481** | **0.9394** | **0.8928** | **0.8991** | **0.8870** | **0.8889** |
| **INH** | Model A (CXR ResNet-18) | 452 | 0.7443 | 0.7731 | 0.6814 | 0.5992 | 0.7721 | 0.6636 |
| | Model B (Genomics XGBoost) | 452 | 0.9739 | 0.9780 | 0.9602 | 0.9409 | 0.9814 | 0.9612 |
| | **Model C (Late Fusion)** | 452 | **0.9751** | **0.9778** | **0.9602** | **0.9409** | **0.9814** | **0.9612** |
| **EMB** | Model A (CXR ResNet-18) | 443 | 0.7396 | 0.5564 | 0.7246 | 0.4604 | 0.8454 | 0.5120 |
| | Model B (Genomics XGBoost) | 443 | 0.9245 | 0.7963 | 0.8691 | 0.9281 | 0.8421 | 0.8165 |
| | **Model C (Late Fusion)** | 443 | **0.9353** | **0.8372** | **0.6862\*** | **0.0000\*** | **1.0000** | **0.0000\*** |
| **STR** | Model A (CXR ResNet-18) | 180 | 0.6376 | 0.7280 | 0.6000 | 0.8585 | 0.2297 | 0.7165 |
| | Model B (Genomics XGBoost) | 180 | 0.9341 | 0.9624 | 0.8889 | 0.9057 | 0.8649 | 0.9057 |
| | **Model C (Late Fusion)** | 180 | **0.9360** | **0.9631** | **0.8889** | **0.9434** | **0.8108** | **0.9091** |
| **PZA** | Model A (CXR ResNet-18) | 168 | 0.6781 | 0.6042 | 0.5298 | 0.0128 | 0.9778 | 0.0247 |
| | Model B (Genomics XGBoost) | 168 | 0.9390 | 0.9263 | 0.9226 | 0.8974 | 0.9444 | 0.9150 |
| | **Model C (Late Fusion)** | 168 | **0.9402** | **0.9279** | **0.9167** | **0.8718** | **0.9556** | **0.9067** |

*\*Note on EMB Model C: Late fusion probabilities on the held-out EMB test partition span $[0.0384, 0.4990]$. Because all test probabilities fall below the provisional $0.50$ cutoff, test-set sensitivity and F1 evaluate to 0.0000 at this fixed operating point despite strong ranking discrimination ($\text{ROC-AUC} = 0.9353, \text{PR-AUC} = 0.8372$). This demonstrates why $0.50$ is a provisional research threshold rather than a clinically validated decision threshold.*

---

## 7. Serial Demonstration Dataset (500 Pairs)

To facilitate demonstration and integration testing without memorizing complex UUID identifiers, a serial demonstration pool of **exactly 500 verified multimodal pairs** is provided in:

`datasets/processed/serial_demo_dataset/`

### Directory Layout

```text
datasets/processed/serial_demo_dataset/
├── X - RAY/                      # 500 validated Chest X-ray images (PNG format)
│   ├── CXR_00001.png
│   ├── CXR_00002.png
│   └── ... CXR_00500.png
├── GENOMICS/                     # 500 validated 36-feature genomic profiles (CSV format)
│   ├── GENOMIC_00001.csv
│   ├── GENOMIC_00002.csv
│   └── ... GENOMIC_00500.csv
├── manifest.csv                  # Complete 500-sample index with split provenance
├── PAIR_LOOKUP.txt               # Text lookup cards for manual demonstration
├── README_SERIAL_DEMO_DATASET.md # Documentation of serial numbering convention
├── SERIAL_DEMO_DATASET_REPORT.md # Initial 457-pair verification report
└── EXTENSION_457_TO_500_REPORT.md # Forensic extension report (457 -> 500 pairs)
```

### Multimodal Pairing Rule
Matching pairs share identical 5-digit zero-padded serial numbers:
$$\mathbf{CXR\_XXXXX.png} \iff \mathbf{GENOMIC\_XXXXX.csv}$$

- **`00001` through `00457` (457 pairs)**: Drawn from the frozen, held-out RIF test partition (`split == 'test'`).
- **`00458` through `00500` (43 pairs)**: Extended from genuine held-out validation encounters (`split == 'validation'`).

*Note: The serial number is a convenience alias. All pairings are forensically linked via `condition_id`.*

---

## 8. Repository Structure

```text
.
├── README.md                            # Primary project documentation (this file)
├── README_AUDIT_REPORT.md               # Evidence-based workspace audit report
│
├── backend/                             # Python / Flask API server
│   ├── app.py                           # Application entry point & REST routes
│   ├── config.py                        # Environment & SQLite/PostgreSQL configuration
│   ├── inference_config.py              # Model thresholds & inference parameters
│   ├── models.py                        # SQLAlchemy database models (predictions, telemetry)
│   ├── requirements.txt                 # Backend Python package requirements
│   ├── test_multi_antibiotic_api.py     # 15-point automated backend test suite
│   ├── models/                          # Frozen model weights & metadata
│   │   ├── checkpoints/                 # RIF checkpoints (exp01_resnet18, exp02a_xgboost, etc.)
│   │   ├── inh/                         # INH checkpoints & scalers
│   │   ├── emb/                         # EMB checkpoints & scalers
│   │   ├── str/                         # STR checkpoints & scalers
│   │   └── pza/                         # PZA checkpoints & scalers
│   └── utils/                           # Engine logic & utilities
│       ├── multi_antibiotic_engine.py   # MultiAntibioticEngine (15-model singleton)
│       ├── iqa_engine.py                # Image Quality Assessment
│       ├── decision_fusion_engine.py    # Modality fusion gating
│       ├── report_engine.py             # Diagnostic report generator
│       └── xai_engine.py                # Explainable AI utilities
│
├── frontend/                            # React 18 / Vite single-page application
│   ├── package.json                     # Frontend scripts and npm dependencies
│   ├── index.html                       # HTML entry point
│   ├── test_phase4_frontend.js          # 26-point automated frontend test suite
│   └── src/
│       ├── App.jsx                      # Main navigation shell & view router
│       ├── AntibioticResistanceDashboard.jsx # 5-Antibiotic interactive dashboard
│       ├── services/
│       │   └── antibioticPredictionApi.js    # Backend API client & response validator
│       └── utils/
│           └── probabilityBands.js      # 3-level visual probability band mapping
│
└── datasets/
    └── processed/
        ├── splits.csv                   # Patient-level split definitions (RIF)
        ├── splits_inh.csv               # Patient-level splits (INH)
        ├── splits_emb.csv               # Patient-level splits (EMB)
        ├── splits_str.csv               # Patient-level splits (STR)
        ├── splits_pza.csv               # Patient-level splits (PZA)
        ├── pre_phase2_hashes.json       # Cryptographic MD5 hash ledger for 20 artifacts
        └── serial_demo_dataset/         # 500 serial-numbered CXR ↔ Genomic demo pairs
```

---

## 9. Prerequisites

Before installing the project, verify that your machine has the following tools installed:

- **Python**: Version `3.11` (recommended and verified).
- **Node.js**: Version `18.x` or higher (verified on Node `24.19.0`).
- **npm**: Version `9.x` or higher.
- **Git**: Installed and configured.
- **Operating System**: Windows (PowerShell examples provided), Linux, or macOS.

---

## 10. Installation & Setup

### Step 1: Clone or Open the Repository
```powershell
cd "c:\Users\Ullas gowda\OneDrive\Desktop\Major Project"
```

### Step 2: Backend Setup (Python Virtual Environment)

1. Create a Python virtual environment:
   ```powershell
   python -m venv venv
   ```
2. Activate the virtual environment:
   - **Windows (PowerShell)**:
     ```powershell
     .\venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS**:
     ```bash
     source venv/bin/activate
     ```
3. Install dependencies:
   ```powershell
   pip install -r backend/requirements.txt
   pip install torch torchvision xgboost
   ```

> [!TIP]
> **Database Configuration**: By default, the application runs in `development` mode using a local SQLite database (`instance/tb_system.db`). Setting up PostgreSQL is **not** required for local development, API testing, or running multi-antibiotic predictions.

### Step 3: Frontend Setup (Node.js)

1. Navigate to the frontend directory:
   ```powershell
   cd frontend
   ```
2. Install npm dependencies:
   ```powershell
   npm install
   ```
3. Return to the root directory:
   ```powershell
   cd ..
   ```

---

## 11. Starting the Application

### 1. Start the Flask Backend Server
In your first terminal (with the virtual environment activated):

```powershell
cd backend
python app.py
```
- The backend will initialize the `MultiAntibioticEngine`, load all 15 frozen model artifacts into memory, and listen at:  
  **`http://127.0.0.1:5000`**

### 2. Start the Vite Frontend Development Server
In a second terminal:

```powershell
cd frontend
npm run dev
```
- The frontend will compile and start the local development server at:  
  **`http://localhost:5173`**

### 3. Open the Antibiotic Resistance Dashboard
Open your browser and navigate to:
- Direct Dashboard Link: **`http://localhost:5173/#antibiotics`**  
*(Or click the **ANTIBIOTIC RESISTANCE** button in the top navigation header).*

---

## 12. Running a Prediction via Dashboard

1. **Locate Demo Files**:
   - Navigate to `datasets/processed/serial_demo_dataset/`.
   - Select matching files, for example:
     - CXR: `X - RAY/CXR_00001.png`
     - Genomics: `GENOMICS/GENOMIC_00001.csv`
2. **Upload Files**:
   - Drag or browse `CXR_00001.png` into the **Chest X-ray Image (CXR)** box.
   - Drag or browse `GENOMIC_00001.csv` into the **Genomic Data (CSV / JSON)** box.
3. **Optional Identifiers**:
   - Enter an optional Patient ID (e.g., `DEMO-PT-001`) or Condition ID.
4. **Execute**:
   - Click the **Run Prediction** button.
5. **View Results**:
   - **Highest Predicted Resistance**: Summarizes the largest numerical probability among the five targets.
   - **Five Drug Cards**: Each card displays probability percentage, visual band badge, threshold marker, and an expandable model breakdown showing CXR %, Genomics %, and Late Fusion %.
   - **Overview Bar Chart**: Shows comparative probability bars across all five antibiotics.

---

## 13. REST API Specification

### Health Check Endpoint
Check server status and confirm that the multi-antibiotic engine is cached and ready:

- **Method**: `GET`
- **URL**: `http://127.0.0.1:5000/health`
- **Sample Response**:
  ```json
  {
    "status": "API is running",
    "version": "1.0.0",
    "models_loaded": true,
    "multi_antibiotic_engine": "ready",
    "database": "connected"
  }
  ```

---

### Five-Antibiotic Prediction Endpoint
Executes multimodal inference across all 15 frozen models:

- **Method**: `POST`
- **URL**: `http://127.0.0.1:5000/api/antibiotics/predict`
- **Content-Type**: `multipart/form-data`

#### Request Parameters
| Parameter | Type | Required | Description |
|:---|:---:|:---:|:---|
| `image` | File | **Yes** | Chest X-ray image (`.png`, `.jpg`, `.jpeg`). |
| `genomics` | File / Text | **Yes** | Genomic data: CSV file, JSON file, or raw string containing canonical 36 features. |
| `patient_id` | Text | No | Optional identifier for audit tracking. |
| `condition_id` | Text | No | Optional clinical encounter identifier. |

#### Example cURL Command
```bash
curl -X POST http://127.0.0.1:5000/api/antibiotics/predict \
  -F "image=@datasets/processed/serial_demo_dataset/X - RAY/CXR_00001.png" \
  -F "genomics=@datasets/processed/serial_demo_dataset/GENOMICS/GENOMIC_00001.csv" \
  -F "patient_id=PT-DEMO-001" \
  -F "condition_id=COND-DEMO-001"
```

#### Verified JSON Response Structure
```json
{
  "status": "success",
  "patient_id": "PT-DEMO-001",
  "condition_id": "COND-DEMO-001",
  "threshold": 0.50,
  "threshold_type": "Provisional Research Threshold — Not Clinically Validated",
  "disclaimer": "PROVISIONAL RESEARCH PROTOTYPE: For investigational and educational use only. Not clinically validated for medical diagnosis or treatment decisions. All predictions reflect independent research model outputs.",
  "predictions": {
    "RIF": {
      "antibiotic_name": "Rifampicin",
      "target_field": "dst_pheno_rifampicin",
      "probability": 0.0512,
      "percentage": 5.12,
      "prediction": "Sensitive",
      "model_breakdown": {
        "cxr_probability": 0.0068,
        "genomic_probability": 0.0759,
        "fusion_probability": 0.0512
      }
    },
    "INH": {
      "antibiotic_name": "Isoniazid",
      "target_field": "dst_pheno_isoniazid",
      "probability": 0.2795,
      "percentage": 27.95,
      "prediction": "Sensitive",
      "model_breakdown": {
        "cxr_probability": 0.1533,
        "genomic_probability": 0.1427,
        "fusion_probability": 0.2795
      }
    },
    "EMB": {
      "antibiotic_name": "Ethambutol",
      "target_field": "dst_pheno_ethambutol",
      "probability": 0.3371,
      "percentage": 33.71,
      "prediction": "Sensitive",
      "model_breakdown": {
        "cxr_probability": 0.0283,
        "genomic_probability": 0.0762,
        "fusion_probability": 0.3371
      }
    },
    "STR": {
      "antibiotic_name": "Streptomycin",
      "target_field": "dst_pheno_streptomycin",
      "probability": 0.4791,
      "percentage": 47.91,
      "prediction": "Sensitive",
      "model_breakdown": {
        "cxr_probability": 0.4925,
        "genomic_probability": 0.2583,
        "fusion_probability": 0.4791
      }
    },
    "PZA": {
      "antibiotic_name": "Pyrazinamide",
      "target_field": "dst_pheno_pyrazinamide",
      "probability": 0.2218,
      "percentage": 22.18,
      "prediction": "Sensitive",
      "model_breakdown": {
        "cxr_probability": 0.4865,
        "genomic_probability": 0.0197,
        "fusion_probability": 0.2218
      }
    }
  },
  "highest_predicted_resistance": {
    "antibiotic": "STR",
    "antibiotic_name": "Streptomycin",
    "probability": 0.4791,
    "percentage": 47.91
  }
}
```

---

## 14. Running Automated Tests

The repository includes comprehensive, automated test suites for both the backend and frontend:

### 1. Run Backend Integration Tests (15 Tests)
```powershell
cd backend
python test_multi_antibiotic_api.py
```
- **Coverage**:
  - Validates HTTP 200 on multipart/form-data requests.
  - Validates HTTP 400 for missing CXR, missing genomics, corrupted images, and empty files.
  - Verifies presence of all 5 antibiotics with probabilities bounded in $[0.0, 1.0]$.
  - Verifies independent probabilities (no Softmax, not summing to 1.0).
  - Verifies deterministic repeat inference (zero randomness).
  - Checks `/health` endpoint status.
  - Verifies cryptographic MD5 hashes of all 20 protected model artifacts against `datasets/processed/pre_phase2_hashes.json`.

### 2. Run Frontend Integration Tests (26 Tests)
```powershell
cd frontend
node test_phase4_frontend.js
```
- **Coverage**:
  - Component initialization and DOM rendering.
  - CXR and genomics file upload controls and state management.
  - Form validation (Run button disabled until inputs are present).
  - Correct rendering of all 5 antibiotic cards with model breakdowns.
  - Probability band styling (Green $>60\%$, Yellow $40\%\text{--}60\%$, Red $<40\%$).
  - Error banner rendering for HTTP 400 and network failure scenarios.
  - Navigation button placement and hash routing.

---

## 15. Frontend Visual Probability Bands

The frontend displays probabilities using a three-level visual styling helper (`probabilityBands.js`) designed to provide clear, intuitive visual hierarchy:

| Band | Probability Range | Label | UI Color | Card Theme | Meaning |
|:---:|:---:|:---:|:---:|:---:|:---|
| **High** | $p > 0.60$ ($> 60\%$) | `RESISTANT` | **Emerald Green** | Emerald gradient + glow | Elevated research resistance probability |
| **Medium** | $0.40 \le p \le 0.60$ ($40\%\text{--}60\%$) | `MEDIUM` | **Amber Yellow** | Amber gradient + glow | Borderline / intermediate probability band |
| **Low** | $p < 0.40$ ($< 40\%$) | `SENSITIVE` | **Rose Red** | Rose gradient + glow | Low research resistance probability |

> [!IMPORTANT]
> **Visualization Notice**: These bands are styling aids only. They do **not** modify the underlying binary research threshold ($0.50$) or alter the numerical probabilities produced by the backend.

---

## 16. Scientific Limitations & Research Integrity

1. **Investigational Prototype**: TB-OS V2.0 is an academic research prototype. It has not undergone formal clinical trials, multi-center prospective validation, or diagnostic certification.
2. **Provisional 0.50 Threshold**: The 0.50 classification threshold is a standard mathematical decision boundary. It has not been calibrated or optimized for specific clinical trade-offs between sensitivity and specificity in hospital settings.
3. **Modality Contribution**: As shown in empirical evaluations, the genomic model (Model B) accounts for the vast majority of predictive power across all drugs. Late fusion with CXR yields modest gains on some targets (INH, EMB, STR, PZA) and slight decreases on others (RIF). CXR alone shows modest discriminative capacity for antibiotic resistance.
4. **Cohort Specificity**: Models were trained on data from the TB Portals international consortium. Performance may vary when applied to diverse patient populations, novel lineage distributions, or different digital radiography hardware.
5. **Preprocessed Genomics**: The current model requires processed 36-feature variant inputs. It does not perform de novo bioinformatic variant calling from raw FASTQ/BAM files.

---

## 17. Current Implementation Status & Roadmap

- [x] **Phase 1**: Architecture verification, cohort audit, and 15-model inventory.
- [x] **Phase 2**: MultiAntibioticEngine singleton development and in-memory model caching.
- [x] **Phase 3**: Backend REST API `/api/antibiotics/predict` integration and error handling.
- [x] **Phase 4**: Frontend 5-Antibiotic Resistance Dashboard and visual probability bands.
- [x] **Phase 5**: Serial demonstration dataset creation (500 verified pairs) and cross-stack test automation.
- [ ] **Future Work**:
  - Automated bioinformatic pipeline to convert raw FASTQ/VCF files directly into 36-feature genomic vectors.
  - External clinical validation on independent geographic cohorts.
  - ROC operating point calibration for specific public health triage protocols.

---

## 18. Acknowledgements & Data Sources

- **Data Consortium**: Tuberculosis Portals Program (National Institute of Allergy and Infectious Diseases / NIH).
- **Imaging Data**: TB Portals de-identified digital chest radiographs (DICOM to standardized RGB PNG).
- **Genomic Data**: TB Portals Whole Genome Sequencing repository and phenotypic DST laboratory records.
- **Frameworks**: PyTorch, XGBoost, Scikit-Learn, Flask, React, and Vite.