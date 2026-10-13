# TB-OS V2.0 — WORKSPACE AUDIT & README VERIFICATION REPORT

**Report Date**: October 12, 2026  
**Target Repository**: `AI-Based-Antibiotic-Mechanism-Prediction-TB` (TB-OS V2.0)  
**File Created**: `README_AUDIT_REPORT.md`  
**Audit Protocol**: Strict Evidence-Based Audit & Read-Only Safety Protocol

---

## 1. Executive Summary

This report documents the comprehensive audit and complete replacement of the root `README.md` for **TB-OS V2.0: Multimodal Tuberculosis Antibiotic Resistance Prediction Research Prototype**. 

Prior to this audit, the root `README.md` was completely obsolete, describing a legacy prototype focused on sputum microscopy images and blood metabolomics (glucose, lactate, etc.) with synthetic Random Forest models and mandatory PostgreSQL setup. It contained zero documentation for the actual implemented research prototype: 5-antibiotic resistance prediction (RIF, INH, EMB, STR, PZA), 15 frozen models (CXR ResNet-18, Genomic XGBoost, and Late Fusion), the `MultiAntibioticEngine` singleton, the 500-pair serial demonstration dataset, and the modern React/Vite dashboard.

The root `README.md` has now been completely rewritten from first-principles evidence. All claims, metrics, file paths, endpoints, and commands were directly verified against actual workspace files and executable test suites. Zero application code, model checkpoints, scalers, weights, dataset splits, or database files were modified.

---

## 2. State of Root README Before Editing

The previous root `README.md` (260 lines) suffered from severe obsolescence:

| Dimension | Previous README Claim | Actual Implementation Today | Severity |
|:---|:---|:---|:---:|
| **Project Title** | "AI-Powered Tuberculosis Detection System" | "TB-OS V2.0 — Multimodal Tuberculosis Antibiotic Resistance Prediction Research Prototype" | Critical |
| **Scientific Objective** | Binary TB presence detection | Five independent antibiotic resistance risk predictions (RIF, INH, EMB, STR, PZA) | Critical |
| **Input Modalities** | Microscopy slides + 5 blood metabolites (glucose, lactate, creatinine, alanine, citrate) | Digital Chest Radiographs (CXR) + 36 canonical genomic variant/lineage features | Critical |
| **ML Models** | Two Random Forest classifiers trained on synthetic data | 15 frozen production models (5x ResNet-18, 5x XGBoost, 5x Late Fusion Logistic Regression) | Critical |
| **Database Requirement** | Mandatory PostgreSQL 12+ setup (`setup_db.py`, `psql` scripts) | Default SQLite database (`instance/tb_system.db`); PostgreSQL optional for production | High |
| **Primary API Route** | `POST /predict` (Metabolomics CSV + Image) | `POST /api/antibiotics/predict` (CXR Image + 36-feature Genomics) | Critical |
| **Frontend Setup** | `npm start` referencing `frontend.js` | Vite development server (`npm run dev`) with React 18 single-page application | High |
| **Antibiotic Coverage** | None (Zero mention of RIF, INH, EMB, STR, PZA) | Complete 5-drug portfolio independently evaluated | Critical |
| **Dataset Documentation** | Synthetic 2,000 images / 5,000 samples | Genuine TB Portals patient cohorts (2,284 RIF, 2,251 INH, 2,172 EMB, 970 STR, 906 PZA) | Critical |
| **Demonstration Pool** | None | 500 serial-numbered multimodal CXR ↔ Genomic pairs | High |

---

## 3. README Sections Created & Documented

The root `README.md` was rewritten to include the following 18 verified sections:

1. **Title & Badges**: Python 3.11, PyTorch 2.5.1, XGBoost 3.2.0, Flask 2.3.3, React 18.3.1, Vite 8.0.10.
2. **Critical Scientific & Medical Disclaimer**: Prominent notice that the system is an investigational research prototype, not a certified diagnostic device.
3. **Project Overview**: Accurate high-level description of multimodal CXR + genomics resistance prediction.
4. **Research Objective & Scope Boundaries**: Independent binary Sigmoid predictions; strict prohibition of Softmax normalization; no MoA module; no clinical prescribing logic.
5. **Supported Antibiotics & Phenotypic Targets**: Explicit mapping for RIF, INH, EMB, STR, and PZA to TB Portals DST target columns and sampled resistance genes.
6. **Cohort Composition & Patient-Level Splits**: Table documenting exact patient and condition counts across train, validation, and test partitions, verifying zero cross-split patient overlap.
7. **Model Architecture & Mathematical Methodology**: Full specification of Model A (ResNet-18), Model B (XGBoost 36-feature vector), and Model C (Epsilon-clipped logit late fusion).
8. **Model Benchmark & Evaluation Results**: Comprehensive benchmark table showing ROC-AUC, PR-AUC, Accuracy, Sensitivity, Specificity, and F1 across all 5 drugs on held-out test sets.
9. **Serial Demonstration Dataset (500 Pairs)**: Instructions and directory layout for `datasets/processed/serial_demo_dataset/`, pairing rule (`CXR_XXXXX.png` $\leftrightarrow$ `GENOMIC_XXXXX.csv`), and provenance breakdown (457 test + 43 validation).
10. **Repository Structure**: Verified relative directory tree explaining backend, frontend, models, and datasets.
11. **Prerequisites**: Verified software versions (Python 3.11, Node.js 18+, npm 9+).
12. **Installation & Setup**: Sequential virtual environment creation, pip installation, and npm installation.
13. **Starting the Application**: Exact commands for Flask backend (`http://127.0.0.1:5000`) and Vite frontend (`http://localhost:5173`).
14. **Running a Prediction via Dashboard**: Step-by-step user walkthrough using matching demo files.
15. **REST API Specification**: Detailed documentation and verified cURL/JSON examples for `GET /health` and `POST /api/antibiotics/predict`.
16. **Running Automated Tests**: Execution commands and test coverage descriptions for backend (`test_multi_antibiotic_api.py`) and frontend (`test_phase4_frontend.js`).
17. **Frontend Visual Probability Bands**: Specification of Green ($>60\%$), Yellow ($40\%\text{--}60\%$), and Red ($<40\%$) display bands and their non-clinical nature.
18. **Scientific Limitations & Research Integrity**: Detailed disclosure regarding clinical suitability, provisional 0.50 threshold, genomic dominance, and data distribution limits.
19. **Current Implementation Status & Roadmap**: Checklists for completed Phases 1–5 and planned future extensions.
20. **Acknowledgements & Data Sources**: Formal attribution to TB Portals (NIAID/NIH) and core ML frameworks.

---

## 4. Claims Verified Against Code and Reports

Every factual claim in the updated README was verified through automated checks or source inspection:

| Item | Verified Value / Fact | Evidence / Verification Method |
|:---|:---|:---|
| **Python Environment** | Python 3.11.0, torch 2.5.1+cpu, xgboost 3.2.0, sklearn 1.5.2, flask 2.3.3 | Active Python environment check |
| **All 20 Frozen Model Artifacts** | All 20 files exist and match cryptographic MD5 ledger | `test_multi_antibiotic_api.py` (Test 15) & `pre_phase2_hashes.json` |
| **Endpoint Contract** | `POST /api/antibiotics/predict` returns exact 5-drug dictionary | `backend/app.py` lines 907–1015, live test run |
| **Singleton Caching** | `MultiAntibioticEngine` loads all 15 models once at startup | `backend/utils/multi_antibiotic_engine.py` line 463 |
| **RIF Cohort Counts** | 2,284 conditions, 2,283 unique patients (Train: 1598, Val: 229, Test: 457) | `datasets/processed/data_preparation_report.txt` |
| **INH Cohort Counts** | 2,251 conditions, 2,250 unique patients (Train: 1572, Val: 227, Test: 452) | `datasets/processed/multi_antibiotic_dataset_summary.csv` |
| **EMB Cohort Counts** | 2,172 conditions, 2,171 unique patients (Train: 1505, Val: 224, Test: 443) | `datasets/processed/multi_antibiotic_dataset_summary.csv` |
| **STR Cohort Counts** | 970 conditions, 969 unique patients (Train: 680, Val: 110, Test: 180) | `datasets/processed/multi_antibiotic_dataset_summary.csv` |
| **PZA Cohort Counts** | 906 conditions, 906 unique patients (Train: 644, Val: 94, Test: 168) | `datasets/processed/multi_antibiotic_dataset_summary.csv` |
| **Serial Demo Count** | Exactly 500 PNG images and 500 CSV files (serials 00001 to 00500) | `Get-ChildItem` count: 500 CXR, 500 Genomics, 501 manifest rows |
| **Demo Provenance** | 457 frozen RIF test cohort + 43 validation cohort pairs | `datasets/processed/serial_demo_dataset/EXTENSION_457_TO_500_REPORT.md` |
| **Canonical Features** | Exactly 36 genomic features (lineages, top 24 genes, specimens, demographics) | `backend/utils/multi_antibiotic_engine.py` line 46 |
| **Probability Independence** | No Softmax used; probabilities do not sum to 1.0 | `backend/test_multi_antibiotic_api.py` (Tests 9, 11) |
| **Frontend Visual Bands** | Low (<40% Red), Medium (40-60% Yellow), High (>60% Green) | `frontend/src/utils/probabilityBands.js` |
| **Frontend Test Suite** | 26 automated integration tests pass | `node frontend/test_phase4_frontend.js` executed (26 passed, 0 failed) |
| **Backend Test Suite** | 15 automated integration tests pass | `python backend/test_multi_antibiotic_api.py` executed (15 passed, 0 failed) |
| **Live Prediction** | Real end-to-end inference on sample `00001` executed successfully | Live Python execution returned valid 5-drug JSON |

---

## 5. Items Not Verified or Left Unconfirmed

- **Raw TB Portals Archive**: The full 18-volume raw archive (`TB_Portals_CXRs_March_2025_01_of_18.zip`, etc.) is referenced in data preparation logs, but raw multi-gigabyte archives were intentionally not decompressed or scanned during this audit.
- **De Novo FASTQ Alignment**: Processing raw sequencing reads (FASTQ/BAM) into the 36-feature representation is bioinformatic pre-processing outside the repository runtime. The frontend and backend consume pre-extracted CSV/JSON tabular features only.
- **Production PostgreSQL Database**: While SQLite was fully validated as the default local development database, the optional PostgreSQL connection was not stress-tested against a live PostgreSQL server since the local environment uses SQLite.

---

## 6. Tests and Executable Verifications Performed

### A. Backend Automated Test Suite (`backend/test_multi_antibiotic_api.py`)
- **Execution Command**: `python test_multi_antibiotic_api.py` (Cwd: `backend/`)
- **Execution Time**: 5.089 seconds
- **Result**: **15 / 15 tests PASSED (OK)**
- **Verified Criteria**:
  1. Successful HTTP 200 prediction response on valid inputs.
  2. Missing CXR returns HTTP 400 with user-friendly error message.
  3. Missing genomics returns HTTP 400.
  4. Corrupted image bytes return HTTP 400.
  5. Empty/invalid genomic input returns HTTP 400.
  6. Response contains exactly RIF, INH, EMB, STR, PZA.
  7. Every probability is strictly in $[0.0, 1.0]$.
  8. Percentages equal probability $\times 100$.
  9. Probabilities are mathematically independent and do not sum to 1.0.
  10. `highest_predicted_resistance` correctly identifies the maximum numerical probability.
  11. No Softmax activation is present in backend code.
  12. Repeated inferences are 100% deterministic.
  13. `GET /health` endpoint reports `multi_antibiotic_engine: ready`.
  14. Clinical guidance engine is not invoked during multi-antibiotic prediction.
  15. All 20 protected model artifacts match cryptographic MD5 ledger hashes in `pre_phase2_hashes.json`.

### B. Frontend Automated Test Suite (`frontend/test_phase4_frontend.js`)
- **Execution Command**: `node test_phase4_frontend.js` (Cwd: `frontend/`)
- **Execution Time**: 55.5 milliseconds
- **Result**: **26 / 26 tests PASSED (OK)**
- **Verified Criteria**: Component rendering, CXR upload control, genomics upload control, form disablement, loading state, successful response rendering, 5 antibiotic cards, probability displays, model breakdowns, neutral highest-resistance summary, disclaimer display, HTTP 400 error banners, network error handling, independent probabilities, probability band styling boundaries, and navigation button placement.

### C. Live End-to-End Prediction on Serial Demonstration Sample `00001`
- **Inputs**:
  - Image: `datasets/processed/serial_demo_dataset/X - RAY/CXR_00001.png`
  - Genomics: `datasets/processed/serial_demo_dataset/GENOMICS/GENOMIC_00001.csv`
- **Output Observed**:
  - Status: `"success"`
  - RIF: 5.12% (Sensitive) [CXR: 0.68%, Genomics: 7.59%, Fusion: 5.12%]
  - INH: 27.95% (Sensitive) [CXR: 15.33%, Genomics: 14.27%, Fusion: 27.95%]
  - EMB: 33.71% (Sensitive) [CXR: 2.83%, Genomics: 7.62%, Fusion: 33.71%]
  - STR: 47.91% (Sensitive) [CXR: 49.25%, Genomics: 25.83%, Fusion: 47.91%]
  - PZA: 22.18% (Sensitive) [CXR: 48.65%, Genomics: 1.97%, Fusion: 22.18%]
  - Highest Predicted Resistance: STR (47.91%)

### D. File Path Existence Verification
- An automated Python script verified that all 26 repository paths referenced in the updated `README.md` exist on disk.
- Result: **26 / 26 paths verified valid**.

---

## 7. Confirmation of Code and Artifact Preservation

- **Application Code**: **ZERO MODIFICATIONS**. Neither `backend/app.py`, `backend/inference_config.py`, `frontend/src/App.jsx`, `frontend/src/AntibioticResistanceDashboard.jsx`, nor any helper engines were modified.
- **Model Checkpoints**: **ZERO MODIFICATIONS**. All 20 model checkpoints, weights, scalers, and fusion definitions remain 100% bit-for-bit identical to their pre-audit state.
- **Datasets & Splits**: **ZERO MODIFICATIONS**. All split files (`splits.csv`, `splits_*.csv`) and the serial demonstration dataset (`datasets/processed/serial_demo_dataset/`) were untouched.
- **Configuration & Dependencies**: **ZERO MODIFICATIONS**.

---

## 8. Git Working-Tree Status

### Status Prior to Task:
- Branch: `main` (up to date with `origin/main`)
- Existing uncommitted changes in working directory:
  - `backend/app.py`, `backend/evaluate_models.py`, `backend/inference_config.py`, `backend/models.py`, `backend/models/evaluation_summary.md`, `backend/models/external_validation_predictions.csv`, `backend/models/external_validation_report.json`, `backend/models/misclassification_report.json`, `frontend/index.html`, `frontend/package-lock.json`, `frontend/src/App.jsx`, `frontend/src/ExternalValidationDashboard.jsx`

### Status After Task:
- Modified tracked files:
  - `README.md` (Updated root documentation)
- New untracked files added:
  - `README_AUDIT_REPORT.md` (This audit report)
- No commits or Git push operations were performed.

---

## 9. Conclusion & Readiness

The root `README.md` has been upgraded to a publication-grade, team-ready reference document that accurately describes the actual TB-OS V2.0 system. A newly onboarded teammate can follow the installation instructions, launch both backend and frontend servers, run automated tests, and execute demonstration predictions using the verified serial demonstration pool without ambiguity.
