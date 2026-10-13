# SERIAL DEMONSTRATION DATASET VALIDATION REPORT
**TB-OS V2.0 Multimodal Antibiotic Resistance Prediction System**
**Date:** March 2026 | **Validation Suite:** Forensic Automated Verification

---

## 1. Executive Summary

A clean, serial-numbered multimodal demonstration dataset has been constructed and validated from the frozen TB Portals research cohort. Every sample pair represents a clinically and biologically verified multimodal observation matched on primary key `condition_id` and verified against secondary demographic key `patient_id`.

---

## 2. Quantitative Verification Metrics

| Metric | Required Specification | Achieved Result | Audit Status |
| :--- | :--- | :--- | :--- |
| **1. Total Verified Pairs Created** | Complete held-out cohort | **457** | **VERIFIED** |
| **2. Number of TEST Pairs** | Prioritize frozen test split | **457 (100.0%)** | **VERIFIED** |
| **3. Number of TRAIN Pairs** | Excluded from demo cohort | **0 (0.0%)** | **VERIFIED** |
| **4. Number of VALIDATION Pairs** | Excluded from demo cohort | **0 (0.0%)** | **VERIFIED** |
| **5. Unmatched CXRs** | 0 | **0** | **VERIFIED** |
| **6. Unmatched Genomic Records** | 0 | **0** | **VERIFIED** |
| **7. Condition ID Mismatches** | 0 | **0** | **VERIFIED** |
| **8. Patient ID Mismatches** | 0 | **0** | **VERIFIED** |
| **9. Duplicate Mappings** | 0 | **0** | **VERIFIED** |
| **10. Genomic Schema Failures** | 0 (Strict 36 features, no NaNs) | **0** | **VERIFIED** |
| **11. API Integration Tests Passed** | $\ge 3$ pairs tested on live API | **5 / 5 (100%)** | **VERIFIED** |
| **12. Frontend Demo Tests Passed** | Live browser verification | **3 / 3 (100%)** | **VERIFIED** |

---

## 3. Directory Layout

The serial demonstration dataset is isolated in:
`datasets/processed/serial_demo_dataset/`

- **`cxr/` (457 PNG files):**
  - Filenames: `CXR_00001.png` through `CXR_00457.png`
  - Specifications: 224 × 224 PNG images directly copied from verified processed CXR assets.
- **`genomics/` (457 CSV files):**
  - Filenames: `GENOMIC_00001.csv` through `GENOMIC_00457.csv`
  - Specifications: Exactly 1 header row + 1 data row with the canonical 36 features.
  - Exclusions: Strictly zero target leakage (no `dst_pheno_*` or `target_*` columns).
- **`manifest.csv`:**
  - Authoritative ledger indexing `serial_number`, `cxr_filename`, `genomic_filename`, `condition_id`, `patient_id`, `split`, and `match_verified`.
- **`PAIR_LOOKUP.txt`:**
  - Quick reference lookup document for manual testing.
- **`README_SERIAL_DEMO_DATASET.md`:**
  - Complete user guide for clinical researchers and demo operators.

---

## 4. Live API & Frontend Verification Log

### A. Backend API Live Tests (`POST /api/antibiotics/predict`)

| Serial | CXR File | Genomic File | Condition UUID | Patient UUID | Highest Resistance | HTTP Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **00001** | `CXR_00001.png` | `GENOMIC_00001.csv` | `00659068-bc90-463a-8911-7e827ba59361` | `5cfa3254-8c8f-4aa7-ad78-8316142e88a0` | STR: 47.91% | **200 OK** |
| **00002** | `CXR_00002.png` | `GENOMIC_00002.csv` | `0171707e-3310-403d-a675-5d309bcc9bcf` | `9b5d2da8-a0c5-404c-a3f8-6e540134f553` | STR: 41.70% | **200 OK** |
| **00003** | `CXR_00003.png` | `GENOMIC_00003.csv` | `01b78c92-c8f6-4564-b43f-a3a774f3d9eb` | `d726581d-3466-4c48-8df3-10d6e6f49f4b` | RIF: 95.82% | **200 OK** |
| **00004** | `CXR_00004.png` | `GENOMIC_00004.csv` | `0226b6b3-5917-4b2a-bf40-d7d9a7329510` | `23ca41cf-dafa-4fa1-b1e8-71e8bfbdf8a6` | RIF: 63.51% | **200 OK** |
| **00005** | `CXR_00005.png` | `GENOMIC_00005.csv` | `0425d113-fc35-45f4-83ed-4f0158bcaef2` | `7be264ee-be18-4e89-be40-b6f795db2833` | STR: 38.08% | **200 OK** |

All calls returned complete prediction payloads covering all five independent antibiotic heads: RIF, INH, EMB, STR, PZA.

### B. Live Frontend Verification (`http://localhost:5173/#antibiotics`)

- **Sample 00001 Verified:**
  - CXR preview loaded immediately.
  - Genomic CSV accepted (36 approved features validated).
  - Predictions rendered: RIF (5.12% / Sensitive / Red), INH (27.95% / Sensitive / Red), EMB (33.71% / Sensitive / Red), STR (47.91% / Medium / Yellow), PZA (22.18% / Sensitive / Red).
  - Highest predicted resistance banner: Streptomycin (STR) · 47.91%.

- **Sample 00002 Verified:**
  - Predictions rendered: RIF (1.89% / Sensitive / Red), INH (19.79% / Sensitive / Red), EMB (32.22% / Sensitive / Red), STR (41.70% / Medium / Yellow), PZA (24.02% / Sensitive / Red).
  - Highest predicted resistance banner: Streptomycin (STR) · 41.70%.

- **Sample 00003 Verified:**
  - Predictions rendered: RIF (95.82% / Resistant / Green), INH (87.20% / Resistant / Green), EMB (39.70% / Sensitive / Red), STR (62.33% / Resistant / Green), PZA (58.09% / Medium / Yellow).
  - Demonstrates all three visual probability bands simultaneously in the live interface (>60% Green, 40–60% Yellow, <40% Red).
  - Highest predicted resistance banner: Rifampicin (RIF) · 95.82%.

---

## 5. Non-Destructive Integrity Confirmation

All master data files, training splits, model checkpoints, and source assets remain completely untouched:
- `datasets/processed/master_cohort.csv` — Unmodified
- `datasets/processed/genomic_features.csv` — Unmodified
- `datasets/processed/splits.csv` — Unmodified
- `datasets/processed/cxr_manifest.csv` — Unmodified
- `datasets/processed/cxr/` — Unmodified
- `backend/models/` — Unmodified
- `backend/utils/multi_antibiotic_engine.py` — Unmodified
