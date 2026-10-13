# VERIFIED SERIAL-NUMBERED DEMONSTRATION DATASET (500 PAIRS)
**TB-OS V2.0 Antibiotic Resistance Prediction — Demonstration Guide**

This directory contains a clean, serial-numbered multimodal demonstration pool of **500 verified CXR ↔ Genomic pairs** designed specifically for validating and demonstrating the TB-OS V2.0 Multimodal Antibiotic Resistance Prediction pipeline.

---

## 1. Cohort Composition & Critical Research Integrity

| Category | Count | Range | Description |
| :--- | :--- | :--- | :--- |
| **TOTAL VERIFIED DEMO PAIRS** | **500** | `00001` – `00500` | Complete verified multimodal demonstration collection |
| **FROZEN RIF TEST PAIRS** | **457** | `00001` – `00457` | The exact frozen, held-out RIF test cohort (`split == 'test'`) |
| **ADDITIONAL DEMONSTRATION PAIRS** | **43** | `00458` – `00500` | Additional verified demonstration pairs from the validation cohort (`split == 'validation'`) |

> [!IMPORTANT]
> **CRITICAL RESEARCH INTEGRITY RULE:**  
> The 500 samples constitute an interactive demonstration pool. They must **NOT** be described as a "500-sample test set."  
> The official terminology is:  
> **"500 verified multimodal demonstration pairs, including the complete 457-sample frozen RIF test cohort plus 43 additional verified pairs."**  
> The frozen RIF test cohort in `datasets/processed/splits.csv` remains strictly preserved and unmodified.

---

## 2. Serial Numbering Structure

To eliminate the need to manually memorize 36-character UUID filenames during demonstrations, all verified pairs share identical, zero-padded 5-digit serial numbers:

```text
datasets/processed/serial_demo_dataset/
├── cxr/ (or X - RAY/)
│   ├── CXR_00001.png
│   ├── CXR_00002.png
│   ├── ...
│   ├── CXR_00457.png
│   ├── CXR_00458.png
│   ├── ...
│   └── CXR_00500.png
├── genomics/ (or GENOMICS/)
│   ├── GENOMIC_00001.csv
│   ├── GENOMIC_00002.csv
│   ├── ...
│   ├── GENOMIC_00457.csv
│   ├── GENOMIC_00458.csv
│   ├── ...
│   └── GENOMIC_00500.csv
├── manifest.csv
├── PAIR_LOOKUP.txt
├── README_SERIAL_DEMO_DATASET.md
├── SERIAL_DEMO_DATASET_REPORT.md
└── EXTENSION_457_TO_500_REPORT.md
```

### Multimodal Pairing Rule:
$$\mathbf{CXR\_XXXXX.png} \iff \mathbf{GENOMIC\_XXXXX.csv}$$

Selecting matching serial numbers provides convenient manual pairing:
- `CXR_00001.png` + `GENOMIC_00001.csv`
- `CXR_00457.png` + `GENOMIC_00457.csv`
- `CXR_00458.png` + `GENOMIC_00458.csv`
- `CXR_00500.png` + `GENOMIC_00500.csv`

The serial number is a convenient human-readable alias; the underlying pairing is forensically verified via `condition_id`.

---

## 3. Rigorous Linkage & Verification Architecture

1. **Primary Linkage Key (`condition_id`):**  
   Clinical encounters in the TB Portals consortium are indexed at the episode/condition level. Pairing is established by matching the CXR imaging study instance directly to the whole-genome sequencing run via `condition_id`.
2. **Secondary Verification (`patient_id`):**  
   Every single candidate pair was cross-checked against patient demographics to verify zero discrepancy (`patient_id_cxr == patient_id_genomic`).
3. **Split Transparency:**  
   - Samples `00001`–`00457`: Preserved directly from the frozen, held-out **TEST split** (`split == 'test'`).
   - Samples `00458`–`00500`: Genuine clinical records from the **VALIDATION split** (`split == 'validation'`).
   - No training samples or relabeled splits exist in this collection.
4. **Universal Multi-Antibiotic Compatibility:**  
   Each pair can be evaluated simultaneously across all **five independent antibiotic heads**:
   - **RIF** (Rifampicin)
   - **INH** (Isoniazid)
   - **EMB** (Ethambutol)
   - **STR** (Streptomycin)
   - **PZA** (Pyrazinamide)
5. **Canonical 36-Feature Genomic Schema:**  
   Each `GENOMIC_XXXXX.csv` file contains exactly one row structured with the 36 canonical genomic variant and specimen features required by `MultiAntibioticEngine`. All target DST columns (`dst_pheno_*`) have been excluded to guarantee zero label leakage.
6. **Non-Destructive Guarantee:**  
   All original research assets in `datasets/processed/cxr/`, `datasets/processed/genomic_features.csv`, `datasets/processed/master_cohort.csv`, and `datasets/processed/splits.csv` remain completely unmodified.

---

## 4. Important Data Reminders

> [!WARNING]
> **DO NOT upload raw FASTQ or VCF files.**  
> The machine learning models operate on standardized tabular variant features and 224×224 chest radiographs. Raw sequencer files (FASTQ) or multi-megabyte VCFs are not preprocessed in the browser.

> [!IMPORTANT]
> **DO NOT upload the full 56 GB raw TB Portals dataset archive.**  
> Uploading multi-gigabyte files to the web dashboard will cause browser upload timeouts and server memory exhaustion. Always use the preprocessed files provided in this directory.

---

## 5. How to Demonstrate in the Frontend

1. Ensure the TB-OS application stack is active:
   - Backend API: `http://127.0.0.1:5000`
   - Frontend: `http://localhost:5173`
2. In your browser, navigate to:
   **`http://localhost:5173/#antibiotics`**  
   *(or click the **ANTIBIOTIC RESISTANCE** button, located in position #2 on the top navigation bar).*
3. **Demonstrating Frozen Test Samples (e.g., Sample 00001, 00003, 00070):**
   - **CXR Upload:** Select `datasets/processed/serial_demo_dataset/cxr/CXR_00001.png`
   - **Genomics Upload:** Select `datasets/processed/serial_demo_dataset/genomics/GENOMIC_00001.csv`
   - Click **RUN PREDICTION**.
4. **Demonstrating Extended Samples (e.g., Sample 00458, 00500):**
   - **CXR Upload:** Select `datasets/processed/serial_demo_dataset/cxr/CXR_00458.png`
   - **Genomics Upload:** Select `datasets/processed/serial_demo_dataset/genomics/GENOMIC_00458.csv`
   - Click **RUN PREDICTION**.

---

## 6. Metadata Reference Table (`manifest.csv`)

The authoritative pairing ledger is saved in `manifest.csv` with the following columns:

| Column | Description |
| :--- | :--- |
| `serial_number` | 5-digit zero-padded index (`00001` – `00500`) |
| `cxr_filename` | Relative filename in `cxr/` directory |
| `genomic_filename` | Relative filename in `genomics/` directory |
| `condition_id` | Original clinical condition UUID |
| `patient_id` | Original patient identifier UUID |
| `split` | Cohort split provenance (`test` or `validation`) |
| `match_verified` | Verification status (`TRUE`) |
