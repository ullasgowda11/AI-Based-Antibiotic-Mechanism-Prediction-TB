# EXTENSION REPORT: SERIAL DEMO DATASET (457 → 500 PAIRS)
**TB-OS V2.0 Antibiotic Resistance Prediction — Forensic Dataset Extension Report**

---

## 1. Executive Summary

The serial demonstration dataset has been successfully extended from 457 to **exactly 500 verified multimodal CXR ↔ Genomic pairs** by integrating 43 additional genuine, verified clinical encounters from the held-out validation cohort. The existing 457 pairs (samples `00001`–`00457`) representing the frozen RIF test cohort were preserved completely unchanged and unmodified.

---

## 2. Core Extension Metrics

| Metric | Verification Result |
| :--- | :--- |
| **1. Previous total** | **457** |
| **2. Required additional** | **43** |
| **3. Final total** | **500** |
| **4. Number added** | **43** |
| **5. Existing 457 unchanged** | **YES** |
| **6. Duplicate condition IDs** | **0** |
| **7. Duplicate CXR assignments** | **0** |
| **8. Duplicate genomic assignments** | **0** |
| **9. Condition-ID mismatches** | **0** |
| **10. Patient-ID mismatches** | **0** |
| **11. Genomic schema failures** | **0** |
| **12. Missing CXR files** | **0** |
| **13. Missing genomic files** | **0** |

---

## 3. Split Distribution Table (All 500 Pairs)

The provenance of all 500 demonstration pairs reflects their true, unaltered source split in the master cohort:

| Split Category | Count | Percentage | Description |
| :--- | :--- | :--- | :--- |
| **TEST** | **457** | 91.4% | The original, frozen RIF test cohort (`00001` – `00457`) |
| **VALIDATION** | **43** | 8.6% | Extended demonstration cohort (`00458` – `00500`) |
| **TRAIN** | **0** | 0.0% | Zero training samples included |
| **OTHER / UNASSIGNED** | **0** | 0.0% | Zero unassigned samples |
| **TOTAL** | **500** | 100.0% | Complete verified multimodal demonstration pool |

> [!NOTE]
> **Research Integrity Notice:**  
> In strict accordance with research integrity standards, the 43 additional pairs retain their true `validation` split status. None of these samples have been relabeled as test data, and the official benchmark test set remains the frozen 457-sample cohort.

---

## 4. Extension Range Specifications

- **Serial Number Range:** `CXR_00458.png` – `CXR_00500.png` ↔ `GENOMIC_00458.csv` – `GENOMIC_00500.csv`
- **Linkage Keys:** Primary key `condition_id`, secondary verification key `patient_id`.
- **Genomic Schema:** Exactly 36 canonical variant features, 1 data row per CSV, 0 missing values, 0 target leakage columns.
- **Directory Location:** `datasets/processed/serial_demo_dataset/`

---

## 5. File Manifest Summary

- **Total CXR Images in `cxr/` (and `X - RAY/`):** 500 files
- **Total Genomic CSVs in `genomics/` (and `GENOMICS/`):** 500 files
- **Total Records in `manifest.csv`:** 500 rows (serials `00001` to `00500`)
- **Total Entries in `PAIR_LOOKUP.txt`:** 500 sample cards
