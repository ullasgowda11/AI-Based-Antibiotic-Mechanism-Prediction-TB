# DEMO INPUT GUIDE — TB ANTIBIOTIC RESISTANCE PREDICTION
**TB-OS v2.0 Research Dashboard Demonstration**

This guide provides instructions and pre-packaged test files for demonstrating the real, multimodal Five-Antibiotic Resistance Prediction pipeline.

---

## 1. Exact Files to Upload

The prepared demonstration bundle is located in this directory:

### File 1: Chest X-ray Image (CXR)
- **File Name:** `demo_chest_xray_test.png`
- **Relative Path:** `datasets/processed/demo_inputs/cxr/demo_chest_xray_test.png`
- **Absolute Path:** `C:\Users\Ullas gowda\OneDrive\Desktop\Major Project\datasets\processed\demo_inputs\cxr\demo_chest_xray_test.png`
- **Format:** 224 × 224 PNG (RGB)

### File 2: Genomic Data (CSV)
- **File Name:** `demo_genomic_input.csv` (or `demo_genomic_input.json`)
- **Relative Path:** `datasets/processed/demo_inputs/genomics/demo_genomic_input.csv`
- **Absolute Path:** `C:\Users\Ullas gowda\OneDrive\Desktop\Major Project\datasets\processed\demo_inputs\genomics\demo_genomic_input.csv`
- **Format:** CSV with exactly the 36 canonical genomic feature columns

---

## 2. Why These Two Files Belong Together

- **Condition ID:** `28634524-0dab-490c-b9d8-2f566539d954`
- **Patient ID:** `e6768c04-7852-4263-8970-788c8133938b`
- **Split Status:** **TEST Split** across all five independent antibiotic pipelines (RIF, INH, EMB, STR, PZA).
- Both the chest radiograph and the whole-genome sequencing profile belong to the **exact same clinical condition and patient** from the frozen research evaluation cohort.
- This sample was strictly held out during training and validation, making it an authentic, unbiased evaluation case.

---

## 3. Important Data Instructions

> [!WARNING]
> **DO NOT upload the full 56 GB raw TB Portals archive.**  
> The research pipeline operates on extracted 224×224 chest radiographs and tabular variant features. Uploading multi-gigabyte raw archives will exceed browser upload limits and cause request timeouts.

> [!IMPORTANT]
> **DO NOT upload raw FASTQ or VCF files.**  
> Whole-genome sequencing reads (FASTQ) and raw variant call format (VCF) files require upstream bioinformatic variant calling and lineage annotation. The inference engine consumes the standardized 36-feature representation (`lin_*`, `mut_gene_*`, specimen, and demographic features).

---

## 4. How to Run Prediction from the Frontend

1. Ensure the backend and frontend servers are running:
   - Flask API: `http://127.0.0.1:5000`
   - React Frontend: `http://localhost:5173`
2. Open your browser and navigate to:
   `http://localhost:5173/#antibiotics`
   *(Or click the `ANTIBIOTIC RESISTANCE` navigation button in the top bar).*
3. In the **Chest X-ray Image (CXR)** box:
   - Click to browse and select `demo_chest_xray_test.png`.
   - Verify the image preview appears with file size (~40.7 KB).
4. In the **Genomic Data (CSV / JSON)** box:
   - Click to browse and select `demo_genomic_input.csv`.
   - Verify the file status shows `36 Approved Genomic Features`.
5. *(Optional)* Enter tracking metadata:
   - **Patient ID:** `e6768c04-7852-4263-8970-788c8133938b`
   - **Condition ID:** `28634524-0dab-490c-b9d8-2f566539d954`
6. Click the cyan **`RUN PREDICTION`** button.
7. The button will animate with a spinner: `Running Prediction...`
8. Within ~500 ms, the complete five-antibiotic prediction dashboard will render below.

---

## 5. Expected Output

Upon successful submission, the frontend dynamically renders:

### Top Highlight Banner: Highest Predicted Resistance
- **Antibiotic:** Isoniazid (INH)
- **Resistance Probability:** **91.89%**
- **Note:** *"Highest predicted resistance is the largest numerical probability among the five independent research model outputs."*

### Five Independent Antibiotic Result Cards (Canonical Protocol Order):

1. **Rifampicin (RIF):**
   - **Prediction:** **Resistant**
   - **Fusion Probability:** **86.73%**
   - **Model Breakdown:** CXR: 84.26% | Genomics: 98.73% | Fusion: 86.73%

2. **Isoniazid (INH):**
   - **Prediction:** **Resistant**
   - **Fusion Probability:** **91.89%**
   - **Model Breakdown:** CXR: 72.33% | Genomics: 99.48% | Fusion: 91.89%

3. **Ethambutol (EMB):**
   - **Prediction:** **Sensitive**
   - **Fusion Probability:** **41.32%**
   - **Model Breakdown:** CXR: 61.80% | Genomics: 80.87% | Fusion: 41.32%

4. **Streptomycin (STR):**
   - **Prediction:** **Resistant**
   - **Fusion Probability:** **83.05%**
   - **Model Breakdown:** CXR: 83.55% | Genomics: 98.17% | Fusion: 83.05%

5. **Pyrazinamide (PZA):**
   - **Prediction:** **Resistant**
   - **Fusion Probability:** **61.89%**
   - **Model Breakdown:** CXR: 36.46% | Genomics: 88.72% | Fusion: 61.89%

### Decision Threshold
- **Threshold:** 0.50 (50%) — *Provisional Research Threshold (Not Clinically Validated)*.

### Research Prototype Disclaimer
- Visible research banner at the bottom stating that the tool is an investigational prototype for research and educational use only, and does not provide clinical diagnosis or treatment regimens.
