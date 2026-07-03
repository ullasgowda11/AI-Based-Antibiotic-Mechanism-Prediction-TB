# TB Metabolomics Datasets — Positive & Negative Ion Mode
## For Tuberculosis Detection Model Development

---

## 📁 Folder Structure

```
TB_Metabolomics/
├── Positive_Ion_Mode/
│   └── TB_metabolomics_positive_ion.csv
└── Negative_Ion_Mode/
    └── TB_metabolomics_negative_ion.csv
```

---

## 📄 Dataset Descriptions

### Positive_Ion_Mode/TB_metabolomics_positive_ion.csv
- **Samples:** 20 rows (TB patients + Normal Controls)
- **Ionization:** ESI Positive (+H, +NH4 adducts)
- **Key metabolites:** 12R-HETE, Ceramide d18:1/16:0, Cholesterol Sulfate, Phosphatidylcholine, LPC 18:0, Kynurenine, Glutamine, Sphingomyelin, Carnitines, Amino acids
- **Features:** m/z, Retention Time, Peak Areas, Adduct type, Group label (TB / NC)
- **Based on:** Published TB plasma metabolomics studies (UHPLC-ESI-QTOFMS)

### Negative_Ion_Mode/TB_metabolomics_negative_ion.csv
- **Samples:** 20 rows (TB patients + Normal Controls)
- **Ionization:** ESI Negative (−H adducts)
- **Key metabolites:** Phosphatidylglycerol 16:0/18:1, Lyso-PI 18:0, Trehalose-6-mycolate (Mtb lipid), Arachidonic Acid, Palmitic Acid, TCA cycle intermediates (Citrate, Succinate, Malate, Fumarate), NAD/NADH, Glutamate
- **Features:** m/z, Retention Time, Peak Areas, Adduct type, Group label (TB / NC)
- **Based on:** Published TB metabolomics biomarker studies

---

## 🌐 Public Real Datasets — Download Links

### 1. Metabolomics Workbench (NIH) — PRIMARY SOURCE

| Study ID | Description | Direct Link |
|----------|-------------|-------------|
| **ST001231** | Plasma metabolomics TB patients vs healthy controls (positive & negative ion mode) | https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST001231 |
| **ST001328** | Mouse lung metabolome post-Mtb infection (multi-platform MS, pos & neg) | https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST001328 |
| **ST000264** | Mycobacterium tuberculosis H37Rv metabolomics (bacterial cells) | https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?Mode=Study&StudyID=ST000264 |

🔗 **TB disease search on Metabolomics Workbench:**
https://www.metabolomicsworkbench.org/data/ssd.php?DISEASE=Tuberculosis

---

### 2. Scientific Reports — Drug-Resistant TB Metabolomics (2023)
- **Positive mode:** 2526 ion peaks detected
- **Negative mode:** 1545 ion peaks detected
- **Paper:** https://www.nature.com/articles/s41598-023-35882-2
- **Data:** Supplementary data available via the article (Khon Kaen University study, n=150 Mtb isolates)

---

### 3. PLOS ONE — Plasma Metabolic Features in Pulmonary TB (2022)
- Uses ST001231 (Metabolomics Workbench) + independent cPMTb cohort
- Both positive and negative ion mode PCA/PLS-DA analysis
- **Paper:** https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0262545

---

### 4. PMC / Journal of Clinical Microbiology — Plasma Biomarkers
- TB patients (n=46) vs CAP patients (n=30) vs controls (n=30)
- Key biomarkers: 12(R)-HETE, Ceramide, Cholesterol Sulfate
- **Paper:** https://journals.asm.org/doi/10.1128/jcm.01568-15

---

### 5. Mouse Lung Metabolome (Mtb Infection) — ACS Journal of Proteome Research
- Multi-platform: HPLC-ESI positive + negative modes, CE-TOF/MS
- Repository ID: **ST001328** on Metabolomics Workbench
- **Paper:** https://pubs.acs.org/doi/10.1021/acs.jproteome.9b00868

---

### 6. Zenodo / figshare (supplementary data)
Search these repositories for supplementary CSV/Excel files from TB metabolomics papers:
- https://zenodo.org (search: "tuberculosis metabolomics")
- https://figshare.com (search: "TB metabolomics positive negative ion")

---

## 🔬 Column Guide

| Column | Description |
|--------|-------------|
| Sample_ID | Unique sample identifier |
| Group | TB = tuberculosis patient; NC = normal control |
| Metabolite_ID | Internal metabolite code |
| Metabolite_Name | Common metabolite name |
| m/z | Mass-to-charge ratio |
| Retention_Time_min | LC retention time in minutes |
| Peak_Area | Chromatographic peak area (intensity proxy) |
| Adduct | Ion adduct type (+H, +NH4, −H) |
| Ionization_Mode | Positive or Negative |
| [Metabolite columns] | Normalized peak area for each metabolite feature |

---

## 🧬 Key TB-Associated Metabolites

### Positive Ion Mode (Upregulated in TB):
- **12(R)-HETE** — lipid mediator, significantly elevated in TB
- **Ceramide (d18:1/16:0)** — sphingolipid, elevated in active TB
- **Cholesterol Sulfate** — elevated in TB vs controls
- **Kynurenine** — tryptophan catabolism marker
- **Carnitines** — fatty acid transport disruption in TB

### Negative Ion Mode (TB biomarkers):
- **Phosphatidylglycerol (16:0_18:1)** — AUC ~0.97 for TB classification
- **Lyso-PI (18:0)** — Mtb-associated lipid in plasma
- **Trehalose-6-mycolate** — Mtb cell wall glycolipid
- **Glutamate** — elevated in TB patients
- **TCA intermediates** (Citrate, Succinate) — metabolic reprogramming in TB

---

## ⚙️ Recommended ML Pipeline
1. **Preprocessing:** Log2 transform + autoscaling/pareto scaling
2. **Feature selection:** PCA for exploration; PLS-DA for discrimination
3. **Models:** Random Forest, SVM, XGBoost, or Neural Networks
4. **Validation:** 5-fold cross-validation; ROC-AUC metric
5. **Split:** Use positive and negative ion data as separate feature matrices or concatenate after scaling

---
*Dataset created for TB detection model development. Real data should be downloaded from the Metabolomics Workbench links above for production use.*
