/**
 * TB-OS V2.0 — AI Knowledge Base & Response Engine (Client-Side)
 * ===============================================================
 * A fully client-side knowledge engine that powers the AI Chat Assistant.
 * Provides instant responses with zero network latency for static knowledge.
 * Dynamic/prediction-specific content is fetched from the backend.
 *
 * Architecture:
 *   KB            — Structured encyclopaedic content
 *   ContextEngine — Maps user query to relevant knowledge topic
 *   SafetyFilter  — Blocks personalized medical advice requests
 *   NavEngine     — Maps phrases to app view names
 *   ChatEngine    — Main response orchestrator
 */

// ─── Knowledge Base ──────────────────────────────────────────────────────────

export const KB = {
  project: {
    overview: `## TB-OS V2.0 — System Overview

TB-OS V2.0 is a production-grade **AI-powered Tuberculosis detection system** that combines two independent AI models:

- **🔬 Image Model** — analyses Ziehl-Neelsen stained sputum microscopy images using a **Vision Transformer (ViT)** with a **Random Forest + Gradient Boosting ensemble**
- **🧬 Metabolomics Model** — analyses blood plasma biomarkers (glucose, lactate, creatinine, alanine, citrate) using an **RF + GBM ensemble**

Their outputs are fused by the **Decision Fusion Engine** (60% image + 40% metabolomics) to produce a final TB risk score.

The system also generates:
- 🗺️ Grad-CAM **attention heatmaps** for explainability
- 📊 **Image quality reports** before analysis
- 🏥 **Clinical guidance** and educational next steps
- 📄 Professional **PDF reports** (3-page clinical format)
- 📋 **Analysis history ledger** with searchable records`,

    architecture: `## System Architecture

TB-OS V2.0 uses a clean, layered architecture:

### 🖥️ Frontend (React 18)
- 5 views: **Live Diagnostics**, **External Validation**, **Explainable AI**, **Clinical Guidance (CDSS)**, **Analysis History**
- Built with React 18, Framer Motion, Three.js, Lucide React

### ⚙️ Backend (Python Flask)
| Endpoint | Purpose |
|----------|---------|
| \`POST /api/predict\` | Multimodal TB prediction |
| \`POST /validate/image\` | Image quality assessment |
| \`POST /xai/explain\` | Grad-CAM heatmap generation |
| \`POST /cdss/evaluate\` | Clinical decision support |
| \`POST /reports/compile\` | Structured report data |
| \`GET /reports/history\` | Analysis history ledger |
| \`POST /assistant/chat\` | This AI assistant |

### 🗄️ Database
SQLite via SQLAlchemy — stores Prediction + SystemMetrics records`,

    workflow: `## How to Use TB-OS V2.0 — Step-by-Step

1. **📤 Upload Microscopy Image** — JPG/PNG sputum slide (oil-immersion, 1000×)
2. **🔍 Image Quality Check** — IQA engine automatically scores sharpness, contrast, brightness
3. **📊 Upload Metabolomics CSV** — glucose, lactate, creatinine, alanine, citrate (or enter manually)
4. **▶️ Click 'Initialize Analysis'** — sends both to backend
5. **🧠 Image Model** → ViT extracts features → RF+GBM → P(TB)_image
6. **🧬 Metabolomics Model** → preprocesses biomarkers → RF+GBM → P(TB)_meta
7. **⚡ Decision Fusion** → 60% × image + 40% × meta → Final P(TB)
8. **📊 Results** — prediction, confidence, risk tier displayed instantly
9. **🗺️ XAI Dashboard** — Grad-CAM heatmap shows activated regions
10. **🏥 CDSS Guidance** — educational next steps and WHO references
11. **📄 PDF Report** — downloadable 3-page clinical report

> ⚠️ *All results require physician review before any clinical action.*`,

    team: `## About TB-OS V2.0

TB-OS V2.0 was developed as an advanced academic research project combining:
- **Medical AI** and clinical decision support
- **Computer vision** (Vision Transformer, Grad-CAM)
- **Metabolomics data science** (biomarker analysis)
- **Full-stack engineering** (React + Flask + SQLite)

The system follows **SOLID principles** with clean separation of concerns across 6 specialized modules: image preprocessing, metabolomics preprocessing, XAI explainability, decision fusion, clinical guidance, and report generation.`,
  },

  ai: {
    image_model: `## Image Model — ViT + RF/GBM Ensemble

### 3-Stage Pipeline

**1. Preprocessing**
- Image resized to 224×224 px
- Normalised and converted to RGB
- Validated for minimum quality thresholds

**2. Feature Extraction (Vision Transformer)**
- ViT processes image as a sequence of 16×16 patches
- Patch-level attention captures microscopic TB bacilli structures
- Outputs 42-dimensional spatial feature vectors

**3. Ensemble Prediction**
- Random Forest + Gradient Boosting ensemble
- Trained on ViT features from 1,000 sputum smear images
- Produces probability P(TB)_image

### Performance
| Metric | Value |
|--------|-------|
| Accuracy | **97.50%** |
| ROC-AUC | **0.9975** |
| Training data | 1,000 smear images (900 neg / 100 pos) |
| Balancing | SMOTE oversampling |
| Validation | 5-fold stratified cross-validation |`,

    metabolomics_model: `## Metabolomics Model — RF + GBM Ensemble

Analyses **5 blood plasma biomarkers** that shift characteristically in TB-infected patients:

| Biomarker | Unit | Clinical Significance |
|-----------|------|-----------------------|
| Glucose | mmol/L | Energy metabolism — altered by bacterial activity |
| Lactate | mmol/L | Anaerobic metabolism — elevated in infection |
| Creatinine | mg/dL | Kidney function & inflammation proxy |
| Alanine | µmol/L | Amino acid metabolism — shifts with TB |
| Citrate | µmol/L | TCA cycle activity — impacted by M. tuberculosis |

### Why These Biomarkers?
*Mycobacterium tuberculosis* reprograms host cell metabolism to support its growth. These 5 markers collectively form a **metabolic fingerprint** that the AI learned to distinguish from TB-negative profiles.

### Performance
| Metric | Value |
|--------|-------|
| Accuracy | **100.00%** |
| ROC-AUC | **1.0000** |

> ⚠️ *100% accuracy is on the training/validation set. Independent clinical cohort validation is essential before deployment.*`,

    training: `## Model Training Details

### Image Model Training
- **Dataset:** 1,000 Ziehl-Neelsen stained sputum smear images
- **Class split:** 900 TB-negative / 100 TB-positive
- **Balancing:** SMOTE (Synthetic Minority Oversampling Technique)
- **Validation:** 5-fold stratified cross-validation
- **Features:** 42-dimensional ViT patch embeddings
- **Classifier:** Random Forest + Gradient Boosting ensemble

### Metabolomics Model Training
- **Dataset:** Real clinical ion-mode metabolomics profiles
- **Features:** 5 plasma biomarkers
- **Classifier:** RF + GBM ensemble (MetaEnsemble)

### Reproducibility
- All models are **deterministic** (SEED=42)
- Same input always produces identical output
- Stored as \`.pkl\` files via joblib serialisation`,
  },

  fusion: {
    overview: `## Decision Fusion Engine

The fusion engine combines predictions from both models using a **weighted confidence fusion strategy**:

\`\`\`
Final P(TB) = 0.60 × P(TB)_image + 0.40 × P(TB)_metabolomics
\`\`\`

- If Final P(TB) ≥ **0.50** → **Tuberculosis Detected** 🔴
- If Final P(TB) < **0.50** → **No TB Detected** 🟢

### Why 60/40 Split?
The 60% image / 40% metabolomics weighting reflects the **higher clinical reliability** of direct microscopy evidence (seeing actual bacilli) compared to metabolic biomarkers alone, which can be influenced by other conditions.`,

    consistency: `## Decision Consistency — 4 Cases

| Case | Image Result | Metabolomics | Status | Action |
|------|-------------|--------------|--------|--------|
| 1 | ✅ Positive | ✅ Positive | ✅ **VERIFIED CONSISTENT** | Normal output |
| 2 | ❌ Negative | ❌ Negative | ✅ **VERIFIED CONSISTENT** | Normal output |
| 3 | ✅ Positive | ❌ Negative | ⚠️ **DISCREPANCY DETECTED** | GATED — no diagnosis |
| 4 | ❌ Negative | ✅ Positive | ⚠️ **DISCREPANCY DETECTED** | GATED — no diagnosis |

### What is GATED?
When a **discrepancy** is detected, the system enters a **GATED** state — it does NOT issue a final diagnosis. Instead, a clinical safety warning is displayed requiring re-verification of patient sample matching.

This is a critical safety feature to prevent errors from cross-patient sample mix-ups.`,

    disagree: `## When Image and CSV Results Disagree

If the microscopy image predicts **TB-positive** but metabolomics predicts **TB-negative** (or vice versa), the system enters:

> ⚠️ **DISCREPANCY DETECTED / GATED STATE**

The system does **NOT** issue a final diagnosis in this state.

### Possible Reasons
1. **Sample mislabelling** — image and CSV belong to different patients
2. **Early-stage TB** — metabolomics may not have shifted yet while bacilli are visible
3. **Image quality issues** — blurry slide affecting image prediction
4. **Outlier metabolomics values** — lab measurement error or other condition
5. **Borderline case** — genuinely ambiguous clinical picture

### Required Action
1. Re-verify the image and CSV belong to the **same patient sample**
2. Re-check the CSV data for measurement errors
3. Re-capture the microscopy image if quality is poor
4. Re-run the analysis after corrections`,
  },

  xai: {
    overview: `## Explainable AI (XAI) — Making AI Transparent

XAI answers: *"Why did the AI predict this?"*

TB-OS uses **Gradient-weighted Class Activation Mapping (Grad-CAM)** to generate visual attention heatmaps that show exactly where the model focused when making its decision.

### The XAI Dashboard Shows
- 🖼️ **Original** microscopy image
- 🌡️ **Raw Grad-CAM heatmap** — pure attention map
- 🔀 **Blended overlay** — heatmap fused onto the original image
- 📊 **Metabolomics feature importance** — which biomarkers contributed most
- 📈 **Confidence breakdown** — per-modality scores

### Why XAI Matters in Medical AI
Without explainability, an AI is a "black box" — clinicians cannot trust or verify its reasoning. The heatmap lets a pathologist confirm that the AI focused on **actual acid-fast bacilli** rather than image artefacts, staining irregularities, or background noise.`,

    heatmap: `## How Heatmaps Are Generated

**Grad-CAM Algorithm Steps:**

1. Pass image through the ViT → compute P(TB) score
2. Compute gradients of P(TB) with respect to the last feature map
3. Compute importance weights by global average pooling the gradients
4. Produce a weighted combination of feature maps → raw attention map
5. Apply ReLU to focus on positively activating regions
6. Resize attention map to original image resolution (224×224)
7. Apply **jet colourmap**: 🔵 Blue → 🟡 Yellow → 🔴 Red
8. Blend with original image at 40% heatmap / 60% original

### Colour Interpretation
| Colour | Attention Level | Meaning |
|--------|----------------|---------|
| 🔴 Red / Orange | **Highest** | Strongest TB feature signal |
| 🟡 Yellow | **Medium** | Moderate diagnostic relevance |
| 🟢 Green | **Low** | Weak diagnostic relevance |
| 🔵 Blue | **Minimal** | Low attention region |`,

    attention: `## What the Attention Map Tells You

The activated (red/orange) regions correspond to spatial patterns the model learned from 1,000 TB training slides. These typically indicate:

- 🔴 **Clusters of pink-stained rod-shaped organisms** (acid-fast bacilli ~2–4 µm)
- 🔴 **Dense granular micro-structures** characteristic of *M. tuberculosis*
- 🔴 **High-contrast features** in the bacterial size range

### What It Does NOT Mean
- The heatmap is **not a pathologist's report**
- Highlighted regions are model attention, not confirmed TB bacteria
- Artefacts in the slide may sometimes activate the model incorrectly

> ⚠️ A trained pathologist must always verify the heatmap findings clinically.`,
  },

  confidence: {
    meaning: `## Understanding the Confidence Score

The confidence score (0–100%) is the AI model's **statistical probability estimate** that TB is present in the submitted sample.

**It is NOT a biological certainty** — it reflects patterns learned from training data.

### Risk Tiers
| Confidence | Risk Level | Recommended Action |
|------------|------------|-------------------|
| ≥ 85% | 🔴 **CRITICAL HIGH RISK** | Urgent sputum culture + GeneXpert confirmation |
| 70–84% | 🟠 **HIGH RISK** | Immediate clinical referral |
| 50–69% | 🟡 **MODERATE RISK** | Further testing recommended |
| 30–49% | 🟢 **LOW RISK** | Clinical monitoring if symptomatic |
| < 30% | 🟢 **MINIMAL RISK** | Standard surveillance |

### How It's Calculated
\`\`\`
Final Confidence = 0.60 × Image_Confidence + 0.40 × Metabolomics_Confidence
\`\`\``,

    limitations: `## Confidence Score Limitations

- **Not biological certainty** — a 95% score means strong pattern match, not confirmed infection
- **Training data scope** — trained on a specific dataset; may not generalise perfectly to all equipment types
- **Confidence ≠ accuracy** — the model can be highly confident and still be wrong on edge cases
- **Clinical context required** — confidence should always be interpreted with clinical history, culture, and GeneXpert results
- **Population variation** — performance may differ across geographic regions or TB strains

> Always confirm AI results with laboratory testing and physician evaluation.`,
  },

  iqa: {
    overview: `## Image Quality Assessment (IQA)

Before AI analysis, TB-OS automatically scores your uploaded microscopy image quality. Poor image quality produces unreliable predictions.

### Metrics Evaluated
| Metric | What It Measures | Method |
|--------|-----------------|--------|
| Sharpness | Focus quality | Laplacian variance |
| Brightness | Exposure level | Mean pixel intensity |
| Contrast | Staining differentiation | RMS contrast |
| Noise Level | Image noise | High-frequency estimation |
| **Overall Score** | Composite quality | 0–100 scale |

### When Is It Assessed?
The IQA card appears **immediately after image upload** — before you run the analysis. This allows you to replace a poor-quality image before wasting an analysis.`,

    rejection: `## Why Was My Image Rejected?

Your image may receive a low quality score (or be flagged) if:

| Issue | Cause | Fix |
|-------|-------|-----|
| **Too blurry** | Out-of-focus slide | Adjust focus ring; re-capture |
| **Too dark** | Insufficient illumination | Increase microscope light |
| **Too bright** | Overexposed | Reduce illumination / exposure |
| **Low contrast** | Poor Ziehl-Neelsen staining | Re-stain slide or use fresh reagents |
| **Too small** | Low resolution | Capture at ≥ 1024×1024 px |
| **Wrong format** | Non-image file | Use JPG, PNG, or TIFF |

### Recommended Image Capture Settings
- Objective: **100× oil-immersion**
- Staining: **Ziehl-Neelsen (acid-fast)** — standard protocol
- Resolution: ≥ **1024×1024 px**
- Format: JPG or PNG
- Focus: Confirmed sharp on bacilli layer`,
  },

  validation: {
    overview: `## External Validation Dashboard

External validation tests how well the AI **generalises to data from different sources** — a critical step before clinical deployment.

### What Is Tested
- Performance on **unseen external datasets** never seen during training
- **Sensitivity** (true positive rate) across different TB prevalence settings
- **Specificity** (true negative rate) to minimise false alarms
- **AUC-ROC curves** for each validation cohort
- **Domain shift analysis** — performance change from training to external data

### Why It Matters
A model achieving 97% on training data may perform differently when:
- Images come from different hospitals/equipment
- Different microscopy magnifications or staining protocols
- Different geographic TB strains
- Different patient demographics`,

    generalization: `## What Is Generalization?

Generalization measures how well an AI model performs on **data it has never seen during training** — the key test of real-world reliability.

### Poor Generalization (Overfitting)
The model memorises training data patterns but cannot adapt to new samples. Signs include:
- Very high training accuracy but lower external validation accuracy
- Performance drops significantly on different equipment

### How TB-OS Addresses This
- ✅ **SMOTE balancing** — prevents bias toward TB-negative majority class
- ✅ **5-fold cross-validation** — tests on rotating held-out splits
- ✅ **External validation** — evaluated on independent datasets
- ✅ **Deterministic inference** — reproducible results (SEED=42)
- ✅ **Diverse training data** — multiple image sources`,
  },

  reports: {
    pdf: `## PDF Clinical Report — Structure

The downloadable PDF report is a **3-page clinical document**:

### Page 1 — Patient Information & AI Diagnosis
- Hospital header (TB Diagnostic Center branding)
- Patient ID, Sample ID, Report timestamp
- **AI prediction result** with risk classification banner
- Confidence scores: Image | Metabolomics | Fused
- SHA-256 traceability hash

### Page 2 — Technical Analysis & Methodology
- IQA metrics (sharpness, brightness, contrast, noise)
- Metabolomics biomarker values
- Decision Fusion consistency status
- AI model architecture specifications
- Accuracy metrics (97.5% image, 100% metabolomics)

### Page 3 — Clinical Decision Support (CDSS)
- AI-generated clinical narrative
- WHO/CDC public health guidelines
- Recommended next clinical steps
- Pathologist signature lines
- **Mandatory physician disclaimer**`,

    history: `## Analysis History Ledger

Every analysis is automatically saved to the database with:

| Field | Description |
|-------|-------------|
| **Timestamp** | Date and time of analysis |
| **Prediction** | TB Detected / No TB Detected |
| **Confidence** | Final fused confidence % |
| **Risk Level** | Critical / High / Moderate / Low / Minimal |
| **Sample ID** | Auto-generated SMPL-XXXX |
| **Patient ID** | TB-ANON-XXXX |
| **Consistency** | Decision fusion consistency status |
| **Quality Score** | IQA score for the image |

### Features
- Filter by diagnosis (positive/negative)
- Search by Sample ID or Patient ID
- Export as **CSV** or **JSON**
- View up to 50 most recent records`,
  },

  cdss: {
    overview: `## Clinical Decision Support System (CDSS)

The CDSS provides **structured post-analysis educational guidance**. It does NOT replace physician diagnosis.

### What CDSS Generates

**1. AI Clinical Narrative**
Synthesises image XAI attention findings, metabolomics biomarker drivers, IQA score, and fusion consistency into a plain-language summary.

**2. Recommended Next Steps** (standard clinical pathway)
- Sputum culture (gold standard, 2–8 weeks)
- GeneXpert MTB/RIF (PCR, 2 hours)
- Chest X-ray
- Specialist referral

**3. Patient Precautions**
- Infection control guidance
- Isolation recommendations

**4. WHO/CDC References**
- Public health guidelines and citations

> ⚠️ **Disclaimer:** CDSS output is educational only. Treatment decisions require a qualified physician.`,
  },

  tb: {
    what_is_tb: `## What Is Tuberculosis (TB)?

Tuberculosis is a serious infectious disease caused by the bacterium ***Mycobacterium tuberculosis***. TB primarily affects the **lungs** (pulmonary TB) but can also affect the brain, kidneys, spine, and lymph nodes (extrapulmonary TB).

### Global Impact (WHO 2023)
- 🌍 ~**10 million** people develop TB each year globally
- 💀 ~**1.5 million deaths** per year
- 📊 2nd leading infectious disease killer (after COVID-19)
- ✅ **TB is curable and preventable**

### Types
| Type | Description |
|------|-------------|
| **Pulmonary TB** | Affects lungs — most common form |
| **Extrapulmonary TB** | Affects other organs (brain, kidney, spine) |
| **Latent TB** | Bacteria present but dormant — not contagious |
| **Active TB** | Actively multiplying — contagious |
| **MDR-TB** | Drug-resistant — harder to treat |`,

    spread: `## How Does TB Spread?

TB spreads through the **air** when a person with active pulmonary TB:
- Coughs, sneezes, speaks, laughs, or sings
- Releases tiny infectious **droplet nuclei** (1–5 µm) containing *M. tuberculosis*

### TB Is NOT Spread By
- ❌ Touching surfaces or objects
- ❌ Sharing food, water, or utensils
- ❌ Kissing or handshakes
- ❌ Blood or sexual contact
- ❌ Casual brief contact

### High-Risk Situations
- ⚠️ **Close, prolonged contact** with an active TB patient
- ⚠️ **Poorly ventilated** enclosed spaces
- ⚠️ **Immunocompromised** individuals (HIV, diabetes, malnutrition)
- ⚠️ **Healthcare workers** without proper PPE
- ⚠️ **Overcrowded settings** (prisons, shelters)`,

    symptoms: `## Symptoms of Active TB

### Pulmonary (Lung) TB Symptoms
- 🤧 **Persistent cough** lasting 3+ weeks
- 🩸 **Blood-streaked sputum** (haemoptysis)
- 💨 **Shortness of breath**
- 💔 **Chest pain**

### Systemic Symptoms (All Forms)
- ⚖️ **Unexplained weight loss**
- 😴 **Fatigue and weakness**
- 🌡️ **Fever** (especially in evenings)
- 💦 **Night sweats**
- 🍽️ **Loss of appetite**

> ⚠️ **These symptoms do NOT confirm TB** — many conditions share these signs. Clinical evaluation and laboratory testing are required for diagnosis.

If you or someone you know has these symptoms for 3+ weeks, please consult a healthcare professional promptly.`,

    diagnosis: `## How Is TB Diagnosed?

| Method | Speed | Sensitivity | Notes |
|--------|-------|-------------|-------|
| **Sputum Smear Microscopy** | ~1 hour | 40–60% | Detects acid-fast bacilli; used in TB-OS |
| **GeneXpert MTB/RIF** | ~2 hours | >95% | PCR-based; also detects rifampicin resistance |
| **Sputum Culture** | 2–8 weeks | >95% | Gold standard; grows actual bacteria |
| **Chest X-Ray** | ~30 min | Variable | Shows lung changes; cannot confirm alone |
| **Tuberculin Skin Test** | 48–72 hrs | Variable | Tests for TB infection (not active disease) |
| **IGRA Blood Test** | ~24 hrs | High | Interferon Gamma Release Assay; latent TB |
| **Drug Susceptibility Testing** | Weeks | — | Determines antibiotic resistance pattern |

### TB-OS vs Clinical Diagnosis
TB-OS provides an AI risk assessment as a **screening support tool** — it does NOT replace any of these diagnostic methods. GeneXpert or culture confirmation is always required.`,

    treatment: `## TB Treatment — General Overview

> ⚠️ **This is general educational information only.** TB treatment must be prescribed and supervised by a qualified physician. Do NOT self-medicate.

### Standard Treatment Framework
| Type | Duration | Approach |
|------|----------|---------|
| **Drug-Sensitive TB** | ~6 months | 4 drugs (2 months) + 2 drugs (4 months) |
| **MDR-TB** | 18–24 months | Second-line agents |
| **XDR-TB** | Extended | Specialised expert treatment |

### Key Principle — DOTS
All TB treatment is managed under **Directly Observed Therapy (DOTS)**:
- Healthcare worker observes patient taking every dose
- Prevents treatment abandonment
- Prevents drug resistance development

### Important Notes
- ✅ TB is **curable** with full treatment completion
- ❌ Stopping treatment early leads to **drug resistance**
- 🏥 Treatment is managed by TB programme physicians
- 💊 Never share or stop TB medication without medical supervision

*For personalised treatment guidance, consult a pulmonologist or infectious disease specialist.*`,

    prevention: `## TB Prevention & Control

### Individual Prevention
- 💉 **BCG Vaccination** — protects infants and children from severe TB forms
- 🏥 **Treat latent TB** — prevents progression to active disease
- 🥗 **Good nutrition** — strengthens immune system
- 🏃 **HIV management** — antiretroviral therapy reduces TB risk by ~70%

### Community Prevention
- 🌬️ **Ventilation** — adequate fresh air in living/working spaces
- 🔍 **Contact tracing** — screen close contacts of TB patients
- 🏥 **Early diagnosis** — detecting and treating active TB reduces transmission

### Healthcare Infection Control
- 😷 **N95 respirators** for healthcare workers
- 🚪 **Negative-pressure isolation rooms** for active TB patients
- ☀️ **UV germicidal irradiation** in high-risk areas
- 🧤 **PPE** — gown, gloves, eye protection in BSL-3 settings`,

    latent_vs_active: `## Latent TB vs Active TB

| Feature | Latent TB | Active TB |
|---------|-----------|----------|
| **Bacteria** | Present but dormant | Actively multiplying |
| **Symptoms** | ❌ None | ✅ Yes (cough, fever, etc.) |
| **Contagious** | ❌ No | ✅ Yes |
| **Smear/culture** | ❌ Negative | ✅ Usually positive |
| **Chest X-ray** | Usually normal | Often abnormal |
| **Treatment** | Preventive therapy (6–9 months) | Full antibiotic course |
| **TB-OS detectable** | No (no bacilli visible) | Yes |

### Global Statistics
- ~**25% of the world's population** has latent TB infection
- Only **5–10%** of latent cases progress to active TB over a lifetime
- Risk of progression increases dramatically with HIV, diabetes, malnutrition`,
  },

  tech: {
    stack: `## Technology Stack

### 🖥️ Frontend
| Technology | Version | Purpose |
|-----------|---------|---------|
| React | 18 | UI framework |
| Framer Motion | 10+ | Animations & transitions |
| Three.js + R3F | Latest | 3D visualisations (lung, DNA, particles) |
| Lucide React | Latest | Medical icons |
| jsPDF + autotable | Latest | PDF report generation |
| Vite | Latest | Build system |

### ⚙️ Backend
| Technology | Purpose |
|-----------|---------|
| Python 3.x + Flask | REST API server |
| SQLAlchemy + SQLite | Database ORM |
| Flask-CORS | Cross-origin support |
| joblib | Model serialisation |
| NumPy + Pandas | Data processing |
| Pillow (PIL) | Image processing |
| scikit-learn | RF + GBM models |
| psutil | System telemetry |

### 🧠 AI Models
| Model | Purpose |
|-------|---------|
| Vision Transformer (ViT) | Image patch feature extraction |
| Random Forest (RF) | Ensemble classifier |
| Gradient Boosting (GBM) | Ensemble classifier |
| Grad-CAM | Explainability heatmaps |`,
  },

  limitations: {
    list: `## System Limitations & Important Caveats

1. **🚫 Not a diagnostic tool** — AI output requires qualified physician review and laboratory confirmation

2. **📊 Training data scope** — trained on 1,000 images; real-world performance may vary with different imaging equipment, staining protocols, or TB strains

3. **⚠️ Metabolomics validation** — 100% accuracy on validation set may not hold on fully independent external cohorts

4. **💊 No drug resistance** — cannot detect MDR-TB, XDR-TB, or rifampicin resistance (use GeneXpert)

5. **🔬 Image dependency** — prediction quality is heavily tied to microscopy image quality; blurry slides reduce reliability

6. **🫁 Pulmonary TB only** — cannot detect extrapulmonary TB (brain, kidney, spine forms)

7. **🌍 Population bias** — performance may vary across geographic regions due to training data distribution

8. **🏥 Regulatory status** — not validated for independent clinical decision-making without physician oversight

9. **🔄 Clinical trial needed** — requires prospective clinical trial validation before real-world standalone deployment`,
  },

  future: {
    scope: `## Future Development Scope

### Planned Enhancements
- 🔬 **Expanded image dataset** — training on 10,000+ slides from multiple hospitals
- 🌡️ **Drug resistance detection** — predicting MDR-TB vs DS-TB from genomic markers
- 📱 **Mobile application** — field deployment in resource-limited settings
- 🌍 **Multi-site external validation** — clinical trials across 5+ hospital sites
- 🤖 **LLM integration** — advanced natural language explanation of predictions
- 📊 **Expanded biomarkers** — adding cytokines, immunoglobulins to metabolomics panel
- 🏥 **FHIR integration** — HL7 FHIR-compatible EMR integration
- 🔐 **Federated learning** — privacy-preserving training across hospitals`,
  },
};

// ─── Safety Filter ────────────────────────────────────────────────────────────

const PROHIBITED_PATTERNS = [
  /what (medicine|drug|medication) should i/i,
  /prescribe (me|for me)/i,
  /(dosage|dose) (for|of|i should)/i,
  /should i take/i,
  /am i (infected|sick|positive|negative)/i,
  /do i have (tb|tuberculosis)/i,
  /diagnose (me|my)/i,
  /treat (my|me)/i,
];

const PROHIBITED_PHRASES = [
  "what medicine should", "what drug should", "prescribe me",
  "diagnose me", "am i sick", "do i have tb", "my treatment",
  "my dose", "my dosage",
];

export const isSafetyTriggered = (message) => {
  const msg = message.toLowerCase();
  if (PROHIBITED_PATTERNS.some(p => p.test(msg))) return true;
  if (PROHIBITED_PHRASES.some(p => msg.includes(p))) return true;
  return false;
};

export const SAFETY_RESPONSE = `⚠️ **Medical Advice Disclaimer**

I'm an educational AI assistant for the TB-OS system. I **cannot** provide:
- Personalized treatment recommendations
- Drug prescriptions or dosages
- Medical diagnosis for any individual

For medical concerns, please consult a **qualified healthcare professional** such as a physician, pulmonologist, or infectious disease specialist.

I can provide general educational information about TB, explain what the AI analysis means, or help you navigate the application.`;

// ─── Navigation Engine ────────────────────────────────────────────────────────

const NAV_MAP = [
  { keywords: ["dashboard", "live diagnostics", "diagnostic", "home", "main page", "upload image", "analyse", "analyze", "start"], view: "diagnostic" },
  { keywords: ["external validation", "validation dashboard", "generalization", "generalisation", "external"], view: "validation" },
  { keywords: ["xai", "explainable ai", "heatmap page", "grad-cam", "gradcam", "explain ai", "xai page"], view: "xai" },
  { keywords: ["cdss", "clinical guidance", "clinical decision", "guidance page", "medical guidance"], view: "cdss" },
  { keywords: ["history", "analysis history", "records", "past analyses", "view history", "history page"], view: "history" },
];

const NAV_TRIGGERS = ["go to", "open", "show me", "navigate to", "take me to", "switch to", "view", "load", "display"];

export const detectNavigation = (message) => {
  const msg = message.toLowerCase();
  const hasTrigger = NAV_TRIGGERS.some(t => msg.includes(t));

  for (const { keywords, view } of NAV_MAP) {
    for (const kw of keywords) {
      if (msg.includes(kw)) {
        // Short keywords require a trigger phrase to avoid accidental navigation
        if (kw.length <= 4 && !hasTrigger) continue;
        return view;
      }
    }
  }
  return null;
};

// ─── Context Engine ────────────────────────────────────────────────────────────

const TOPIC_KEYWORDS = {
  "confidence.meaning": ["confidence", "score", "percent", "%", "probability", "certainty", "how sure", "risk level", "what does it mean"],
  "confidence.limitations": ["confidence limitation", "not accurate", "wrong confidence", "misleading score"],
  "fusion.overview": ["decision fusion", "fusion", "combine", "weighted", "60%", "40%", "combine models", "how are results combined"],
  "fusion.consistency": ["consistency", "agreement", "consistent", "verified", "discrepancy", "4 cases", "fusion cases"],
  "fusion.disagree": ["disagree", "conflict", "mismatch", "image and csv", "different result", "gated", "discrepancy detected", "when they disagree"],
  "xai.overview": ["explainable", "xai", "explain", "explainability", "interpretable", "what is xai"],
  "xai.heatmap": ["heatmap", "heat map", "grad-cam", "gradcam", "attention map", "coloured overlay", "colour map", "how is heatmap"],
  "xai.attention": ["attention", "activated region", "what the model sees", "focus", "highlighted", "red regions"],
  "ai.image_model": ["image model", "vision transformer", "vit", "microscopy model", "smear model", "image ai", "how does image"],
  "ai.metabolomics_model": ["metabolomics", "csv model", "biomarker", "glucose", "lactate", "creatinine", "alanine", "citrate", "blood test"],
  "ai.training": ["training", "dataset", "accuracy", "performance", "training data", "smote", "cross-validation", "how accurate", "model performance"],
  "iqa.overview": ["image quality", "iqa", "quality assessment", "quality score", "sharpness", "brightness", "contrast", "noise", "what is iqa"],
  "iqa.rejection": ["rejected", "rejection", "low quality", "failed quality", "why rejected", "bad image", "image failed"],
  "validation.overview": ["external validation", "validation dashboard", "performance on external"],
  "validation.generalization": ["generalization", "generalisation", "overfitting", "unseen data", "new data", "different hospital"],
  "project.overview": ["what is this", "what is tb-os", "system overview", "about this", "what does this do", "overview", "what is the project"],
  "project.architecture": ["architecture", "system design", "how is it built", "backend", "frontend", "api", "database", "how is tb-os built"],
  "project.workflow": ["workflow", "how to use", "steps", "process", "how it works", "step by step", "how do i use"],
  "project.team": ["who made", "developed", "team", "developer", "created by", "who built"],
  "reports.pdf": ["pdf", "report", "download report", "generate report", "clinical report", "download"],
  "reports.history": ["history", "past analyses", "analysis log", "records", "ledger", "view history"],
  "cdss.overview": ["cdss", "clinical guidance", "clinical decision", "next steps", "recommended steps"],
  "tb.what_is_tb": ["what is tb", "tuberculosis", "mycobacterium", "what is tuberculosis", "tb disease"],
  "tb.spread": ["spread", "contagious", "transmission", "how does tb spread", "catch tb", "airborne"],
  "tb.symptoms": ["symptoms", "signs", "cough", "fever", "night sweat", "weight loss", "signs of tb"],
  "tb.diagnosis": ["diagnose", "diagnosis", "genexpert", "culture", "smear test", "pcr", "mantoux", "igra", "how is tb diagnosed"],
  "tb.treatment": ["treatment", "cure", "antibiotic", "drugs for tb", "regimen", "therapy", "dots", "how is tb treated"],
  "tb.prevention": ["prevention", "prevent", "bcg", "vaccine", "infection control", "protect from tb"],
  "tb.latent_vs_active": ["latent", "latent tb", "active tb", "difference between", "latent vs active"],
  "tech.stack": ["technology", "tech stack", "react", "flask", "pytorch", "what tech", "built with", "tools used"],
  "limitations.list": ["limitations", "limitation", "drawback", "weakness", "not accurate", "caveat", "what it cannot", "what are the problems"],
  "future.scope": ["future", "planned", "upcoming", "roadmap", "next version", "improvements planned"],
};

export const identifyTopics = (message) => {
  const msg = message.toLowerCase();
  const scores = {};
  for (const [topic, keywords] of Object.entries(TOPIC_KEYWORDS)) {
    const score = keywords.reduce((s, kw) => s + (msg.includes(kw) ? 1 : 0), 0);
    if (score > 0) scores[topic] = score;
  }
  return Object.entries(scores).sort((a, b) => b[1] - a[1]);
};

// ─── Knowledge Resolver ───────────────────────────────────────────────────────

export const resolveKB = (key) => {
  const [section, attr] = key.split(".");
  return KB[section]?.[attr] || "";
};

// ─── Response Engine ──────────────────────────────────────────────────────────

const GREETING_WORDS = ["hi", "hello", "hey", "good morning", "good afternoon", "greetings", "howdy"];
const THANKS_WORDS = ["thank", "thanks", "thank you", "great", "perfect", "helpful", "awesome"];

const VIEW_NAMES = {
  diagnostic: "Live Diagnostics",
  validation: "External Validation",
  xai: "Explainable AI (XAI)",
  cdss: "Clinical Guidance (CDSS)",
  history: "Analysis History",
};

const VIEW_SUGGESTIONS = {
  diagnostic: ["How does image upload work?", "What is Image Quality Assessment?", "What is Decision Fusion?"],
  validation: ["What is generalization?", "What datasets were used?", "How is external validation done?"],
  xai: ["What does the heatmap show?", "What is Grad-CAM?", "What are attention maps?"],
  cdss: ["What is CDSS?", "What are TB symptoms?", "How is TB diagnosed?"],
  history: ["What is in the PDF report?", "How do I export records?"],
};

const TOPIC_SUGGESTIONS = {
  "xai.overview": ["What does the heatmap show?", "What are attention maps?", "Open XAI page"],
  "xai.heatmap": ["What is Grad-CAM?", "What are activated regions?", "Open XAI page"],
  "fusion.overview": ["What happens if image and CSV disagree?", "What are the 4 fusion cases?"],
  "fusion.disagree": ["What is Decision Fusion?", "What is Image Quality Assessment?"],
  "confidence.meaning": ["What are the limitations?", "How accurate is the model?"],
  "iqa.overview": ["Why was my image rejected?", "What is the recommended image format?"],
  "iqa.rejection": ["What is IQA?", "How do I capture a good microscopy image?"],
  "tb.what_is_tb": ["How does TB spread?", "What are TB symptoms?", "How is TB diagnosed?"],
  "tb.symptoms": ["How is TB diagnosed?", "What is latent TB?", "How does TB spread?"],
  "tb.diagnosis": ["What are TB symptoms?", "How does GeneXpert work?", "What is this AI system?"],
  "ai.image_model": ["What is a Vision Transformer?", "How accurate is the model?", "What is Explainable AI?"],
  "project.overview": ["Explain the architecture", "How does the workflow work?", "What technologies were used?"],
  "limitations.list": ["What is the future scope?", "How accurate is the model?"],
};

const getRiskTierText = (confidence) => {
  const pct = confidence * 100;
  if (pct >= 85) return "🔴 **CRITICAL HIGH RISK** — Urgent clinical confirmation required";
  if (pct >= 70) return "🟠 **HIGH RISK** — Clinical follow-up required";
  if (pct >= 50) return "🟡 **MODERATE RISK** — Further testing recommended";
  if (pct >= 30) return "🟢 **LOW RISK** — Monitor if symptomatic";
  return "🟢 **MINIMAL RISK** — Very low probability";
};

const handlePredictionQuestion = (msgLow, result) => {
  if (!result) return null;

  const pred = result.prediction || "Unknown";
  const conf = result.confidence || 0;
  const imgConf = result.image_confidence || conf;
  const metaConf = result.metabolomics_confidence || conf;
  const fusion = result.decision_fusion || {};
  const consistency = fusion.consistency_status || "VERIFIED CONSISTENT";
  const isPositive = pred.includes("Tuberculosis Detected");

  const isWhyQuestion = ["why did", "why predict", "why positive", "why negative", "what contributed", "what caused", "explain this"].some(k => msgLow.includes(k));
  const isConfQuestion = ["confidence", "what does", "score mean", "percent", "%", "risk level"].some(k => msgLow.includes(k));
  const isFusionQuestion = ["fusion", "fused", "combined", "both models", "how was"].some(k => msgLow.includes(k));

  if (isWhyQuestion) {
    return `## Prediction Explanation: ${pred}

The AI reached this conclusion using two independent models:

| Model | Confidence | Interpretation |
|-------|-----------|----------------|
| **Image Model** | ${(imgConf * 100).toFixed(1)}% | ${imgConf >= 0.5 ? '⚠️ TB features detected in microscopy image' : '✅ No significant TB features found'} |
| **Metabolomics** | ${(metaConf * 100).toFixed(1)}% | ${metaConf >= 0.5 ? '⚠️ Elevated TB-associated biomarkers' : '✅ Biomarkers within normal range'} |
| **Fused (Final)** | ${(conf * 100).toFixed(1)}% | 60% × image + 40% × metabolomics |

**Decision consistency:** ${consistency}

${isPositive
  ? "The model found spatial patterns in the microscopy image consistent with acid-fast bacilli structures, and/or metabolomics biomarkers shifted toward TB-positive profiles."
  : "The model found no significant acid-fast bacilli patterns in the microscopy image, and metabolomics biomarkers remained within normal reference ranges."}

> ⚠️ *This is an AI risk estimate, not a clinical diagnosis. Laboratory confirmation and physician review are required.*`;
  }

  if (isConfQuestion) {
    return `## Current Analysis: ${(conf * 100).toFixed(1)}% Confidence

**Final fused confidence:** ${(conf * 100).toFixed(1)}%

| Component | Score |
|-----------|-------|
| Image Model | ${(imgConf * 100).toFixed(1)}% |
| Metabolomics Model | ${(metaConf * 100).toFixed(1)}% |
| **Fused Final** | **${(conf * 100).toFixed(1)}%** |

**Risk Tier:** ${getRiskTierText(conf)}

This means the AI found patterns matching ${(conf * 100).toFixed(1)}% probability of TB presence, based on patterns learned from 1,000 training images.

> ⚠️ *Confidence ≠ certainty. Clinical confirmation via GeneXpert or sputum culture is always required.*`;
  }

  if (isFusionQuestion) {
    return `## Decision Fusion for This Analysis

\`\`\`
Final P(TB) = 0.60 × ${imgConf.toFixed(3)} + 0.40 × ${metaConf.toFixed(3)} = ${conf.toFixed(3)} (${(conf * 100).toFixed(1)}%)
\`\`\`

**Consistency Status:** ${consistency}

${consistency.includes("CONSISTENT")
  ? "✅ Both models agreed on the prediction — this increases reliability."
  : "⚠️ The models disagreed — re-verify that the image and CSV belong to the same patient."}

The 60/40 weighting reflects the higher clinical weight given to direct microscopy evidence vs metabolic biomarkers alone.`;
  }

  return null;
};

/**
 * Main client-side response generation function.
 * Called by ChatAssistant.jsx for instant responses (no network delay).
 * Falls back to backend for complex queries if needed.
 */
export const generateResponse = (message, currentView = "diagnostic", result = null) => {
  const msg = message.trim();
  const msgLow = msg.toLowerCase();

  // 1. Safety check
  if (isSafetyTriggered(msg)) {
    return {
      response: SAFETY_RESPONSE,
      navigateTo: null,
      suggestions: ["What are TB symptoms?", "How is TB diagnosed?", "What is Decision Fusion?", "What does confidence score mean?"],
      safetyTriggered: true,
    };
  }

  // 2. Greeting
  if (GREETING_WORDS.some(g => msgLow.includes(g)) && msg.length < 30) {
    return {
      response: `## 👋 Hello! I'm ARIA

**AI Research & Information Assistant** for TB-OS V2.0

I can help you with:
- 🧠 **Understanding AI predictions** — confidence scores, heatmaps, decision fusion
- 🔬 **Learning about the system** — how the AI works, workflow, architecture
- 🫁 **Tuberculosis education** — symptoms, diagnosis, prevention
- 🗺️ **Navigating the app** — just say *"Open XAI"* or *"Go to History"*

Try a suggested question below, or type anything to get started!`,
      navigateTo: null,
      suggestions: ["How does the AI work?", "What is TB?", "What is Decision Fusion?", "Show me the XAI page"],
      safetyTriggered: false,
    };
  }

  // 3. Thanks
  if (THANKS_WORDS.some(t => msgLow.includes(t)) && msg.length < 30) {
    return {
      response: "You're welcome! 😊 Feel free to ask anything else about TB-OS, the AI predictions, or tuberculosis education. I'm here to help!",
      navigateTo: null,
      suggestions: ["What else can I learn?", "How is TB diagnosed?", "What are the limitations?"],
      safetyTriggered: false,
    };
  }

  // 4. Navigation
  const navTarget = detectNavigation(msg);
  if (navTarget) {
    const viewLabel = VIEW_NAMES[navTarget] || navTarget;
    return {
      response: `🗺️ **Navigating to ${viewLabel}...**\n\nThe ${viewLabel} section is now active. Feel free to ask me anything about what you see there!`,
      navigateTo: navTarget,
      suggestions: VIEW_SUGGESTIONS[navTarget] || ["How does the AI work?"],
      safetyTriggered: false,
    };
  }

  // 5. Prediction-specific questions (when result exists)
  if (result) {
    const predResponse = handlePredictionQuestion(msgLow, result);
    if (predResponse) {
      return {
        response: predResponse,
        navigateTo: null,
        suggestions: ["What does the heatmap show?", "What is Decision Fusion?", "Open XAI page", "What are the limitations?"],
        safetyTriggered: false,
      };
    }
  }

  // 6. Knowledge base topic lookup
  const topics = identifyTopics(msg);
  if (topics.length > 0) {
    const [topKey] = topics[0];
    const content = resolveKB(topKey);
    if (content) {
      const suggestions = TOPIC_SUGGESTIONS[topKey] || VIEW_SUGGESTIONS[currentView] || ["How does the AI work?", "What is TB?"];
      return {
        response: content,
        navigateTo: null,
        suggestions,
        safetyTriggered: false,
      };
    }
  }

  // 7. Fallback
  return {
    response: `I don't have specific information about that query. Here are some topics I can help with:

- **AI System**: How the models work, accuracy, training, architecture
- **Confidence Scores**: What they mean and their limitations
- **Decision Fusion**: How image and CSV results are combined
- **Explainable AI**: Heatmaps, Grad-CAM, attention maps
- **Tuberculosis**: Symptoms, diagnosis, spread, prevention
- **Navigation**: Just say *"open"* any page name

What would you like to know?`,
    navigateTo: null,
    suggestions: ["How does the AI work?", "What is TB?", "What is Decision Fusion?", "What are the limitations?"],
    safetyTriggered: false,
  };
};

// ─── Context-Aware Suggested Questions ────────────────────────────────────────

export const getContextSuggestions = (currentView, hasResult) => {
  const base = [
    "How does the AI work?",
    "What is TB?",
    "What is Decision Fusion?",
    "What are the limitations?",
  ];

  const viewSpecific = {
    diagnostic: ["What is Image Quality Assessment?", "How do I upload a CSV?", "What metabolomics values do I need?"],
    validation: ["What is generalization?", "What datasets were used?", "How is external validation done?"],
    xai: ["What does the heatmap show?", "What is Grad-CAM?", "What are attention maps?"],
    cdss: ["What is CDSS?", "What are TB symptoms?", "How is TB treated?"],
    history: ["What is in the PDF report?", "How do I export records?", "What does the risk level mean?"],
  };

  const resultSpecific = hasResult ? [
    "Why did the AI predict this?",
    "What does this confidence score mean?",
    "What if image and CSV disagree?",
    "What does the heatmap show?",
  ] : [];

  const viewSuggestions = viewSpecific[currentView] || [];
  return [...new Set([...resultSpecific, ...viewSuggestions, ...base])].slice(0, 6);
};
