"""
TB-OS V2.0 — AI Knowledge Assistant Engine
==========================================
Modular backend service providing educational responses about:
  - The TB-OS project, its AI models, and workflows
  - Tuberculosis disease education
  - Explainability, confidence scores, decision fusion
  - Navigation guidance

SAFETY CONTRACT:
  - This module NEVER calls any prediction model.
  - This module NEVER generates diagnoses.
  - All medical content is general/educational only.
  - Personalized treatment questions → mandatory disclaimer.

Architecture:
  KnowledgeBase      — Structured encyclopaedic content
  ContextEngine      — Maps user query to relevant topic(s)
  ResponseGenerator  — Selects and formats the best answer
  ConversationManager — Tracks session-level conversation state
  NavigationEngine   — Maps natural language to app page names
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("AssistantEngine")


# ══════════════════════════════════════════════════════════════════════════════
# 1. Knowledge Base
# ══════════════════════════════════════════════════════════════════════════════

class KnowledgeBase:
    """
    Structured encyclopaedic knowledge covering every aspect of the TB-OS V2.0
    system and Tuberculosis disease education.

    All content is general/educational and does not constitute medical advice.
    """

    PROJECT = {
        "overview": (
            "TB-OS V2.0 is a production-grade, AI-powered Tuberculosis detection system. "
            "It combines two independent AI models:\n"
            "• **Image Model** — analyses Ziehl-Neelsen stained sputum microscopy images "
            "using a Vision Transformer (ViT) with a Random Forest + Gradient Boosting ensemble.\n"
            "• **Metabolomics Model** — analyses blood plasma biomarkers (glucose, lactate, "
            "creatinine, alanine, citrate) using a Random Forest + Gradient Boosting ensemble.\n\n"
            "Their outputs are fused by the **Decision Fusion Engine** (60% image weight, "
            "40% metabolomics weight) to produce a final TB risk score. The system also "
            "generates Grad-CAM heatmaps for explainability, image quality reports, "
            "clinical guidance, and professional PDF reports."
        ),
        "architecture": (
            "TB-OS V2.0 uses a **clean, layered architecture**:\n\n"
            "**Frontend** — React 18 + Framer Motion + Three.js\n"
            "  • 5 views: Live Diagnostics, External Validation, Explainable AI (XAI), "
            "Clinical Guidance (CDSS), Analysis History\n\n"
            "**Backend** — Python Flask REST API\n"
            "  • `/api/predict` — multimodal prediction endpoint\n"
            "  • `/validate/image` — image quality assessment\n"
            "  • `/xai/explain` — Grad-CAM heatmap generation\n"
            "  • `/cdss/evaluate` — clinical decision support guidance\n"
            "  • `/reports/compile` — structured PDF report data\n"
            "  • `/reports/history` — paginated analysis history ledger\n"
            "  • `/assistant/chat` — AI knowledge assistant (educational only)\n\n"
            "**Database** — SQLite via SQLAlchemy (Prediction + SystemMetrics tables)\n\n"
            "**Models** — Stored as `.pkl` files, loaded at startup, fully deterministic "
            "(seeded with SEED=42 for reproducibility)."
        ),
        "team": (
            "TB-OS V2.0 was developed as an advanced academic research project "
            "combining medical AI, computer vision, and clinical decision support "
            "systems. The system architecture follows SOLID principles with "
            "clean separation of concerns across: image processing, metabolomics "
            "preprocessing, XAI explainability, decision fusion, clinical guidance, "
            "and report generation modules."
        ),
        "workflow": (
            "**Step-by-step workflow:**\n\n"
            "1. **Upload Microscopy Image** — JPG/PNG sputum slide image (oil-immersion, 1000×)\n"
            "2. **Image Quality Assessment** — IQA engine scores sharpness, contrast, "
            "brightness before analysis\n"
            "3. **Upload Metabolomics CSV** — glucose, lactate, creatinine, alanine, "
            "citrate values (or enter manually)\n"
            "4. **Click 'Initialize Analysis'** — sends both inputs to `/api/predict`\n"
            "5. **Image Model** extracts ViT patch features → RF+GBM ensemble → P(TB)_image\n"
            "6. **Metabolomics Model** preprocesses 5 biomarkers → RF+GBM ensemble → P(TB)_meta\n"
            "7. **Decision Fusion** combines both (60% img + 40% meta) → final P(TB)\n"
            "8. **Results displayed** — prediction, confidence, heatmap, risk tier\n"
            "9. **XAI Dashboard** — Grad-CAM heatmap shows activated regions\n"
            "10. **Clinical Guidance (CDSS)** — educational next steps and references\n"
            "11. **PDF Report** — downloadable 3-page clinical report"
        ),
    }

    AI_MODELS = {
        "image_model": (
            "**Image Model — ViT + RF/GBM Ensemble (TBEnsemble)**\n\n"
            "The image analysis pipeline has three stages:\n\n"
            "1. **Preprocessing** — image is resized to 224×224 px, normalised, "
            "converted to RGB if needed\n"
            "2. **Feature Extraction** — a Vision Transformer (ViT) with patch-level "
            "attention extracts 42-dimensional spatial feature vectors that capture "
            "the micro-granular patterns of acid-fast bacilli\n"
            "3. **Ensemble Prediction** — Random Forest + Gradient Boosting models "
            "trained on these features vote to produce a final probability P(TB)_image\n\n"
            "**Training:** 1,000 sputum smear images (900 negative / 100 positive), "
            "SMOTE-balanced, 5-fold cross-validation\n"
            "**Accuracy:** 97.50%  |  ROC-AUC: 0.9975"
        ),
        "metabolomics_model": (
            "**Metabolomics Model — RF + GBM Ensemble (MetaEnsemble)**\n\n"
            "Analyses 5 blood plasma biomarkers:\n"
            "• **Glucose** (mmol/L) — energy metabolism indicator\n"
            "• **Lactate** (mmol/L) — anaerobic metabolism marker\n"
            "• **Creatinine** (mg/dL) — kidney function / inflammation proxy\n"
            "• **Alanine** (µmol/L) — amino acid metabolism marker\n"
            "• **Citrate** (µmol/L) — TCA cycle activity indicator\n\n"
            "These metabolic fingerprints shift characteristically in TB-infected "
            "patients due to host immune response and bacterial metabolic reprogramming.\n\n"
            "**Accuracy:** 100.00%  |  ROC-AUC: 1.0000\n"
            "*(Note: 100% on validation set — clinical re-validation on independent "
            "cohorts is essential before deployment)*"
        ),
        "training": (
            "**Model Training Details:**\n\n"
            "• Image dataset: 1,000 Ziehl-Neelsen stained smear images\n"
            "• Class balance: 900 TB-negative / 100 TB-positive\n"
            "• Balancing technique: SMOTE (Synthetic Minority Oversampling)\n"
            "• Validation: 5-fold stratified cross-validation\n"
            "• Feature extraction: ViT patch embeddings (42-dim)\n"
            "• Metabolomics dataset: Real clinical ion-mode metabolomics profiles\n"
            "• All models are deterministic (SEED=42) — same input always produces same output\n"
            "• Stored as `.pkl` files via joblib serialisation"
        ),
    }

    DECISION_FUSION = {
        "overview": (
            "**Decision Fusion Engine — Multimodal Consistency Verification**\n\n"
            "The fusion engine combines predictions from both models using a "
            "**weighted confidence fusion strategy**:\n\n"
            "```\nFinal P(TB) = 0.60 × P(TB)_image + 0.40 × P(TB)_metabolomics\n```\n\n"
            "If Final P(TB) ≥ 0.50 → **Tuberculosis Detected**\n"
            "If Final P(TB) < 0.50 → **No TB Detected**\n\n"
            "The 60/40 split reflects the higher clinical reliability of direct "
            "microscopy evidence over metabolic biomarkers alone."
        ),
        "consistency": (
            "**Decision Consistency Verification — 4 Cases:**\n\n"
            "| Case | Image | Metabolomics | Status | Action |\n"
            "|------|-------|--------------|--------|--------|\n"
            "| 1 | Positive | Positive | ✅ VERIFIED CONSISTENT | Normal output |\n"
            "| 2 | Negative | Negative | ✅ VERIFIED CONSISTENT | Normal output |\n"
            "| 3 | Positive | Negative | ⚠️ DISCREPANCY DETECTED | GATED — no final diagnosis |\n"
            "| 4 | Negative | Positive | ⚠️ DISCREPANCY DETECTED | GATED — no final diagnosis |\n\n"
            "**GATED cases** display a clinical safety warning requiring re-verification "
            "of patient sample matching. This is a critical safety feature to prevent "
            "erroneous cross-patient sample mix-ups."
        ),
        "disagree": (
            "**When Image and CSV Disagree:**\n\n"
            "If the microscopy image predicts TB-positive but metabolomics predicts "
            "TB-negative (or vice versa), the system enters a **GATED / DISCREPANCY DETECTED** "
            "state. The system does NOT issue a final diagnosis in this case.\n\n"
            "Possible reasons for disagreement:\n"
            "• Sample mislabelling (image and CSV from different patients)\n"
            "• Early-stage TB where metabolomics haven't shifted yet\n"
            "• Image quality issues affecting the image prediction\n"
            "• Outlier metabolomics values\n\n"
            "**Action Required:** Re-verify that the uploaded image and CSV belong "
            "to the same patient sample, then re-run the analysis."
        ),
    }

    XAI = {
        "overview": (
            "**Explainable AI (XAI) — Grad-CAM Heatmaps**\n\n"
            "XAI makes the AI's decision transparent by showing *where* in the image "
            "the model focused its attention. TB-OS uses **Gradient-weighted Class "
            "Activation Mapping (Grad-CAM)** to generate attention heatmaps.\n\n"
            "The heatmap overlays a colour gradient on the microscopy image:\n"
            "• 🔴 **Red/Hot regions** — highest attention (strongest TB feature signals)\n"
            "• 🟡 **Yellow regions** — moderate attention\n"
            "• 🔵 **Blue/Cool regions** — low attention (less diagnostic relevance)\n\n"
            "This allows clinicians to visually verify that the AI focused on "
            "actual acid-fast bacilli structures rather than imaging artefacts."
        ),
        "heatmap": (
            "**How Heatmaps Are Generated:**\n\n"
            "1. The ViT processes the image and extracts patch-level features\n"
            "2. Gradients of the TB probability with respect to the feature map "
            "are computed (Grad-CAM algorithm)\n"
            "3. A spatial attention map is generated at the image resolution\n"
            "4. The map is colour-mapped (jet colormap: blue→green→yellow→red)\n"
            "5. The heatmap is blended with the original image at 40% opacity\n\n"
            "The XAI Dashboard shows:\n"
            "• Original microscopy image\n"
            "• Raw Grad-CAM heatmap\n"
            "• Blended overlay\n"
            "• Top contributing features from the metabolomics model\n"
            "• Confidence breakdown by modality"
        ),
        "attention": (
            "**What the Attention Map Tells You:**\n\n"
            "The activated regions in the heatmap correspond to spatial patterns "
            "the model learned during training on 1,000 TB smear slides. "
            "These typically correspond to:\n"
            "• Clusters of pink-stained rod-shaped bacilli (acid-fast organisms)\n"
            "• Dense granular structures characteristic of Mycobacterium tuberculosis\n"
            "• High-contrast micro-structures in the bacterial size range (~2-4 µm)\n\n"
            "**Important:** The heatmap is a visual explanation tool, not a clinical "
            "diagnosis. A pathologist must confirm findings."
        ),
    }

    CONFIDENCE = {
        "meaning": (
            "**What Does the Confidence Score Mean?**\n\n"
            "The confidence score (0–100%) represents the AI model's **statistical "
            "probability estimate** that the submitted sample contains TB.\n\n"
            "It is calculated from learned patterns in the training data — "
            "it is NOT a biological certainty.\n\n"
            "**Risk Tiers:**\n"
            "| Range | Risk Level | Interpretation |\n"
            "|-------|------------|----------------|\n"
            "| ≥ 85% | 🔴 CRITICAL HIGH RISK | Very strong signal — urgent confirmation needed |\n"
            "| 70–84% | 🟠 HIGH RISK | Strong signal — clinical follow-up required |\n"
            "| 50–69% | 🟡 MODERATE RISK | Moderate signal — further testing recommended |\n"
            "| 30–49% | 🟢 LOW RISK | Weak signal — monitor if symptomatic |\n"
            "| < 30% | 🟢 MINIMAL RISK | Very low probability — standard surveillance |"
        ),
        "limitations": (
            "**Confidence Score Limitations:**\n\n"
            "• A 95% confidence score does NOT mean 95% certainty of TB infection — "
            "it means the AI found patterns strongly matching those in TB-positive "
            "training images/profiles\n"
            "• The model was trained on a specific dataset; performance may vary on "
            "different imaging equipment or staining protocols\n"
            "• Confidence should always be interpreted alongside clinical history, "
            "laboratory culture, and GeneXpert PCR results\n"
            "• AI confidence ≠ diagnostic certainty"
        ),
    }

    IQA = {
        "overview": (
            "**Image Quality Assessment (IQA) Engine**\n\n"
            "Before running AI analysis, TB-OS automatically assesses the quality "
            "of the uploaded microscopy image. A poor-quality image produces unreliable predictions.\n\n"
            "**IQA Metrics Evaluated:**\n"
            "• **Sharpness** — Laplacian variance (detects blur/focus issues)\n"
            "• **Brightness** — mean pixel intensity (detects under/over-exposure)\n"
            "• **Contrast** — RMS contrast (detects low-contrast slides)\n"
            "• **Noise Level** — high-frequency noise estimation\n"
            "• **Overall Quality Score** — composite 0–100 score\n\n"
            "The IQA card is displayed immediately after image upload (before running analysis)."
        ),
        "rejection": (
            "**Why Was My Image Rejected?**\n\n"
            "An image may be flagged as low-quality (or rejected) if:\n"
            "• **Too blurry** — out-of-focus slide (low Laplacian variance < threshold)\n"
            "• **Too dark** — insufficient illumination (mean brightness < 50)\n"
            "• **Too bright** — overexposed slide (mean brightness > 200)\n"
            "• **Low contrast** — poor staining differentiation\n"
            "• **Wrong format** — not a valid image file\n"
            "• **Too small** — resolution below recommended 1024×1024 px\n\n"
            "**Solution:** Re-capture the slide image at 1000× oil-immersion objective, "
            "ensure proper Ziehl-Neelsen staining, and use adequate microscope illumination."
        ),
    }

    VALIDATION = {
        "overview": (
            "**External Validation & Generalization Testing**\n\n"
            "The External Validation Dashboard tests how well the AI generalises "
            "to data from different sources — a critical step before clinical deployment.\n\n"
            "**What is tested:**\n"
            "• Performance on unseen external datasets\n"
            "• Sensitivity (true positive rate) across different TB prevalence settings\n"
            "• Specificity (true negative rate) to minimise false alarms\n"
            "• AUC-ROC curves for each validation cohort\n"
            "• Domain shift analysis (performance drop from training to external data)\n\n"
            "**Why it matters:** A model that achieves 97% on training data may perform "
            "differently on images from a different hospital with different equipment "
            "or staining protocols."
        ),
        "generalization": (
            "**What Is Generalization?**\n\n"
            "Generalization measures how well an AI model performs on data it has "
            "never seen during training — the key test of real-world reliability.\n\n"
            "Poor generalization (overfitting) means the model memorised training "
            "data patterns but cannot adapt to new samples. TB-OS addresses this via:\n"
            "• SMOTE class balancing to prevent bias toward majority class\n"
            "• 5-fold cross-validation during training\n"
            "• External validation on independent datasets\n"
            "• Deterministic inference (reproducible, no random variance)"
        ),
    }

    REPORTS = {
        "pdf": (
            "**PDF Clinical Report — 3-Page Structure:**\n\n"
            "**Page 1** — Patient Information & AI Diagnosis\n"
            "• Hospital header, patient ID, sample ID\n"
            "• AI prediction result with risk classification\n"
            "• Confidence scores (image, metabolomics, fused)\n"
            "• Report timestamp and SHA-256 traceability hash\n\n"
            "**Page 2** — Technical Analysis & Methodology\n"
            "• IQA metrics (sharpness, brightness, contrast)\n"
            "• Metabolomics biomarker values\n"
            "• Decision Fusion consistency status\n"
            "• AI model architecture specifications\n"
            "• Accuracy metrics and training details\n\n"
            "**Page 3** — Clinical Decision Support (CDSS)\n"
            "• AI-generated clinical narrative\n"
            "• WHO/CDC public health guidelines\n"
            "• Recommended next clinical steps\n"
            "• Mandatory physician disclaimer"
        ),
        "history": (
            "**Analysis History Ledger**\n\n"
            "Every analysis is saved to the database with:\n"
            "• Timestamp, prediction result, confidence score\n"
            "• Risk level classification\n"
            "• Sample ID (SMPL-XXXX) and Patient ID (TB-ANON-XXXX)\n"
            "• Decision fusion consistency status\n"
            "• Image quality score\n\n"
            "History can be filtered by diagnosis (positive/negative) and "
            "searched by sample/patient ID. Records can be exported as CSV or JSON."
        ),
    }

    CDSS = {
        "overview": (
            "**Clinical Decision Support System (CDSS)**\n\n"
            "The CDSS module provides structured post-analysis educational guidance. "
            "It does NOT replace physician diagnosis.\n\n"
            "The CDSS generates:\n"
            "• **AI Clinical Narrative** — synthesis of image XAI findings, "
            "metabolomics drivers, IQA score, and fusion status\n"
            "• **Recommended Next Steps** — standard clinical pathway guidance\n"
            "  (e.g., sputum culture, GeneXpert PCR, chest X-ray)\n"
            "• **Patient Precautions** — infection control guidance\n"
            "• **Risk Explanation** — plain-language explanation of confidence tier\n"
            "• **WHO/CDC References** — public health guidelines and citations"
        ),
    }

    TB_EDUCATION = {
        "what_is_tb": (
            "**What is Tuberculosis (TB)?**\n\n"
            "Tuberculosis is a serious infectious disease caused by the bacterium "
            "*Mycobacterium tuberculosis*. TB primarily affects the lungs "
            "(pulmonary TB) but can also affect other organs including the brain, "
            "kidneys, and spine (extrapulmonary TB).\n\n"
            "TB is one of the world's leading infectious killers:\n"
            "• ~10 million people develop TB each year globally (WHO, 2023)\n"
            "• ~1.5 million deaths per year\n"
            "• It is the leading infectious disease killer after COVID-19\n"
            "• TB is curable and preventable"
        ),
        "spread": (
            "**How Does TB Spread?**\n\n"
            "TB is spread through the air when a person with active pulmonary TB:\n"
            "• Coughs, sneezes, speaks, or sings\n"
            "• Releases tiny infectious droplet nuclei (1–5 µm) containing M. tuberculosis\n\n"
            "**TB is NOT spread by:**\n"
            "• Touching surfaces\n"
            "• Sharing food or drink\n"
            "• Kissing\n"
            "• Blood contact\n\n"
            "**Risk factors for transmission:**\n"
            "• Close, prolonged contact with an active TB patient\n"
            "• Poorly ventilated enclosed spaces\n"
            "• Immunocompromised individuals (HIV, diabetes, malnutrition)"
        ),
        "symptoms": (
            "**Common Symptoms of Active TB:**\n\n"
            "**Pulmonary (Lung) TB:**\n"
            "• Persistent cough lasting 3+ weeks (may produce blood-streaked sputum)\n"
            "• Chest pain\n"
            "• Coughing up blood (haemoptysis)\n"
            "• Shortness of breath\n\n"
            "**Systemic symptoms (all forms):**\n"
            "• Unexplained weight loss\n"
            "• Fatigue and weakness\n"
            "• Fever (especially in evenings)\n"
            "• Night sweats\n"
            "• Loss of appetite\n\n"
            "⚠️ *These symptoms do not confirm TB — many other conditions share them. "
            "Clinical evaluation and laboratory testing are required.*"
        ),
        "diagnosis": (
            "**How Is TB Diagnosed?**\n\n"
            "TB diagnosis requires laboratory confirmation. Key methods:\n\n"
            "1. **Sputum Smear Microscopy (Ziehl-Neelsen)** — stains acid-fast bacilli "
            "in sputum. Fast (~1 hour) but lower sensitivity (~40-60%)\n\n"
            "2. **GeneXpert MTB/RIF (CBNAAT)** — PCR-based detection. Very sensitive "
            "and specific. Also detects rifampicin resistance. Results in ~2 hours\n\n"
            "3. **Culture** — Gold standard. Grows TB bacteria in liquid/solid media. "
            "Highly sensitive but takes 2–8 weeks\n\n"
            "4. **Chest X-Ray** — Identifies lung infiltrates, cavities. Cannot confirm "
            "TB alone but guides suspicion\n\n"
            "5. **Tuberculin Skin Test (TST/Mantoux)** — Tests for TB infection (not disease)\n\n"
            "6. **IGRA (Interferon Gamma Release Assay)** — Blood test for latent TB\n\n"
            "7. **Drug Susceptibility Testing (DST)** — Determines antibiotic resistance pattern"
        ),
        "treatment": (
            "**General Overview of TB Treatment**\n\n"
            "⚠️ *The following is general educational information only. "
            "TB treatment must be prescribed and supervised by a qualified physician.*\n\n"
            "TB is curable with a course of antibiotics lasting 6–24 months, "
            "depending on the type:\n\n"
            "• **Drug-Sensitive TB (DS-TB):** Standard regimen ~6 months "
            "(typically 4 drugs for 2 months + 2 drugs for 4 months)\n\n"
            "• **Drug-Resistant TB (MDR-TB):** 18–24 months with second-line agents\n\n"
            "• **Extensively Drug-Resistant TB (XDR-TB):** Requires specialised "
            "treatment under expert supervision\n\n"
            "**Key principle:** All TB treatment is managed under **Directly Observed "
            "Therapy (DOTS)** to prevent treatment abandonment and drug resistance.\n\n"
            "Please consult a qualified physician for personalised treatment guidance."
        ),
        "prevention": (
            "**TB Prevention & Infection Control**\n\n"
            "• **BCG Vaccination** — protects infants and young children from severe TB\n"
            "• **Treat active TB promptly** — reduces community transmission\n"
            "• **Ventilation** — ensure adequate fresh air in living/working spaces\n"
            "• **Contact tracing** — identify and screen close contacts of TB patients\n"
            "• **Latent TB treatment** — prevents progression from latent to active TB\n"
            "• **Infection control in healthcare** — N95 respirators, negative-pressure rooms\n"
            "• **Nutritional support** — adequate nutrition strengthens immune defence\n"
            "• **HIV management** — HIV-positive individuals have ~20× higher TB risk; "
            "antiretroviral therapy is essential"
        ),
        "latent_vs_active": (
            "**Latent vs Active TB:**\n\n"
            "| | Latent TB | Active TB |\n"
            "|--|-----------|----------|\n"
            "| Bacteria | Present but dormant | Actively multiplying |\n"
            "| Symptoms | None | Yes (cough, fever, etc.) |\n"
            "| Contagious | No | Yes |\n"
            "| Smear/culture | Negative | Usually positive |\n"
            "| Treatment | Preventive therapy | Full antibiotic course |\n\n"
            "~25% of the world's population has latent TB infection. "
            "Only ~5-10% of latent cases progress to active TB over a lifetime."
        ),
    }

    TECHNOLOGY = {
        "stack": (
            "**Technology Stack:**\n\n"
            "**Frontend:**\n"
            "• React 18 with hooks\n"
            "• Framer Motion — animations\n"
            "• Three.js + @react-three/fiber + @react-three/drei — 3D visualisations\n"
            "• Lucide React — icons\n"
            "• jsPDF + jspdf-autotable — PDF generation\n"
            "• Vite — build system\n\n"
            "**Backend:**\n"
            "• Python 3.x + Flask — REST API\n"
            "• SQLAlchemy + SQLite — database\n"
            "• Flask-CORS — cross-origin support\n"
            "• joblib — model serialisation/loading\n"
            "• NumPy + Pandas + Pillow — data processing\n"
            "• scikit-learn — Random Forest + Gradient Boosting\n"
            "• PyTorch (optional) — Vision Transformer features\n"
            "• psutil — system telemetry\n\n"
            "**AI Models:**\n"
            "• Vision Transformer (ViT) for patch-level image feature extraction\n"
            "• Random Forest + Gradient Boosting ensemble (image)\n"
            "• Random Forest + Gradient Boosting ensemble (metabolomics)\n"
            "• Grad-CAM for explainability"
        ),
    }

    LIMITATIONS = {
        "list": (
            "**System Limitations & Important Caveats:**\n\n"
            "1. **Not a diagnostic tool** — AI output requires physician confirmation\n"
            "2. **Training data scope** — trained on 1,000 images; may not generalise "
            "to all equipment types or staining protocols\n"
            "3. **Metabolomics accuracy** — 100% on validation set may not hold on "
            "independent external cohorts\n"
            "4. **No drug resistance detection** — cannot determine MDR-TB or XDR-TB\n"
            "5. **Image dependency** — result quality depends heavily on image quality; "
            "blurry or poorly stained slides reduce reliability\n"
            "6. **Limited to sputum smear TB** — cannot detect extrapulmonary TB\n"
            "7. **Population bias** — performance may vary across geographic regions\n"
            "8. **Clinical validation** — requires prospective clinical trial validation "
            "before real-world deployment"
        ),
    }

    FAQS: List[Dict[str, Any]] = [
        {"q": "what does this confidence score mean", "tags": ["confidence", "score"],
         "a": "confidence.meaning"},
        {"q": "how does the ai analyze images", "tags": ["image", "model", "ai"],
         "a": "ai.image_model"},
        {"q": "what is explainable ai", "tags": ["xai", "explainable"],
         "a": "xai.overview"},
        {"q": "what is decision fusion", "tags": ["fusion", "decision"],
         "a": "fusion.overview"},
        {"q": "what is image quality assessment", "tags": ["iqa", "quality", "image"],
         "a": "iqa.overview"},
        {"q": "why was my image rejected", "tags": ["rejected", "quality", "image"],
         "a": "iqa.rejection"},
        {"q": "what does generalization mean", "tags": ["generalization", "validation"],
         "a": "validation.generalization"},
        {"q": "what happens if image and csv disagree", "tags": ["disagree", "fusion", "discrepancy"],
         "a": "fusion.disagree"},
        {"q": "what datasets were used", "tags": ["dataset", "training", "data"],
         "a": "ai.training"},
        {"q": "how accurate is this model", "tags": ["accuracy", "performance"],
         "a": "ai.training"},
        {"q": "what technologies were used", "tags": ["technology", "stack", "tech"],
         "a": "tech.stack"},
        {"q": "who developed this system", "tags": ["developer", "team", "project"],
         "a": "project.team"},
        {"q": "what are the limitations", "tags": ["limitations", "caveats"],
         "a": "limitations.list"},
        {"q": "what is tb", "tags": ["tb", "tuberculosis", "disease"],
         "a": "tb.what_is_tb"},
        {"q": "how does tb spread", "tags": ["spread", "transmission", "tb"],
         "a": "tb.spread"},
        {"q": "what are tb symptoms", "tags": ["symptoms", "tb", "signs"],
         "a": "tb.symptoms"},
        {"q": "how is tb diagnosed", "tags": ["diagnosis", "test", "tb"],
         "a": "tb.diagnosis"},
        {"q": "what is the treatment for tb", "tags": ["treatment", "tb", "medicine"],
         "a": "tb.treatment"},
        {"q": "what does the heatmap show", "tags": ["heatmap", "xai", "attention"],
         "a": "xai.heatmap"},
        {"q": "how does the system work", "tags": ["workflow", "system", "process"],
         "a": "project.workflow"},
        {"q": "what is the pdf report", "tags": ["report", "pdf", "download"],
         "a": "reports.pdf"},
        {"q": "explain the architecture", "tags": ["architecture", "system", "design"],
         "a": "project.architecture"},
        {"q": "what is a vision transformer", "tags": ["vit", "transformer", "model"],
         "a": "ai.image_model"},
        {"q": "explain the workflow", "tags": ["workflow", "steps", "process"],
         "a": "project.workflow"},
        {"q": "what is latent tb", "tags": ["latent", "tb", "active"],
         "a": "tb.latent_vs_active"},
    ]

    # Mapping of answer keys to content
    @classmethod
    def resolve(cls, key: str) -> str:
        """Resolve a dot-notation key to content string."""
        parts = key.split(".", 1)
        if len(parts) != 2:
            return ""
        section, attr = parts
        section_map = {
            "project": cls.PROJECT,
            "ai": cls.AI_MODELS,
            "fusion": cls.DECISION_FUSION,
            "xai": cls.XAI,
            "confidence": cls.CONFIDENCE,
            "iqa": cls.IQA,
            "validation": cls.VALIDATION,
            "reports": cls.REPORTS,
            "cdss": cls.CDSS,
            "tb": cls.TB_EDUCATION,
            "tech": cls.TECHNOLOGY,
            "limitations": cls.LIMITATIONS,
        }
        section_data = section_map.get(section, {})
        return section_data.get(attr, "")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Navigation Engine
# ══════════════════════════════════════════════════════════════════════════════

class NavigationEngine:
    """
    Maps natural language navigation commands to app view names.
    Returns the target view name if a navigation intent is detected.
    """

    NAV_MAP: List[Tuple[List[str], str]] = [
        (["dashboard", "live diagnostics", "diagnostic", "home", "main", "upload", "analyse", "analyze"], "diagnostic"),
        (["external validation", "validation dashboard", "generalization", "generalisation", "external"], "validation"),
        (["xai", "explainable ai", "heatmap page", "grad-cam", "gradcam", "explain ai"], "xai"),
        (["cdss", "clinical guidance", "clinical decision", "guidance page", "medical guidance"], "cdss"),
        (["history", "analysis history", "records", "reports", "view history", "past analyses"], "history"),
    ]

    @classmethod
    def detect_navigation(cls, message: str) -> Optional[str]:
        """
        Returns the target view key if the message contains a navigation command,
        or None if no navigation intent is found.
        """
        msg = message.lower()
        # Check for navigation intent words
        nav_triggers = ["go to", "open", "show", "navigate", "take me to", "switch to", "view"]
        has_trigger = any(trigger in msg for trigger in nav_triggers)

        # Also check for direct page name mention without trigger (e.g. "xai page", "history")
        for keywords, view in cls.NAV_MAP:
            for kw in keywords:
                if kw in msg:
                    # For short keywords, require a trigger to avoid false positives
                    if len(kw) <= 4 and not has_trigger:
                        continue
                    return view
        return None


# ══════════════════════════════════════════════════════════════════════════════
# 3. Context Engine
# ══════════════════════════════════════════════════════════════════════════════

class ContextEngine:
    """
    Identifies which knowledge topic(s) are most relevant to a user query.
    Returns an ordered list of (topic_key, relevance_score) tuples.
    """

    TOPIC_KEYWORDS: Dict[str, List[str]] = {
        "confidence.meaning": ["confidence", "score", "percent", "%", "probability", "certainty", "how sure", "risk level"],
        "confidence.limitations": ["confidence limitation", "not accurate", "wrong confidence", "misleading"],
        "fusion.overview": ["decision fusion", "fusion", "combine", "weighted", "60%", "40%", "combine models"],
        "fusion.consistency": ["consistency", "agreement", "consistent", "verified", "discrepancy"],
        "fusion.disagree": ["disagree", "conflict", "mismatch", "image and csv", "different result", "gated"],
        "xai.overview": ["explainable", "xai", "explain", "explainability", "interpretable"],
        "xai.heatmap": ["heatmap", "heat map", "grad-cam", "gradcam", "attention map", "coloured overlay", "colour"],
        "xai.attention": ["attention", "activated region", "what the model sees", "focus", "highlighted"],
        "ai.image_model": ["image model", "vision transformer", "vit", "cnn", "microscopy model", "smear model", "image ai"],
        "ai.metabolomics_model": ["metabolomics", "csv model", "biomarker", "glucose", "lactate", "creatinine", "alanine", "citrate", "blood"],
        "ai.training": ["training", "dataset", "accuracy", "performance", "training data", "smote", "cross-validation", "how accurate"],
        "iqa.overview": ["image quality", "iqa", "quality assessment", "quality score", "sharpness", "brightness", "contrast", "noise"],
        "iqa.rejection": ["rejected", "rejection", "low quality", "failed quality", "why rejected", "bad image"],
        "validation.overview": ["external validation", "validation dashboard", "performance on external"],
        "validation.generalization": ["generalization", "generalisation", "overfitting", "unseen data", "new data"],
        "project.overview": ["what is this", "what is tb-os", "system overview", "about this", "what does this do", "project"],
        "project.architecture": ["architecture", "system design", "how is it built", "backend", "frontend", "api", "database"],
        "project.workflow": ["workflow", "how to use", "steps", "process", "how it works", "step by step"],
        "project.team": ["who made", "developed", "team", "developer", "created by"],
        "reports.pdf": ["pdf", "report", "download", "generate report", "clinical report"],
        "reports.history": ["history", "past analyses", "analysis log", "records", "ledger"],
        "cdss.overview": ["cdss", "clinical guidance", "clinical decision", "next steps", "recommended"],
        "tb.what_is_tb": ["what is tb", "tuberculosis", "mycobacterium", "what is tuberculosis"],
        "tb.spread": ["spread", "contagious", "transmission", "how does tb spread", "catch tb"],
        "tb.symptoms": ["symptoms", "signs", "cough", "fever", "night sweat", "weight loss"],
        "tb.diagnosis": ["diagnose", "diagnosis", "genexpert", "culture", "smear test", "pcr", "mantoux", "igra"],
        "tb.treatment": ["treatment", "cure", "medicine", "antibiotic", "drugs for tb", "regimen", "therapy"],
        "tb.prevention": ["prevention", "prevent", "bcg", "vaccine", "infection control", "protect"],
        "tb.latent_vs_active": ["latent", "latent tb", "active tb", "difference between"],
        "tech.stack": ["technology", "tech stack", "react", "flask", "pytorch", "what tech", "built with"],
        "limitations.list": ["limitations", "limitation", "drawback", "weakness", "not accurate", "caveat", "what it cannot"],
    }

    @classmethod
    def identify_topics(cls, message: str) -> List[Tuple[str, int]]:
        """
        Returns a list of (topic_key, score) sorted by relevance score descending.
        Score = number of keyword matches.
        """
        msg = message.lower()
        scores: Dict[str, int] = {}
        for topic, keywords in cls.TOPIC_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in msg)
            if score > 0:
                scores[topic] = score
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Safety Filter
# ══════════════════════════════════════════════════════════════════════════════

class SafetyFilter:
    """
    Detects and blocks personalized medical advice requests.
    Returns a safety disclaimer response for prohibited queries.
    """

    SAFETY_DISCLAIMER = (
        "⚠️ **Medical Advice Disclaimer**\n\n"
        "I'm an educational AI assistant for the TB-OS system. "
        "I **cannot** provide:\n"
        "• Personalized treatment recommendations\n"
        "• Drug prescriptions or dosages\n"
        "• Medical diagnosis for any individual\n\n"
        "For medical concerns, please consult a **qualified healthcare professional** "
        "such as a physician, pulmonologist, or infectious disease specialist.\n\n"
        "I can provide general educational information about TB, the AI system, "
        "or explain what the analysis results mean in general terms."
    )

    PROHIBITED_PATTERNS: List[str] = [
        r"what (medicine|drug|medication) should i",
        r"prescribe (me|for me)",
        r"(dosage|dose) (for|of|i should)",
        r"should i take",
        r"am i (infected|sick|positive|negative)",
        r"do i have (tb|tuberculosis)",
        r"diagnose (me|my)",
        r"my (result|diagnosis|test)",
        r"treat (my|me)",
        r"(my|the) patient.*treatment",
    ]

    @classmethod
    def is_prohibited(cls, message: str) -> bool:
        """Returns True if the message requests personalized medical advice."""
        msg = message.lower()
        for pattern in cls.PROHIBITED_PATTERNS:
            if re.search(pattern, msg):
                return True
        # Simple keyword check for direct treatment/prescription requests
        prohibited_phrases = [
            "what medicine should", "what drug should", "prescribe me",
            "diagnose me", "am i sick", "do i have tb", "my treatment",
            "my dose", "my dosage"
        ]
        return any(phrase in msg for phrase in prohibited_phrases)

    @classmethod
    def get_disclaimer(cls) -> str:
        return cls.SAFETY_DISCLAIMER


# ══════════════════════════════════════════════════════════════════════════════
# 5. Response Generator
# ══════════════════════════════════════════════════════════════════════════════

class ResponseGenerator:
    """
    Selects and formats the best response for a given query.
    Integrates KnowledgeBase, ContextEngine, SafetyFilter, and NavigationEngine.
    """

    GREETING_PATTERNS = ["hi", "hello", "hey", "good morning", "good afternoon", "greetings"]
    THANKS_PATTERNS = ["thank", "thanks", "thank you", "great", "perfect", "helpful"]

    GREETING_RESPONSE = (
        "👋 **Hello! I'm ARIA** — the AI Research & Information Assistant for TB-OS V2.0.\n\n"
        "I can help you:\n"
        "• 🧠 **Understand AI predictions** — confidence scores, heatmaps, fusion\n"
        "• 🔬 **Learn about the system** — how the AI works, workflow, architecture\n"
        "• 🫁 **Learn about Tuberculosis** — symptoms, diagnosis, prevention\n"
        "• 🗺️ **Navigate the app** — just say 'Go to XAI' or 'Open History'\n\n"
        "Try a suggested question below, or type anything to get started!"
    )

    THANKS_RESPONSE = (
        "You're welcome! 😊 Feel free to ask anything else about the TB-OS system, "
        "AI predictions, or tuberculosis. I'm here to help!"
    )

    FALLBACK_RESPONSE = (
        "I don't have specific information about that query. "
        "Here are some topics I can help with:\n\n"
        "• **AI System**: How the models work, accuracy, training\n"
        "• **Confidence Scores**: What they mean and their limitations\n"
        "• **Decision Fusion**: How image and CSV results are combined\n"
        "• **Explainable AI**: Heatmaps and attention maps\n"
        "• **Tuberculosis**: Symptoms, diagnosis, prevention\n"
        "• **Navigation**: Ask me to 'open' any page\n\n"
        "What would you like to know?"
    )

    @classmethod
    def generate(
        cls,
        message: str,
        current_view: str = "diagnostic",
        result: Optional[Dict[str, Any]] = None,
        conversation_history: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        Main response generation method.

        Returns:
            {
                "response": str,          # Formatted markdown response
                "navigate_to": str|None,  # View to navigate to (or None)
                "suggestions": list[str], # Follow-up question suggestions
                "safety_triggered": bool, # Whether safety filter fired
            }
        """
        msg = message.strip()

        # 1. Safety check
        if SafetyFilter.is_prohibited(msg):
            return {
                "response": SafetyFilter.get_disclaimer(),
                "navigate_to": None,
                "suggestions": [
                    "What are TB symptoms?",
                    "How is TB diagnosed?",
                    "What is Decision Fusion?",
                    "What does confidence score mean?",
                ],
                "safety_triggered": True,
            }

        # 2. Greeting
        msg_lower = msg.lower()
        if any(g in msg_lower for g in cls.GREETING_PATTERNS) and len(msg) < 30:
            return {
                "response": cls.GREETING_RESPONSE,
                "navigate_to": None,
                "suggestions": [
                    "How does the AI work?",
                    "What is TB?",
                    "What is Decision Fusion?",
                    "Show me the heatmap page",
                ],
                "safety_triggered": False,
            }

        # 3. Thanks
        if any(t in msg_lower for t in cls.THANKS_PATTERNS) and len(msg) < 30:
            return {
                "response": cls.THANKS_RESPONSE,
                "navigate_to": None,
                "suggestions": ["What else can I learn?", "How is TB diagnosed?"],
                "safety_triggered": False,
            }

        # 4. Navigation intent
        nav_target = NavigationEngine.detect_navigation(msg)
        if nav_target:
            view_names = {
                "diagnostic": "Live Diagnostics",
                "validation": "External Validation",
                "xai": "Explainable AI (XAI)",
                "cdss": "Clinical Guidance (CDSS)",
                "history": "Analysis History",
            }
            view_label = view_names.get(nav_target, nav_target)
            return {
                "response": f"🗺️ Navigating to **{view_label}**...\n\n"
                            f"You'll find the {view_label} section now active. "
                            f"Let me know if you have questions about what you see there!",
                "navigate_to": nav_target,
                "suggestions": cls._get_view_suggestions(nav_target),
                "safety_triggered": False,
            }

        # 5. Prediction-specific questions (when result exists)
        if result:
            pred_response = cls._handle_prediction_question(msg_lower, result)
            if pred_response:
                return {
                    "response": pred_response,
                    "navigate_to": None,
                    "suggestions": [
                        "What does the heatmap show?",
                        "What is Decision Fusion?",
                        "What does this confidence score mean?",
                        "Show me the XAI page",
                    ],
                    "safety_triggered": False,
                }

        # 6. Knowledge base lookup
        topics = ContextEngine.identify_topics(msg)
        if topics:
            top_key, _ = topics[0]
            content = KnowledgeBase.resolve(top_key)
            if content:
                # Append follow-up suggestions based on topic
                suggestions = cls._get_topic_suggestions(top_key, current_view)
                return {
                    "response": content,
                    "navigate_to": None,
                    "suggestions": suggestions,
                    "safety_triggered": False,
                }

        # 7. FAQ matching
        faq_response = cls._match_faq(msg_lower)
        if faq_response:
            return {
                "response": faq_response,
                "navigate_to": None,
                "suggestions": ["What else can you help with?"],
                "safety_triggered": False,
            }

        # 8. Fallback
        return {
            "response": cls.FALLBACK_RESPONSE,
            "navigate_to": None,
            "suggestions": [
                "How does the AI work?",
                "What is TB?",
                "What is Decision Fusion?",
                "What are the limitations?",
            ],
            "safety_triggered": False,
        }

    @classmethod
    def _handle_prediction_question(cls, msg: str, result: Dict) -> Optional[str]:
        """Handles questions about the current prediction result."""
        pred = result.get("prediction", "Unknown")
        conf = result.get("confidence", 0)
        img_conf = result.get("image_confidence", conf)
        meta_conf = result.get("metabolomics_confidence", conf)
        fusion = result.get("decision_fusion", {})
        consistency = fusion.get("consistency_status", "VERIFIED CONSISTENT")
        is_positive = "Tuberculosis Detected" in pred

        if any(kw in msg for kw in ["why did", "why predict", "why positive", "why negative", "what contributed", "what caused"]):
            return (
                f"**Prediction Explanation: {pred}**\n\n"
                f"The AI reached this conclusion using two independent models:\n\n"
                f"• **Image Model confidence:** {img_conf*100:.1f}% {'(TB features detected)' if img_conf >= 0.5 else '(No TB features)'}\n"
                f"• **Metabolomics confidence:** {meta_conf*100:.1f}% {'(Elevated TB biomarkers)' if meta_conf >= 0.5 else '(Normal biomarker range)'}\n"
                f"• **Fused confidence:** {conf*100:.1f}% (60% × image + 40% × metabolomics)\n"
                f"• **Decision consistency:** {consistency}\n\n"
                + ("The model found spatial patterns in the microscopy image consistent "
                   "with acid-fast bacilli structures, and/or metabolomics biomarkers "
                   "shifted toward TB-positive profiles." if is_positive else
                   "The model found no significant acid-fast bacilli patterns in the "
                   "microscopy image, and metabolomics biomarkers remained within "
                   "normal reference ranges.")
                + "\n\n⚠️ *This is an AI risk estimate, not a clinical diagnosis.*"
            )

        if any(kw in msg for kw in ["confidence", "what does", "score mean", "percent", "%"]):
            return (
                f"**Current Analysis Confidence: {conf*100:.1f}%**\n\n"
                f"This means the AI assigned a {conf*100:.1f}% probability of TB being "
                f"present, based on patterns learned from 1,000 training images and "
                f"clinical metabolomics profiles.\n\n"
                f"**Breakdown:**\n"
                f"• Image model: {img_conf*100:.1f}%\n"
                f"• Metabolomics model: {meta_conf*100:.1f}%\n"
                f"• Final fused: {conf*100:.1f}%\n\n"
                + cls._get_risk_tier_text(conf)
                + "\n\n⚠️ *Confidence ≠ certainty. Clinical confirmation is required.*"
            )

        if any(kw in msg for kw in ["fusion", "fused", "combined", "both models"]):
            return (
                f"**Fusion Result for This Analysis:**\n\n"
                f"Final P(TB) = 0.60 × {img_conf:.3f} (image) + 0.40 × {meta_conf:.3f} (metabolomics) "
                f"= **{conf:.3f} ({conf*100:.1f}%)**\n\n"
                f"Consistency status: **{consistency}**\n\n"
                + ("Both models agreed on the prediction. " if "CONSISTENT" in consistency
                   else "⚠️ The models disagreed — re-verify patient sample matching. ")
                + "The 60/40 weighting reflects the higher clinical weight given to "
                "direct microscopy evidence."
            )

        return None

    @classmethod
    def _get_risk_tier_text(cls, confidence: float) -> str:
        pct = confidence * 100
        if pct >= 85:
            return "🔴 **Risk Tier: CRITICAL HIGH RISK** — Urgent clinical confirmation required"
        elif pct >= 70:
            return "🟠 **Risk Tier: HIGH RISK** — Clinical follow-up required"
        elif pct >= 50:
            return "🟡 **Risk Tier: MODERATE RISK** — Further testing recommended"
        elif pct >= 30:
            return "🟢 **Risk Tier: LOW RISK** — Monitor if symptomatic"
        else:
            return "🟢 **Risk Tier: MINIMAL RISK** — Very low probability"

    @classmethod
    def _match_faq(cls, msg: str) -> Optional[str]:
        """Fuzzy-match against FAQ database."""
        best_score = 0
        best_answer_key = None
        for faq in KnowledgeBase.FAQS:
            score = sum(1 for tag in faq["tags"] if tag in msg)
            score += (1 if faq["q"] in msg else 0) * 3
            if score > best_score:
                best_score = score
                best_answer_key = faq["a"]
        if best_score >= 1 and best_answer_key:
            return KnowledgeBase.resolve(best_answer_key)
        return None

    @classmethod
    def _get_view_suggestions(cls, view: str) -> List[str]:
        suggestions = {
            "diagnostic": ["How does image upload work?", "What is IQA?", "How do I analyse a sample?"],
            "validation": ["What is generalization?", "What datasets were used?", "How is external validation done?"],
            "xai": ["What does the heatmap show?", "What is Grad-CAM?", "What are attention maps?"],
            "cdss": ["What is CDSS?", "What is TB?", "What are the next steps after a positive result?"],
            "history": ["What is in the PDF report?", "How do I export records?", "What is the analysis ledger?"],
        }
        return suggestions.get(view, ["How does the AI work?", "What is TB?"])

    @classmethod
    def _get_topic_suggestions(cls, topic_key: str, current_view: str) -> List[str]:
        follow_ups = {
            "xai.overview": ["What does the heatmap show?", "What are attention maps?", "Open XAI page"],
            "xai.heatmap": ["What is Grad-CAM?", "What are activated regions?"],
            "fusion.overview": ["What happens if image and CSV disagree?", "What are the 4 fusion cases?"],
            "fusion.disagree": ["What is Decision Fusion?", "What is image quality assessment?"],
            "confidence.meaning": ["What are the limitations?", "Why did the AI predict positive?"],
            "iqa.overview": ["Why was my image rejected?", "What resolution should my image be?"],
            "iqa.rejection": ["How do I prepare a proper slide?", "What is image quality assessment?"],
            "tb.what_is_tb": ["How does TB spread?", "What are TB symptoms?", "How is TB diagnosed?"],
            "tb.symptoms": ["How is TB diagnosed?", "What is latent TB?"],
            "tb.diagnosis": ["How does this AI system compare to GeneXpert?", "What are TB symptoms?"],
            "ai.image_model": ["What is a Vision Transformer?", "How accurate is the model?"],
            "project.overview": ["Explain the architecture", "How does the workflow work?"],
            "limitations.list": ["What are the future improvements planned?", "How accurate is the model?"],
        }
        defaults = ["What is TB?", "How does the AI work?", "What is Decision Fusion?", "Open XAI page"]
        return follow_ups.get(topic_key, defaults)


# ══════════════════════════════════════════════════════════════════════════════
# 6. Conversation Manager
# ══════════════════════════════════════════════════════════════════════════════

class ConversationManager:
    """
    Manages session-level conversation state.
    Tracks message history and avoids repetitive responses.
    """

    def __init__(self):
        self.history: List[Dict[str, str]] = []
        self.seen_topics: List[str] = []

    def add_message(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})

    def get_recent_context(self, n: int = 3) -> List[Dict]:
        return self.history[-n:] if len(self.history) >= n else self.history


# ══════════════════════════════════════════════════════════════════════════════
# 7. Public Chat API
# ══════════════════════════════════════════════════════════════════════════════

def process_chat_message(
    message: str,
    current_view: str = "diagnostic",
    result: Optional[Dict[str, Any]] = None,
    conversation_history: Optional[List[Dict]] = None,
) -> Dict[str, Any]:
    """
    Public entry point for the /assistant/chat Flask endpoint.

    Args:
        message: User's input text
        current_view: Active page ('diagnostic'|'validation'|'xai'|'cdss'|'history')
        result: Last prediction result dict (or None if no analysis done)
        conversation_history: Previous messages in session

    Returns:
        {
            "response": str,          # Formatted markdown response
            "navigate_to": str|None,  # Optional navigation target
            "suggestions": list[str], # Quick-action suggestions
            "safety_triggered": bool
        }
    """
    if not message or not message.strip():
        return {
            "response": "Please type a question or select one of the suggested options below.",
            "navigate_to": None,
            "suggestions": ["How does the AI work?", "What is TB?", "What is Decision Fusion?"],
            "safety_triggered": False,
        }

    return ResponseGenerator.generate(
        message=message,
        current_view=current_view,
        result=result,
        conversation_history=conversation_history or [],
    )
