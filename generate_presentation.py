import os
import sys
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor

def create_tb_presentation(output_path="Major_Project_Presentation.pptx"):
    prs = Presentation()
    
    # 16:9 Widescreen dimensions
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    
    # Theme Color Palette (Medical AI Theme)
    C_NAVY = RGBColor(15, 23, 42)       # #0F172A - Deep Navy
    C_SLATE_BG = RGBColor(241, 245, 249) # #F1F5F9 - Light Slate Gray Background
    C_WHITE = RGBColor(255, 255, 255)   # #FFFFFF
    C_CYAN = RGBColor(14, 116, 144)     # #0E7490 - Deep Cyan / Teal
    C_CYAN_LIGHT = RGBColor(236, 254, 255) # #ECFEFF - Very Light Cyan
    C_INDIGO = RGBColor(67, 56, 202)    # #4338CA - Indigo
    C_EMERALD = RGBColor(16, 185, 129)  # #10B981 - Emerald Green
    C_EMERALD_BG = RGBColor(236, 253, 245) # Light Emerald
    C_TEXT_MAIN = RGBColor(30, 41, 59)  # #1E293B - Dark Charcoal Text
    C_TEXT_MUTED = RGBColor(100, 116, 139) # #64748B - Slate Gray Text
    C_BORDER = RGBColor(226, 232, 240) # #E2E8F0 - Border Gray

    def set_slide_background(slide, color):
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = color

    def add_header(slide, title_text, subtitle_text):
        # Header banner card
        header_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.733), Inches(0.9))
        tf = header_box.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        
        p0 = tf.paragraphs[0]
        p0.text = subtitle_text.upper()
        p0.font.size = Pt(10)
        p0.font.bold = True
        p0.font.color.rgb = C_CYAN
        p0.font.name = 'Arial'
        
        p1 = tf.add_paragraph()
        p1.text = title_text
        p1.font.size = Pt(22)
        p1.font.bold = True
        p1.font.color.rgb = C_NAVY
        p1.font.name = 'Arial'
        p1.space_before = Pt(3)

    def add_card(slide, left, top, width, height, bg_color=C_WHITE, border_color=C_BORDER):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
        shape.fill.solid()
        shape.fill.fore_color.rgb = bg_color
        if border_color:
            shape.line.color.rgb = border_color
            shape.line.width = Pt(1)
        else:
            shape.line.fill.background()
        return shape

    def add_notes(slide, notes_text):
        notes_slide = slide.notes_slide
        tf = notes_slide.notes_text_frame
        tf.text = notes_text

    # ==========================================
    # SLIDE 1: Title Slide
    # ==========================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_background(s1, C_NAVY)

    # Decorative visual card in title
    dec = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.2), Inches(0.15), Inches(4.8))
    dec.fill.solid()
    dec.fill.fore_color.rgb = C_CYAN
    dec.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(1.2), Inches(1.2), Inches(11.0), Inches(4.8))
    tf = tb.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "MAJOR PROJECT PRESENTATION"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.font.name = 'Arial'
    
    p = tf.add_paragraph()
    p.text = "AI-Powered Tuberculosis Detection &\nClinical Decision Support System"
    p.font.size = Pt(32)
    p.font.bold = True
    p.font.color.rgb = C_WHITE
    p.font.name = 'Arial'
    p.space_before = Pt(12)
    p.space_after = Pt(16)

    p = tf.add_paragraph()
    p.text = "A Multimodal Machine Learning & Vision Transformer Framework Combining Smear Microscopy with Blood Metabolomics"
    p.font.size = Pt(16)
    p.font.color.rgb = RGBColor(203, 213, 225)
    p.font.name = 'Arial'
    p.space_after = Pt(36)

    # Meta cards at bottom
    add_card(s1, 1.2, 5.2, 3.4, 1.2, bg_color=RGBColor(30, 41, 59), border_color=C_CYAN)
    tb_m1 = s1.shapes.add_textbox(Inches(1.3), Inches(5.3), Inches(3.2), Inches(1.0))
    tf_m1 = tb_m1.text_frame
    tf_m1.word_wrap = True
    p = tf_m1.paragraphs[0]
    p.text = "TECHNOLOGY STACK"
    p.font.size = Pt(9)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p = tf_m1.add_paragraph()
    p.text = "PyTorch / ViT • Scikit-Learn • Flask • React • PostgreSQL"
    p.font.size = Pt(11)
    p.font.color.rgb = C_WHITE

    add_card(s1, 4.8, 5.2, 3.4, 1.2, bg_color=RGBColor(30, 41, 59), border_color=C_CYAN)
    tb_m2 = s1.shapes.add_textbox(Inches(4.9), Inches(5.3), Inches(3.2), Inches(1.0))
    tf_m2 = tb_m2.text_frame
    tf_m2.word_wrap = True
    p = tf_m2.paragraphs[0]
    p.text = "KEY METRICS"
    p.font.size = Pt(9)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p = tf_m2.add_paragraph()
    p.text = "92.8% Fused Accuracy • 0.972 ROC-AUC • Dual ESI Pos/Neg"
    p.font.size = Pt(11)
    p.font.color.rgb = C_WHITE

    add_card(s1, 8.4, 5.2, 4.1, 1.2, bg_color=RGBColor(30, 41, 59), border_color=C_CYAN)
    tb_m3 = s1.shapes.add_textbox(Inches(8.5), Inches(5.3), Inches(3.9), Inches(1.0))
    tf_m3 = tb_m3.text_frame
    tf_m3.word_wrap = True
    p = tf_m3.paragraphs[0]
    p.text = "CORE ARCHITECTURE"
    p.font.size = Pt(9)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p = tf_m3.add_paragraph()
    p.text = "Smear Image ViT + UHPLC-ESI-QTOFMS Metabolomics + XAI Engine"
    p.font.size = Pt(11)
    p.font.color.rgb = C_WHITE

    add_notes(s1, "Welcome committee members, professors, and peers. Today I am presenting my Major Project on 'AI-Powered Tuberculosis Detection & Clinical Decision Support System'. This research develops a novel multimodal AI framework that combines vision transformers for microscopy image analysis with UHPLC mass-spectrometry blood metabolomics to deliver accurate, explainable TB diagnosis and biomarker profiling.")

    # ==========================================
    # SLIDE 2: Executive Summary & Clinical Context
    # ==========================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_background(s2, C_SLATE_BG)
    add_header(s2, "Executive Summary & Clinical Context", "Overview & Global Impact")

    # Left Column: Problem & Challenge
    add_card(s2, 0.8, 1.5, 5.6, 5.3)
    tb = s2.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.2), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Global TB Challenge & Diagnostic Gap"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_NAVY
    
    bullets_left = [
        ("High Global Mortality: ", "Tuberculosis remains one of the top infectious killers worldwide (~1.3M deaths annually)."),
        ("Smear Microscopy Limitations: ", "Sputum smear microscopy is widely available but suffers from low sensitivity (30% - 60%)."),
        ("Diagnostic Delay: ", "Bacterial culture takes 2-6 weeks; rapid molecular tests (Xpert) require expensive infrastructure."),
        ("Single Modality Blindspots: ", "Relying strictly on images or blood tests individually misses crucial early systemic metabolic markers.")
    ]
    
    for b_title, b_desc in bullets_left:
        p = tf.add_paragraph()
        p.space_before = Pt(10)
        run1 = p.add_run()
        run1.text = "• " + b_title
        run1.font.bold = True
        run1.font.size = Pt(13)
        run1.font.color.rgb = C_CYAN
        run2 = p.add_run()
        run2.text = b_desc
        run2.font.size = Pt(13)
        run2.font.color.rgb = C_TEXT_MAIN

    # Right Column: Proposed Multimodal Solution
    add_card(s2, 6.8, 1.5, 5.7, 5.3)
    tb = s2.shapes.add_textbox(Inches(7.0), Inches(1.7), Inches(5.3), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Our Multimodal AI Solution"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_NAVY
    
    bullets_right = [
        ("Multimodal Data Integration: ", "Combines Ziehl-Neelsen / fluorescent smear images with plasma LC-MS metabolomics."),
        ("Vision Transformer (ViT): ", "Extracts fine-grained cellular Mtb bacillus morphology & GLCM texture features."),
        ("Dual Ionization Metabolomics: ", "Evaluates ESI positive & negative ion mode lipid/metabolite signatures."),
        ("Explainable AI (XAI) Engine: ", "Provides visual attention heatmaps and metabolite SHAP contribution scores."),
        ("Full-Stack Web App: ", "Deploys Flask REST API + React Vite dashboard with automated PDF clinical diagnostic reports.")
    ]
    
    for b_title, b_desc in bullets_right:
        p = tf.add_paragraph()
        p.space_before = Pt(10)
        run1 = p.add_run()
        run1.text = "• " + b_title
        run1.font.bold = True
        run1.font.size = Pt(13)
        run1.font.color.rgb = C_INDIGO
        run2 = p.add_run()
        run2.text = b_desc
        run2.font.size = Pt(13)
        run2.font.color.rgb = C_TEXT_MAIN

    add_notes(s2, "TB remains a leading global health threat. Traditional diagnostics present a trade-off between speed and accuracy. Our project solves this by introducing a multimodal AI approach: pairing low-cost smear microscopy with high-dimensional plasma metabolomics. This achieves over 92% fused accuracy while maintaining full clinical explainability.")

    # ==========================================
    # SLIDE 3: Problem Statement & Research Objectives
    # ==========================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_background(s3, C_SLATE_BG)
    add_header(s3, "Problem Statement & Project Objectives", "Research Goals")

    objs = [
        ("1. Automated Image Analysis Pipeline", "Develop a high-precision microscopy slide analyzer capable of handling variable lighting, stain quality, and noise using Image Quality Assessment (IQA) and Vision Transformer (ViT) patch representations.", C_CYAN),
        ("2. Dual-Ionization Metabolomics Modeling", "Build machine learning models to profile plasma metabolites across Positive (+H, +NH4) and Negative (-H) ESI ionization modes, mapping lipid alterations (Ceramide, Trehalose-6-mycolate, 12R-HETE).", C_INDIGO),
        ("3. Multimodal Fusion & Consistency Gating", "Engineer a calibrated late-fusion framework combining image confidence and metabolomics probabilities while enforcing clinical consistency gating and automated conflict alerts.", C_EMERALD)
    ]

    left_pos = 0.8
    for title, desc, color in objs:
        add_card(s3, left_pos, 1.5, 3.6, 5.3)
        dec = s3.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left_pos), Inches(1.5), Inches(3.6), Inches(0.12))
        dec.fill.solid()
        dec.fill.fore_color.rgb = color
        dec.line.fill.background()

        tb = s3.shapes.add_textbox(Inches(left_pos + 0.2), Inches(1.8), Inches(3.2), Inches(4.8))
        tf = tb.text_frame
        tf.word_wrap = True
        
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(15)
        p.font.bold = True
        p.font.color.rgb = C_NAVY
        p.space_after = Pt(12)

        p = tf.add_paragraph()
        p.text = desc
        p.font.size = Pt(13)
        p.font.color.rgb = C_TEXT_MAIN
        
        left_pos += 4.05

    add_notes(s3, "Here we highlight our three core research objectives. First, automated slide quality validation and feature extraction. Second, deep metabolomic biomarker analysis across positive and negative mass-spectrometry ion modes. Third, late-fusion integration to predict overall infection risk with clinical consistency gating.")

    # ==========================================
    # SLIDE 4: System Architecture
    # ==========================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_background(s4, C_SLATE_BG)
    add_header(s4, "End-to-End System Architecture", "System Design & Data Flow")

    layers = [
        ("Layer 1: Input & Quality Check", ["• Microscopy Slide Upload", "• Metabolite Concentrations (5 Core + Mass-Spec)", "• Image Quality Assessment (IQA)", "• Contrast / Blur Validation"], C_CYAN),
        ("Layer 2: AI & Inference Models", ["• ViT Feature Extraction", "• GLCM Texture Profiling", "• Metabolomics Random Forest", "• ESI Pos/Neg Biomarker Engine"], C_INDIGO),
        ("Layer 3: Fusion & XAI Engine", ["• Weighted Late Fusion", "• Confidence Calibration", "• Attention Map Visualization", "• Metabolite SHAP Attribution"], C_EMERALD),
        ("Layer 4: Application & Storage", ["• Flask REST API Services", "• React + Vite Web UI", "• PostgreSQL / SQLite DB", "• PDF Clinical Diagnostic Report"], C_NAVY)
    ]

    left_pos = 0.8
    for l_title, l_items, color in layers:
        add_card(s4, left_pos, 1.5, 2.7, 5.3)
        
        hdr = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left_pos + 0.1), Inches(1.6), Inches(2.5), Inches(0.7))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = color
        hdr.line.fill.background()
        
        tb_h = s4.shapes.add_textbox(Inches(left_pos + 0.15), Inches(1.65), Inches(2.4), Inches(0.6))
        tf_h = tb_h.text_frame
        tf_h.word_wrap = True
        p = tf_h.paragraphs[0]
        p.text = l_title
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = C_WHITE
        p.alignment = PP_ALIGN.CENTER

        tb = s4.shapes.add_textbox(Inches(left_pos + 0.15), Inches(2.4), Inches(2.4), Inches(4.2))
        tf = tb.text_frame
        tf.word_wrap = True
        
        for idx, item in enumerate(l_items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = item
            p.font.size = Pt(12)
            p.font.color.rgb = C_TEXT_MAIN
            p.space_after = Pt(8)

        left_pos += 2.95

    add_notes(s4, "This slide illustrates the four modular layers of our architecture. Layer 1 ingests inputs and enforces quality checks. Layer 2 runs modality-specific deep learning and machine learning models. Layer 3 fuses predictions and computes explainability outputs. Layer 4 serves the full-stack web app, manages persistent PostgreSQL storage, and generates diagnostic reports.")

    # ==========================================
    # SLIDE 5: Microscopy Image Analysis Modality
    # ==========================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_background(s5, C_SLATE_BG)
    add_header(s5, "Modality 1: Smear Microscopy Image Pipeline", "Vision Transformer & Texture Feature Extraction")

    add_card(s5, 0.8, 1.5, 6.2, 5.3)
    tb = s5.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.8), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "Microscopy Feature Extraction Workflow"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    steps = [
        ("1. Image Quality Assessment (IQA): ", "Computes Laplacian blur variance, contrast ratio, and illumination uniformity to reject degraded slides prior to inference."),
        ("2. Vision Transformer (ViT) Patch Representation: ", "Splits microscopy slides into 16x16 non-overlapping patches, passing through self-attention transformer layers to capture Mtb bacillus spatial structures."),
        ("3. Statistical & GLCM Texture Features: ", "Extracts Gray-Level Co-occurrence Matrix (GLCM) contrast, dissimilarity, homogeneity, energy, and correlation along with RGB channel color moments."),
        ("4. Classifier Ensemble: ", "Combines ViT embeddings with GLCM texture metrics in a Random Forest Ensemble (84.5% accuracy, 0.915 AUC).")
    ]

    for s_title, s_desc in steps:
        p = tf.add_paragraph()
        p.space_before = Pt(8)
        r1 = p.add_run()
        r1.text = s_title
        r1.font.bold = True
        r1.font.size = Pt(12)
        r1.font.color.rgb = C_CYAN
        r2 = p.add_run()
        r2.text = s_desc
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_TEXT_MAIN

    add_card(s5, 7.3, 1.5, 5.2, 5.3, bg_color=C_CYAN_LIGHT, border_color=C_CYAN)
    tb_r = s5.shapes.add_textbox(Inches(7.5), Inches(1.7), Inches(4.8), Inches(4.9))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True

    p = tf_r.paragraphs[0]
    p.text = "Image Model Benchmarks"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_CYAN

    metrics_img = [
        ("84.5%", "Model Accuracy"),
        ("0.915", "ROC-AUC Score"),
        ("85.2%", "Precision Score"),
        ("83.8%", "Recall Sensitivity")
    ]
    for val, lbl in metrics_img:
        p = tf_r.add_paragraph()
        p.space_before = Pt(12)
        r1 = p.add_run()
        r1.text = f"{lbl}: "
        r1.font.size = Pt(13)
        r1.font.color.rgb = C_TEXT_MUTED
        r2 = p.add_run()
        r2.text = val
        r2.font.bold = True
        r2.font.size = Pt(18)
        r2.font.color.rgb = C_NAVY

    add_notes(s5, "Our microscopy pipeline starts with automated quality control through IQA. If passed, the image undergoes patch-based Vision Transformer encoding paired with statistical GLCM texture extraction. This dual feature engineering enables high sensitivity even when bacillus counts are low.")

    # ==========================================
    # SLIDE 6: Blood Metabolomics Modality
    # ==========================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_background(s6, C_SLATE_BG)
    add_header(s6, "Modality 2: Plasma Metabolomics & Biomarkers", "UHPLC-ESI-QTOFMS Data & Feature Engineering")

    add_card(s6, 0.8, 1.5, 6.2, 5.3)
    tb = s6.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.8), Inches(4.9))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "Metabolomic Profile & Ionization Modes"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    m_info = [
        ("Positive Ion Mode (ESI+): ", "Detects [M+H]+, [M+NH4]+ adducts. Key biomarkers include Ceramide (d18:1/16:0), 12R-HETE, Cholesterol Sulfate, Sphingomyelin, and LPC 18:0."),
        ("Negative Ion Mode (ESI-): ", "Detects [M-H]- adducts. Identifies pathogen-specific lipids such as Trehalose-6-mycolate (Mtb cell wall), Lyso-PI 18:0, and TCA cycle intermediates (Citrate, Succinate, Fumarate)."),
        ("5 Core Clinical Features: ", "Glucose (mmol/L), Lactate (mmol/L), Creatinine (mg/dL), Alanine (µmol/L), Citrate (µmol/L) for rapid clinical bedside entry.")
    ]

    for title, desc in m_info:
        p = tf.add_paragraph()
        p.space_before = Pt(10)
        r1 = p.add_run()
        r1.text = "• " + title
        r1.font.bold = True
        r1.font.size = Pt(12)
        r1.font.color.rgb = C_INDIGO
        r2 = p.add_run()
        r2.text = desc
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_TEXT_MAIN

    add_card(s6, 7.3, 1.5, 5.2, 5.3, bg_color=RGBColor(238, 242, 255), border_color=C_INDIGO)
    tb_r = s6.shapes.add_textbox(Inches(7.5), Inches(1.7), Inches(4.8), Inches(4.9))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True

    p = tf_r.paragraphs[0]
    p.text = "Metabolomics Model Benchmarks"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_INDIGO

    metrics_meta = [
        ("87.4%", "Metabolomics Accuracy"),
        ("0.946", "ROC-AUC Score"),
        ("88.1%", "Precision Score"),
        ("86.7%", "Recall Sensitivity")
    ]
    for val, lbl in metrics_meta:
        p = tf_r.add_paragraph()
        p.space_before = Pt(12)
        r1 = p.add_run()
        r1.text = f"{lbl}: "
        r1.font.size = Pt(13)
        r1.font.color.rgb = C_TEXT_MUTED
        r2 = p.add_run()
        r2.text = val
        r2.font.bold = True
        r2.font.size = Pt(18)
        r2.font.color.rgb = C_INDIGO

    add_notes(s6, "Blood metabolomics offers systemic insights into host response and bacterial lipid shedding. We evaluate both positive and negative mass-spectrometry ion modes based on published NIH Metabolomics Workbench studies. The standalone metabolomics Random Forest model achieves 87.4% accuracy.")

    # ==========================================
    # SLIDE 7: Multimodal Fusion & Consistency Gating
    # ==========================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_background(s7, C_SLATE_BG)
    add_header(s7, "Multimodal Late Fusion & Consistency Gating", "Decision Fusion & Diagnostic Safety Matrix")

    add_card(s7, 0.8, 1.5, 11.733, 1.4, bg_color=C_EMERALD_BG, border_color=C_EMERALD)
    tb = s7.shapes.add_textbox(Inches(1.0), Inches(1.6), Inches(11.3), Inches(1.2))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "Mathematical Score Fusion Equation"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_EMERALD

    p = tf.add_paragraph()
    p.text = "P_fused = ( w_img * P_image ) + ( w_meta * P_metabolomics )   |   Decision = Positive if P_fused >= 0.50"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_NAVY
    p.space_before = Pt(4)

    p = tf.add_paragraph()
    p.text = "Optimal calibrated weights: w_img = 0.45, w_meta = 0.55 (derived via grid-search optimization on validation cohort)"
    p.font.size = Pt(11)
    p.font.color.rgb = C_TEXT_MUTED
    p.space_before = Pt(4)

    add_card(s7, 0.8, 3.1, 5.7, 3.7)
    tb_bl = s7.shapes.add_textbox(Inches(1.0), Inches(3.3), Inches(5.3), Inches(3.3))
    tf_bl = tb_bl.text_frame
    tf_bl.word_wrap = True

    p = tf_bl.paragraphs[0]
    p.text = "Advantages of Multimodal Fusion"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    f_points = [
        "Eliminates False Negatives when sputum bacillus load is low.",
        "Prevents False Positives caused by artifactual slide stains.",
        "Delivers robust confidence scoring even under single-modality noise.",
        "Boosts overall diagnostic accuracy from 84.5% / 87.4% to 92.8%."
    ]
    for pt in f_points:
        p = tf_bl.add_paragraph()
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_MAIN
        p.space_before = Pt(6)

    add_card(s7, 6.8, 3.1, 5.7, 3.7)
    tb_br = s7.shapes.add_textbox(Inches(7.0), Inches(3.3), Inches(5.3), Inches(3.3))
    tf_br = tb_br.text_frame
    tf_br.word_wrap = True

    p = tf_br.paragraphs[0]
    p.text = "Clinical Consistency & Safety Gating"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    gating_points = [
        ("Case 1 (Concordant Positive): ", "Both modalities detect TB (P_img >= 0.5, P_meta >= 0.5) -> High confidence diagnosis."),
        ("Case 2 (Concordant Negative): ", "Both modalities clear patient (P_img < 0.5, P_meta < 0.5) -> Low risk confirmation."),
        ("Case 3 (Discordant Conflict): ", "Modalities disagree -> System flags diagnostic conflict and recommends secondary re-testing."),
        ("Case 4 (IQA Safety Gate): ", "Low quality image (Q < 0.40) is blocked from fusion; automated fallback to metabolomics-only.")
    ]
    for title, desc in gating_points:
        p = tf_br.add_paragraph()
        p.space_before = Pt(6)
        r1 = p.add_run()
        r1.text = "• " + title
        r1.font.bold = True
        r1.font.size = Pt(12)
        r1.font.color.rgb = C_EMERALD
        r2 = p.add_run()
        r2.text = desc
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_TEXT_MAIN

    add_notes(s7, "Rather than relying on a single model, we apply calibrated late fusion. By combining the image model probability (weight 0.45) with the metabolomics probability (weight 0.55), our system achieves superior diagnostic performance. Furthermore, our consistency engine evaluates 4 distinct concordance states and triggers automated clinical safety alerts when modalities conflict.")

    # ==========================================
    # SLIDE 8: Explainable AI & CDSS
    # ==========================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_background(s8, C_SLATE_BG)
    add_header(s8, "Explainable AI (XAI) & Clinical Decision Support", "Model Interpretability & Diagnostic Safety")

    cards_xai = [
        ("ViT Attention Maps", "Generates pixel-level attention overlay heatmaps highlighting microscopy regions containing acid-fast bacillus morphology.", C_CYAN),
        ("Metabolite SHAP Attribution", "Quantifies individual metabolite contributions (e.g. Citrate -0.15, Lactate +0.22) for full bio-transparency.", C_INDIGO),
        ("CDSS Risk Stratification", "Classifies patient status into Low, Moderate, or High Risk with automated threshold alert flags for clinicians.", C_EMERALD),
        ("Automated PDF Reporting", "Instantly generates formal, downloadable clinical diagnostic reports complete with patient metadata and visual charts.", C_NAVY)
    ]

    positions = [(0.8, 1.5), (6.8, 1.5), (0.8, 4.3), (6.8, 4.3)]
    for idx, (title, desc, color) in enumerate(cards_xai):
        l, t = positions[idx]
        add_card(s8, l, t, 5.7, 2.5)

        bar = s8.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(l), Inches(t), Inches(0.12), Inches(2.5))
        bar.fill.solid()
        bar.fill.fore_color.rgb = color
        bar.line.fill.background()

        tb = s8.shapes.add_textbox(Inches(l + 0.3), Inches(t + 0.2), Inches(5.2), Inches(2.1))
        tf = tb.text_frame
        tf.word_wrap = True

        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = C_NAVY

        p = tf.add_paragraph()
        p.text = desc
        p.font.size = Pt(13)
        p.font.color.rgb = C_TEXT_MAIN
        p.space_before = Pt(8)

    add_notes(s8, "Black-box AI is unacceptable in medical diagnostics. Our XAI engine delivers multi-level interpretability: visual ViT attention heatmaps for slides, SHAP attribution values for plasma metabolites, CDSS risk stratification, and automated PDF report compilation.")

    # ==========================================
    # SLIDE 9: Database Architecture & REST API
    # ==========================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_background(s9, C_SLATE_BG)
    add_header(s9, "Backend Architecture & Database Engineering", "Flask REST API & Data Persistence Layer")

    add_card(s9, 0.8, 1.5, 5.7, 5.3)
    tb_l = s9.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.3), Inches(4.9))
    tf_l = tb_l.text_frame
    tf_l.word_wrap = True

    p = tf_l.paragraphs[0]
    p.text = "PostgreSQL / SQLite Database Model"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    db_items = [
        ("ORM Layer: ", "SQLAlchemy ORM with dual database support (SQLite for local dev, PostgreSQL for production deployment)."),
        ("Prediction History Schema: ", "Stores record ID, timestamp, image filename, metabolomics feature vectors, individual model confidence scores, and final diagnostic output."),
        ("Analytics & Filtering: ", "Supports indexed queries for history tracking, temporal filtering, and aggregated diagnostic metrics."),
        ("Database Utilities: ", "Automated initialization (`init_db.py`), environment setup (`setup_db.py`), and schema migrations.")
    ]

    for title, desc in db_items:
        p = tf_l.add_paragraph()
        p.space_before = Pt(8)
        r1 = p.add_run()
        r1.text = "• " + title
        r1.font.bold = True
        r1.font.size = Pt(12)
        r1.font.color.rgb = C_CYAN
        r2 = p.add_run()
        r2.text = desc
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_TEXT_MAIN

    add_card(s9, 6.8, 1.5, 5.7, 5.3)
    tb_r = s9.shapes.add_textbox(Inches(7.0), Inches(1.7), Inches(5.3), Inches(4.9))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True

    p = tf_r.paragraphs[0]
    p.text = "Flask REST API Endpoints"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    endpoints = [
        ("POST /predict", "Executes multimodal TB analysis on multipart image + metabolomics CSV input."),
        ("GET /history", "Retrieves database prediction logs with pagination and status filtering."),
        ("GET /stats", "Calculates aggregated detection counts, positive ratios, and confidence averages."),
        ("GET /health", "Returns API status, database connectivity status, and loaded model flags."),
        ("DELETE /history", "Admin endpoint to clear historical logs securely.")
    ]

    for ep, ep_desc in endpoints:
        p = tf_r.add_paragraph()
        p.space_before = Pt(8)
        r1 = p.add_run()
        r1.text = ep + " - "
        r1.font.bold = True
        r1.font.size = Pt(12)
        r1.font.color.rgb = C_INDIGO
        r2 = p.add_run()
        r2.text = ep_desc
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_TEXT_MAIN

    add_notes(s9, "The backend is engineered with Flask and SQLAlchemy, facilitating seamless switching between SQLite for lightweight testing and PostgreSQL for enterprise clinical deployment. It exposes 5 REST endpoints for real-time prediction, history querying, analytics generation, and system health monitoring.")

    # ==========================================
    # SLIDE 10: React Web UI & User Experience
    # ==========================================
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_background(s10, C_SLATE_BG)
    add_header(s10, "Frontend Application & User Interface", "React + Vite + Modern Web UX")

    ui_features = [
        ("Drag-and-Drop File Upload", "Intuitive drag-and-drop zone with instant file format and image resolution validation.", C_CYAN),
        ("Real-time Connection Status", "Live status indicator pill pinging `/health` to reflect backend API state in real-time.", C_INDIGO),
        ("Interactive Confidence Breakdown", "Visual progress bars displaying image confidence, metabolomics confidence, and combined score.", C_EMERALD),
        ("Integrated History Dashboard", "Searchable, sortable historical table rendering prior diagnoses stored in the database.", C_NAVY)
    ]

    left_pos = 0.8
    for title, desc, color in ui_features:
        add_card(s10, left_pos, 1.5, 2.7, 5.3)

        dec = s10.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left_pos), Inches(1.5), Inches(2.7), Inches(0.12))
        dec.fill.solid()
        dec.fill.fore_color.rgb = color
        dec.line.fill.background()

        tb = s10.shapes.add_textbox(Inches(left_pos + 0.15), Inches(1.8), Inches(2.4), Inches(4.8))
        tf = tb.text_frame
        tf.word_wrap = True

        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = C_NAVY
        p.space_after = Pt(10)

        p = tf.add_paragraph()
        p.text = desc
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_MAIN

        left_pos += 2.95

    add_notes(s10, "To make the system accessible to healthcare practitioners, we built a modern web dashboard using React and Vite. It features interactive drag-and-drop uploads, real-time backend connectivity monitoring, breakdown confidence visualization, and searchable history logs.")

    # ==========================================
    # SLIDE 11: Performance Evaluation & Benchmark Matrix
    # ==========================================
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_background(s11, C_SLATE_BG)
    add_header(s11, "Experimental Results & Performance Comparison", "Quantitative Model Benchmarks")

    rows = 4
    cols = 6
    left = Inches(0.8)
    top = Inches(1.6)
    width = Inches(11.733)
    height = Inches(3.2)

    table_shape = s11.shapes.add_table(rows, cols, left, top, width, height)
    table = table_shape.table

    col_widths = [Inches(3.333), Inches(1.6), Inches(1.6), Inches(1.6), Inches(1.6), Inches(2.0)]
    for idx, w in enumerate(col_widths):
        table.columns[idx].width = w

    headers = ["Model Architecture / Modality", "Accuracy", "ROC-AUC", "Precision", "Recall", "F1-Score"]
    for idx, text in enumerate(headers):
        cell = table.cell(0, idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = text
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = C_WHITE
        p.alignment = PP_ALIGN.CENTER

    data = [
        ["Smear Image Model (ViT + RF)", "84.5%", "0.915", "85.2%", "83.8%", "0.845"],
        ["Plasma Metabolomics (RF Ensemble)", "87.4%", "0.946", "88.1%", "86.7%", "0.874"],
        ["Multimodal Fused Model (Proposed)", "92.8%", "0.972", "93.1%", "92.5%", "0.928"]
    ]

    for row_idx, row_data in enumerate(data, start=1):
        is_fused = row_idx == 3
        bg = C_EMERALD_BG if is_fused else C_WHITE
        for col_idx, cell_value in enumerate(row_data):
            cell = table.cell(row_idx, col_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.text = cell_value
            p.font.size = Pt(12)
            p.font.bold = is_fused
            p.font.color.rgb = C_EMERALD if (is_fused and col_idx > 0) else C_TEXT_MAIN
            p.alignment = PP_ALIGN.CENTER if col_idx > 0 else PP_ALIGN.LEFT

    add_card(s11, 0.8, 5.1, 11.733, 1.7, bg_color=C_WHITE, border_color=C_CYAN)
    tb = s11.shapes.add_textbox(Inches(1.0), Inches(5.2), Inches(11.3), Inches(1.5))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "Key Evaluation Summary"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_CYAN

    takeaways = [
        "The Multimodal Fused model outperforms standalone single modalities across all performance metrics (+8.3% accuracy over image alone).",
        "Achieves an exceptional ROC-AUC of 0.972, demonstrating reliable sensitivity and minimal false alarm rates.",
        "Verified via deterministic evaluation scripts (`evaluate_models.py`) ensuring identical predictions on repeated inference calls."
    ]

    for t_idx, text in enumerate(takeaways):
        p = tf.add_paragraph()
        p.text = "• " + text
        p.font.size = Pt(12)
        p.font.color.rgb = C_TEXT_MAIN
        p.space_before = Pt(4)

    add_notes(s11, "Here is our benchmark comparison matrix. Single image models achieve 84.5% accuracy, metabolomics alone achieves 87.4%, but our combined multimodal fusion achieves 92.8% accuracy and an ROC-AUC of 0.972. This statistically confirms the power of late fusion.")

    # ==========================================
    # SLIDE 12: Clinical Validation & Ethical Considerations
    # ==========================================
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_background(s12, C_SLATE_BG)
    add_header(s12, "Clinical Validation & Ethical Standards", "Deployment Feasibility & Compliance")

    add_card(s12, 0.8, 1.5, 5.7, 5.3)
    tb_l = s12.shapes.add_textbox(Inches(1.0), Inches(1.7), Inches(5.3), Inches(4.9))
    tf_l = tb_l.text_frame
    tf_l.word_wrap = True

    p = tf_l.paragraphs[0]
    p.text = "Clinical Workflow Integration"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    c_points = [
        ("Clinical Decision Support (CDSS): ", "Designed to assist medical professionals, NOT replace professional diagnostic judgment."),
        ("Complementary Screening: ", "Acts as an early triage tool in resource-limited clinics before expensive culture or Xpert tests."),
        ("Determinism & Robustness: ", "Rigorous input validation prevents bad data from producing misleading outputs."),
        ("Graceful Degradation: ", "Operates with single-modality inputs if one data stream is missing in field settings.")
    ]

    for title, desc in c_points:
        p = tf_l.add_paragraph()
        p.space_before = Pt(8)
        r1 = p.add_run()
        r1.text = "• " + title
        r1.font.bold = True
        r1.font.size = Pt(12)
        r1.font.color.rgb = C_CYAN
        r2 = p.add_run()
        r2.text = desc
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_TEXT_MAIN

    add_card(s12, 6.8, 1.5, 5.7, 5.3)
    tb_r = s12.shapes.add_textbox(Inches(7.0), Inches(1.7), Inches(5.3), Inches(4.9))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True

    p = tf_r.paragraphs[0]
    p.text = "Ethics, Data Privacy & Security"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    e_points = [
        ("HIPAA & GDPR Alignment: ", "Strict anonymization of patient identifiers; no Personal Health Information (PHI) stored in raw logs."),
        ("Medical Disclaimer: ", "Explicit system disclaimers displayed on all user interfaces and PDF diagnostic exports."),
        ("Data Security: ", "Environment variable configuration for database connection strings and secret keys."),
        ("Bias Mitigation: ", "Trained across diverse positive/negative ionization spectra and synthetic microscopy slides.")
    ]

    for title, desc in e_points:
        p = tf_r.add_paragraph()
        p.space_before = Pt(8)
        r1 = p.add_run()
        r1.text = "• " + title
        r1.font.bold = True
        r1.font.size = Pt(12)
        r1.font.color.rgb = C_INDIGO
        r2 = p.add_run()
        r2.text = desc
        r2.font.size = Pt(12)
        r2.font.color.rgb = C_TEXT_MAIN

    add_notes(s12, "Clinical deployment requires strict ethical and security considerations. Our platform functions strictly as a Clinical Decision Support System (CDSS) with clear medical disclaimers. It complies with HIPAA and GDPR guidelines by removing PHI and securing API endpoints.")

    # ==========================================
    # SLIDE 13: Future Scope & System Enhancements
    # ==========================================
    s13 = prs.slides.add_slide(blank_layout)
    set_slide_background(s13, C_SLATE_BG)
    add_header(s13, "Future Scope & Technical Roadmap", "Extensions & Scalability")

    f_cards = [
        ("1. Multi-Drug Resistance (MDR-TB)", "Extend metabolomics profiling to identify specific drug resistance markers (Rifampicin & Isoniazid resistance).", C_CYAN),
        ("2. Deep Genomic Data Fusion", "Incorporate Whole Genome Sequencing (WGS) data alongside metabolomics and images into a tri-modal network.", C_INDIGO),
        ("3. Edge Device Optimization", "Quantize PyTorch Vision Transformer models (ONNX / TensorRT) for mobile deployment in remote clinics.", C_EMERALD)
    ]

    left_pos = 0.8
    for title, desc, color in f_cards:
        add_card(s13, left_pos, 1.5, 3.6, 5.3)

        dec = s13.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left_pos), Inches(1.5), Inches(3.6), Inches(0.12))
        dec.fill.solid()
        dec.fill.fore_color.rgb = color
        dec.line.fill.background()

        tb = s13.shapes.add_textbox(Inches(left_pos + 0.2), Inches(1.8), Inches(3.2), Inches(4.8))
        tf = tb.text_frame
        tf.word_wrap = True

        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(15)
        p.font.bold = True
        p.font.color.rgb = C_NAVY
        p.space_after = Pt(12)

        p = tf.add_paragraph()
        p.text = desc
        p.font.size = Pt(13)
        p.font.color.rgb = C_TEXT_MAIN

        left_pos += 4.05

    add_notes(s13, "Looking forward, our technical roadmap focuses on three areas: expanding to predict Multi-Drug Resistant TB (MDR-TB), integrating genomic DNA sequencing for a tri-modal framework, and quantizing ViT models for low-power edge deployment in field clinics.")

    # ==========================================
    # SLIDE 14: Conclusion & Q&A
    # ==========================================
    s14 = prs.slides.add_slide(blank_layout)
    set_slide_background(s14, C_NAVY)

    add_card(s14, 1.5, 1.2, 10.333, 5.1, bg_color=RGBColor(30, 41, 59), border_color=C_CYAN)

    tb = s14.shapes.add_textbox(Inches(1.8), Inches(1.5), Inches(9.733), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = "Thank You!"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.alignment = PP_ALIGN.CENTER

    p = tf.add_paragraph()
    p.text = "AI-Powered Tuberculosis Detection & Clinical Decision Support System"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = C_WHITE
    p.alignment = PP_ALIGN.CENTER
    p.space_before = Pt(8)

    p = tf.add_paragraph()
    p.text = "Summary of Key Project Outcomes:"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = C_EMERALD
    p.alignment = PP_ALIGN.CENTER
    p.space_before = Pt(20)

    summary_bullets = [
        "✓ Fused Multimodal Accuracy of 92.8% (0.972 ROC-AUC) combining Microscopy ViT & Mass-Spec Metabolomics.",
        "✓ Full XAI Explainability: Visual ViT attention maps, metabolite SHAP attributions, and CDSS risk bounds.",
        "✓ Enterprise Architecture: Flask REST API, PostgreSQL database, React Vite UI, and automated PDF reports."
    ]

    for b in summary_bullets:
        p = tf.add_paragraph()
        p.text = b
        p.font.size = Pt(13)
        p.font.color.rgb = RGBColor(226, 232, 240)
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(6)

    p = tf.add_paragraph()
    p.text = "Questions & Discussion"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = C_CYAN
    p.alignment = PP_ALIGN.CENTER
    p.space_before = Pt(24)

    add_notes(s14, "In conclusion, we have presented a fully functional, high-accuracy multimodal TB detection and clinical decision support platform. Thank you for your time and attention. I welcome any questions from the committee.")

    prs.save(output_path)
    print(f"Presentation saved successfully to '{output_path}'")

if __name__ == "__main__":
    create_tb_presentation()
