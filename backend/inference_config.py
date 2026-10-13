"""
Centralized Inference Configuration for TB Detection
=====================================================
All model paths, preprocessing parameters, thresholds, and
fusion weights in one place. Both training and inference import from here.
"""

import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(
    BASE_DIR,
    "Detecting Mycobacterium tuberculosis Bacilli from TB Smear Images",
)

# Model file paths
IMAGE_MODEL_PKL = os.path.join(MODEL_DIR, "image_model.pkl")
IMAGE_MODEL_H5 = os.path.join(MODEL_DIR, "image_model.h5")
METABOLOMICS_MODEL_PKL = os.path.join(MODEL_DIR, "metabolomics_model.pkl")
METABOLOMICS_SCHEMA_JSON = os.path.join(MODEL_DIR, "metabolomics_schema.json")
IMAGE_MODEL_METADATA = os.path.join(MODEL_DIR, "tb_clean_model_metadata.json")

# ── Random Seed (for full determinism) ────────────────────────────────────────
SEED = 42

# ── Image Preprocessing ──────────────────────────────────────────────────────
IMG_SIZE = 224
PATCH_SIZE = 16
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3  # 768
N_VIT_FEATURES = 42

# ── Prediction Thresholds ─────────────────────────────────────────────────────
# Threshold for binary classification. If P(TB) > threshold → "Tuberculosis Detected"
IMAGE_THRESHOLD = 0.50
METABOLOMICS_THRESHOLD = 0.50
FUSION_THRESHOLD = 0.50

# ── Multimodal Fusion Weights ─────────────────────────────────────────────────
IMAGE_WEIGHT = 0.60
META_WEIGHT = 0.40

# ── Metabolomics Meta Columns (to drop before feature extraction) ─────────────
META_COLS_DROP = {
    "sample_id", "group", "metabolite_id", "metabolite_name",
    "m/z", "mz", "retention_time_min", "peak_area",
    "adduct", "ionization_mode", "label",
}

# ── Training Augmentation Params ──────────────────────────────────────────────
AUG_ROTATION_RANGE = 15        # degrees (±)
AUG_BRIGHTNESS_RANGE = 0.20   # ± factor
AUG_CONTRAST_RANGE = 0.20     # ± factor
AUG_HORIZONTAL_FLIP = True    # sputum smears have no orientation preference
AUG_VERTICAL_FLIP = False     # keep conservative for medical images
AUG_NOISE_STD = 5.0           # Gaussian noise std (pixel values 0–255)

# ── Multi-Antibiotic Inference Configuration ──────────────────────────────────
ANTIBIOTIC_PROVISIONAL_THRESHOLD = 0.50
ANTIBIOTIC_THRESHOLD_TYPE = "Provisional Research Threshold (Not Clinically Validated)"
ANTIBIOTIC_RESEARCH_DISCLAIMER = (
    "PROVISIONAL RESEARCH PROTOTYPE: For investigational and educational use only. "
    "Not clinically validated for medical diagnosis or treatment decisions. "
    "All predictions reflect independent research model outputs."
)

