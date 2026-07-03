"""
Vision Transformer (ViT) Training Script for TB Detection
==========================================================
Implements a lightweight ViT-inspired pipeline:
  1. Divide each image into NxN patches (like ViT's patch embedding)
  2. Compute per-patch feature vectors (colour stats + texture)
  3. Apply a simplified self-attention-style aggregation across patches
  4. Train a Gradient-Boosted classifier on the aggregated token features

This runs on pure Python + scikit-learn (no PyTorch / TensorFlow required).
Labels are derived from the paired XML annotation files:
  - XML contains <object><label>TBbacillus</label>...</object>  → TB Positive (1)
  - XML has no <object> elements                                → TB Negative (0)
"""

import os
import sys
import json
import time
import logging
import xml.etree.ElementTree as ET

import numpy as np
import joblib
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score
)
from sklearn.pipeline import Pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
DATASET_DIR  = os.path.join(os.path.dirname(__file__), "tuberculosis-phonecamera")
MODEL_DIR    = os.path.join(os.path.dirname(__file__), "models")
UTILS_DIR    = os.path.join(os.path.dirname(__file__), "utils")

IMG_SIZE     = 224          # resize target (pixels)
PATCH_SIZE   = 16           # ViT-style patch size  → (224/16)^2 = 196 patches
NUM_PATCHES  = (IMG_SIZE // PATCH_SIZE) ** 2   # 196
PATCH_DIM    = PATCH_SIZE * PATCH_SIZE * 3     # raw RGB values per patch

RANDOM_STATE = 42
TEST_SIZE    = 0.2


# ── Helper: parse XML → label ─────────────────────────────────────────────────
def xml_to_label(xml_path: str) -> int:
    """Return 1 (TB positive) if the XML contains at least one <object>, else 0."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        objects = root.findall("object")
        return 1 if len(objects) > 0 else 0
    except Exception:
        return -1   # unreadable → skip


# ── ViT patch embedding ────────────────────────────────────────────────────────
def image_to_patches(img_array: np.ndarray) -> np.ndarray:
    """
    Split image into (PATCH_SIZE × PATCH_SIZE) patches.
    Returns shape: (NUM_PATCHES, PATCH_DIM)
    """
    H, W, C = img_array.shape
    patches = []
    for row in range(0, H, PATCH_SIZE):
        for col in range(0, W, PATCH_SIZE):
            patch = img_array[row:row+PATCH_SIZE, col:col+PATCH_SIZE, :]  # (P, P, 3)
            patches.append(patch.reshape(-1))          # flatten → (PATCH_DIM,)
    return np.stack(patches, axis=0)                   # (NUM_PATCHES, PATCH_DIM)


# ── Simplified self-attention feature extraction ──────────────────────────────
def attention_pool_features(patches: np.ndarray) -> np.ndarray:
    """
    Lightweight ViT-inspired aggregation:
      • Compute dot-product attention weights between a learnable [CLS] token
        (approximated as the mean patch) and all patches.
      • Return: attention-weighted mean + plain stats (mean, std, max, min).
    Returns a flat feature vector.
    """
    # Normalise patch values to [0,1]
    patches_norm = patches.astype(np.float32) / 255.0

    # [CLS] token approximation: mean of all patches
    cls_token = patches_norm.mean(axis=0, keepdims=True)   # (1, PATCH_DIM)

    # Scaled dot-product attention scores
    scores = (patches_norm @ cls_token.T).squeeze()        # (NUM_PATCHES,)
    scores = scores / np.sqrt(PATCH_DIM)
    # Softmax
    scores = scores - scores.max()
    attn_weights = np.exp(scores) / (np.exp(scores).sum() + 1e-9)  # (NUM_PATCHES,)

    # Attention-weighted patch features (weighted average of patches)
    attn_repr = (attn_weights[:, None] * patches_norm).sum(axis=0)   # (PATCH_DIM,)

    # Global statistics (ViT-style CLS token + global pool)
    global_mean = patches_norm.mean(axis=0)
    global_std  = patches_norm.std(axis=0)
    global_max  = patches_norm.max(axis=0)
    global_min  = patches_norm.min(axis=0)

    # Per-channel stats compressed (reduce PATCH_DIM → 3 channels × 4 stats = 12)
    ch = PATCH_SIZE * PATCH_SIZE   # pixels per channel per patch
    def channel_stats(arr):
        r = arr[:, :ch];  g = arr[:, ch:2*ch];  b = arr[:, 2*ch:]
        stats = []
        for c in [r, g, b]:
            stats += [c.mean(), c.std(), c.max(), c.min()]
        return np.array(stats)

    patch_ch_stats = channel_stats(patches_norm)   # (12,)

    # Attention weight distribution stats
    attn_stats = np.array([
        attn_weights.mean(), attn_weights.std(),
        attn_weights.max(),  attn_weights.min(),
        np.percentile(attn_weights, 25), np.percentile(attn_weights, 75)
    ])

    # Top-K attended patches (K=10) compact representation
    top_k = 10
    top_idx = np.argsort(attn_weights)[-top_k:]
    top_patches = patches_norm[top_idx]        # (K, PATCH_DIM)
    top_mean = top_patches.mean(axis=0)        # (PATCH_DIM,)

    # Reduce patch vectors via PCA-free compression (mean of RGB triplets)
    def compress_patch_vec(v):
        c = PATCH_SIZE * PATCH_SIZE
        r_m = v[:c].mean(); g_m = v[c:2*c].mean(); b_m = v[2*c:].mean()
        r_s = v[:c].std();  g_s = v[c:2*c].std();  b_s = v[2*c:].std()
        return np.array([r_m, g_m, b_m, r_s, g_s, b_s])

    attn_repr_compressed = compress_patch_vec(attn_repr)   # (6,)
    global_mean_compressed = compress_patch_vec(global_mean)  # (6,)
    global_std_compressed  = compress_patch_vec(global_std)   # (6,)
    top_mean_compressed    = compress_patch_vec(top_mean)     # (6,)

    # Concatenate all features
    feature_vec = np.concatenate([
        attn_repr_compressed,        # 6  – attention-weighted repr
        global_mean_compressed,      # 6  – global mean pooling
        global_std_compressed,       # 6  – global std
        top_mean_compressed,         # 6  – top-K attended patches mean
        patch_ch_stats,              # 12 – per-channel statistics
        attn_stats,                  # 6  – attention distribution
    ])  # total = 42 features

    return feature_vec


# ── Image → Feature vector ────────────────────────────────────────────────────
def extract_vit_features(img_path: str) -> np.ndarray | None:
    """Load image and compute ViT-inspired feature vector."""
    try:
        img = Image.open(img_path).convert("RGB").resize(
            (IMG_SIZE, IMG_SIZE), Image.BILINEAR
        )
        img_array = np.array(img, dtype=np.uint8)       # (224, 224, 3)
        patches   = image_to_patches(img_array)          # (196, 768)
        features  = attention_pool_features(patches)     # (42,)
        return features
    except Exception as e:
        logger.warning(f"Failed to process {img_path}: {e}")
        return None


# ── Dataset loading ───────────────────────────────────────────────────────────
def load_dataset():
    """Load all images and labels from the tuberculosis-phonecamera folder."""
    jpg_files = sorted([
        f for f in os.listdir(DATASET_DIR)
        if f.lower().endswith(".jpg")
    ])

    logger.info(f"Found {len(jpg_files)} JPG images in dataset.")

    X, y, skipped = [], [], 0

    for i, jpg_name in enumerate(jpg_files):
        xml_name = os.path.splitext(jpg_name)[0] + ".xml"
        jpg_path = os.path.join(DATASET_DIR, jpg_name)
        xml_path = os.path.join(DATASET_DIR, xml_name)

        if not os.path.exists(xml_path):
            skipped += 1
            continue

        label = xml_to_label(xml_path)
        if label == -1:
            skipped += 1
            continue

        features = extract_vit_features(jpg_path)
        if features is None:
            skipped += 1
            continue

        X.append(features)
        y.append(label)

        if (i + 1) % 100 == 0:
            logger.info(f"  Processed {i+1}/{len(jpg_files)} images "
                        f"(positive={sum(y)}, negative={len(y)-sum(y)})")

    logger.info(f"Dataset loaded: {len(X)} samples ({skipped} skipped)")
    logger.info(f"  TB Positive: {sum(y)}   TB Negative: {len(y)-sum(y)}")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ── Model definition ──────────────────────────────────────────────────────────
def build_vit_classifier():
    """
    Build a ViT-backed classifier pipeline:
      StandardScaler → GradientBoostingClassifier
    GBC is used as the 'Transformer head' — it learns interactions between
    the attention-derived patch tokens.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
        ))
    ])


# ── Training & evaluation ─────────────────────────────────────────────────────
def train_vit_model():
    start_total = time.time()
    logger.info("=" * 60)
    logger.info("  ViT-Inspired TB Detection Model — Training")
    logger.info("=" * 60)
    logger.info(f"  Patch size : {PATCH_SIZE}×{PATCH_SIZE} px")
    logger.info(f"  Num patches: {NUM_PATCHES}  (from {IMG_SIZE}×{IMG_SIZE} images)")
    logger.info(f"  Feature dim: 42 (attention-pooled ViT tokens)")
    logger.info("")

    # ── 1. Load dataset ──────────────────────────────────────────────────────
    logger.info("Step 1/4 — Loading dataset...")
    X, y = load_dataset()
    logger.info(f"Feature matrix shape: {X.shape}")
    logger.info("")

    if len(X) == 0:
        logger.error("No samples loaded. Check dataset path.")
        return None

    # ── 2. Train/test split ──────────────────────────────────────────────────
    logger.info("Step 2/4 — Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    logger.info(f"  Train: {len(X_train)}  |  Test: {len(X_test)}")
    logger.info(f"  Train positive: {y_train.sum()}  negative: {(y_train==0).sum()}")
    logger.info(f"  Test  positive: {y_test.sum()}   negative: {(y_test==0).sum()}")
    logger.info("")

    # ── 3. Train model ───────────────────────────────────────────────────────
    logger.info("Step 3/4 — Training ViT-inspired classifier...")
    model = build_vit_classifier()
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    logger.info(f"  Training completed in {train_time:.1f}s")
    logger.info("")

    # ── 4. Evaluation ────────────────────────────────────────────────────────
    logger.info("Step 4/4 — Evaluating model...")

    y_pred       = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    acc       = accuracy_score(y_test, y_pred)
    auc       = roc_auc_score(y_test, y_pred_proba)
    f1        = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)
    cm        = confusion_matrix(y_test, y_pred)

    logger.info("")
    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║         ViT MODEL — RESULTS              ║")
    logger.info("╠══════════════════════════════════════════╣")
    logger.info(f"║  Test Accuracy  : {acc*100:6.2f}%                ║")
    logger.info(f"║  ROC-AUC Score  : {auc:6.4f}                  ║")
    logger.info(f"║  F1 Score       : {f1:6.4f}                  ║")
    logger.info(f"║  Precision      : {precision:6.4f}                  ║")
    logger.info(f"║  Recall         : {recall:6.4f}                  ║")
    logger.info("╠══════════════════════════════════════════╣")
    logger.info(f"║  Confusion Matrix:                       ║")
    logger.info(f"║    TN={cm[0,0]:4d}  FP={cm[0,1]:4d}                    ║")
    logger.info(f"║    FN={cm[1,0]:4d}  TP={cm[1,1]:4d}                    ║")
    logger.info("╚══════════════════════════════════════════╝")
    logger.info("")
    logger.info("Classification Report:")
    logger.info("\n" + classification_report(
        y_test, y_pred,
        target_names=["TB Negative", "TB Positive"]
    ))

    # Cross-validation accuracy
    logger.info("5-Fold Cross-Validation (on full dataset)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    logger.info(f"  CV Accuracy: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")
    logger.info(f"  Per-fold   : {[f'{s*100:.2f}%' for s in cv_scores]}")
    logger.info("")

    # ── 5. Save model ────────────────────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(UTILS_DIR, exist_ok=True)

    model_path = os.path.join(MODEL_DIR, "vit_image_model.pkl")
    joblib.dump(model, model_path)
    logger.info(f"Model saved → {model_path}")

    # Save metadata
    meta = {
        "model_type": "ViT-Inspired (Patch Attention + GradientBoosting)",
        "patch_size": PATCH_SIZE,
        "img_size": IMG_SIZE,
        "num_patches": NUM_PATCHES,
        "feature_dim": X.shape[1],
        "total_samples": len(X),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "test_accuracy": round(float(acc), 4),
        "roc_auc": round(float(auc), 4),
        "f1_score": round(float(f1), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std_accuracy": round(float(cv_scores.std()), 4),
        "training_time_sec": round(train_time, 2),
    }
    meta_path = os.path.join(MODEL_DIR, "vit_model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Metadata saved → {meta_path}")

    total_time = time.time() - start_total
    logger.info(f"\nTotal elapsed time: {total_time:.1f}s")
    logger.info("")
    logger.info(f"✅  ViT Model Test Accuracy: {acc*100:.2f}%")
    logger.info(f"✅  ViT Model ROC-AUC:       {auc:.4f}")

    return model, meta


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = train_vit_model()
    if result:
        model, meta = result
        print("\n" + "="*50)
        print("  FINAL ACCURACY SUMMARY")
        print("="*50)
        print(f"  Test Accuracy       : {meta['test_accuracy']*100:.2f}%")
        print(f"  ROC-AUC Score       : {meta['roc_auc']:.4f}")
        print(f"  F1 Score            : {meta['f1_score']:.4f}")
        print(f"  CV Accuracy (5-fold): {meta['cv_mean_accuracy']*100:.2f}% ± {meta['cv_std_accuracy']*100:.2f}%")
        print("="*50)
