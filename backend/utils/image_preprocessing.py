"""
Image Preprocessing Module for TB Detection
=============================================
Provides two feature extraction pipelines:
  1. ViT patch-attention (42 features) — primary, for the trained ViT-GBM model
  2. Legacy (GLCM + statistical, 13 features) — backward-compatible fallback

All operations are fully deterministic — no random seeds or noise injected.
"""

import numpy as np
from PIL import Image
import logging
import os
import joblib
from skimage import feature, color, filters
from skimage.transform import resize

logger = logging.getLogger(__name__)

# -- ViT Config (must match inference_config.py and train_clean_model.py) ------
IMG_SIZE = 224
PATCH_SIZE = 16
PATCH_DIM = PATCH_SIZE * PATCH_SIZE * 3  # 768


# =============================================================================
# ViT patch-attention feature extraction (42 features)
# =============================================================================

def _image_to_patches(img_array):
    """Split (224,224,3) image into (196, 768) patches."""
    patches = []
    for row in range(0, IMG_SIZE, PATCH_SIZE):
        for col in range(0, IMG_SIZE, PATCH_SIZE):
            patch = img_array[row:row + PATCH_SIZE, col:col + PATCH_SIZE, :]
            patches.append(patch.reshape(-1))
    return np.stack(patches, axis=0)


def _attention_pool_features(patches):
    """
    Return 42-dim attention-pooled ViT token vector.
    Fully deterministic — no randomness.
    """
    patches_norm = patches.astype(np.float32) / 255.0

    # [CLS] approximation: mean patch
    cls_token = patches_norm.mean(axis=0, keepdims=True)

    # Scaled dot-product attention
    scores = (patches_norm @ cls_token.T).squeeze() / np.sqrt(PATCH_DIM)
    scores -= scores.max()
    attn_weights = np.exp(scores) / (np.exp(scores).sum() + 1e-9)

    attn_repr = (attn_weights[:, None] * patches_norm).sum(axis=0)
    global_mean = patches_norm.mean(axis=0)
    global_std = patches_norm.std(axis=0)

    # Top-10 attended patches
    top_mean = patches_norm[np.argsort(attn_weights)[-10:]].mean(axis=0)

    ch = PATCH_SIZE * PATCH_SIZE

    def channel_stats(arr):
        stats = []
        for c in [arr[:, :ch], arr[:, ch:2 * ch], arr[:, 2 * ch:]]:
            stats += [c.mean(), c.std(), c.max(), c.min()]
        return np.array(stats)

    attn_stats = np.array([
        attn_weights.mean(), attn_weights.std(),
        attn_weights.max(), attn_weights.min(),
        np.percentile(attn_weights, 25), np.percentile(attn_weights, 75),
    ])

    def compress(v):
        c = PATCH_SIZE * PATCH_SIZE
        return np.array([
            v[:c].mean(), v[c:2 * c].mean(), v[2 * c:].mean(),
            v[:c].std(), v[c:2 * c].std(), v[2 * c:].std(),
        ])

    return np.concatenate([
        compress(attn_repr),          # 6
        compress(global_mean),        # 6
        compress(global_std),         # 6
        compress(top_mean),           # 6
        channel_stats(patches_norm),  # 12
        attn_stats,                   # 6
    ])  # total = 42


def extract_vit_features(image):
    """
    Extract ViT patch-attention features from a PIL Image.
    Returns shape (1, 42) — ready for predict_proba().

    Uses LANCZOS resampling for higher-quality, deterministic resizing.
    """
    if image.mode != 'RGB':
        image = image.convert('RGB')
    img = image.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.uint8)

    if arr.shape != (IMG_SIZE, IMG_SIZE, 3):
        raise ValueError(
            f"Unexpected image shape after resize: {arr.shape}. "
            f"Expected ({IMG_SIZE}, {IMG_SIZE}, 3)."
        )

    features = _attention_pool_features(_image_to_patches(arr))
    return features.reshape(1, -1)  # (1, 42)


# =============================================================================
# Legacy feature extraction (13 features) — kept for backward compatibility
# =============================================================================

def extract_image_features(image):
    """Legacy 13-feature extractor (GLCM + stats + edges)."""
    try:
        img_gray = color.rgb2gray(np.array(image))
        img_resized = resize(img_gray, (100, 100))

        features = [
            np.mean(img_resized), np.std(img_resized),
            np.min(img_resized), np.max(img_resized), np.median(img_resized),
        ]

        glcm = feature.graycomatrix(
            (img_resized * 255).astype(np.uint8),
            distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=256, symmetric=True, normed=True,
        )
        for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
            features.append(feature.graycoprops(glcm, prop).mean())

        edges = filters.sobel(img_resized)
        features.extend([np.mean(edges), np.std(edges), float(np.sum(edges > 0.1))])
        return np.array(features)

    except Exception as e:
        logger.error(f"Legacy feature extraction error: {e}")
        raise ValueError("Failed to extract image features")


def preprocess_image(image, target_size=(224, 224)):
    """
    Preprocess a PIL Image into the feature vector expected by the loaded model.

    Priority:
      1. ViT model (42 features) — if image_model.pkl exists in models/
      2. Legacy 13-feature pipeline — fallback
    """
    try:
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Always use ViT features since image_model.pkl is the trained ViT model
        vit_model_path = os.path.normpath(
            os.path.join(os.path.dirname(__file__), '..', 'models', 'image_model.pkl')
        )
        if os.path.exists(vit_model_path):
            try:
                feats = extract_vit_features(image)
                logger.info(f"ViT features extracted: shape {feats.shape}")
                return feats
            except Exception as e:
                logger.warning(f"ViT feature extraction failed ({e}), falling back to legacy")

        # Legacy fallback
        features = extract_image_features(image)
        scaler_path = os.path.join(os.path.dirname(__file__), 'image_scaler.pkl')
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            return scaler.transform([features])
        return np.array([features])

    except Exception as e:
        logger.error(f"preprocess_image error: {e}")
        raise ValueError("Failed to preprocess image")


def validate_image(image):
    """Validate image dimensions are within acceptable range."""
    if image.size[0] < 50 or image.size[1] < 50:
        return False
    if image.size[0] > 10000 or image.size[1] > 10000:
        return False
    return True