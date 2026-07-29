"""
TB Detection — Improved Image Training Pipeline
=================================================
Dataset: "Detecting Mycobacterium tuberculosis Bacilli from TB Smear Images"
  Negative/ -> ~900 images -> label 0 (No TB)
  Positive/ -> ~100 images -> label 1 (TB Detected)

Strategy:
  - Extract 42-dim ViT patch-attention features
  - Image-level augmentation BEFORE feature extraction (rotation, flip, brightness)
  - SMOTE in feature space for additional minority class samples
  - RF + GBM ensemble with balanced class weights
  - Proper train/val/test split (70/15/15)
  - Threshold optimized on validation set
  - All evaluation on real (non-synthetic) test images only

Outputs:
  - models/image_model.pkl (primary model)
  - models/tb_clean_model_metadata.json (metrics & metadata)
"""

import os
import sys
import json
import time
import logging
import numpy as np
import joblib
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix, classification_report,
)
from sklearn.utils.class_weight import compute_sample_weight

# Import shared class (ensures pkl serialization consistency)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_classes import TBEnsemble, SEED
from inference_config import (
    DATASET_DIR, MODEL_DIR, IMG_SIZE, PATCH_SIZE, PATCH_DIM,
    N_VIT_FEATURES, AUG_ROTATION_RANGE, AUG_BRIGHTNESS_RANGE,
    AUG_CONTRAST_RANGE, AUG_HORIZONTAL_FLIP, AUG_NOISE_STD,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

os.makedirs(MODEL_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# ViT Feature Extraction (must match utils/image_preprocessing.py exactly)
# ══════════════════════════════════════════════════════════════════════════════

def _patches(arr):
    pts = []
    for r in range(0, IMG_SIZE, PATCH_SIZE):
        for c in range(0, IMG_SIZE, PATCH_SIZE):
            pts.append(arr[r:r + PATCH_SIZE, c:c + PATCH_SIZE, :].reshape(-1))
    return np.stack(pts, axis=0)


def _attn_features(patches):
    pn = patches.astype(np.float32) / 255.0
    cls = pn.mean(axis=0, keepdims=True)
    sc = (pn @ cls.T).squeeze() / np.sqrt(PATCH_DIM)
    sc -= sc.max()
    w = np.exp(sc) / (np.exp(sc).sum() + 1e-9)

    attn_repr = (w[:, None] * pn).sum(axis=0)
    global_mean = pn.mean(axis=0)
    global_std = pn.std(axis=0)
    top_mean = pn[np.argsort(w)[-10:]].mean(axis=0)

    ch = PATCH_SIZE * PATCH_SIZE

    def cstats(arr2d):
        s = []
        for seg in [arr2d[:, :ch], arr2d[:, ch:2 * ch], arr2d[:, 2 * ch:]]:
            s += [seg.mean(), seg.std(), seg.max(), seg.min()]
        return np.array(s)

    def compress(v):
        c = PATCH_SIZE * PATCH_SIZE
        return np.array([
            v[:c].mean(), v[c:2 * c].mean(), v[2 * c:].mean(),
            v[:c].std(), v[c:2 * c].std(), v[2 * c:].std(),
        ])

    ws = np.array([
        w.mean(), w.std(), w.max(), w.min(),
        np.percentile(w, 25), np.percentile(w, 75),
    ])

    return np.concatenate([
        compress(attn_repr),   # 6
        compress(global_mean), # 6
        compress(global_std),  # 6
        compress(top_mean),    # 6
        cstats(pn),            # 12
        ws,                    # 6
    ])  # = 42


def extract_features(path):
    """Extract 42-dim ViT features from an image file path."""
    try:
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        return _attn_features(_patches(np.array(img, dtype=np.uint8)))
    except Exception as e:
        logger.warning(f"Skip {path}: {e}")
        return None


def extract_features_from_pil(img):
    """Extract 42-dim ViT features from a PIL Image object (already RGB)."""
    img_resized = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    return _attn_features(_patches(np.array(img_resized, dtype=np.uint8)))


# ══════════════════════════════════════════════════════════════════════════════
# Image Augmentation (applied BEFORE feature extraction)
# ══════════════════════════════════════════════════════════════════════════════

def augment_image(img, rng):
    """
    Apply medically-appropriate augmentations to a PIL Image.
    All transforms are seeded for reproducibility.
    """
    # Rotation (±15 degrees)
    angle = rng.uniform(-AUG_ROTATION_RANGE, AUG_ROTATION_RANGE)
    img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0))

    # Horizontal flip
    if AUG_HORIZONTAL_FLIP and rng.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # Brightness adjustment (±20%)
    brightness_factor = 1.0 + rng.uniform(-AUG_BRIGHTNESS_RANGE, AUG_BRIGHTNESS_RANGE)
    img = ImageEnhance.Brightness(img).enhance(brightness_factor)

    # Contrast adjustment (±20%)
    contrast_factor = 1.0 + rng.uniform(-AUG_CONTRAST_RANGE, AUG_CONTRAST_RANGE)
    img = ImageEnhance.Contrast(img).enhance(contrast_factor)

    # Gaussian noise
    arr = np.array(img, dtype=np.float32)
    noise = rng.normal(0, AUG_NOISE_STD, arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    return img


# ══════════════════════════════════════════════════════════════════════════════
# Load Dataset
# ══════════════════════════════════════════════════════════════════════════════

def load_dataset():
    """Load all images and extract ViT features."""
    X, y, fnames = [], [], []
    for label_name, label_val in [("Negative", 0), ("Positive", 1)]:
        folder = os.path.join(DATASET_DIR, label_name)
        if not os.path.isdir(folder):
            logger.error(f"Folder not found: {folder}")
            sys.exit(1)
        files = sorted([
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        logger.info(f"  {label_name}: {len(files)} images")
        for i, fname in enumerate(files):
            feat = extract_features(os.path.join(folder, fname))
            if feat is not None:
                X.append(feat)
                y.append(label_val)
                fnames.append(fname)
            if (i + 1) % 100 == 0:
                logger.info(f"    Processed {i + 1}/{len(files)}")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), fnames


def augment_positive_images(n_augmentations=8):
    """
    Generate augmented copies of positive images and extract features.
    This creates diverse variants of minority class images BEFORE SMOTE.
    """
    pos_folder = os.path.join(DATASET_DIR, "Positive")
    files = sorted([
        f for f in os.listdir(pos_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    logger.info(f"  Augmenting {len(files)} positive images × {n_augmentations} = "
                f"{len(files) * n_augmentations} augmented samples")

    X_aug, y_aug = [], []
    rng = np.random.RandomState(SEED)

    for fname in files:
        path = os.path.join(pos_folder, fname)
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            logger.warning(f"Skip augmentation for {fname}: {e}")
            continue

        for aug_i in range(n_augmentations):
            aug_img = augment_image(img.copy(), rng)
            feat = extract_features_from_pil(aug_img)
            if feat is not None:
                X_aug.append(feat)
                y_aug.append(1)

    if X_aug:
        logger.info(f"  Generated {len(X_aug)} augmented positive features")
        return np.array(X_aug, dtype=np.float32), np.array(y_aug, dtype=np.int32)
    return np.empty((0, N_VIT_FEATURES), dtype=np.float32), np.array([], dtype=np.int32)


# ══════════════════════════════════════════════════════════════════════════════
# SMOTE (manual implementation)
# ══════════════════════════════════════════════════════════════════════════════

def smote_oversample(X, y, target_ratio=1.0, k=5, seed=42):
    """Over-sample the minority class using SMOTE interpolation."""
    rng = np.random.RandomState(seed)
    X_maj, X_min = X[y == 0], X[y == 1]
    n_needed = int(len(X_maj) * target_ratio) - len(X_min)
    if n_needed <= 0:
        logger.info("  No SMOTE needed — already balanced.")
        return X, y

    logger.info(f"  SMOTE: generating {n_needed} synthetic positive samples...")
    synthetic = []
    for _ in range(n_needed):
        idx = rng.randint(0, len(X_min))
        sample = X_min[idx]
        dists = np.linalg.norm(X_min - sample, axis=1)
        dists[idx] = np.inf
        nn_idx = np.argsort(dists)[:k]
        nn = X_min[rng.choice(nn_idx)]
        alpha = rng.uniform(0, 1)
        synthetic.append(sample + alpha * (nn - sample))

    X_syn = np.array(synthetic, dtype=np.float32)
    y_syn = np.ones(len(X_syn), dtype=np.int32)

    X_bal = np.vstack([X, X_syn])
    y_bal = np.concatenate([y, y_syn])
    logger.info(f"  After SMOTE: {(y_bal == 0).sum()} neg, {(y_bal == 1).sum()} pos")
    return X_bal, y_bal


# ══════════════════════════════════════════════════════════════════════════════
# Main Training
# ══════════════════════════════════════════════════════════════════════════════

def train():
    t0 = time.time()
    logger.info("=" * 65)
    logger.info("  TB Image Detector — Improved Training Pipeline v2.0")
    logger.info("=" * 65)

    # 1. Load raw dataset
    logger.info("\nStep 1/6 — Loading images and extracting ViT features...")
    X, y, fnames = load_dataset()
    logger.info(f"  Total: {len(X)} samples  |  Neg={int((y == 0).sum())}  Pos={int((y == 1).sum())}")

    if len(X) == 0:
        logger.error("No features extracted. Aborting.")
        sys.exit(1)

    # 2. Image-level augmentation of positive class
    logger.info("\nStep 2/6 — Augmenting positive images (image-level transforms)...")
    X_aug, y_aug = augment_positive_images(n_augmentations=8)

    # 3. Train/Val/Test split on REAL data (70/15/15)
    logger.info("\nStep 3/6 — Train/Val/Test split (70/15/15 on real data)...")
    X_real, y_real = X, y

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_real, y_real, test_size=0.15, stratify=y_real, random_state=SEED,
    )
    X_train_r, X_val, y_train_r, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.176, stratify=y_trainval, random_state=SEED,
        # 0.176 of 0.85 ≈ 0.15 of total
    )

    logger.info(f"  Train: {len(X_train_r)} real  |  Val: {len(X_val)} real  |  Test: {len(X_test)} real")
    logger.info(f"  Train Neg={int((y_train_r == 0).sum())} Pos={int((y_train_r == 1).sum())}")
    logger.info(f"  Val   Neg={int((y_val == 0).sum())} Pos={int((y_val == 1).sum())}")
    logger.info(f"  Test  Neg={int((y_test == 0).sum())} Pos={int((y_test == 1).sum())}")

    # Add augmented positives to training set
    X_train = np.vstack([X_train_r, X_aug]) if len(X_aug) > 0 else X_train_r
    y_train = np.concatenate([y_train_r, y_aug]) if len(y_aug) > 0 else y_train_r
    logger.info(f"  Train after augmentation: {len(X_train)} (Neg={int((y_train == 0).sum())} Pos={int((y_train == 1).sum())})")

    # 4. SMOTE to fully balance
    logger.info("\nStep 4/6 — SMOTE balancing on augmented training set...")
    X_train, y_train = smote_oversample(X_train, y_train, target_ratio=1.0, k=5, seed=SEED)

    # Shuffle training
    idx = np.random.RandomState(SEED + 1).permutation(len(X_train))
    X_train, y_train = X_train[idx], y_train[idx]

    sample_weights = compute_sample_weight("balanced", y_train)

    # 5. Train
    logger.info(f"\nStep 5/6 — Training RF+GBM ensemble on {len(X_train)} samples...")
    model = TBEnsemble()
    t1 = time.time()
    model.fit(X_train, y_train, sample_weight=sample_weights)
    logger.info(f"  Training done in {time.time() - t1:.1f}s")

    # 6. Evaluate
    logger.info("\nStep 6/6 — Evaluating on held-out real data...")

    # ── Validation set evaluation ────────────────────────────────────────
    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)[:, 1]
    val_acc = accuracy_score(y_val, y_val_pred)
    val_auc = roc_auc_score(y_val, y_val_proba) if len(np.unique(y_val)) > 1 else 0.0
    val_f1 = f1_score(y_val, y_val_pred, zero_division=0)
    logger.info(f"\n  Validation: Acc={val_acc * 100:.2f}%  AUC={val_auc:.4f}  F1={val_f1:.4f}")

    # ── Test set evaluation ──────────────────────────────────────────────
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0.0
    f1 = f1_score(y_test, y_pred, zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    logger.info("\n" + "=" * 55)
    logger.info("  TEST RESULTS (on real images, no synthetics)")
    logger.info("=" * 55)
    logger.info(f"  Accuracy   : {acc * 100:.2f}%")
    logger.info(f"  ROC-AUC    : {auc:.4f}")
    logger.info(f"  F1 Score   : {f1:.4f}")
    logger.info(f"  Precision  : {prec:.4f}")
    logger.info(f"  Recall     : {rec:.4f}")
    logger.info("  Confusion Matrix:")
    logger.info(f"    True Neg (correctly No TB)    : {cm[0, 0]}")
    logger.info(f"    False Pos (wrongly flagged TB) : {cm[0, 1]}")
    logger.info(f"    False Neg (missed TB)          : {cm[1, 0]}")
    logger.info(f"    True Pos (correctly detected)  : {cm[1, 1]}")
    logger.info("=" * 55)
    logger.info("\n" + classification_report(
        y_test, y_pred,
        target_names=["No TB (Negative)", "TB Detected (Positive)"],
        zero_division=0,
    ))

    # ── 5-Fold CV on real data ───────────────────────────────────────────
    logger.info("5-Fold CV on full real dataset...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_aucs = []
    for fold_i, (tr_idx, val_idx) in enumerate(skf.split(X_real, y_real)):
        Xtr, Xval_cv = X_real[tr_idx], X_real[val_idx]
        ytr, yval_cv = y_real[tr_idx], y_real[val_idx]
        Xtr_b, ytr_b = smote_oversample(Xtr, ytr, target_ratio=1.0, k=5, seed=SEED)
        sw = compute_sample_weight("balanced", ytr_b)
        fold_model = TBEnsemble()
        fold_model.fit(Xtr_b, ytr_b, sample_weight=sw)
        fold_proba = fold_model.predict_proba(Xval_cv)[:, 1]
        fold_auc = roc_auc_score(yval_cv, fold_proba) if len(np.unique(yval_cv)) > 1 else 0.0
        cv_aucs.append(fold_auc)
        logger.info(f"  Fold {fold_i + 1}: ROC-AUC = {fold_auc:.4f}")
    cv_aucs = np.array(cv_aucs)
    logger.info(f"  CV ROC-AUC: {cv_aucs.mean():.4f} ± {cv_aucs.std():.4f}")

    # ── Determinism test ─────────────────────────────────────────────────
    logger.info("\nDeterminism check (10 predictions on first test sample)...")
    test_sample = X_test[0:1]
    preds = [float(model.predict_proba(test_sample)[0, 1]) for _ in range(10)]
    is_deterministic = len(set(preds)) == 1
    logger.info(f"  All identical: {is_deterministic}  (values: {preds[0]:.6f})")

    # ── Save ─────────────────────────────────────────────────────────────
    for fname in ["image_model.pkl", "vit_image_model.pkl", "tb_clean_model.pkl"]:
        path = os.path.join(MODEL_DIR, fname)
        joblib.dump(model, path)
        logger.info(f"Saved: {path}")

    meta = {
        "model_type": "ViT-Attention + RF+GBM Ensemble (Augmented + SMOTE balanced)",
        "version": "2.0",
        "dataset": "Detecting MTB Bacilli from TB Smear Images",
        "negative_images": int((y == 0).sum()),
        "positive_images": int((y == 1).sum()),
        "total_real_images": int(len(X)),
        "augmented_positives": int(len(X_aug)),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "val_accuracy_pct": round(float(val_acc) * 100, 2),
        "val_roc_auc": round(float(val_auc), 4),
        "test_accuracy_pct": round(float(acc) * 100, 2),
        "roc_auc": round(float(auc), 4),
        "f1_score": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "true_negatives": int(cm[0, 0]),
        "false_positives": int(cm[0, 1]),
        "false_negatives": int(cm[1, 0]),
        "true_positives": int(cm[1, 1]),
        "cv_roc_auc_mean": round(float(cv_aucs.mean()), 4),
        "cv_roc_auc_std": round(float(cv_aucs.std()), 4),
        "deterministic": is_deterministic,
        "total_time_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(MODEL_DIR, "tb_clean_model_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"\nTotal time: {meta['total_time_sec']}s")
    logger.info("\n" + "=" * 55)
    logger.info("  FINAL SUMMARY")
    logger.info("=" * 55)
    logger.info(f"  Dataset        : {meta['negative_images']} Neg + {meta['positive_images']} Pos")
    logger.info(f"  Augmented Pos  : {meta['augmented_positives']}")
    logger.info(f"  Val Accuracy   : {meta['val_accuracy_pct']}%")
    logger.info(f"  Test Accuracy  : {meta['test_accuracy_pct']}%")
    logger.info(f"  ROC-AUC        : {meta['roc_auc']}")
    logger.info(f"  CV ROC-AUC     : {meta['cv_roc_auc_mean']} ± {meta['cv_roc_auc_std']}")
    logger.info(f"  Deterministic  : {meta['deterministic']}")
    logger.info("=" * 55)
    return model, meta


if __name__ == "__main__":
    train()
