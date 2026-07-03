"""
ViT-Inspired TB Detection — Balanced Dataset Training
======================================================
Uses the new properly labelled dataset:
  backend/Detecting Mycobacterium tuberculosis Bacilli from TB Smear Images/
    Positive/   ← 100 images (TB confirmed)
    Negative/   ← 900 images (No TB)

Combined with the old phone-camera dataset (1265 images) for maximum coverage.
"""

import os, sys, json, time, logging
import numpy as np
import joblib
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score
)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(__file__)
NEW_DATASET   = os.path.join(BASE_DIR, "Detecting Mycobacterium tuberculosis Bacilli from TB Smear Images")
OLD_DATASET   = os.path.join(BASE_DIR, "tuberculosis-phonecamera")
MODEL_DIR     = os.path.join(BASE_DIR, "models")
UTILS_DIR     = os.path.join(BASE_DIR, "utils")

# ── ViT Config ────────────────────────────────────────────────────────────────
IMG_SIZE   = 224
PATCH_SIZE = 16
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2   # 196
PATCH_DIM   = PATCH_SIZE * PATCH_SIZE * 3
RANDOM_STATE = 42
TEST_SIZE    = 0.2


# ── Patch embedding ───────────────────────────────────────────────────────────
def image_to_patches(img_array):
    patches = []
    for row in range(0, IMG_SIZE, PATCH_SIZE):
        for col in range(0, IMG_SIZE, PATCH_SIZE):
            patch = img_array[row:row+PATCH_SIZE, col:col+PATCH_SIZE, :]
            patches.append(patch.reshape(-1))
    return np.stack(patches, axis=0)


# ── Self-attention feature extraction ─────────────────────────────────────────
def attention_pool_features(patches):
    patches_norm = patches.astype(np.float32) / 255.0
    cls_token = patches_norm.mean(axis=0, keepdims=True)
    scores = (patches_norm @ cls_token.T).squeeze() / np.sqrt(PATCH_DIM)
    scores -= scores.max()
    attn_weights = np.exp(scores) / (np.exp(scores).sum() + 1e-9)

    attn_repr = (attn_weights[:, None] * patches_norm).sum(axis=0)
    global_mean = patches_norm.mean(axis=0)
    global_std  = patches_norm.std(axis=0)

    ch = PATCH_SIZE * PATCH_SIZE
    def channel_stats(arr):
        stats = []
        for c in [arr[:, :ch], arr[:, ch:2*ch], arr[:, 2*ch:]]:
            stats += [c.mean(), c.std(), c.max(), c.min()]
        return np.array(stats)

    top_k = 10
    top_idx = np.argsort(attn_weights)[-top_k:]
    top_mean = patches_norm[top_idx].mean(axis=0)

    def compress(v):
        c = PATCH_SIZE * PATCH_SIZE
        return np.array([v[:c].mean(), v[c:2*c].mean(), v[2*c:].mean(),
                         v[:c].std(), v[c:2*c].std(), v[2*c:].std()])

    attn_stats = np.array([
        attn_weights.mean(), attn_weights.std(),
        attn_weights.max(), attn_weights.min(),
        np.percentile(attn_weights, 25), np.percentile(attn_weights, 75)
    ])

    return np.concatenate([
        compress(attn_repr),
        compress(global_mean),
        compress(global_std),
        compress(top_mean),
        channel_stats(patches_norm),
        attn_stats,
    ])  # 42 features


def extract_features(img_path):
    try:
        img = Image.open(img_path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = np.array(img, dtype=np.uint8)
        return attention_pool_features(image_to_patches(arr))
    except Exception as e:
        logger.warning(f"Skipped {img_path}: {e}")
        return None


# ── Load NEW balanced dataset (Positive/Negative folders) ────────────────────
def load_new_dataset():
    X, y = [], []
    for label_name, label_val in [("Positive", 1), ("Negative", 0)]:
        folder = os.path.join(NEW_DATASET, label_name)
        if not os.path.isdir(folder):
            logger.warning(f"Folder not found: {folder}")
            continue
        files = [f for f in os.listdir(folder) if f.lower().endswith(".jpg")]
        logger.info(f"  {label_name}: {len(files)} images")
        for i, fname in enumerate(files):
            feat = extract_features(os.path.join(folder, fname))
            if feat is not None:
                X.append(feat)
                y.append(label_val)
            if (i+1) % 100 == 0:
                logger.info(f"    Processed {i+1}/{len(files)} {label_name}")
    return X, y


# ── Load OLD phone-camera dataset (XML-labelled) ──────────────────────────────
import xml.etree.ElementTree as ET

def xml_label(xml_path):
    try:
        root = ET.parse(xml_path).getroot()
        return 1 if len(root.findall("object")) > 0 else 0
    except:
        return -1

def load_old_dataset():
    X, y = [], []
    if not os.path.isdir(OLD_DATASET):
        logger.warning("Old dataset folder not found, skipping.")
        return X, y
    files = sorted([f for f in os.listdir(OLD_DATASET) if f.lower().endswith(".jpg")])
    logger.info(f"  Old dataset: {len(files)} images")
    for i, fname in enumerate(files):
        xml_path = os.path.join(OLD_DATASET, os.path.splitext(fname)[0] + ".xml")
        if not os.path.exists(xml_path):
            continue
        label = xml_label(xml_path)
        if label == -1:
            continue
        feat = extract_features(os.path.join(OLD_DATASET, fname))
        if feat is not None:
            X.append(feat)
            y.append(label)
        if (i+1) % 200 == 0:
            logger.info(f"    Processed {i+1}/{len(files)}")
    return X, y


# ── Build model ───────────────────────────────────────────────────────────────
def build_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=400,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.8,
            min_samples_split=8,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
        ))
    ])


# ── Main training ─────────────────────────────────────────────────────────────
def train():
    t0 = time.time()
    logger.info("=" * 62)
    logger.info("  ViT-Inspired TB Detector -- Balanced Dataset Training")
    logger.info("=" * 62)

    # Load datasets
    logger.info("\nStep 1/4 -- Loading NEW balanced dataset...")
    X_new, y_new = load_new_dataset()
    logger.info(f"  New dataset: {len(X_new)} samples "
                f"(pos={sum(y_new)}, neg={len(y_new)-sum(y_new)})")

    logger.info("\nStep 2/4 -- Loading OLD phone-camera dataset...")
    X_old, y_old = load_old_dataset()
    logger.info(f"  Old dataset: {len(X_old)} samples "
                f"(pos={sum(y_old)}, neg={len(y_old)-sum(y_old)})")

    # Combine
    X = np.array(X_new + X_old, dtype=np.float32)
    y = np.array(y_new + y_old, dtype=np.int32)
    logger.info(f"\nCombined: {len(X)} total samples "
                f"(pos={y.sum()}, neg={(y==0).sum()})")

    if len(X) == 0:
        logger.error("No samples. Aborting.")
        return

    # Split
    logger.info("\nStep 3/4 -- Train/Test split (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    logger.info(f"  Train: {len(X_train)}  Test: {len(X_test)}")

    # Compute class weights to handle imbalance
    sample_weights = compute_sample_weight("balanced", y_train)

    # Train
    logger.info("\nStep 4/4 -- Training ViT-GBM classifier...")
    model = build_model()
    t1 = time.time()
    # GradientBoostingClassifier inside Pipeline: pass sample_weight via clf__sample_weight
    model.fit(X_train, y_train, clf__sample_weight=sample_weights)
    train_time = time.time() - t1
    logger.info(f"  Done in {train_time:.1f}s")

    # Evaluate
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    logger.info("\n" + "=" * 50)
    logger.info("  RESULTS")
    logger.info("=" * 50)
    logger.info(f"  Test Accuracy  : {acc*100:.2f}%")
    logger.info(f"  ROC-AUC        : {auc:.4f}")
    logger.info(f"  F1 Score       : {f1:.4f}")
    logger.info(f"  Precision      : {prec:.4f}")
    logger.info(f"  Recall         : {rec:.4f}")
    logger.info("  Confusion Matrix:")
    logger.info(f"    TN={cm[0,0]}  FP={cm[0,1]}")
    logger.info(f"    FN={cm[1,0]}  TP={cm[1,1]}")
    logger.info("=" * 50)
    logger.info("\nClassification Report:")
    logger.info("\n" + classification_report(
        y_test, y_pred,
        target_names=["TB Negative", "TB Positive"], zero_division=0
    ))

    # 5-fold CV
    logger.info("5-Fold Cross-Validation...")
    cv_scores = cross_val_score(
        model, X, y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring="accuracy", n_jobs=-1
    )
    logger.info(f"  CV: {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%")
    logger.info(f"  Per-fold: {[f'{s*100:.2f}%' for s in cv_scores]}")

    # Save — overwrite previous model so app.py picks it up
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(UTILS_DIR, exist_ok=True)

    for fname in ["vit_image_model.pkl", "image_model.pkl"]:
        path = os.path.join(MODEL_DIR, fname)
        joblib.dump(model, path)
        logger.info(f"Model saved: {path}")

    meta = {
        "model_type": "ViT-Inspired GBM (Balanced Dataset)",
        "patch_size": PATCH_SIZE,
        "img_size": IMG_SIZE,
        "feature_dim": int(X.shape[1]),
        "total_samples": int(len(X)),
        "new_dataset_samples": int(len(X_new)),
        "old_dataset_samples": int(len(X_old)),
        "positive_samples": int(y.sum()),
        "negative_samples": int((y == 0).sum()),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_accuracy": round(float(acc), 4),
        "roc_auc": round(float(auc), 4),
        "f1_score": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "cv_mean_accuracy": round(float(cv_scores.mean()), 4),
        "cv_std_accuracy": round(float(cv_scores.std()), 4),
        "training_time_sec": round(train_time, 2),
    }
    meta_path = os.path.join(MODEL_DIR, "vit_balanced_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Metadata: {meta_path}")

    elapsed = time.time() - t0
    logger.info(f"\nTotal time: {elapsed:.1f}s")
    logger.info(f"\nFINAL TEST ACCURACY: {acc*100:.2f}%")
    logger.info(f"FINAL ROC-AUC:       {auc:.4f}")
    logger.info(f"CV ACCURACY (5-fold): {cv_scores.mean()*100:.2f}% +/- {cv_scores.std()*100:.2f}%")

    return model, meta


if __name__ == "__main__":
    result = train()
    if result:
        _, meta = result
        print("\n" + "="*55)
        print("  FINAL SUMMARY")
        print("="*55)
        print(f"  Dataset   : {meta['total_samples']} images ({meta['positive_samples']} pos, {meta['negative_samples']} neg)")
        print(f"  Test Acc  : {meta['test_accuracy']*100:.2f}%")
        print(f"  ROC-AUC   : {meta['roc_auc']:.4f}")
        print(f"  F1 Score  : {meta['f1_score']:.4f}")
        print(f"  CV Acc    : {meta['cv_mean_accuracy']*100:.2f}% +/- {meta['cv_std_accuracy']*100:.2f}%")
        print("="*55)
