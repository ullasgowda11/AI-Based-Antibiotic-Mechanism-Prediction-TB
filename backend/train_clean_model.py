"""
TB Detection - Clean Dedicated Training Script
================================================
Dataset: "Detecting Mycobacterium tuberculosis Bacilli from TB Smear Images"
  Negative/ -> 900 images -> label 0 (No TB)
  Positive/ -> 100 images -> label 1 (TB Detected)

Strategy:
  - Extract 42-dim ViT patch-attention features
  - SMOTE to balance 100 positives -> 900 synthetics
  - Random Forest + GBM ensemble with balanced class weights
  - High threshold specificity to avoid false positives on negatives
"""

import os, sys, json, time, logging
import numpy as np
import joblib
from PIL import Image
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix, classification_report
)
from sklearn.utils.class_weight import compute_sample_weight

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATASET   = os.path.join(BASE_DIR, "Detecting Mycobacterium tuberculosis Bacilli from TB Smear Images")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ── ViT Config (must match image_preprocessing.py) ─────────────────────────────
IMG_SIZE   = 224
PATCH_SIZE = 16
PATCH_DIM  = PATCH_SIZE * PATCH_SIZE * 3  # 768
N_FEATURES = 42
SEED       = 42


# ══════════════════════════════════════════════════════════════════════════════
# ViT Feature Extraction (exact same as utils/image_preprocessing.py)
# ══════════════════════════════════════════════════════════════════════════════
def _patches(arr):
    pts = []
    for r in range(0, IMG_SIZE, PATCH_SIZE):
        for c in range(0, IMG_SIZE, PATCH_SIZE):
            pts.append(arr[r:r+PATCH_SIZE, c:c+PATCH_SIZE, :].reshape(-1))
    return np.stack(pts, axis=0)

def _attn_features(patches):
    pn = patches.astype(np.float32) / 255.0
    cls = pn.mean(axis=0, keepdims=True)
    sc  = (pn @ cls.T).squeeze() / np.sqrt(PATCH_DIM)
    sc -= sc.max()
    w   = np.exp(sc) / (np.exp(sc).sum() + 1e-9)

    attn_repr   = (w[:, None] * pn).sum(axis=0)
    global_mean = pn.mean(axis=0)
    global_std  = pn.std(axis=0)
    top_mean    = pn[np.argsort(w)[-10:]].mean(axis=0)

    ch = PATCH_SIZE * PATCH_SIZE
    def cstats(arr2d):
        s = []
        for seg in [arr2d[:, :ch], arr2d[:, ch:2*ch], arr2d[:, 2*ch:]]:
            s += [seg.mean(), seg.std(), seg.max(), seg.min()]
        return np.array(s)

    def compress(v):
        c = PATCH_SIZE * PATCH_SIZE
        return np.array([v[:c].mean(), v[c:2*c].mean(), v[2*c:].mean(),
                         v[:c].std(),  v[c:2*c].std(),  v[2*c:].std()])

    ws = np.array([w.mean(), w.std(), w.max(), w.min(),
                   np.percentile(w, 25), np.percentile(w, 75)])

    return np.concatenate([
        compress(attn_repr),   # 6
        compress(global_mean), # 6
        compress(global_std),  # 6
        compress(top_mean),    # 6
        cstats(pn),            # 12
        ws,                    # 6
    ])  # = 42

def extract_features(path):
    try:
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        return _attn_features(_patches(np.array(img, dtype=np.uint8)))
    except Exception as e:
        logger.warning(f"Skip {path}: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# Load Dataset
# ══════════════════════════════════════════════════════════════════════════════
def load_dataset():
    X, y, fnames = [], [], []
    for label_name, label_val in [("Negative", 0), ("Positive", 1)]:
        folder = os.path.join(DATASET, label_name)
        if not os.path.isdir(folder):
            logger.error(f"Folder not found: {folder}")
            sys.exit(1)
        files = sorted([f for f in os.listdir(folder)
                        if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        logger.info(f"  {label_name}: {len(files)} images")
        for i, fname in enumerate(files):
            feat = extract_features(os.path.join(folder, fname))
            if feat is not None:
                X.append(feat)
                y.append(label_val)
                fnames.append(fname)
            if (i + 1) % 100 == 0:
                logger.info(f"    Processed {i+1}/{len(files)}")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), fnames


# ══════════════════════════════════════════════════════════════════════════════
# SMOTE (manual implementation — no extra dependency needed)
# ══════════════════════════════════════════════════════════════════════════════
def smote_oversample(X, y, target_ratio=1.0, k=5, seed=42):
    """
    Over-sample the minority class using SMOTE interpolation.
    target_ratio: desired ratio of minority/majority (1.0 = balanced).
    """
    rng = np.random.RandomState(seed)
    maj_mask = y == 0
    min_mask = y == 1
    X_maj, X_min = X[maj_mask], X[min_mask]
    n_maj = len(X_maj)
    n_min = len(X_min)
    n_needed = int(n_maj * target_ratio) - n_min
    if n_needed <= 0:
        logger.info("  No oversampling needed.")
        return X, y

    logger.info(f"  SMOTE: generating {n_needed} synthetic positive samples...")
    synthetic = []
    for _ in range(n_needed):
        idx = rng.randint(0, n_min)
        sample = X_min[idx]
        # k nearest neighbours in minority class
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
    logger.info(f"  After SMOTE: {(y_bal==0).sum()} neg, {(y_bal==1).sum()} pos")
    return X_bal, y_bal


# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# Model — train RF and GBM separately, ensemble at predict time
# ══════════════════════════════════════════════════════════════════════════════
class TBEnsemble:
    """
    Soft-voting ensemble of a RandomForest and GradientBoosting classifier,
    each fitted with a StandardScaler pre-processing step.
    Combines predictions: P = 0.4*RF + 0.6*GBM
    """
    def __init__(self):
        self.rf_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=500,
                max_depth=None,
                min_samples_split=4,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1
            ))
        ])
        self.gbm_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=400,
                learning_rate=0.04,
                max_depth=4,
                subsample=0.8,
                min_samples_split=6,
                min_samples_leaf=3,
                random_state=SEED
            ))
        ])
        self.rf_weight  = 0.4
        self.gbm_weight = 0.6
        self.classes_ = np.array([0, 1])

    def fit(self, X, y, sample_weight=None):
        self.rf_pipe.fit(X, y, clf__sample_weight=sample_weight)
        self.gbm_pipe.fit(X, y, clf__sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        p_rf  = self.rf_pipe.predict_proba(X)
        p_gbm = self.gbm_pipe.predict_proba(X)
        return self.rf_weight * p_rf + self.gbm_weight * p_gbm

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self




# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def train():
    t0 = time.time()
    logger.info("=" * 65)
    logger.info("  TB Detector — Clean Dataset (Neg/Pos folders only)")
    logger.info("=" * 65)

    # 1. Load
    logger.info("\nStep 1/5 — Loading images and extracting ViT features...")
    X, y, fnames = load_dataset()
    logger.info(f"  Total: {len(X)} samples  |  Neg={int((y==0).sum())}  Pos={int((y==1).sum())}")

    if len(X) == 0:
        logger.error("No features extracted. Aborting.")
        sys.exit(1)

    # 2. SMOTE balance
    logger.info("\nStep 2/5 — Balancing with SMOTE...")
    X_bal, y_bal = smote_oversample(X, y, target_ratio=1.0, k=5, seed=SEED)

    # Shuffle
    idx = np.random.RandomState(SEED).permutation(len(X_bal))
    X_bal, y_bal = X_bal[idx], y_bal[idx]

    # 3. Split (stratified, keep real samples in test only)
    logger.info("\nStep 3/5 — Train/Test split (80/20 on ORIGINAL data)...")
    # We test on ONLY real images, not synthetics
    X_real, y_real = X, y
    X_train_r, X_test, y_train_r, y_test = train_test_split(
        X_real, y_real, test_size=0.20, stratify=y_real, random_state=SEED
    )
    # Add SMOTE samples only to training set
    X_syn_only = X_bal[len(X):]
    y_syn_only = y_bal[len(y):]
    X_train = np.vstack([X_train_r, X_syn_only])
    y_train  = np.concatenate([y_train_r, y_syn_only])

    # Shuffle training
    idx2 = np.random.RandomState(SEED + 1).permutation(len(X_train))
    X_train, y_train = X_train[idx2], y_train[idx2]

    logger.info(f"  Train: {len(X_train)} (incl. synthetic)  |  Test: {len(X_test)} (real only)")
    logger.info(f"  Test Neg={int((y_test==0).sum())}  Pos={int((y_test==1).sum())}")

    sample_weights = compute_sample_weight("balanced", y_train)

    # 4. Train
    logger.info("\nStep 4/5 — Training RF+GBM ensemble...")
    model = TBEnsemble()
    t1 = time.time()
    model.fit(X_train, y_train, sample_weight=sample_weights)
    logger.info(f"  Done in {time.time()-t1:.1f}s")

    # 5. Evaluate on real test images only
    logger.info("\nStep 5/5 — Evaluating on real test images...")
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    logger.info("\n" + "=" * 55)
    logger.info("  RESULTS (on real images, no synthetics)")
    logger.info("=" * 55)
    logger.info(f"  Accuracy   : {acc*100:.2f}%")
    logger.info(f"  ROC-AUC    : {auc:.4f}")
    logger.info(f"  F1 Score   : {f1:.4f}")
    logger.info(f"  Precision  : {prec:.4f}")
    logger.info(f"  Recall     : {rec:.4f}")
    logger.info("  Confusion Matrix:")
    logger.info(f"    True Neg (correctly said No TB)  : {cm[0,0]}")
    logger.info(f"    False Pos (wrongly said TB)       : {cm[0,1]}")
    logger.info(f"    False Neg (missed TB)             : {cm[1,0]}")
    logger.info(f"    True Pos (correctly said TB)      : {cm[1,1]}")
    logger.info("=" * 55)
    logger.info("\n" + classification_report(
        y_test, y_pred,
        target_names=["No TB (Negative)", "TB Detected (Positive)"],
        zero_division=0
    ))

    # 5-fold CV on real data (manual loop for custom estimator)
    logger.info("5-Fold CV on full real dataset...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_aucs = []
    for fold_i, (tr_idx, val_idx) in enumerate(skf.split(X_real, y_real)):
        Xtr, Xval = X_real[tr_idx], X_real[val_idx]
        ytr, yval = y_real[tr_idx], y_real[val_idx]
        # SMOTE on this fold's training data
        Xtr_b, ytr_b = smote_oversample(Xtr, ytr, target_ratio=1.0, k=5, seed=SEED)
        sw = compute_sample_weight("balanced", ytr_b)
        fold_model = TBEnsemble()
        fold_model.fit(Xtr_b, ytr_b, sample_weight=sw)
        fold_proba = fold_model.predict_proba(Xval)[:, 1]
        fold_auc   = roc_auc_score(yval, fold_proba)
        cv_aucs.append(fold_auc)
        logger.info(f"  Fold {fold_i+1}: ROC-AUC = {fold_auc:.4f}")
    cv_aucs = np.array(cv_aucs)
    logger.info(f"  CV ROC-AUC: {cv_aucs.mean():.4f} +/- {cv_aucs.std():.4f}")

    # Save
    for fname in ["image_model.pkl", "vit_image_model.pkl", "tb_clean_model.pkl"]:
        path = os.path.join(MODEL_DIR, fname)
        joblib.dump(model, path)
        logger.info(f"Saved: {path}")

    meta = {
        "model_type": "ViT-Attention + RF+GBM Ensemble (SMOTE balanced)",
        "dataset": "Detecting MTB Bacilli from TB Smear Images",
        "negative_images": int((y==0).sum()),
        "positive_images": int((y==1).sum()),
        "total_real_images": int(len(X)),
        "smote_synthetic_added": int(len(X_syn_only)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_accuracy_pct": round(float(acc)*100, 2),
        "roc_auc": round(float(auc), 4),
        "f1_score": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "true_negatives": int(cm[0,0]),
        "false_positives": int(cm[0,1]),
        "false_negatives": int(cm[1,0]),
        "true_positives": int(cm[1,1]),
        "cv_roc_auc_mean": round(float(cv_aucs.mean()), 4),
        "cv_roc_auc_std": round(float(cv_aucs.std()), 4),
        "total_time_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(MODEL_DIR, "tb_clean_model_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"\nTotal time: {meta['total_time_sec']}s")
    logger.info("\n" + "=" * 55)
    logger.info("  FINAL SUMMARY")
    logger.info("=" * 55)
    logger.info(f"  Dataset        : {meta['negative_images']} Neg + {meta['positive_images']} Pos")
    logger.info(f"  Test Accuracy  : {meta['test_accuracy_pct']}%")
    logger.info(f"  ROC-AUC        : {meta['roc_auc']}")
    logger.info(f"  True Negatives : {meta['true_negatives']} / {int((y_test==0).sum())} (correctly said No TB)")
    logger.info(f"  True Positives : {meta['true_positives']} / {int((y_test==1).sum())} (correctly detected TB)")
    logger.info(f"  False Positives: {meta['false_positives']} (wrongly flagged as TB)")
    logger.info("=" * 55)
    return model, meta


if __name__ == "__main__":
    train()
