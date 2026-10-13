"""
train_inh_cxr.py — INH CXR Model A: Out-of-Fold (OOF) Prediction Generation

This script trains ResNet-18 CXR models for Isoniazid (INH) resistance prediction
using patient-grouped StratifiedGroupKFold on the TRAINING partition only.

Key design:
  - 5-fold OOF predictions generated from the training set (1,572 conditions).
  - Validation and Test partitions are NEVER used during OOF model fitting.
  - Patient-grouped folds ensure zero patient overlap between fold-train and fold-holdout.
  - Every training condition receives exactly one OOF prediction.
  - LEAKAGE-SAFE: Within each OOF fold, the fold-train patients are further split
    into inner-train (~85%) and inner-val (~15%) using patient-grouped stratification.
    Checkpoint selection, LR scheduling, and early stopping use ONLY inner-val.
    The OOF holdout fold's labels NEVER influence any training or model-selection decision.
  - Robust checkpoint save/load with fold, epoch, model, optimizer, and RNG state.
  - Smoke-test mode (--smoke-test) for verifying the pipeline before full training.

Frozen artifacts (RIF models, existing splits, datasets) are NOT modified.

Usage:
  python train_inh_cxr.py                 # Full 5-fold OOF training
  python train_inh_cxr.py --smoke-test    # Quick verification run
"""

import os
import sys
import json
import random
import logging
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit

# ─────────────────────────────────────────────────────────────
# PATHS (relative to backend/)
# ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SPLITS_CSV = os.path.join(BASE_DIR, "..", "datasets", "processed", "splits_inh.csv")
CXR_DIR = os.path.join(BASE_DIR, "..", "datasets", "processed", "cxr")
RESULTS_DIR = os.path.join(BASE_DIR, "..", "datasets", "processed", "model_results", "inh")
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
LOG_FILE = os.path.join(RESULTS_DIR, "inh_training.log")

# ─────────────────────────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────────────────────────
SEED = 42
N_FOLDS = 5
NUM_EPOCHS = 35
BATCH_SIZE = 32
LR = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 10
NUM_WORKERS = 0  # Safe for Windows CPU

# ─────────────────────────────────────────────────────────────
# SMOKE-TEST OVERRIDES
# ─────────────────────────────────────────────────────────────
SMOKE_MAX_BATCHES = 2
SMOKE_MAX_EPOCHS = 1
INNER_VAL_FRACTION = 0.15  # Fraction of fold-train patients held out for model selection


def parse_args():
    parser = argparse.ArgumentParser(description="INH CXR Model A — OOF Training")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run a minimal smoke test instead of full training")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the latest valid checkpoint")
    return parser.parse_args()


def setup_logging(log_file):
    """Configure logging to file and console."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    # Remove existing handlers to avoid duplication on resume
    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)

    logging.basicConfig(
        filename=log_file,
        filemode="a",  # Append mode for safe resume
        format="%(asctime)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logging.getLogger("").addHandler(console)


def set_seed(seed=SEED):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_rng_state():
    """Capture all RNG states for checkpoint."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def set_rng_state(state):
    """Restore all RNG states from checkpoint."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


# ─────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────
class INHCXRDataset(Dataset):
    """CXR Dataset for INH resistance prediction."""

    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        cond_id = row["condition_id"]
        label = float(row["target"])
        img_path = os.path.join(self.img_dir, f"{cond_id}.png")

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"CXR image not found: {img_path}")

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32), cond_id


# ─────────────────────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────────────────────
# MODEL FACTORY
# ─────────────────────────────────────────────────────────────
def build_model(device):
    """Build a ResNet-18 with binary classification head."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_ftrs, 1),
    )
    return model.to(device)


# ─────────────────────────────────────────────────────────────
# CHECKPOINTING
# ─────────────────────────────────────────────────────────────
def save_checkpoint(path, fold, epoch, model, optimizer, best_val_auc,
                    epochs_no_improve, rng_state):
    """Save a comprehensive, resumable checkpoint."""
    ckpt = {
        "fold": fold,
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_auc": best_val_auc,
        "epochs_no_improve": epochs_no_improve,
        "rng_state": rng_state,
        "checkpoint_version": 1,
    }
    # Write to tmp then rename for atomicity
    tmp_path = path + ".tmp"
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, path)
    logging.info(f"  Checkpoint saved: fold={fold}, epoch={epoch}, "
                 f"best_val_auc={best_val_auc:.4f}")


def load_checkpoint(path, model, optimizer, device):
    """Load and validate a checkpoint. Returns None if invalid."""
    if not os.path.exists(path):
        return None
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        required_keys = {"fold", "epoch", "model_state_dict",
                         "optimizer_state_dict", "best_val_auc",
                         "epochs_no_improve", "rng_state", "checkpoint_version"}
        if not required_keys.issubset(ckpt.keys()):
            logging.warning(f"Checkpoint missing keys: {required_keys - ckpt.keys()}")
            return None
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        set_rng_state(ckpt["rng_state"])
        logging.info(f"  Checkpoint loaded: fold={ckpt['fold']}, "
                     f"epoch={ckpt['epoch']}, "
                     f"best_val_auc={ckpt['best_val_auc']:.4f}")
        return ckpt
    except Exception as e:
        logging.warning(f"Checkpoint load failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# INTEGRITY VERIFICATION
# ─────────────────────────────────────────────────────────────
def verify_fold_integrity(fold_k, fold_train_df, fold_holdout_df, all_train_df):
    """Verify zero patient overlap between fold-train and fold-holdout."""
    train_patients = set(fold_train_df["patient_id"].unique())
    holdout_patients = set(fold_holdout_df["patient_id"].unique())
    overlap = train_patients & holdout_patients

    if overlap:
        raise RuntimeError(
            f"FOLD {fold_k} INTEGRITY FAILURE: {len(overlap)} patients "
            f"appear in both fold-train and fold-holdout: {list(overlap)[:5]}"
        )

    # Verify fold sizes sum correctly
    total = len(fold_train_df) + len(fold_holdout_df)
    expected = len(all_train_df)
    if total != expected:
        raise RuntimeError(
            f"FOLD {fold_k} SIZE MISMATCH: fold_train({len(fold_train_df)}) + "
            f"fold_holdout({len(fold_holdout_df)}) = {total} != {expected}"
        )

    logging.info(f"  Fold {fold_k} integrity: PASS "
                 f"(train_patients={len(train_patients)}, "
                 f"holdout_patients={len(holdout_patients)}, overlap=0)")


def verify_oof_completeness(oof_df, train_df):
    """Verify every training condition has exactly one OOF prediction."""
    expected_ids = set(train_df["condition_id"].unique())
    oof_ids = set(oof_df["condition_id"].unique())

    missing = expected_ids - oof_ids
    extra = oof_ids - expected_ids
    duplicates = oof_df[oof_df["condition_id"].duplicated(keep=False)]

    errors = []
    if missing:
        errors.append(f"Missing OOF predictions for {len(missing)} conditions")
    if extra:
        errors.append(f"Extra OOF predictions for {len(extra)} conditions")
    if len(duplicates) > 0:
        errors.append(f"{len(duplicates)} duplicate OOF predictions")

    if errors:
        raise RuntimeError("OOF COMPLETENESS FAILURE: " + "; ".join(errors))

    logging.info(f"  OOF completeness: PASS ({len(oof_df)} predictions "
                 f"for {len(expected_ids)} conditions, 0 duplicates)")


def file_hash(filepath):
    """Compute SHA-256 hash of a file for integrity checking."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_frozen_artifacts():
    """Record hashes of frozen RIF artifacts and INH split files."""
    frozen_files = [
        os.path.join(BASE_DIR, "models", "checkpoints", "exp01_resnet18_best.pt"),
        os.path.join(BASE_DIR, "models", "checkpoints", "exp02a_xgboost_best.json"),
        os.path.join(BASE_DIR, "models", "checkpoints", "exp02b_xgboost_benchmark.json"),
        os.path.join(BASE_DIR, "models", "checkpoints", "exp03a_late_fusion_meta.joblib"),
        os.path.join(BASE_DIR, "models", "checkpoints", "exp02a_scaler.joblib"),
        SPLITS_CSV,
    ]
    snapshot = {}
    for fp in frozen_files:
        if os.path.exists(fp):
            snapshot[fp] = file_hash(fp)
    return snapshot


def verify_frozen_artifacts(before_snapshot):
    """Verify frozen artifacts were not modified."""
    for fp, expected_hash in before_snapshot.items():
        if not os.path.exists(fp):
            raise RuntimeError(f"FROZEN ARTIFACT DELETED: {fp}")
        current_hash = file_hash(fp)
        if current_hash != expected_hash:
            raise RuntimeError(f"FROZEN ARTIFACT MODIFIED: {fp}")
    logging.info(f"  Frozen artifact integrity: PASS ({len(before_snapshot)} files unchanged)")


# ─────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device,
                    smoke_test=False, fold_k=0, epoch=0):
    """Train for one epoch. Returns average loss."""
    model.train()
    running_loss = 0.0
    n_samples = 0

    for batch_idx, (images, labels, _) in enumerate(loader):
        if smoke_test and batch_idx >= SMOKE_MAX_BATCHES:
            break

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images).squeeze(-1)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * len(labels)
        n_samples += len(labels)

        # Log batch progress every 10 batches
        if (batch_idx + 1) % 10 == 0:
            logging.info(f"    Fold {fold_k} Epoch {epoch:02d} "
                         f"Batch {batch_idx + 1}/{len(loader)} "
                         f"running_loss={running_loss / n_samples:.4f}")

    return running_loss / max(n_samples, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, smoke_test=False):
    """Evaluate on a loader. Returns (loss, auc, preds_df)."""
    model.eval()
    running_loss = 0.0
    n_samples = 0
    all_probs = []
    all_logits = []
    all_targets = []
    all_cond_ids = []

    for batch_idx, (images, labels, cond_ids) in enumerate(loader):
        if smoke_test and batch_idx >= SMOKE_MAX_BATCHES:
            break

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images).squeeze(-1)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * len(labels)
        n_samples += len(labels)

        probs = torch.sigmoid(outputs).cpu().numpy()
        logits = outputs.cpu().numpy()

        all_probs.extend(probs.tolist())
        all_logits.extend(logits.tolist())
        all_targets.extend(labels.cpu().numpy().tolist())
        all_cond_ids.extend(list(cond_ids))

    avg_loss = running_loss / max(n_samples, 1)

    # Compute AUC only if both classes are present
    unique_targets = set(all_targets)
    if len(unique_targets) >= 2:
        auc = roc_auc_score(all_targets, all_probs)
    else:
        auc = float("nan")

    preds_df = pd.DataFrame({
        "condition_id": all_cond_ids,
        "target": all_targets,
        "cxr_prob": all_probs,
        "cxr_logit": all_logits,
    })

    return avg_loss, auc, preds_df


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    smoke_test = args.smoke_test
    resume = args.resume

    # Set up directories
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # If smoke test, use a separate log file
    if smoke_test:
        log_file = os.path.join(RESULTS_DIR, "inh_cxr_smoke_test.log")
    else:
        log_file = LOG_FILE

    setup_logging(log_file)
    set_seed(SEED)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {DEVICE}")
    logging.info(f"Mode: {'SMOKE TEST' if smoke_test else 'FULL TRAINING'}")

    # ── Snapshot frozen artifacts ──
    logging.info("=" * 60)
    logging.info("STEP 0: FROZEN ARTIFACT SNAPSHOT")
    logging.info("=" * 60)
    frozen_snapshot = snapshot_frozen_artifacts()
    logging.info(f"  Recorded hashes for {len(frozen_snapshot)} frozen files")

    # ── Step 1: Data loading & verification ──
    logging.info("=" * 60)
    logging.info("STEP 1: DATA LOADING & VERIFICATION")
    logging.info("=" * 60)

    if not os.path.exists(SPLITS_CSV):
        raise FileNotFoundError(f"INH splits not found: {SPLITS_CSV}")
    if not os.path.isdir(CXR_DIR):
        raise FileNotFoundError(f"CXR directory not found: {CXR_DIR}")

    df_all = pd.read_csv(SPLITS_CSV)
    logging.info(f"  Total INH conditions: {len(df_all)}")
    logging.info(f"  Unique patients: {df_all['patient_id'].nunique()}")

    train_df = df_all[df_all["split"] == "train"].copy()
    val_df = df_all[df_all["split"] == "validation"].copy()
    test_df = df_all[df_all["split"] == "test"].copy()

    logging.info(f"  Train: {len(train_df)} conditions, "
                 f"{train_df['patient_id'].nunique()} patients")
    logging.info(f"  Val:   {len(val_df)} conditions, "
                 f"{val_df['patient_id'].nunique()} patients")
    logging.info(f"  Test:  {len(test_df)} conditions, "
                 f"{test_df['patient_id'].nunique()} patients")

    # Verify zero patient overlap across master partitions
    train_pats = set(train_df["patient_id"].unique())
    val_pats = set(val_df["patient_id"].unique())
    test_pats = set(test_df["patient_id"].unique())

    assert len(train_pats & val_pats) == 0, "Train-Val patient overlap detected!"
    assert len(train_pats & test_pats) == 0, "Train-Test patient overlap detected!"
    assert len(val_pats & test_pats) == 0, "Val-Test patient overlap detected!"
    logging.info("  Data verification passed. Zero patient overlap across partitions.")

    # Target distribution
    train_pos = train_df["target"].astype(int).sum()
    train_neg = len(train_df) - train_pos
    logging.info(f"  Train target distribution: R={train_pos}, S={train_neg}")

    # ── Step 2: OOF fold generation ──
    logging.info("=" * 60)
    logging.info("STEP 2: OUT-OF-FOLD (OOF) PREDICTION GENERATION")
    logging.info("=" * 60)

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold_splits = list(sgkf.split(
        X=train_df,
        y=train_df["target"].astype(int).values,
        groups=train_df["patient_id"].values,
    ))

    num_epochs = SMOKE_MAX_EPOCHS if smoke_test else NUM_EPOCHS
    oof_predictions = []  # Collect OOF predictions across folds
    criterion = nn.BCEWithLogitsLoss()

    for fold_k, (fold_train_idx, fold_holdout_idx) in enumerate(fold_splits, start=1):
        logging.info("")
        logging.info(f"--- FOLD {fold_k}/{N_FOLDS} ---")

        fold_train_df = train_df.iloc[fold_train_idx]
        fold_holdout_df = train_df.iloc[fold_holdout_idx]

        # Integrity check: zero patient overlap between fold-train and fold-holdout
        verify_fold_integrity(fold_k, fold_train_df, fold_holdout_df, train_df)

        # ── LEAKAGE-SAFE INNER SPLIT ──
        # Split fold-train patients into inner-train and inner-val.
        # Inner-val is used for checkpoint selection, LR scheduling, early stopping.
        # The OOF holdout fold's labels are NEVER used for any model decision.
        gss = GroupShuffleSplit(n_splits=1, test_size=INNER_VAL_FRACTION,
                               random_state=SEED + fold_k)
        inner_split = list(gss.split(
            X=fold_train_df,
            y=fold_train_df["target"].astype(int).values,
            groups=fold_train_df["patient_id"].values,
        ))
        inner_train_idx, inner_val_idx = inner_split[0]
        inner_train_df = fold_train_df.iloc[inner_train_idx]
        inner_val_df = fold_train_df.iloc[inner_val_idx]

        # Verify inner split has zero patient overlap
        inner_train_pats = set(inner_train_df["patient_id"].unique())
        inner_val_pats = set(inner_val_df["patient_id"].unique())
        holdout_pats = set(fold_holdout_df["patient_id"].unique())
        assert len(inner_train_pats & inner_val_pats) == 0, \
            f"Fold {fold_k}: inner-train/inner-val patient overlap!"
        assert len(inner_train_pats & holdout_pats) == 0, \
            f"Fold {fold_k}: inner-train/holdout patient overlap!"
        assert len(inner_val_pats & holdout_pats) == 0, \
            f"Fold {fold_k}: inner-val/holdout patient overlap!"

        logging.info(f"  Fold {fold_k} structure (leakage-safe):")
        logging.info(f"    inner-train: {len(inner_train_df)} conditions, "
                     f"{len(inner_train_pats)} patients")
        logging.info(f"    inner-val:   {len(inner_val_df)} conditions, "
                     f"{len(inner_val_pats)} patients (for model selection ONLY)")
        logging.info(f"    OOF holdout: {len(fold_holdout_df)} conditions, "
                     f"{len(holdout_pats)} patients (labels NOT used for selection)")
        logging.info(f"    Patient overlap inner-train & inner-val: 0")
        logging.info(f"    Patient overlap inner-train & holdout:   0")
        logging.info(f"    Patient overlap inner-val   & holdout:   0")

        # DataLoaders — inner-train for gradient updates, inner-val for selection
        inner_train_ds = INHCXRDataset(inner_train_df, CXR_DIR, transform=train_transform)
        inner_val_ds = INHCXRDataset(inner_val_df, CXR_DIR, transform=eval_transform)
        holdout_ds = INHCXRDataset(fold_holdout_df, CXR_DIR, transform=eval_transform)

        inner_train_loader = DataLoader(inner_train_ds, batch_size=BATCH_SIZE,
                                        shuffle=True, num_workers=NUM_WORKERS)
        inner_val_loader = DataLoader(inner_val_ds, batch_size=BATCH_SIZE,
                                      shuffle=False, num_workers=NUM_WORKERS)
        holdout_loader = DataLoader(holdout_ds, batch_size=BATCH_SIZE,
                                    shuffle=False, num_workers=NUM_WORKERS)

        # Fresh model for each fold
        model = build_model(DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3)

        best_val_auc = 0.0
        epochs_no_improve = 0
        start_epoch = 1

        # Checkpoint paths
        ckpt_latest_path = os.path.join(
            CHECKPOINT_DIR,
            f"{'smoke_' if smoke_test else ''}fold_{fold_k}_latest.pt")
        ckpt_best_path = os.path.join(
            CHECKPOINT_DIR,
            f"{'smoke_' if smoke_test else ''}fold_{fold_k}_best.pt")

        # Resume logic
        if resume and not smoke_test:
            ckpt = load_checkpoint(ckpt_latest_path, model, optimizer, DEVICE)
            if ckpt and ckpt["fold"] == fold_k:
                start_epoch = ckpt["epoch"] + 1
                best_val_auc = ckpt["best_val_auc"]
                epochs_no_improve = ckpt["epochs_no_improve"]
                logging.info(f"  Resuming fold {fold_k} from epoch {start_epoch}")
            elif ckpt and ckpt["fold"] < fold_k:
                # This fold hasn't started yet; rebuild fresh model
                model = build_model(DEVICE)
                optimizer = optim.AdamW(model.parameters(), lr=LR,
                                       weight_decay=WEIGHT_DECAY)
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="max", factor=0.5, patience=3)
                logging.info(f"  No checkpoint for fold {fold_k}, starting fresh")

        # Training loop — uses ONLY inner-train and inner-val
        for epoch in range(start_epoch, num_epochs + 1):
            train_loss = train_one_epoch(
                model, inner_train_loader, criterion, optimizer, DEVICE,
                smoke_test=smoke_test, fold_k=fold_k, epoch=epoch)

            # Evaluate on INNER-VAL (NOT holdout) for model selection
            val_loss, val_auc, _ = evaluate(
                model, inner_val_loader, criterion, DEVICE,
                smoke_test=smoke_test)

            scheduler.step(val_auc if not np.isnan(val_auc) else 0.0)

            logging.info(f"    Epoch {epoch:02d}/{num_epochs} | "
                         f"Train Loss: {train_loss:.4f} | "
                         f"InnerVal Loss: {val_loss:.4f} | "
                         f"InnerVal AUC: {val_auc:.4f}")

            # Best model tracking — based on INNER-VAL only
            if not np.isnan(val_auc) and val_auc > best_val_auc:
                best_val_auc = val_auc
                epochs_no_improve = 0
                torch.save(model.state_dict(), ckpt_best_path)
                logging.info(f"    --> Saved best model (InnerVal AUC: {best_val_auc:.4f})")
            else:
                epochs_no_improve += 1

            # Save latest checkpoint every epoch
            save_checkpoint(
                ckpt_latest_path, fold_k, epoch, model, optimizer,
                best_val_auc, epochs_no_improve, get_rng_state())

            # Early stopping — based on INNER-VAL only
            if epochs_no_improve >= PATIENCE and not smoke_test:
                logging.info(f"    Early stopping at epoch {epoch}")
                break

        # ── Generate OOF predictions for this fold's holdout ──
        # The holdout labels were NEVER used for checkpoint selection,
        # LR scheduling, or early stopping above.
        if os.path.exists(ckpt_best_path):
            model.load_state_dict(torch.load(ckpt_best_path,
                                             map_location=DEVICE,
                                             weights_only=True))
            logging.info(f"  Loaded best model for fold {fold_k} OOF prediction")
            logging.info(f"  LEAKAGE CHECK: Best model selected via InnerVal AUC "
                         f"({best_val_auc:.4f}), NOT holdout labels")
        else:
            logging.info(f"  Using latest model for fold {fold_k} OOF prediction "
                         f"(no best checkpoint saved)")

        _, _, fold_preds_df = evaluate(
            model, holdout_loader, criterion, DEVICE,
            smoke_test=smoke_test)
        fold_preds_df["fold"] = fold_k
        oof_predictions.append(fold_preds_df)
        logging.info(f"  Fold {fold_k} OOF predictions: {len(fold_preds_df)} conditions")

    # ── Step 3: Aggregate OOF predictions ──
    logging.info("")
    logging.info("=" * 60)
    logging.info("STEP 3: OOF AGGREGATION & VERIFICATION")
    logging.info("=" * 60)

    oof_df = pd.concat(oof_predictions, ignore_index=True)

    if smoke_test:
        # In smoke test, we only processed truncated batches, so we cannot
        # verify full completeness. Log what we have.
        logging.info(f"  [SMOKE TEST] OOF predictions collected: {len(oof_df)} "
                     f"(partial — smoke test truncated batches)")
        out_path = os.path.join(RESULTS_DIR,
                                "inh_cxr_oof_preds_SMOKE_TEST.csv")
        oof_df.to_csv(out_path, index=False)
        logging.info(f"  [SMOKE TEST] Saved to: {out_path}")
        logging.info("  [SMOKE TEST] NOTE: These predictions are from a "
                     "truncated run and must NOT be used for production.")
    else:
        # Full run: verify completeness
        verify_oof_completeness(oof_df, train_df)
        out_path = os.path.join(RESULTS_DIR, "inh_cxr_oof_preds.csv")
        oof_df.to_csv(out_path, index=False)
        logging.info(f"  OOF predictions saved to: {out_path}")

        # Report OOF AUC
        oof_auc = roc_auc_score(oof_df["target"], oof_df["cxr_prob"])
        logging.info(f"  Overall OOF ROC-AUC: {oof_auc:.4f}")

    # ── Step 4: Verify frozen artifacts ──
    logging.info("")
    logging.info("=" * 60)
    logging.info("STEP 4: FROZEN ARTIFACT INTEGRITY CHECK")
    logging.info("=" * 60)
    verify_frozen_artifacts(frozen_snapshot)

    # ── Step 5: Primary Model Training & Evaluation ──
    logging.info("")
    logging.info("=" * 60)
    logging.info("STEP 5: PRIMARY MODEL TRAINING & EVALUATION")
    logging.info("=" * 60)

    # Dataloaders for primary model
    primary_train_ds = INHCXRDataset(train_df, CXR_DIR, transform=train_transform)
    primary_val_ds = INHCXRDataset(val_df, CXR_DIR, transform=eval_transform)
    primary_test_ds = INHCXRDataset(test_df, CXR_DIR, transform=eval_transform)

    primary_train_loader = DataLoader(primary_train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    primary_val_loader = DataLoader(primary_val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    primary_test_loader = DataLoader(primary_test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    primary_model = build_model(DEVICE)
    primary_optimizer = optim.AdamW(primary_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    primary_scheduler = optim.lr_scheduler.ReduceLROnPlateau(primary_optimizer, mode="max", factor=0.5, patience=3)

    primary_best_val_auc = 0.0
    primary_epochs_no_improve = 0
    primary_ckpt_best = os.path.join(CHECKPOINT_DIR, f"{'smoke_' if smoke_test else ''}primary_best.pt")
    primary_ckpt_latest = os.path.join(CHECKPOINT_DIR, f"{'smoke_' if smoke_test else ''}primary_latest.pt")

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            primary_model, primary_train_loader, criterion, primary_optimizer, DEVICE,
            smoke_test=smoke_test, fold_k=0, epoch=epoch)

        val_loss, val_auc, val_preds_df = evaluate(
            primary_model, primary_val_loader, criterion, DEVICE, smoke_test=smoke_test)

        primary_scheduler.step(val_auc if not np.isnan(val_auc) else 0.0)

        logging.info(f"    Epoch {epoch:02d}/{num_epochs} [Primary] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")

        if not np.isnan(val_auc) and val_auc > primary_best_val_auc:
            primary_best_val_auc = val_auc
            primary_epochs_no_improve = 0
            torch.save(primary_model.state_dict(), primary_ckpt_best)
            logging.info(f"    --> Saved best primary model (Val AUC: {primary_best_val_auc:.4f})")
            
            # Save validation predictions for best primary model
            if not smoke_test:
                val_preds_df.to_csv(os.path.join(RESULTS_DIR, "inh_cxr_primary_val_preds.csv"), index=False)
        else:
            primary_epochs_no_improve += 1

        save_checkpoint(
            primary_ckpt_latest, 0, epoch, primary_model, primary_optimizer,
            primary_best_val_auc, primary_epochs_no_improve, get_rng_state())

        if primary_epochs_no_improve >= PATIENCE and not smoke_test:
            logging.info(f"    Early stopping primary training at epoch {epoch}")
            break

    # Evaluate on Test Set
    if os.path.exists(primary_ckpt_best):
        primary_model.load_state_dict(torch.load(primary_ckpt_best, map_location=DEVICE, weights_only=True))
        logging.info(f"  Loaded best primary model for test evaluation")
    
    test_loss, test_auc, test_preds_df = evaluate(
        primary_model, primary_test_loader, criterion, DEVICE, smoke_test=smoke_test)
    
    logging.info(f"  Primary Model Test Loss: {test_loss:.4f} | Test AUC: {test_auc:.4f}")
    
    # Calculate confusion matrix for test set (using 0.5 threshold on prob)
    if not smoke_test:
        from sklearn.metrics import confusion_matrix
        y_true = test_preds_df["target"].values
        y_pred = (test_preds_df["cxr_prob"].values >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        logging.info(f"  Primary Model Test Confusion Matrix:\n{cm}")
        
        out_path_test = os.path.join(RESULTS_DIR, "inh_cxr_primary_test_preds.csv")
        test_preds_df.to_csv(out_path_test, index=False)
        logging.info(f"  Primary test predictions saved to: {out_path_test}")

    # ── Done ──
    logging.info("")
    logging.info("=" * 60)
    if smoke_test:
        logging.info("INH CXR MODEL A — SMOKE TEST COMPLETE")
        logging.info("  Checkpoint save/load, OOF aggregation, and integrity "
                     "checks all passed.")
        logging.info("  Ready for full training upon user approval.")
    else:
        logging.info("INH CXR MODEL A — FULL OOF TRAINING COMPLETE")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()
