"""
EXP-01 FINAL TEST EVALUATION ONLY
Loads the best ResNet-18 checkpoint (Epoch 13, Val AUC=0.7669)
and runs inference on train/val/test splits.
Does NOT retrain. Does NOT modify the checkpoint.
"""
import os
import sys
import random
import logging
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    f1_score, precision_score, recall_score, confusion_matrix
)

# ── Paths ──────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)

SPLITS_PATH    = os.path.join(ROOT, "datasets", "processed", "splits.csv")
IMG_DIR        = os.path.join(ROOT, "datasets", "processed", "cxr")
CHECKPOINT     = os.path.join(BASE, "models", "checkpoints", "exp01_resnet18_best.pt")
OUT_PREDS      = os.path.join(ROOT, "datasets", "processed", "model_predictions", "exp01_cxr_preds.csv")
LOG_FILE       = os.path.join(BASE, "logs", "exp01_test_eval.log")

os.makedirs(os.path.join(ROOT, "datasets", "processed", "model_predictions"), exist_ok=True)
os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)

# ── Logging ─────────────────────────────────────────────────────────────
logging.basicConfig(
    filename=LOG_FILE,
    filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler(sys.stdout)
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

# ── Reproducibility ──────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Dataset ──────────────────────────────────────────────────────────────
class CXRDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        cond_id = row["condition_id"]
        label = 1.0 if row["dst_pheno_rifampicin"] == "R" else 0.0
        img_path = os.path.join(self.img_dir, f"{cond_id}.png")
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32), cond_id

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ── Metrics helper ───────────────────────────────────────────────────────
def compute_all_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    roc_auc  = roc_auc_score(y_true, y_prob)
    pr_auc   = average_precision_score(y_true, y_prob)
    sens     = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec     = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec     = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1       = f1_score(y_true, y_pred, zero_division=0)
    bal_acc  = 0.5 * (sens + spec)
    acc      = accuracy_score(y_true, y_pred)
    return dict(
        roc_auc=roc_auc, pr_auc=pr_auc,
        sensitivity=sens, specificity=spec, precision=prec,
        f1=f1, balanced_accuracy=bal_acc, accuracy=acc,
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn)
    )

def log_metrics(label, m):
    logging.info(f"\n{'='*56}")
    logging.info(f"  {label}")
    logging.info(f"{'='*56}")
    logging.info(f"  Accuracy          : {m['accuracy']:.4f}")
    logging.info(f"  Balanced Accuracy : {m['balanced_accuracy']:.4f}")
    logging.info(f"  Precision         : {m['precision']:.4f}")
    logging.info(f"  Sensitivity/Recall: {m['sensitivity']:.4f}")
    logging.info(f"  Specificity       : {m['specificity']:.4f}")
    logging.info(f"  F1-Score          : {m['f1']:.4f}")
    logging.info(f"  ROC-AUC           : {m['roc_auc']:.4f}")
    logging.info(f"  PR-AUC            : {m['pr_auc']:.4f}")
    logging.info(f"  Confusion Matrix  :")
    logging.info(f"    TN={m['tn']}  FP={m['fp']}")
    logging.info(f"    FN={m['fn']}  TP={m['tp']}")

# ── Main ─────────────────────────────────────────────────────────────────
def main():
    logging.info("="*56)
    logging.info("EXP-01 FINAL TEST EVALUATION (NO RETRAINING)")
    logging.info(f"Device : {DEVICE}")
    logging.info(f"Checkpoint: {CHECKPOINT}")
    logging.info("="*56)

    assert os.path.exists(CHECKPOINT), f"Checkpoint not found: {CHECKPOINT}"

    # Load splits
    df_splits = pd.read_csv(SPLITS_PATH)
    train_df = df_splits[df_splits["split"] == "train"]
    val_df   = df_splits[df_splits["split"] == "validation"]
    test_df  = df_splits[df_splits["split"] == "test"]

    logging.info(f"Split sizes — Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # Build dataloaders
    train_ds = CXRDataset(train_df, IMG_DIR, eval_transform)
    val_ds   = CXRDataset(val_df,   IMG_DIR, eval_transform)
    test_ds  = CXRDataset(test_df,  IMG_DIR, eval_transform)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=False, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=0)

    # Build model and load checkpoint
    model = models.resnet18(weights=None)   # no re-download; we load from checkpoint
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(num_ftrs, 1))
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()
    logging.info("Checkpoint loaded successfully. Running inference...")

    # Inference helper
    def infer(loader):
        probs_all, targets_all, conds_all = [], [], []
        with torch.no_grad():
            for images, labels, cond_ids in loader:
                images = images.to(DEVICE)
                outputs = model(images).squeeze(-1)
                probs = torch.sigmoid(outputs).cpu().numpy()
                probs_all.extend(probs)
                targets_all.extend(labels.numpy())
                conds_all.extend(cond_ids)
        return np.array(probs_all), np.array(targets_all), conds_all

    tr_prob, tr_tgt, tr_cid = infer(train_loader)
    va_prob, va_tgt, va_cid = infer(val_loader)
    te_prob, te_tgt, te_cid = infer(test_loader)

    # Metrics
    m_train = compute_all_metrics(tr_tgt, tr_prob)
    m_val   = compute_all_metrics(va_tgt, va_prob)
    m_test  = compute_all_metrics(te_tgt, te_prob)

    log_metrics("TRAIN METRICS (N=1598)", m_train)
    log_metrics("VALIDATION METRICS (N=229)", m_val)
    log_metrics("*** FINAL TEST METRICS (N=457) ***", m_test)

    # Save predictions CSV
    def make_df(cids, tgts, probs, split_name, df_meta):
        out = pd.DataFrame({
            "condition_id": cids,
            "target": tgts,
            "cxr_prob": probs,
            "split": split_name
        })
        out = pd.merge(
            df_meta[["condition_id", "patient_id", "dst_pheno_rifampicin"]],
            out, on="condition_id"
        )
        return out

    df_tr = make_df(tr_cid, tr_tgt, tr_prob, "train",      train_df)
    df_va = make_df(va_cid, va_tgt, va_prob, "validation",  val_df)
    df_te = make_df(te_cid, te_tgt, te_prob, "test",        test_df)
    all_preds = pd.concat([df_tr, df_va, df_te], ignore_index=True)
    all_preds.to_csv(OUT_PREDS, index=False)
    logging.info(f"\nPredictions saved: {OUT_PREDS}")
    logging.info(f"Total rows: {len(all_preds)}")

    logging.info("\n" + "="*56)
    logging.info("EXP-01 FINAL TEST SUMMARY")
    logging.info("="*56)
    logging.info(f"  ROC-AUC          : {m_test['roc_auc']:.4f}")
    logging.info(f"  PR-AUC           : {m_test['pr_auc']:.4f}")
    logging.info(f"  Accuracy         : {m_test['accuracy']:.4f}")
    logging.info(f"  Balanced Accuracy: {m_test['balanced_accuracy']:.4f}")
    logging.info(f"  F1               : {m_test['f1']:.4f}")
    logging.info(f"  Sensitivity      : {m_test['sensitivity']:.4f}")
    logging.info(f"  Specificity      : {m_test['specificity']:.4f}")
    logging.info(f"  Precision        : {m_test['precision']:.4f}")
    logging.info(f"  TN={m_test['tn']} FP={m_test['fp']} FN={m_test['fn']} TP={m_test['tp']}")
    logging.info("EXP-01 EVALUATION COMPLETE")

if __name__ == "__main__":
    main()
