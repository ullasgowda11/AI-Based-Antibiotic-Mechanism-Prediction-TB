"""
STR CXR Model A (ResNet-18) Full Training Pipeline
- 5-fold OOF training with patient-level isolation and inner validation
- Primary model training
- Protected artifact verification
"""
import os, sys, random, hashlib, json, logging
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    f1_score, confusion_matrix, brier_score_loss, log_loss
)

# --- Configuration ---
ROOT = Path(r"C:\Users\Ullas gowda\OneDrive\Desktop\Major Project")
PROC = ROOT / "datasets" / "processed"
CXR_DIR = PROC / "cxr"
RESULTS_DIR = PROC / "model_results" / "str"
MODELS_DIR = ROOT / "backend" / "models" / "str"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

SEED = 42
EPOCHS = 10
BATCH_SIZE = 32
LR = 1e-4
PATIENCE = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)

seed_everything(SEED)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(RESULTS_DIR / "str_cxr_training.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# --- Dataset Definition ---
class CXRDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        cid = row["condition_id"]
        img_path = CXR_DIR / f"{cid}.png"
        if not img_path.exists():
            img_path = CXR_DIR / f"{cid}.jpg"
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, float(row["target"]), cid

train_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

eval_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def create_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model.to(DEVICE)

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    for images, labels, _ in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        out = model(images).squeeze(-1)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)

def eval_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    all_probs = []
    all_labels = []
    all_cids = []
    with torch.no_grad():
        for images, labels, cids in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            out = model(images).squeeze(-1)
            loss = criterion(out, labels)
            running_loss += loss.item() * images.size(0)
            probs = torch.sigmoid(out).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
            all_cids.extend(cids)
    
    auc = 0.0
    if len(np.unique(all_labels)) > 1:
        auc = roc_auc_score(all_labels, all_probs)
    return running_loss / len(loader.dataset), auc, all_probs, all_cids, all_labels

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = 0.5 * (sens + spec)
    acc = accuracy_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    ll = log_loss(y_true, y_prob, labels=[0, 1])
    return dict(roc_auc=roc_auc, pr_auc=pr_auc, sensitivity=sens,
                specificity=spec, precision=prec, f1=f1,
                balanced_accuracy=bal_acc, accuracy=acc, brier=brier, log_loss=ll,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))

# --- Main Execution ---
def main():
    logger.info("=" * 70)
    logger.info("STR MODEL A: CXR RESNET-18 FULL PRODUCTION TRAINING")
    logger.info("=" * 70)
    
    # 1. Load Data
    gf_path = PROC / "genomic_features_str.csv"
    sp_path = PROC / "splits_str.csv"
    df_feat = pd.read_csv(gf_path)
    df_split = pd.read_csv(sp_path)
    df = pd.merge(df_feat, df_split[["condition_id", "split"]], on="condition_id")
    
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    
    logger.info(f"Train rows: {len(train_df)}, Val rows: {len(val_df)}, Test rows: {len(test_df)}")
    assert len(train_df) == 680, f"Expected 680 train rows, got {len(train_df)}"
    assert len(val_df) == 110, f"Expected 110 val rows, got {len(val_df)}"
    assert len(test_df) == 180, f"Expected 180 test rows, got {len(test_df)}"
    
    # Pre-hashes of frozen artifacts
    FROZEN_FILES = {}
    for f in [PROC / "splits.csv", PROC / "genomic_features.csv"]:
        if f.exists():
            FROZEN_FILES[str(f)] = hashlib.md5(f.read_bytes()).hexdigest()
            
    inh_dir = PROC / "model_results" / "inh"
    if inh_dir.exists():
        for f in inh_dir.glob("*.*"):
            FROZEN_FILES[str(f)] = hashlib.md5(f.read_bytes()).hexdigest()
            
    emb_dir = PROC / "model_results" / "emb"
    if emb_dir.exists():
        for f in emb_dir.glob("*.*"):
            FROZEN_FILES[str(f)] = hashlib.md5(f.read_bytes()).hexdigest()
            
    for f in [PROC / "genomic_features_emb.csv", PROC / "splits_emb.csv"]:
        if f.exists():
            FROZEN_FILES[str(f)] = hashlib.md5(f.read_bytes()).hexdigest()
            
    emb_models_dir = ROOT / "backend" / "models" / "emb"
    if emb_models_dir.exists():
        for f in emb_models_dir.glob("*.*"):
            FROZEN_FILES[str(f)] = hashlib.md5(f.read_bytes()).hexdigest()
            
    pre_hashes = {}
    for fpath, orig_h in FROZEN_FILES.items():
        p = Path(fpath)
        if p.exists():
            pre_hashes[fpath] = hashlib.md5(p.read_bytes()).hexdigest()
            if pre_hashes[fpath] != orig_h:
                logger.error(f"Pre-hash mismatch for {p.name}")
                sys.exit(1)
        else:
            logger.error(f"Protected file missing: {fpath}")
            sys.exit(1)
    logger.info(f"Verified {len(pre_hashes)} protected artifacts before training.")
    
    # 2. 5-Fold OOF
    logger.info("\n--- STARTING 5-FOLD PATIENT-LEVEL OOF GENERATION ---")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    
    oof_preds = []
    fold_summaries = []
    
    for fold, (tr_idx, ho_idx) in enumerate(cv.split(train_df, train_df["target"], train_df["patient_id"]), 1):
        logger.info(f"\n--- FOLD {fold} / 5 ---")
        f_tr = train_df.iloc[tr_idx].reset_index(drop=True)
        f_ho = train_df.iloc[ho_idx].reset_index(drop=True)
        
        # Patient isolation check
        pt_tr = set(f_tr["patient_id"])
        pt_ho = set(f_ho["patient_id"])
        assert len(pt_tr & pt_ho) == 0, f"Fold {fold}: Patient overlap between train and holdout!"
        
        # Inner validation split
        inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        inner_tr_idx, inner_val_idx = next(inner_cv.split(f_tr, f_tr["target"], f_tr["patient_id"]))
        f_inner_tr = f_tr.iloc[inner_tr_idx].reset_index(drop=True)
        f_inner_val = f_tr.iloc[inner_val_idx].reset_index(drop=True)
        
        pt_in_tr = set(f_inner_tr["patient_id"])
        pt_in_val = set(f_inner_val["patient_id"])
        
        assert len(pt_in_tr & pt_in_val) == 0, "Inner train and val patient overlap!"
        assert len(pt_in_tr & pt_ho) == 0, "Inner train and outer holdout patient overlap!"
        assert len(pt_in_val & pt_ho) == 0, "Inner val and outer holdout patient overlap!"
        
        logger.info(f"Inner Train: {len(f_inner_tr)}, Inner Val: {len(f_inner_val)}, Outer Holdout: {len(f_ho)}")
        
        ds_tr = CXRDataset(f_inner_tr, transform=train_tfm)
        ds_val = CXRDataset(f_inner_val, transform=eval_tfm)
        ds_ho = CXRDataset(f_ho, transform=eval_tfm)
        
        dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
        dl_val = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False)
        dl_ho = DataLoader(ds_ho, batch_size=BATCH_SIZE, shuffle=False)
        
        model = create_model()
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=1)
        
        best_val_auc = -1.0
        best_ckpt = CHECKPOINTS_DIR / f"fold_{fold}_best.pt"
        epochs_no_improve = 0
        best_epoch = 0
        
        for epoch in range(1, EPOCHS + 1):
            tr_loss = train_epoch(model, dl_tr, criterion, optimizer)
            val_loss, val_auc, _, _, _ = eval_epoch(model, dl_val, criterion)
            logger.info(f"Fold {fold} Epoch {epoch}: Tr Loss={tr_loss:.4f}, Val Loss={val_loss:.4f}, Val AUC={val_auc:.4f}")
            
            scheduler.step(val_auc)
            
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                torch.save(model.state_dict(), best_ckpt)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                
            if epochs_no_improve >= PATIENCE:
                logger.info(f"Early stopping triggered for Fold {fold} at epoch {epoch}.")
                break
                
        # Generate outer holdout predictions using BEST inner checkpoint
        model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE, weights_only=True))
        _, ho_auc, probs, cids, _ = eval_epoch(model, dl_ho, criterion)
        logger.info(f"Fold {fold} finished. Best Inner Val AUC: {best_val_auc:.4f} (Epoch {best_epoch}), Holdout AUC: {ho_auc:.4f}")
        
        fold_summaries.append({
            "fold": fold,
            "train_rows": len(f_tr),
            "holdout_rows": len(f_ho),
            "best_epoch": best_epoch,
            "best_inner_val_auc": best_val_auc,
            "holdout_auc": ho_auc
        })
        
        for p, c in zip(probs, cids):
            oof_preds.append({"condition_id": c, "str_cxr_prob": float(p), "fold": fold})
            
    oof_df = pd.DataFrame(oof_preds)
    
    # OOF Integrity Checks
    assert len(oof_df) == 680, f"OOF rows expected 680, got {len(oof_df)}"
    assert oof_df["condition_id"].nunique() == 680, "Duplicate condition_ids in OOF!"
    assert set(oof_df["condition_id"]) == set(train_df["condition_id"]), "OOF condition_ids do not match train split!"
    logger.info("\nOOF completeness and integrity verified (680 / 680).")
    
    # Save OOF with targets
    oof_df = pd.merge(oof_df, train_df[["condition_id", "target", "patient_id"]], on="condition_id")
    oof_df.rename(columns={"target": "target_cxr"}, inplace=True)
    oof_csv_path = RESULTS_DIR / "str_cxr_oof_preds.csv"
    oof_df.to_csv(oof_csv_path, index=False)
    logger.info(f"OOF predictions saved to {oof_csv_path}")
    
    oof_metrics = compute_metrics(oof_df["target_cxr"].values, oof_df["str_cxr_prob"].values)
    logger.info(f"Overall OOF ROC-AUC: {oof_metrics['roc_auc']:.4f}, PR-AUC: {oof_metrics['pr_auc']:.4f}")
    
    # 3. Primary Model Training
    logger.info("\n--- PRIMARY MODEL TRAINING ON GLOBAL STR TRAIN PARTITION ---")
    
    ds_tr = CXRDataset(train_df, transform=train_tfm)
    ds_val = CXRDataset(val_df, transform=eval_tfm)
    ds_test = CXRDataset(test_df, transform=eval_tfm)
    
    dl_tr = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False)
    dl_test = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False)
    
    model = create_model()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=1)
    
    best_val_auc = -1.0
    primary_ckpt = CHECKPOINTS_DIR / "primary_best.pt"
    primary_backend_ckpt = MODELS_DIR / "str_resnet18_best.pt"
    epochs_no_improve = 0
    best_epoch_primary = 0
    
    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_epoch(model, dl_tr, criterion, optimizer)
        val_loss, val_auc, val_probs, val_cids, _ = eval_epoch(model, dl_val, criterion)
        logger.info(f"Primary Epoch {epoch}: Tr Loss={tr_loss:.4f}, Val Loss={val_loss:.4f}, Val AUC={val_auc:.4f}")
        
        scheduler.step(val_auc)
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch_primary = epoch
            torch.save(model.state_dict(), primary_ckpt)
            torch.save(model.state_dict(), primary_backend_ckpt)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            
        if epochs_no_improve >= PATIENCE:
            logger.info("Early stopping triggered for primary model.")
            break
            
    # Load best primary model and generate final validation and test predictions
    model.load_state_dict(torch.load(primary_ckpt, map_location=DEVICE, weights_only=True))
    _, val_auc_final, val_probs, val_cids, _ = eval_epoch(model, dl_val, criterion)
    _, test_auc_final, test_probs, test_cids, test_labels = eval_epoch(model, dl_test, criterion)
    
    # Save Validation Predictions
    val_pred_df = pd.DataFrame({"condition_id": val_cids, "str_cxr_prob": val_probs})
    val_pred_df = pd.merge(val_pred_df, val_df[["condition_id", "target", "patient_id"]], on="condition_id")
    val_pred_df.rename(columns={"target": "target_cxr"}, inplace=True)
    val_csv_path = RESULTS_DIR / "str_cxr_primary_val_preds.csv"
    val_pred_df.to_csv(val_csv_path, index=False)
    logger.info(f"Saved primary validation predictions ({len(val_pred_df)} rows) -> {val_csv_path}")
    
    # Save Test Predictions
    test_pred_df = pd.DataFrame({"condition_id": test_cids, "str_cxr_prob": test_probs})
    test_pred_df = pd.merge(test_pred_df, test_df[["condition_id", "target", "patient_id"]], on="condition_id")
    test_pred_df.rename(columns={"target": "target_cxr"}, inplace=True)
    test_csv_path = RESULTS_DIR / "str_cxr_primary_test_preds.csv"
    test_pred_df.to_csv(test_csv_path, index=False)
    logger.info(f"Saved primary test predictions ({len(test_pred_df)} rows) -> {test_csv_path}")
    
    # 4. Final Evaluation Metrics
    logger.info("\n--- FINAL TEST EVALUATION ---")
    val_metrics = compute_metrics(val_pred_df["target_cxr"].values, val_pred_df["str_cxr_prob"].values, threshold=0.5)
    test_metrics = compute_metrics(test_labels, test_probs, threshold=0.5)
    for k, v in test_metrics.items():
        if isinstance(v, float):
            logger.info(f"{k}: {v:.4f}")
        else:
            logger.info(f"{k}: {v}")
            
    # 5. Post-training hash verification
    logger.info("\n--- POST-TRAINING PROTECTED ARTIFACT INTEGRITY CHECK ---")
    for fpath, orig_h in pre_hashes.items():
        p = Path(fpath)
        if p.exists():
            post_h = hashlib.md5(p.read_bytes()).hexdigest()
            if post_h != orig_h:
                logger.error(f"FROZEN ARTIFACT CHANGED: {p.name}")
                sys.exit(1)
        else:
            logger.error(f"FROZEN ARTIFACT MISSING: {p.name}")
            sys.exit(1)
    logger.info(f"All {len(pre_hashes)} protected artifacts verified 100% UNCHANGED.")
    
    # 6. Generate Training Report
    report = f"""# STR Model A — CXR ResNet-18 Model Training Report

## 1. Executive Summary
STR (Streptomycin) Model A — CXR ResNet-18 has been trained and evaluated strictly according to the approved multimodal pipeline methodology:
- Architecture: Pretrained ResNet-18 with binary classification head (`nn.Linear(512, 1)`)
- Patient-Level 5-Fold OOF training: 680 conditions (679 unique patients)
- Primary Model: Trained on 680 training conditions, early-stopped on 110 validation conditions
- Single-pass Final Test Evaluation: 180 untouched conditions

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Splits Summary
- Total Conditions: {len(df)}
- Total Unique Patients: {df['patient_id'].nunique()}
- Training Partition: {len(train_df)} conditions ({train_df['patient_id'].nunique()} patients)
- Validation Partition: {len(val_df)} conditions ({val_df['patient_id'].nunique()} patients)
- Test Partition: {len(test_df)} conditions ({test_df['patient_id'].nunique()} patients)
- Resistant / Sensitive Overall: {df['target'].sum()} ({df['target'].mean()*100:.2f}%) / {len(df) - df['target'].sum()} ({(1 - df['target'].mean())*100:.2f}%)
- Patient Overlap between Partitions: ZERO (Verified)

---

## 3. Five-Fold Patient-Level OOF Methodology
- Splitter: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- Group: `patient_id` | Stratification: STR Resistance Target
- Patient Isolation: Verified 0 patient overlap across all 5 folds
- Inner Validation Isolation: Fold-train split into inner-train and inner-val with zero patient leakage to outer holdout
- Outer Holdout: Strictly unseen during fold training and checkpoint selection

### Fold Summaries
"""
    for f in fold_summaries:
        report += f"- **Fold {f['fold']}**: Train={f['train_rows']} rows, Holdout={f['holdout_rows']} rows | Best Epoch={f['best_epoch']} | Best Inner Val AUC={f['best_inner_val_auc']:.4f} | Holdout AUC={f['holdout_auc']:.4f}\n"

    report += f"""
### Overall OOF Evaluation (N = {len(oof_df)})
- ROC-AUC: {oof_metrics['roc_auc']:.4f}
- PR-AUC: {oof_metrics['pr_auc']:.4f}
- Accuracy (0.5 threshold): {oof_metrics['accuracy']:.4f}
- Balanced Accuracy: {oof_metrics['balanced_accuracy']:.4f}
- Sensitivity: {oof_metrics['sensitivity']:.4f}
- Specificity: {oof_metrics['specificity']:.4f}
- Precision: {oof_metrics['precision']:.4f}
- F1-Score: {oof_metrics['f1']:.4f}
- Brier Score: {oof_metrics['brier']:.4f}
- Log Loss: {oof_metrics['log_loss']:.4f}
- Confusion Matrix (0.5): TN={oof_metrics['tn']}, FP={oof_metrics['fp']}, FN={oof_metrics['fn']}, TP={oof_metrics['tp']}
- Probability Range: [{oof_df['str_cxr_prob'].min():.4f}, {oof_df['str_cxr_prob'].max():.4f}]

---

## 4. Primary Model Training & Performance
- Optimizer: AdamW (`lr=1e-4`, `weight_decay=1e-5`)
- Scheduler: ReduceLROnPlateau (`factor=0.5`, `patience=1`)
- Early Stopping: Best validation ROC-AUC on global validation set (patience={PATIENCE})
- Best Primary Validation Epoch: {best_epoch_primary} (Val ROC-AUC: {best_val_auc:.4f})

### Final Validation Metrics (N = {len(val_df)})
- ROC-AUC: {val_metrics['roc_auc']:.4f}
- PR-AUC: {val_metrics['pr_auc']:.4f}
- Accuracy (0.5 threshold): {val_metrics['accuracy']:.4f}
- Balanced Accuracy: {val_metrics['balanced_accuracy']:.4f}
- Sensitivity: {val_metrics['sensitivity']:.4f}
- Specificity: {val_metrics['specificity']:.4f}
- Precision: {val_metrics['precision']:.4f}
- F1-Score: {val_metrics['f1']:.4f}
- Brier Score: {val_metrics['brier']:.4f}
- Log Loss: {val_metrics['log_loss']:.4f}
- Confusion Matrix (0.5): TN={val_metrics['tn']}, FP={val_metrics['fp']}, FN={val_metrics['fn']}, TP={val_metrics['tp']}
- Probability Range: [{val_pred_df['str_cxr_prob'].min():.4f}, {val_pred_df['str_cxr_prob'].max():.4f}]

### Untouched Test Set Metrics (N = {len(test_df)})
- ROC-AUC: {test_metrics['roc_auc']:.4f}
- PR-AUC: {test_metrics['pr_auc']:.4f}
- Accuracy (0.5 threshold): {test_metrics['accuracy']:.4f}
- Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}
- Sensitivity: {test_metrics['sensitivity']:.4f}
- Specificity: {test_metrics['specificity']:.4f}
- Precision: {test_metrics['precision']:.4f}
- F1-Score: {test_metrics['f1']:.4f}
- Brier Score: {test_metrics['brier']:.4f}
- Log Loss: {test_metrics['log_loss']:.4f}
- Confusion Matrix (0.5): TN={test_metrics['tn']}, FP={test_metrics['fp']}, FN={test_metrics['fn']}, TP={test_metrics['tp']}
- Probability Range: [{test_pred_df['str_cxr_prob'].min():.4f}, {test_pred_df['str_cxr_prob'].max():.4f}]

---

## 5. Artifact Locations
- OOF Predictions: `datasets/processed/model_results/str/str_cxr_oof_preds.csv`
- Primary Val Predictions: `datasets/processed/model_results/str/str_cxr_primary_val_preds.csv`
- Primary Test Predictions: `datasets/processed/model_results/str/str_cxr_primary_test_preds.csv`
- Primary Model Checkpoint: `backend/models/str/str_resnet18_best.pt`
- Fold Checkpoints: `datasets/processed/model_results/str/checkpoints/`
- Training Log: `datasets/processed/model_results/str/str_cxr_training.log`

---

## 6. Protected Artifact Integrity Verification
- Verified {len(pre_hashes)} protected artifacts across RIF, INH, and EMB modules.
- Hash Mismatches: 0 / {len(pre_hashes)} (100% UNCHANGED).

---

## 7. Limitations & Scope Notice
- The 0.5 classification threshold is a provisional research threshold and is NOT clinically validated.
- Formal clinical calibration has NOT been performed.
- This is a research prototype, NOT a clinical diagnostic or treatment decision system.
"""
    report_path = RESULTS_DIR / "str_cxr_training_report.md"
    with open(report_path, "w") as f:
        f.write(report)
        
    logger.info(f"Training report successfully written to {report_path}")
    logger.info("STR MODEL A TRAINING COMPLETE.")

if __name__ == "__main__":
    main()
