"""
STR (Streptomycin) — Pre-training verification and CXR Model A smoke test.
Steps 1-4: Dataset, split, and CXR coverage verification.
Steps 5-10: Smoke test with frozen artifact protection.
"""
import os, sys, random, hashlib, json, logging
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

ROOT = Path(r"C:\Users\Ullas gowda\OneDrive\Desktop\Major Project")
PROC = ROOT / "datasets" / "processed"
CXR_DIR = PROC / "cxr"
RESULTS_DIR = PROC / "model_results" / "str"
MODELS_DIR = ROOT / "backend" / "models" / "str"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"

passed = 0
failed = 0
check_log = []

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        msg = f"  [PASS] {name}"
        print(msg)
        check_log.append((name, "PASS", detail))
    else:
        failed += 1
        msg = f"  [FAIL] {name} -- {detail}"
        print(msg)
        check_log.append((name, "FAIL", detail))

# ============================================================
print("=" * 70)
print("STEP 1 & 2: STR DATASET VERIFICATION")
print("=" * 70)

gf_path = PROC / "genomic_features_str.csv"
sp_path = PROC / "splits_str.csv"

check("genomic_features_str.csv exists", gf_path.exists())
check("splits_str.csv exists", sp_path.exists())

if not (gf_path.exists() and sp_path.exists()):
    print("CRITICAL: STR dataset files missing. STOPPING.")
    sys.exit(1)

df_feat = pd.read_csv(gf_path)
df_split = pd.read_csv(sp_path)

check("condition_id not null (features)", df_feat["condition_id"].notna().all())
check("patient_id not null (features)", df_feat["patient_id"].notna().all())
check("condition_id not null (splits)", df_split["condition_id"].notna().all())
check("patient_id not null (splits)", df_split["patient_id"].notna().all())

df = pd.merge(df_feat, df_split[["condition_id", "split"]], on="condition_id")

check("Total STR conditions = 970", len(df) == 970, f"got {len(df)}")
check("Unique STR patients = 969", df["patient_id"].nunique() == 969, f"got {df['patient_id'].nunique()}")

# Target verification
check("Target column exists", "target" in df.columns)
check("Target values are 0 or 1", df["target"].isin([0, 1]).all())
r_count = (df["target"] == 1).sum()
s_count = (df["target"] == 0).sum()
check("Resistant = 604", r_count == 604, f"got {r_count}")
check("Sensitive = 366", s_count == 366, f"got {s_count}")

# Feature verification
PREDICTOR_FEATURES = [
    "lin_Conflicting","lin_La1","lin_La2","lin_lineage2","lin_lineage2;lineage4",
    "lin_lineage3","lin_lineage4","n_genomic_specimens","n_sequencing_runs",
    "sex_Female","sex_Male","age_of_onset","mut_gene_katg","mut_gene_rpob",
    "mut_gene_embb","mut_gene_rpsl","mut_gene_pnca","mut_gene_fabg1","mut_gene_gyra",
    "mut_gene_rrs","mut_gene_eis","mut_gene_etha","mut_gene_emba","mut_gene_gid",
    "mut_gene_rpoc","mut_gene_inha","mut_gene_alr","mut_gene_gyrb","mut_gene_folc",
    "mut_gene_thyx","mut_gene_tlya","mut_gene_thya","mut_gene_ahpc","mut_gene_ald",
    "mut_gene_ddn","mut_gene_rplc"
]
check("36 predictor features present", all(c in df.columns for c in PREDICTOR_FEATURES))
leak_cols = [c for c in PREDICTOR_FEATURES if "dst" in c.lower() or "wgs" in c.lower() or c == "target"]
check("No leakage fields in predictors", len(leak_cols) == 0, str(leak_cols))

missing_count = sum(df[col].isna().sum() for col in PREDICTOR_FEATURES)
inf_count = sum(np.isinf(df[col]).sum() for col in PREDICTOR_FEATURES if df[col].dtype in [np.float64, np.float32])
check(f"No missing predictor values ({missing_count})", missing_count == 0)
check(f"No infinite predictor values ({inf_count})", inf_count == 0)

# ============================================================
print("\n" + "=" * 70)
print("STEP 3: STR SPLIT VERIFICATION")
print("=" * 70)

tr_mask = df["split"] == "train"
va_mask = df["split"] == "validation"
te_mask = df["split"] == "test"

check("Train conditions = 680", tr_mask.sum() == 680, f"got {tr_mask.sum()}")
check("Validation conditions = 110", va_mask.sum() == 110, f"got {va_mask.sum()}")
check("Test conditions = 180", te_mask.sum() == 180, f"got {te_mask.sum()}")

train_pids = set(df[tr_mask]["patient_id"])
val_pids = set(df[va_mask]["patient_id"])
test_pids = set(df[te_mask]["patient_id"])

check("Train patients = 679", len(train_pids) == 679, f"got {len(train_pids)}")
check("Val patients = 110", len(val_pids) == 110, f"got {len(val_pids)}")
check("Test patients = 180", len(test_pids) == 180, f"got {len(test_pids)}")

check("Train-Val patient overlap = 0", len(train_pids & val_pids) == 0)
check("Train-Test patient overlap = 0", len(train_pids & test_pids) == 0)
check("Val-Test patient overlap = 0", len(val_pids & test_pids) == 0)

# Class distribution
tr_r = df[tr_mask & (df["target"]==1)].shape[0]
tr_s = df[tr_mask & (df["target"]==0)].shape[0]
va_r = df[va_mask & (df["target"]==1)].shape[0]
va_s = df[va_mask & (df["target"]==0)].shape[0]
te_r = df[te_mask & (df["target"]==1)].shape[0]
te_s = df[te_mask & (df["target"]==0)].shape[0]

print(f"  Train: R={tr_r}, S={tr_s} | Val: R={va_r}, S={va_s} | Test: R={te_r}, S={te_s}")

# ============================================================
print("\n" + "=" * 70)
print("STEP 4: CXR COVERAGE VERIFICATION")
print("=" * 70)

missing_cxr = []
for _, row in df.iterrows():
    cid = row["condition_id"]
    img_path = CXR_DIR / f"{cid}.png"
    if not img_path.exists():
        img_path = CXR_DIR / f"{cid}.jpg"
    if not img_path.exists():
        missing_cxr.append(cid)

check(f"All 970 STR CXR images exist (missing={len(missing_cxr)})", len(missing_cxr) == 0,
      f"Missing: {missing_cxr[:10]}..." if missing_cxr else "")

# ============================================================
print("\n" + "=" * 70)
print("STEP 5: CREATE STR DIRECTORIES")
print("=" * 70)

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
print(f"  Created: {MODELS_DIR}")
print(f"  Created: {RESULTS_DIR}")
print(f"  Created: {CHECKPOINTS_DIR}")

# ============================================================
print("\n" + "=" * 70)
print("STEP 6: RECORD PROTECTED ARTIFACT HASHES (RIF, INH, EMB)")
print("=" * 70)

FROZEN_FILES = {}

# RIF files
for f in [PROC / "splits.csv", PROC / "genomic_features.csv"]:
    if f.exists():
        FROZEN_FILES[str(f)] = hashlib.md5(f.read_bytes()).hexdigest()

# INH files
inh_dir = PROC / "model_results" / "inh"
if inh_dir.exists():
    for f in inh_dir.glob("*.*"):
        FROZEN_FILES[str(f)] = hashlib.md5(f.read_bytes()).hexdigest()

# EMB files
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
        h = hashlib.md5(p.read_bytes()).hexdigest()
        pre_hashes[fpath] = h
        check(f"Pre-hash verified: {p.name}", h == orig_h)
    else:
        check(f"Pre-hash file exists: {p.name}", False, "File missing")

print(f"  Total protected artifacts snapshotted: {len(pre_hashes)}")

# ============================================================
# Only proceed to smoke test if dataset checks passed
if failed > 0:
    print(f"\n{'='*70}")
    print(f"STOPPING: {failed} checks failed before smoke test.")
    print(f"{'='*70}")
    sys.exit(1)

print("\n" + "=" * 70)
print("STEP 7: STR CXR MODEL A SMOKE TEST & OOF VERIFICATION")
print("=" * 70)

DEVICE = torch.device("cpu")
print(f"  Device: {DEVICE}")

train_df = df[tr_mask].reset_index(drop=True)

# --- CXR Dataset ---
class CXRDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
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
        return img, row["target"], cid

train_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
eval_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- OOF fold setup ---
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
print("\n  --- OOF 5-Fold StratifiedGroupKFold Verification ---")
for fold, (tr_idx, val_idx) in enumerate(cv.split(train_df, train_df["target"], train_df["patient_id"]), 1):
    f_tr = train_df.iloc[tr_idx]
    f_ho = train_df.iloc[val_idx]
    pt_tr = set(f_tr["patient_id"])
    pt_ho = set(f_ho["patient_id"])
    overlap = len(pt_tr & pt_ho)
    check(f"Fold {fold}: patient overlap = 0", overlap == 0, f"overlap={overlap}")
    print(f"    Fold {fold}: train={len(f_tr)} ({len(pt_tr)} patients), holdout={len(f_ho)} ({len(pt_ho)} patients)")

    if fold == 1:
        # Create inner validation from fold-train
        inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        inner_tr_idx, inner_val_idx = next(inner_cv.split(f_tr, f_tr["target"], f_tr["patient_id"]))
        f_inner_tr = f_tr.iloc[inner_tr_idx].reset_index(drop=True)
        f_inner_val = f_tr.iloc[inner_val_idx].reset_index(drop=True)

        inner_pt_tr = set(f_inner_tr["patient_id"])
        inner_pt_val = set(f_inner_val["patient_id"])
        inner_pt_ho = set(f_ho["patient_id"])
        check("Inner-train vs inner-val patient overlap = 0", len(inner_pt_tr & inner_pt_val) == 0)
        check("Inner-train vs outer-holdout patient overlap = 0", len(inner_pt_tr & inner_pt_ho) == 0)
        check("Inner-val vs outer-holdout patient overlap = 0", len(inner_pt_val & inner_pt_ho) == 0)

        print(f"    Inner-train: {len(f_inner_tr)}, Inner-val: {len(f_inner_val)}, Outer-holdout: {len(f_ho)}")

        # Create model
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 1)
        model = model.to(DEVICE)

        # Create data loaders (small subset for smoke test)
        smoke_tr = f_inner_tr.head(16)
        smoke_val = f_inner_val.head(8)
        smoke_ho = f_ho.head(8)

        ds_tr = CXRDataset(smoke_tr, transform=train_tfm)
        ds_val = CXRDataset(smoke_val, transform=eval_tfm)
        ds_ho = CXRDataset(smoke_ho, transform=eval_tfm)

        loader_tr = DataLoader(ds_tr, batch_size=8, shuffle=True)
        loader_val = DataLoader(ds_val, batch_size=8, shuffle=False)
        loader_ho = DataLoader(ds_ho, batch_size=8, shuffle=False)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        # Run 1 training batch
        model.train()
        for imgs, targets, _ in loader_tr:
            imgs = imgs.to(DEVICE)
            targets = targets.float().unsqueeze(1).to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            break
        print(f"    Smoke train step 1 loss: {loss.item():.4f}")
        check("Smoke training step executed successfully", loss.item() > 0)

        # Run 1 eval batch
        model.eval()
        val_preds = []
        with torch.no_grad():
            for imgs, targets, cids in loader_val:
                imgs = imgs.to(DEVICE)
                preds = torch.sigmoid(model(imgs)).cpu().numpy().flatten()
                val_preds.extend(preds)
        print(f"    Smoke val predictions count: {len(val_preds)}")
        check("Smoke eval step executed successfully", len(val_preds) == len(smoke_val))

        # Run outer holdout inference
        ho_preds = []
        with torch.no_grad():
            for imgs, targets, cids in loader_ho:
                imgs = imgs.to(DEVICE)
                preds = torch.sigmoid(model(imgs)).cpu().numpy().flatten()
                ho_preds.extend(preds)
        check("Smoke holdout inference executed successfully", len(ho_preds) == len(smoke_ho))

        # Test save & reload checkpoint
        smoke_ckpt_path = CHECKPOINTS_DIR / "smoke_test_model_fold_1.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "fold": fold,
            "loss": loss.item()
        }, smoke_ckpt_path)
        check("Smoke checkpoint saved", smoke_ckpt_path.exists())

        loaded_ckpt = torch.load(smoke_ckpt_path, map_location=DEVICE, weights_only=True)
        check("Smoke checkpoint reloaded", "model_state_dict" in loaded_ckpt)

        # Save dummy OOF predictions for verification
        oof_smoke_df = pd.DataFrame({
            "condition_id": smoke_ho["condition_id"],
            "str_cxr_prob": ho_preds,
            "target": smoke_ho["target"]
        })
        oof_smoke_path = RESULTS_DIR / "str_cxr_oof_preds_SMOKE_TEST.csv"
        oof_smoke_df.to_csv(oof_smoke_path, index=False)
        check("Smoke OOF file created", oof_smoke_path.exists())

# ============================================================
print("\n" + "=" * 70)
print("STEP 8: POST-EXECUTION FROZEN ARTIFACT HASH CHECK")
print("=" * 70)

post_mismatches = 0
for fpath, orig_h in pre_hashes.items():
    p = Path(fpath)
    if not p.exists():
        check(f"Post-check: {p.name} exists", False, "File missing")
        post_mismatches += 1
    else:
        h = hashlib.md5(p.read_bytes()).hexdigest()
        ok = (h == orig_h)
        if not ok:
            post_mismatches += 1
        check(f"Post-check: {p.name} unchanged", ok)

check("Zero frozen artifacts modified", post_mismatches == 0, f"mismatches={post_mismatches}")

# ============================================================
print("\n" + "=" * 70)
print("SMOKE TEST SUMMARY")
print("=" * 70)
print(f"TOTAL CHECKS: {passed + failed}")
print(f"PASSED: {passed}")
print(f"FAILED: {failed}")
print("=" * 70)

if failed > 0:
    print(f"FAILED: {failed} checks failed. See details above.")
    sys.exit(1)
else:
    print("ALL STR SMOKE TEST CHECKS PASSED SUCCESSFULLY.")
