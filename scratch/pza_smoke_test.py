"""
PZA (Pyrazinamide) — Pre-training verification and CXR Model A smoke test.
Steps 1-4: Dataset, features, splits, and CXR coverage verification.
Steps 5-10: Smoke test with frozen artifact protection (RIF, INH, EMB, STR).
"""
import os, sys, random, hashlib, json, logging
from datetime import datetime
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

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

ROOT = Path(r"C:\Users\Ullas gowda\OneDrive\Desktop\Major Project")
PROC = ROOT / "datasets" / "processed"
CXR_DIR = PROC / "cxr"
RESULTS_DIR = PROC / "model_results" / "pza"
MODELS_DIR = ROOT / "backend" / "models" / "pza"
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
print("STEP 1: PZA DATASET VERIFICATION & CLASS COUNTS")
print("=" * 70)

gf_path = PROC / "genomic_features_pza.csv"
sp_path = PROC / "splits_pza.csv"

check("genomic_features_pza.csv exists", gf_path.exists())
check("splits_pza.csv exists", sp_path.exists())

if not (gf_path.exists() and sp_path.exists()):
    print("CRITICAL: PZA dataset files missing. STOPPING.")
    sys.exit(1)

df_feat = pd.read_csv(gf_path)
df_split = pd.read_csv(sp_path)

check("condition_id not null (features)", df_feat["condition_id"].notna().all())
check("patient_id not null (features)", df_feat["patient_id"].notna().all())
check("condition_id not null (splits)", df_split["condition_id"].notna().all())
check("patient_id not null (splits)", df_split["patient_id"].notna().all())

df = pd.merge(df_feat, df_split[["condition_id", "split"]], on="condition_id")

check("Total PZA conditions = 906", len(df) == 906, f"got {len(df)}")
check("Unique PZA patients = 906", df["patient_id"].nunique() == 906, f"got {df['patient_id'].nunique()}")

# Target verification
check("Target column exists", "target" in df.columns)
check("Target values are 0 or 1", df["target"].isin([0, 1]).all())
r_count = (df["target"] == 1).sum()
s_count = (df["target"] == 0).sum()
check("Resistant = 409", r_count == 409, f"got {r_count}")
check("Sensitive = 497", s_count == 497, f"got {s_count}")

# ============================================================
print("\n" + "=" * 70)
print("STEP 2: 36 GENOMIC PREDICTOR FEATURES & LEAKAGE CHECKS")
print("=" * 70)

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

check("Exactly 36 approved predictor features defined", len(PREDICTOR_FEATURES) == 36)
check("All 36 predictor features present in dataset", all(c in df.columns for c in PREDICTOR_FEATURES))

# Genomic feature set without meta columns
extracted_features = [c for c in df_feat.columns if c not in ["condition_id", "patient_id", "dst_pheno_pyrazinamide", "target"]]
check("Dataset contains exactly 36 genomic features", len(extracted_features) == 36, f"got {len(extracted_features)}")
check("Extracted feature set strictly matches approved list", set(extracted_features) == set(PREDICTOR_FEATURES))

# Leakage checks
leak_cols = [c for c in PREDICTOR_FEATURES if any(x in c.lower() for x in ["dst", "pheno", "pyrazinamide", "pza", "target", "wgs"])]
check("No leakage fields in predictors", len(leak_cols) == 0, str(leak_cols))

# Missing & Infinite value checks
missing_count = sum(df[col].isna().sum() for col in PREDICTOR_FEATURES)
inf_count = sum(np.isinf(df[col]).sum() for col in PREDICTOR_FEATURES if df[col].dtype in [np.float64, np.float32, np.int64, np.int32])
check(f"No missing predictor values (count={missing_count})", missing_count == 0)
check(f"No infinite predictor values (count={inf_count})", inf_count == 0)

# ============================================================
print("\n" + "=" * 70)
print("STEP 3: TRAIN / VALIDATION / TEST SPLIT & PATIENT ISOLATION")
print("=" * 70)

tr_mask = df["split"] == "train"
va_mask = df["split"] == "validation"
te_mask = df["split"] == "test"

check("Train conditions = 644", tr_mask.sum() == 644, f"got {tr_mask.sum()}")
check("Validation conditions = 94", va_mask.sum() == 94, f"got {va_mask.sum()}")
check("Test conditions = 168", te_mask.sum() == 168, f"got {te_mask.sum()}")
check("Total conditions across splits = 906", (tr_mask.sum() + va_mask.sum() + te_mask.sum()) == 906)

train_pids = set(df[tr_mask]["patient_id"])
val_pids = set(df[va_mask]["patient_id"])
test_pids = set(df[te_mask]["patient_id"])

check("Train patients = 644", len(train_pids) == 644, f"got {len(train_pids)}")
check("Val patients = 94", len(val_pids) == 94, f"got {len(val_pids)}")
check("Test patients = 168", len(test_pids) == 168, f"got {len(test_pids)}")

check("Train-Val patient overlap = 0", len(train_pids & val_pids) == 0, f"overlap={len(train_pids & val_pids)}")
check("Train-Test patient overlap = 0", len(train_pids & test_pids) == 0, f"overlap={len(train_pids & test_pids)}")
check("Val-Test patient overlap = 0", len(val_pids & test_pids) == 0, f"overlap={len(val_pids & test_pids)}")

# Class distribution across splits
tr_r = df[tr_mask & (df["target"] == 1)].shape[0]
tr_s = df[tr_mask & (df["target"] == 0)].shape[0]
va_r = df[va_mask & (df["target"] == 1)].shape[0]
va_s = df[va_mask & (df["target"] == 0)].shape[0]
te_r = df[te_mask & (df["target"] == 1)].shape[0]
te_s = df[te_mask & (df["target"] == 0)].shape[0]

print(f"  Train: R={tr_r} ({tr_r/len(train_pids):.2%}), S={tr_s} ({tr_s/len(train_pids):.2%}) | Total={len(train_pids)}")
print(f"  Val:   R={va_r} ({va_r/len(val_pids):.2%}), S={va_s} ({va_s/len(val_pids):.2%}) | Total={len(val_pids)}")
print(f"  Test:  R={te_r} ({te_r/len(test_pids):.2%}), S={te_s} ({te_s/len(test_pids):.2%}) | Total={len(test_pids)}")

# ============================================================
print("\n" + "=" * 70)
print("STEP 4: CXR IMAGE COVERAGE FOR ALL 906 CONDITIONS")
print("=" * 70)

missing_cxr = []
for _, row in df.iterrows():
    cid = row["condition_id"]
    img_path = CXR_DIR / f"{cid}.png"
    if not img_path.exists():
        img_path = CXR_DIR / f"{cid}.jpg"
    if not img_path.exists():
        missing_cxr.append(cid)

check(f"All 906 PZA CXR images exist (missing={len(missing_cxr)})", len(missing_cxr) == 0,
      f"Missing: {missing_cxr[:10]}..." if missing_cxr else "")

# ============================================================
print("\n" + "=" * 70)
print("STEP 5: PRE-REGISTER PROTECTED ARTIFACTS (RIF, INH, EMB, STR)")
print("=" * 70)

PROTECTED_ITEMS = []

# RIF Source & Model Artifacts
for p in [
    PROC / "splits.csv",
    PROC / "genomic_features.csv",
    PROC / "genomic_features_benchmark.csv",
    ROOT / "backend" / "models" / "checkpoints" / "exp01_resnet18_best.pt",
    ROOT / "backend" / "models" / "checkpoints" / "exp02a_scaler.joblib",
    ROOT / "backend" / "models" / "checkpoints" / "exp02a_xgboost_best.json",
    ROOT / "backend" / "models" / "checkpoints" / "exp02b_xgboost_benchmark.json",
    ROOT / "backend" / "models" / "checkpoints" / "exp03a_late_fusion_meta.joblib",
    ROOT / "backend" / "results" / "final_model_comparison.csv"
]:
    if p.exists():
        PROTECTED_ITEMS.append(("RIF", p))

# INH Artifacts
for p in [
    PROC / "splits_inh.csv",
    PROC / "genomic_features_inh.csv",
    PROC / "inh_model_a_status_audit.md",
    PROC / "inh_model_b_audit",
    PROC / "inh_model_b_comparison.md",
    PROC / "inh_model_c_fusion_report.md"
]:
    if p.exists():
        PROTECTED_ITEMS.append(("INH", p))
for p in (PROC / "model_results" / "inh").rglob("*"):
    if p.is_file():
        PROTECTED_ITEMS.append(("INH", p))
for p in (ROOT / "backend" / "models" / "inh").rglob("*"):
    if p.is_file():
        PROTECTED_ITEMS.append(("INH", p))

# EMB Artifacts
for p in [
    PROC / "splits_emb.csv",
    PROC / "genomic_features_emb.csv",
    PROC / "emb_model_b_smoke_test_report.md",
    PROC / "emb_model_b_final_report.md",
    PROC / "emb_model_c_fusion_report.md",
    PROC / "emb_fusion_forensic_audit_report.md"
]:
    if p.exists():
        PROTECTED_ITEMS.append(("EMB", p))
for p in (PROC / "model_results" / "emb").rglob("*"):
    if p.is_file():
        PROTECTED_ITEMS.append(("EMB", p))
for p in (ROOT / "backend" / "models" / "emb").rglob("*"):
    if p.is_file():
        PROTECTED_ITEMS.append(("EMB", p))

# STR Artifacts (Model A, B, and C)
for p in [
    PROC / "splits_str.csv",
    PROC / "genomic_features_str.csv",
    PROC / "str_smoke_test_report.md",
    PROC / "str_model_a_final_report.md",
    PROC / "str_model_b_final_report.md",
    PROC / "str_model_c_fusion_report.md"
]:
    if p.exists():
        PROTECTED_ITEMS.append(("STR", p))
for p in (PROC / "model_results" / "str").rglob("*"):
    if p.is_file():
        PROTECTED_ITEMS.append(("STR", p))
for p in (ROOT / "backend" / "models" / "str").rglob("*"):
    if p.is_file():
        PROTECTED_ITEMS.append(("STR", p))

pre_hashes = {}
for drug, p in PROTECTED_ITEMS:
    h = hashlib.md5(p.read_bytes()).hexdigest()
    pre_hashes[str(p)] = h

check(f"Total protected artifacts registered ({len(pre_hashes)})", len(pre_hashes) >= 180, f"got {len(pre_hashes)}")
breakdown = {}
for drug, p in PROTECTED_ITEMS:
    breakdown[drug] = breakdown.get(drug, 0) + 1
print(f"  Protected files breakdown: {breakdown}")

# ============================================================
print("\n" + "=" * 70)
print("STEP 6: INITIALIZE PZA DIRECTORIES")
print("=" * 70)

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
check("PZA backend models dir created", MODELS_DIR.exists())
check("PZA model results dir created", RESULTS_DIR.exists())
check("PZA checkpoints dir created", CHECKPOINTS_DIR.exists())

# If dataset verification failed, stop before smoke test
if failed > 0:
    print(f"\nCRITICAL: {failed} checks failed prior to smoke test. Stopping.")
    sys.exit(1)

# ============================================================
print("\n" + "=" * 70)
print("STEP 7: 5-FOLD STRATIFIED GROUP K-FOLD OOF & INNER ISOLATION")
print("=" * 70)

train_df = df[tr_mask].reset_index(drop=True)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

fold_info = []
for fold, (f_tr_idx, f_ho_idx) in enumerate(sgkf.split(train_df, train_df["target"], train_df["patient_id"]), 1):
    f_tr = train_df.iloc[f_tr_idx].reset_index(drop=True)
    f_ho = train_df.iloc[f_ho_idx].reset_index(drop=True)

    pt_tr = set(f_tr["patient_id"])
    pt_ho = set(f_ho["patient_id"])
    overlap = len(pt_tr & pt_ho)

    check(f"Fold {fold}: Patient overlap = 0", overlap == 0, f"overlap={overlap}")
    check(f"Fold {fold}: Train conditions = {len(f_tr)}, Holdout = {len(f_ho)}", (len(f_tr) + len(f_ho)) == 644)

    tr_r_f = (f_tr["target"] == 1).sum()
    ho_r_f = (f_ho["target"] == 1).sum()
    print(f"  Fold {fold}: Train={len(f_tr)} (R={tr_r_f}, S={len(f_tr)-tr_r_f} | {tr_r_f/len(f_tr):.2%}), "
          f"Holdout={len(f_ho)} (R={ho_r_f}, S={len(f_ho)-ho_r_f} | {ho_r_f/len(f_ho):.2%})")

    fold_info.append({
        "fold": fold,
        "train_len": len(f_tr),
        "holdout_len": len(f_ho),
        "train_r": tr_r_f,
        "holdout_r": ho_r_f
    })

    if fold == 1:
        print("\n  --- Fold 1 Inner Validation Isolation Check ---")
        inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        in_tr_idx, in_val_idx = next(inner_sgkf.split(f_tr, f_tr["target"], f_tr["patient_id"]))
        f_in_tr = f_tr.iloc[in_tr_idx].reset_index(drop=True)
        f_in_val = f_tr.iloc[in_val_idx].reset_index(drop=True)

        in_pt_tr = set(f_in_tr["patient_id"])
        in_pt_val = set(f_in_val["patient_id"])
        in_pt_ho = set(f_ho["patient_id"])

        check("Inner-train vs Inner-val patient overlap = 0", len(in_pt_tr & in_pt_val) == 0)
        check("Inner-train vs Outer-holdout patient overlap = 0", len(in_pt_tr & in_pt_ho) == 0)
        check("Inner-val vs Outer-holdout patient overlap = 0", len(in_pt_val & in_pt_ho) == 0)
        check("Inner-train (412) + Inner-val (103) == Fold 1 Train (515)", (len(f_in_tr) + len(f_in_val)) == len(f_tr))
        print(f"  Inner-train: {len(f_in_tr)} patients, Inner-val: {len(f_in_val)} patients, Outer-holdout: {len(f_ho)} patients")

        # Save fold 1 subsets for smoke test execution
        smoke_inner_tr = f_in_tr
        smoke_inner_val = f_in_val
        smoke_outer_ho = f_ho

# ============================================================
print("\n" + "=" * 70)
print("STEP 8: PZA CXR MODEL A SMOKE TEST (ResNet-18, ImageNet, 224x224)")
print("=" * 70)

DEVICE = torch.device("cpu")
print(f"  PyTorch compute device: {DEVICE}")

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

# Create smoke test batches
batch_tr = smoke_inner_tr.head(16)
batch_val = smoke_inner_val.head(8)
batch_ho = smoke_outer_ho.head(8)

ds_tr = CXRDataset(batch_tr, transform=train_tfm)
ds_val = CXRDataset(batch_val, transform=eval_tfm)
ds_ho = CXRDataset(batch_ho, transform=eval_tfm)

loader_tr = DataLoader(ds_tr, batch_size=8, shuffle=True)
loader_val = DataLoader(ds_val, batch_size=8, shuffle=False)
loader_ho = DataLoader(ds_ho, batch_size=8, shuffle=False)

# Instantiate Model A: ResNet-18 with ImageNet weights and binary head
print("  Initializing ResNet-18 with ImageNet pretrained weights...")
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 1)
model = model.to(DEVICE)
check("ResNet-18 model initialized with binary output head", isinstance(model.fc, nn.Linear) and model.fc.out_features == 1)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# 1. Forward and backward pass
model.train()
smoke_loss_val = None
for imgs, targets, cids in loader_tr:
    imgs = imgs.to(DEVICE)
    targets = targets.float().unsqueeze(1).to(DEVICE)
    optimizer.zero_grad()
    outputs = model(imgs)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()
    smoke_loss_val = loss.item()
    break

print(f"  Forward/Backward pass step loss: {smoke_loss_val:.4f}")
check("One forward/backward training pass executed successfully", smoke_loss_val is not None and smoke_loss_val > 0)

# 2. Validation inference
model.eval()
val_preds = []
val_targets_list = []
with torch.no_grad():
    for imgs, targets, cids in loader_val:
        imgs = imgs.to(DEVICE)
        probs = torch.sigmoid(model(imgs)).cpu().numpy().flatten()
        val_preds.extend(probs)
        val_targets_list.extend(targets.numpy())

check(f"Validation inference executed ({len(val_preds)} samples)", len(val_preds) == len(batch_val))
check("Validation probabilities bounded in [0, 1]", all(0.0 <= p <= 1.0 for p in val_preds))

# 3. Outer-holdout inference
ho_preds = []
ho_cids_list = []
ho_targets_list = []
with torch.no_grad():
    for imgs, targets, cids in loader_ho:
        imgs = imgs.to(DEVICE)
        probs = torch.sigmoid(model(imgs)).cpu().numpy().flatten()
        ho_preds.extend(probs)
        ho_cids_list.extend(cids)
        ho_targets_list.extend(targets.numpy())

check(f"Outer-holdout inference executed ({len(ho_preds)} samples)", len(ho_preds) == len(batch_ho))
check("Holdout probabilities bounded in [0, 1]", all(0.0 <= p <= 1.0 for p in ho_preds))

# 4. Checkpoint save & reload verification
smoke_ckpt_path = CHECKPOINTS_DIR / "smoke_test_model_fold_1.pt"
torch.save({
    "model_state_dict": model.state_dict(),
    "fold": 1,
    "loss": smoke_loss_val,
    "drug": "pza",
    "timestamp": datetime.now().isoformat()
}, smoke_ckpt_path)
check("Checkpoint successfully saved to disk", smoke_ckpt_path.exists())

loaded_ckpt = torch.load(smoke_ckpt_path, map_location=DEVICE, weights_only=True)
check("Checkpoint successfully reloaded", "model_state_dict" in loaded_ckpt and loaded_ckpt["drug"] == "pza")

# Verify reloaded weights match exactly
reloaded_model = models.resnet18(weights=None)
reloaded_model.fc = nn.Linear(reloaded_model.fc.in_features, 1)
reloaded_model.load_state_dict(loaded_ckpt["model_state_dict"])
reloaded_model.eval()

with torch.no_grad():
    imgs, _, _ = next(iter(loader_val))
    orig_out = model(imgs)
    reloaded_out = reloaded_model(imgs)
    param_match = torch.allclose(orig_out, reloaded_out, atol=1e-6)
check("Reloaded model weights and outputs match original exactly", param_match)

# Save temporary smoke test predictions
oof_smoke_df = pd.DataFrame({
    "condition_id": ho_cids_list,
    "pza_cxr_prob": ho_preds,
    "target": ho_targets_list
})
oof_smoke_path = RESULTS_DIR / "pza_cxr_oof_preds_SMOKE_TEST.csv"
oof_smoke_df.to_csv(oof_smoke_path, index=False)
check("Smoke test OOF predictions file written", oof_smoke_path.exists() and len(oof_smoke_df) == len(batch_ho))

# ============================================================
print("\n" + "=" * 70)
print("STEP 9: POST-EXECUTION FROZEN ARTIFACT HASH VERIFICATION")
print("=" * 70)

post_mismatches = 0
for fpath_str, orig_h in pre_hashes.items():
    p = Path(fpath_str)
    if not p.exists():
        check(f"Post-check: {p.name} exists", False, "File missing")
        post_mismatches += 1
    else:
        current_h = hashlib.md5(p.read_bytes()).hexdigest()
        is_ok = (current_h == orig_h)
        if not is_ok:
            post_mismatches += 1
            check(f"Post-check: {p.name} unchanged", False, f"Hash mismatch: {current_h} != {orig_h}")
        else:
            check(f"Post-check: {p.name} unchanged", True)

check(f"Zero protected artifacts modified ({len(pre_hashes)} checked)", post_mismatches == 0, f"mismatches={post_mismatches}")

# ============================================================
print("\n" + "=" * 70)
print("SMOKE TEST SUMMARY")
print("=" * 70)
print(f"TOTAL CHECKS: {passed + failed}")
print(f"PASSED:       {passed}")
print(f"FAILED:       {failed}")
print("=" * 70)

if failed > 0:
    print(f"\nCRITICAL FAILURE: {failed} checks failed. See details above.")
    sys.exit(1)
else:
    print("\nALL PZA PRE-TRAINING VERIFICATION & SMOKE TEST CHECKS PASSED SUCCESSFULLY.")
