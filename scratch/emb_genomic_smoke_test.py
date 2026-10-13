import os
import sys
import random
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    f1_score, confusion_matrix, brier_score_loss, log_loss
)

# --- Configuration & Paths ---
SEED = 42
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)

set_seed()

ROOT = Path(r"C:\Users\Ullas gowda\OneDrive\Desktop\Major Project")
PROC = ROOT / "datasets" / "processed"
RESULTS_DIR = PROC / "model_results" / "emb"
MODELS_DIR = ROOT / "backend" / "models" / "emb"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

# Helper function for logit calculation
def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

def md5(fname):
    hash_md5 = hashlib.md5()
    with open(fname, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

print("=" * 80)
print("EMB MODEL B — GENOMIC XGBOOST SMOKE TEST & INTEGRITY VERIFICATION")
print("=" * 80)

# -----------------------------------------------------------------------------
# STEP 9 PRE-EXECUTION: RECORD PROTECTED ARTIFACT HASHES
# -----------------------------------------------------------------------------
print("\n[STEP 9 PRE-EXECUTION] Recording pre-execution hashes of protected artifacts...")

protected_files = [
    PROC / "genomic_features_emb.csv",
    PROC / "splits_emb.csv",
    RESULTS_DIR / "emb_cxr_oof_preds.csv",
    RESULTS_DIR / "emb_cxr_primary_val_preds.csv",
    RESULTS_DIR / "emb_cxr_primary_test_preds.csv",
    RESULTS_DIR / "emb_cxr_training_report.md",
]

# Add INH protected files
inh_dir = PROC / "model_results" / "inh"
if inh_dir.exists():
    for f in inh_dir.glob("*.*"):
        protected_files.append(f)

pre_hashes = {}
for pf in protected_files:
    if pf.exists():
        pre_hashes[str(pf)] = md5(pf)
        print(f"  PROTECTED: {pf.name} | {pf.stat().st_size} bytes | MD5: {pre_hashes[str(pf)]}")
    else:
        print(f"  WARNING: Protected file not found: {pf}")

checks = {}

# -----------------------------------------------------------------------------
# STEP 1 & 2: DATA INTEGRITY INSPECTION
# -----------------------------------------------------------------------------
print("\n[STEP 1 & 2] Inspecting dataset and split files...")

gf_path = PROC / "genomic_features_emb.csv"
sp_path = PROC / "splits_emb.csv"

checks["gf_exists"] = gf_path.exists()
checks["sp_exists"] = sp_path.exists()

df_feat = pd.read_csv(gf_path)
df_split = pd.read_csv(sp_path)

df = pd.merge(df_feat, df_split[["condition_id", "split"]], on="condition_id")

checks["total_conditions_2172"] = (len(df) == 2172)
checks["unique_patients_2171"] = (df["patient_id"].nunique() == 2171)

tr_df = df[df["split"] == "train"].reset_index(drop=True)
va_df = df[df["split"] == "validation"].reset_index(drop=True)
te_df = df[df["split"] == "test"].reset_index(drop=True)

checks["train_count_1505"] = (len(tr_df) == 1505)
checks["val_count_224"] = (len(va_df) == 224)
checks["test_count_443"] = (len(te_df) == 443)

r_cnt = (df["target"] == 1).sum()
s_cnt = (df["target"] == 0).sum()
checks["resistant_769"] = (r_cnt == 769)
checks["sensitive_1403"] = (s_cnt == 1403)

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

checks["feature_count_36"] = (len(PREDICTOR_FEATURES) == 36)
checks["all_features_present"] = all(c in df.columns for c in PREDICTOR_FEATURES)

leak_cols = [c for c in PREDICTOR_FEATURES if "dst" in c.lower() or "wgs" in c.lower() or c in ["target", "condition_id", "patient_id"]]
checks["no_leakage_in_predictors"] = (len(leak_cols) == 0)

missing_count = sum(df[c].isna().sum() for c in PREDICTOR_FEATURES)
inf_count = sum(np.isinf(df[c]).sum() for c in PREDICTOR_FEATURES if df[c].dtype in [np.float64, np.float32])
checks["no_nan_values"] = (missing_count == 0)
checks["no_inf_values"] = (inf_count == 0)

tr_pts = set(tr_df["patient_id"])
va_pts = set(va_df["patient_id"])
te_pts = set(te_df["patient_id"])

checks["zero_train_val_pt_overlap"] = (len(tr_pts & va_pts) == 0)
checks["zero_train_test_pt_overlap"] = (len(tr_pts & te_pts) == 0)
checks["zero_val_test_pt_overlap"] = (len(va_pts & te_pts) == 0)

print(f"  Total conditions: {len(df)} | Unique patients: {df['patient_id'].nunique()}")
print(f"  Train: {len(tr_df)} | Val: {len(va_df)} | Test: {len(te_df)}")
print(f"  Resistant: {r_cnt} | Sensitive: {s_cnt}")
print(f"  Feature count: {len(PREDICTOR_FEATURES)} | Leakage cols: {leak_cols}")
print(f"  Patient overlaps (train/val, train/test, val/test): {len(tr_pts & va_pts)}, {len(tr_pts & te_pts)}, {len(va_pts & te_pts)}")

# -----------------------------------------------------------------------------
# STEP 3 & 4 & 5: 5-FOLD PATIENT-LEVEL OOF & SCALING & XGBOOST SMOKE TEST
# -----------------------------------------------------------------------------
print("\n[STEP 3, 4, 5] Performing 5-Fold Patient-Level OOF & Fold-Specific Scaler Verification...")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_preds_list = []
fold_patient_leakage = False
fold_scaler_fit_scopes = []

for fold, (tr_idx, holdout_idx) in enumerate(cv.split(tr_df, tr_df["target"], tr_df["patient_id"]), 1):
    f_tr = tr_df.iloc[tr_idx].reset_index(drop=True)
    f_va = tr_df.iloc[holdout_idx].reset_index(drop=True)
    
    pt_f_tr = set(f_tr["patient_id"])
    pt_f_va = set(f_va["patient_id"])
    overlap = pt_f_tr & pt_f_va
    if len(overlap) > 0:
        fold_patient_leakage = True
    
    # Fold-specific StandardScaler
    scaler = StandardScaler()
    X_f_tr = scaler.fit_transform(f_tr[PREDICTOR_FEATURES])
    X_f_va = scaler.transform(f_va[PREDICTOR_FEATURES])
    y_f_tr = f_tr["target"].values
    y_f_va = f_va["target"].values
    
    # Save fold scaler for verification
    scaler_smoke_path = CHECKPOINTS_DIR / f"genomic_scaler_fold_{fold}_SMOKE_TEST.joblib"
    joblib.dump(scaler, scaler_smoke_path)
    fold_scaler_fit_scopes.append((len(f_tr), len(f_va), scaler.mean_.shape[0]))
    
    # Inner split for early stopping validation inside fold-train
    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner_tr_idx, inner_val_idx = next(inner_cv.split(f_tr, f_tr["target"], f_tr["patient_id"]))
    
    X_inner_tr = X_f_tr[inner_tr_idx]
    y_inner_tr = y_f_tr[inner_tr_idx]
    X_inner_val = X_f_tr[inner_val_idx]
    y_inner_val = y_f_tr[inner_val_idx]
    
    # Short XGBoost pass for SMOKE TEST (2 estimators)
    xgb_fold = xgb.XGBClassifier(
        max_depth=3, learning_rate=0.05, n_estimators=2,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=SEED
    )
    xgb_fold.fit(X_inner_tr, y_inner_tr, eval_set=[(X_inner_val, y_inner_val)], verbose=False)
    
    xgb_smoke_path = CHECKPOINTS_DIR / f"genomic_xgb_fold_{fold}_SMOKE_TEST.json"
    xgb_fold.save_model(xgb_smoke_path)
    
    f_va_probs = xgb_fold.predict_proba(X_f_va)[:, 1]
    
    fold_preds = pd.DataFrame({
        "condition_id": f_va["condition_id"],
        "patient_id": f_va["patient_id"],
        "target": f_va["target"],
        "genomic_prob": f_va_probs,
        "genomic_logit": logit(f_va_probs),
        "fold": fold
    })
    oof_preds_list.append(fold_preds)
    
    print(f"  Fold {fold}: Train rows={len(f_tr)}, Holdout rows={len(f_va)} | Patient Overlap={len(overlap)} | Scaler fit shape={scaler.mean_.shape}")

checks["zero_oof_patient_leakage"] = not fold_patient_leakage

oof_df = pd.concat(oof_preds_list, ignore_index=True)

checks["oof_row_count_1505"] = (len(oof_df) == 1505)
checks["oof_unique_conditions"] = (oof_df["condition_id"].nunique() == 1505)
checks["oof_no_missing_prob"] = (oof_df["genomic_prob"].isna().sum() == 0)
checks["oof_condition_id_exact_match"] = (set(oof_df["condition_id"]) == set(tr_df["condition_id"]))

# Check target and patient alignment
merged_oof_tr = pd.merge(tr_df[["condition_id", "patient_id", "target"]], oof_df[["condition_id", "patient_id", "target"]], on="condition_id", suffixes=("_orig", "_oof"))
checks["oof_zero_target_mismatch"] = ((merged_oof_tr["target_orig"] == merged_oof_tr["target_oof"]).all())
checks["oof_zero_patient_mismatch"] = ((merged_oof_tr["patient_id_orig"] == merged_oof_tr["patient_id_oof"]).all())

print(f"  OOF predictions generated: {len(oof_df)} rows")
print(f"  OOF probability range: [{oof_df['genomic_prob'].min():.4f}, {oof_df['genomic_prob'].max():.4f}]")

oof_smoke_csv = RESULTS_DIR / "emb_genomic_oof_preds_SMOKE_TEST.csv"
oof_df.to_csv(oof_smoke_csv, index=False)
checks["oof_smoke_csv_written"] = oof_smoke_csv.exists()

# -----------------------------------------------------------------------------
# STEP 6: PRIMARY GENOMIC MODEL SMOKE TEST PASS
# -----------------------------------------------------------------------------
print("\n[STEP 6] Performing Primary Model Smoke Test Pass...")

primary_scaler = StandardScaler()
X_tr_full = primary_scaler.fit_transform(tr_df[PREDICTOR_FEATURES])
X_va_full = primary_scaler.transform(va_df[PREDICTOR_FEATURES])
X_te_full = primary_scaler.transform(te_df[PREDICTOR_FEATURES])

y_tr_full = tr_df["target"].values
y_va_full = va_df["target"].values
y_te_full = te_df["target"].values

scaler_primary_smoke_path = MODELS_DIR / "emb_xgboost_scaler_SMOKE_TEST.joblib"
joblib.dump(primary_scaler, scaler_primary_smoke_path)

primary_xgb = xgb.XGBClassifier(
    max_depth=3, learning_rate=0.05, n_estimators=2,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric="logloss", random_state=SEED
)
primary_xgb.fit(X_tr_full, y_tr_full, eval_set=[(X_va_full, y_va_full)], verbose=False)

model_primary_smoke_path = MODELS_DIR / "emb_xgboost_best_SMOKE_TEST.json"
primary_xgb.save_model(model_primary_smoke_path)

va_probs = primary_xgb.predict_proba(X_va_full)[:, 1]
te_probs = primary_xgb.predict_proba(X_te_full)[:, 1]

va_preds_df = pd.DataFrame({
    "condition_id": va_df["condition_id"],
    "patient_id": va_df["patient_id"],
    "target": va_df["target"],
    "genomic_prob": va_probs,
    "genomic_logit": logit(va_probs)
})

te_preds_df = pd.DataFrame({
    "condition_id": te_df["condition_id"],
    "patient_id": te_df["patient_id"],
    "target": te_df["target"],
    "genomic_prob": te_probs,
    "genomic_logit": logit(te_probs)
})

val_smoke_csv = RESULTS_DIR / "emb_genomic_primary_val_preds_SMOKE_TEST.csv"
test_smoke_csv = RESULTS_DIR / "emb_genomic_primary_test_preds_SMOKE_TEST.csv"

va_preds_df.to_csv(val_smoke_csv, index=False)
te_preds_df.to_csv(test_smoke_csv, index=False)

checks["val_smoke_csv_written"] = val_smoke_csv.exists()
checks["test_smoke_csv_written"] = test_smoke_csv.exists()
checks["checkpoint_reload_pass"] = (
    scaler_primary_smoke_path.exists() and
    model_primary_smoke_path.exists() and
    joblib.load(scaler_primary_smoke_path) is not None
)

print(f"  Primary Val predictions: {len(va_preds_df)} rows | Prob range: [{va_probs.min():.4f}, {va_probs.max():.4f}]")
print(f"  Primary Test predictions: {len(te_preds_df)} rows | Prob range: [{te_probs.min():.4f}, {te_probs.max():.4f}]")

# -----------------------------------------------------------------------------
# STEP 9 POST-EXECUTION: PROTECTED ARTIFACT HASH VERIFICATION
# -----------------------------------------------------------------------------
print("\n[STEP 9 POST-EXECUTION] Verifying protected artifact hashes...")

hash_mismatches = 0
for pf_str, orig_hash in pre_hashes.items():
    pf = Path(pf_str)
    if not pf.exists():
        print(f"  [ERROR] Protected file disappeared: {pf.name}")
        hash_mismatches += 1
    else:
        new_hash = md5(pf)
        if new_hash != orig_hash:
            print(f"  [FAIL] HASH MISMATCH: {pf.name} (Orig: {orig_hash}, New: {new_hash})")
            hash_mismatches += 1
        else:
            print(f"  [PASS] UNCHANGED: {pf.name} | MD5: {new_hash}")

checks["protected_artifact_hashes_unchanged"] = (hash_mismatches == 0)

# -----------------------------------------------------------------------------
# SUMMARY & REPORTING
# -----------------------------------------------------------------------------
print("\n" + "=" * 80)
print("EMB MODEL B SMOKE TEST SUMMARY")
print("=" * 80)

total_checks = len(checks)
passed_checks = sum(1 for v in checks.values() if v)
failed_checks = total_checks - passed_checks

for k, v in checks.items():
    status = "PASS" if v else "FAIL"
    print(f"  [{status}] {k}")

print("-" * 80)
print(f"TOTAL CHECKS: {total_checks} | PASSED: {passed_checks} | FAILED: {failed_checks}")
print("=" * 80)

if failed_checks > 0:
    print("CRITICAL: Smoke test failed integrity checks! STOPPING.")
    sys.exit(1)

print("SMOKE TEST COMPLETED SUCCESSFULLY.")
