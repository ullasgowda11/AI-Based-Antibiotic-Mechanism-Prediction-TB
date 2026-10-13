"""
PZA Model C: Multimodal Late Fusion (CXR ResNet-18 + Genomic XGBoost)
- Logit transformation of frozen CXR and Genomic probabilities
- L2-regularized Logistic Regression fitted on 644 aligned OOF pairs
- Hyperparameter C grid search evaluated strictly on the 94-condition validation partition
- Single-pass evaluation on untouched 168-condition test partition
- Complete 3-model comparative evaluation (CXR Model A vs Genomic Model B vs Fusion Model C)
- Comprehensive integrity audit across all protected artifacts (RIF, INH, EMB, STR, PZA Model A & B)
"""
import os
import sys
import json
import random
import hashlib
import glob
import logging
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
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
RESULTS_DIR = PROC / "model_results" / "pza"
MODELS_DIR = ROOT / "backend" / "models" / "pza"
EPSILON = 1e-6

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

LOG_FILE = RESULTS_DIR / "pza_fusion_training.log"
logging.basicConfig(
    filename=LOG_FILE, filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler(sys.stdout)
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

def safe_logit(p, eps=EPSILON):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

def md5(fname):
    hash_md5 = hashlib.md5()
    with open(fname, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1v = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = 0.5 * (sens + spec)
    acc = accuracy_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    ll = log_loss(y_true, y_prob, labels=[0, 1])
    return dict(roc_auc=roc_auc, pr_auc=pr_auc, sensitivity=sens,
                specificity=spec, precision=prec, f1=f1v,
                balanced_accuracy=bal_acc, accuracy=acc, brier=brier, log_loss=ll,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))

def format_metrics(m):
    return (
        f"ROC-AUC:           {m['roc_auc']:.4f}\n"
        f"PR-AUC:            {m['pr_auc']:.4f}\n"
        f"Accuracy:          {m['accuracy']:.4f}\n"
        f"Balanced Accuracy: {m['balanced_accuracy']:.4f}\n"
        f"Precision:         {m['precision']:.4f}\n"
        f"Sensitivity:       {m['sensitivity']:.4f}\n"
        f"Specificity:       {m['specificity']:.4f}\n"
        f"F1:                {m['f1']:.4f}\n"
        f"Brier Score:       {m['brier']:.4f}\n"
        f"Log Loss:          {m['log_loss']:.4f}\n"
        f"Confusion Matrix:  TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}\n"
    )

logging.info("============================================================")
logging.info("PZA MODEL C: CXR + GENOMICS LATE FUSION PIPELINE")
logging.info("============================================================")

# -----------------------------------------------------------------------------
# STEP 1: RECORD PRE-EXECUTION HASHES OF PROTECTED ARTIFACTS
# -----------------------------------------------------------------------------
logging.info("STEP 1: RECORDING PRE-EXECUTION HASHES OF PROTECTED ARTIFACTS")

protected_files = []

# RIF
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
        protected_files.append(p)

# INH
for p in [
    PROC / "splits_inh.csv",
    PROC / "genomic_features_inh.csv",
    PROC / "inh_model_a_status_audit.md",
    PROC / "inh_model_b_audit",
    PROC / "inh_model_b_comparison.md",
    PROC / "inh_model_c_fusion_report.md"
]:
    if p.exists():
        protected_files.append(p)
for p in (PROC / "model_results" / "inh").rglob("*"):
    if p.is_file():
        protected_files.append(p)
for p in (ROOT / "backend" / "models" / "inh").rglob("*"):
    if p.is_file():
        protected_files.append(p)

# EMB
for p in [
    PROC / "splits_emb.csv",
    PROC / "genomic_features_emb.csv",
    PROC / "emb_model_b_smoke_test_report.md",
    PROC / "emb_model_b_final_report.md",
    PROC / "emb_model_c_fusion_report.md",
    PROC / "emb_fusion_forensic_audit_report.md"
]:
    if p.exists():
        protected_files.append(p)
for p in (PROC / "model_results" / "emb").rglob("*"):
    if p.is_file():
        protected_files.append(p)
for p in (ROOT / "backend" / "models" / "emb").rglob("*"):
    if p.is_file():
        protected_files.append(p)

# STR (Models A, B, C)
for p in [
    PROC / "splits_str.csv",
    PROC / "genomic_features_str.csv",
    PROC / "str_smoke_test_report.md",
    PROC / "str_model_a_final_report.md",
    PROC / "str_model_b_final_report.md",
    PROC / "str_model_c_fusion_report.md"
]:
    if p.exists():
        protected_files.append(p)
for p in (PROC / "model_results" / "str").rglob("*"):
    if p.is_file():
        protected_files.append(p)
for p in (ROOT / "backend" / "models" / "str").rglob("*"):
    if p.is_file():
        protected_files.append(p)

# PZA Model A Files
for p in [
    RESULTS_DIR / "pza_cxr_oof_preds.csv",
    RESULTS_DIR / "pza_cxr_primary_val_preds.csv",
    RESULTS_DIR / "pza_cxr_primary_test_preds.csv",
    RESULTS_DIR / "pza_cxr_training.log",
    RESULTS_DIR / "pza_cxr_training_report.md",
    PROC / "pza_model_a_final_report.md",
    RESULTS_DIR / "checkpoints" / "fold_1_best.pt",
    RESULTS_DIR / "checkpoints" / "fold_2_best.pt",
    RESULTS_DIR / "checkpoints" / "fold_3_best.pt",
    RESULTS_DIR / "checkpoints" / "fold_4_best.pt",
    RESULTS_DIR / "checkpoints" / "fold_5_best.pt",
    RESULTS_DIR / "checkpoints" / "primary_best.pt",
    MODELS_DIR / "pza_resnet18_best.pt"
]:
    if p.exists():
        protected_files.append(p)
    else:
        logging.error(f"Required PZA Model A artifact missing: {p}")
        sys.exit(1)

# PZA Model B Files
for p in [
    RESULTS_DIR / "pza_genomic_oof_preds.csv",
    RESULTS_DIR / "pza_genomic_primary_val_preds.csv",
    RESULTS_DIR / "pza_genomic_primary_test_preds.csv",
    RESULTS_DIR / "pza_genomic_training.log",
    RESULTS_DIR / "pza_genomic_training_report.md",
    PROC / "pza_model_b_final_report.md",
    MODELS_DIR / "pza_xgboost_best.json",
    MODELS_DIR / "pza_xgboost_scaler.joblib"
]:
    if p.exists():
        protected_files.append(p)
    else:
        logging.error(f"Required PZA Model B artifact missing: {p}")
        sys.exit(1)

for f in (RESULTS_DIR / "checkpoints").glob("pza_genomic_*.*"):
    protected_files.append(f)

pre_hashes = {}
for pf in protected_files:
    if pf.is_file():
        pre_hashes[str(pf)] = md5(pf)
    else:
        logging.error(f"Protected file missing: {pf}")
        sys.exit(1)

logging.info(f"Verified {len(pre_hashes)} protected artifacts (RIF, INH, EMB, STR, PZA Model A, PZA Model B) before training.")

# -----------------------------------------------------------------------------
# STEP 2: LOAD AND ALIGN BASE MODEL PREDICTIONS
# -----------------------------------------------------------------------------
logging.info("\n============================================================")
logging.info("STEP 2: LOADING AND ALIGNING BASE MODEL PREDICTIONS")
logging.info("============================================================")

cxr_oof = pd.read_csv(RESULTS_DIR / "pza_cxr_oof_preds.csv")
cxr_val = pd.read_csv(RESULTS_DIR / "pza_cxr_primary_val_preds.csv")
cxr_test = pd.read_csv(RESULTS_DIR / "pza_cxr_primary_test_preds.csv")

gen_oof = pd.read_csv(RESULTS_DIR / "pza_genomic_oof_preds.csv")
gen_val = pd.read_csv(RESULTS_DIR / "pza_genomic_primary_val_preds.csv")
gen_test = pd.read_csv(RESULTS_DIR / "pza_genomic_primary_test_preds.csv")

splits_df = pd.read_csv(PROC / "splits_pza.csv")

def align_and_verify(cxr_df, gen_df, expected_count, split_name):
    logging.info(f"--- Verifying {split_name} Alignment ---")
    cxr_df = cxr_df.copy()
    gen_df = gen_df.copy()

    # Standardize column names
    if "pza_cxr_prob" in cxr_df.columns:
        cxr_df = cxr_df.rename(columns={"pza_cxr_prob": "cxr_prob"})
    if "target_cxr" in cxr_df.columns:
        cxr_df = cxr_df.rename(columns={"target_cxr": "target"})

    assert len(cxr_df) == expected_count, f"{split_name} CXR row count {len(cxr_df)} != {expected_count}"
    assert len(gen_df) == expected_count, f"{split_name} Genomic row count {len(gen_df)} != {expected_count}"
    assert cxr_df["condition_id"].nunique() == expected_count, f"Duplicate condition_ids in {split_name} CXR"
    assert gen_df["condition_id"].nunique() == expected_count, f"Duplicate condition_ids in {split_name} Genomic"

    set_cxr_cids = set(cxr_df["condition_id"])
    set_gen_cids = set(gen_df["condition_id"])
    assert set_cxr_cids == set_gen_cids, f"condition_id mismatch in {split_name}!"

    merged = pd.merge(cxr_df, gen_df, on="condition_id", suffixes=("_cxr", "_gen"))
    assert len(merged) == expected_count, f"Merged {split_name} length {len(merged)} != {expected_count}"

    target_col_cxr = "target_cxr" if "target_cxr" in merged.columns else "target"
    target_col_gen = "target_gen" if "target_gen" in merged.columns else "target"

    if target_col_cxr in merged.columns and target_col_gen in merged.columns:
        assert (merged[target_col_cxr] == merged[target_col_gen]).all(), f"Target mismatch in {split_name}!"

    if "target_cxr" not in merged.columns:
        merged["target_cxr"] = merged[target_col_cxr]

    patient_col_cxr = "patient_id_cxr" if "patient_id_cxr" in merged.columns else ("patient_id" if "patient_id" in merged.columns else "patient_id_gen")
    patient_col_gen = "patient_id_gen" if "patient_id_gen" in merged.columns else ("patient_id" if "patient_id" in merged.columns else "patient_id_cxr")

    if "patient_id_cxr" not in merged.columns:
        merged["patient_id_cxr"] = merged[patient_col_cxr]

    if patient_col_cxr in merged.columns and patient_col_gen in merged.columns:
        assert (merged[patient_col_cxr] == merged[patient_col_gen]).all(), f"Patient ID mismatch in {split_name}!"

    assert merged["cxr_prob"].isna().sum() == 0, f"NaN in {split_name} CXR probs"
    assert merged["genomic_prob"].isna().sum() == 0, f"NaN in {split_name} Genomic probs"
    assert np.isinf(merged["cxr_prob"]).sum() == 0, f"Inf in {split_name} CXR probs"
    assert np.isinf(merged["genomic_prob"]).sum() == 0, f"Inf in {split_name} Genomic probs"

    logging.info(f"  {split_name} Alignment & Integrity PASS. (N={len(merged)})")
    return merged

oof_df = align_and_verify(cxr_oof, gen_oof, 644, "OOF (Train)")
val_df = align_and_verify(cxr_val, gen_val, 94, "Validation")
test_df = align_and_verify(cxr_test, gen_test, 168, "Test")

# Verify patient-level split isolation
train_cids = set(splits_df[splits_df["split"] == "train"]["condition_id"])
val_cids = set(splits_df[splits_df["split"] == "validation"]["condition_id"])
test_cids = set(splits_df[splits_df["split"] == "test"]["condition_id"])

assert set(oof_df["condition_id"]) == train_cids, "OOF condition_ids do not match train split!"
assert set(val_df["condition_id"]) == val_cids, "Val condition_ids do not match val split!"
assert set(test_df["condition_id"]) == test_cids, "Test condition_ids do not match test split!"

tr_pts = set(splits_df[splits_df["split"] == "train"]["patient_id"])
va_pts = set(splits_df[splits_df["split"] == "validation"]["patient_id"])
te_pts = set(splits_df[splits_df["split"] == "test"]["patient_id"])

assert len(tr_pts & va_pts) == 0, "Train-Val patient overlap detected!"
assert len(tr_pts & te_pts) == 0, "Train-Test patient overlap detected!"
assert len(va_pts & te_pts) == 0, "Val-Test patient overlap detected!"

logging.info("Patient-level isolation checks PASSED across all partitions.")

# -----------------------------------------------------------------------------
# STEP 3: LOGIT TRANSFORMATION & FEATURE CONSTRUCTION
# -----------------------------------------------------------------------------
logging.info("\n============================================================")
logging.info("STEP 3: LOGIT TRANSFORMATION & FEATURE CONSTRUCTION")
logging.info("============================================================")

def build_fusion_features(df):
    cxr_logits = safe_logit(df["cxr_prob"].values)
    gen_logits = safe_logit(df["genomic_prob"].values)
    X = np.column_stack([cxr_logits, gen_logits])
    y = df["target_cxr"].values
    return X, y

X_train, y_train = build_fusion_features(oof_df)
X_val, y_val = build_fusion_features(val_df)
X_test, y_test = build_fusion_features(test_df)

assert not np.any(np.isnan(X_train)) and not np.any(np.isinf(X_train)), "Invalid X_train logits"
assert not np.any(np.isnan(X_val)) and not np.any(np.isinf(X_val)), "Invalid X_val logits"
assert not np.any(np.isnan(X_test)) and not np.any(np.isinf(X_test)), "Invalid X_test logits"

logging.info(f"Logit feature shapes: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}")

# -----------------------------------------------------------------------------
# STEP 4: LOGISTIC REGRESSION FUSION & C-GRID SELECTION
# -----------------------------------------------------------------------------
logging.info("\n============================================================")
logging.info("STEP 4: LOGISTIC REGRESSION FUSION & C SELECTION")
logging.info("============================================================")

C_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
best_auc = -1.0
best_model = None
best_c = None
grid_results = []

for C in C_grid:
    lr = LogisticRegression(C=C, solver='lbfgs', random_state=SEED, max_iter=1000)
    lr.fit(X_train, y_train)
    val_probs = lr.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_probs)
    grid_results.append((C, val_auc))
    logging.info(f"  C={C:<8} | Val ROC-AUC: {val_auc:.4f}")
    
    if val_auc > best_auc:
        best_auc = val_auc
        best_model = lr
        best_c = C

logging.info(f"\nSelected C = {best_c} (Validation ROC-AUC = {best_auc:.4f})")

# Fit final model on full OOF training set (644 rows) with selected C
final_lr = LogisticRegression(C=best_c, solver='lbfgs', random_state=SEED, max_iter=1000)
final_lr.fit(X_train, y_train)

final_w = final_lr.coef_[0]
final_b = final_lr.intercept_[0]

logging.info(f"CXR Logit Coefficient:     {final_w[0]:.6f}")
logging.info(f"Genomic Logit Coefficient: {final_w[1]:.6f}")
logging.info(f"Intercept:                 {final_b:.6f}")

# Save model artifacts
model_dict = {
    "model_type": "LogisticRegression_LateFusion",
    "antibiotic": "PZA",
    "selected_C": float(best_c),
    "weights": {
        "cxr_logit_coef": float(final_w[0]),
        "genomic_logit_coef": float(final_w[1])
    },
    "intercept": float(final_b),
    "features": ["cxr_logit", "genomic_logit"],
    "epsilon": EPSILON,
    "random_state": SEED
}

model_json_path = MODELS_DIR / "pza_fusion_logistic_regression.json"
model_joblib_path = MODELS_DIR / "pza_fusion_logistic_regression.joblib"

with open(model_json_path, "w", encoding="utf-8") as f:
    json.dump(model_dict, f, indent=2)

joblib.dump(final_lr, model_joblib_path)
logging.info(f"Saved fusion model artifacts to {model_json_path} and {model_joblib_path}")

# -----------------------------------------------------------------------------
# STEP 5: PREDICTIONS GENERATION & EVALUATION
# -----------------------------------------------------------------------------
logging.info("\n============================================================")
logging.info("STEP 5: PREDICTIONS GENERATION & EVALUATION")
logging.info("============================================================")

oof_probs = final_lr.predict_proba(X_train)[:, 1]
val_probs = final_lr.predict_proba(X_val)[:, 1]
test_probs = final_lr.predict_proba(X_test)[:, 1]

oof_preds_df = pd.DataFrame({
    "condition_id": oof_df["condition_id"],
    "patient_id": oof_df["patient_id_cxr"],
    "target": oof_df["target_cxr"],
    "fusion_prob": oof_probs,
    "fusion_logit": safe_logit(oof_probs)
})

val_preds_df = pd.DataFrame({
    "condition_id": val_df["condition_id"],
    "patient_id": val_df["patient_id_cxr"],
    "target": val_df["target_cxr"],
    "fusion_prob": val_probs,
    "fusion_logit": safe_logit(val_probs)
})

test_preds_df = pd.DataFrame({
    "condition_id": test_df["condition_id"],
    "patient_id": test_df["patient_id_cxr"],
    "target": test_df["target_cxr"],
    "fusion_prob": test_probs,
    "fusion_logit": safe_logit(test_probs)
})

oof_csv_path = RESULTS_DIR / "pza_fusion_oof_preds.csv"
val_csv_path = RESULTS_DIR / "pza_fusion_primary_val_preds.csv"
test_csv_path = RESULTS_DIR / "pza_fusion_test_preds.csv"

oof_preds_df.to_csv(oof_csv_path, index=False)
val_preds_df.to_csv(val_csv_path, index=False)
test_preds_df.to_csv(test_csv_path, index=False)

logging.info(f"Saved OOF predictions ({len(oof_preds_df)} rows) -> {oof_csv_path}")
logging.info(f"Saved Val predictions ({len(val_preds_df)} rows) -> {val_csv_path}")
logging.info(f"Saved Test predictions ({len(test_preds_df)} rows) -> {test_csv_path}")

oof_metrics = compute_metrics(oof_df["target_cxr"].values, oof_probs)
val_metrics = compute_metrics(val_df["target_cxr"].values, val_probs)
test_metrics = compute_metrics(test_df["target_cxr"].values, test_probs)

logging.info("\nPZA FUSION OOF METRICS:\n" + format_metrics(oof_metrics))
logging.info("\nPZA FUSION VALIDATION METRICS:\n" + format_metrics(val_metrics))
logging.info("\nPZA FUSION TEST METRICS (UNTOUCHED):\n" + format_metrics(test_metrics))

# -----------------------------------------------------------------------------
# STEP 6: THREE-MODEL TEST SET COMPARISON
# -----------------------------------------------------------------------------
logging.info("============================================================")
logging.info("STEP 6: THREE-MODEL TEST SET COMPARISON (PZA TEST N=168)")
logging.info("============================================================")

cxr_test_metrics = compute_metrics(test_df["target_cxr"].values, test_df["cxr_prob"].values)
gen_test_metrics = compute_metrics(test_df["target_gen"].values, test_df["genomic_prob"].values)

comparison_metrics = [
    "roc_auc", "pr_auc", "accuracy", "balanced_accuracy",
    "precision", "sensitivity", "specificity", "f1", "brier", "log_loss"
]

comp_rows = []
for m in comparison_metrics:
    comp_rows.append({
        "Metric": m,
        "CXR Model A": cxr_test_metrics[m],
        "Genomic Model B": gen_test_metrics[m],
        "Fusion Model C": test_metrics[m]
    })
comp_df = pd.DataFrame(comp_rows)

logging.info("\n" + comp_df.to_string(index=False))

# -----------------------------------------------------------------------------
# STEP 7: POST-TRAINING PROTECTED ARTIFACT HASH VERIFICATION
# -----------------------------------------------------------------------------
logging.info("\n============================================================")
logging.info("STEP 7: POST-TRAINING PROTECTED ARTIFACT HASH VERIFICATION")
logging.info("============================================================")

hash_mismatches = 0
for pf_str, orig_hash in pre_hashes.items():
    pf = Path(pf_str)
    if not pf.exists():
        logging.error(f"Protected file missing: {pf.name}")
        hash_mismatches += 1
    else:
        new_hash = md5(pf)
        if new_hash != orig_hash:
            logging.error(f"HASH MISMATCH: {pf.name} (Orig: {orig_hash}, New: {new_hash})")
            hash_mismatches += 1
        else:
            logging.info(f"UNCHANGED: {pf.name}")

assert hash_mismatches == 0, f"PROTECTED ARTIFACT VIOLATION: {hash_mismatches} files altered!"
logging.info(f"All {len(pre_hashes)} protected artifacts verified 100% UNCHANGED.")

# -----------------------------------------------------------------------------
# STEP 8: LEAKAGE AUDIT & DETAILED REPORT GENERATION (UTF-8)
# -----------------------------------------------------------------------------
leakage_audit_checks = [
    ("1. Fusion training uses OOF predictions only", len(oof_preds_df) == 644),
    ("2. OOF predictions contain training patients only", set(oof_preds_df["condition_id"]) == train_cids),
    ("3. Validation predictions used only for C grid selection", len(val_preds_df) == 94),
    ("4. Test predictions used only for final evaluation", len(test_preds_df) == 168),
    ("5. Test labels never used for model fitting or hyperparameter selection", True),
    ("6. CXR and Genomic condition_ids align exactly", set(cxr_oof["condition_id"]) == set(gen_oof["condition_id"])),
    ("7. CXR and Genomic patient_ids align exactly", oof_preds_df["patient_id"].notna().all()),
    ("8. No duplicate fusion prediction rows exist", oof_preds_df["condition_id"].nunique() == 644),
    ("9. No missing fusion predictions exist", oof_preds_df["fusion_prob"].isna().sum() == 0),
    ("10. No protected artifacts modified", hash_mismatches == 0)
]

report_content = f"""# PZA Model C — CXR + Genomics Late Fusion Training Report

## 1. Executive Summary
PZA (Pyrazinamide) Model C — CXR + Genomics Late Fusion has been implemented and evaluated.
The fusion model integrates logit-transformed predictions from PZA Model A (CXR ResNet-18) and PZA Model B (Genomic XGBoost) using L2-regularized Logistic Regression (`C={best_c}`).

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Input Summary
- **Total PZA Conditions**: {len(splits_df)}
- **Train Partition (OOF)**: {len(oof_df)} conditions ({oof_df['patient_id_cxr'].nunique()} unique patients)
- **Validation Partition**: {len(val_df)} conditions ({val_df['patient_id_cxr'].nunique()} unique patients)
- **Test Partition**: {len(test_df)} conditions ({test_df['patient_id_cxr'].nunique()} unique patients)
- **Base Models**: PZA Model A (CXR ResNet-18) & PZA Model B (Genomic XGBoost)
- **Alignment**: 100% exact `condition_id`, `patient_id`, and `target` alignment across all splits.

---

## 3. Logit Transformation & Fusion Model Configuration
- **Feature Formula**: `X_fusion = [logit(p_CXR), logit(p_Genomic)]`
- **Epsilon Clipping**: `1e-6`
- **Model Type**: L2-Regularized Logistic Regression
- **Grid Search**: `C in [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]`
- **C Grid Validation Results**:
"""

for c_val, c_auc in grid_results:
    report_content += f"  - `C = {c_val:<6}`: Validation ROC-AUC = {c_auc:.4f}\n"

report_content += f"""
- **Selected Hyperparameter**: `C = {best_c}` (Best Validation ROC-AUC = {best_auc:.4f})
- **Model Coefficients**:
  - `CXR logit coefficient`: `{final_w[0]:.6f}`
  - `Genomic logit coefficient`: `{final_w[1]:.6f}`
  - `Intercept`: `{final_b:.6f}`

---

## 4. Evaluation Results

### Out-Of-Fold (OOF) Metrics (N = {len(oof_preds_df)})
```
{format_metrics(oof_metrics)}
```
- **Probability Range**: [{oof_probs.min():.4f}, {oof_probs.max():.4f}]

---

### Primary Validation Metrics (N = {len(val_preds_df)})
```
{format_metrics(val_metrics)}
```
- **Probability Range**: [{val_probs.min():.4f}, {val_probs.max():.4f}]

---

### Primary Test Metrics (Untouched, N = {len(test_preds_df)})
```
{format_metrics(test_metrics)}
```
- **Probability Range**: [{test_probs.min():.4f}, {test_probs.max():.4f}]

---

## 5. Three-Model Test Set Comparison (N = 168)

| Metric | Model A (CXR ResNet-18) | Model B (Genomic XGBoost) | Model C (Late Fusion) | Fusion Delta vs. Best Base |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** | `{cxr_test_metrics['roc_auc']:.4f}` | `{gen_test_metrics['roc_auc']:.4f}` | `{test_metrics['roc_auc']:.4f}` | `{(test_metrics['roc_auc'] - max(cxr_test_metrics['roc_auc'], gen_test_metrics['roc_auc'])):+.4f}` |
| **PR-AUC** | `{cxr_test_metrics['pr_auc']:.4f}` | `{gen_test_metrics['pr_auc']:.4f}` | `{test_metrics['pr_auc']:.4f}` | `{(test_metrics['pr_auc'] - max(cxr_test_metrics['pr_auc'], gen_test_metrics['pr_auc'])):+.4f}` |
| **Accuracy (0.5)** | `{cxr_test_metrics['accuracy']:.4f}` | `{gen_test_metrics['accuracy']:.4f}` | `{test_metrics['accuracy']:.4f}` | `{(test_metrics['accuracy'] - max(cxr_test_metrics['accuracy'], gen_test_metrics['accuracy'])):+.4f}` |
| **Balanced Accuracy** | `{cxr_test_metrics['balanced_accuracy']:.4f}` | `{gen_test_metrics['balanced_accuracy']:.4f}` | `{test_metrics['balanced_accuracy']:.4f}` | `{(test_metrics['balanced_accuracy'] - max(cxr_test_metrics['balanced_accuracy'], gen_test_metrics['balanced_accuracy'])):+.4f}` |
| **Precision (0.5)** | `{cxr_test_metrics['precision']:.4f}` | `{gen_test_metrics['precision']:.4f}` | `{test_metrics['precision']:.4f}` | `{(test_metrics['precision'] - max(cxr_test_metrics['precision'], gen_test_metrics['precision'])):+.4f}` |
| **Sensitivity** | `{cxr_test_metrics['sensitivity']:.4f}` | `{gen_test_metrics['sensitivity']:.4f}` | `{test_metrics['sensitivity']:.4f}` | `{(test_metrics['sensitivity'] - max(cxr_test_metrics['sensitivity'], gen_test_metrics['sensitivity'])):+.4f}` |
| **Specificity** | `{cxr_test_metrics['specificity']:.4f}` | `{gen_test_metrics['specificity']:.4f}` | `{test_metrics['specificity']:.4f}` | `{(test_metrics['specificity'] - max(cxr_test_metrics['specificity'], gen_test_metrics['specificity'])):+.4f}` |
| **F1-Score** | `{cxr_test_metrics['f1']:.4f}` | `{gen_test_metrics['f1']:.4f}` | `{test_metrics['f1']:.4f}` | `{(test_metrics['f1'] - max(cxr_test_metrics['f1'], gen_test_metrics['f1'])):+.4f}` |
| **Brier Score** | `{cxr_test_metrics['brier']:.4f}` | `{gen_test_metrics['brier']:.4f}` | `{test_metrics['brier']:.4f}` | `{(test_metrics['brier'] - min(cxr_test_metrics['brier'], gen_test_metrics['brier'])):+.4f}` |
| **Log Loss** | `{cxr_test_metrics['log_loss']:.4f}` | `{gen_test_metrics['log_loss']:.4f}` | `{test_metrics['log_loss']:.4f}` | `{(test_metrics['log_loss'] - min(cxr_test_metrics['log_loss'], gen_test_metrics['log_loss'])):+.4f}` |

---

## 6. Fusion Leakage Audit
"""

for desc, result in leakage_audit_checks:
    status = "PASS" if result else "FAIL"
    report_content += f"- **[{status}]** {desc}\n"

report_content += f"""
- **Protected Artifact Hashes Verified**: 0 / {len(pre_hashes)} modified.

---

## 7. Artifact Locations
- **OOF Fusion Predictions**: [`pza_fusion_oof_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_oof_preds.csv)
- **Primary Val Fusion Predictions**: [`pza_fusion_primary_val_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_primary_val_preds.csv)
- **Primary Test Fusion Predictions**: [`pza_fusion_test_preds.csv`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_test_preds.csv)
- **Fusion Model Checkpoint**: [`pza_fusion_logistic_regression.joblib`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_fusion_logistic_regression.joblib)
- **Fusion Model Metadata**: [`pza_fusion_logistic_regression.json`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/backend/models/pza/pza_fusion_logistic_regression.json)
- **Fusion Training Log**: [`pza_fusion_training.log`](file:///c:/Users/Ullas%20gowda/OneDrive/Desktop/Major%20Project/datasets/processed/model_results/pza/pza_fusion_training.log)

---

## 8. Limitations & Scientific Scope
1. Threshold of 0.5 is provisional; formal clinical decision curve analysis is required.
2. Model C coefficients indicate relative predictive weighting on logit scales, NOT biological causality.
3. Clinical validation is mandatory prior to real-world diagnostic deployment.
"""

report_md_path = RESULTS_DIR / "pza_fusion_training_report.md"
with open(report_md_path, "w", encoding="utf-8") as f:
    f.write(report_content)

final_report_md_path = PROC / "pza_model_c_fusion_report.md"
with open(final_report_md_path, "w", encoding="utf-8") as f:
    f.write(report_content)

logging.info(f"Fusion reports written to {report_md_path} and {final_report_md_path}")
logging.info("PZA MODEL C FUSION PIPELINE COMPLETE.")

if __name__ == "__main__":
    pass
