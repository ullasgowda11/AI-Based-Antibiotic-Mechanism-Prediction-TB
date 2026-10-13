import os
import sys
import random
import logging
import hashlib
import glob
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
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
RESULTS_DIR = PROC / "model_results" / "str"
MODELS_DIR = ROOT / "backend" / "models" / "str"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

LOG_FILE = RESULTS_DIR / "str_genomic_training.log"
logging.basicConfig(
    filename=LOG_FILE, filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler(sys.stdout)
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

def logit(p, eps=1e-6):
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
logging.info("STR MODEL B: GENOMIC XGBOOST PRODUCTION TRAINING PIPELINE")
logging.info("============================================================")

# -----------------------------------------------------------------------------
# STEP 1: RECORD PRE-EXECUTION HASHES OF PROTECTED ARTIFACTS
# -----------------------------------------------------------------------------
logging.info("STEP 1: RECORDING PRE-EXECUTION HASHES OF PROTECTED ARTIFACTS")

protected_files = []
# RIF
protected_files.extend([PROC / "splits.csv", PROC / "genomic_features.csv"])

# INH
protected_files.extend([Path(p) for p in glob.glob(str(PROC / "model_results" / "inh" / "*.*"))])
protected_files.extend([PROC / "splits_inh.csv", PROC / "genomic_features_inh.csv"])

# EMB
protected_files.extend([Path(p) for p in glob.glob(str(PROC / "model_results" / "emb" / "*.*"))])
protected_files.extend([Path(p) for p in glob.glob(str(ROOT / "backend" / "models" / "emb" / "*.*"))])
protected_files.extend([PROC / "splits_emb.csv", PROC / "genomic_features_emb.csv"])

# STR Model A
protected_files.extend([
    RESULTS_DIR / "str_cxr_oof_preds.csv",
    RESULTS_DIR / "str_cxr_primary_val_preds.csv",
    RESULTS_DIR / "str_cxr_primary_test_preds.csv",
    RESULTS_DIR / "str_cxr_training_report.md",
    MODELS_DIR / "str_resnet18_best.pt"
])

pre_hashes = {}
for pf in protected_files:
    if pf.is_file():
        pre_hashes[str(pf)] = md5(pf)
    else:
        logging.error(f"Protected file missing: {pf}")
        sys.exit(1)

logging.info(f"Verified {len(pre_hashes)} protected artifacts before training.")

# -----------------------------------------------------------------------------
# STEP 2: LOAD STR DATASET AND VERIFY SPLITS
# -----------------------------------------------------------------------------
logging.info("STEP 2: LOADING STR DATASET AND VERIFYING DATA INTEGRITY")

gf_path = PROC / "genomic_features_str.csv"
sp_path = PROC / "splits_str.csv"

df_feat = pd.read_csv(gf_path)
df_split = pd.read_csv(sp_path)

df = pd.merge(df_feat, df_split[["condition_id", "split"]], on="condition_id")
assert len(df) == 970, f"Expected 970 STR conditions, found {len(df)}"
assert df["patient_id"].nunique() == 969, f"Expected 969 unique patients, found {df['patient_id'].nunique()}"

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

assert len(PREDICTOR_FEATURES) == 36, f"Expected 36 predictors, got {len(PREDICTOR_FEATURES)}"
leak_cols = [c for c in PREDICTOR_FEATURES if "dst" in c.lower() or "wgs" in c.lower() or c in ["target", "condition_id", "patient_id"]]
assert not leak_cols, f"LEAKAGE DETECTED: {leak_cols}"

for col in PREDICTOR_FEATURES:
    assert df[col].isna().sum() == 0, f"Missing values in {col}"
    assert np.isinf(df[col]).sum() == 0, f"Infinite values in {col}"

assert df["target"].isin([0, 1]).all(), "Target must be 0 or 1"

tr_mask = df["split"] == "train"
va_mask = df["split"] == "validation"
te_mask = df["split"] == "test"

assert tr_mask.sum() == 680, f"Expected 680 train rows, got {tr_mask.sum()}"
assert va_mask.sum() == 110, f"Expected 110 val rows, got {va_mask.sum()}"
assert te_mask.sum() == 180, f"Expected 180 test rows, got {te_mask.sum()}"

train_df = df[tr_mask].reset_index(drop=True)
val_df = df[va_mask].reset_index(drop=True)
test_df = df[te_mask].reset_index(drop=True)

# Patient overlap check across partitions
tr_pts = set(train_df["patient_id"])
va_pts = set(val_df["patient_id"])
te_pts = set(test_df["patient_id"])

assert len(tr_pts & va_pts) == 0, "Train-Val patient leakage!"
assert len(tr_pts & te_pts) == 0, "Train-Test patient leakage!"
assert len(va_pts & te_pts) == 0, "Val-Test patient leakage!"

# Class counts and class weighting check
tr_r = (train_df["target"] == 1).sum()
tr_s = (train_df["target"] == 0).sum()
logging.info(f"STR Train partition: {len(train_df)} conditions ({len(tr_pts)} patients), Resistant={tr_r}, Sensitive={tr_s}")
logging.info("Class balance ratio (Sensitive / Resistant) = 255 / 425 = 0.6000.")
logging.info("Consistent with approved project methodology (INH & EMB), using scale_pos_weight = None (no artificial weighting).")

# -----------------------------------------------------------------------------
# STEP 3: FIVE-FOLD PATIENT-LEVEL OOF GENERATION & SCALING
# -----------------------------------------------------------------------------
logging.info("============================================================")
logging.info("STEP 3: 5-FOLD OOF GENERATION & SCALING")
logging.info("============================================================")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_preds_list = []
fold_summaries = []

for fold, (tr_idx, val_idx) in enumerate(cv.split(train_df, train_df["target"], train_df["patient_id"]), 1):
    logging.info(f"\n--- FOLD {fold} / 5 ---")
    f_tr = train_df.iloc[tr_idx].reset_index(drop=True)
    f_va = train_df.iloc[val_idx].reset_index(drop=True)
    
    pt_tr = set(f_tr["patient_id"])
    pt_va = set(f_va["patient_id"])
    assert not (pt_tr & pt_va), f"Fold {fold}: Patient leakage detected!"
    logging.info(f"  Fold {fold} Train: {len(f_tr)} conditions ({len(pt_tr)} patients), Holdout: {len(f_va)} conditions ({len(pt_va)} patients). Patient Overlap: 0")

    # Fit scaler strictly on fold-train rows
    scaler = StandardScaler()
    X_f_tr = scaler.fit_transform(f_tr[PREDICTOR_FEATURES])
    X_f_va = scaler.transform(f_va[PREDICTOR_FEATURES])
    y_f_tr = f_tr["target"].values
    y_f_va = f_va["target"].values
    
    scaler_path = CHECKPOINTS_DIR / f"str_genomic_scaler_fold_{fold}.joblib"
    joblib.dump(scaler, scaler_path)
    
    # Inner split for early stopping inside fold-train
    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner_tr_idx, inner_val_idx = next(inner_cv.split(f_tr, f_tr["target"], f_tr["patient_id"]))
    
    X_inner_tr = X_f_tr[inner_tr_idx]
    y_inner_tr = y_f_tr[inner_tr_idx]
    X_inner_val = X_f_tr[inner_val_idx]
    y_inner_val = y_f_tr[inner_val_idx]
    
    pt_inner_tr = set(f_tr.iloc[inner_tr_idx]["patient_id"])
    pt_inner_val = set(f_tr.iloc[inner_val_idx]["patient_id"])
    assert len(pt_inner_tr & pt_inner_val) == 0, f"Fold {fold}: Inner patient leakage!"
    assert len(pt_inner_tr & pt_va) == 0, f"Fold {fold}: Inner-train to outer-holdout leakage!"
    assert len(pt_inner_val & pt_va) == 0, f"Fold {fold}: Inner-val to outer-holdout leakage!"
    
    xgb_fold = xgb.XGBClassifier(
        max_depth=4, learning_rate=0.03, n_estimators=200,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", early_stopping_rounds=15, random_state=SEED
    )
    xgb_fold.fit(X_inner_tr, y_inner_tr, eval_set=[(X_inner_val, y_inner_val)], verbose=False)
    
    model_fold_path = CHECKPOINTS_DIR / f"str_genomic_xgb_fold_{fold}.json"
    xgb_fold.save_model(model_fold_path)
    
    f_va_probs = xgb_fold.predict_proba(X_f_va)[:, 1]
    fold_auc = roc_auc_score(y_f_va, f_va_probs)
    logging.info(f"  Fold {fold} Holdout ROC-AUC: {fold_auc:.4f}")
    
    fold_summaries.append({
        "fold": fold,
        "train_rows": len(f_tr),
        "holdout_rows": len(f_va),
        "holdout_auc": fold_auc
    })
    
    fold_preds = pd.DataFrame({
        "condition_id": f_va["condition_id"],
        "patient_id": f_va["patient_id"],
        "target": f_va["target"],
        "genomic_prob": f_va_probs,
        "genomic_logit": logit(f_va_probs),
        "fold": fold
    })
    oof_preds_list.append(fold_preds)

oof_df = pd.concat(oof_preds_list, ignore_index=True)

logging.info("============================================================")
logging.info("OOF INTEGRITY VERIFICATION")
logging.info("============================================================")
assert len(oof_df) == 680, f"Expected 680 OOF predictions, got {len(oof_df)}"
assert oof_df["condition_id"].nunique() == 680, "Duplicate condition_ids in OOF!"
assert oof_df["genomic_prob"].isna().sum() == 0, "Missing probabilities in OOF!"
assert set(oof_df["condition_id"]) == set(train_df["condition_id"]), "OOF conditions do not match train split!"

# Verify exact patient_id and target alignment
merged_oof_check = pd.merge(train_df[["condition_id", "patient_id", "target"]], oof_df[["condition_id", "patient_id", "target"]], on="condition_id", suffixes=("_orig", "_oof"))
assert (merged_oof_check["target_orig"] == merged_oof_check["target_oof"]).all(), "Target mismatch in OOF!"
assert (merged_oof_check["patient_id_orig"] == merged_oof_check["patient_id_oof"]).all(), "Patient ID mismatch in OOF!"

oof_csv_path = RESULTS_DIR / "str_genomic_oof_preds.csv"
oof_df.to_csv(oof_csv_path, index=False)
logging.info(f"OOF predictions successfully saved to {oof_csv_path}")

oof_metrics = compute_metrics(oof_df["target"].values, oof_df["genomic_prob"].values)
logging.info("\nOOF EVALUATION METRICS:\n" + format_metrics(oof_metrics))

# -----------------------------------------------------------------------------
# STEP 4: PRIMARY GENOMIC MODEL TRAINING
# -----------------------------------------------------------------------------
logging.info("============================================================")
logging.info("STEP 4: PRIMARY GENOMIC MODEL TRAINING")
logging.info("============================================================")

primary_scaler = StandardScaler()
X_tr_full = primary_scaler.fit_transform(train_df[PREDICTOR_FEATURES])
X_va_full = primary_scaler.transform(val_df[PREDICTOR_FEATURES])
X_te_full = primary_scaler.transform(test_df[PREDICTOR_FEATURES])

y_tr_full = train_df["target"].values
y_va_full = val_df["target"].values
y_te_full = test_df["target"].values

primary_scaler_path = MODELS_DIR / "str_xgboost_scaler.joblib"
joblib.dump(primary_scaler, primary_scaler_path)
logging.info(f"Primary scaler saved to {primary_scaler_path}")

param_grid = [
    {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 200, "subsample": 0.8},
    {"max_depth": 4, "learning_rate": 0.03, "n_estimators": 200, "subsample": 0.8},
    {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 150, "subsample": 0.7},
]

best_xgb = None
best_auc = -1.0
best_params = None

for params in param_grid:
    model = xgb.XGBClassifier(**params, eval_metric="logloss", early_stopping_rounds=15, random_state=SEED)
    model.fit(X_tr_full, y_tr_full, eval_set=[(X_va_full, y_va_full)], verbose=False)
    
    val_probs = model.predict_proba(X_va_full)[:, 1]
    val_auc = roc_auc_score(y_va_full, val_probs)
    logging.info(f"  Params {params} -> Val ROC-AUC: {val_auc:.4f}")
    
    if val_auc > best_auc:
        best_auc = val_auc
        best_xgb = model
        best_params = params

logging.info(f"\nSelected Best Primary Model Hyperparameters: {best_params} (Val ROC-AUC: {best_auc:.4f})")
primary_model_path = MODELS_DIR / "str_xgboost_best.json"
best_xgb.save_model(primary_model_path)
logging.info(f"Primary XGBoost model saved to {primary_model_path}")

# Generate validation and test predictions
val_probs = best_xgb.predict_proba(X_va_full)[:, 1]
test_probs = best_xgb.predict_proba(X_te_full)[:, 1]

val_preds_df = pd.DataFrame({
    "condition_id": val_df["condition_id"],
    "patient_id": val_df["patient_id"],
    "target": val_df["target"],
    "genomic_prob": val_probs,
    "genomic_logit": logit(val_probs)
})

test_preds_df = pd.DataFrame({
    "condition_id": test_df["condition_id"],
    "patient_id": test_df["patient_id"],
    "target": test_df["target"],
    "genomic_prob": test_probs,
    "genomic_logit": logit(test_probs)
})

val_csv_path = RESULTS_DIR / "str_genomic_primary_val_preds.csv"
test_csv_path = RESULTS_DIR / "str_genomic_primary_test_preds.csv"

val_preds_df.to_csv(val_csv_path, index=False)
test_preds_df.to_csv(test_csv_path, index=False)

assert len(val_preds_df) == 110, f"Expected 110 val rows, got {len(val_preds_df)}"
assert len(test_preds_df) == 180, f"Expected 180 test rows, got {len(test_preds_df)}"
assert set(test_preds_df["condition_id"]) == set(test_df["condition_id"]), "Test condition_ids mismatch!"

val_metrics = compute_metrics(val_df["target"].values, val_probs)
test_metrics = compute_metrics(test_df["target"].values, test_probs)

logging.info("\nPRIMARY VALIDATION METRICS:\n" + format_metrics(val_metrics))
logging.info("\nPRIMARY TEST METRICS (UNTOUCHED):\n" + format_metrics(test_metrics))

# -----------------------------------------------------------------------------
# STEP 5: POST-TRAINING PROTECTED ARTIFACT HASH VERIFICATION
# -----------------------------------------------------------------------------
logging.info("============================================================")
logging.info("STEP 5: POST-TRAINING PROTECTED ARTIFACT HASH VERIFICATION")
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
            logging.info(f"UNCHANGED: {pf.name} | MD5: {new_hash}")

assert hash_mismatches == 0, f"PROTECTED ARTIFACT VIOLATION: {hash_mismatches} files altered!"
logging.info(f"All {len(pre_hashes)} protected artifacts verified 100% UNCHANGED.")

# -----------------------------------------------------------------------------
# STEP 6: WRITE DETAILED STR MODEL B TRAINING REPORT
# -----------------------------------------------------------------------------
r_cnt = (df["target"] == 1).sum()
s_cnt = (df["target"] == 0).sum()

report_content = f"""# STR Model B — Genomic XGBoost Model Training Report

## 1. Executive Summary
STR (Streptomycin) Model B — Genomic XGBoost has been trained and evaluated strictly according to the approved multimodal pipeline methodology.
The model utilizes binary logistic classification (`objective="binary:logistic"`, `eval_metric="logloss"`) over 36 approved genomic features.

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic or treatment decision system.

---

## 2. Dataset & Split Summary
- **Total Conditions**: {len(df)}
- **Unique Patients**: {df['patient_id'].nunique()}
- **Train Partition**: {len(train_df)} conditions ({train_df['patient_id'].nunique()} unique patients)
- **Validation Partition**: {len(val_df)} conditions ({val_df['patient_id'].nunique()} unique patients)
- **Test Partition**: {len(test_df)} conditions ({test_df['patient_id'].nunique()} unique patients)
- **Resistant Count (Target = 1)**: {r_cnt} ({(r_cnt/len(df))*100:.2f}%)
- **Sensitive Count (Target = 0)**: {s_cnt} ({(s_cnt/len(df))*100:.2f}%)
- **Train Class Balance**: 425 Resistant / 255 Sensitive
- **Class Weighting (`scale_pos_weight`)**: `None` (Consistent with project design; empirical baseline calibration preserved)
- **Feature Count**: 36 approved genomic predictor features
- **Patient Overlap across Global Partitions**: ZERO (Verified)

---

## 3. Five-Fold Patient-Level OOF Methodology
- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Group Identifier**: `patient_id`
- **Stratification Target**: STR Binary Target (`target`)
- **Fold-Specific Scaling**: `StandardScaler` fitted strictly on fold-training data only. Held-out fold data transformed using fold scaler.
- **Early Stopping**: Inner patient-grouped validation split inside fold-train using `eval_metric="logloss"`. Outer holdout remained completely unseen until final prediction.
- **OOF Coverage**: Exactly 680 predictions (100% of train conditions), 0 duplicates, 0 missing, 0 patient/target mismatches.

### Fold Summaries
"""

for f in fold_summaries:
    report_content += f"- **Fold {f['fold']}**: Train={f['train_rows']} rows, Holdout={f['holdout_rows']} rows | Holdout ROC-AUC = {f['holdout_auc']:.4f}\n"

report_content += f"""
---

## 4. Model Evaluation Results

### Out-Of-Fold (OOF) Metrics (N = {len(oof_df)})
```
{format_metrics(oof_metrics)}
```
- **Probability Range**: [{oof_df['genomic_prob'].min():.4f}, {oof_df['genomic_prob'].max():.4f}]

---

### Primary Validation Metrics (N = {len(val_df)})
```
{format_metrics(val_metrics)}
```
- **Probability Range**: [{val_probs.min():.4f}, {val_probs.max():.4f}]

---

### Primary Test Metrics (Untouched, N = {len(test_df)})
```
{format_metrics(test_metrics)}
```
- **Probability Range**: [{test_probs.min():.4f}, {test_probs.max():.4f}]

---

## 5. Protected Artifact Integrity
- Verified {len(pre_hashes)} protected artifacts across RIF, INH, EMB, and STR Model A.
- **Hash Mismatches**: 0 / {len(pre_hashes)} (100% UNCHANGED)

---

## 6. Model Hyperparameters & Selection
- **Objective**: `binary:logistic`
- **Eval Metric**: `logloss`
- **Selected Best Hyperparameters**: {best_params}
- **Validation ROC-AUC**: {best_auc:.4f}
- **Primary Model Checkpoint**: `backend/models/str/str_xgboost_best.json`
- **Primary Scaler Checkpoint**: `backend/models/str/str_xgboost_scaler.joblib`

---

## 7. Limitations & Scope Notice
1. Genomic features are fixed to the 36 approved predictors.
2. The classification threshold of 0.5 is provisional; decision-threshold optimization will be performed during multimodal fusion (Model C).
3. Clinical validation is required prior to real-world diagnostic deployment.
"""

report_path = RESULTS_DIR / "str_genomic_training_report.md"
with open(report_path, "w") as f:
    f.write(report_content)

logging.info(f"Training report successfully written to {report_path}")
logging.info("STR MODEL B TRAINING COMPLETE.")
