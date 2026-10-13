import os
import sys
import random
import logging
import hashlib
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
RESULTS_DIR = PROC / "model_results" / "emb"
MODELS_DIR = ROOT / "backend" / "models" / "emb"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

LOG_FILE = RESULTS_DIR / "emb_genomic_training.log"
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
logging.info("EMB MODEL B: GENOMIC XGBOOST FULL TRAINING PIPELINE")
logging.info("============================================================")

# -----------------------------------------------------------------------------
# STEP 9 PRE-EXECUTION: RECORD PROTECTED HASHES
# -----------------------------------------------------------------------------
protected_files = [
    PROC / "genomic_features_emb.csv",
    PROC / "splits_emb.csv",
    RESULTS_DIR / "emb_cxr_oof_preds.csv",
    RESULTS_DIR / "emb_cxr_primary_val_preds.csv",
    RESULTS_DIR / "emb_cxr_primary_test_preds.csv",
    RESULTS_DIR / "emb_cxr_training_report.md",
]

inh_dir = PROC / "model_results" / "inh"
if inh_dir.exists():
    for f in inh_dir.glob("*.*"):
        protected_files.append(f)

pre_hashes = {}
for pf in protected_files:
    if pf.exists():
        pre_hashes[str(pf)] = md5(pf)

# -----------------------------------------------------------------------------
# STEP 1 & 2: DATA LOADING & PRE-FLIGHT
# -----------------------------------------------------------------------------
logging.info("STEP 1 & 2: DATA LOADING & INTEGRITY VERIFICATION")

gf_path = PROC / "genomic_features_emb.csv"
sp_path = PROC / "splits_emb.csv"

df_feat = pd.read_csv(gf_path)
df_split = pd.read_csv(sp_path)

df = pd.merge(df_feat, df_split[["condition_id", "split"]], on="condition_id")
assert len(df) == 2172, f"Expected 2172 EMB conditions, found {len(df)}"
assert df["patient_id"].nunique() == 2171, f"Expected 2171 unique patients, found {df['patient_id'].nunique()}"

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

leak_cols = [c for c in PREDICTOR_FEATURES if "dst" in c.lower() or "wgs" in c.lower() or c in ["target", "condition_id", "patient_id"]]
assert not leak_cols, f"LEAKAGE DETECTED: {leak_cols}"

for col in PREDICTOR_FEATURES:
    assert df[col].isna().sum() == 0, f"Missing values in {col}"
    assert np.isinf(df[col]).sum() == 0, f"Infinite values in {col}"

assert df["target"].isin([0, 1]).all(), "Target must be 0 or 1"

tr_mask = df["split"] == "train"
va_mask = df["split"] == "validation"
te_mask = df["split"] == "test"

assert tr_mask.sum() == 1505, f"Expected 1505 train rows, got {tr_mask.sum()}"
assert va_mask.sum() == 224, f"Expected 224 val rows, got {va_mask.sum()}"
assert te_mask.sum() == 443, f"Expected 443 test rows, got {te_mask.sum()}"

train_df = df[tr_mask].reset_index(drop=True)
val_df = df[va_mask].reset_index(drop=True)
test_df = df[te_mask].reset_index(drop=True)

# Patient overlap check
tr_pts = set(train_df["patient_id"])
va_pts = set(val_df["patient_id"])
te_pts = set(test_df["patient_id"])

assert len(tr_pts & va_pts) == 0, "Train-Val patient leakage!"
assert len(tr_pts & te_pts) == 0, "Train-Test patient leakage!"
assert len(va_pts & te_pts) == 0, "Val-Test patient leakage!"

logging.info("Pre-flight data integrity verification PASSED.")

# -----------------------------------------------------------------------------
# STEP 3 & 4 & 5: FIVE-FOLD PATIENT-LEVEL OOF GENERATION & SCALING
# -----------------------------------------------------------------------------
logging.info("============================================================")
logging.info("STEP 3-5: OOF GENERATION & XGBOOST TRAINING (5 FOLDS)")
logging.info("============================================================")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_preds_list = []

for fold, (tr_idx, val_idx) in enumerate(cv.split(train_df, train_df["target"], train_df["patient_id"]), 1):
    logging.info(f"--- FOLD {fold} ---")
    f_tr = train_df.iloc[tr_idx].reset_index(drop=True)
    f_va = train_df.iloc[val_idx].reset_index(drop=True)
    
    pt_tr = set(f_tr["patient_id"])
    pt_va = set(f_va["patient_id"])
    assert not (pt_tr & pt_va), f"Fold {fold}: Patient leakage detected!"
    logging.info(f"  Fold {fold} Train: {len(f_tr)} conditions, Holdout: {len(f_va)} conditions. Patient Leakage Safe: YES")

    scaler = StandardScaler()
    X_f_tr = scaler.fit_transform(f_tr[PREDICTOR_FEATURES])
    X_f_va = scaler.transform(f_va[PREDICTOR_FEATURES])
    y_f_tr = f_tr["target"].values
    y_f_va = f_va["target"].values
    
    joblib.dump(scaler, CHECKPOINTS_DIR / f"emb_genomic_scaler_fold_{fold}.joblib")
    
    # Inner split for early stopping inside fold-train
    inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner_tr_idx, inner_val_idx = next(inner_cv.split(f_tr, f_tr["target"], f_tr["patient_id"]))
    
    X_inner_tr = X_f_tr[inner_tr_idx]
    y_inner_tr = y_f_tr[inner_tr_idx]
    X_inner_val = X_f_tr[inner_val_idx]
    y_inner_val = y_f_tr[inner_val_idx]
    
    xgb_fold = xgb.XGBClassifier(
        max_depth=4, learning_rate=0.03, n_estimators=200,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", early_stopping_rounds=15, random_state=SEED
    )
    xgb_fold.fit(X_inner_tr, y_inner_tr, eval_set=[(X_inner_val, y_inner_val)], verbose=False)
    
    xgb_fold.save_model(CHECKPOINTS_DIR / f"emb_genomic_xgb_fold_{fold}.json")
    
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
    logging.info(f"  Fold {fold} Holdout ROC-AUC: {roc_auc_score(y_f_va, f_va_probs):.4f}")

oof_df = pd.concat(oof_preds_list, ignore_index=True)

logging.info("============================================================")
logging.info("OOF OUTPUT VERIFICATION")
logging.info("============================================================")
assert len(oof_df) == 1505, f"Expected 1505 OOF predictions, got {len(oof_df)}"
assert oof_df["condition_id"].nunique() == 1505, "Duplicate condition_ids in OOF!"
assert oof_df["genomic_prob"].isna().sum() == 0, "Missing probabilities in OOF!"
assert set(oof_df["condition_id"]) == set(train_df["condition_id"]), "OOF conditions do not match train split!"

oof_csv_path = RESULTS_DIR / "emb_genomic_oof_preds.csv"
oof_df.to_csv(oof_csv_path, index=False)
logging.info(f"OOF predictions saved to {oof_csv_path}")

oof_metrics = compute_metrics(oof_df["target"].values, oof_df["genomic_prob"].values)
logging.info("\nOOF EVALUATION METRICS:\n" + format_metrics(oof_metrics))

# -----------------------------------------------------------------------------
# STEP 6 & 7: PRIMARY GENOMIC MODEL
# -----------------------------------------------------------------------------
logging.info("============================================================")
logging.info("STEP 6 & 7: PRIMARY GENOMIC MODEL TRAINING")
logging.info("============================================================")

primary_scaler = StandardScaler()
X_tr_full = primary_scaler.fit_transform(train_df[PREDICTOR_FEATURES])
X_va_full = primary_scaler.transform(val_df[PREDICTOR_FEATURES])
X_te_full = primary_scaler.transform(test_df[PREDICTOR_FEATURES])

y_tr_full = train_df["target"].values
y_va_full = val_df["target"].values
y_te_full = test_df["target"].values

joblib.dump(primary_scaler, MODELS_DIR / "emb_xgboost_scaler.joblib")

param_grid = [
    {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 200, "subsample": 0.8},
    {"max_depth": 4, "learning_rate": 0.03, "n_estimators": 200, "subsample": 0.8},
    {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 150, "subsample": 0.7},
]

best_xgb = None
best_auc = 0.0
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

logging.info(f"Selected Best Primary Model Hyperparameters: {best_params} (Val ROC-AUC: {best_auc:.4f})")
best_xgb.save_model(MODELS_DIR / "emb_xgboost_best.json")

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

val_csv_path = RESULTS_DIR / "emb_genomic_primary_val_preds.csv"
test_csv_path = RESULTS_DIR / "emb_genomic_primary_test_preds.csv"

val_preds_df.to_csv(val_csv_path, index=False)
test_preds_df.to_csv(test_csv_path, index=False)

val_metrics = compute_metrics(val_df["target"].values, val_probs)
test_metrics = compute_metrics(test_df["target"].values, test_probs)

logging.info("\nPRIMARY VALIDATION METRICS:\n" + format_metrics(val_metrics))
logging.info("\nPRIMARY TEST METRICS:\n" + format_metrics(test_metrics))

# -----------------------------------------------------------------------------
# STEP 9 POST-EXECUTION HASH VERIFICATION
# -----------------------------------------------------------------------------
logging.info("============================================================")
logging.info("STEP 9 POST-EXECUTION: PROTECTED ARTIFACT HASH VERIFICATION")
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
            logging.error(f"HASH MISMATCH: {pf.name}")
            hash_mismatches += 1
        else:
            logging.info(f"UNCHANGED: {pf.name} | MD5: {new_hash}")

assert hash_mismatches == 0, f"PROTECTED ARTIFACT VIOLATION: {hash_mismatches} files altered!"

# -----------------------------------------------------------------------------
# STEP 10: WRITE DETAILED EMB MODEL B TRAINING REPORT
# -----------------------------------------------------------------------------
r_cnt = (df["target"] == 1).sum()
s_cnt = (df["target"] == 0).sum()

report_content = f"""# EMB Model B — Genomic XGBoost Model Training Report

## 1. Executive Summary
EMB (Ethambutol) Model B — Genomic XGBoost has been trained and evaluated strictly according to the approved project methodology.
The model utilizes binary logistic classification (`eval_metric="logloss"`) over 36 approved genomic features.

> [!IMPORTANT]
> The classification threshold of 0.5 used in this report is a provisional research threshold and is NOT clinically validated. This model is a research prototype and MUST NOT be described as a clinical diagnostic system.

---

## 2. Dataset & Split Summary
- **Total Conditions**: {len(df)}
- **Unique Patients**: {df['patient_id'].nunique()}
- **Train Partition**: {len(train_df)} conditions
- **Validation Partition**: {len(val_df)} conditions
- **Test Partition**: {len(test_df)} conditions
- **Resistant Count (Target = 1)**: {r_cnt} ({(r_cnt/len(df))*100:.2f}%)
- **Sensitive Count (Target = 0)**: {s_cnt} ({(s_cnt/len(df))*100:.2f}%)
- **Feature Count**: 36 approved genomic predictor features
- **Patient Overlap across Global Partitions**: ZERO (Verified)


---

## 3. Five-Fold Patient-Level OOF Methodology
- **Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
- **Group Identifier**: `patient_id`
- **Stratification Target**: EMB Binary Target (`target`)
- **Fold-Specific Scaling**: `StandardScaler` fitted strictly on fold-training data only. Held-out fold data transformed using fold scaler.
- **Early Stopping**: Inner patient-grouped validation split inside fold-train using `eval_metric="logloss"`. Outer holdout remained completely unseen until final prediction.
- **OOF Coverage**: Exactly 1,505 predictions (100% of train conditions), 0 duplicates, 0 missing, 0 patient/target mismatches.

---

## 4. Model Evaluation Results

### Out-Of-Fold (OOF) Metrics (N = 1,505)
```
{format_metrics(oof_metrics)}
```
- **Probability Range**: [{oof_df['genomic_prob'].min():.4f}, {oof_df['genomic_prob'].max():.4f}]

---

### Primary Validation Metrics (N = 224)
```
{format_metrics(val_metrics)}
```
- **Probability Range**: [{val_probs.min():.4f}, {val_probs.max():.4f}]

---

### Primary Test Metrics (N = 443)
```
{format_metrics(test_metrics)}
```
- **Probability Range**: [{test_probs.min():.4f}, {test_probs.max():.4f}]

---

## 5. Protected Artifact Integrity
- **EMB Genomic Dataset (`genomic_features_emb.csv`)**: UNCHANGED
- **EMB Split File (`splits_emb.csv`)**: UNCHANGED
- **EMB CXR Model A OOF Predictions (`emb_cxr_oof_preds.csv`)**: UNCHANGED
- **EMB CXR Model A Validation Predictions**: UNCHANGED
- **EMB CXR Model A Test Predictions**: UNCHANGED
- **INH Final Artifacts**: UNCHANGED (All hashes verified)
- **Hash Mismatches**: 0 / {len(pre_hashes)}

---

## 6. Model Hyperparameters & Selection
- **Objective**: `binary:logistic`
- **Eval Metric**: `logloss`
- **Best Hyperparameters**: {best_params}
- **Primary Model Checkpoint**: `backend/models/emb/emb_xgboost_best.json`
- **Primary Scaler Checkpoint**: `backend/models/emb/emb_xgboost_scaler.joblib`

---

## 7. Limitations
1. Genomic features are fixed to the 36 approved predictors.
2. Threshold of 0.5 is provisional; decision-threshold optimization should be performed during multimodal fusion (Model C).
3. Clinical validation is required prior to real-world diagnostic deployment.
"""

report_path = RESULTS_DIR / "emb_genomic_training_report.md"
with open(report_path, "w") as f:
    f.write(report_content)

logging.info(f"Training report successfully written to {report_path}")
logging.info("EMB MODEL B TRAINING COMPLETE.")
