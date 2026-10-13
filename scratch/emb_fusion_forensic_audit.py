import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import expit
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, average_precision_score

ROOT = Path(r"C:\Users\Ullas gowda\OneDrive\Desktop\Major Project")
PROC = ROOT / "datasets" / "processed"
RESULTS_DIR = PROC / "model_results" / "emb"
MODELS_DIR = ROOT / "backend" / "models" / "emb"
EPSILON = 1e-6

def safe_logit(p, eps=EPSILON):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

def md5(fname):
    hash_md5 = hashlib.md5()
    with open(fname, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b''):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

print("=" * 80)
print("EMB MODEL C — FUSION PROBABILITY BEHAVIOR FORENSIC AUDIT")
print("=" * 80)

# -----------------------------------------------------------------------------
# STEP 1: VERIFY FUSION TEST PREDICTIONS
# -----------------------------------------------------------------------------
print("\n--- 1. VERIFY FUSION TEST PREDICTIONS ---")
fus_test_path = RESULTS_DIR / "emb_fusion_test_preds.csv"
fus_test = pd.read_csv(fus_test_path)
p_test = fus_test["fusion_prob"].values

print(f"File Path: {fus_test_path}")
print(f"Number of rows: {len(fus_test)}")
print(f"Unique condition_ids: {fus_test['condition_id'].nunique()}")
print(f"Minimum probability: {np.min(p_test):.6f}")
print(f"Maximum probability: {np.max(p_test):.6f}")
print(f"Mean probability: {np.mean(p_test):.6f}")
print(f"Median probability: {np.median(p_test):.6f}")
print(f"Standard deviation: {np.std(p_test):.6f}")
print(f"Count >= 0.5: {np.sum(p_test >= 0.5)}")
print(f"Count < 0.5: {np.sum(p_test < 0.5)}")
print(f"Number of unique probability values: {len(np.unique(p_test))}")

# -----------------------------------------------------------------------------
# STEP 2: CHECK FUSION MODEL MATHEMATICS
# -----------------------------------------------------------------------------
print("\n--- 2. CHECK FUSION MODEL MATHEMATICS ---")
json_path = MODELS_DIR / "emb_fusion_logistic_regression.json"
joblib_path = MODELS_DIR / "emb_fusion_logistic_regression.joblib"

print(f"JSON model path exists: {json_path.exists()}")
print(f"Joblib model path exists: {joblib_path.exists()}")

with open(json_path) as f:
    model_dict = json.load(f)

cxr_coef = model_dict["weights"]["cxr_logit_coef"]
gen_coef = model_dict["weights"]["genomic_logit_coef"]
intercept = model_dict["intercept"]

print(f"Stored CXR coefficient: {cxr_coef:.6f}")
print(f"Stored Genomic coefficient: {gen_coef:.6f}")
print(f"Stored Intercept: {intercept:.6f}")
print(f"Stored C parameter: {model_dict['selected_C']}")

# -----------------------------------------------------------------------------
# STEP 3: CHECK BASE-MODEL TEST PROBABILITY DISTRIBUTIONS
# -----------------------------------------------------------------------------
print("\n--- 3. CHECK BASE-MODEL TEST PROBABILITY DISTRIBUTIONS ---")
cxr_test = pd.read_csv(RESULTS_DIR / "emb_cxr_primary_test_preds.csv")
gen_test = pd.read_csv(RESULTS_DIR / "emb_genomic_primary_test_preds.csv")

p_cxr = cxr_test["emb_cxr_prob"].values
p_gen = gen_test["genomic_prob"].values

print("CXR Primary Test Probabilities:")
print(f"  Min: {np.min(p_cxr):.6f} | Max: {np.max(p_cxr):.6f} | Mean: {np.mean(p_cxr):.6f} | Median: {np.median(p_cxr):.6f} | Std: {np.std(p_cxr):.6f}")
print(f"  Count >= 0.5: {np.sum(p_cxr >= 0.5)} | Count < 0.5: {np.sum(p_cxr < 0.5)}")

print("Genomic Primary Test Probabilities:")
print(f"  Min: {np.min(p_gen):.6f} | Max: {np.max(p_gen):.6f} | Mean: {np.mean(p_gen):.6f} | Median: {np.median(p_gen):.6f} | Std: {np.std(p_gen):.6f}")
print(f"  Count >= 0.5: {np.sum(p_gen >= 0.5)} | Count < 0.5: {np.sum(p_gen < 0.5)}")

l_cxr = safe_logit(p_cxr)
l_gen = safe_logit(p_gen)

print("CXR Primary Test Logits:")
print(f"  Min: {np.min(l_cxr):.6f} | Max: {np.max(l_cxr):.6f} | Mean: {np.mean(l_cxr):.6f} | Median: {np.median(l_cxr):.6f}")

print("Genomic Primary Test Logits:")
print(f"  Min: {np.min(l_gen):.6f} | Max: {np.max(l_gen):.6f} | Mean: {np.mean(l_gen):.6f} | Median: {np.median(l_gen):.6f}")

# -----------------------------------------------------------------------------
# STEP 4: RECOMPUTE FUSION TEST PROBABILITIES INDEPENDENTLY
# -----------------------------------------------------------------------------
print("\n--- 4. INDEPENDENT RECOMPUTATION OF FUSION TEST PROBABILITIES ---")
z_recomp = intercept + cxr_coef * l_cxr + gen_coef * l_gen
p_recomp = expit(z_recomp)

max_diff = np.max(np.abs(p_recomp - p_test))
print(f"Maximum absolute difference between recomputed and saved test probabilities: {max_diff:.12e}")
print(f"Exact match within 1e-12 tolerance: {max_diff < 1e-12}")

# -----------------------------------------------------------------------------
# STEP 5: CHECK VALIDATION DISTRIBUTION
# -----------------------------------------------------------------------------
print("\n--- 5. CHECK VALIDATION DISTRIBUTION ---")
fus_val = pd.read_csv(RESULTS_DIR / "emb_fusion_primary_val_preds.csv")
p_val = fus_val["fusion_prob"].values
print(f"Validation Rows: {len(fus_val)}")
print(f"Validation Min: {np.min(p_val):.6f} | Max: {np.max(p_val):.6f} | Mean: {np.mean(p_val):.6f} | Median: {np.median(p_val):.6f} | Std: {np.std(p_val):.6f}")
print(f"Validation Count >= 0.5: {np.sum(p_val >= 0.5)} | Count < 0.5: {np.sum(p_val < 0.5)}")

# -----------------------------------------------------------------------------
# STEP 6: CHECK OOF FUSION DISTRIBUTION
# -----------------------------------------------------------------------------
print("\n--- 6. CHECK OOF FUSION DISTRIBUTION ---")
fus_oof = pd.read_csv(RESULTS_DIR / "emb_fusion_oof_preds.csv")
p_oof = fus_oof["fusion_prob"].values
print(f"OOF Rows: {len(fus_oof)}")
print(f"OOF Min: {np.min(p_oof):.6f} | Max: {np.max(p_oof):.6f} | Mean: {np.mean(p_oof):.6f} | Median: {np.median(p_oof):.6f} | Std: {np.std(p_oof):.6f}")
print(f"OOF Count >= 0.5: {np.sum(p_oof >= 0.5)} | Count < 0.5: {np.sum(p_oof < 0.5)}")

# -----------------------------------------------------------------------------
# STEP 7: VERIFY TARGET PREVALENCE
# -----------------------------------------------------------------------------
print("\n--- 7. VERIFY TARGET PREVALENCE ---")
df_splits = pd.read_csv(PROC / "splits_emb.csv")
df_feat = pd.read_csv(PROC / "genomic_features_emb.csv")
df = pd.merge(df_feat, df_splits[["condition_id", "split"]], on="condition_id")

tr_df = df[df["split"] == "train"]
va_df = df[df["split"] == "validation"]
te_df = df[df["split"] == "test"]

print(f"Train/OOF Target Prevalence: {tr_df['target'].sum()} / {len(tr_df)} ({tr_df['target'].mean()*100:.2f}%)")
print(f"Validation Target Prevalence: {va_df['target'].sum()} / {len(va_df)} ({va_df['target'].mean()*100:.2f}%)")
print(f"Test Target Prevalence: {te_df['target'].sum()} / {len(te_df)} ({te_df['target'].mean()*100:.2f}%)")

print("Target encoding check:")
print(f"  Target values in dataset: {sorted(df['target'].unique())} (0 = Sensitive, 1 = Resistant)")

# -----------------------------------------------------------------------------
# STEP 8: THRESHOLD ANALYSIS (READ-ONLY)
# -----------------------------------------------------------------------------
print("\n--- 8. THRESHOLD ANALYSIS (READ-ONLY ON TEST SET) ---")
y_test = fus_test["target"].values
thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

print(f"{'Threshold':<10} | {'Acc':<8} | {'BalAcc':<8} | {'Prec':<8} | {'Sens':<8} | {'Spec':<8} | {'F1':<8} | {'TP':<4} {'FP':<4} {'TN':<4} {'FN':<4}")
print("-" * 80)
for th in thresholds:
    y_pred = (p_test >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = f1_score(y_test, y_pred, zero_division=0)
    bal_acc = 0.5 * (sens + spec)
    acc = accuracy_score(y_test, y_pred)
    print(f"{th:<10.2f} | {acc:<8.4f} | {bal_acc:<8.4f} | {prec:<8.4f} | {sens:<8.4f} | {spec:<8.4f} | {f1:<8.4f} | {tp:<4} {fp:<4} {tn:<4} {fn:<4}")

# -----------------------------------------------------------------------------
# STEP 9: BASE-MODEL OOF PROBABILITY AND LOGIT DISTRIBUTION ANALYSIS
# -----------------------------------------------------------------------------
print("\n--- BASE-MODEL OOF PROBABILITY AND LOGIT DISTRIBUTION ANALYSIS ---")
cxr_oof = pd.read_csv(RESULTS_DIR / "emb_cxr_oof_preds.csv")
gen_oof = pd.read_csv(RESULTS_DIR / "emb_genomic_oof_preds.csv")

p_cxr_oof = cxr_oof["emb_cxr_prob"].values if "emb_cxr_prob" in cxr_oof.columns else cxr_oof["cxr_prob"].values
p_gen_oof = gen_oof["genomic_prob"].values

l_cxr_oof = safe_logit(p_cxr_oof)
l_gen_oof = safe_logit(p_gen_oof)

print("CXR OOF Probs:")
print(f"  Min: {np.min(p_cxr_oof):.6f} | Max: {np.max(p_cxr_oof):.6f} | Mean: {np.mean(p_cxr_oof):.6f} | Median: {np.median(p_cxr_oof):.6f} | Std: {np.std(p_cxr_oof):.6f}")
print("CXR OOF Logits:")
print(f"  Min: {np.min(l_cxr_oof):.6f} | Max: {np.max(l_cxr_oof):.6f} | Mean: {np.mean(l_cxr_oof):.6f} | Median: {np.median(l_cxr_oof):.6f}")

print("Genomic OOF Probs:")
print(f"  Min: {np.min(p_gen_oof):.6f} | Max: {np.max(p_gen_oof):.6f} | Mean: {np.mean(p_gen_oof):.6f} | Median: {np.median(p_gen_oof):.6f} | Std: {np.std(p_gen_oof):.6f}")
print("Genomic OOF Logits:")
print(f"  Min: {np.min(l_gen_oof):.6f} | Max: {np.max(l_gen_oof):.6f} | Mean: {np.mean(l_gen_oof):.6f} | Median: {np.median(l_gen_oof):.6f}")

# Recompute linear combination z_oof
z_oof = intercept + cxr_coef * l_cxr_oof + gen_coef * l_gen_oof
print("Fusion Linear Combination z_oof:")
print(f"  Min: {np.min(z_oof):.6f} | Max: {np.max(z_oof):.6f} | Mean: {np.mean(z_oof):.6f} | Median: {np.median(z_oof):.6f}")

print("\nFORENSIC AUDIT COMPLETED.")
