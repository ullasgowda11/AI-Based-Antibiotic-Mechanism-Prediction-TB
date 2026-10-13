"""
EXP-02A: Raw Genomics -> Rifampicin DST  (XGBoost)
EXP-02B: WGS Rifampicin Benchmark       (XGBoost + wgs_rif_call)

Generates prediction CSVs, checkpoints, scaler, and log.
"""
import os, sys, random, logging, json
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    f1_score, confusion_matrix
)

# ── Paths ──────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)

GEN_PATH    = os.path.join(ROOT, "datasets", "processed", "genomic_features.csv")
BENCH_PATH  = os.path.join(ROOT, "datasets", "processed", "genomic_features_benchmark.csv")
PRED_DIR    = os.path.join(ROOT, "datasets", "processed", "model_predictions")
CKPT_DIR    = os.path.join(BASE, "models", "checkpoints")
LOG_FILE    = os.path.join(BASE, "logs", "exp02_genomics_training.log")

os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)

# ── Logging ─────────────────────────────────────────────────────────────
logging.basicConfig(
    filename=LOG_FILE, filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler(sys.stdout)
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

SEED = 42
random.seed(SEED); np.random.seed(SEED)

# ── Metrics ──────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec    = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec    = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1      = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = 0.5 * (sens + spec)
    acc     = accuracy_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc  = average_precision_score(y_true, y_prob)
    return dict(roc_auc=roc_auc, pr_auc=pr_auc, sensitivity=sens,
                specificity=spec, precision=prec, f1=f1,
                balanced_accuracy=bal_acc, accuracy=acc,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))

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
    logging.info(f"  TN={m['tn']}  FP={m['fp']}  FN={m['fn']}  TP={m['tp']}")

# ── Grid ──────────────────────────────────────────────────────────────────
PARAM_GRID = [
    {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 150, "subsample": 0.8, "colsample_bytree": 0.8},
    {"max_depth": 4, "learning_rate": 0.03, "n_estimators": 150, "subsample": 0.8, "colsample_bytree": 0.8},
    {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 200, "subsample": 0.8, "colsample_bytree": 0.8},
    {"max_depth": 5, "learning_rate": 0.03, "n_estimators": 150, "subsample": 0.8, "colsample_bytree": 0.8},
    {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 150, "subsample": 0.7, "colsample_bytree": 0.7},
]

DROP_COLS = ["condition_id", "patient_id", "split", "dst_pheno_rifampicin"]
NUM_COLS  = ["age_of_onset", "n_genomic_specimens", "n_sequencing_runs"]

# ── EXP-02A ───────────────────────────────────────────────────────────────
def run_exp02a():
    logging.info("\n" + "="*56)
    logging.info("EXP-02A: Raw Genomics -> Rifampicin DST")
    logging.info("="*56)

    df = pd.read_csv(GEN_PATH)
    feat_cols = [c for c in df.columns if c not in DROP_COLS]

    # Safety check: wgs_rif must not be present
    wgs_cols = [c for c in feat_cols if "wgs_rif" in c.lower()]
    assert len(wgs_cols) == 0, f"LEAKAGE DETECTED: {wgs_cols}"
    logging.info(f"Feature count (EXP-02A): {len(feat_cols)}")
    logging.info(f"WGS-rif leakage check: PASSED (0 columns)")

    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "validation"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    logging.info(f"Train={len(tr)} | Val={len(va)} | Test={len(te)}")

    y_tr = (tr["dst_pheno_rifampicin"] == "R").astype(int).values
    y_va = (va["dst_pheno_rifampicin"] == "R").astype(int).values
    y_te = (te["dst_pheno_rifampicin"] == "R").astype(int).values

    # Scale numeric cols — fit on train only
    num_present = [c for c in NUM_COLS if c in feat_cols]
    scaler = StandardScaler()
    X_tr = tr[feat_cols].copy()
    X_va = va[feat_cols].copy()
    X_te = te[feat_cols].copy()
    if num_present:
        X_tr[num_present] = scaler.fit_transform(X_tr[num_present])
        X_va[num_present] = scaler.transform(X_va[num_present])
        X_te[num_present] = scaler.transform(X_te[num_present])

    scaler_path = os.path.join(CKPT_DIR, "exp02a_scaler.joblib")
    joblib.dump(scaler, scaler_path)
    logging.info(f"Scaler saved: {scaler_path}")

    # Grid search on validation
    best_va_auc, best_model, best_params = 0.0, None, None
    for params in PARAM_GRID:
        m = xgb.XGBClassifier(**params, random_state=SEED,
                               eval_metric="logloss", tree_method="hist")
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        va_probs = m.predict_proba(X_va)[:, 1]
        va_auc = roc_auc_score(y_va, va_probs)
        logging.info(f"  {params} -> Val AUC: {va_auc:.4f}")
        if va_auc > best_va_auc:
            best_va_auc, best_model, best_params = va_auc, m, params

    logging.info(f"\nBest params: {best_params}")
    logging.info(f"Best Val AUC: {best_va_auc:.4f}")

    ckpt_path = os.path.join(CKPT_DIR, "exp02a_xgboost_best.json")
    best_model.save_model(ckpt_path)
    logging.info(f"Model saved: {ckpt_path}")

    # Metrics on all splits
    tr_prob = best_model.predict_proba(X_tr)[:, 1]
    va_prob = best_model.predict_proba(X_va)[:, 1]
    te_prob = best_model.predict_proba(X_te)[:, 1]

    m_tr = compute_metrics(y_tr, tr_prob)
    m_va = compute_metrics(y_va, va_prob)
    m_te = compute_metrics(y_te, te_prob)

    log_metrics("TRAIN METRICS (N=1598)", m_tr)
    log_metrics("VALIDATION METRICS (N=229)", m_va)
    log_metrics("*** FINAL TEST METRICS (N=457) ***", m_te)

    # Save predictions CSV
    df_tr_out = pd.DataFrame({"condition_id": tr["condition_id"], "patient_id": tr["patient_id"],
                               "split": "train",      "target": y_tr, "genomics_prob": tr_prob})
    df_va_out = pd.DataFrame({"condition_id": va["condition_id"], "patient_id": va["patient_id"],
                               "split": "validation", "target": y_va, "genomics_prob": va_prob})
    df_te_out = pd.DataFrame({"condition_id": te["condition_id"], "patient_id": te["patient_id"],
                               "split": "test",       "target": y_te, "genomics_prob": te_prob})
    out = pd.concat([df_tr_out, df_va_out, df_te_out], ignore_index=True)
    out_path = os.path.join(PRED_DIR, "exp02a_genomics_preds.csv")
    out.to_csv(out_path, index=False)
    logging.info(f"Predictions saved: {out_path}")
    logging.info("EXP-02A COMPLETE")
    return m_te, scaler, num_present

# ── EXP-02B ───────────────────────────────────────────────────────────────
def run_exp02b(scaler_2a, num_present_2a):
    logging.info("\n" + "="*56)
    logging.info("EXP-02B: WGS Rifampicin Benchmark")
    logging.info("="*56)

    df = pd.read_csv(BENCH_PATH)
    feat_cols = [c for c in df.columns if c not in DROP_COLS]
    wgs_cols = [c for c in feat_cols if "wgs_rif" in c.lower()]
    logging.info(f"Feature count (EXP-02B): {len(feat_cols)}")
    logging.info(f"WGS-rif benchmark columns: {wgs_cols}")

    tr = df[df["split"] == "train"].reset_index(drop=True)
    va = df[df["split"] == "validation"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    logging.info(f"Train={len(tr)} | Val={len(va)} | Test={len(te)}")

    y_tr = (tr["dst_pheno_rifampicin"] == "R").astype(int).values
    y_va = (va["dst_pheno_rifampicin"] == "R").astype(int).values
    y_te = (te["dst_pheno_rifampicin"] == "R").astype(int).values

    # Use 02A scaler for the same numeric cols
    X_tr = tr[feat_cols].copy()
    X_va = va[feat_cols].copy()
    X_te = te[feat_cols].copy()
    num_in_bench = [c for c in num_present_2a if c in feat_cols]
    if num_in_bench:
        X_tr[num_in_bench] = scaler_2a.transform(X_tr[num_in_bench])
        X_va[num_in_bench] = scaler_2a.transform(X_va[num_in_bench])
        X_te[num_in_bench] = scaler_2a.transform(X_te[num_in_bench])

    best_va_auc, best_model, best_params = 0.0, None, None
    for params in PARAM_GRID:
        m = xgb.XGBClassifier(**params, random_state=SEED,
                               eval_metric="logloss", tree_method="hist")
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        va_probs = m.predict_proba(X_va)[:, 1]
        va_auc = roc_auc_score(y_va, va_probs)
        logging.info(f"  {params} -> Val AUC: {va_auc:.4f}")
        if va_auc > best_va_auc:
            best_va_auc, best_model, best_params = va_auc, m, params

    logging.info(f"\nBest params: {best_params}")
    logging.info(f"Best Val AUC: {best_va_auc:.4f}")

    ckpt_path = os.path.join(CKPT_DIR, "exp02b_xgboost_benchmark.json")
    best_model.save_model(ckpt_path)
    logging.info(f"Model saved: {ckpt_path}")

    tr_prob = best_model.predict_proba(X_tr)[:, 1]
    va_prob = best_model.predict_proba(X_va)[:, 1]
    te_prob = best_model.predict_proba(X_te)[:, 1]

    m_tr = compute_metrics(y_tr, tr_prob)
    m_va = compute_metrics(y_va, va_prob)
    m_te = compute_metrics(y_te, te_prob)

    log_metrics("TRAIN METRICS (N=1598)", m_tr)
    log_metrics("VALIDATION METRICS (N=229)", m_va)
    log_metrics("*** FINAL TEST METRICS (N=457) ***", m_te)

    df_tr_out = pd.DataFrame({"condition_id": tr["condition_id"], "patient_id": tr["patient_id"],
                               "split": "train",      "target": y_tr, "benchmark_prob": tr_prob})
    df_va_out = pd.DataFrame({"condition_id": va["condition_id"], "patient_id": va["patient_id"],
                               "split": "validation", "target": y_va, "benchmark_prob": va_prob})
    df_te_out = pd.DataFrame({"condition_id": te["condition_id"], "patient_id": te["patient_id"],
                               "split": "test",       "target": y_te, "benchmark_prob": te_prob})
    out = pd.concat([df_tr_out, df_va_out, df_te_out], ignore_index=True)
    out_path = os.path.join(PRED_DIR, "exp02b_benchmark_preds.csv")
    out.to_csv(out_path, index=False)
    logging.info(f"Predictions saved: {out_path}")
    logging.info("EXP-02B COMPLETE")
    return m_te

# ── Entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    m_02a_test, scaler_2a, num_present_2a = run_exp02a()
    m_02b_test = run_exp02b(scaler_2a, num_present_2a)

    logging.info("\n" + "="*56)
    logging.info("GENOMICS EXPERIMENTS SUMMARY")
    logging.info("="*56)
    logging.info(f"EXP-02A Test ROC-AUC : {m_02a_test['roc_auc']:.4f}")
    logging.info(f"EXP-02B Test ROC-AUC : {m_02b_test['roc_auc']:.4f}")
    logging.info("ALL GENOMICS EXPERIMENTS COMPLETE")
