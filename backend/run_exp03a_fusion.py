"""
EXP-03A: PRIMARY Multimodal Late Probability Fusion
CXR (EXP-01) + Raw Genomics (EXP-02A) -> Logistic Meta-Learner

Reads saved prediction CSVs from EXP-01 and EXP-02A.
Trains meta-learner on VALIDATION predictions only.
Test set is NOT used for parameter selection.
"""
import os, sys, random, logging
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    f1_score, confusion_matrix
)

# ── Paths ──────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
PRED_DIR = os.path.join(ROOT, "datasets", "processed", "model_predictions")
CKPT_DIR = os.path.join(BASE, "models", "checkpoints")
LOG_FILE = os.path.join(BASE, "logs", "exp03_multimodal_training.log")

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE, "logs"), exist_ok=True)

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

def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.array(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec    = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec    = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1      = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = 0.5 * (sens + spec)
    acc     = accuracy_score(y_true, y_pred)
    return dict(roc_auc=roc_auc_score(y_true, y_prob),
                pr_auc=average_precision_score(y_true, y_prob),
                sensitivity=sens, specificity=spec, precision=prec,
                f1=f1, balanced_accuracy=bal_acc, accuracy=acc,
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

def main():
    logging.info("="*56)
    logging.info("EXP-03A: PRIMARY Late Probability Fusion (Model C1)")
    logging.info("="*56)

    cxr_path = os.path.join(PRED_DIR, "exp01_cxr_preds.csv")
    gen_path = os.path.join(PRED_DIR, "exp02a_genomics_preds.csv")

    assert os.path.exists(cxr_path), f"CXR preds not found: {cxr_path}"
    assert os.path.exists(gen_path), f"Genomics preds not found: {gen_path}"

    df_cxr = pd.read_csv(cxr_path)
    df_gen = pd.read_csv(gen_path)

    # Merge on condition_id
    merged = pd.merge(
        df_cxr[["condition_id", "patient_id", "split", "target", "cxr_prob"]],
        df_gen[["condition_id", "genomics_prob"]],
        on="condition_id"
    )
    logging.info(f"Merged rows: {len(merged)}")

    # Convert to logits for meta-learner
    merged["cxr_logit"] = logit(merged["cxr_prob"].values)
    merged["gen_logit"] = logit(merged["genomics_prob"].values)

    tr = merged[merged["split"] == "train"].reset_index(drop=True)
    va = merged[merged["split"] == "validation"].reset_index(drop=True)
    te = merged[merged["split"] == "test"].reset_index(drop=True)
    logging.info(f"Train={len(tr)} | Val={len(va)} | Test={len(te)}")

    X_tr = tr[["cxr_logit", "gen_logit"]].values
    X_va = va[["cxr_logit", "gen_logit"]].values
    X_te = te[["cxr_logit", "gen_logit"]].values
    y_tr = tr["target"].values
    y_va = va["target"].values
    y_te = te["target"].values

    # Tune C on VALIDATION (test set never touched)
    best_va_auc, best_clf, best_c = 0.0, None, None
    for c in [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]:
        clf = LogisticRegression(C=c, random_state=SEED, max_iter=1000)
        clf.fit(X_tr, y_tr)
        va_probs = clf.predict_proba(X_va)[:, 1]
        va_auc = roc_auc_score(y_va, va_probs)
        logging.info(f"  C={c:<8} -> Val AUC: {va_auc:.4f}")
        if va_auc > best_va_auc:
            best_va_auc, best_clf, best_c = va_auc, clf, c

    logging.info(f"\nBest C: {best_c} | Best Val AUC: {best_va_auc:.4f}")
    logging.info(f"Meta-learner weights: CXR={best_clf.coef_[0][0]:.4f}  "
                 f"Genomics={best_clf.coef_[0][1]:.4f}  "
                 f"Intercept={best_clf.intercept_[0]:.4f}")

    ckpt_path = os.path.join(CKPT_DIR, "exp03a_late_fusion_meta.joblib")
    joblib.dump(best_clf, ckpt_path)
    logging.info(f"Meta-learner saved: {ckpt_path}")

    # Generate predictions on all splits
    tr_prob = best_clf.predict_proba(X_tr)[:, 1]
    va_prob = best_clf.predict_proba(X_va)[:, 1]
    te_prob = best_clf.predict_proba(X_te)[:, 1]

    m_tr = compute_metrics(y_tr, tr_prob)
    m_va = compute_metrics(y_va, va_prob)
    m_te = compute_metrics(y_te, te_prob)

    log_metrics("TRAIN METRICS (N=1598)", m_tr)
    log_metrics("VALIDATION METRICS (N=229)", m_va)
    log_metrics("*** FINAL TEST METRICS (N=457) ***", m_te)

    # Save predictions CSV
    df_tr_out = pd.DataFrame({"condition_id": tr["condition_id"],
                               "patient_id": tr["patient_id"],
                               "split": "train", "target": y_tr,
                               "multimodal_late_prob": tr_prob})
    df_va_out = pd.DataFrame({"condition_id": va["condition_id"],
                               "patient_id": va["patient_id"],
                               "split": "validation", "target": y_va,
                               "multimodal_late_prob": va_prob})
    df_te_out = pd.DataFrame({"condition_id": te["condition_id"],
                               "patient_id": te["patient_id"],
                               "split": "test", "target": y_te,
                               "multimodal_late_prob": te_prob})
    out = pd.concat([df_tr_out, df_va_out, df_te_out], ignore_index=True)
    out_path = os.path.join(PRED_DIR, "exp03a_late_fusion_preds.csv")
    out.to_csv(out_path, index=False)
    logging.info(f"Predictions saved: {out_path}")

    logging.info("\n" + "="*56)
    logging.info("EXP-03A FINAL TEST SUMMARY")
    logging.info("="*56)
    logging.info(f"  ROC-AUC          : {m_te['roc_auc']:.4f}")
    logging.info(f"  PR-AUC           : {m_te['pr_auc']:.4f}")
    logging.info(f"  Accuracy         : {m_te['accuracy']:.4f}")
    logging.info(f"  Balanced Accuracy: {m_te['balanced_accuracy']:.4f}")
    logging.info(f"  F1               : {m_te['f1']:.4f}")
    logging.info(f"  Sensitivity      : {m_te['sensitivity']:.4f}")
    logging.info(f"  Specificity      : {m_te['specificity']:.4f}")
    logging.info(f"  Precision        : {m_te['precision']:.4f}")
    logging.info(f"  TN={m_te['tn']} FP={m_te['fp']} FN={m_te['fn']} TP={m_te['tp']}")
    logging.info("EXP-03A COMPLETE")
    return m_te

if __name__ == "__main__":
    main()
