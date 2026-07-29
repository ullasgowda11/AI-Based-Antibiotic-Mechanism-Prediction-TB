"""
Metabolomics Model Training on Real TB CSV Data (Improved)
============================================================
Uses: TB_metabolomics_positive_ion.csv + TB_metabolomics_negative_ion.csv
Labels: Group == "TB" -> 1 (positive), Group == "NC" -> 0 (negative)

Strategy:
  - Combine positive & negative ion mode data
  - Normalize peak areas per-sample (relative abundances)
  - NO SMOTE — with only 42 samples, use class_weight="balanced" instead
  - Leave-One-Out Cross-Validation for honest performance estimate
  - RF + GBM ensemble with aggressive regularization
  - Save as metabolomics_model.pkl

Outputs:
  - models/metabolomics_model.pkl
  - models/metabolomics_schema.json
"""

import os
import sys
import json
import time
import logging
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import LeaveOneOut, train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix, classification_report,
)
from sklearn.utils.class_weight import compute_sample_weight

# Import shared class
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_classes import MetaEnsemble, SEED
from inference_config import MODEL_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(MODEL_DIR, exist_ok=True)

POS_CSV = os.path.join(BASE_DIR, "TB_metabolomics_positive_ion.csv")
NEG_CSV = os.path.join(BASE_DIR, "TB_metabolomics_negative_ion.csv")

# Meta columns to drop before feature extraction
META_COLS = [
    "Sample_ID", "Group", "Metabolite_ID", "Metabolite_Name",
    "m/z", "Retention_Time_min", "Peak_Area", "Adduct", "Ionization_Mode",
]


def load_csv(path, label_col="Group"):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["label"] = (df[label_col].str.strip().str.upper() == "TB").astype(int)
    return df


def extract_features(df):
    """Drop meta cols, keep all numeric metabolite columns."""
    drop = [c for c in META_COLS if c in df.columns] + ["label"]
    feat_cols = [c for c in df.columns if c not in drop]
    X = df[feat_cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    y = df["label"].values.astype(int)
    return X.values.astype(np.float64), y, feat_cols


def row_norm(X):
    """Normalize each row to sum to 1 (relative abundance)."""
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    return X / row_sums


def train():
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("  TB Metabolomics Model Training v2.0 (LOOCV)")
    logger.info("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────
    if not os.path.exists(POS_CSV) or not os.path.exists(NEG_CSV):
        logger.error(f"CSV files not found:\n  {POS_CSV}\n  {NEG_CSV}")
        sys.exit(1)

    df_pos = load_csv(POS_CSV)
    df_neg = load_csv(NEG_CSV)
    logger.info(f"  Positive-ion CSV: {len(df_pos)} rows (TB={df_pos['label'].sum()}, NC={(df_pos['label'] == 0).sum()})")
    logger.info(f"  Negative-ion CSV: {len(df_neg)} rows (TB={df_neg['label'].sum()}, NC={(df_neg['label'] == 0).sum()})")

    # ── Extract features ──────────────────────────────────────────────
    X_pos, y_pos, cols_pos = extract_features(df_pos)
    X_neg, y_neg, cols_neg = extract_features(df_neg)

    X_pos = row_norm(X_pos)
    X_neg = row_norm(X_neg)

    # Combine both ion modes
    X_all = np.vstack([
        np.hstack([X_pos, np.zeros((len(X_pos), X_neg.shape[1]))]),
        np.hstack([np.zeros((len(X_neg), X_pos.shape[1])), X_neg]),
    ])
    y_all = np.concatenate([y_pos, y_neg])

    n_features = X_all.shape[1]
    logger.info(f"\n  Combined dataset: {len(X_all)} samples, {n_features} features")
    logger.info(f"  TB (positive) = {y_all.sum()}, NC (negative) = {(y_all == 0).sum()}")

    # ── Leave-One-Out Cross-Validation ────────────────────────────────
    # With only 42 samples, LOOCV gives the most honest performance estimate
    logger.info("\nRunning Leave-One-Out Cross-Validation...")
    loo = LeaveOneOut()
    loo_preds = np.zeros(len(y_all), dtype=int)
    loo_probas = np.zeros(len(y_all), dtype=float)

    for fold_i, (tr_idx, te_idx) in enumerate(loo.split(X_all)):
        Xtr, Xte = X_all[tr_idx], X_all[te_idx]
        ytr, yte = y_all[tr_idx], y_all[te_idx]

        sw = compute_sample_weight("balanced", ytr)
        fold_model = MetaEnsemble(n_features=n_features)
        fold_model.fit(Xtr, ytr, sample_weight=sw)

        loo_probas[te_idx] = fold_model.predict_proba(Xte)[0, 1]
        loo_preds[te_idx] = (loo_probas[te_idx] >= 0.5).astype(int)

    loo_acc = accuracy_score(y_all, loo_preds)
    loo_auc = roc_auc_score(y_all, loo_probas) if len(np.unique(y_all)) > 1 else 0.0
    loo_f1 = f1_score(y_all, loo_preds, zero_division=0)
    loo_prec = precision_score(y_all, loo_preds, zero_division=0)
    loo_rec = recall_score(y_all, loo_preds, zero_division=0)
    loo_cm = confusion_matrix(y_all, loo_preds)

    logger.info("\n" + "=" * 55)
    logger.info("  LOOCV RESULTS (most honest estimate)")
    logger.info("=" * 55)
    logger.info(f"  Accuracy  : {loo_acc * 100:.2f}%")
    logger.info(f"  ROC-AUC   : {loo_auc:.4f}")
    logger.info(f"  F1        : {loo_f1:.4f}")
    logger.info(f"  Precision : {loo_prec:.4f}")
    logger.info(f"  Recall    : {loo_rec:.4f}")
    logger.info(f"  Confusion Matrix:")
    logger.info(f"    TN={loo_cm[0, 0]}  FP={loo_cm[0, 1]}")
    logger.info(f"    FN={loo_cm[1, 0]}  TP={loo_cm[1, 1]}")
    logger.info("=" * 55)
    logger.info("\n" + classification_report(
        y_all, loo_preds,
        target_names=["No TB", "TB Detected"],
        zero_division=0,
    ))

    # ── Train final model on ALL data ─────────────────────────────────
    logger.info("\nTraining final MetaEnsemble on ALL data (for deployment)...")
    sw = compute_sample_weight("balanced", y_all)
    model = MetaEnsemble(n_features=n_features)
    t1 = time.time()
    model.fit(X_all, y_all, sample_weight=sw)
    logger.info(f"  Done in {time.time() - t1:.1f}s")

    # ── Feature importance ────────────────────────────────────────────
    logger.info("\nTop 10 most important features (GBM):")
    gbm_clf = model.gbm_pipe.named_steps["clf"]
    importances = gbm_clf.feature_importances_
    all_cols = cols_pos + cols_neg
    if len(all_cols) == n_features:
        top_idx = np.argsort(importances)[::-1][:10]
        for rank, idx in enumerate(top_idx):
            logger.info(f"  {rank + 1}. {all_cols[idx]}: {importances[idx]:.4f}")
    else:
        logger.info(f"  (Column count mismatch: {len(all_cols)} cols vs {n_features} features)")

    # ── Determinism test ──────────────────────────────────────────────
    logger.info("\nDeterminism check (10 predictions on first sample)...")
    test_sample = X_all[0:1]
    preds = [float(model.predict_proba(test_sample)[0, 1]) for _ in range(10)]
    is_deterministic = len(set(preds)) == 1
    logger.info(f"  All identical: {is_deterministic}  (value: {preds[0]:.6f})")

    # ── Save ──────────────────────────────────────────────────────────
    meta_path = os.path.join(MODEL_DIR, "metabolomics_model.pkl")
    joblib.dump(model, meta_path)
    logger.info(f"Saved model: {meta_path}")

    schema = {
        "pos_cols": cols_pos,
        "neg_cols": cols_neg,
        "pos_features": len(cols_pos),
        "neg_features": len(cols_neg),
        "total_features": n_features,
        "label_map": {"TB": 1, "NC": 0},
        "loocv_accuracy_pct": round(float(loo_acc) * 100, 2),
        "loocv_roc_auc": round(float(loo_auc), 4),
        "loocv_f1_score": round(float(loo_f1), 4),
        "loocv_precision": round(float(loo_prec), 4),
        "loocv_recall": round(float(loo_rec), 4),
        "deterministic": is_deterministic,
        "total_samples": int(len(X_all)),
    }
    schema_path = os.path.join(MODEL_DIR, "metabolomics_schema.json")
    with open(schema_path, "w") as f:
        json.dump(schema, f, indent=2)
    logger.info(f"Saved schema: {schema_path}")
    logger.info(f"\nTotal time: {time.time() - t0:.1f}s")
    logger.info(f"\nLOOCV Accuracy: {loo_acc * 100:.2f}%  |  ROC-AUC: {loo_auc:.4f}")
    return model, schema


if __name__ == "__main__":
    train()
