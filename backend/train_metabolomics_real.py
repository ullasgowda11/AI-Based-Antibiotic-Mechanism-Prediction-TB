"""
Metabolomics Model Training on Real TB CSV Data
================================================
Uses: TB_metabolomics_positive_ion.csv + TB_metabolomics_negative_ion.csv
Labels: Group == "TB" -> 1 (positive), Group == "NC" -> 0 (negative)

Strategy:
  - Combine positive & negative ion mode data
  - Normalize peak areas per-sample (relative abundances)
  - Train RF + GBM ensemble with SMOTE balancing
  - Save as metabolomics_model.pkl
"""

import os, sys, json, time, logging
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix, classification_report
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.impute import SimpleImputer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

POS_CSV = os.path.join(BASE_DIR, "TB_metabolomics_positive_ion.csv")
NEG_CSV = os.path.join(BASE_DIR, "TB_metabolomics_negative_ion.csv")
SEED    = 42

# Meta columns to drop before feature extraction
META_COLS = ["Sample_ID", "Group", "Metabolite_ID", "Metabolite_Name",
             "m/z", "Retention_Time_min", "Peak_Area", "Adduct", "Ionization_Mode"]


def load_csv(path, label_col="Group"):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    # Label
    df["label"] = (df[label_col].str.strip().str.upper() == "TB").astype(int)
    return df


def extract_features(df):
    """Drop meta cols, keep all numeric metabolite columns."""
    drop = [c for c in META_COLS if c in df.columns] + ["label"]
    feat_cols = [c for c in df.columns if c not in drop]
    X = df[feat_cols].copy()
    # Convert to numeric, fill NaN with 0
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0)
    y = df["label"].values.astype(int)
    return X.values.astype(np.float64), y, feat_cols


def smote(X, y, target_ratio=1.0, k=3, seed=42):
    rng = np.random.RandomState(seed)
    X_min = X[y == 1]
    X_maj = X[y == 0]
    n_needed = int(len(X_maj) * target_ratio) - len(X_min)
    if n_needed <= 0:
        return X, y
    synthetic = []
    for _ in range(n_needed):
        i = rng.randint(0, len(X_min))
        sample = X_min[i]
        dists = np.linalg.norm(X_min - sample, axis=1)
        dists[i] = np.inf
        nn = X_min[np.argsort(dists)[:k]]
        nb = nn[rng.randint(0, len(nn))]
        synthetic.append(sample + rng.uniform(0, 1) * (nb - sample))
    X_syn = np.array(synthetic, dtype=np.float64)
    return (np.vstack([X, X_syn]),
            np.concatenate([y, np.ones(len(X_syn), dtype=int)]))


class MetaEnsemble:
    """RF + GBM soft-vote ensemble for metabolomics."""
    def __init__(self, n_features):
        self.n_features = n_features
        self.classes_ = np.array([0, 1])
        self.rf_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc",  StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=None,
                min_samples_split=2, min_samples_leaf=1,
                class_weight="balanced", random_state=SEED, n_jobs=-1
            ))
        ])
        self.gbm_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc",  StandardScaler()),
            ("clf", GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05,
                max_depth=3, subsample=0.8,
                random_state=SEED
            ))
        ])

    def fit(self, X, y, sample_weight=None):
        self.rf_pipe.fit(X, y, clf__sample_weight=sample_weight)
        self.gbm_pipe.fit(X, y, clf__sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        p_rf  = self.rf_pipe.predict_proba(X)
        p_gbm = self.gbm_pipe.predict_proba(X)
        return 0.4 * p_rf + 0.6 * p_gbm

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train():
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("  TB Metabolomics Model Training")
    logger.info("=" * 60)

    # ── Load data ──────────────────────────────────────────────────
    if not os.path.exists(POS_CSV) or not os.path.exists(NEG_CSV):
        logger.error(f"CSV files not found:\n  {POS_CSV}\n  {NEG_CSV}")
        sys.exit(1)

    df_pos = load_csv(POS_CSV)
    df_neg = load_csv(NEG_CSV)
    logger.info(f"  Positive-ion CSV: {len(df_pos)} rows  (TB={df_pos['label'].sum()}, NC={(df_pos['label']==0).sum()})")
    logger.info(f"  Negative-ion CSV: {len(df_neg)} rows  (TB={df_neg['label'].sum()}, NC={(df_neg['label']==0).sum()})")

    # ── Extract features from each mode separately ─────────────────
    X_pos, y_pos, cols_pos = extract_features(df_pos)
    X_neg, y_neg, cols_neg = extract_features(df_neg)

    # Normalize each row to sum-1 (relative abundance)
    def row_norm(X):
        row_sums = X.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return X / row_sums

    X_pos = row_norm(X_pos)
    X_neg = row_norm(X_neg)

    # Combine both ion modes (stack features side by side for same sample if same label pattern)
    # Strategy: use each row from both CSVs independently (each row = one measurement)
    X_all = np.vstack([
        np.hstack([X_pos, np.zeros((len(X_pos), X_neg.shape[1]))]),
        np.hstack([np.zeros((len(X_neg), X_pos.shape[1])), X_neg])
    ])
    y_all = np.concatenate([y_pos, y_neg])

    n_features = X_all.shape[1]
    logger.info(f"\n  Combined dataset: {len(X_all)} samples, {n_features} features")
    logger.info(f"  TB (positive) = {y_all.sum()}, NC (negative) = {(y_all==0).sum()}")

    # ── SMOTE ──────────────────────────────────────────────────────
    X_bal, y_bal = smote(X_all, y_all, target_ratio=1.0, k=3, seed=SEED)
    logger.info(f"  After SMOTE: {len(X_bal)} samples  (TB={y_bal.sum()}, NC={(y_bal==0).sum()})")

    # ── Split ──────────────────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_all, y_all, test_size=0.25, stratify=y_all, random_state=SEED
    )
    # Add synthetics to training only
    X_syn = X_bal[len(X_all):]
    y_syn = y_bal[len(y_all):]
    X_tr = np.vstack([X_tr, X_syn])
    y_tr  = np.concatenate([y_tr, y_syn])
    # Shuffle
    idx = np.random.RandomState(SEED).permutation(len(X_tr))
    X_tr, y_tr = X_tr[idx], y_tr[idx]

    sw = compute_sample_weight("balanced", y_tr)

    # ── Train ──────────────────────────────────────────────────────
    logger.info("\nTraining MetaEnsemble (RF + GBM)...")
    model = MetaEnsemble(n_features=n_features)
    t1 = time.time()
    model.fit(X_tr, y_tr, sample_weight=sw)
    logger.info(f"  Done in {time.time()-t1:.1f}s")

    # ── Evaluate ───────────────────────────────────────────────────
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    acc  = accuracy_score(y_te, y_pred)
    auc  = roc_auc_score(y_te, y_proba) if len(np.unique(y_te)) > 1 else 0.0
    f1   = f1_score(y_te, y_pred, zero_division=0)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec  = recall_score(y_te, y_pred, zero_division=0)
    cm   = confusion_matrix(y_te, y_pred)

    logger.info("\n" + "=" * 55)
    logger.info("  METABOLOMICS MODEL RESULTS")
    logger.info("=" * 55)
    logger.info(f"  Accuracy  : {acc*100:.2f}%")
    logger.info(f"  ROC-AUC   : {auc:.4f}")
    logger.info(f"  F1        : {f1:.4f}")
    logger.info(f"  Precision : {prec:.4f}")
    logger.info(f"  Recall    : {rec:.4f}")
    logger.info("  Confusion Matrix:")
    logger.info(f"    TN={cm[0,0]}  FP={cm[0,1]}")
    logger.info(f"    FN={cm[1,0]}  TP={cm[1,1]}")
    logger.info("=" * 55)
    logger.info("\n" + classification_report(y_te, y_pred,
        target_names=["No TB", "TB Detected"], zero_division=0))

    # ── Save ───────────────────────────────────────────────────────
    # Save model
    meta_path = os.path.join(MODEL_DIR, "metabolomics_model.pkl")
    joblib.dump(model, meta_path)
    logger.info(f"Saved model: {meta_path}")

    # Save feature schema (pos cols, neg cols, combined shape)
    schema = {
        "pos_cols": cols_pos,
        "neg_cols": cols_neg,
        "pos_features": len(cols_pos),
        "neg_features": len(cols_neg),
        "total_features": n_features,
        "label_map": {"TB": 1, "NC": 0},
        "accuracy_pct": round(float(acc) * 100, 2),
        "roc_auc": round(float(auc), 4),
        "f1_score": round(float(f1), 4),
    }
    schema_path = os.path.join(MODEL_DIR, "metabolomics_schema.json")
    with open(schema_path, "w") as f:
        json.dump(schema, f, indent=2)
    logger.info(f"Saved schema: {schema_path}")
    logger.info(f"\nTotal time: {time.time()-t0:.1f}s")
    logger.info(f"\nAccuracy: {acc*100:.2f}%  |  ROC-AUC: {auc:.4f}")
    return model, schema


if __name__ == "__main__":
    train()
