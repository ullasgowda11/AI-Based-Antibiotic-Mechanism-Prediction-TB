import os
import sys
import random
import logging
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

os.makedirs("logs", exist_ok=True)
os.makedirs("models/checkpoints", exist_ok=True)
os.makedirs("../datasets/processed/model_predictions", exist_ok=True)

logging.basicConfig(
    filename="logs/exp02_genomics_training.log",
    filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

SEED = 42
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)

set_seed(SEED)

def train_exp02a_and_exp02b():
    logging.info("--- Starting EXP-02A (Raw Genomics) & EXP-02B (Genotype Benchmark) ---")

    # -------------------------------------------------------------
    # EXP-02A: Raw Genomics Primary Model B1
    # -------------------------------------------------------------
    gen_path = "../datasets/processed/genomic_features.csv"
    if not os.path.exists(gen_path):
        gen_path = "datasets/processed/genomic_features.csv"

    df_gen = pd.read_csv(gen_path)
    
    # Exclude metadata and target
    drop_cols = ['condition_id', 'patient_id', 'split', 'dst_pheno_rifampicin']
    feature_cols = [c for c in df_gen.columns if c not in drop_cols]

    # Verify wgs_rifampicin is excluded
    assert not any('wgs_rif' in c for c in feature_cols), "LEAKAGE ERROR: wgs_rifampicin found in EXP-02A features!"
    logging.info(f"EXP-02A Predictor Feature Count: {len(feature_cols)}")

    train_df = df_gen[df_gen['split'] == 'train'].reset_index(drop=True)
    val_df = df_gen[df_gen['split'] == 'validation'].reset_index(drop=True)
    test_df = df_gen[df_gen['split'] == 'test'].reset_index(drop=True)

    y_train = (train_df['dst_pheno_rifampicin'] == 'R').astype(int).values
    y_val = (val_df['dst_pheno_rifampicin'] == 'R').astype(int).values
    y_test = (test_df['dst_pheno_rifampicin'] == 'R').astype(int).values

    # Continuous scaling fit ONLY on Train
    num_cols = ['age_of_onset', 'n_genomic_specimens', 'n_sequencing_runs']
    num_cols = [c for c in num_cols if c in feature_cols]
    
    scaler = StandardScaler()
    
    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    if num_cols:
        X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
        X_val[num_cols] = scaler.transform(X_val[num_cols])
        X_test[num_cols] = scaler.transform(X_test[num_cols])
        
    scaler_path = "models/checkpoints/exp02a_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    # Grid tuning on validation set
    param_grid = [
        {'max_depth': 3, 'learning_rate': 0.03, 'n_estimators': 150, 'subsample': 0.8, 'colsample_bytree': 0.8},
        {'max_depth': 4, 'learning_rate': 0.03, 'n_estimators': 150, 'subsample': 0.8, 'colsample_bytree': 0.8},
        {'max_depth': 4, 'learning_rate': 0.05, 'n_estimators': 200, 'subsample': 0.8, 'colsample_bytree': 0.8},
        {'max_depth': 5, 'learning_rate': 0.03, 'n_estimators': 150, 'subsample': 0.8, 'colsample_bytree': 0.8},
        {'max_depth': 5, 'learning_rate': 0.05, 'n_estimators': 150, 'subsample': 0.7, 'colsample_bytree': 0.7},
    ]

    best_val_auc = 0.0
    best_model_2a = None
    best_params_2a = None

    for params in param_grid:
        model = xgb.XGBClassifier(
            **params,
            random_state=SEED,
            eval_metric="logloss",
            tree_method="hist"
        )
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        val_probs = model.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_probs)
        logging.info(f"EXP-02A Params: {params} -> Val ROC-AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model_2a = model
            best_params_2a = params

    logging.info(f"EXP-02A Best Params: {best_params_2a} | Best Val ROC-AUC: {best_val_auc:.4f}")
    
    # Save EXP-02A Best Model
    model_2a_path = "models/checkpoints/exp02a_xgboost_best.json"
    best_model_2a.save_model(model_2a_path)

    # Save Predictions
    def save_gen_predictions(model, X_tr, X_va, X_te, df_tr, df_va, df_te, out_filename, prob_col='genomics_prob'):
        tr_probs = model.predict_proba(X_tr)[:, 1]
        va_probs = model.predict_proba(X_va)[:, 1]
        te_probs = model.predict_proba(X_te)[:, 1]

        df_tr_out = pd.DataFrame({'condition_id': df_tr['condition_id'], 'patient_id': df_tr['patient_id'], 'split': 'train', 'target': (df_tr['dst_pheno_rifampicin'] == 'R').astype(int), prob_col: tr_probs})
        df_va_out = pd.DataFrame({'condition_id': df_va['condition_id'], 'patient_id': df_va['patient_id'], 'split': 'validation', 'target': (df_va['dst_pheno_rifampicin'] == 'R').astype(int), prob_col: va_probs})
        df_te_out = pd.DataFrame({'condition_id': df_te['condition_id'], 'patient_id': df_te['patient_id'], 'split': 'test', 'target': (df_te['dst_pheno_rifampicin'] == 'R').astype(int), prob_col: te_probs})

        res_df = pd.concat([df_tr_out, df_va_out, df_te_out], ignore_index=True)
        
        out_path = f"../datasets/processed/model_predictions/{out_filename}"
        if not os.path.exists("../datasets/processed"):
            out_path = f"datasets/processed/model_predictions/{out_filename}"
        res_df.to_csv(out_path, index=False)
        return te_probs

    test_probs_2a = save_gen_predictions(best_model_2a, X_train, X_val, X_test, train_df, val_df, test_df, "exp02a_genomics_preds.csv", "genomics_prob")
    test_auc_2a = roc_auc_score(y_test, test_probs_2a)
    logging.info(f"EXP-02A Final Test ROC-AUC: {test_auc_2a:.4f}")

    # -------------------------------------------------------------
    # EXP-02B: Genotype Call Benchmark Model B2
    # -------------------------------------------------------------
    logging.info("--- Starting EXP-02B (Genotype Benchmark Model B2) ---")
    bench_path = "../datasets/processed/genomic_features_benchmark.csv"
    if not os.path.exists(bench_path):
        bench_path = "datasets/processed/genomic_features_benchmark.csv"

    df_bench = pd.read_csv(bench_path)
    feature_cols_b = [c for c in df_bench.columns if c not in drop_cols]
    logging.info(f"EXP-02B Predictor Feature Count (including wgs_rif_call): {len(feature_cols_b)}")

    train_df_b = df_bench[df_bench['split'] == 'train'].reset_index(drop=True)
    val_df_b = df_bench[df_bench['split'] == 'validation'].reset_index(drop=True)
    test_df_b = df_bench[df_bench['split'] == 'test'].reset_index(drop=True)

    X_train_b = train_df_b[feature_cols_b].copy()
    X_val_b = val_df_b[feature_cols_b].copy()
    X_test_b = test_df_b[feature_cols_b].copy()

    if num_cols:
        X_train_b[num_cols] = scaler.transform(X_train_b[num_cols])
        X_val_b[num_cols] = scaler.transform(X_val_b[num_cols])
        X_test_b[num_cols] = scaler.transform(X_test_b[num_cols])

    best_val_auc_b = 0.0
    best_model_2b = None
    best_params_2b = None

    for params in param_grid:
        model = xgb.XGBClassifier(
            **params,
            random_state=SEED,
            eval_metric="logloss",
            tree_method="hist"
        )
        model.fit(
            X_train_b, y_train,
            eval_set=[(X_val_b, y_val)],
            verbose=False
        )
        val_probs = model.predict_proba(X_val_b)[:, 1]
        val_auc = roc_auc_score(y_val, val_probs)
        logging.info(f"EXP-02B Params: {params} -> Val ROC-AUC: {val_auc:.4f}")

        if val_auc > best_val_auc_b:
            best_val_auc_b = val_auc
            best_model_2b = model
            best_params_2b = params

    logging.info(f"EXP-02B Best Params: {best_params_2b} | Best Val ROC-AUC: {best_val_auc_b:.4f}")

    model_2b_path = "models/checkpoints/exp02b_xgboost_benchmark.json"
    best_model_2b.save_model(model_2b_path)

    test_probs_2b = save_gen_predictions(best_model_2b, X_train_b, X_val_b, X_test_b, train_df_b, val_df_b, test_df_b, "exp02b_benchmark_preds.csv", "benchmark_prob")
    test_auc_2b = roc_auc_score(y_test, test_probs_2b)
    logging.info(f"EXP-02B Final Test ROC-AUC: {test_auc_2b:.4f}")

if __name__ == "__main__":
    train_exp02a_and_exp02b()
