import os
import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve, f1_score, precision_score, recall_score, accuracy_score
)

os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("../datasets/processed", exist_ok=True)

logging.basicConfig(
    filename="logs/evaluation.log",
    filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

SEED = 42
np.random.seed(SEED)

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    roc_auc = roc_auc_score(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    bal_acc = 0.5 * (sensitivity + specificity)
    acc = accuracy_score(y_true, y_pred)

    return {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'f1': f1,
        'balanced_accuracy': bal_acc,
        'accuracy': acc,
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn)
    }

def bootstrap_confidence_intervals(y_true, y_prob, n_bootstraps=1000, seed=SEED):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot_roc_auc = []
    boot_pr_auc = []
    boot_f1 = []
    boot_bal_acc = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, n, n)
        if len(np.unique(y_true[indices])) < 2:
            continue
        
        metrics = compute_metrics(y_true[indices], y_prob[indices])
        boot_roc_auc.append(metrics['roc_auc'])
        boot_pr_auc.append(metrics['pr_auc'])
        boot_f1.append(metrics['f1'])
        boot_bal_acc.append(metrics['balanced_accuracy'])

    def get_ci(arr):
        lower = np.percentile(arr, 2.5)
        upper = np.percentile(arr, 97.5)
        return lower, upper

    ci_dict = {
        'roc_auc_ci': get_ci(boot_roc_auc),
        'pr_auc_ci': get_ci(boot_pr_auc),
        'f1_ci': get_ci(boot_f1),
        'bal_acc_ci': get_ci(boot_bal_acc)
    }
    return ci_dict

def evaluate_all():
    logging.info("=========================================================")
    logging.info("STARTING UNIFIED MODEL EVALUATION ACROSS ALL EXPERIMENTS")
    logging.info("=========================================================")

    # File mappings
    exp_files = {
        'EXP-01': ('../datasets/processed/model_predictions/exp01_cxr_preds.csv', 'cxr_prob', 'Model A (CXR Only)'),
        'EXP-02A': ('../datasets/processed/model_predictions/exp02a_genomics_preds.csv', 'genomics_prob', 'Model B1 (Raw Genomics Primary)'),
        'EXP-02B': ('../datasets/processed/model_predictions/exp02b_benchmark_preds.csv', 'benchmark_prob', 'Model B2 (Genotype Call Benchmark)'),
        'EXP-03A': ('../datasets/processed/model_predictions/exp03a_late_fusion_preds.csv', 'multimodal_late_prob', 'Model C1 (PRIMARY Late Fusion)'),
        'EXP-03B': ('../datasets/processed/model_predictions/exp03b_early_fusion_preds.csv', 'early_fusion_prob', 'Model C2 (Secondary Early Fusion)')
    }

    results_list = []
    test_dict = {}

    plt.figure(figsize=(10, 8))
    plt.title("ROC Curves Comparison (Test Set N=457)", fontsize=14, fontweight='bold')
    
    plt_pr = plt.figure(figsize=(10, 8))
    plt_pr_ax = plt_pr.add_subplot(111)
    plt_pr_ax.set_title("Precision-Recall Curves Comparison (Test Set N=457)", fontsize=14, fontweight='bold')

    fig_cm, axes_cm = plt.subplots(2, 3, figsize=(16, 10))
    axes_cm = axes_cm.flatten()

    for idx, (exp_id, (file_path, prob_col, exp_name)) in enumerate(exp_files.items()):
        if not os.path.exists(file_path):
            alt_path = file_path.replace("../", "")
            if os.path.exists(alt_path):
                file_path = alt_path
            else:
                logging.error(f"Prediction file not found: {file_path}")
                continue

        df = pd.read_csv(file_path)
        test_df = df[df['split'] == 'test'].reset_index(drop=True)
        
        y_true = test_df['target'].values
        y_prob = test_df[prob_col].values

        metrics = compute_metrics(y_true, y_prob)
        ci_dict = bootstrap_confidence_intervals(y_true, y_prob, n_bootstraps=1000)

        roc_auc_str = f"{metrics['roc_auc']:.4f} ({ci_dict['roc_auc_ci'][0]:.4f} - {ci_dict['roc_auc_ci'][1]:.4f})"
        pr_auc_str = f"{metrics['pr_auc']:.4f} ({ci_dict['pr_auc_ci'][0]:.4f} - {ci_dict['pr_auc_ci'][1]:.4f})"
        f1_str = f"{metrics['f1']:.4f} ({ci_dict['f1_ci'][0]:.4f} - {ci_dict['f1_ci'][1]:.4f})"
        bal_acc_str = f"{metrics['balanced_accuracy']:.4f} ({ci_dict['bal_acc_ci'][0]:.4f} - {ci_dict['bal_acc_ci'][1]:.4f})"

        logging.info(f"\n--- {exp_id}: {exp_name} ---")
        logging.info(f"  ROC-AUC           : {roc_auc_str}")
        logging.info(f"  PR-AUC            : {pr_auc_str}")
        logging.info(f"  Sensitivity (Sens): {metrics['sensitivity']:.4f}")
        logging.info(f"  Specificity (Spec): {metrics['specificity']:.4f}")
        logging.info(f"  Precision (Prec)  : {metrics['precision']:.4f}")
        logging.info(f"  F1-Score          : {f1_str}")
        logging.info(f"  Balanced Accuracy : {bal_acc_str}")
        logging.info(f"  Overall Accuracy  : {metrics['accuracy']:.4f}")
        logging.info(f"  Confusion Matrix  : TP={metrics['tp']}, FP={metrics['fp']}, TN={metrics['tn']}, FN={metrics['fn']}")

        res_row = {
            'experiment_id': exp_id,
            'experiment_name': exp_name,
            'roc_auc': metrics['roc_auc'],
            'roc_auc_ci_lower': ci_dict['roc_auc_ci'][0],
            'roc_auc_ci_upper': ci_dict['roc_auc_ci'][1],
            'pr_auc': metrics['pr_auc'],
            'pr_auc_ci_lower': ci_dict['pr_auc_ci'][0],
            'pr_auc_ci_upper': ci_dict['pr_auc_ci'][1],
            'sensitivity': metrics['sensitivity'],
            'specificity': metrics['specificity'],
            'precision': metrics['precision'],
            'f1_score': metrics['f1'],
            'f1_ci_lower': ci_dict['f1_ci'][0],
            'f1_ci_upper': ci_dict['f1_ci'][1],
            'balanced_accuracy': metrics['balanced_accuracy'],
            'bal_acc_ci_lower': ci_dict['bal_acc_ci'][0],
            'bal_acc_ci_upper': ci_dict['bal_acc_ci'][1],
            'accuracy': metrics['accuracy'],
            'tp': metrics['tp'],
            'fp': metrics['fp'],
            'tn': metrics['tn'],
            'fn': metrics['fn']
        }
        results_list.append(res_row)
        test_dict[exp_id] = res_row

        # Plot ROC
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.plot(fpr, tpr, label=f"{exp_id}: {exp_name} (AUC = {metrics['roc_auc']:.3f})", lw=2)

        # Plot PR
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        plt_pr_ax.plot(rec, prec, label=f"{exp_id}: {exp_name} (PR-AUC = {metrics['pr_auc']:.3f})", lw=2)

        # Confusion Matrix Heatmap
        cm_matrix = np.array([[metrics['tn'], metrics['fp']], [metrics['fn'], metrics['tp']]])
        sns.heatmap(cm_matrix, annot=True, fmt='d', cmap='Blues', ax=axes_cm[idx], cbar=False)
        axes_cm[idx].set_title(f"{exp_id}\n{exp_name}", fontsize=11, fontweight='bold')
        axes_cm[idx].set_xlabel("Predicted Label")
        axes_cm[idx].set_ylabel("True Ground Truth Label")
        axes_cm[idx].set_xticklabels(['Sensitive (S)', 'Resistant (R)'])
        axes_cm[idx].set_yticklabels(['Sensitive (S)', 'Resistant (R)'])

    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance (AUC = 0.500)')
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.savefig("results/roc_curves_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()

    plt_pr_ax.set_xlabel("Recall / Sensitivity")
    plt_pr_ax.set_ylabel("Precision")
    plt_pr_ax.legend(loc='lower left')
    plt_pr_ax.grid(True, alpha=0.3)
    plt_pr.savefig("results/pr_curves_comparison.png", dpi=300, bbox_inches='tight')
    plt.close(plt_pr)

    fig_cm.delaxes(axes_cm[5]) # Hide unused 6th subplot
    fig_cm.tight_layout()
    fig_cm.savefig("results/confusion_matrices.png", dpi=300, bbox_inches='tight')
    plt.close(fig_cm)

    # Export comparison dataframe
    results_df = pd.DataFrame(results_list)
    results_df.to_csv("results/experiment_comparison_table.csv", index=False)
    results_df.to_csv("../datasets/processed/experiment_comparison_table.csv", index=False)
    logging.info("\nSaved results to results/experiment_comparison_table.csv and datasets/processed/experiment_comparison_table.csv")

    with open("results/test_metrics_summary.json", "w") as f:
        json.dump(test_dict, f, indent=4)

if __name__ == "__main__":
    evaluate_all()
