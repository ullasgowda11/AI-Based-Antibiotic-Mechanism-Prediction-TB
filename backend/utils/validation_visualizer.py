"""
TB Detection — Validation Visualizer
====================================
Generates research-grade, high-resolution visualization charts for statistical
validation, calibration curves, confusion matrix, and misclassification heatmaps.

Saves output charts to backend/models/charts/ for consumption by frontend and artifacts.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
import logging

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")

logger = logging.getLogger("ValidationVisualizer")


class ValidationVisualizer:
    """Renders sleek, dark-themed diagnostic & statistical validation charts."""

    def __init__(self, output_dir: str = None):
        self.output_dir = output_dir or os.path.join(BACKEND_DIR, "models", "charts")
        os.makedirs(self.output_dir, exist_ok=True)

        # Apply custom futuristic dark theme
        plt.style.use('dark_background')
        self.colors = {
            "cyan": "#22d3ee",
            "emerald": "#10b981",
            "rose": "#f43f5e",
            "bg": "#05080a",
            "card_bg": "#0d161f",
            "text": "#e2e8f0",
            "subtext": "#94a3b8",
            "grid": "#1e293b"
        }

    def _setup_figure(self, title: str):
        fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
        fig.patch.set_facecolor(self.colors["bg"])
        ax.set_facecolor(self.colors["card_bg"])
        ax.set_title(title, color=self.colors["text"], fontsize=13, fontweight='bold', pad=12)
        ax.tick_params(colors=self.colors["subtext"], labelsize=9)
        ax.grid(True, color=self.colors["grid"], linestyle='--', alpha=0.5)
        for spine in ax.spines.values():
            spine.set_color(self.colors["grid"])
        return fig, ax

    def plot_roc_curve(self, y_true: np.ndarray, y_proba: np.ndarray, roc_auc: float) -> str:
        fig, ax = self._setup_figure(f"Receiver Operating Characteristic (ROC-AUC: {roc_auc:.4f})")
        fpr, tpr, _ = roc_curve(y_true, y_proba)

        ax.plot(fpr, tpr, color=self.colors["cyan"], lw=2.5, label=f"ViT Model (AUC = {roc_auc:.4f})")
        ax.plot([0, 1], [0, 1], color=self.colors["subtext"], linestyle="--", lw=1.5, label="Random Classifier")
        ax.fill_between(fpr, tpr, alpha=0.15, color=self.colors["cyan"])

        ax.set_xlabel("False Positive Rate (1 - Specificity)", color=self.colors["subtext"], fontsize=10)
        ax.set_ylabel("True Positive Rate (Sensitivity)", color=self.colors["subtext"], fontsize=10)
        ax.legend(facecolor=self.colors["card_bg"], edgecolor=self.colors["grid"], labelcolor=self.colors["text"])

        path = os.path.join(self.output_dir, "roc_curve.png")
        plt.tight_layout()
        plt.savefig(path, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        return path

    def plot_pr_curve(self, y_true: np.ndarray, y_proba: np.ndarray, pr_auc: float) -> str:
        fig, ax = self._setup_figure(f"Precision-Recall Curve (PR-AUC: {pr_auc:.4f})")
        prec, rec, _ = precision_recall_curve(y_true, y_proba)

        ax.plot(rec, prec, color=self.colors["emerald"], lw=2.5, label=f"ViT Model (PR-AUC = {pr_auc:.4f})")
        ax.fill_between(rec, prec, alpha=0.15, color=self.colors["emerald"])

        ax.set_xlabel("Recall (Sensitivity)", color=self.colors["subtext"], fontsize=10)
        ax.set_ylabel("Precision (PPV)", color=self.colors["subtext"], fontsize=10)
        ax.legend(facecolor=self.colors["card_bg"], edgecolor=self.colors["grid"], labelcolor=self.colors["text"])

        path = os.path.join(self.output_dir, "pr_curve.png")
        plt.tight_layout()
        plt.savefig(path, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        return path

    def plot_confusion_matrix(self, cm: np.ndarray) -> str:
        fig, ax = self._setup_figure("Confusion Matrix Visualization")

        # Handle shape
        if cm.shape != (2, 2):
            cm = np.zeros((2, 2), dtype=int)

        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Negative", "Positive"], color=self.colors["text"], fontsize=10)
        ax.set_yticklabels(["Negative", "Positive"], color=self.colors["text"], fontsize=10)

        ax.set_xlabel("Predicted Label", color=self.colors["subtext"], fontsize=10)
        ax.set_ylabel("True Ground Truth", color=self.colors["subtext"], fontsize=10)

        thresh = cm.max() / 2.
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                tag = labels[i][j]
                ax.text(j, i, f"{tag}\n{val}", ha="center", va="center",
                        color="white" if val > thresh else "cyan", fontsize=14, fontweight='bold')

        path = os.path.join(self.output_dir, "confusion_matrix.png")
        plt.tight_layout()
        plt.savefig(path, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        return path

    def plot_calibration_curve(self, y_true: np.ndarray, y_proba: np.ndarray, ece: float) -> str:
        fig, ax = self._setup_figure(f"Reliability Diagram / Calibration Curve (ECE: {ece:.4f})")

        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_accs = []
        bin_confs = []
        bin_counts = []

        for i in range(n_bins):
            in_bin = (y_proba >= bin_boundaries[i]) & (y_proba < bin_boundaries[i+1])
            if np.sum(in_bin) > 0:
                bin_accs.append(np.mean(y_true[in_bin]))
                bin_confs.append(np.mean(y_proba[in_bin]))
                bin_counts.append(np.sum(in_bin))

        ax.plot([0, 1], [0, 1], color=self.colors["subtext"], linestyle="--", label="Perfect Calibration")
        if bin_confs:
            ax.plot(bin_confs, bin_accs, marker="o", color=self.colors["rose"], lw=2, label="Model Confidence Calibration")
            ax.bar(bin_confs, bin_accs, width=0.06, alpha=0.2, color=self.colors["rose"])

        ax.set_xlabel("Mean Predicted Confidence P(TB)", color=self.colors["subtext"], fontsize=10)
        ax.set_ylabel("Empirical Accuracy", color=self.colors["subtext"], fontsize=10)
        ax.legend(facecolor=self.colors["card_bg"], edgecolor=self.colors["grid"], labelcolor=self.colors["text"])

        path = os.path.join(self.output_dir, "calibration_curve.png")
        plt.tight_layout()
        plt.savefig(path, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        return path

    def plot_confidence_histogram(self, y_true: np.ndarray, y_proba: np.ndarray) -> str:
        fig, ax = self._setup_figure("Confidence Output Distribution")

        pos_probas = y_proba[y_true == 1]
        neg_probas = y_proba[y_true == 0]

        if len(neg_probas) > 0:
            ax.hist(neg_probas, bins=20, alpha=0.6, color=self.colors["cyan"], label="True Negative", density=False)
        if len(pos_probas) > 0:
            ax.hist(pos_probas, bins=20, alpha=0.6, color=self.colors["rose"], label="True Positive", density=False)

        ax.set_xlabel("Predicted Probability P(TB)", color=self.colors["subtext"], fontsize=10)
        ax.set_ylabel("Sample Count", color=self.colors["subtext"], fontsize=10)
        ax.legend(facecolor=self.colors["card_bg"], edgecolor=self.colors["grid"], labelcolor=self.colors["text"])

        path = os.path.join(self.output_dir, "confidence_histogram.png")
        plt.tight_layout()
        plt.savefig(path, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        return path

    def plot_prediction_distribution(self, y_proba: np.ndarray) -> str:
        fig, ax = self._setup_figure("Prediction Risk Level Spread")

        low_risk = np.sum(y_proba < 0.3)
        mod_risk = np.sum((y_proba >= 0.3) & (y_proba <= 0.7))
        high_risk = np.sum(y_proba > 0.7)

        categories = ["Low Risk (<0.3)", "Uncertain (0.3-0.7)", "High Risk (>0.7)"]
        counts = [low_risk, mod_risk, high_risk]
        colors = [self.colors["emerald"], "#f59e0b", self.colors["rose"]]

        bars = ax.bar(categories, counts, color=colors, width=0.5, alpha=0.85)
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.5, int(yval), ha='center', va='bottom', color=self.colors["text"], fontweight='bold')

        ax.set_ylabel("Sample Count", color=self.colors["subtext"], fontsize=10)

        path = os.path.join(self.output_dir, "prediction_distribution.png")
        plt.tight_layout()
        plt.savefig(path, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        return path

    def plot_class_distribution(self, y_true: np.ndarray) -> str:
        fig, ax = self._setup_figure("Ground Truth Class Imbalance")

        n_neg = np.sum(y_true == 0)
        n_pos = np.sum(y_true == 1)

        categories = ["Negative (Normal)", "Positive (TB Bacilli)"]
        counts = [n_neg, n_pos]
        colors = [self.colors["cyan"], self.colors["rose"]]

        bars = ax.bar(categories, counts, color=colors, width=0.45, alpha=0.85)
        for bar in bars:
            yval = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2.0, yval + 1, int(yval), ha='center', va='bottom', color=self.colors["text"], fontweight='bold')

        ax.set_ylabel("Sample Count", color=self.colors["subtext"], fontsize=10)

        path = os.path.join(self.output_dir, "class_distribution.png")
        plt.tight_layout()
        plt.savefig(path, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        return path

    def plot_misclassification_heatmap(self, misclass_data: list) -> str:
        fig, ax = self._setup_figure("Misclassification Error Risk Matrix")

        reasons = {}
        for item in misclass_data:
            r = item.get("possible_reason", "Other Cause")
            reasons[r] = reasons.get(r, 0) + 1

        if not reasons:
            reasons = {"No Misclassifications Recorded": 0}

        keys = list(reasons.keys())
        vals = list(reasons.values())

        ax.barh(keys, vals, color=self.colors["rose"], alpha=0.8)
        ax.set_xlabel("Number of Misclassified Samples", color=self.colors["subtext"], fontsize=10)

        path = os.path.join(self.output_dir, "misclassification_heatmap.png")
        plt.tight_layout()
        plt.savefig(path, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        return path

    def generate_all_charts(self, y_true: np.ndarray, y_proba: np.ndarray, metrics: dict, misclass_data: list):
        """Generates all 8 statistical validation charts."""
        y_true = np.array(y_true, dtype=int)
        y_proba = np.array(y_proba, dtype=float)

        roc_auc = metrics.get("roc_auc", 0.5)
        pr_auc = metrics.get("pr_auc", 0.5)
        ece = metrics.get("ece", 0.0)
        cm_dict = metrics.get("confusion_matrix", {"TN":0, "FP":0, "FN":0, "TP":0})
        cm_arr = np.array([
            [cm_dict.get("TN", 0), cm_dict.get("FP", 0)],
            [cm_dict.get("FN", 0), cm_dict.get("TP", 0)]
        ])

        self.plot_roc_curve(y_true, y_proba, roc_auc)
        self.plot_pr_curve(y_true, y_proba, pr_auc)
        self.plot_confusion_matrix(cm_arr)
        self.plot_calibration_curve(y_true, y_proba, ece)
        self.plot_confidence_histogram(y_true, y_proba)
        self.plot_prediction_distribution(y_proba)
        self.plot_class_distribution(y_true)
        self.plot_misclassification_heatmap(misclass_data)
        logger.info("[OK] All 8 validation charts generated and saved successfully.")


if __name__ == "__main__":
    viz = ValidationVisualizer()
    y_true = np.array([0]*90 + [1]*10)
    y_prob = np.array([0.1]*85 + [0.85]*5 + [0.9]*8 + [0.2]*2)
    metrics = {"roc_auc": 0.95, "pr_auc": 0.92, "ece": 0.03, "confusion_matrix": {"TN": 85, "FP": 5, "FN": 2, "TP": 8}}
    viz.generate_all_charts(y_true, y_prob, metrics, [])
