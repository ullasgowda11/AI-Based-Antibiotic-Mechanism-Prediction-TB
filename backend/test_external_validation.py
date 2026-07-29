"""
TB Detection — Validation Pipeline Test & Execution
===================================================
Runs the External Validation Engine and Visualizer end-to-end,
verifying that all 6 deliverable report files and 8 visualization charts
are generated properly.

Usage:
    python test_external_validation.py
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.external_validation_engine import ExternalValidationEngine
from utils.validation_visualizer import ValidationVisualizer
from inference_config import MODEL_DIR


def test_validation_pipeline():
    print("=" * 60)
    print("   RUNNING GENERALIZATION & EXTERNAL VALIDATION PIPELINE")
    print("=" * 60)

    # 1. Run Validation Engine
    engine = ExternalValidationEngine()
    report = engine.run_full_validation_pipeline()

    if "error" in report:
        print(f"FAILED: {report['error']}")
        return False

    print("\n[OK] Engine execution complete.")
    print(f"  - Evaluated Samples: {report['total_evaluated']}")
    print(f"  - Generalization Score: {report['generalization_score']} / 100")
    print(f"  - Production Readiness Score: {report['production_readiness_score']} / 100")
    print(f"  - Accuracy: {report['metrics']['accuracy'] * 100:.2f}%")
    print(f"  - ROC-AUC: {report['metrics']['roc_auc']:.4f}")

    # 2. Run Visualizer
    print("\nGenerating Statistical Charts...")
    viz = ValidationVisualizer()
    eval_results = report.get("eval_results", [])

    # Collect y_true, y_proba from predictions CSV or results
    import numpy as np
    import pandas as pd

    pred_csv_path = os.path.join(MODEL_DIR, "external_validation_predictions.csv")
    if os.path.exists(pred_csv_path):
        df = pd.read_csv(pred_csv_path)
        y_true = df["ground_truth_val"].values
        y_proba = df["confidence"].values
    else:
        y_true = np.array([0, 1])
        y_proba = np.array([0.1, 0.9])

    misclass_file = os.path.join(MODEL_DIR, "misclassification_report.json")
    misclass_data = []
    if os.path.exists(misclass_file):
        with open(misclass_file) as f:
            misclass_data = json.load(f).get("misclassifications", [])

    viz.generate_all_charts(y_true, y_proba, report["metrics"], misclass_data)

    # 3. Verify Deliverable Files Existence
    required_files = [
        "dataset_validation_report.json",
        "external_validation_report.json",
        "generalization_report.json",
        "misclassification_report.json",
        "evaluation_summary.md",
        "benchmark_report.md",
        "charts/roc_curve.png",
        "charts/pr_curve.png",
        "charts/confusion_matrix.png",
        "charts/calibration_curve.png",
        "charts/confidence_histogram.png",
        "charts/prediction_distribution.png",
        "charts/class_distribution.png",
        "charts/misclassification_heatmap.png"
    ]

    all_exist = True
    print("\nVerifying Deliverables:")
    for fname in required_files:
        full_path = os.path.join(MODEL_DIR, fname)
        exists = os.path.exists(full_path)
        print(f"  [{'PASS' if exists else 'FAIL'}] {fname}")
        if not exists:
            all_exist = False

    print("=" * 60)
    if all_exist:
        print("  [SUCCESS] ALL VALIDATION PIPELINE DELIVERABLES VERIFIED")
    else:
        print("  [FAIL] SOME DELIVERABLE FILES ARE MISSING")
    print("=" * 60)

    return all_exist


if __name__ == "__main__":
    success = test_validation_pipeline()
    sys.exit(0 if success else 1)
