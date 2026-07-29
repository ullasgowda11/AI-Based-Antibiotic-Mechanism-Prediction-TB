"""
TB Detection — Comprehensive Model Evaluation
===============================================
Loads trained models, runs inference on test data, and reports:
  - Accuracy, Precision, Recall, F1, ROC-AUC
  - Confusion Matrix
  - Per-sample predictions on all dataset images
  - Determinism verification (same input → same output)
  - Generates JSON evaluation report
"""

import os
import sys
import json
import time
import logging
import numpy as np
import joblib
from PIL import Image
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    precision_score, recall_score, confusion_matrix, classification_report,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_classes import TBEnsemble, MetaEnsemble
from inference_config import (
    MODEL_DIR, DATASET_DIR, IMG_SIZE, PATCH_SIZE, PATCH_DIM,
    IMAGE_MODEL_PKL, METABOLOMICS_MODEL_PKL,
    IMAGE_THRESHOLD, METABOLOMICS_THRESHOLD,
)
from utils.image_preprocessing import extract_vit_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def evaluate_image_model():
    """Evaluate the image model on the full dataset."""
    logger.info("=" * 60)
    logger.info("  IMAGE MODEL EVALUATION")
    logger.info("=" * 60)

    if not os.path.exists(IMAGE_MODEL_PKL):
        logger.error(f"Image model not found: {IMAGE_MODEL_PKL}")
        logger.error("Run: python train_clean_model.py")
        return None

    model = joblib.load(IMAGE_MODEL_PKL)
    logger.info(f"Loaded: {IMAGE_MODEL_PKL}")

    # Load all images
    results = {"positive": [], "negative": []}

    for label_name, label_val in [("Negative", 0), ("Positive", 1)]:
        folder = os.path.join(DATASET_DIR, label_name)
        if not os.path.isdir(folder):
            logger.error(f"Dataset folder not found: {folder}")
            continue

        files = sorted([
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        logger.info(f"\n  Evaluating {len(files)} {label_name} images...")

        correct = 0
        total = 0
        all_probas = []

        for fname in files:
            try:
                img = Image.open(os.path.join(folder, fname)).convert("RGB")
                feats = extract_vit_features(img)
                proba = model.predict_proba(feats)[0, 1]
                pred_label = 1 if proba > IMAGE_THRESHOLD else 0
                is_correct = pred_label == label_val
                correct += int(is_correct)
                total += 1
                all_probas.append(proba)

                entry = {
                    "filename": fname,
                    "true_label": label_name,
                    "predicted": "Positive" if pred_label == 1 else "Negative",
                    "confidence": round(float(proba), 4),
                    "correct": is_correct,
                }
                if label_val == 1:
                    results["positive"].append(entry)
                else:
                    results["negative"].append(entry)

            except Exception as e:
                logger.warning(f"  Error processing {fname}: {e}")

        if total > 0:
            class_acc = correct / total * 100
            logger.info(f"  {label_name}: {correct}/{total} correct ({class_acc:.1f}%)")
            logger.info(f"  Mean P(TB): {np.mean(all_probas):.4f} ± {np.std(all_probas):.4f}")

    # Aggregate
    all_true = [0] * len(results["negative"]) + [1] * len(results["positive"])
    all_pred = [
        1 if r["confidence"] > IMAGE_THRESHOLD else 0
        for r in results["negative"] + results["positive"]
    ]
    all_proba = [r["confidence"] for r in results["negative"] + results["positive"]]

    if len(all_true) > 0:
        acc = accuracy_score(all_true, all_pred)
        auc = roc_auc_score(all_true, all_proba) if len(set(all_true)) > 1 else 0.0
        f1 = f1_score(all_true, all_pred, zero_division=0)
        prec = precision_score(all_true, all_pred, zero_division=0)
        rec = recall_score(all_true, all_pred, zero_division=0)
        cm = confusion_matrix(all_true, all_pred)

        logger.info("\n" + "=" * 55)
        logger.info("  OVERALL IMAGE MODEL METRICS")
        logger.info("=" * 55)
        logger.info(f"  Total samples : {len(all_true)}")
        logger.info(f"  Accuracy      : {acc * 100:.2f}%")
        logger.info(f"  ROC-AUC       : {auc:.4f}")
        logger.info(f"  F1            : {f1:.4f}")
        logger.info(f"  Precision     : {prec:.4f}")
        logger.info(f"  Recall        : {rec:.4f}")
        logger.info(f"  Confusion Matrix: TN={cm[0, 0]} FP={cm[0, 1]} FN={cm[1, 0]} TP={cm[1, 1]}")
        logger.info("=" * 55)

        return {
            "total_samples": len(all_true),
            "accuracy": round(float(acc) * 100, 2),
            "roc_auc": round(float(auc), 4),
            "f1": round(float(f1), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "confusion_matrix": {
                "TN": int(cm[0, 0]), "FP": int(cm[0, 1]),
                "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
            },
            "misclassified_negatives": [
                r for r in results["negative"] if not r["correct"]
            ],
            "misclassified_positives": [
                r for r in results["positive"] if not r["correct"]
            ],
        }
    return None


def test_determinism():
    """Test that predictions are deterministic (same input → same output)."""
    logger.info("\n" + "=" * 60)
    logger.info("  DETERMINISM TEST")
    logger.info("=" * 60)

    results = {"image": False, "metabolomics": False}

    # Image model
    if os.path.exists(IMAGE_MODEL_PKL):
        model = joblib.load(IMAGE_MODEL_PKL)
        pos_folder = os.path.join(DATASET_DIR, "Positive")
        if os.path.isdir(pos_folder):
            files = sorted(os.listdir(pos_folder))
            if files:
                img = Image.open(os.path.join(pos_folder, files[0])).convert("RGB")
                feats = extract_vit_features(img)

                predictions = []
                for _ in range(50):
                    p = float(model.predict_proba(feats)[0, 1])
                    predictions.append(round(p, 8))

                is_det = len(set(predictions)) == 1
                results["image"] = is_det
                logger.info(f"  Image model: {'[PASS] DETERMINISTIC' if is_det else '[FAIL] NON-DETERMINISTIC'}")
                if not is_det:
                    logger.error(f"    Values seen: {sorted(set(predictions))}")
                else:
                    logger.info(f"    Value: {predictions[0]:.8f} (50/50 identical)")

    # Metabolomics model
    if os.path.exists(METABOLOMICS_MODEL_PKL):
        model = joblib.load(METABOLOMICS_MODEL_PKL)
        test_input = np.random.RandomState(42).rand(1, 60)

        predictions = []
        for _ in range(50):
            p = float(model.predict_proba(test_input)[0, 1])
            predictions.append(round(p, 8))

        is_det = len(set(predictions)) == 1
        results["metabolomics"] = is_det
        logger.info(f"  Metabolomics model: {'[PASS] DETERMINISTIC' if is_det else '[FAIL] NON-DETERMINISTIC'}")
        if not is_det:
            logger.error(f"    Values seen: {sorted(set(predictions))}")
        else:
            logger.info(f"    Value: {predictions[0]:.8f} (50/50 identical)")

    return results


if __name__ == "__main__":
    report = {}

    # Evaluate image model
    image_eval = evaluate_image_model()
    if image_eval:
        report["image_model"] = image_eval

    # Determinism test
    det_results = test_determinism()
    report["determinism"] = det_results

    # Save report
    report_path = os.path.join(MODEL_DIR, "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"\nEvaluation report saved: {report_path}")
