"""
TB Detection — Determinism Regression Test
=============================================
Runs the same input through each model 50 times and asserts
all outputs are identical. Exits with code 1 on failure.

Usage:
    python test_determinism.py
"""

import os
import sys
import numpy as np
import joblib
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_classes import TBEnsemble, MetaEnsemble
from inference_config import (
    MODEL_DIR, DATASET_DIR,
    IMAGE_MODEL_PKL, METABOLOMICS_MODEL_PKL,
)
from utils.image_preprocessing import extract_vit_features

N_REPEATS = 50


def test_image_determinism():
    """Test image model produces identical output for identical input."""
    print(f"\n{'='*50}")
    print("  IMAGE MODEL DETERMINISM TEST")
    print(f"{'='*50}")

    if not os.path.exists(IMAGE_MODEL_PKL):
        print("  SKIP: image_model.pkl not found")
        return True

    model = joblib.load(IMAGE_MODEL_PKL)

    # Find a test image
    for label in ["Positive", "Negative"]:
        folder = os.path.join(DATASET_DIR, label)
        if os.path.isdir(folder):
            files = sorted(os.listdir(folder))
            if files:
                img_path = os.path.join(folder, files[0])
                img = Image.open(img_path).convert("RGB")
                feats = extract_vit_features(img)

                predictions = []
                for i in range(N_REPEATS):
                    p = float(model.predict_proba(feats)[0, 1])
                    predictions.append(p)

                unique = set(predictions)
                if len(unique) == 1:
                    print(f"  [PASS]: {label}/{files[0]} - {N_REPEATS} identical predictions: {predictions[0]:.8f}")
                else:
                    print(f"  [FAIL]: {label}/{files[0]} - {len(unique)} unique values in {N_REPEATS} runs!")
                    print(f"    Values: {sorted(unique)}")
                    return False

    print(f"  [PASS] Image model is DETERMINISTIC")
    return True


def test_metabolomics_determinism():
    """Test metabolomics model produces identical output for identical input."""
    print(f"\n{'='*50}")
    print("  METABOLOMICS MODEL DETERMINISM TEST")
    print(f"{'='*50}")

    if not os.path.exists(METABOLOMICS_MODEL_PKL):
        print("  SKIP: metabolomics_model.pkl not found")
        return True

    model = joblib.load(METABOLOMICS_MODEL_PKL)

    # Fixed test input
    test_inputs = [
        np.random.RandomState(42).rand(1, 60),
        np.zeros((1, 60)),
        np.ones((1, 60)),
    ]

    for idx, test_input in enumerate(test_inputs):
        predictions = []
        for i in range(N_REPEATS):
            p = float(model.predict_proba(test_input)[0, 1])
            predictions.append(p)

        unique = set(predictions)
        if len(unique) == 1:
            print(f"  [PASS]: test_input_{idx} - {N_REPEATS} identical predictions: {predictions[0]:.8f}")
        else:
            print(f"  [FAIL]: test_input_{idx} - {len(unique)} unique values in {N_REPEATS} runs!")
            print(f"    Values: {sorted(unique)}")
            return False

    print(f"  [PASS] Metabolomics model is DETERMINISTIC")
    return True


def test_feature_extraction_determinism():
    """Test that ViT feature extraction is deterministic."""
    print(f"\n{'='*50}")
    print("  FEATURE EXTRACTION DETERMINISM TEST")
    print(f"{'='*50}")

    for label in ["Positive", "Negative"]:
        folder = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(folder):
            continue
        files = sorted(os.listdir(folder))
        if not files:
            continue

        img = Image.open(os.path.join(folder, files[0])).convert("RGB")

        features = []
        for i in range(10):
            feats = extract_vit_features(img)
            features.append(feats)

        # Check all feature vectors are identical
        for i in range(1, len(features)):
            if not np.array_equal(features[0], features[i]):
                print(f"  [FAIL]: {label}/{files[0]} - features differ between runs!")
                return False

        print(f"  [PASS]: {label}/{files[0]} - 10 identical feature vectors")

    print(f"  [PASS] Feature extraction is DETERMINISTIC")
    return True


if __name__ == "__main__":
    all_pass = True

    all_pass &= test_feature_extraction_determinism()
    all_pass &= test_image_determinism()
    all_pass &= test_metabolomics_determinism()

    print(f"\n{'='*50}")
    if all_pass:
        print("  [PASS] ALL DETERMINISM TESTS PASSED")
    else:
        print("  [FAIL] SOME DETERMINISM TESTS FAILED")
    print(f"{'='*50}")

    sys.exit(0 if all_pass else 1)
