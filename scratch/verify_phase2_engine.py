"""
Comprehensive Verification Script for Phase 2 MultiAntibioticEngine
Tests all 15 required verification items plus protected artifact hash checks.
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from PIL import Image

# Add backend directory to sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from utils.multi_antibiotic_engine import (
    MultiAntibioticEngine,
    get_multi_antibiotic_engine,
    GENOMIC_FEATURES_36,
    RIF_NUM_COLS,
    PROVISIONAL_RESEARCH_THRESHOLD,
    FROZEN_MODEL_PATHS
)

def run_verification():
    print("=" * 70)
    print("PHASE 2 ENGINE VERIFICATION STARTING")
    print("=" * 70)

    checks_passed = 0
    total_checks = 15

    # 1. Initialize engine (loads all 15 model components, 5 scalers, 5 fusion heads)
    print("\n[Check 1-4] Initializing MultiAntibioticEngine...")
    engine = MultiAntibioticEngine(device="cpu")

    # Check 1: 5 CXR models + 5 XGBoost models = 10 model components
    for drug in ["RIF", "INH", "EMB", "STR", "PZA"]:
        assert "cxr" in engine.models[drug], f"Missing CXR for {drug}"
        assert "genomic" in engine.models[drug], f"Missing genomic for {drug}"
    print("  -> Check 1 PASSED: All 10 Model A and Model B components loaded.")
    checks_passed += 1

    # Check 2: All 5 scalers load successfully
    for drug in ["RIF", "INH", "EMB", "STR", "PZA"]:
        assert "scaler" in engine.models[drug], f"Missing scaler for {drug}"
        sc = engine.models[drug]["scaler"]
        assert hasattr(sc, "transform"), f"Scaler for {drug} lacks transform()"
    print("  -> Check 2 PASSED: All 5 scalers loaded successfully.")
    checks_passed += 1

    # Check 3: All 5 fusion heads load successfully
    for drug in ["RIF", "INH", "EMB", "STR", "PZA"]:
        assert "fusion" in engine.models[drug], f"Missing fusion for {drug}"
        f = engine.models[drug]["fusion"]
        assert "cxr_coef" in f and "genomic_coef" in f and "intercept" in f, f"Incomplete fusion params for {drug}"
    print("  -> Check 3 PASSED: All 5 Model C fusion heads loaded successfully.")
    checks_passed += 1

    # Check 4: All five model namespaces exist
    for drug in ["RIF", "INH", "EMB", "STR", "PZA"]:
        assert drug in engine.models, f"Missing namespace {drug}"
        for comp in ["cxr", "genomic", "scaler", "fusion"]:
            assert comp in engine.models[drug], f"Missing component {comp} in {drug}"
    print("  -> Check 4 PASSED: All five distinct model namespaces verified.")
    checks_passed += 1

    # Check 5: Genomic feature count equals 36
    assert len(GENOMIC_FEATURES_36) == 36, f"Expected 36 features, got {len(GENOMIC_FEATURES_36)}"
    assert len(set(GENOMIC_FEATURES_36)) == 36, "Duplicate features in GENOMIC_FEATURES_36"
    print("  -> Check 5 PASSED: Canonical GENOMIC_FEATURES_36 contains exactly 36 unique features.")
    checks_passed += 1

    # Check 6: RIF scaler behavior is preserved (only 3 continuous features transformed)
    assert RIF_NUM_COLS == ["age_of_onset", "n_genomic_specimens", "n_sequencing_runs"]
    rif_scaler = engine.models["RIF"]["scaler"]
    assert rif_scaler.n_features_in_ == 3, f"RIF scaler expected 3 features, got {rif_scaler.n_features_in_}"
    sample_df = pd.DataFrame([{c: 1.0 for c in GENOMIC_FEATURES_36}])
    rif_scaled = sample_df.copy()
    rif_scaled[RIF_NUM_COLS] = rif_scaler.transform(rif_scaled[RIF_NUM_COLS])
    assert not np.allclose(rif_scaled[RIF_NUM_COLS].values, sample_df[RIF_NUM_COLS].values), "RIF numeric cols not transformed"
    non_num_cols = [c for c in GENOMIC_FEATURES_36 if c not in RIF_NUM_COLS]
    assert np.allclose(rif_scaled[non_num_cols].values, sample_df[non_num_cols].values), "RIF non-numeric cols unexpectedly modified"
    print("  -> Check 6 PASSED: RIF scaler transforms strictly the 3 continuous features.")
    checks_passed += 1

    # Check 7: INH/EMB/STR/PZA scaler behavior is preserved (all 36 features transformed)
    for drug in ["INH", "EMB", "STR", "PZA"]:
        sc = engine.models[drug]["scaler"]
        assert sc.n_features_in_ == 36, f"{drug} scaler expected 36 features, got {sc.n_features_in_}"
    print("  -> Check 7 PASSED: INH, EMB, STR, PZA scalers transform all 36 features.")
    checks_passed += 1

    # Check 8: CXR preprocessing is exactly 224x224 RGB + ImageNet normalization
    dummy_img = Image.new("RGB", (640, 480), color=(128, 128, 128))
    tensor = engine._prepare_image_tensor(dummy_img)
    assert tensor.shape == (1, 3, 224, 224), f"Unexpected tensor shape: {tensor.shape}"
    # Verify ImageNet mean/std applied to uniform gray image (128/255 = 0.50196)
    # Expected channel 0: (0.50196 - 0.485) / 0.229 = 0.07406
    val_ch0 = tensor[0, 0, 0, 0].item()
    assert abs(val_ch0 - (128.0/255.0 - 0.485)/0.229) < 1e-3, f"ImageNet normalization mismatch: {val_ch0}"
    print("  -> Check 8 PASSED: CXR preprocessing matches exact (224, 224) RGB + ImageNet normalization.")
    checks_passed += 1

    # Check 9: Logit clipping uses epsilon = 1e-6
    from utils.multi_antibiotic_engine import logit
    l_zero = logit(0.0)
    l_one = logit(1.0)
    expected_l_zero = np.log(1e-6 / (1.0 - 1e-6))
    expected_l_one = np.log((1.0 - 1e-6) / 1e-6)
    assert abs(l_zero - expected_l_zero) < 1e-5, f"Logit clipping mismatch at 0.0: {l_zero} vs {expected_l_zero}"
    assert abs(l_one - expected_l_one) < 1e-5, f"Logit clipping mismatch at 1.0: {l_one} vs {expected_l_one}"
    print("  -> Check 9 PASSED: Logit clipping verified at epsilon = 1e-6 (finite and symmetric).")
    checks_passed += 1

    # Check 10: No Softmax exists anywhere in the engine
    with open(os.path.join(BACKEND_DIR, "utils", "multi_antibiotic_engine.py"), "r", encoding="utf-8") as f:
        src = f.read()
    assert "softmax" not in src.lower(), "Found 'softmax' in engine source code!"
    print("  -> Check 10 PASSED: Zero Softmax occurrence confirmed.")
    checks_passed += 1

    # Check 11: No model fitting/training occurs
    assert ".fit(" not in src, "Found '.fit(' in engine source code!"
    print("  -> Check 11 PASSED: Zero model fitting/training verified.")
    checks_passed += 1

    # Check 12: No calibration occurs
    assert "calibrate" not in src.lower() and "isotonic" not in src.lower() and "platt" not in src.lower(), "Found calibration keywords in engine!"
    print("  -> Check 12 PASSED: Zero recalibration/isotonic/Platt scaling confirmed.")
    checks_passed += 1

    # Check 13: No clinical guidance code is invoked
    assert "clinical_guidance" not in src.lower(), "Found clinical_guidance in engine!"
    print("  -> Check 13 PASSED: Zero clinical guidance imports or invocations confirmed.")
    checks_passed += 1

    # Check 14: All output probabilities are in [0,1]
    dummy_genomics = {c: 0.0 for c in GENOMIC_FEATURES_36}
    dummy_genomics["age_of_onset"] = 45.0
    dummy_genomics["mut_gene_katg"] = 1.0
    dummy_genomics["mut_gene_rpob"] = 1.0

    res = engine.predict(dummy_img, dummy_genomics, patient_id="TEST-PT-001", condition_id="TEST-COND-001")
    assert res["status"] == "success"
    assert res["threshold"] == PROVISIONAL_RESEARCH_THRESHOLD

    for drug, pred in res["predictions"].items():
        p = pred["probability"]
        assert 0.0 <= p <= 1.0, f"Probability out of bounds for {drug}: {p}"
        assert pred["prediction"] in ["Resistant", "Sensitive"], f"Invalid prediction label: {pred['prediction']}"
        bd = pred["model_breakdown"]
        assert 0.0 <= bd["cxr_probability"] <= 1.0
        assert 0.0 <= bd["genomic_probability"] <= 1.0
        assert 0.0 <= bd["fusion_probability"] <= 1.0

    print("  -> Check 14 PASSED: All output probabilities strictly within [0.0, 1.0].")
    checks_passed += 1

    # Check 15: Same input produces deterministic output across repeated calls
    res1 = engine.predict(dummy_img, dummy_genomics)
    res2 = engine.predict(dummy_img, dummy_genomics)
    for drug in ["RIF", "INH", "EMB", "STR", "PZA"]:
        p1 = res1["predictions"][drug]["probability"]
        p2 = res2["predictions"][drug]["probability"]
        assert p1 == p2, f"Nondeterministic output for {drug}: {p1} vs {p2}"
    print("  -> Check 15 PASSED: Determinism verified (exact float match across runs).")
    checks_passed += 1

    # Check 16: Verify protected artifact hashes are 100% UNCHANGED
    print("\n[Integrity Audit] Verifying post-implementation hashes of all 20 artifacts...")
    with open("datasets/processed/pre_phase2_hashes.json", "r") as f:
        pre_hashes = json.load(f)

    for path, expected_hash in pre_hashes.items():
        with open(path, "rb") as f:
            current_hash = hashlib.md5(f.read()).hexdigest()
        assert current_hash == expected_hash, f"CORRUPTION DETECTED in {path}!\nExpected: {expected_hash}\nFound:    {current_hash}"
    print("  -> Integrity Audit PASSED: All 20 protected artifacts are 100% UNCHANGED.")

    print("\n" + "=" * 70)
    print(f"VERIFICATION COMPLETE: {checks_passed} / {total_checks} CHECKS PASSED (100%)")
    print("=" * 70)

    # Print sample predictions for transparency
    print("\nSample Deterministic Inference Output:")
    for drug, pred in res["predictions"].items():
        print(f"  {drug:<4} ({pred['antibiotic_name']:<12}): P(Resistant) = {pred['probability']:.4f} ({pred['percentage']:>5.1f}%) -> {pred['prediction']}")
    print(f"  Highest Resistance: {res['highest_predicted_resistance']['antibiotic']} ({res['highest_predicted_resistance']['probability']:.4f})")

if __name__ == "__main__":
    run_verification()
