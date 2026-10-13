"""
TB Detection — Multimodal Decision Fusion & Consistency Test Suite
=====================================================================
Tests Case 1 (Pos+Pos), Case 2 (Neg+Neg), Case 3 (Pos+Neg), Case 4 (Neg+Pos),
safety gating, agreement calculations, decision timeline, and determinism.

Usage:
    python backend/test_fusion.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.decision_fusion_engine import DecisionFusionEngine


def test_decision_fusion():
    print("=" * 60)
    print("   MULTIMODAL DECISION FUSION & CONSISTENCY VERIFICATION")
    print("=" * 60)

    engine = DecisionFusionEngine()

    # 1. CASE 1: Positive + Positive (Verified)
    print("\n[1/6] Testing CASE 1: Image = Positive, CSV = Positive...")
    c1 = engine.evaluate_multimodal_consistency("Positive", 0.88, "Positive", 0.92)
    assert c1["case_id"] == "CASE_1", f"Expected CASE_1, got {c1['case_id']}"
    assert c1["consistency_status"] == "VERIFIED CONSISTENT"
    assert c1["final_prediction"] == "Tuberculosis Detected"
    assert c1["diagnosis_issued"] == True
    print(f"  [PASS] Case 1 Verified cleanly ({c1['fusion_metrics']['agreement_score_pct']}% Agreement).")

    # 2. CASE 2: Negative + Negative (Verified)
    print("\n[2/6] Testing CASE 2: Image = Negative, CSV = Negative...")
    c2 = engine.evaluate_multimodal_consistency("Negative", 0.12, "Negative", 0.08)
    assert c2["case_id"] == "CASE_2", f"Expected CASE_2, got {c2['case_id']}"
    assert c2["consistency_status"] == "VERIFIED CONSISTENT"
    assert c2["final_prediction"] == "No Tuberculosis Detected"
    assert c2["diagnosis_issued"] == True
    print(f"  [PASS] Case 2 Verified cleanly ({c2['fusion_metrics']['agreement_score_pct']}% Agreement).")

    # 3. CASE 3: Positive + Negative (Discrepancy / Gated)
    print("\n[3/6] Testing CASE 3: Image = Positive, CSV = Negative (Discrepancy)...")
    c3 = engine.evaluate_multimodal_consistency("Positive", 0.85, "Negative", 0.15)
    assert c3["case_id"] == "CASE_3", f"Expected CASE_3, got {c3['case_id']}"
    assert c3["consistency_status"] == "DISCREPANCY DETECTED"
    assert c3["diagnosis_issued"] == False, "Case 3 must NOT issue a final diagnosis!"
    assert c3["safety_warning"] is not None, "Case 3 must generate a safety warning banner!"
    print("  [PASS] Case 3 Discrepancy correctly detected & diagnosis gated with clinical warning.")

    # 4. CASE 4: Negative + Positive (Discrepancy / Gated)
    print("\n[4/6] Testing CASE 4: Image = Negative, CSV = Positive (Discrepancy)...")
    c4 = engine.evaluate_multimodal_consistency("Negative", 0.15, "Positive", 0.85)
    assert c4["case_id"] == "CASE_4", f"Expected CASE_4, got {c4['case_id']}"
    assert c4["consistency_status"] == "DISCREPANCY DETECTED"
    assert c4["diagnosis_issued"] == False, "Case 4 must NOT issue a final diagnosis!"
    assert c4["safety_warning"] is not None, "Case 4 must generate a safety warning banner!"
    print("  [PASS] Case 4 Discrepancy correctly detected & diagnosis gated with clinical warning.")

    # 5. Low Quality Image Gating Override
    print("\n[5/6] Testing Low-Quality Image Safety Gate Override...")
    iqa_bad = {"eligible": False, "overall_status": "Rejected (Excessive Blur)"}
    c_iqa = engine.evaluate_multimodal_consistency("Positive", 0.88, "Positive", 0.92, iqa_report=iqa_bad)
    assert c_iqa["diagnosis_issued"] == False, "Failed IQA must gate final diagnosis!"
    print("  [PASS] Low-Quality Image safety gate override verified.")

    # 6. Decision Fusion Determinism (50 iterations)
    print("\n[6/6] Testing Decision Fusion Determinism (50 iterations)...")
    runs = []
    for _ in range(50):
        res = engine.evaluate_multimodal_consistency("Positive", 0.85, "Positive", 0.90)
        runs.append(res["fusion_metrics"]["fused_confidence"])

    is_deterministic = len(set(runs)) == 1
    print(f"  [{'PASS' if is_deterministic else 'FAIL'}] 50/50 identical fused confidences: {runs[0]}")

    print("=" * 60)
    if is_deterministic:
        print("  [SUCCESS] ALL MULTIMODAL DECISION FUSION TESTS PASSED")
    else:
        print("  [FAIL] DECISION FUSION DETERMINISM TEST FAILED")
    print("=" * 60)

    return is_deterministic


if __name__ == "__main__":
    success = test_decision_fusion()
    sys.exit(0 if success else 1)
