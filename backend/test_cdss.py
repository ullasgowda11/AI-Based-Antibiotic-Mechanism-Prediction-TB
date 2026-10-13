"""
TB Detection — Clinical Decision Support System (CDSS) Test Suite
===================================================================
Tests Positive/Negative/Gated workflows, risk explanations, clinical summaries,
public health references, and strict medical AI safety rules.

Usage:
    python backend/test_cdss.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.clinical_guidance_engine import ClinicalGuidanceEngine


def test_cdss_engine():
    print("=" * 60)
    print("   CLINICAL DECISION SUPPORT SYSTEM (CDSS) VERIFICATION")
    print("=" * 60)

    engine = ClinicalGuidanceEngine()

    # 1. Test Knowledge Base & References Loading
    print("\n[1/5] Testing Knowledge Base & WHO/CDC Reference Loading...")
    kb = engine.load_knowledge_base()
    assert len(kb.get("references", [])) >= 3, "Expected at least 3 WHO/CDC reference citations"
    assert len(kb.get("standard_medications_info", [])) == 4, "Expected 4 standard first-line anti-TB medications"
    assert len(kb.get("faqs", [])) >= 4, "Expected at least 4 educational FAQs"
    print(f"  [PASS] Knowledge Base loaded cleanly ({len(kb['references'])} references, {len(kb['faqs'])} FAQs).")

    # 2. Test Positive Prediction Workflow
    print("\n[2/5] Testing POSITIVE Prediction Guidance Workflow...")
    dummy_pos = {
        "prediction": "Tuberculosis Detected",
        "confidence": 0.88,
        "image_confidence": 0.85,
        "metabolomics_confidence": 0.91,
        "decision_fusion": {"consistency_status": "VERIFIED CONSISTENT"},
        "quality_assessment": {"quality_score": 90.0}
    }
    g_pos = engine.generate_guidance(dummy_pos)

    assert g_pos["workflow_type"] == "POSITIVE_TB_DETECTED"
    assert len(g_pos["recommended_next_steps"]) >= 3
    assert len(g_pos["patient_precautions"]) >= 3
    assert "MULTIMODAL AI CLINICAL SUMMARY" in g_pos["clinical_summary"]
    print("  [PASS] Positive guidance workflow verified cleanly.")

    # 3. Test Negative Prediction Workflow
    print("\n[3/5] Testing NEGATIVE Prediction Guidance Workflow...")
    dummy_neg = {
        "prediction": "No TB Detected",
        "confidence": 0.12,
        "image_confidence": 0.10,
        "metabolomics_confidence": 0.14,
        "decision_fusion": {"consistency_status": "VERIFIED CONSISTENT"},
        "quality_assessment": {"quality_score": 88.0}
    }
    g_neg = engine.generate_guidance(dummy_neg)

    assert g_neg["workflow_type"] == "NEGATIVE_NO_TB"
    assert "No evidence of Mycobacterium tuberculosis was detected" in g_neg["guidance_text"]
    print("  [PASS] Negative guidance workflow verified cleanly.")

    # 4. Test Discrepancy / Gated Workflow
    print("\n[4/5] Testing DISCREPANCY Gated Guidance Workflow...")
    dummy_gated = {
        "prediction": "INCONSISTENT / RE-VERIFICATION REQUIRED",
        "confidence": 0.50,
        "decision_fusion": {"consistency_status": "DISCREPANCY DETECTED"}
    }
    g_gated = engine.generate_guidance(dummy_gated)

    assert g_gated["workflow_type"] == "GATED_DISCREPANCY"
    assert "Verification Required" in g_gated["guidance_title"]
    print("  [PASS] Discrepancy gated guidance workflow verified cleanly.")

    # 5. Test Safety Rule Assertions (Zero Individual Prescriptions / Mandatory Disclaimer)
    print("\n[5/5] Testing Medical AI Safety Rules & Disclaimers...")
    summary_text = g_pos["clinical_summary"] + " " + g_pos["guidance_text"]
    assert "mg/kg" not in summary_text, "Safety Breach: Individual dosage numbers detected!"
    assert engine.MANDATORY_DISCLAIMER in g_pos["disclaimer"]
    print("  [PASS] Medical AI Safety Rules & mandatory disclaimer verified.")

    print("=" * 60)
    print("  [SUCCESS] ALL CLINICAL DECISION SUPPORT (CDSS) TESTS PASSED")
    print("=" * 60)

    return True


if __name__ == "__main__":
    success = test_cdss_engine()
    sys.exit(0 if success else 1)
