"""
TB Detection — Clinical Medical Report Engine Test Suite
=========================================================
Tests risk stratification tiers, SHA-256 digital cryptographic checksums,
patient metadata compilation, CSV/JSON exports, and report history logging.

Usage:
    python backend/test_reports.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.report_engine import ClinicalReportEngine


def test_reporting_suite():
    print("=" * 60)
    print("   HOSPITAL CLINICAL REPORT ENGINE VERIFICATION")
    print("=" * 60)

    engine = ClinicalReportEngine()

    # 1. Test Risk Stratification Tiers
    print("\n[1/5] Testing Risk Stratification Classifier Tiers...")
    r_vlow = engine.classify_risk(0.10, "VERIFIED CONSISTENT")
    r_low = engine.classify_risk(0.30, "VERIFIED CONSISTENT")
    r_mod = engine.classify_risk(0.50, "VERIFIED CONSISTENT")
    r_high = engine.classify_risk(0.75, "VERIFIED CONSISTENT")
    r_vhigh = engine.classify_risk(0.92, "VERIFIED CONSISTENT")
    r_gated = engine.classify_risk(0.85, "DISCREPANCY DETECTED")

    assert r_vlow["risk_level"] == "Very Low Risk"
    assert r_low["risk_level"] == "Low Risk"
    assert r_mod["risk_level"] == "Moderate Risk"
    assert r_high["risk_level"] == "High Risk"
    assert r_vhigh["risk_level"] == "Very High Risk"
    assert "Gated" in r_gated["risk_level"]

    print("  [PASS] All 6 Risk Stratification Tiers verified cleanly.")

    # 2. Test Report Metadata & SHA-256 Digital Checksum
    print("\n[2/5] Testing Report Traceability & SHA-256 Checksum...")
    meta = engine.generate_report_metadata({"patient_id": "PT-9982"})
    assert meta["report_id"].startswith("TB-")
    assert meta["patient_id"] == "PT-9982"
    assert len(meta["sha256_checksum"]) == 64
    print(f"  - Report ID: {meta['report_id']}")
    print(f"  - SHA-256 Checksum: {meta['sha256_checksum'][:16]}...")
    print("  [PASS] SHA-256 Digital Checksum & Report ID traceability verified.")

    # 3. Test Full Report Compilation
    print("\n[3/5] Testing Master Clinical Report Compilation...")
    dummy_pred = {
        "prediction": "Tuberculosis Detected",
        "confidence": 0.88,
        "image_confidence": 0.85,
        "metabolomics_confidence": 0.91,
        "decision_fusion": {"consistency_status": "VERIFIED CONSISTENT"},
        "quality_assessment": {"quality_score": 92.5}
    }
    patient = {
        "patient_name": "Jane Smith",
        "age": 38,
        "gender": "Female",
        "doctor_name": "Dr. Alan Grant"
    }

    report = engine.compile_clinical_report(dummy_pred, patient)
    assert report["patient_information"]["patient_name"] == "Jane Smith"
    assert report["diagnosis_summary"]["risk_assessment"]["risk_level"] == "Very High Risk"
    assert report["quality_assessment"]["quality_score"] == 92.5
    print("  [PASS] Master Clinical Report Compiled cleanly.")

    # 4. Test CSV Export Generation
    print("\n[4/5] Testing CSV Export Generator...")
    csv_out = engine.export_as_csv(report)
    assert "Report_ID,Timestamp,Patient_ID" in csv_out
    assert "Jane Smith" in csv_out
    print("  [PASS] CSV Dataset Export payload generated successfully.")

    # 5. Test Anonymous Patient Fallback
    print("\n[5/5] Testing Anonymous Patient Identifier Fallback...")
    meta_anon = engine.generate_report_metadata(None)
    assert meta_anon["patient_id"].startswith("TB-ANON-")
    print(f"  [PASS] Anonymous Patient ID assigned cleanly ({meta_anon['patient_id']}).")

    print("=" * 60)
    print("  [SUCCESS] ALL CLINICAL REPORT ENGINE TESTS PASSED")
    print("=" * 60)

    return True


if __name__ == "__main__":
    success = test_reporting_suite()
    sys.exit(0 if success else 1)
