"""
TB Detection — Image Quality Assessment (IQA) & Validation Test Suite
=====================================================================
Tests blur detection, brightness/contrast analysis, noise estimation,
microscopy relevance validation, duplicate hashing, and quality scoring.

Usage:
    python backend/test_iqa.py
"""

import os
import sys
import io
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.iqa_engine import ImageQualityAssessor
from inference_config import DATASET_DIR


def test_iqa_pipeline():
    print("=" * 60)
    print("   IMAGE QUALITY ASSESSMENT (IQA) SUITE VERIFICATION")
    print("=" * 60)

    assessor = ImageQualityAssessor()

    # 1. High Quality TB Microscopy Image Test
    print("\n[1/6] Testing Real TB Microscopy Image...")
    pos_dir = os.path.join(DATASET_DIR, "Positive")
    if os.path.exists(pos_dir) and os.listdir(pos_dir):
        sample_fname = sorted(os.listdir(pos_dir))[0]
        with open(os.path.join(pos_dir, sample_fname), "rb") as f:
            real_bytes = f.read()

        report_real = assessor.evaluate_image_quality(real_bytes, sample_fname)
        print(f"  - Overall Status: {report_real['overall_status']}")
        print(f"  - Quality Score: {report_real['quality_score']} / 100")
        print(f"  - Microscopy Relevance: {report_real['microscopy_relevance']['relevance_pct']}%")
        print(f"  - Blur Laplacian Var: {report_real['blur_assessment']['laplacian_variance']}")
        assert report_real["eligible"] == True, "Real microscopy image should be eligible for AI inference!"
        print("  [PASS] Real TB microscopy image passed IQA validation cleanly.")
    else:
        print("  [SKIP] Primary dataset positive folder empty.")

    # 2. Blur Detection Test
    print("\n[2/6] Testing Blurry Image Detection...")
    sharp_arr = np.random.RandomState(42).randint(50, 200, (224, 224, 3), dtype=np.uint8)
    blurry_arr = cv2.GaussianBlur(sharp_arr, (21, 21), 10)
    blurry_img = Image.fromarray(blurry_arr)
    buf = io.BytesIO()
    blurry_img.save(buf, format="JPEG")

    report_blur = assessor.evaluate_image_quality(buf.getvalue(), "blurry.jpg")
    print(f"  - Blur Status: {report_blur['blur_assessment']['status']}")
    print(f"  - Blur Score: {report_blur['blur_assessment']['blur_score']}%")
    assert report_blur["blur_assessment"]["passed"] == False, "Heavy blur should fail blur assessment!"
    print("  [PASS] Blurry image correctly flagged and rejected.")

    # 3. Brightness & Underexposure Test
    print("\n[3/6] Testing Underexposed (Too Dark) Image...")
    dark_arr = np.ones((224, 224, 3), dtype=np.uint8) * 10
    dark_img = Image.fromarray(dark_arr)
    buf = io.BytesIO()
    dark_img.save(buf, format="JPEG")

    report_dark = assessor.evaluate_image_quality(buf.getvalue(), "dark.jpg")
    print(f"  - Brightness Status: {report_dark['brightness_contrast_assessment']['brightness_status']}")
    print(f"  - Mean Brightness: {report_dark['brightness_contrast_assessment']['mean_brightness']}")
    assert report_dark["brightness_contrast_assessment"]["passed"] == False or "Underexposed" in report_dark["brightness_contrast_assessment"]["brightness_status"]
    print("  [PASS] Dark underexposed image correctly flagged.")

    # 4. Non-Microscopy Image Test (e.g. Blank Document / Selfie)
    print("\n[4/6] Testing Non-Microscopy Image Rejection (Document / Screenshot)...")
    doc_arr = np.ones((224, 224, 3), dtype=np.uint8) * 245  # Flat white background
    cv2.putText(doc_arr, "DOCUMENT TEXT", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    doc_img = Image.fromarray(doc_arr)
    buf = io.BytesIO()
    doc_img.save(buf, format="JPEG")

    report_doc = assessor.evaluate_image_quality(buf.getvalue(), "document.jpg")
    print(f"  - Microscopy Relevance Score: {report_doc['microscopy_relevance']['relevance_pct']}%")
    print(f"  - Reason: {report_doc['microscopy_relevance']['reason']}")
    assert report_doc["eligible"] == False, "Non-microscopy document should be rejected!"
    print("  [PASS] Non-microscopy document image correctly rejected.")

    # 5. Duplicate Detection Test
    print("\n[5/6] Testing Duplicate Hash Detection...")
    dup_bytes = buf.getvalue()
    rep1 = assessor.evaluate_image_quality(dup_bytes, "doc1.jpg")
    rep2 = assessor.evaluate_image_quality(dup_bytes, "doc1.jpg")
    print(f"  - Duplicate Detected: {rep2['duplicate_detected']}")
    assert rep2["duplicate_detected"] == True, "Duplicate upload should be flagged!"
    print("  [PASS] Duplicate image upload correctly flagged.")

    # 6. Quality Scoring Consistency
    print("\n[6/6] Testing Quality Score Range (0 - 100)...")
    score = report_dark["quality_score"]
    assert 0.0 <= score <= 100.0, f"Quality score out of bounds: {score}"
    print(f"  [PASS] Quality Score computation verified ({score}/100).")

    print("=" * 60)
    print("  [SUCCESS] ALL IMAGE QUALITY ASSESSMENT (IQA) TESTS PASSED")
    print("=" * 60)

    return True


if __name__ == "__main__":
    success = test_iqa_pipeline()
    sys.exit(0 if success else 1)
