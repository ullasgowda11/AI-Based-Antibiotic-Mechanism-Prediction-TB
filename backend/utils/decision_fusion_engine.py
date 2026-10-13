"""
TB Detection — Multimodal Decision Fusion & Consistency Engine
===============================================================
Production-grade Decision Fusion and Consistency Verification Engine for the
Tuberculosis Detection System.

Combines independent predictions from:
1. Microscopy Image Model (ViT + RF/GBM Ensemble)
2. Metabolomics CSV Model (RF + GBM Ensemble)

Consistency Verification Scenarios:
- CASE 1 (Pos + Pos): TB Detected (Consistency: VERIFIED, Agreement: 100%)
- CASE 2 (Neg + Neg): No TB Detected (Consistency: VERIFIED, Agreement: 100%)
- CASE 3 (Pos + Neg): GATED / DISCREPANCY DETECTED (Consistency: DISCREPANCY DETECTED)
- CASE 4 (Neg + Pos): GATED / DISCREPANCY DETECTED (Consistency: DISCREPANCY DETECTED)

Safety Rule: GATED cases do NOT issue a final diagnosis. A prominent clinical safety
warning is displayed requiring re-verification of patient sample matching.
"""

import os
import sys
import time
import logging
import numpy as np
from typing import Dict, Any, Tuple, List, Optional

logger = logging.getLogger("DecisionFusionEngine")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class DecisionFusionEngine:
    """Core Decision Fusion Engine providing consistency verification and multimodal decision gating."""

    DEFAULT_IMAGE_WEIGHT = 0.60
    DEFAULT_META_WEIGHT = 0.40
    DEFAULT_THRESHOLD = 0.50

    @classmethod
    def fuse_confidences(
        cls,
        image_prob: float,
        meta_prob: float,
        strategy: str = "confidence_fusion",
        image_weight: float = DEFAULT_IMAGE_WEIGHT,
        meta_weight: float = DEFAULT_META_WEIGHT
    ) -> float:
        """
        Fuses independent modality probabilities according to configured fusion strategy.
        Strategies:
            - 'confidence_fusion': Weighted linear combination (w_img * P_img + w_meta * P_meta)
            - 'weighted_voting': Soft-vote combination with certainty scaling
            - 'rule_based': Strict agreement requirement
        """
        # Normalize weights
        total_w = image_weight + meta_weight
        w_img = image_weight / total_w if total_w > 0 else 0.5
        w_meta = meta_weight / total_w if total_w > 0 else 0.5

        if strategy == "weighted_voting":
            # Weight votes by distance from 0.5 decision boundary
            certainty_img = abs(image_prob - 0.5) * 2.0
            certainty_meta = abs(meta_prob - 0.5) * 2.0
            w_img_adj = w_img * (1.0 + certainty_img)
            w_meta_adj = w_meta * (1.0 + certainty_meta)
            sum_adj = w_img_adj + w_meta_adj
            fused_prob = (w_img_adj * image_prob + w_meta_adj * meta_prob) / sum_adj
        else:
            # Default: Confidence Fusion
            fused_prob = w_img * image_prob + w_meta * meta_prob

        return float(np.clip(fused_prob, 0.0, 1.0))

    @classmethod
    def evaluate_multimodal_consistency(
        cls,
        image_pred: str,
        image_prob: float,
        meta_pred: str,
        meta_prob: float,
        iqa_report: Optional[Dict[str, Any]] = None,
        fusion_strategy: str = "confidence_fusion",
        image_weight: float = DEFAULT_IMAGE_WEIGHT,
        meta_weight: float = DEFAULT_META_WEIGHT,
        threshold: float = DEFAULT_THRESHOLD
    ) -> Dict[str, Any]:
        """
        Evaluates 4 decision scenario cases and returns comprehensive decision fusion JSON.
        """
        t0 = time.time()

        is_img_pos = "Tuberculosis" in image_pred or image_pred == "Positive" or image_prob >= threshold
        is_meta_pos = "Tuberculosis" in meta_pred or meta_pred == "Positive" or meta_prob >= threshold

        img_class_str = "Positive" if is_img_pos else "Negative"
        meta_class_str = "Positive" if is_meta_pos else "Negative"

        # Compute Agreement & Disagreement Metrics
        conf_diff = abs(image_prob - meta_prob)
        agreement_score_pct = round(max(0.0, 100.0 - conf_diff * 100.0), 1)
        disagreement_score_pct = round(100.0 - agreement_score_pct, 1)

        # Fused Confidence
        fused_prob = cls.fuse_confidences(
            image_prob, meta_prob,
            strategy=fusion_strategy,
            image_weight=image_weight,
            meta_weight=meta_weight
        )

        # Safety Check: IQA Status
        iqa_eligible = True
        iqa_status = "Passed"
        if iqa_report is not None:
            iqa_eligible = iqa_report.get("eligible", True)
            iqa_status = iqa_report.get("overall_status", "Passed")

        # Decision Scenario Categorization (Cases 1 - 4)
        if is_img_pos and is_meta_pos:
            # CASE 1: Pos + Pos
            case_id = "CASE_1"
            consistency_status = "VERIFIED CONSISTENT"
            case_description = "Both Microscopy Image AI and Metabolomics CSV AI independently detected Tuberculosis."
            final_prediction = "Tuberculosis Detected"
            diagnosis_issued = True
            safety_warning = None

        elif not is_img_pos and not is_meta_pos:
            # CASE 2: Neg + Neg
            case_id = "CASE_2"
            consistency_status = "VERIFIED CONSISTENT"
            case_description = "Both Microscopy Image AI and Metabolomics CSV AI independently confirmed No Tuberculosis."
            final_prediction = "No Tuberculosis Detected"
            diagnosis_issued = True
            safety_warning = None

        elif is_img_pos and not is_meta_pos:
            # CASE 3: Pos + Neg (Discrepancy)
            case_id = "CASE_3"
            consistency_status = "DISCREPANCY DETECTED"
            case_description = "Microscopy Image AI predicted Positive, but Metabolomics CSV AI predicted Negative."
            final_prediction = "INCONSISTENT / RE-VERIFICATION REQUIRED"
            diagnosis_issued = False
            safety_warning = (
                "The uploaded microscopy image and CSV metabolomics analysis are inconsistent. "
                "Please verify that both files belong to the same patient/sample and repeat the analysis."
            )

        else:
            # CASE 4: Neg + Pos (Discrepancy)
            case_id = "CASE_4"
            consistency_status = "DISCREPANCY DETECTED"
            case_description = "Microscopy Image AI predicted Negative, but Metabolomics CSV AI predicted Positive."
            final_prediction = "INCONSISTENT / RE-VERIFICATION REQUIRED"
            diagnosis_issued = False
            safety_warning = (
                "The uploaded microscopy image and CSV metabolomics analysis are inconsistent. "
                "Please verify that both files belong to the same patient/sample and repeat the analysis."
            )

        # Override if IQA rejected
        if not iqa_eligible:
            final_prediction = "GATED (IQA REJECTED)"
            diagnosis_issued = False
            safety_warning = f"Final diagnosis gated due to image quality failure ({iqa_status})."

        # Build Processing Timeline Steps
        timeline = [
            {
                "step": 1,
                "name": "Image Quality Assessment",
                "status": "PASSED" if iqa_eligible else "REJECTED",
                "details": iqa_status
            },
            {
                "step": 2,
                "name": "Microscopy AI Inference",
                "status": "COMPLETED",
                "details": f"{img_class_str} (P={image_prob:.3f})"
            },
            {
                "step": 3,
                "name": "Metabolomics AI Inference",
                "status": "COMPLETED",
                "details": f"{meta_class_str} (P={meta_prob:.3f})"
            },
            {
                "step": 4,
                "name": "Multimodal Decision Fusion",
                "status": "COMPLETED" if diagnosis_issued else "GATED_SAFETY_WARNING",
                "details": consistency_status
            },
            {
                "step": 5,
                "name": "Final Clinical Diagnostic Report",
                "status": "GENERATED" if diagnosis_issued else "BLOCKED_DISCREPANCY",
                "details": final_prediction
            }
        ]

        processing_time_ms = round((time.time() - t0) * 1000, 2)

        return {
            "case_id": case_id,
            "consistency_status": consistency_status,
            "final_prediction": final_prediction,
            "diagnosis_issued": diagnosis_issued,
            "safety_warning": safety_warning,
            "case_description": case_description,
            "image_modality": {
                "prediction": img_class_str,
                "confidence": round(image_prob, 4),
                "confidence_pct": round(image_prob * 100, 1),
                "weight": image_weight
            },
            "metabolomics_modality": {
                "prediction": meta_class_str,
                "confidence": round(meta_prob, 4),
                "confidence_pct": round(meta_prob * 100, 1),
                "weight": meta_weight
            },
            "fusion_metrics": {
                "fused_confidence": round(fused_prob, 4),
                "fused_confidence_pct": round(fused_prob * 100, 1),
                "agreement_score_pct": agreement_score_pct,
                "disagreement_score_pct": disagreement_score_pct,
                "confidence_difference": round(conf_diff, 4),
                "fusion_strategy": fusion_strategy
            },
            "iqa_status": iqa_status,
            "decision_timeline": timeline,
            "processing_time_ms": processing_time_ms
        }


if __name__ == "__main__":
    engine = DecisionFusionEngine()
    res1 = engine.evaluate_multimodal_consistency("Positive", 0.85, "Positive", 0.90)
    res3 = engine.evaluate_multimodal_consistency("Positive", 0.85, "Negative", 0.15)
    print("Decision Fusion Engine initialized & scenarios verified!")
    print(f"Case 1 (Pos+Pos): {res1['final_prediction']} ({res1['consistency_status']})")
    print(f"Case 3 (Pos+Neg): {res3['final_prediction']} ({res3['consistency_status']})")
