"""
TB Detection — Explainable AI (XAI) Suite Automated Verification
=================================================================
Tests XAI Engine, ViT Patch-Attention Rollout, Occlusion Sensitivity Heatmaps,
Colormaps, Feature Importance Rankings, and Determinism.

Usage:
    python backend/test_xai.py
"""

import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.xai_engine import XAIEngine
from inference_config import DATASET_DIR, MODEL_DIR, IMAGE_MODEL_PKL
import joblib


def test_xai_engine():
    print("=" * 60)
    print("   EXPLAINABLE AI (XAI) SUITE VERIFICATION")
    print("=" * 60)

    # 1. Create a synthetic test image
    img_array = np.random.RandomState(42).randint(0, 255, (224, 224, 3), dtype=np.uint8)
    test_img = Image.fromarray(img_array)

    # 2. Test ViT Patch Attention
    print("\n[1/5] Testing ViT Patch-Attention Rollout...")
    grid_attn, top_patches = XAIEngine.compute_patch_attention(test_img)
    assert grid_attn.shape == (14, 14), f"Expected (14, 14) grid shape, got {grid_attn.shape}"
    assert len(top_patches) == 10, f"Expected 10 top patches, got {len(top_patches)}"
    print(f"  [PASS] 14x14 Patch Grid Attention verified. Top patch attention: {top_patches[0]['relative_importance_pct']}%")

    # 3. Test Occlusion Sensitivity Heatmap
    print("\n[2/5] Testing Occlusion Sensitivity Heatmap...")
    model = None
    if os.path.exists(IMAGE_MODEL_PKL):
        model = joblib.load(IMAGE_MODEL_PKL)
    occ_grid = XAIEngine.compute_occlusion_sensitivity(test_img, model, grid_size=14)
    assert occ_grid.shape == (14, 14), f"Expected (14, 14) occlusion grid shape, got {occ_grid.shape}"
    print("  [PASS] Occlusion sensitivity map generated successfully.")

    # 4. Test Colormap Heatmap Rendering & Blending
    print("\n[3/5] Testing Medical Colormaps & Overlays...")
    for cmap in ["jet", "inferno", "viridis", "hot"]:
        orig_p, heat_p, over_p = XAIEngine.render_heatmap_and_overlay(test_img, occ_grid, colormap_name=cmap, alpha=0.5)
        assert orig_p.size == (224, 224), "Original image dimension mismatch"
        assert heat_p.size == (224, 224), "Heatmap dimension mismatch"
        assert over_p.size == (224, 224), "Overlay dimension mismatch"
        print(f"  [PASS] Colormap '{cmap}' rendered cleanly (224x224 px).")

    # 5. Test Feature Importance Rankings
    print("\n[4/5] Testing Ensemble Feature Importance Extraction...")
    vit_imp = XAIEngine.get_feature_importances(model, is_metabolomics=False)
    meta_imp = XAIEngine.get_feature_importances(None, is_metabolomics=True)

    assert len(vit_imp) == 42, f"Expected 42 ViT features, got {len(vit_imp)}"
    assert len(meta_imp) == 60, f"Expected 60 Metabolomics features, got {len(meta_imp)}"
    print(f"  [PASS] Top ViT Feature Driver: {vit_imp[0]['feature_name']} ({vit_imp[0]['importance_pct']}%)")
    print(f"  [PASS] Top Metabolomics Feature Driver: {meta_imp[0]['feature_name']} ({meta_imp[0]['importance_pct']}%)")

    # 6. Test Explanation Determinism (50 iterations)
    print("\n[5/5] Testing XAI Explanation Determinism (50 iterations)...")
    runs = []
    for _ in range(50):
        g, _ = XAIEngine.compute_patch_attention(test_img)
        runs.append(round(float(g.mean()), 8))

    is_deterministic = len(set(runs)) == 1
    print(f"  [{'PASS' if is_deterministic else 'FAIL'}] 50/50 identical patch attention means: {runs[0]:.8f}")

    print("=" * 60)
    if is_deterministic:
        print("  [SUCCESS] ALL EXPLAINABLE AI (XAI) TESTS PASSED SUCCESSFULLY")
    else:
        print("  [FAIL] XAI DETERMINISM TEST FAILED")
    print("=" * 60)

    return is_deterministic


if __name__ == "__main__":
    success = test_xai_engine()
    sys.exit(0 if success else 1)
