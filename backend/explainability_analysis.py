import os
import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
import xgboost as xgb
import shap

os.makedirs("logs", exist_ok=True)
os.makedirs("results", exist_ok=True)

logging.basicConfig(
    filename="logs/explainability.log",
    filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Grad-CAM Implementation for ResNet-18
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor):
        self.model.eval()
        output = self.model(input_tensor)
        score = output.squeeze(-1)
        self.model.zero_grad()
        score.backward()

        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]

        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = np.maximum(cam, 0)
        if np.max(cam) > 0:
            cam = cam / np.max(cam)
        return cam

def run_explainability():
    logging.info("=========================================================")
    logging.info("STARTING POST-VALIDATION EXPLAINABILITY (XAI) PIPELINE")
    logging.info("=========================================================")

    # -------------------------------------------------------------
    # 1. CXR Grad-CAM Explainability (EXP-01)
    # -------------------------------------------------------------
    logging.info("1. Generating Grad-CAM visual heatmaps for CXR (ResNet-18 layer4)...")
    ckpt_path = "models/checkpoints/exp01_resnet18_best.pt"
    if os.path.exists(ckpt_path):
        model = models.resnet18(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_ftrs, 1)
        )
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        model.to(DEVICE)
        
        grad_cam = GradCAM(model, model.layer4)

        splits_path = "../datasets/processed/splits.csv"
        if not os.path.exists(splits_path):
            splits_path = "datasets/processed/splits.csv"
        df_splits = pd.read_csv(splits_path)
        test_samples = df_splits[df_splits['split'] == 'test'].head(4)

        img_dir = "../datasets/processed/cxr"
        if not os.path.exists(img_dir):
            img_dir = "datasets/processed/cxr"

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        for idx, (_, row) in enumerate(test_samples.iterrows()):
            cond_id = row['condition_id']
            label = row['dst_pheno_rifampicin']
            img_path = os.path.join(img_dir, f"{cond_id}.png")

            if os.path.exists(img_path):
                raw_img = Image.open(img_path).convert("RGB")
                img_tensor = transform(raw_img).unsqueeze(0).to(DEVICE)
                
                heatmap = grad_cam.generate_heatmap(img_tensor)

                # Resize heatmap to 224x224
                heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((224, 224), resample=Image.BILINEAR)
                heatmap_arr = np.array(heatmap_img) / 255.0

                axes[0, idx].imshow(raw_img)
                axes[0, idx].set_title(f"Original CXR\nID: {cond_id[:8]}.. (Ground Truth: {label})", fontsize=9)
                axes[0, idx].axis("off")

                axes[1, idx].imshow(raw_img)
                axes[1, idx].imshow(heatmap_arr, cmap='jet', alpha=0.45)
                axes[1, idx].set_title(f"Grad-CAM Attention\n(Layer4 Model Association)", fontsize=9)
                axes[1, idx].axis("off")

        fig.tight_layout()
        fig.savefig("results/gradcam_sample.png", dpi=300, bbox_inches='tight')
        plt.close()
        logging.info("  Saved Grad-CAM sample visual overlays to results/gradcam_sample.png")

    # -------------------------------------------------------------
    # 2. Genomic TreeSHAP Feature Importance (EXP-02A)
    # -------------------------------------------------------------
    logging.info("2. Computing TreeSHAP feature importances for Raw Genomics (EXP-02A)...")
    xgb_ckpt = "models/checkpoints/exp02a_xgboost_best.json"
    gen_path = "../datasets/processed/genomic_features.csv"
    if not os.path.exists(gen_path):
        gen_path = "datasets/processed/genomic_features.csv"

    if os.path.exists(xgb_ckpt) and os.path.exists(gen_path):
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(xgb_ckpt)

        df_gen = pd.read_csv(gen_path)
        drop_cols = ['condition_id', 'patient_id', 'split', 'dst_pheno_rifampicin']
        feature_cols = [c for c in df_gen.columns if c not in drop_cols]
        
        test_gen = df_gen[df_gen['split'] == 'test'][feature_cols]

        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(test_gen)

        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({
            'feature': feature_cols,
            'mean_abs_shap': mean_abs_shap
        }).sort_values(by='mean_abs_shap', ascending=False).reset_index(drop=True)

        shap_df.to_csv("results/genomic_shap_feature_importance.csv", index=False)

        plt.figure(figsize=(10, 8))
        top_shap = shap_df.head(15)
        sns.barplot(x='mean_abs_shap', y='feature', data=top_shap, palette='viridis')
        plt.title("EXP-02A Top 15 Genomic Feature Importances (TreeSHAP Mean |SHAP|)", fontsize=12, fontweight='bold')
        plt.xlabel("Mean Absolute SHAP Value (Impact on Rifampicin Resistance Prediction)")
        plt.ylabel("Genomic Feature / Mutation")
        plt.grid(True, alpha=0.3)
        plt.savefig("results/shap_summary.png", dpi=300, bbox_inches='tight')
        plt.close()
        logging.info("  Saved SHAP feature importance plot to results/shap_summary.png")

    # -------------------------------------------------------------
    # 3. Multimodal Modality Contribution (EXP-03A)
    # -------------------------------------------------------------
    logging.info("3. Quantifying Meta-Learner Modality Contribution Weights (EXP-03A)...")
    meta_path = "models/checkpoints/exp03a_late_fusion_meta.joblib"
    if os.path.exists(meta_path):
        meta_clf = joblib.load(meta_path)
        w_cxr = meta_clf.coef_[0][0]
        w_gen = meta_clf.coef_[0][1]
        b = meta_clf.intercept_[0]

        total_weight = abs(w_cxr) + abs(w_gen)
        cxr_share = (abs(w_cxr) / total_weight) * 100
        gen_share = (abs(w_gen) / total_weight) * 100

        logging.info(f"  Late Fusion Meta-Learner Weights:")
        logging.info(f"    - CXR Logit Weight  : {w_cxr:.4f} ({cxr_share:.1f}% relative magnitude)")
        logging.info(f"    - WGS Logit Weight  : {w_gen:.4f} ({gen_share:.1f}% relative magnitude)")
        logging.info(f"    - Model Intercept   : {b:.4f}")

        modality_df = pd.DataFrame({
            'modality': ['CXR Radiography (EXP-01)', 'Raw WGS Genomics (EXP-02A)'],
            'logit_weight': [w_cxr, w_gen],
            'relative_percentage': [cxr_share, gen_share]
        })
        modality_df.to_csv("results/multimodal_modality_weights.csv", index=False)

if __name__ == "__main__":
    run_explainability()
