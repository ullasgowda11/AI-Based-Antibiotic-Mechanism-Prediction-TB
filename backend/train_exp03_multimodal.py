import os
import sys
import random
import logging
import joblib
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score

os.makedirs("logs", exist_ok=True)
os.makedirs("models/checkpoints", exist_ok=True)
os.makedirs("../datasets/processed/model_predictions", exist_ok=True)

logging.basicConfig(
    filename="logs/exp03_multimodal_training.log",
    filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

SEED = 42
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))

# -------------------------------------------------------------------
# EXP-03A: PRIMARY Multimodal Late Probability Fusion (Model C1)
# -------------------------------------------------------------------
def train_exp03a():
    logging.info("--- Starting EXP-03A: PRIMARY Multimodal Late Probability Fusion (Model C1) ---")

    cxr_pred_path = "../datasets/processed/model_predictions/exp01_cxr_preds.csv"
    if not os.path.exists(cxr_pred_path):
        cxr_pred_path = "datasets/processed/model_predictions/exp01_cxr_preds.csv"

    gen_pred_path = "../datasets/processed/model_predictions/exp02a_genomics_preds.csv"
    if not os.path.exists(gen_pred_path):
        gen_pred_path = "datasets/processed/model_predictions/exp02a_genomics_preds.csv"

    df_cxr = pd.read_csv(cxr_pred_path)
    df_gen = pd.read_csv(gen_pred_path)

    merged_df = pd.merge(df_cxr, df_gen[['condition_id', 'genomics_prob']], on='condition_id')

    # Convert probabilities to logits for linear meta-learner
    merged_df['cxr_logit_val'] = logit(merged_df['cxr_prob'])
    merged_df['gen_logit_val'] = logit(merged_df['genomics_prob'])

    train_df = merged_df[merged_df['split'] == 'train'].reset_index(drop=True)
    val_df = merged_df[merged_df['split'] == 'validation'].reset_index(drop=True)
    test_df = merged_df[merged_df['split'] == 'test'].reset_index(drop=True)

    X_train_meta = train_df[['cxr_logit_val', 'gen_logit_val']].values
    y_train_meta = train_df['target'].values

    X_val_meta = val_df[['cxr_logit_val', 'gen_logit_val']].values
    y_val_meta = val_df['target'].values

    X_test_meta = test_df[['cxr_logit_val', 'gen_logit_val']].values
    y_test_meta = test_df['target'].values

    # Tune C parameter on Validation set
    best_val_auc = 0.0
    best_meta_model = None
    best_c = 1.0

    for c in [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]:
        clf = LogisticRegression(C=c, random_state=SEED, max_iter=1000)
        clf.fit(X_train_meta, y_train_meta)
        val_probs = clf.predict_proba(X_val_meta)[:, 1]
        val_auc = roc_auc_score(y_val_meta, val_probs)
        logging.info(f"EXP-03A Meta-Learner C={c} -> Val ROC-AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_meta_model = clf
            best_c = c

    logging.info(f"EXP-03A Best C: {best_c} | Best Val ROC-AUC: {best_val_auc:.4f}")
    logging.info(f"Meta-Learner Weights -> CXR Logit Weight: {best_meta_model.coef_[0][0]:.4f} | Genomic Logit Weight: {best_meta_model.coef_[0][1]:.4f} | Intercept: {best_meta_model.intercept_[0]:.4f}")

    # Save Meta-Learner Model
    joblib.dump(best_meta_model, "models/checkpoints/exp03a_late_fusion_meta.joblib")

    # Generate Predictions
    tr_probs = best_meta_model.predict_proba(X_train_meta)[:, 1]
    va_probs = best_meta_model.predict_proba(X_val_meta)[:, 1]
    te_probs = best_meta_model.predict_proba(X_test_meta)[:, 1]

    train_out = pd.DataFrame({'condition_id': train_df['condition_id'], 'patient_id': train_df['patient_id'], 'split': 'train', 'target': y_train_meta, 'multimodal_late_prob': tr_probs})
    val_out = pd.DataFrame({'condition_id': val_df['condition_id'], 'patient_id': val_df['patient_id'], 'split': 'validation', 'target': y_val_meta, 'multimodal_late_prob': va_probs})
    test_out = pd.DataFrame({'condition_id': test_df['condition_id'], 'patient_id': test_df['patient_id'], 'split': 'test', 'target': y_test_meta, 'multimodal_late_prob': te_probs})

    all_late_out = pd.concat([train_out, val_out, test_out], ignore_index=True)
    
    out_path = "../datasets/processed/model_predictions/exp03a_late_fusion_preds.csv"
    if not os.path.exists("../datasets/processed"):
        out_path = "datasets/processed/model_predictions/exp03a_late_fusion_preds.csv"
    all_late_out.to_csv(out_path, index=False)

    test_auc_3a = roc_auc_score(y_test_meta, te_probs)
    logging.info(f"EXP-03A Final Test ROC-AUC: {test_auc_3a:.4f}")


# -------------------------------------------------------------------
# EXP-03B: Secondary Early Feature Fusion (Model C2)
# -------------------------------------------------------------------
class MultimodalDataset(Dataset):
    def __init__(self, df, img_dir, gen_features, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.gen_features = gen_features
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        cond_id = row['condition_id']
        label = 1.0 if row['dst_pheno_rifampicin'] == 'R' else 0.0
        
        img_path = os.path.join(self.img_dir, f"{cond_id}.png")
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        gen_vec = self.gen_features[idx]
        return image, torch.tensor(gen_vec, dtype=torch.float32), torch.tensor(label, dtype=torch.float32), cond_id

class EarlyFusionModel(nn.Module):
    def __init__(self, num_gen_features):
        super(EarlyFusionModel, self).__init__()
        # Backbone
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.resnet_backbone = nn.Sequential(*list(resnet.children())[:-1]) # Outputs (B, 512, 1, 1)

        # Genomic Branch
        self.gen_proj = nn.Sequential(
            nn.Linear(num_gen_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )

        # Joint Fusion Head
        self.fusion_head = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(512 + 64, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, img, gen):
        img_emb = self.resnet_backbone(img)
        img_emb = torch.flatten(img_emb, 1) # (B, 512)

        gen_emb = self.gen_proj(gen) # (B, 64)

        fused = torch.cat([img_emb, gen_emb], dim=1) # (B, 576)
        out = self.fusion_head(fused).squeeze(-1)
        return out

def train_exp03b():
    logging.info("--- Starting EXP-03B: Secondary Early Feature Fusion (Model C2) ---")

    gen_path = "../datasets/processed/genomic_features.csv"
    if not os.path.exists(gen_path):
        gen_path = "datasets/processed/genomic_features.csv"
    df_gen = pd.read_csv(gen_path)

    img_dir = "../datasets/processed/cxr"
    if not os.path.exists(img_dir):
        img_dir = "datasets/processed/cxr"

    drop_cols = ['condition_id', 'patient_id', 'split', 'dst_pheno_rifampicin']
    feature_cols = [c for c in df_gen.columns if c not in drop_cols]

    train_df = df_gen[df_gen['split'] == 'train'].reset_index(drop=True)
    val_df = df_gen[df_gen['split'] == 'validation'].reset_index(drop=True)
    test_df = df_gen[df_gen['split'] == 'test'].reset_index(drop=True)

    # Scaling fit strictly on Train
    num_cols = ['age_of_onset', 'n_genomic_specimens', 'n_sequencing_runs']
    num_cols = [c for c in num_cols if c in feature_cols]

    scaler = StandardScaler()
    
    X_train_gen = train_df[feature_cols].copy()
    X_val_gen = val_df[feature_cols].copy()
    X_test_gen = test_df[feature_cols].copy()

    if num_cols:
        X_train_gen[num_cols] = scaler.fit_transform(X_train_gen[num_cols])
        X_val_gen[num_cols] = scaler.transform(X_val_gen[num_cols])
        X_test_gen[num_cols] = scaler.transform(X_test_gen[num_cols])

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_ds = MultimodalDataset(train_df, img_dir, X_train_gen.values, transform=train_transform)
    val_ds = MultimodalDataset(val_df, img_dir, X_val_gen.values, transform=eval_transform)
    test_ds = MultimodalDataset(test_df, img_dir, X_test_gen.values, transform=eval_transform)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    model = EarlyFusionModel(len(feature_cols)).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW([
        {'params': model.resnet_backbone.parameters(), 'lr': 1e-5},
        {'params': model.gen_proj.parameters(), 'lr': 1e-3},
        {'params': model.fusion_head.parameters(), 'lr': 1e-3}
    ], weight_decay=1e-4)

    best_val_auc = 0.0
    best_model_path = "models/checkpoints/exp03b_early_fusion_best.pt"
    patience = 8
    epochs_no_improve = 0

    num_epochs = 30
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, gens, labels, _ in train_loader:
            imgs, gens, labels = imgs.to(DEVICE), gens.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(imgs, gens)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)

        train_loss = running_loss / len(train_ds)

        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for imgs, gens, labels, _ in val_loader:
                imgs, gens, labels = imgs.to(DEVICE), gens.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs, gens)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * len(labels)
                val_preds.extend(torch.sigmoid(outputs).cpu().numpy())
                val_targets.extend(labels.cpu().numpy())

        val_loss /= len(val_ds)
        val_auc = roc_auc_score(val_targets, val_preds)
        logging.info(f"EXP-03B Epoch {epoch:02d}/{num_epochs} - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), best_model_path)
            epochs_no_improve = 0
            logging.info(f"  --> Saved new best checkpoint with Val AUC: {best_val_auc:.4f}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logging.info(f"Early stopping triggered at epoch {epoch}")
                break

    # Save Predictions
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    def get_early_predictions(loader):
        preds, targets, conds = [], [], []
        with torch.no_grad():
            for imgs, gens, labels, cond_ids in loader:
                imgs, gens = imgs.to(DEVICE), gens.to(DEVICE)
                outputs = model(imgs, gens)
                preds.extend(torch.sigmoid(outputs).cpu().numpy())
                targets.extend(labels.numpy())
                conds.extend(cond_ids)
        return pd.DataFrame({'condition_id': conds, 'target': targets, 'early_fusion_prob': preds})

    train_p = get_early_predictions(train_loader)
    val_p = get_early_predictions(val_loader)
    test_p = get_early_predictions(test_loader)

    train_p['split'] = 'train'
    val_p['split'] = 'validation'
    test_p['split'] = 'test'

    all_early_p = pd.concat([train_p, val_p, test_p], ignore_index=True)
    
    out_path = "../datasets/processed/model_predictions/exp03b_early_fusion_preds.csv"
    if not os.path.exists("../datasets/processed"):
        out_path = "datasets/processed/model_predictions/exp03b_early_fusion_preds.csv"
    all_early_p.to_csv(out_path, index=False)

    test_auc_3b = roc_auc_score(test_p['target'], test_p['early_fusion_prob'])
    logging.info(f"EXP-03B Final Test ROC-AUC: {test_auc_3b:.4f}")

if __name__ == "__main__":
    train_exp03a()
    train_exp03b()
