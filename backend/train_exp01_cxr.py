import os
import sys
import random
import logging
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

# Set up logging
os.makedirs("logs", exist_ok=True)
os.makedirs("models/checkpoints", exist_ok=True)
os.makedirs("../datasets/processed/model_predictions", exist_ok=True)

logging.basicConfig(
    filename="logs/exp01_cxr_training.log",
    filemode="w",
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

# Reproducibility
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
logging.info(f"Using device: {DEVICE}")

# CXR Dataset Class
class CXRDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        cond_id = row['condition_id']
        label = 1.0 if row['dst_pheno_rifampicin'] == 'R' else 0.0
        img_path = os.path.join(self.img_dir, f"{cond_id}.png")

        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Image not found: {img_path}")

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32), cond_id

# Augmentations & Transforms
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def train_exp01():
    logging.info("--- Starting EXP-01: Model A (CXR Only ResNet-18) ---")
    
    # Load metadata splits
    splits_path = "../datasets/processed/splits.csv"
    if not os.path.exists(splits_path):
        splits_path = "datasets/processed/splits.csv"
    
    df_splits = pd.read_csv(splits_path)
    img_dir = "../datasets/processed/cxr"
    if not os.path.exists(img_dir):
        img_dir = "datasets/processed/cxr"

    train_df = df_splits[df_splits['split'] == 'train']
    val_df = df_splits[df_splits['split'] == 'validation']
    test_df = df_splits[df_splits['split'] == 'test']

    logging.info(f"Train samples: {len(train_df)} | Val samples: {len(val_df)} | Test samples: {len(test_df)}")

    train_ds = CXRDataset(train_df, img_dir, transform=train_transform)
    val_ds = CXRDataset(val_df, img_dir, transform=eval_transform)
    test_ds = CXRDataset(test_df, img_dir, transform=eval_transform)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    # Initialize ResNet-18 Model
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_ftrs, 1)
    )
    model = model.to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)

    best_val_auc = 0.0
    best_model_path = "models/checkpoints/exp01_resnet18_best.pt"
    patience = 10
    epochs_no_improve = 0

    num_epochs = 35
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels, _ in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images).squeeze(-1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)

        train_loss = running_loss / len(train_ds)

        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for images, labels, _ in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                outputs = model(images).squeeze(-1)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * len(labels)

                probs = torch.sigmoid(outputs).cpu().numpy()
                val_preds.extend(probs)
                val_targets.extend(labels.cpu().numpy())

        val_loss /= len(val_ds)
        val_auc = roc_auc_score(val_targets, val_preds)
        val_acc = accuracy_score(val_targets, (np.array(val_preds) >= 0.5).astype(int))

        scheduler.step(val_auc)

        logging.info(f"Epoch {epoch:02d}/{num_epochs} - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f} | Val Acc: {val_acc:.4f}")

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

    # Load best model for prediction extraction
    logging.info("Loading best model for generating predictions...")
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    def get_predictions(loader, df):
        preds = []
        logits_list = []
        cond_ids_list = []
        targets_list = []
        with torch.no_grad():
            for images, labels, cond_ids in loader:
                images = images.to(DEVICE)
                outputs = model(images).squeeze(-1)
                probs = torch.sigmoid(outputs).cpu().numpy()
                logits = outputs.cpu().numpy()
                
                preds.extend(probs)
                logits_list.extend(logits)
                cond_ids_list.extend(cond_ids)
                targets_list.extend(labels.numpy())

        pred_df = pd.DataFrame({
            'condition_id': cond_ids_list,
            'target': targets_list,
            'cxr_prob': preds,
            'cxr_logit': logits_list
        })
        return pred_df

    train_preds_df = get_predictions(train_loader, train_df)
    val_preds_df = get_predictions(val_loader, val_df)
    test_preds_df = get_predictions(test_loader, test_df)

    all_preds_df = pd.concat([train_preds_df, val_preds_df, test_preds_df], ignore_index=True)
    all_preds_df = pd.merge(df_splits[['condition_id', 'patient_id', 'split', 'dst_pheno_rifampicin']], all_preds_df, on='condition_id')
    
    out_preds_path = "../datasets/processed/model_predictions/exp01_cxr_preds.csv"
    if not os.path.exists("../datasets/processed"):
        out_preds_path = "datasets/processed/model_predictions/exp01_cxr_preds.csv"
    all_preds_df.to_csv(out_preds_path, index=False)
    logging.info(f"EXP-01 predictions saved to {out_preds_path}")

    # Report Test AUC
    test_auc = roc_auc_score(test_preds_df['target'], test_preds_df['cxr_prob'])
    logging.info(f"EXP-01 Final Test ROC-AUC: {test_auc:.4f}")

if __name__ == "__main__":
    train_exp01()
