import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import roc_auc_score

# Ensure root dir is in path
sys.path.insert(0, os.path.abspath("."))

from src.models.model_25d import TriplanarKneeModel25D
from src.losses.asymmetric_loss import AsymmetricLoss
from src.utils.metrics import compute_competition_metrics

TARGET_COLUMNS = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture"
]

class MockKneeDataset(Dataset):
    """Generates synthetic tri-planar MRI volumes for testing the pipeline end-to-end."""
    def __init__(self, num_samples: int = 16, target_depth: int = 12, img_size: int = 128, is_train: bool = True):
        self.num_samples = num_samples
        self.target_depth = target_depth
        self.img_size = img_size
        self.is_train = is_train
        
        np.random.seed(42)
        self.uids = [f"mock_study_{i:04d}" for i in range(num_samples)]
        # Generate binary multi-labels with realistic sparsity
        self.targets = (np.random.rand(num_samples, len(TARGET_COLUMNS)) > 0.7).astype(np.float32)
        
    def __len__(self):
        return self.num_samples
        
    def __getitem__(self, idx):
        # Simulated volumes (D, 1, H, W)
        sag = torch.randn(self.target_depth, 1, self.img_size, self.img_size)
        cor = torch.randn(self.target_depth, 1, self.img_size, self.img_size)
        ax  = torch.randn(self.target_depth, 1, self.img_size, self.img_size)
        
        item = {
            "StudyInstanceUID": self.uids[idx],
            "sagittal": sag,
            "coronal": cor,
            "axial": ax
        }
        if self.is_train:
            item["targets"] = torch.tensor(self.targets[idx])
        return item

def test_pipeline():
    print("=" * 60)
    print("[*] Testing RSNA Knee Abnormality Detection Pipeline")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Compute Device: {device}")
    
    # 1. Dataset & DataLoader
    print("\n[1/5] Initializing Synthetic Data Loaders...")
    train_ds = MockKneeDataset(num_samples=16, target_depth=8, img_size=128, is_train=True)
    val_ds = MockKneeDataset(num_samples=8, target_depth=8, img_size=128, is_train=True)
    test_ds = MockKneeDataset(num_samples=4, target_depth=8, img_size=128, is_train=False)
    
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)
    print(f"      Train Samples: {len(train_ds)}, Val Samples: {len(val_ds)}, Test Samples: {len(test_ds)}")
    
    # 2. Model Instantiation
    print("\n[2/5] Building Tri-Planar 2.5D Model with Gated MIL Pooling...")
    backbone = "resnet18"
    model = TriplanarKneeModel25D(
        backbone_name=backbone,
        pretrained=False,
        num_classes=len(TARGET_COLUMNS),
        pooling_type="gated_mil"
    ).to(device)
    print(f"      Model Backbone: {backbone} | Total Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 3. Loss & Optimizer
    print("\n[3/5] Setting up Asymmetric Loss (ASL) & Optimizer...")
    criterion = AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scaler = GradScaler(enabled=(device.type == "cuda"))
    
    # 4. Training & Validation Epoch
    print("\n[4/5] Running Training Epoch...")
    model.train()
    total_loss = 0.0
    for step, batch in enumerate(train_loader):
        sag = batch["sagittal"].to(device)
        cor = batch["coronal"].to(device)
        ax = batch["axial"].to(device)
        targets = batch["targets"].to(device)
        
        optimizer.zero_grad()
        with autocast(enabled=(device.type == "cuda")):
            logits = model(sag, cor, ax)
            loss = criterion(logits, targets)
            
        if device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
            
        total_loss += loss.item()
        print(f"      Step [{step+1}/{len(train_loader)}] Loss: {loss.item():.4f}")
        
    # Validation Evaluation
    print("\n[5/5] Running Validation & Metric Computation...")
    model.eval()
    val_preds, val_targets = [], []
    with torch.no_grad():
        for batch in val_loader:
            sag = batch["sagittal"].to(device)
            cor = batch["coronal"].to(device)
            ax = batch["axial"].to(device)
            logits = model(sag, cor, ax)
            probs = torch.sigmoid(logits).cpu().numpy()
            val_preds.append(probs)
            val_targets.append(batch["targets"].numpy())
            
    y_pred = np.vstack(val_preds)
    y_true = np.vstack(val_targets)
    metrics = compute_competition_metrics(y_true, y_pred)
    print(f"      Val Macro-AUC: {metrics['macro_auc']:.4f}")
    
    # Test Inference & Submission CSV Generation
    print("\n[6/6] Generating sample submission.csv...")
    test_uids = []
    test_preds = []
    with torch.no_grad():
        for batch in test_loader:
            sag = batch["sagittal"].to(device)
            cor = batch["coronal"].to(device)
            ax = batch["axial"].to(device)
            logits = model(sag, cor, ax)
            test_preds.append(torch.sigmoid(logits).cpu().numpy())
            test_uids.extend(batch["StudyInstanceUID"])
            
    sub_df = pd.DataFrame(np.vstack(test_preds), columns=TARGET_COLUMNS)
    sub_df.insert(0, "StudyInstanceUID", test_uids)
    os.makedirs("submission", exist_ok=True)
    sub_df.to_csv("submission/test_submission.csv", index=False)
    print("      Successfully written to submission/test_submission.csv!")
    print(sub_df.head())
    
    print("\n" + "=" * 60)
    print("[+] All pipeline tests passed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    test_pipeline()
