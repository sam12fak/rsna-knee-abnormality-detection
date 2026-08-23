import os
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from src.data.dataset_25d import KneeMRIDataset, TARGET_COLUMNS
from src.models.model_25d import TriplanarKneeModel25D
from src.losses.asymmetric_loss import AsymmetricLoss
from src.utils.metrics import compute_competition_metrics

def train_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    
    for step, batch in enumerate(loader):
        sag = batch["sagittal"].to(device)
        cor = batch["coronal"].to(device)
        ax = batch["axial"].to(device)
        targets = batch["targets"].to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            logits = model(sag, cor, ax)
            loss = criterion(logits, targets)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        
    return total_loss / len(loader)

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    for batch in loader:
        sag = batch["sagittal"].to(device)
        cor = batch["coronal"].to(device)
        ax = batch["axial"].to(device)
        targets = batch["targets"].to(device)
        
        with autocast():
            logits = model(sag, cor, ax)
            loss = criterion(logits, targets)
            
        total_loss += loss.item()
        probs = torch.sigmoid(logits).cpu().numpy()
        all_preds.append(probs)
        all_targets.append(targets.cpu().numpy())
        
    y_pred = np.vstack(all_preds)
    y_true = np.vstack(all_targets)
    
    metrics = compute_competition_metrics(y_true, y_pred)
    val_loss = total_loss / len(loader)
    
    return val_loss, metrics["macro_auc"], metrics["class_aucs"], y_pred

def main():
    parser = argparse.ArgumentParser(description="Train RSNA Knee Abnormality Detection Model")
    parser.add_argument("--folds_csv", type=str, required=True, help="Path to train_folds.csv")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to DICOM study directory")
    parser.add_argument("--preprocessed_dir", type=str, default=None, help="Path to pre-extracted .npz directory")
    parser.add_argument("--output_dir", type=str, default="./checkpoints", help="Directory to save model weights")
    parser.add_argument("--fold", type=int, default=0, help="Fold to train on")
    parser.add_argument("--backbone", type=str, default="convnext_tiny.in12k_ft_in1k", help="timm backbone")
    parser.add_argument("--pooling", type=str, default="gated_mil", choices=["gated_mil", "transformer", "mean"])
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="Weight decay")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    df = pd.read_csv(args.folds_csv)
    train_df = df[df["fold"] != args.fold].reset_index(drop=True)
    val_df = df[df["fold"] == args.fold].reset_index(drop=True)
    
    print(f"Training on Fold {args.fold}: Train Studies={len(train_df)}, Val Studies={len(val_df)}")
    
    train_ds = KneeMRIDataset(train_df, args.data_dir, is_train=True, preprocessed_dir=args.preprocessed_dir)
    val_ds = KneeMRIDataset(val_df, args.data_dir, is_train=False, preprocessed_dir=args.preprocessed_dir)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    
    model = TriplanarKneeModel25D(
        backbone_name=args.backbone,
        pretrained=True,
        num_classes=len(TARGET_COLUMNS),
        pooling_type=args.pooling
    ).to(device)
    
    criterion = AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler()
    
    best_auc = 0.0
    best_weights_path = os.path.join(args.output_dir, f"best_model_fold_{args.fold}.pt")
    
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, macro_auc, class_aucs, _ = validate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        
        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:.1f}s) - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Macro-AUC: {macro_auc:.4f}")
        
        if macro_auc > best_auc:
            best_auc = macro_auc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "macro_auc": macro_auc,
                "class_aucs": class_aucs,
                "backbone": args.backbone,
                "pooling": args.pooling
            }, best_weights_path)
            print(f"  -> Model saved with new best Macro-AUC: {best_auc:.4f}")
            
    print(f"\nFold {args.fold} Training Complete! Best Macro-AUC: {best_auc:.4f}")

if __name__ == "__main__":
    main()
