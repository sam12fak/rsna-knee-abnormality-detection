import os
import glob
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast

from src.data.dataset_25d import KneeMRIDataset, TARGET_COLUMNS
from src.models.model_25d import TriplanarKneeModel25D

def run_inference(
    test_csv_path: str,
    test_data_dir: str,
    checkpoint_paths: list,
    output_csv_path: str = "submission.csv",
    batch_size: int = 8,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    print(f"Loading test study list from {test_csv_path}...")
    test_df = pd.read_csv(test_csv_path)
    print(f"Total test studies: {len(test_df)}")
    
    test_ds = KneeMRIDataset(
        test_df,
        test_data_dir,
        is_train=False,
        target_depth=24
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    models = []
    for ckpt_path in checkpoint_paths:
        print(f"Loading weights from {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=device)
        backbone = ckpt.get("backbone", "convnext_tiny.in12k_ft_in1k")
        pooling = ckpt.get("pooling", "gated_mil")
        
        model = TriplanarKneeModel25D(
            backbone_name=backbone,
            pretrained=False,
            num_classes=len(TARGET_COLUMNS),
            pooling_type=pooling
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        models.append(model)
        
    all_study_uids = []
    ensemble_preds = np.zeros((len(test_df), len(TARGET_COLUMNS)), dtype=np.float32)
    
    with torch.no_grad():
        for model in models:
            model_preds = []
            study_uids = []
            for batch in test_loader:
                sag = batch["sagittal"].to(device)
                cor = batch["coronal"].to(device)
                ax = batch["axial"].to(device)
                
                if len(all_study_uids) < len(test_df):
                    study_uids.extend(batch["StudyInstanceUID"])
                    
                with autocast():
                    logits = model(sag, cor, ax)
                    probs = torch.sigmoid(logits).cpu().numpy()
                    
                model_preds.append(probs)
                
            model_all_preds = np.vstack(model_preds)
            ensemble_preds += (model_all_preds / len(models))
            
            if not all_study_uids:
                all_study_uids = study_uids
                
    submission_df = pd.DataFrame(ensemble_preds, columns=TARGET_COLUMNS)
    submission_df.insert(0, "StudyInstanceUID", all_study_uids)
    
    submission_df.to_csv(output_csv_path, index=False)
    print(f"Successfully generated {output_csv_path} with shape {submission_df.shape}!")
    print(submission_df.head())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kaggle RSNA Knee Submission Generator")
    parser.add_argument("--test_csv", type=str, default="test.csv")
    parser.add_argument("--test_data_dir", type=str, default="test_images")
    parser.add_argument("--checkpoints_dir", type=str, default="./checkpoints")
    parser.add_argument("--output_csv", type=str, default="submission.csv")
    args = parser.parse_args()
    
    ckpts = glob.glob(os.path.join(args.checkpoints_dir, "*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No .pt checkpoints found in {args.checkpoints_dir}")
        
    run_inference(args.test_csv, args.test_data_dir, ckpts, args.output_csv)
