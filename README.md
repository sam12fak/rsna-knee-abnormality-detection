# RSNA Knee Abnormality Detection - Starter Pipeline

A high-performance deep learning solution for detecting 12 clinically significant knee abnormalities from multimodal MRI volumetric scans and radiology diagnostic reports.

---

## 🏗️ Architecture Overview

- **Input**: Tri-Planar Knee MRI scans (Sagittal, Coronal, Axial series) + Radiology Text Reports.
- **Vision Pipeline**: 2.5D slice encoders (`convnext_v2`, `eva02`) with **Gated Attention Multiple Instance Learning (MIL)** slice pooling.
- **Loss**: Asymmetric Loss (ASL) designed for extreme multi-label imbalance.
- **Evaluation**: Macro-Averaged AUC ROC over the 12 targets:
  - `ACL`, `MCL`, `Medial Meniscus`, `Lateral Meniscus`, `Medial OA`, `Lateral OA`, `PF OA`, `Effusion`, `Synovitis`, `Baker's`, `Contusion`, `Fracture`.

---

## 🚀 Quickstart

### 1. Installation
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install pydicom timm iterative-stratification scikit-learn opencv-python pandas numpy
```

### 2. Generate 5-Fold Stratified Split
```bash
python -m src.data.cv_split --train_csv /path/to/train.csv --output_csv train_folds.csv --n_splits 5
```

### 3. Train Model on Fold 0
```bash
python -m src.train \
    --folds_csv train_folds.csv \
    --data_dir /path/to/train_images \
    --fold 0 \
    --backbone "convnext_tiny.in12k_ft_in1k" \
    --pooling "gated_mil" \
    --batch_size 8 \
    --epochs 15 \
    --lr 2e-4
```

### 4. Generate `submission.csv` for Kaggle
```bash
python -m src.infer \
    --test_csv /path/to/test.csv \
    --test_data_dir /path/to/test_images \
    --checkpoints_dir ./checkpoints \
    --output_csv submission.csv
```
