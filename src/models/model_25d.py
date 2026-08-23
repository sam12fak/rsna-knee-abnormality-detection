import torch
import torch.nn as nn
from typing import Dict, Optional

try:
    import timm
except ImportError:
    timm = None

from .mil_pooling import GatedAttentionMIL, TransformerSlicePooling

class SimpleConvBackbone(nn.Module):
    """Native fallback 2D CNN encoder if timm is not installed."""
    def __init__(self, in_channels: int = 1, out_features: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, out_features, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(out_features),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        self.num_features = out_features
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)

class TriplanarKneeModel25D(nn.Module):
    """
    Tri-Planar 2.5D Multimodal Vision Architecture for Knee MRI Abnormality Detection.
    Processes Sagittal, Coronal, and Axial sequences concurrently with MIL slice aggregation.
    """
    def __init__(
        self,
        backbone_name: str = "convnext_tiny.in12k_ft_in1k",
        pretrained: bool = False,
        num_classes: int = 12,
        pooling_type: str = "gated_mil",
        dropout: float = 0.2,
        in_channels: int = 1
    ):
        super().__init__()
        
        if timm is not None:
            try:
                self.encoder = timm.create_model(
                    backbone_name,
                    pretrained=pretrained,
                    in_chans=in_channels,
                    num_classes=0
                )
                feature_dim = self.encoder.num_features
            except Exception:
                self.encoder = SimpleConvBackbone(in_channels=in_channels, out_features=256)
                feature_dim = self.encoder.num_features
        else:
            self.encoder = SimpleConvBackbone(in_channels=in_channels, out_features=256)
            feature_dim = self.encoder.num_features
        
        self.pooling_type = pooling_type
        
        # Slices aggregators for each plane
        if pooling_type == "gated_mil":
            self.pool_sag = GatedAttentionMIL(in_features=feature_dim)
            self.pool_cor = GatedAttentionMIL(in_features=feature_dim)
            self.pool_ax = GatedAttentionMIL(in_features=feature_dim)
        elif pooling_type == "transformer":
            self.pool_sag = TransformerSlicePooling(in_features=feature_dim)
            self.pool_cor = TransformerSlicePooling(in_features=feature_dim)
            self.pool_ax = TransformerSlicePooling(in_features=feature_dim)
        else:
            self.pool_sag = nn.Identity()
            self.pool_cor = nn.Identity()
            self.pool_ax = nn.Identity()
            
        # Combined classifier across the 3 planes
        fused_dim = feature_dim * 3
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(fused_dim),
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
    def _extract_plane_features(self, x: torch.Tensor, pool_layer: nn.Module) -> torch.Tensor:
        B, D, C, H, W = x.shape
        x_flat = x.view(B * D, C, H, W)
        feats = self.encoder(x_flat)
        feats = feats.view(B, D, -1)
        
        if self.pooling_type in ["gated_mil", "transformer"]:
            pooled = pool_layer(feats)
        else:
            pooled = torch.mean(feats, dim=1)
            
        return pooled

    def forward(self, sag: torch.Tensor, cor: torch.Tensor, ax: torch.Tensor) -> torch.Tensor:
        feat_sag = self._extract_plane_features(sag, self.pool_sag)
        feat_cor = self._extract_plane_features(cor, self.pool_cor)
        feat_ax = self._extract_plane_features(ax, self.pool_ax)
        
        fused = torch.cat([feat_sag, feat_cor, feat_ax], dim=1)
        logits = self.classifier(fused)
        return logits
