import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedAttentionMIL(nn.Module):
    """
    Gated Attention Multiple Instance Learning (Ilse et al.) pooling layer.
    Learns dynamic attention weights over variable-length sequence of slice features.
    """
    def __init__(self, in_features: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.attention_V = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh()
        )
        self.attention_U = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Sigmoid()
        )
        self.attention_weights = nn.Linear(hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, D_slices, in_features)
            
        Returns:
            Aggregated tensor of shape (B, in_features)
        """
        # A_V: (B, D, hidden), A_U: (B, D, hidden)
        A_V = self.attention_V(x)
        A_U = self.attention_U(x)
        
        # Gated combination: (B, D, hidden)
        A = A_V * A_U
        A = self.dropout(A)
        
        # Raw scores: (B, D, 1)
        scores = self.attention_weights(A)
        
        # Softmax over slice dimension (dim=1)
        weights = F.softmax(scores, dim=1) # (B, D, 1)
        
        # Weighted sum: (B, in_features)
        out = torch.sum(x * weights, dim=1)
        return out

class TransformerSlicePooling(nn.Module):
    """
    Transformer-based Slice Sequence Aggregator with learnable [CLS] token.
    """
    def __init__(self, in_features: int, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, in_features))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=in_features,
            nhead=num_heads,
            dim_feedforward=in_features * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, D_slices, in_features)
            
        Returns:
            CLS representation of shape (B, in_features)
        """
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1) # (B, D + 1, in_features)
        out = self.transformer(x)
        return out[:, 0, :] # Extract [CLS] token representation
