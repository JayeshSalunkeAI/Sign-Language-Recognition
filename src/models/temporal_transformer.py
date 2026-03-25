from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class TemporalTransformerClassifier(nn.Module):
    """TimeSformer-style temporal self-attention over frame-level CNN embeddings."""

    def __init__(
        self,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        if backbone != "resnet18":
            raise ValueError("Only resnet18 backbone is supported in this baseline")

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        cnn = models.resnet18(weights=weights)
        feature_dim = cnn.fc.in_features
        cnn.fc = nn.Identity()
        self.cnn = cnn

        if freeze_backbone:
            for p in self.cnn.parameters():
                p.requires_grad = False

        self.proj = nn.Linear(feature_dim, hidden_size)
        self.norm_in = nn.LayerNorm(hidden_size)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, T, C, H, W]
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        feats = self.cnn(x).view(b, t, -1)

        seq = self.norm_in(self.proj(feats))
        seq = self.temporal_encoder(seq)

        pooled = torch.mean(seq, dim=1)
        pooled = self.dropout(pooled)
        return self.classifier(pooled)
