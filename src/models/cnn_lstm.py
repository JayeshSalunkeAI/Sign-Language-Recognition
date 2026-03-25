from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class CNNLSTMClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hidden_size: int = 256,
        lstm_layers: int = 1,
        dropout: float = 0.3,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        if backbone != "resnet18":
            raise ValueError("Only resnet18 backbone is supported in this baseline")

        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
        else:
            weights = None

        cnn = models.resnet18(weights=weights)
        feature_dim = cnn.fc.in_features
        cnn.fc = nn.Identity()
        self.cnn = cnn

        if freeze_backbone:
            for p in self.cnn.parameters():
                p.requires_grad = False

        self.temporal = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, T, C, H, W]
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        feats = self.cnn(x)
        feats = feats.view(b, t, -1)

        lstm_out, _ = self.temporal(feats)
        pooled = torch.mean(lstm_out, dim=1)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits
