from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class CTCGlossRecognizer(nn.Module):
    """Frame-level encoder + BiLSTM + CTC head for weak gloss-sequence modeling."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.3,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()

        if backbone != "resnet18":
            raise ValueError("Only resnet18 backbone is supported in this baseline")

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        cnn = models.resnet18(weights=weights)
        feat_dim = cnn.fc.in_features
        cnn.fc = nn.Identity()
        self.cnn = cnn

        if freeze_backbone:
            for p in self.cnn.parameters():
                p.requires_grad = False

        self.temporal = nn.LSTM(
            input_size=feat_dim,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, H, W]
        b, t, c, h, w = x.shape
        feats = self.cnn(x.view(b * t, c, h, w)).view(b, t, -1)
        out, _ = self.temporal(feats)
        out = self.dropout(out)
        logits = self.classifier(out)
        # return [T, B, V] for torch.nn.CTCLoss
        return logits.transpose(0, 1)
