from __future__ import annotations

import torch.nn as nn

from src.models.cnn_lstm import CNNLSTMClassifier
from src.models.temporal_transformer import TemporalTransformerClassifier


def build_sequence_model(
    model_type: str,
    num_classes: int,
    hidden_size: int,
    lstm_layers: int,
    dropout: float,
    backbone: str,
    pretrained: bool,
    freeze_backbone: bool,
    transformer_layers: int = 2,
    transformer_heads: int = 4,
) -> nn.Module:
    mt = model_type.strip().lower()

    if mt == "cnn-lstm":
        return CNNLSTMClassifier(
            num_classes=num_classes,
            hidden_size=hidden_size,
            lstm_layers=lstm_layers,
            dropout=dropout,
            backbone=backbone,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )

    if mt in {"temporal-transformer", "timesformer-lite"}:
        return TemporalTransformerClassifier(
            num_classes=num_classes,
            hidden_size=hidden_size,
            num_layers=transformer_layers,
            num_heads=transformer_heads,
            dropout=dropout,
            backbone=backbone,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )

    raise ValueError(f"Unsupported model_type: {model_type}")
