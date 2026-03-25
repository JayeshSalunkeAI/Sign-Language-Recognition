from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Deque, Optional

import cv2
import numpy as np
import torch

from src.models.factory import build_sequence_model


@dataclass
class DeepPrediction:
    label: str
    confidence: float


class DeepSequencePredictor:
    def __init__(self, checkpoint_path: Path) -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.input_dtype = torch.float32

        if checkpoint_path.suffix.lower() == ".ts":
            meta_path = checkpoint_path.with_suffix(".meta.json")
            if not meta_path.exists():
                raise FileNotFoundError(
                    f"Quantized model metadata not found: {meta_path}. "
                    "Create it with quantize_model.py."
                )

            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

            self.idx_to_class = {int(k): v for k, v in meta["idx_to_class"].items()}
            self.seq_len = int(meta["seq_len"])
            self.image_size = int(meta["image_size"])
            if str(meta.get("optimization_mode", "")).lower() == "fp16":
                self.input_dtype = torch.float16

            self.model = torch.jit.load(str(checkpoint_path), map_location=self.device)
            self.model.eval()
        else:
            ckpt = torch.load(checkpoint_path, map_location=self.device)

            self.idx_to_class = {int(k): v for k, v in ckpt["idx_to_class"].items()}
            self.seq_len = int(ckpt["seq_len"])
            self.image_size = int(ckpt["image_size"])
            model_type = str(ckpt.get("model_type", "cnn-lstm"))

            self.model = build_sequence_model(
                model_type=model_type,
                num_classes=len(self.idx_to_class),
                hidden_size=int(ckpt.get("hidden_size", 256)),
                lstm_layers=int(ckpt.get("lstm_layers", 1)),
                dropout=float(ckpt.get("dropout", 0.3)),
                backbone=str(ckpt.get("backbone", "resnet18")),
                pretrained=False,
                freeze_backbone=False,
                transformer_layers=int(ckpt.get("transformer_layers", 2)),
                transformer_heads=int(ckpt.get("transformer_heads", 4)),
            ).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()

        self.buffer: Deque[torch.Tensor] = deque(maxlen=self.seq_len)

    def _preprocess(self, frame_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr)

    def push_and_predict(self, frame_bgr: np.ndarray) -> Optional[DeepPrediction]:
        self.buffer.append(self._preprocess(frame_bgr))
        if len(self.buffer) < self.seq_len:
            return None

        clip = torch.stack(list(self.buffer), dim=0).unsqueeze(0).to(self.device)
        if self.input_dtype == torch.float16:
            clip = clip.half()

        with torch.no_grad():
            logits = self.model(clip)
            probs = torch.softmax(logits, dim=1)[0]

        idx = int(torch.argmax(probs).item())
        conf = float(probs[idx].item())
        label = self.idx_to_class[idx]
        return DeepPrediction(label=label, confidence=conf)

    def clear(self) -> None:
        self.buffer.clear()
