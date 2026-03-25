from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.models.factory import build_sequence_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export compact TorchScript model for CPU presentation")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output-model", type=Path, default=Path("artifacts/deep/deep_model_fp16.ts"))
    p.add_argument("--output-meta", type=Path, default=Path("artifacts/deep/deep_model_fp16.meta.json"))
    p.add_argument(
        "--mode",
        choices=["fp16", "fp32-optimized"],
        default="fp16",
        help="fp16 reduces model size; fp32-optimized keeps full precision.",
    )
    p.add_argument(
        "--optimize",
        action="store_true",
        help="Apply torch.jit.optimize_for_inference before saving.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = build_sequence_model(
        model_type=str(ckpt.get("model_type", "cnn-lstm")),
        num_classes=len(ckpt["idx_to_class"]),
        hidden_size=int(ckpt.get("hidden_size", 256)),
        lstm_layers=int(ckpt.get("lstm_layers", 1)),
        dropout=float(ckpt.get("dropout", 0.3)),
        backbone=str(ckpt.get("backbone", "resnet18")),
        pretrained=False,
        freeze_backbone=False,
        transformer_layers=int(ckpt.get("transformer_layers", 2)),
        transformer_heads=int(ckpt.get("transformer_heads", 4)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    seq_len = int(ckpt["seq_len"])
    image_size = int(ckpt["image_size"])
    if args.mode == "fp16":
        model = model.half()
        dummy = torch.randn(1, seq_len, 3, image_size, image_size).half()
    else:
        dummy = torch.randn(1, seq_len, 3, image_size, image_size)

    scripted = torch.jit.trace(model, dummy)
    if args.optimize:
        scripted = torch.jit.optimize_for_inference(scripted)

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(args.output_model))

    meta = {
        "source_checkpoint": str(args.checkpoint),
        "model_type": str(ckpt.get("model_type", "cnn-lstm")),
        "idx_to_class": {str(k): v for k, v in ckpt["idx_to_class"].items()},
        "seq_len": seq_len,
        "image_size": image_size,
        "quantized": False,
        "optimization_mode": args.mode,
        "optimized_for_inference": bool(args.optimize),
    }
    args.output_meta.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=True)

    print(f"Saved optimized TorchScript (mode={args.mode}): {args.output_model}")
    print(f"Saved metadata: {args.output_meta}")


if __name__ == "__main__":
    main()
