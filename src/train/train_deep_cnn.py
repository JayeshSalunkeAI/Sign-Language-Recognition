from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.factory import build_sequence_model
from src.train.deep_dataset import (
    SequenceFramesDataset,
    build_label_maps,
    collect_sequence_samples,
    split_samples_random,
    split_samples_signer_aware,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train deep sequence model for sentence-level sign recognition")
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=Path("Data/ISL_CSLRT_Corpus/Frames_Sentence_Level"),
        help="Path to sentence-level frame folders",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/deep"))
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--split-mode",
        choices=["signer", "random"],
        default="signer",
        help="Use signer-aware split for stronger evaluation",
    )
    parser.add_argument("--val-signer", type=str, default="7")
    parser.add_argument("--test-signer", type=str, default="6")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)

    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--lstm-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--model-type", choices=["cnn-lstm", "temporal-transformer"], default="cnn-lstm")
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--freeze-backbone", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    with torch.no_grad():
        preds = torch.argmax(logits, dim=1)
        correct = (preds == targets).sum().item()
    return correct / max(1, targets.size(0))


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    loss_sum = 0.0
    acc_sum = 0.0
    count = 0

    pbar = tqdm(loader, desc="train" if is_train else "eval", leave=False)
    for batch in pbar:
        clips = batch["clip"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        # Using torch.amp.autocast for mixed precision on GPU to save memory and improve full model training
        with torch.set_grad_enabled(is_train), torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(clips)
            loss = criterion(logits, targets)

        if is_train:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        batch_size = targets.size(0)
        acc = compute_accuracy(logits, targets)
        loss_sum += float(loss.item()) * batch_size
        acc_sum += acc * batch_size
        count += batch_size

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.3f}")

    return loss_sum / max(1, count), acc_sum / max(1, count)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    samples = collect_sequence_samples(args.frames_root)
    class_to_idx, idx_to_class = build_label_maps(samples)

    if args.split_mode == "signer":
        train_samples, val_samples, test_samples = split_samples_signer_aware(
            samples,
            val_signer=args.val_signer,
            test_signer=args.test_signer,
        )
    else:
        train_samples, val_samples, test_samples = split_samples_random(
            samples,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

    train_ds = SequenceFramesDataset(
        train_samples,
        class_to_idx=class_to_idx,
        seq_len=args.seq_len,
        image_size=args.image_size,
        is_train=True,
    )
    val_ds = SequenceFramesDataset(
        val_samples,
        class_to_idx=class_to_idx,
        seq_len=args.seq_len,
        image_size=args.image_size,
        is_train=False,
    )
    test_ds = SequenceFramesDataset(
        test_samples,
        class_to_idx=class_to_idx,
        seq_len=args.seq_len,
        image_size=args.image_size,
        is_train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_sequence_model(
        model_type=args.model_type,
        num_classes=len(class_to_idx),
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        dropout=args.dropout,
        backbone=args.backbone,
        pretrained=True,
        freeze_backbone=args.freeze_backbone,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    scaler = torch.amp.GradScaler(device.type) if device.type == "cuda" else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "deep_cnn_lstm_best.pt"
    history_path = args.output_dir / "train_history.json"

    best_val_acc = -1.0
    history = []

    print(f"Total samples: {len(samples)} | Classes: {len(class_to_idx)}")
    print(
        f"Split -> train: {len(train_samples)}, val: {len(val_samples)}, test: {len(test_samples)}"
    )
    print(f"Device: {device}")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, scaler=scaler)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, None, device, scaler=None)
        scheduler.step(val_acc)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
                "seq_len": args.seq_len,
                "image_size": args.image_size,
                "model_type": args.model_type,
                "hidden_size": args.hidden_size,
                "lstm_layers": args.lstm_layers,
                "transformer_layers": args.transformer_layers,
                "transformer_heads": args.transformer_heads,
                "dropout": args.dropout,
                "backbone": args.backbone,
            }
            torch.save(checkpoint, best_path)
            print(f"Saved best checkpoint: {best_path}")

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Training history saved: {history_path}")

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc = run_epoch(model, test_loader, criterion, None, device)
    print(f"Final test_loss={test_loss:.4f} test_acc={test_acc:.3f}")


if __name__ == "__main__":
    main()
