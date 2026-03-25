from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, top_k_accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.factory import build_sequence_model
from src.train.deep_dataset import (
    SequenceFramesDataset,
    SequenceSample,
    collect_sequence_samples,
    split_samples_random,
    split_samples_signer_aware,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate deep CNN-LSTM model")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=Path("Data/ISL_CSLRT_Corpus/Frames_Sentence_Level"),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--split-mode", choices=["signer", "random"], default="signer")
    parser.add_argument("--val-signer", type=str, default="7")
    parser.add_argument("--test-signer", type=str, default="6")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)

    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--top-confusions", type=int, default=15)
    parser.add_argument("--plot-max-classes", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=Path("results/eval"))
    parser.add_argument("--report-tag", type=str, default="")
    return parser.parse_args()


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split_samples(args: argparse.Namespace, samples: Sequence[SequenceSample]):
    if args.split_mode == "signer":
        return split_samples_signer_aware(
            samples,
            val_signer=args.val_signer,
            test_signer=args.test_signer,
        )
    return split_samples_random(
        samples,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


def _top_confusions(cm: np.ndarray, labels: Sequence[str], top_n: int) -> List[Dict[str, object]]:
    rows, cols = np.where(~np.eye(cm.shape[0], dtype=bool))
    vals = cm[rows, cols]
    order = np.argsort(vals)[::-1]

    out: List[Dict[str, object]] = []
    for idx in order:
        count = int(vals[idx])
        if count <= 0:
            break
        i = int(rows[idx])
        j = int(cols[idx])
        out.append(
            {
                "true_label": labels[i],
                "pred_label": labels[j],
                "count": count,
            }
        )
        if len(out) >= top_n:
            break
    return out


def _plot_confusion_subset(
    cm: np.ndarray,
    labels: Sequence[str],
    y_true: np.ndarray,
    max_classes: int,
    out_path: Path,
) -> None:
    support = np.bincount(y_true, minlength=len(labels))
    top_idx = np.argsort(support)[::-1][: min(max_classes, len(labels))]
    top_cm = cm[np.ix_(top_idx, top_idx)]
    top_labels = [labels[i] for i in top_idx]

    fig_w = max(10, int(len(top_labels) * 0.5))
    fig_h = max(8, int(len(top_labels) * 0.5))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(top_cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title("Confusion Matrix (Top classes by support)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(top_labels)))
    ax.set_yticks(range(len(top_labels)))
    ax.set_xticklabels(top_labels, rotation=90, fontsize=8)
    ax.set_yticklabels(top_labels, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    _seed(args.seed)

    ckpt = torch.load(args.checkpoint, map_location="cpu")

    class_to_idx = {str(k): int(v) for k, v in ckpt["class_to_idx"].items()}
    idx_to_class = {int(k): str(v) for k, v in ckpt["idx_to_class"].items()}

    seq_len = int(ckpt["seq_len"])
    image_size = int(ckpt["image_size"])

    samples = collect_sequence_samples(args.frames_root)
    _, _, test_samples = _split_samples(args, samples)

    filtered_test_samples = [s for s in test_samples if s.sentence in class_to_idx]
    if not filtered_test_samples:
        raise RuntimeError("No compatible test samples after matching checkpoint classes.")

    test_ds = SequenceFramesDataset(
        filtered_test_samples,
        class_to_idx=class_to_idx,
        seq_len=seq_len,
        image_size=image_size,
        is_train=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_sequence_model(
        model_type=str(ckpt.get("model_type", "cnn-lstm")),
        num_classes=len(class_to_idx),
        hidden_size=int(ckpt.get("hidden_size", 256)),
        lstm_layers=int(ckpt.get("lstm_layers", 1)),
        dropout=float(ckpt.get("dropout", 0.3)),
        backbone=str(ckpt.get("backbone", "resnet18")),
        pretrained=False,
        freeze_backbone=False,
        transformer_layers=int(ckpt.get("transformer_layers", 2)),
        transformer_heads=int(ckpt.get("transformer_heads", 4)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    y_true_list: List[int] = []
    y_pred_list: List[int] = []
    score_list: List[np.ndarray] = []

    pbar = tqdm(test_loader, desc="evaluate", leave=False)
    with torch.no_grad():
        for batch in pbar:
            clips = batch["clip"].to(device)
            targets = batch["target"].to(device)

            logits = model(clips)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true_list.extend(targets.cpu().numpy().tolist())
            y_pred_list.extend(preds.cpu().numpy().tolist())
            score_list.append(probs.cpu().numpy())

    y_true = np.asarray(y_true_list, dtype=np.int64)
    y_pred = np.asarray(y_pred_list, dtype=np.int64)
    y_score = np.concatenate(score_list, axis=0)

    labels_sorted = [idx_to_class[i] for i in range(len(idx_to_class))]

    top1 = float(np.mean(y_pred == y_true))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    topk = min(args.topk, y_score.shape[1])
    topk_acc = float(top_k_accuracy_score(y_true, y_score, k=topk, labels=list(range(y_score.shape[1]))))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels_sorted))))
    top_confusions = _top_confusions(cm, labels_sorted, top_n=args.top_confusions)

    tag = args.report_tag.strip() or args.split_mode
    out_dir = args.output_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "confusion_matrix.npy", cm)
    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels_sorted, f, indent=2, ensure_ascii=True)

    _plot_confusion_subset(
        cm=cm,
        labels=labels_sorted,
        y_true=y_true,
        max_classes=args.plot_max_classes,
        out_path=out_dir / "confusion_matrix_top_classes.png",
    )

    report = {
        "split_mode": args.split_mode,
        "test_samples": len(filtered_test_samples),
        "num_classes": len(labels_sorted),
        "top1_accuracy": top1,
        "macro_f1": macro_f1,
        f"top{topk}_accuracy": topk_acc,
        "top_confusions": top_confusions,
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=True)

    print(json.dumps(report, indent=2))
    print(f"Saved confusion matrix and metrics under: {out_dir}")


if __name__ == "__main__":
    main()
