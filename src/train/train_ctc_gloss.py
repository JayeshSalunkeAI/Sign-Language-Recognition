from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.ctc_gloss import CTCGlossRecognizer
from src.train.deep_dataset import (
    SequenceSample,
    collect_sequence_samples,
    split_samples_random,
    split_samples_signer_aware,
)

BLANK_TOKEN = "<blank>"
UNK_TOKEN = "<unk>"


@dataclass
class GlossSample:
    frame_paths: List[Path]
    signer_id: str
    gloss_tokens: List[str]


def sentence_to_gloss_tokens(sentence: str) -> List[str]:
    tokens = [tok.strip().lower() for tok in sentence.split() if tok.strip()]
    return tokens if tokens else [UNK_TOKEN]


def build_vocab(samples: Sequence[SequenceSample]) -> Tuple[Dict[str, int], Dict[int, str]]:
    vocab = {BLANK_TOKEN, UNK_TOKEN}
    for s in samples:
        vocab.update(sentence_to_gloss_tokens(s.sentence))

    vocab_sorted = sorted(vocab)
    token_to_idx = {tok: idx for idx, tok in enumerate(vocab_sorted)}
    idx_to_token = {idx: tok for tok, idx in token_to_idx.items()}
    return token_to_idx, idx_to_token


class CTCDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[SequenceSample],
        token_to_idx: Dict[str, int],
        seq_len: int,
        image_size: int,
        is_train: bool,
    ) -> None:
        self.samples = list(samples)
        self.token_to_idx = token_to_idx
        self.seq_len = seq_len
        self.image_size = image_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.samples)

    def _pick_indices(self, n_frames: int) -> np.ndarray:
        if n_frames >= self.seq_len:
            if self.is_train:
                start = np.random.randint(0, n_frames - self.seq_len + 1)
                return np.arange(start, start + self.seq_len)
            return np.linspace(0, n_frames - 1, num=self.seq_len, dtype=np.int32)
        base = np.linspace(0, n_frames - 1, num=self.seq_len)
        return np.clip(np.round(base).astype(np.int32), 0, n_frames - 1)

    def _preprocess(self, p: Path) -> torch.Tensor:
        img = Image.open(p).convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if self.is_train and np.random.rand() < 0.5:
            arr = arr[:, ::-1, :]
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        sel = self._pick_indices(len(s.frame_paths))
        clip = torch.stack([self._preprocess(s.frame_paths[int(i)]) for i in sel], dim=0)

        target_tokens = sentence_to_gloss_tokens(s.sentence)
        target = torch.tensor([self.token_to_idx.get(t, self.token_to_idx[UNK_TOKEN]) for t in target_tokens], dtype=torch.long)

        return {
            "clip": clip,
            "target": target,
            "target_len": torch.tensor(len(target), dtype=torch.long),
            "signer_id": s.signer_id,
            "sentence": s.sentence,
        }


def ctc_collate(batch):
    clips = torch.stack([b["clip"] for b in batch], dim=0)
    targets = torch.cat([b["target"] for b in batch], dim=0)
    target_lens = torch.stack([b["target_len"] for b in batch], dim=0)
    input_lens = torch.full((clips.size(0),), clips.size(1), dtype=torch.long)
    return {
        "clip": clips,
        "targets": targets,
        "target_lens": target_lens,
        "input_lens": input_lens,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CTC gloss recognizer baseline")
    p.add_argument("--frames-root", type=Path, default=Path("Data/ISL_CSLRT_Corpus/Frames_Sentence_Level"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/ctc"))
    p.add_argument("--seq-len", type=int, default=20)
    p.add_argument("--image-size", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden-size", type=int, default=256)
    p.add_argument("--lstm-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--split-mode", choices=["signer", "random"], default="signer")
    p.add_argument("--val-signer", type=str, default="7")
    p.add_argument("--test-signer", type=str, default="6")
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    return p.parse_args()


def _split(args: argparse.Namespace, samples: Sequence[SequenceSample]):
    if args.split_mode == "signer":
        return split_samples_signer_aware(samples, args.val_signer, args.test_signer)
    return split_samples_random(samples, args.val_ratio, args.test_ratio, args.seed)


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
) -> float:
    train = optimizer is not None
    model.train(train)
    loss_sum = 0.0
    count = 0

    pbar = tqdm(loader, desc="train" if train else "eval", leave=False)
    for b in pbar:
        clips = b["clip"].to(device)
        targets = b["targets"].to(device)
        target_lens = b["target_lens"].to(device)
        input_lens = b["input_lens"].to(device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits_t = model(clips)
            log_probs_t = torch.log_softmax(logits_t, dim=2)
            loss = criterion(log_probs_t, targets, input_lens, target_lens)
            if train:
                loss.backward()
                optimizer.step()

        bs = clips.size(0)
        loss_sum += float(loss.item()) * bs
        count += bs
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return loss_sum / max(1, count)


def greedy_decode(logits_t: torch.Tensor, blank_idx: int) -> List[List[int]]:
    # logits_t: [T, B, V]
    preds = torch.argmax(logits_t, dim=2).transpose(0, 1)  # [B, T]
    out: List[List[int]] = []
    for seq in preds:
        prev = None
        tokens: List[int] = []
        for idx in seq.tolist():
            if idx == blank_idx:
                prev = None
                continue
            if idx != prev:
                tokens.append(idx)
            prev = idx
        out.append(tokens)
    return out


def token_error_rate(ref: List[int], hyp: List[int]) -> float:
    # Levenshtein distance / max(1, len(ref))
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[-1][-1] / max(1, len(ref))


def eval_ter(model: nn.Module, loader: DataLoader, blank_idx: int, device: torch.device) -> float:
    model.eval()
    ters: List[float] = []
    with torch.no_grad():
        for b in loader:
            clips = b["clip"].to(device)
            logits_t = model(clips)
            hyps = greedy_decode(logits_t, blank_idx)

            offset = 0
            refs: List[List[int]] = []
            for ln in b["target_lens"].tolist():
                refs.append(b["targets"][offset : offset + ln].tolist())
                offset += ln

            for r, h in zip(refs, hyps):
                ters.append(token_error_rate(r, h))

    return float(np.mean(ters)) if ters else 1.0


def main() -> None:
    args = parse_args()
    _seed(args.seed)

    samples = collect_sequence_samples(args.frames_root)
    token_to_idx, idx_to_token = build_vocab(samples)
    train_s, val_s, test_s = _split(args, samples)

    train_ds = CTCDataset(train_s, token_to_idx, args.seq_len, args.image_size, is_train=True)
    val_ds = CTCDataset(val_s, token_to_idx, args.seq_len, args.image_size, is_train=False)
    test_ds = CTCDataset(test_s, token_to_idx, args.seq_len, args.image_size, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=ctc_collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=ctc_collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=ctc_collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CTCGlossRecognizer(
        vocab_size=len(token_to_idx),
        hidden_size=args.hidden_size,
        lstm_layers=args.lstm_layers,
        dropout=args.dropout,
    ).to(device)

    blank_idx = token_to_idx[BLANK_TOKEN]
    criterion = nn.CTCLoss(blank=blank_idx, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "ctc_gloss_best.pt"
    history_path = args.output_dir / "ctc_history.json"

    best_val_ter = 999.0
    history = []

    print(f"Samples train/val/test: {len(train_s)}/{len(val_s)}/{len(test_s)}")
    print(f"Gloss vocab size: {len(token_to_idx)}")

    for ep in range(1, args.epochs + 1):
        tr_loss = run_epoch(model, train_loader, criterion, optimizer, device)
        va_loss = run_epoch(model, val_loader, criterion, None, device)
        va_ter = eval_ter(model, val_loader, blank_idx, device)

        row = {"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss, "val_token_error_rate": va_ter}
        history.append(row)
        print(f"Epoch {ep:02d}/{args.epochs} | train_loss={tr_loss:.4f} val_loss={va_loss:.4f} val_TER={va_ter:.4f}")

        if va_ter < best_val_ter:
            best_val_ter = va_ter
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "token_to_idx": token_to_idx,
                    "idx_to_token": idx_to_token,
                    "seq_len": args.seq_len,
                    "image_size": args.image_size,
                    "hidden_size": args.hidden_size,
                    "lstm_layers": args.lstm_layers,
                    "dropout": args.dropout,
                },
                best_path,
            )
            print(f"Saved best CTC checkpoint: {best_path}")

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=True)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_ter = eval_ter(model, test_loader, blank_idx, device)
    print(f"Final test token error rate: {test_ter:.4f}")


if __name__ == "__main__":
    main()
