from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class SequenceSample:
    sentence: str
    signer_id: str
    frame_paths: List[Path]


def _frame_sort_key(path: Path) -> Tuple[int, str]:
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    numeric = int(digits) if digits else -1
    return numeric, stem.lower()


def collect_sequence_samples(frames_root: Path) -> List[SequenceSample]:
    if not frames_root.exists():
        raise FileNotFoundError(f"Frames root not found: {frames_root}")

    samples: List[SequenceSample] = []

    for sentence_dir in sorted(frames_root.iterdir()):
        if not sentence_dir.is_dir():
            continue

        sentence = sentence_dir.name.strip()
        for signer_dir in sorted(sentence_dir.iterdir()):
            if not signer_dir.is_dir():
                continue

            signer_id = signer_dir.name.strip()
            frame_paths = [
                p
                for p in signer_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
            ]
            frame_paths = sorted(frame_paths, key=_frame_sort_key)

            if not frame_paths:
                continue

            samples.append(
                SequenceSample(
                    sentence=sentence,
                    signer_id=signer_id,
                    frame_paths=frame_paths,
                )
            )

    if not samples:
        raise RuntimeError(f"No frame sequences found under: {frames_root}")

    return samples


def build_label_maps(samples: Sequence[SequenceSample]) -> Tuple[Dict[str, int], Dict[int, str]]:
    classes = sorted({sample.sentence for sample in samples})
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}
    return class_to_idx, idx_to_class


def split_samples_signer_aware(
    samples: Sequence[SequenceSample],
    val_signer: str,
    test_signer: str,
) -> Tuple[List[SequenceSample], List[SequenceSample], List[SequenceSample]]:
    train_samples: List[SequenceSample] = []
    val_samples: List[SequenceSample] = []
    test_samples: List[SequenceSample] = []

    for sample in samples:
        if sample.signer_id == test_signer:
            test_samples.append(sample)
        elif sample.signer_id == val_signer:
            val_samples.append(sample)
        else:
            train_samples.append(sample)

    if not train_samples or not val_samples or not test_samples:
        raise RuntimeError(
            "Signer split produced empty subset. Check signer IDs and dataset structure."
        )

    return train_samples, val_samples, test_samples


def split_samples_random(
    samples: Sequence[SequenceSample],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[SequenceSample], List[SequenceSample], List[SequenceSample]]:
    if val_ratio <= 0 or test_ratio <= 0 or val_ratio + test_ratio >= 1:
        raise ValueError("Invalid val/test ratios")

    rng = np.random.default_rng(seed)
    indices = np.arange(len(samples))
    rng.shuffle(indices)

    n_total = len(indices)
    n_test = int(round(n_total * test_ratio))
    n_val = int(round(n_total * val_ratio))

    test_idx = set(indices[:n_test].tolist())
    val_idx = set(indices[n_test : n_test + n_val].tolist())

    train_samples: List[SequenceSample] = []
    val_samples: List[SequenceSample] = []
    test_samples: List[SequenceSample] = []

    for i, sample in enumerate(samples):
        if i in test_idx:
            test_samples.append(sample)
        elif i in val_idx:
            val_samples.append(sample)
        else:
            train_samples.append(sample)

    return train_samples, val_samples, test_samples


class SequenceFramesDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[SequenceSample],
        class_to_idx: Dict[str, int],
        seq_len: int,
        image_size: int,
        is_train: bool,
    ) -> None:
        self.samples = list(samples)
        self.class_to_idx = class_to_idx
        self.seq_len = seq_len
        self.image_size = image_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.samples)

    def _pick_indices(self, n_frames: int) -> np.ndarray:
        if n_frames <= 0:
            raise ValueError("Sequence has no frames")

        if n_frames >= self.seq_len:
            if self.is_train:
                max_start = n_frames - self.seq_len
                start = np.random.randint(0, max_start + 1)
                return np.arange(start, start + self.seq_len)
            return np.linspace(0, n_frames - 1, num=self.seq_len, dtype=np.int32)

        base = np.linspace(0, n_frames - 1, num=self.seq_len)
        return np.clip(np.round(base).astype(np.int32), 0, n_frames - 1)

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        image = image.convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.asarray(image, dtype=np.float32) / 255.0

        if self.is_train and np.random.rand() < 0.5:
            arr = arr[:, ::-1, :]

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        label_idx = self.class_to_idx[sample.sentence]

        frame_paths = sample.frame_paths
        selected = self._pick_indices(len(frame_paths))

        frames: List[torch.Tensor] = []
        for i in selected:
            image = Image.open(frame_paths[int(i)])
            frames.append(self._preprocess(image))

        clip = torch.stack(frames, dim=0)
        target = torch.tensor(label_idx, dtype=torch.long)

        return {
            "clip": clip,
            "target": target,
            "sentence": sample.sentence,
            "signer_id": sample.signer_id,
        }
