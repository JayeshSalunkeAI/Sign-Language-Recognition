from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from src.train.deep_dataset import collect_sequence_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect sentence-level frame dataset")
    parser.add_argument(
        "--frames-root",
        type=Path,
        default=Path("Data/ISL_CSLRT_Corpus/Frames_Sentence_Level"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = collect_sequence_samples(args.frames_root)

    class_counts = Counter([s.sentence for s in samples])
    signer_counts = Counter([s.signer_id for s in samples])
    frame_counts = [len(s.frame_paths) for s in samples]

    print(f"Total sequences: {len(samples)}")
    print(f"Total classes: {len(class_counts)}")
    print(f"Signer IDs: {sorted(signer_counts.keys())}")
    print(f"Frames per sequence -> min={min(frame_counts)}, max={max(frame_counts)}, avg={sum(frame_counts)/len(frame_counts):.2f}")

    print("\nTop 10 classes by count:")
    for label, count in class_counts.most_common(10):
        print(f"  {label}: {count}")

    print("\nSamples by signer:")
    for signer_id in sorted(signer_counts.keys()):
        print(f"  signer {signer_id}: {signer_counts[signer_id]}")


if __name__ == "__main__":
    main()
