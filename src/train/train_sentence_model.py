from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from src.inference.features import normalize_hand_landmarks
from src.vision.hand_detector import HandDetector

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class Sample:
    path: Path
    label: str


def discover_samples(dataset_root: Path) -> List[Sample]:
    """
    Expects folder layout like:
    dataset_root/
      sentence_label_1/*.mp4
      sentence_label_2/*.mp4
    """
    samples: List[Sample] = []

    for label_dir in sorted(dataset_root.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        for video_path in sorted(label_dir.rglob("*")):
            if video_path.suffix.lower() in VIDEO_EXTS:
                samples.append(Sample(path=video_path, label=label))

    if not samples:
        raise RuntimeError(
            "No video samples found. Ensure dataset is extracted and organized as label/video files."
        )

    return samples


def extract_video_feature(
    video_path: Path,
    detector: HandDetector,
    max_frames: int = 48,
    frame_stride: int = 2,
) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    features: List[np.ndarray] = []
    frame_idx = 0

    while len(features) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % frame_stride != 0:
            frame_idx += 1
            continue

        detections = detector.detect(frame)
        if detections:
            # Use the largest hand for consistency.
            primary = max(
                detections,
                key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]),
            )
            feat = normalize_hand_landmarks(primary.landmarks)
            features.append(feat)

        frame_idx += 1

    cap.release()

    if not features:
        return None

    stacked = np.stack(features, axis=0)
    mean_feat = np.mean(stacked, axis=0)
    std_feat = np.std(stacked, axis=0)
    return np.concatenate([mean_feat, std_feat], axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train sentence classifier from sign videos")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/sentence_model.joblib"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-frames", type=int, default=48)
    parser.add_argument("--frame-stride", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = HandDetector(max_num_hands=2)

    samples = discover_samples(args.dataset_root)

    x_list: List[np.ndarray] = []
    y_list: List[str] = []

    print(f"Found {len(samples)} videos. Extracting features...")
    for idx, sample in enumerate(samples, start=1):
        feat = extract_video_feature(
            sample.path,
            detector,
            max_frames=args.max_frames,
            frame_stride=args.frame_stride,
        )
        if feat is None:
            continue

        x_list.append(feat)
        y_list.append(sample.label)

        if idx % 25 == 0:
            print(f"Processed {idx}/{len(samples)} videos")

    if len(x_list) < 10:
        raise RuntimeError(
            "Too few usable training samples after hand extraction. Check video quality and paths."
        )

    x = np.stack(x_list, axis=0)
    y = np.array(y_list)
    labels = sorted(set(y.tolist()))

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        random_state=args.random_state,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    model.fit(x_train, y_train)

    preds = model.predict(x_test)
    print("\nEvaluation report:")
    print(classification_report(y_test, preds, labels=labels, zero_division=0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "labels": labels}
    joblib.dump(bundle, args.output)
    print(f"\nSaved model artifact to: {args.output}")


if __name__ == "__main__":
    main()
