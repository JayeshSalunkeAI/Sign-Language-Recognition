from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np

from src.inference.deep_sequence_predictor import DeepSequencePredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark live inference FPS and latency")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/live_benchmark.json"))
    return parser.parse_args()


def _summary(values_ms: List[float]) -> dict:
    arr = np.asarray(values_ms, dtype=np.float64)
    if arr.size == 0:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
        }
    return {
        "count": int(arr.size),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
    }


def main() -> None:
    args = parse_args()

    if not args.input_video.exists():
        raise FileNotFoundError(f"Input video not found: {args.input_video}")

    predictor = DeepSequencePredictor(args.checkpoint)
    cap = cv2.VideoCapture(str(args.input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {args.input_video}")

    latencies_ms: List[float] = []
    predicted_count = 0
    frames = 0

    start_wall = time.perf_counter()
    warmup_done_wall = None
    while frames < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        pred = predictor.push_and_predict(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if frames >= args.warmup_frames:
            if warmup_done_wall is None:
                warmup_done_wall = time.perf_counter()
            latencies_ms.append(dt_ms)

        if pred is not None:
            predicted_count += 1

        frames += 1

    end_wall = time.perf_counter()
    total_wall = end_wall - start_wall
    cap.release()

    effective_frames = max(0, frames - args.warmup_frames)
    effective_wall = end_wall - (warmup_done_wall if warmup_done_wall is not None else start_wall)
    effective_fps = (effective_frames / effective_wall) if (effective_frames > 0 and effective_wall > 1e-9) else 0.0

    report = {
        "checkpoint": str(args.checkpoint),
        "input_video": str(args.input_video),
        "frames_processed": frames,
        "warmup_frames": args.warmup_frames,
        "predictions_emitted": predicted_count,
        "effective_fps": float(effective_fps),
        "latency_ms": _summary(latencies_ms),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=True)

    print(json.dumps(report, indent=2))
    print(f"Saved benchmark report: {args.output}")


if __name__ == "__main__":
    main()
