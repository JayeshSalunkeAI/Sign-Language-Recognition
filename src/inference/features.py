from collections import deque
from typing import Deque, List

import numpy as np


def normalize_hand_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Normalize to wrist origin and scale by max absolute value for robustness."""
    centered = landmarks - landmarks[0]
    scale = np.max(np.abs(centered))
    if scale < 1e-6:
        scale = 1.0
    normalized = centered / scale
    return normalized.reshape(-1)


class TemporalFeatureBuffer:
    def __init__(self, window_size: int = 16) -> None:
        self.window_size = window_size
        self.buffer: Deque[np.ndarray] = deque(maxlen=window_size)

    def push(self, frame_feature: np.ndarray) -> None:
        self.buffer.append(frame_feature)

    def ready(self) -> bool:
        return len(self.buffer) == self.window_size

    def aggregate(self) -> np.ndarray:
        stacked = np.stack(list(self.buffer), axis=0)
        mean_feat = np.mean(stacked, axis=0)
        std_feat = np.std(stacked, axis=0)
        return np.concatenate([mean_feat, std_feat], axis=0)

    def clear(self) -> None:
        self.buffer.clear()
