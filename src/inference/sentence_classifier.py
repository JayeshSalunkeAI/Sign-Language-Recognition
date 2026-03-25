from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import joblib
import numpy as np


@dataclass
class Prediction:
    label: str
    confidence: float


class SentenceClassifier:
    def __init__(self, model_path: Path) -> None:
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.labels: List[str] = bundle["labels"]

    def predict(self, feature_vector: np.ndarray) -> Prediction:
        if feature_vector.ndim == 1:
            feature_vector = feature_vector.reshape(1, -1)

        probs = self.model.predict_proba(feature_vector)[0]
        idx = int(np.argmax(probs))
        return Prediction(label=self.labels[idx], confidence=float(probs[idx]))


class FallbackDemoClassifier:
    """Simple heuristic classifier used when a trained model is unavailable."""

    def __init__(self) -> None:
        self.labels = ["hello", "yes", "no", "thanks"]

    def predict(self, feature_vector: np.ndarray) -> Prediction:
        palm_open_signal = float(np.mean(feature_vector[:21]))

        if palm_open_signal > 0.55:
            return Prediction(label="hello", confidence=0.55)
        if palm_open_signal > 0.45:
            return Prediction(label="thanks", confidence=0.5)
        if palm_open_signal > 0.35:
            return Prediction(label="yes", confidence=0.48)
        return Prediction(label="no", confidence=0.5)
