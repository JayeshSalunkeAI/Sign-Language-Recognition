from dataclasses import dataclass
from typing import List, Optional, Tuple
import warnings

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class HandDetection:
    bbox: Tuple[int, int, int, int]
    landmarks: np.ndarray
    handedness: str


class HandDetector:
    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.mp_hands = None
        self.mp_draw = None
        self.hands = None

        if hasattr(mp, "solutions"):
            self.mp_hands = mp.solutions.hands
            self.mp_draw = mp.solutions.drawing_utils
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            warnings.warn(
                "mediapipe.solutions is unavailable in this environment; hand boxes will be disabled. "
                "Install a MediaPipe build that includes solutions API for landmark-based overlays.",
                RuntimeWarning,
                stacklevel=2,
            )

    def detect(self, frame_bgr: np.ndarray) -> List[HandDetection]:
        if self.hands is None:
            return []

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)
        detections: List[HandDetection] = []

        if not results.multi_hand_landmarks:
            return detections

        image_h, image_w, _ = frame_bgr.shape

        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            xs = [lm.x for lm in hand_landmarks.landmark]
            ys = [lm.y for lm in hand_landmarks.landmark]

            x_min = max(0, int(min(xs) * image_w) - 20)
            y_min = max(0, int(min(ys) * image_h) - 20)
            x_max = min(image_w - 1, int(max(xs) * image_w) + 20)
            y_max = min(image_h - 1, int(max(ys) * image_h) + 20)

            handedness = "unknown"
            if results.multi_handedness and idx < len(results.multi_handedness):
                handedness = results.multi_handedness[idx].classification[0].label.lower()

            landmark_array = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                dtype=np.float32,
            )

            detections.append(
                HandDetection(
                    bbox=(x_min, y_min, x_max, y_max),
                    landmarks=landmark_array,
                    handedness=handedness,
                )
            )

        return detections

    def draw(self, frame_bgr: np.ndarray, detections: List[HandDetection]) -> None:
        for det in detections:
            x_min, y_min, x_max, y_max = det.bbox
            cv2.rectangle(frame_bgr, (x_min, y_min), (x_max, y_max), (0, 255, 255), 2)
            cv2.putText(
                frame_bgr,
                f"hand: {det.handedness}",
                (x_min, max(20, y_min - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
