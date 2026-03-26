import threading
import time
from pathlib import Path
from queue import Queue
from typing import Optional

import cv2
import numpy as np

class ThreadedCamera:
    def __init__(self, source, max_queue_size=5):
        self.cap = cv2.VideoCapture(source)
        self.q = Queue(maxsize=max_queue_size)
        self.stopped = False
        self.t = threading.Thread(target=self._update, args=())
        self.t.daemon = True

    def start(self):
        if not self.cap.isOpened():
            return self
        self.t.start()
        return self

    def _update(self):
        while not self.stopped:
            if not self.q.full():
                ok, frame = self.cap.read()
                if not ok:
                    self.stop()
                    return
                self.q.put(frame)
            else:
                time.sleep(0.001)

    def read(self):
        if self.stopped and self.q.empty():
            return False, None
        frame = self.q.get()
        return True, frame

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self.stop()
        self.cap.release()

    def stop(self):
        self.stopped = True
        if self.t.is_alive():
            self.t.join(timeout=1.0)

from src.inference.deep_sequence_predictor import DeepSequencePredictor
from src.inference.features import TemporalFeatureBuffer, normalize_hand_landmarks
from src.inference.sentence_classifier import FallbackDemoClassifier, SentenceClassifier
from src.inference.subtitle_buffer import SubtitleBuffer
from src.vision.hand_detector import HandDetection, HandDetector


class LiveSubtitleApp:
    def __init__(
        self,
        model_path: Optional[Path] = None,
        camera_index: int = 0,
        input_video_path: Optional[Path] = None,
        window_size: int = 16,
        show_fps: bool = True,
        show_window: bool = True,
        max_frames: int = 0,
    ) -> None:
        self.camera_index = camera_index
        self.input_video_path = input_video_path
        self.show_fps = show_fps
        self.show_window = show_window
        self.max_frames = max_frames
        self.detector = HandDetector(max_num_hands=2)
        self.temporal_features = TemporalFeatureBuffer(window_size=window_size)
        self.subtitle_buffer = SubtitleBuffer()
        self.deep_predictor: Optional[DeepSequencePredictor] = None
        self.classifier = None

        if model_path and model_path.exists() and model_path.suffix.lower() in {".pt", ".ts"}:
            self.deep_predictor = DeepSequencePredictor(model_path)
            self.model_mode = "deep-cnn-lstm"
        elif model_path and model_path.exists():
            self.classifier = SentenceClassifier(model_path)
            self.model_mode = "classic-trained"
        else:
            self.classifier = FallbackDemoClassifier()
            self.model_mode = "fallback"

    def _pick_primary_hand(self, detections: list[HandDetection]) -> Optional[HandDetection]:
        if not detections:
            return None
        return max(detections, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))

    def _crop_for_inference(self, frame: np.ndarray, hand: Optional[HandDetection]) -> np.ndarray:
        if hand is None:
            return frame

        x_min, y_min, x_max, y_max = hand.bbox
        h, w, _ = frame.shape
        pad_x = int((x_max - x_min) * 0.5)
        pad_y = int((y_max - y_min) * 0.5)

        x0 = max(0, x_min - pad_x)
        y0 = max(0, y_min - pad_y)
        x1 = min(w - 1, x_max + pad_x)
        y1 = min(h - 1, y_max + pad_y)

        if x1 <= x0 or y1 <= y0:
            return frame
        return frame[y0:y1, x0:x1]

    def _draw_subtitle_panel(
        self,
        frame: np.ndarray,
        current_prediction: str,
        current_conf: float,
        sentence: str,
        fps: float,
    ) -> None:
        h, w, _ = frame.shape
        panel_h = 130
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - panel_h), (w, h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        cv2.putText(
            frame,
            f"mode: {self.model_mode} | prediction: {current_prediction} ({current_conf:.2f})",
            (18, h - 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (80, 255, 80),
            2,
        )
        cv2.putText(
            frame,
            "subtitle:",
            (18, h - 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 220, 120),
            2,
        )
        cv2.putText(
            frame,
            sentence if sentence else "[waiting for stable sign sequence]",
            (120, h - 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            "controls: q quit | c clear subtitle",
            (18, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 180),
            1,
        )

        if self.show_fps:
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (w - 130, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

    def run(self) -> None:
        source = self.camera_index
        if self.input_video_path is not None:
            source = str(self.input_video_path)

        cap = ThreadedCamera(source).start()
        if not cap.isOpened():
            if self.input_video_path is not None:
                raise RuntimeError(f"Could not open input video: {self.input_video_path}")
            raise RuntimeError("Could not open webcam. Check camera index and permissions.")

        tick_freq = cv2.getTickFrequency()
        prev_tick = cv2.getTickCount()
        current_prediction = "-"
        current_conf = 0.0
        sentence = ""
        frame_counter = 0

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            frame = cv2.flip(frame, 1)
            detections = self.detector.detect(frame)
            self.detector.draw(frame, detections)

            primary_hand = self._pick_primary_hand(detections)
            if self.deep_predictor is not None:
                region = self._crop_for_inference(frame, primary_hand)
                pred = self.deep_predictor.push_and_predict(region)
                if pred is not None:
                    state = self.subtitle_buffer.update(pred.label, pred.confidence)
                    current_prediction = state.current_prediction
                    current_conf = state.confidence
                    sentence = state.sentence
                elif primary_hand is None:
                    current_prediction = "no-hand"
                    current_conf = 0.0
            elif primary_hand is not None:
                frame_feature = normalize_hand_landmarks(primary_hand.landmarks)
                self.temporal_features.push(frame_feature)

                if self.temporal_features.ready():
                    feature_vector = self.temporal_features.aggregate()
                    pred = self.classifier.predict(feature_vector)
                    state = self.subtitle_buffer.update(pred.label, pred.confidence)
                    current_prediction = state.current_prediction
                    current_conf = state.confidence
                    sentence = state.sentence
            else:
                current_prediction = "no-hand"
                current_conf = 0.0

            now_tick = cv2.getTickCount()
            fps = tick_freq / max(1.0, now_tick - prev_tick)
            prev_tick = now_tick

            self._draw_subtitle_panel(frame, current_prediction, current_conf, sentence, fps)
            if self.show_window:
                cv2.imshow("Sign Language Live Subtitle", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    self.subtitle_buffer.reset()
                    self.temporal_features.clear()
                    if self.deep_predictor is not None:
                        self.deep_predictor.clear()

            frame_counter += 1
            if self.max_frames > 0 and frame_counter >= self.max_frames:
                break

        cap.release()
        if self.show_window:
            cv2.destroyAllWindows()
