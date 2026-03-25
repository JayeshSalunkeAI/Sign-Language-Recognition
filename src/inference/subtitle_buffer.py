from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, List, Optional


@dataclass
class SubtitleState:
    current_prediction: str
    confidence: float
    sentence: str


class SubtitleBuffer:
    def __init__(
        self,
        vote_window: int = 12,
        min_vote_count: int = 8,
        min_confidence: float = 0.55,
        commit_cooldown_frames: int = 20,
        max_sentence_tokens: int = 12,
    ) -> None:
        self.vote_window = vote_window
        self.min_vote_count = min_vote_count
        self.min_confidence = min_confidence
        self.commit_cooldown_frames = commit_cooldown_frames
        self.max_sentence_tokens = max_sentence_tokens

        self.pred_history: Deque[str] = deque(maxlen=vote_window)
        self.conf_history: Deque[float] = deque(maxlen=vote_window)
        self.sentence_tokens: List[str] = []
        self.last_committed_token: Optional[str] = None
        self.cooldown_counter = 0

    def update(self, label: str, confidence: float) -> SubtitleState:
        self.pred_history.append(label)
        self.conf_history.append(confidence)

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1

        current_prediction = label
        current_conf = confidence

        if len(self.pred_history) == self.vote_window:
            winner, count = Counter(self.pred_history).most_common(1)[0]
            avg_conf = sum(self.conf_history) / len(self.conf_history)

            current_prediction = winner
            current_conf = avg_conf

            if (
                count >= self.min_vote_count
                and avg_conf >= self.min_confidence
                and self.cooldown_counter == 0
                and winner != self.last_committed_token
            ):
                self.sentence_tokens.append(winner)
                if len(self.sentence_tokens) > self.max_sentence_tokens:
                    self.sentence_tokens = self.sentence_tokens[-self.max_sentence_tokens :]
                self.last_committed_token = winner
                self.cooldown_counter = self.commit_cooldown_frames

        return SubtitleState(
            current_prediction=current_prediction,
            confidence=current_conf,
            sentence=" ".join(self.sentence_tokens),
        )

    def reset(self) -> None:
        self.pred_history.clear()
        self.conf_history.clear()
        self.sentence_tokens.clear()
        self.last_committed_token = None
        self.cooldown_counter = 0
