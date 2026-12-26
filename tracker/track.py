"""One target and its lifecycle.

    detection -> TENTATIVE --confirm_hits in a row--> CONFIRMED <--match-- LOST
                     |                                    |                  |
                  one miss                             one miss        hidden too long
                     v                                    v                  v
                  DELETED                                LOST             DELETED
"""

from enum import Enum

import numpy as np

from . import kalman_filter as kf


class State(Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    DELETED = "deleted"


def to_measurement(box: np.ndarray) -> np.ndarray:
    """[x1, y1, x2, y2] -> [cx, cy, a, h]"""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + w / 2, y1 + h / 2, w / h, h])


class Track:
    def __init__(self, track_id: int, box: np.ndarray, score: float, confirm_hits: int):
        self.id = track_id
        self.mean, self.cov = kf.initiate(to_measurement(box))
        self.score = score
        self.hits = 1               # matches in a row, used only while tentative
        self.seconds_lost = 0.0     # time since the last match
        self.confirm_hits = confirm_hits
        self.state = State.CONFIRMED if confirm_hits <= 1 else State.TENTATIVE

    @property
    def box(self) -> np.ndarray:
        """Current estimate as [x1, y1, x2, y2]."""
        cx, cy, a, h = self.mean[:4]
        w = a * h
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def predict(self, elapsed: float) -> None:
        if self.state is State.LOST:
            # With no detections to correct it, a small shape velocity would keep growing
            # or shrinking the box, so a hidden target keeps its last shape.
            self.mean[6:8] = 0.0
        self.mean, self.cov = kf.predict(self.mean, self.cov, elapsed * kf.TICKS_PER_SECOND)
        self.mean[2:4] = np.maximum(self.mean[2:4], [0.05, 1.0])  # a box must stay a box

    def mark_matched(self, box: np.ndarray, score: float) -> None:
        self.mean, self.cov = kf.update(self.mean, self.cov, to_measurement(box))
        self.score = score
        self.hits += 1
        self.seconds_lost = 0.0
        if self.state is State.LOST:
            self.state = State.CONFIRMED  # same object, same ID
        elif self.state is State.TENTATIVE and self.hits >= self.confirm_hits:
            self.state = State.CONFIRMED

    def mark_missed(self, max_lost_seconds: float, elapsed: float) -> None:
        self.seconds_lost += elapsed
        if self.state is State.TENTATIVE or self.seconds_lost > max_lost_seconds + 1e-6:
            self.state = State.DELETED
        else:
            self.state = State.LOST
