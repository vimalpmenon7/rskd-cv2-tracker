"""The per-frame loop that ties prediction, matching and lifecycle together."""

from dataclasses import dataclass

import numpy as np

from .association import associate
from .config import BASELINE, TrackerConfig
from .track import State, Track


@dataclass(frozen=True)
class TrackOutput:
    id: int
    box: np.ndarray  # [x1, y1, x2, y2]
    score: float


class Tracker:
    def __init__(self, config: TrackerConfig = BASELINE, fps: float = 30.0):
        self.config = config
        self.frame_time = 1.0 / fps
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, boxes: np.ndarray, scores: np.ndarray, elapsed: float | None = None) -> list[TrackOutput]:
        """Process one frame.

        boxes: N x 4 array of [x1, y1, x2, y2]; scores: N values in [0, 1].
        elapsed: seconds since the previous call. Left out, it is one frame at the video's FPS.
        """
        cfg = self.config
        elapsed = self.frame_time if elapsed is None else elapsed
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores = boxes[valid], scores[valid]

        strong = scores >= cfg.high_score
        strong_boxes, strong_scores = boxes[strong], scores[strong]

        for track in self.tracks:
            track.predict(elapsed)

        # Pass 1: established targets choose first, so a brand-new track (possibly a false
        # alarm) cannot take a detection away from a target that already has an ID.
        established = [t for t in self.tracks if t.state in (State.CONFIRMED, State.LOST)]
        tentative = [t for t in self.tracks if t.state is State.TENTATIVE]
        missed, free = self._match(established, strong_boxes, strong_scores, cfg.min_iou)

        # Pass 2 (the improvement): a target that was visible in the last frame but got no
        # strong detection may be partly hidden. Its weak detection can keep the ID alive.
        # Lost targets are left out: their prediction has drifted, so a weak box near it is
        # more likely to be noise. Weak boxes never start a new track.
        if cfg.second_pass:
            weak = (scores >= cfg.low_score) & (scores < cfg.high_score)
            visible = [t for t in missed if t.state is State.CONFIRMED]
            already_lost = [t for t in missed if t.state is State.LOST]
            still_missed, _ = self._match(visible, boxes[weak], scores[weak], cfg.second_min_iou)
            missed = still_missed + already_lost

        # Pass 3: tentative tracks get what is left of the strong detections.
        left_boxes, left_scores = strong_boxes[free], strong_scores[free]
        missed_tentative, free = self._match(tentative, left_boxes, left_scores, cfg.min_iou)

        for track in missed + missed_tentative:
            track.mark_missed(cfg.max_lost_seconds, elapsed)

        for i in free:
            if left_scores[i] >= cfg.new_track_score:
                self.tracks.append(Track(self._next_id, left_boxes[i], left_scores[i], cfg.confirm_hits))
                self._next_id += 1

        self.tracks = [t for t in self.tracks if t.state is not State.DELETED]
        return [TrackOutput(t.id, t.box, t.score) for t in self.tracks if t.state is State.CONFIRMED]

    def _match(
        self, tracks: list[Track], boxes: np.ndarray, scores: np.ndarray, min_iou: float
    ) -> tuple[list[Track], list[int]]:
        """Match, update the matched tracks, and return (missed tracks, unused box indexes)."""
        matches, missed, free = associate(tracks, boxes, min_iou, self.config.gate)
        for t, d in matches:
            tracks[t].mark_matched(boxes[d], scores[d])
        return [tracks[i] for i in missed], free
