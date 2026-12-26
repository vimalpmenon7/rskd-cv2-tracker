"""Decide which detection belongs to which track.

1. Build a cost for every (track, detection) pair: 1 - IoU with the predicted box.
2. Forbid impossible pairs: too little overlap, or too far from the Kalman prediction.
3. Pick the one-to-one assignment with the lowest total cost (Hungarian algorithm).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import kalman_filter as kf
from .track import Track, to_measurement

FORBIDDEN = 1e5  # far above any real cost, which lies between 0 and 1


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in `a` (N x 4) with every box in `b` (M x 4)."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def cost_matrix(tracks: list[Track], boxes: np.ndarray, min_iou: float, gate: float) -> np.ndarray:
    iou = iou_matrix(np.array([t.box for t in tracks]), boxes)
    cost = 1.0 - iou
    cost[iou < min_iou] = FORBIDDEN

    measurements = np.array([to_measurement(b) for b in boxes])
    for row, track in enumerate(tracks):
        distance = kf.squared_mahalanobis(track.mean, track.cov, measurements)
        cost[row, distance > gate] = FORBIDDEN
    return cost


def solve(cost: np.ndarray) -> list[tuple[int, int]]:
    """Lowest-cost one-to-one pairs, with forbidden pairs dropped."""
    rows, cols = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] < FORBIDDEN]


def associate(
    tracks: list[Track], boxes: np.ndarray, min_iou: float, gate: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Return (matches, unmatched track indexes, unmatched detection indexes)."""
    if not tracks or len(boxes) == 0:
        return [], list(range(len(tracks))), list(range(len(boxes)))
    matches = solve(cost_matrix(tracks, boxes, min_iou, gate))
    used_tracks = {t for t, _ in matches}
    used_boxes = {d for _, d in matches}
    return (
        matches,
        [i for i in range(len(tracks)) if i not in used_tracks],
        [i for i in range(len(boxes)) if i not in used_boxes],
    )
