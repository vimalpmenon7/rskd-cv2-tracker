"""Time each tracker step for 20 to 500 targets. The numbers are used in the scaling answers.

    python scripts/benchmark_scaling.py

Targets move in straight lines on a canvas that grows with the count, so the density stays
that of a normal street. Every target is detected in every frame, with small position noise.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scipy.optimize import linear_sum_assignment

from evaluation.mot17 import ROOT
from tracker import IMPROVED, Tracker
from tracker import kalman_filter as kf
from tracker.association import FORBIDDEN, iou_matrix
from tracker.track import to_measurement

FRAMES = 40


def timed(function):
    start = time.perf_counter()
    result = function()
    return result, 1000 * (time.perf_counter() - start)


def run(count: int) -> dict:
    rng = np.random.default_rng(0)
    side = 200 * np.sqrt(count)
    position = rng.uniform(0, side, (count, 2))
    velocity = rng.normal(0, 2, (count, 2))
    size = np.array([40.0, 100.0])
    tracker = Tracker(IMPROVED)
    samples = {k: [] for k in ("predict", "iou", "gate", "hungarian", "whole_update")}
    for frame in range(FRAMES):
        position += velocity
        corner = position + rng.normal(0, 1, position.shape)
        boxes = np.hstack([corner, corner + size])
        if frame >= 5:
            # Repeat each step on a copy of the state, then let the real update run.
            tracks = tracker.tracks
            states = [(t.mean.copy(), t.cov.copy()) for t in tracks]
            predicted, ms = timed(lambda: [kf.predict(m, c, 1.0) for m, c in states])
            samples["predict"].append(ms)
            track_boxes = np.array([t.box for t in tracks])
            iou, ms = timed(lambda: iou_matrix(track_boxes, boxes))
            samples["iou"].append(ms)
            measurements = np.array([to_measurement(b) for b in boxes])
            distance, ms = timed(lambda: np.array([kf.squared_mahalanobis(m, c, measurements) for m, c in predicted]))
            samples["gate"].append(ms)
            cost = np.where((iou < IMPROVED.min_iou) | (distance > IMPROVED.gate), FORBIDDEN, 1 - iou)
            _, ms = timed(lambda: linear_sum_assignment(cost))
            samples["hungarian"].append(ms)
        _, ms = timed(lambda: tracker.update(boxes, np.full(count, 0.95)))
        if frame >= 5:
            samples["whole_update"].append(ms)
    return {k: round(float(np.median(v)), 3) for k, v in samples.items()}


if __name__ == "__main__":
    results = {n: run(n) for n in (20, 50, 100, 200, 500)}
    names = list(results[20])
    print("targets  " + "  ".join(f"{n:>12s}" for n in names) + "   (median ms per frame)")
    for n, r in results.items():
        print(f"{n:7d}  " + "  ".join(f"{r[k]:12.3f}" for k in names))
    print("500/20   " + "  ".join(f"{results[500][k] / results[20][k]:11.1f}x" for k in names))
    out = ROOT / "results" / "scaling_benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
