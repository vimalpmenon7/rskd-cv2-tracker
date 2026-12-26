"""Check the downloaded MOT17 files: sizes, frame counts, box scaling and frame alignment.

    python scripts/prepare_mot17.py

Alignment check: the left and right sides of a ground-truth box should lie on a person's
outline, where the picture has strong edges. That is measured for frame offsets from -3 to +3,
and the best offset should be 0.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.mot17 import load_detections, load_ground_truth, load_split

OFFSETS = range(-3, 4)


def box_edge_strength(gray: np.ndarray, boxes: np.ndarray) -> float:
    """Mean gradient across the left and right sides of the boxes. High when boxes fit people."""
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    values = []
    for x1, y1, x2, y2 in boxes.astype(int):
        y1, y2 = max(y1, 0), min(y2, gray.shape[0])
        for x in (x1, x2):
            if 2 <= x < gray.shape[1] - 2 and y2 - y1 > 10:
                values.append(gx[y1:y2, x - 1:x + 2].mean())
    return float(np.mean(values)) if values else 0.0


def check(seq) -> None:
    detections, gt = load_detections(seq), load_ground_truth(seq)
    scores = np.concatenate([s for _, s in detections.values()])
    print(f"\n{seq.full_name} ({seq.camera} camera): {seq.width}x{seq.height}, {seq.fps:g} FPS, {seq.length} frames")
    print(f"  detections: {len(scores)}, scores {scores.min():.3f} to {scores.max():.3f}, "
          f"share below 0.5: {np.mean(scores < 0.5):.1%}")
    print(f"  ground truth: {len(gt)} boxes, {len(np.unique(gt[:, 1]))} people")
    if gt[:, 0].max() > seq.length or gt[:, 0].min() < 1:
        sys.exit("ERROR: ground-truth frame numbers fall outside the sequence")
    if not seq.video.exists():
        print("  video: not downloaded")
        return
    capture = cv2.VideoCapture(str(seq.video))
    width, height = int(capture.get(3)), int(capture.get(4))
    scale = np.array([width / seq.width, height / seq.height] * 2)
    totals, frames = {o: [] for o in OFFSETS}, 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frames += 1
        if frames % 10 == 0:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            for o in OFFSETS:
                boxes = gt[(gt[:, 0] == frames + o) & (gt[:, 6] > 0.5)][:, 2:6] * scale
                if len(boxes):
                    totals[o].append(box_edge_strength(gray, boxes))
    if frames == 0:
        sys.exit(f"ERROR: {seq.video} cannot be decoded. Delete it and download it again.")
    strength = {o: np.mean(v) for o, v in totals.items()}
    best = max(strength, key=strength.get)
    print(f"  video: {width}x{height}, {frames} frames, box scale {scale[0]:.3f} x {scale[1]:.3f}")
    print("  edge strength by frame offset: " + ", ".join(f"{o:+d}: {v:.2f}" for o, v in strength.items()))
    print(f"  best alignment offset: {best:+d}" + ("" if best == 0 and frames == seq.length else "  <-- CHECK THIS"))


if __name__ == "__main__":
    for part in ("tuning", "test"):
        for sequence in load_split(part):
            check(sequence)
