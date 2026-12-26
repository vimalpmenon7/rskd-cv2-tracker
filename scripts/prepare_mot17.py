"""Check the downloaded MOT17 files: sizes, frame counts, box scaling and frame alignment.

    python scripts/prepare_mot17.py

Alignment check: the app's own person detector runs on every 10th video frame. Its boxes are
compared with the ground truth of frames -3 to +3 around it. If the video and the labels are
aligned, the overlap is best at offset 0. This needs the detector model (python -m
detector.model_loader), and the detector only checks the data here, it is not scored.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detector.model_loader import ensure_model
from detector.person_detector import PersonDetector
from evaluation.mot17 import load_detections, load_ground_truth, load_split
from tracker.association import iou_matrix

OFFSETS = range(-3, 4)


def overlap(found: np.ndarray, truth: np.ndarray) -> list[float]:
    """For each confidently detected person, the IoU with the best-fitting ground-truth box."""
    if len(found) == 0 or len(truth) == 0:
        return []
    best = iou_matrix(found, truth).max(axis=1)
    return list(best[best > 0.5])


def check(seq, detector) -> None:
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
            boxes, scores = detector(image)
            for o in OFFSETS:
                truth = gt[gt[:, 0] == frames + o][:, 2:6] * scale
                totals[o] += overlap(boxes[scores > 0.7], truth)
    if frames == 0:
        sys.exit(f"ERROR: {seq.video} cannot be decoded. Delete it and download it again.")
    fit = {o: np.mean(v) if v else 0.0 for o, v in totals.items()}
    best = max(fit, key=fit.get)
    print(f"  video: {width}x{height}, {frames} frames, box scale {scale[0]:.3f} x {scale[1]:.3f}")
    print("  mean IoU by frame offset: " + ", ".join(f"{o:+d}: {v:.3f}" for o, v in fit.items()))
    # Slow walkers overlap almost as well one frame off, so only a clear lead counts as a shift.
    aligned = fit[best] - fit[0] < 0.01 and frames == seq.length
    print("  aligned: yes" if aligned else f"  aligned: NO, best offset {best:+d}, {frames} video frames")


if __name__ == "__main__":
    person_detector = PersonDetector(ensure_model())
    for part in ("tuning", "test"):
        for sequence in load_split(part):
            check(sequence, person_detector)
