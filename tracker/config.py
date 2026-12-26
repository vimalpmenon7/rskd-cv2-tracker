"""Every number that changes tracker behaviour lives here."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class TrackerConfig:
    # --- which detections are used ---
    high_score: float = 0.5        # first pass uses detections scoring at least this
    new_track_score: float = 0.5   # a new ID may only start from a detection this strong

    # --- first pass matching ---
    min_iou: float = 0.2           # pairs overlapping less than this can never match
    gate: float = 9.4877           # chi-square 95% limit for 4 measured values

    # --- track lifecycle ---
    confirm_hits: int = 3          # matches in a row before an ID is shown
    max_lost_seconds: float = 1.0  # how long a hidden target keeps its ID

    # --- the improvement: second pass over weak detections ---
    second_pass: bool = False
    low_score: float = 0.1         # weak detections score in [low_score, high_score)
    second_min_iou: float = 0.5    # stricter, because a weak box is less trustworthy


BASELINE = TrackerConfig()
# The only difference from the baseline is the second pass.
IMPROVED = replace(BASELINE, second_pass=True)

# Used for uploaded videos. The detector there is YOLOX-tiny, whose scores are spread
# differently from the MOT17 FRCNN scores, so the score limits are set separately. These are
# common defaults checked by eye. They were not tuned against ground truth.
APP = replace(IMPROVED, high_score=0.5, new_track_score=0.6, low_score=0.1)
