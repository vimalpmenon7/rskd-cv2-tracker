"""Read MOT17 files and run the tracker over their ready-made detections."""

import configparser
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tracker import Tracker, TrackerConfig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@dataclass(frozen=True)
class Sequence:
    name: str       # e.g. MOT17-04
    camera: str     # still or moving
    folder: Path
    fps: float
    length: int
    width: int
    height: int

    @property
    def full_name(self) -> str:
        return f"{self.name}-FRCNN"

    @property
    def video(self) -> Path:
        return DATA / "videos" / f"{self.full_name}-raw.webm"


def load_split(part: str) -> list[Sequence]:
    """part is 'tuning' or 'test'."""
    split = json.loads((ROOT / "configs/sequences.json").read_text())
    return [load_sequence(e["sequence"], e["camera"]) for e in split[part]]


def load_sequence(name: str, camera: str) -> Sequence:
    found = sorted((DATA / "MOT17").rglob(f"{name}-FRCNN/seqinfo.ini"))
    if not found:
        raise FileNotFoundError(f"{name}-FRCNN is not in {DATA / 'MOT17'}. Run: python scripts/download_data.py")
    folder = found[0].parent
    for needed in ("gt/gt.txt", "det/det.txt"):
        if not (folder / needed).exists():
            raise FileNotFoundError(f"{folder / needed} is missing. Delete data/MOT17 and download it again.")
    ini = configparser.ConfigParser()
    ini.read(found[0])
    s = ini["Sequence"]
    return Sequence(name, camera, folder, s.getfloat("frameRate"), s.getint("seqLength"),
                    s.getint("imWidth"), s.getint("imHeight"))


def load_detections(seq: Sequence) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """frame number (from 1) -> (boxes as x1 y1 x2 y2, scores). MOT stores x, y, width, height."""
    rows = np.loadtxt(seq.folder / "det/det.txt", delimiter=",", ndmin=2)
    result = {}
    for frame in range(1, seq.length + 1):
        r = rows[rows[:, 0] == frame]
        boxes = r[:, 2:6].copy()
        boxes[:, 2:] += boxes[:, :2]
        result[frame] = (boxes, r[:, 6])
    return result


def load_ground_truth(seq: Sequence) -> np.ndarray:
    """Rows of [frame, id, x1, y1, x2, y2, visibility] for the pedestrians that are scored."""
    rows = np.loadtxt(seq.folder / "gt/gt.txt", delimiter=",", ndmin=2)
    rows = rows[(rows[:, 6] == 1) & (rows[:, 7] == 1)]  # scored, and class 1 = pedestrian
    out = rows[:, [0, 1, 2, 3, 4, 5, 8]].copy()
    out[:, 4:6] += out[:, 2:4]
    return out


def run_tracker(seq: Sequence, config: TrackerConfig, detections=None) -> tuple[np.ndarray, float]:
    """Return rows of [frame, id, x1, y1, x2, y2, score] and the seconds spent in the tracker."""
    detections = detections or load_detections(seq)
    tracker = Tracker(config, fps=seq.fps)
    rows, seconds = [], 0.0
    for frame in range(1, seq.length + 1):
        boxes, scores = detections[frame]
        start = time.perf_counter()
        outputs = tracker.update(boxes, scores)
        seconds += time.perf_counter() - start
        rows += [[frame, o.id, *o.box, o.score] for o in outputs]
    return np.array(rows).reshape(-1, 7), seconds


def write_results(rows: np.ndarray, path: Path) -> None:
    """MOTChallenge format: frame, id, x, y, width, height, score, -1, -1, -1"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for frame, tid, x1, y1, x2, y2, score in rows:
            f.write(f"{int(frame)},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{score:.4f},-1,-1,-1\n")
