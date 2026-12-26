"""Check the scoring pipeline on a small made-up sequence with a known answer."""

import numpy as np
import pytest

from evaluation.mot17 import DATA, Sequence, write_results
from evaluation.scoring import score

pytestmark = pytest.mark.skipif(not (DATA / "TrackEval").exists(), reason="run scripts/download_data.py first")

LENGTH = 40


def make_sequence(root) -> tuple[Sequence, np.ndarray]:
    """Two people walking in parallel for 40 frames."""
    folder = root / "gt" / "MOT17-99-FRCNN"
    (folder / "gt").mkdir(parents=True)
    rows = []
    with open(folder / "gt/gt.txt", "w") as f:
        for frame in range(1, LENGTH + 1):
            for person, x0 in ((1, 0), (2, 400)):
                x, y, w, h = x0 + 3 * frame, 100, 40, 100
                f.write(f"{frame},{person},{x},{y},{w},{h},1,1,1.0\n")
                rows.append([frame, person, x, y, x + w, y + h, 0.9])
    return Sequence("MOT17-99", "still", folder, 30, LENGTH, 1920, 1080), np.array(rows, float)


def test_perfect_output_scores_100(tmp_path):
    seq, rows = make_sequence(tmp_path)
    write_results(rows, tmp_path / "out/run/MOT17-99-FRCNN.txt")
    s = score(tmp_path / "out", "run", [seq])[0]["MOT17-99"]
    assert (s["HOTA"], s["IDF1"], s["MOTA"], s["IDSW"]) == pytest.approx((100, 100, 100, 0))


def test_one_id_change_halfway_is_counted(tmp_path):
    seq, rows = make_sequence(tmp_path)
    rows[(rows[:, 1] == 1) & (rows[:, 0] > LENGTH / 2), 1] = 7
    write_results(rows, tmp_path / "out/run/MOT17-99-FRCNN.txt")
    s = score(tmp_path / "out", "run", [seq])[0]["MOT17-99"]
    assert s["IDSW"] == 1
    assert s["MOTA"] == pytest.approx(100 * (1 - 1 / 80))  # 1 error over 80 ground-truth boxes
    assert s["IDF1"] == pytest.approx(75)                  # person 1 keeps one ID for half the time
