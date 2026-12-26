"""Grid search on the TUNING sequences only. The test sequences are never loaded here.

    python scripts/tune.py baseline      # step 1: coarse search for the baseline
    python scripts/tune.py refine        # step 2: finer search around the best coarse values
    python scripts/tune.py improvement   # step 3: baseline values frozen, tune only the second pass

Settings are ranked by mean IDF1 over the two sequences, because IDF1 measures how long a
target keeps one correct ID. HOTA breaks ties. The chosen values are then written by hand
into tracker/config.py.
"""

import csv
import itertools
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one process per core already
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.mot17 import ROOT, load_detections, load_split, run_tracker, write_results
from evaluation.scoring import score
from tracker import BASELINE, IMPROVED

GRIDS = {
    "baseline": {
        "high_score": [0.3, 0.5, 0.7, 0.9],
        "min_iou": [0.1, 0.2, 0.3],
        "gate": [9.4877, 13.2767, 1e9],  # chi-square 95%, 99%, and no gate
        "confirm_hits": [2, 3],
        "max_lost_seconds": [0.5, 1.0, 2.0],
    },
    # Step 1 preferred the largest min_iou and max_lost_seconds it was offered, so step 2 looks
    # further that way. The gate made no difference there and keeps its 95% default.
    "refine": {
        "high_score": [0.6, 0.7, 0.8],
        "min_iou": [0.25, 0.3, 0.4, 0.5],
        "confirm_hits": [1, 2],
        "max_lost_seconds": [1.5, 2.0, 3.0],
    },
    "improvement": {
        "low_score": [0.05, 0.1, 0.2, 0.3],
        "second_min_iou": [0.2, 0.3, 0.5, 0.7],
    },
}


def evaluate(job: tuple[str, dict]) -> dict:
    step, values = job
    values = dict(values)
    if step != "improvement":
        values["new_track_score"] = values["high_score"]
    config = replace(IMPROVED if step == "improvement" else BASELINE, **values)
    sequences = load_split("tuning")
    with tempfile.TemporaryDirectory() as folder:
        for seq in sequences:
            rows, _ = run_tracker(seq, config, load_detections(seq))
            write_results(rows, Path(folder) / "run" / f"{seq.full_name}.txt")
        scores, _ = score(Path(folder), "run", sequences)
    result = {k: v for k, v in values.items() if k != "new_track_score"}
    for metric in ("IDF1", "HOTA", "MOTA", "IDSW"):
        result[f"mean_{metric}"] = round(float(np.mean([s[metric] for s in scores.values()])), 3)
    for name, s in scores.items():
        result[f"{name}_IDF1"] = round(s["IDF1"], 3)
    return result


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in GRIDS:
        sys.exit(__doc__)
    step = sys.argv[1]
    grid = GRIDS[step]
    jobs = [(step, dict(zip(grid, combo))) for combo in itertools.product(*grid.values())]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(evaluate, jobs))
    results.sort(key=lambda r: (r["mean_IDF1"], r["mean_HOTA"]), reverse=True)
    out = ROOT / "results" / "tuning" / f"grid_{step}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(results)} settings tried, saved to {out.relative_to(ROOT)}. Best five:")
    for r in results[:5]:
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
