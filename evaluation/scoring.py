"""Score result files with the official TrackEval code."""

import contextlib
import io
import sys
from pathlib import Path

import numpy as np

from .mot17 import DATA, Sequence


def _import_trackeval():
    if not (DATA / "TrackEval").exists():
        raise FileNotFoundError("data/TrackEval is missing. Run: python scripts/download_data.py")
    # TrackEval still uses np.float, np.int and np.bool, which NumPy removed. They were only
    # other names for the Python types, so restoring them does not change any score.
    for alias, original in (("float", float), ("int", int), ("bool", bool)):
        if alias not in np.__dict__:
            setattr(np, alias, original)
    if str(DATA / "TrackEval") not in sys.path:
        sys.path.insert(0, str(DATA / "TrackEval"))
    import trackeval
    return trackeval


def score(results_dir: Path, version: str, sequences: list[Sequence]) -> tuple[dict, str]:
    """Score results_dir/<version>/<sequence>.txt.

    Returns {sequence name: {HOTA, IDF1, MOTA, IDSW, ...}} and TrackEval's own printed output.
    """
    trackeval = _import_trackeval()
    evaluator = trackeval.Evaluator({
        "USE_PARALLEL": False, "BREAK_ON_ERROR": True, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
        "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False, "OUTPUT_EMPTY_CLASSES": False,
    })
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": str(sequences[0].folder.parent), "TRACKERS_FOLDER": str(results_dir),
        "TRACKERS_TO_EVAL": [version], "TRACKER_SUB_FOLDER": "", "SKIP_SPLIT_FOL": True, "BENCHMARK": "MOT17",
        "CLASSES_TO_EVAL": ["pedestrian"], "SEQ_INFO": {s.full_name: s.length for s in sequences},
        "PRINT_CONFIG": False,
    })
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
        quiet = {"PRINT_CONFIG": False, "THRESHOLD": 0.5}
        metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(quiet), trackeval.metrics.Identity(quiet)]
        results, _ = evaluator.evaluate([dataset], metrics)
    per_sequence = results["MotChallenge2DBox"][version]
    summary = {}
    for seq in sequences:
        r = per_sequence[seq.full_name]["pedestrian"]
        summary[seq.name] = {
            "HOTA": 100 * float(np.mean(r["HOTA"]["HOTA"])),
            "IDF1": 100 * float(r["Identity"]["IDF1"]),
            "MOTA": 100 * float(r["CLEAR"]["MOTA"]),
            "IDSW": int(r["CLEAR"]["IDSW"]),
            "AssA": 100 * float(np.mean(r["HOTA"]["AssA"])),
            "DetA": 100 * float(np.mean(r["HOTA"]["DetA"])),
            "FP": int(r["CLEAR"]["CLR_FP"]),
            "FN": int(r["CLEAR"]["CLR_FN"]),
            "Frag": int(r["CLEAR"]["Frag"]),
        }
    return summary, log.getvalue()
