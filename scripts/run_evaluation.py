"""Run the baseline and the improved tracker, then score both with TrackEval.

    python scripts/run_evaluation.py --part test

Writes results/<part>/: MOT result files, TrackEval's raw output, summary.json and table.md.
"""

import argparse
import json
import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.mot17 import ROOT, load_detections, load_split, run_tracker, write_results
from evaluation.scoring import score
from tracker import BASELINE, IMPROVED

VERSIONS = {"Baseline": BASELINE, "With improvement": IMPROVED}
TIMING_RUNS = 3


def machine() -> dict:
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        names = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
        cpu = names[0] if names else cpu
    memory = "unknown"
    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        memory = f"{os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 2**30:.1f} GB"
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "memory": memory,
            "os": platform.platform(), "python": platform.python_version(), "numpy": np.__version__}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["tuning", "test"], default="test")
    args = parser.parse_args()

    sequences = load_split(args.part)
    out = ROOT / "results" / args.part
    out.mkdir(parents=True, exist_ok=True)
    summary = {"machine": machine(), "versions": {}}
    lines = ["| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |", "|---|---|---|---|---|---|"]
    raw = []
    for version, config in VERSIONS.items():
        folder = version.lower().replace(" ", "_")
        ms = {}
        for seq in sequences:
            detections = load_detections(seq)
            runs = [run_tracker(seq, config, detections) for _ in range(TIMING_RUNS)]
            write_results(runs[0][0], out / folder / f"{seq.full_name}.txt")
            ms[seq.name] = 1000 * min(seconds for _, seconds in runs) / seq.length
        scores, log = score(out, folder, sequences)
        raw.append(log)
        for seq in sequences:
            s = scores[seq.name]
            s["tracker_ms_per_frame"] = round(ms[seq.name], 3)
            lines.append(f"| {version} | {seq.camera} camera ({seq.name}) | {s['HOTA']:.2f} | {s['IDF1']:.2f} | "
                         f"{s['MOTA']:.2f} | {s['IDSW']} |")
        summary["versions"][version] = {"config": asdict(config), "sequences": scores}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    (out / "trackeval_output.txt").write_text("\n".join(raw))
    print("\n".join(lines))
    for version, v in summary["versions"].items():
        for name, s in v["sequences"].items():
            print(f"{version:17s} {name}  AssA {s['AssA']:.2f}  DetA {s['DetA']:.2f}  FP {s['FP']}  FN {s['FN']}  "
                  f"Frag {s['Frag']}  tracker {s['tracker_ms_per_frame']:.2f} ms/frame")


if __name__ == "__main__":
    main()
