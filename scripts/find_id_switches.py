"""Find real ID switches of the improved tracker on the test sequences.

    python scripts/find_id_switches.py                     # list every switch
    python scripts/find_id_switches.py --draw MOT17-11 120 1   # picture for GT person 1 at frame 120

A switch is counted the way MOTA counts it: a labelled person is matched (IoU >= 0.5) to a
different track ID than the last time that person was matched. A track that only ends is not
a switch.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.mot17 import ROOT, Sequence, load_ground_truth, load_split
from tracker.association import iou_matrix

RESULTS = ROOT / "results" / "test" / "with_improvement"
WHITE, GREEN, ORANGE = (255, 255, 255), (80, 220, 80), (0, 150, 255)


def load_tracks(seq: Sequence) -> np.ndarray:
    """Rows of [frame, id, x1, y1, x2, y2] from the result file that was scored."""
    path = RESULTS / f"{seq.full_name}.txt"
    if not path.exists():
        sys.exit(f"ERROR: {path} is missing. Run: python scripts/run_evaluation.py --part test")
    rows = np.loadtxt(path, delimiter=",", ndmin=2)[:, :6]
    rows[:, 4:6] += rows[:, 2:4]
    return rows


def find_switches(gt: np.ndarray, tracks: np.ndarray, length: int) -> tuple[list[dict], list[tuple[int, bool]]]:
    """Return (switches, gaps). A gap is (frames without a match, whether the ID was the same after it)."""
    last: dict[int, tuple[int, int]] = {}  # GT person -> (track ID, frame) of the last match
    previous: dict[int, int] = {}          # the same, but only for the frame just before
    switches, gaps = [], []
    for frame in range(1, length + 1):
        g, t = gt[gt[:, 0] == frame], tracks[tracks[:, 0] == frame]
        current = {}
        if len(g) and len(t):
            iou = iou_matrix(g[:, 2:6], t[:, 2:6])
            # Like the official metric, keep a pairing from the previous frame if it still fits.
            keep = np.array([[previous.get(int(a)) == int(b) for b in t[:, 1]] for a in g[:, 1]])
            value = np.where(iou >= 0.5, 1000.0 * keep + iou, 0.0)
            for r, c in zip(*linear_sum_assignment(-value)):
                if value[r, c] > 0:
                    current[int(g[r, 1])] = int(t[c, 1])
        for person, track in current.items():
            if person in last and frame - last[person][1] > 1:
                gaps.append((frame - last[person][1] - 1, last[person][0] == track))
            if person in last and last[person][0] != track:
                visibility = gt[(gt[:, 1] == person) & (gt[:, 0] > last[person][1]) & (gt[:, 0] <= frame), 6]
                switches.append({"person": person, "old": last[person][0], "new": track, "before": last[person][1],
                                 "after": frame, "min_visibility": float(visibility.min()),
                                 "new_seen_before": bool(np.any((tracks[:, 1] == track) & (tracks[:, 0] < frame)))})
            last[person] = (track, frame)
        previous = current
    return switches, gaps


def read_frame(seq: Sequence, number: int) -> np.ndarray:
    """Frame `number` counted from 1. Read in order, because seeking in WebM is not exact."""
    capture = cv2.VideoCapture(str(seq.video))
    for _ in range(number):
        ok, image = capture.read()
        if not ok:
            sys.exit(f"ERROR: frame {number} of {seq.video} cannot be read")
    return image


def panel(seq: Sequence, gt, tracks, switch: dict, frame: int, window, title: str) -> np.ndarray:
    """Crop around the person, with the labelled box in white and the tracker's boxes in colour."""
    image = read_frame(seq, frame)
    sx, sy = image.shape[1] / seq.width, image.shape[0] / seq.height
    x0, y0, x1, y1 = window
    crop = image[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]
    zoom = 640 / crop.shape[1]
    crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)

    def draw(box, colour, label, thickness, below=False):
        a = (int((box[0] - x0) * sx * zoom), int((box[1] - y0) * sy * zoom))
        b = (int((box[2] - x0) * sx * zoom), int((box[3] - y0) * sy * zoom))
        cv2.rectangle(crop, a, b, colour, thickness)
        if not (0 <= a[0] < crop.shape[1] and 0 <= a[1] < crop.shape[0]):
            return  # corner is outside the crop, so a label here would point at nothing
        y = min(b[1] - 6, crop.shape[0] - 6) if below else max(a[1] - 6, 16)
        cv2.putText(crop, label, (max(a[0], 2), y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(crop, label, (max(a[0], 2), y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)

    for row in tracks[tracks[:, 0] == frame]:
        involved = int(row[1]) in (switch["old"], switch["new"])
        draw(row[2:6], ORANGE if involved else GREEN, f"ID {int(row[1])}", 3 if involved else 1)
    for row in gt[(gt[:, 0] == frame) & (gt[:, 1] == switch["person"])]:
        draw(row[2:6], WHITE, f"GT person {switch['person']}", 2, below=True)
    header = np.zeros((34, crop.shape[1], 3), np.uint8)
    cv2.putText(header, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
    return np.vstack([header, crop])


def picture(seq: Sequence, gt, tracks, switch: dict) -> np.ndarray:
    """Three panels: last correct frame, the middle of the gap, and the first frame with the new ID."""
    before, after = switch["before"], switch["after"]
    frames = [(before, f"{seq.name} frame {before}: before, ID {switch['old']}")]
    if after - before > 1:
        middle = (before + after) // 2
        frames.append((middle, f"frame {middle}: between"))
    frames.append((after, f"frame {after}: after, ID {switch['new']}"))
    own = gt[(gt[:, 1] == switch["person"]) & (gt[:, 0] >= before) & (gt[:, 0] <= after)][:, 2:6]
    x0, y0, x1, y1 = own[:, 0].min(), own[:, 1].min(), own[:, 2].max(), own[:, 3].max()
    side = max((x1 - x0) * 2.2, (y1 - y0) * 1.3)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = min(side, seq.width, seq.height)
    left = np.clip(cx - side / 2, 0, seq.width - side)
    top = np.clip(cy - side / 2, 0, seq.height - side)
    window = (left, top, left + side, top + side)
    panels = [panel(seq, gt, tracks, switch, f, window, title) for f, title in frames]
    height = min(p.shape[0] for p in panels)
    gap = np.full((height, 8, 3), 255, np.uint8)
    parts = [panels[0][:height]]
    for p in panels[1:]:
        parts += [gap, p[:height]]
    return np.hstack(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draw", nargs=3, metavar=("SEQUENCE", "FRAME", "PERSON"),
                        help="draw one switch; FRAME is the 'after' frame from the list")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "id_switch.png")
    args = parser.parse_args()
    for seq in load_split("test"):
        if args.draw and seq.name != args.draw[0]:
            continue
        gt, tracks = load_ground_truth(seq), load_tracks(seq)
        switches, gaps = find_switches(gt, tracks, seq.length)
        if args.draw:
            wanted = [s for s in switches if s["after"] == int(args.draw[1]) and s["person"] == int(args.draw[2])]
            if not wanted:
                sys.exit("ERROR: no such switch. Run without --draw to list them.")
            args.out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.out), picture(seq, gt, tracks, wanted[0]))
            print(f"saved {args.out}: {wanted[0]}")
            return
        print(f"\n{seq.name}: {len(switches)} switches")
        for s in switches:
            kind = "took an existing ID" if s["new_seen_before"] else "got a new ID"
            print(f"  person {s['person']:3d}: ID {s['old']} -> {s['new']}, frames {s['before']} -> {s['after']}, "
                  f"lowest visibility {s['min_visibility']:.2f}, {kind}")
        print("  Same ID after a gap, by gap length:")
        for low, high in ((0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 1e9)):
            kept = [same for frames, same in gaps if low <= frames / seq.fps < high]
            label = f"{low:g} to {high:g} s" if high < 1e9 else f"over {low:g} s"
            print(f"    {label:12s} {sum(kept)} of {len(kept)}")


if __name__ == "__main__":
    main()
