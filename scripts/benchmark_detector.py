"""Measure how many frames per second the detector handles on this machine.

    python scripts/benchmark_detector.py path/to/clip.mp4

Compares one session using every core with one single-threaded session per core.
"""

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import cv2
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detector.model_loader import ensure_model
from detector.person_detector import PersonDetector

FRAMES = 60


def read_frames(path: str) -> list:
    capture = cv2.VideoCapture(path)
    frames = [capture.read()[1] for _ in range(FRAMES)]
    if any(f is None for f in frames):
        sys.exit(f"ERROR: {path} has fewer than {FRAMES} readable frames")
    return frames


def single_threaded(path: str, barrier) -> float:
    frames, detector = read_frames(path), PersonDetector(ensure_model())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    detector.session = ort.InferenceSession(str(ensure_model()), options, providers=["CPUExecutionProvider"])
    detector(frames[0])
    barrier.wait()  # start every process at the same moment
    start = time.perf_counter()
    for frame in frames:
        detector(frame)
    return time.perf_counter() - start


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    images, person_detector = read_frames(sys.argv[1]), PersonDetector(ensure_model())
    person_detector(images[0])
    begin = time.perf_counter()
    for image in images:
        person_detector(image)
    print(f"one session on all cores: {FRAMES / (time.perf_counter() - begin):.1f} FPS")
    cores = os.cpu_count()
    context = mp.get_context("spawn")
    with context.Manager() as manager, context.Pool(cores) as pool:
        shared = manager.Barrier(cores)
        seconds = pool.starmap(single_threaded, [(sys.argv[1], shared)] * cores, chunksize=1)
    print(f"{cores} single-threaded sessions: {cores * FRAMES / max(seconds):.1f} FPS in total")
