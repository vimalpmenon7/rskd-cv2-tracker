"""Open an uploaded clip, run detector + tracker on it, and write the annotated video."""

import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from tracker import APP, Tracker, TrackOutput

MAX_SECONDS = 20.0
TOLERANCE = 0.5          # "20 second" clips from phones are often a few frames longer
MAX_OUTPUT_WIDTH = 1280  # larger videos are shrunk for playback; tracking uses the full frame


class InvalidClip(ValueError):
    """The upload cannot be tracked. The message is shown to the user as it is."""


@dataclass(frozen=True)
class Clip:
    path: Path
    fps: float
    frames: int
    width: int
    height: int

    @property
    def seconds(self) -> float:
        return self.frames / self.fps


def _measure(path: Path) -> tuple[float, int]:
    """Decode the clip to find its real FPS and frame count, for files whose header is no help
    (browser recordings often claim 1000 FPS or no length at all)."""
    capture = cv2.VideoCapture(str(path))
    frames, last_ms = 0, 0.0
    while capture.grab():
        frames += 1
        last_ms = max(last_ms, capture.get(cv2.CAP_PROP_POS_MSEC))
        if last_ms > 1000 * (MAX_SECONDS + TOLERANCE):
            break
    capture.release()
    fps = 1000 * (frames - 1) / last_ms if frames > 1 and last_ms > 0 else 30.0
    return fps, frames


def open_clip(path: Path) -> Clip:
    """Check that the file is a readable video of an allowed length."""
    capture = cv2.VideoCapture(str(path))
    ok, frame = capture.read() if capture.isOpened() else (False, None)
    fps, frames = capture.get(cv2.CAP_PROP_FPS), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if not ok:
        raise InvalidClip("This file could not be read as a video. It may be damaged or not a video at all.")
    if not 1 <= fps <= 120 or frames <= 0:
        fps, frames = _measure(path)
    height, width = frame.shape[:2]
    if min(width, height) < 64:
        raise InvalidClip(f"The video is too small ({width}x{height}). Each side must be at least 64 pixels.")
    clip = Clip(path, fps, frames, width, height)
    if clip.seconds > MAX_SECONDS + TOLERANCE:
        raise InvalidClip(f"The clip is {clip.seconds:.1f} seconds long. The limit is {MAX_SECONDS:.0f} seconds.")
    return clip


def colour(track_id: int) -> tuple[int, int, int]:
    """A steady, distinct BGR colour per ID. The web page uses the same formula."""
    hue = track_id * 47 % 180
    b, g, r = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw(image: np.ndarray, outputs: list[TrackOutput], scale: float) -> None:
    for o in outputs:
        x1, y1, x2, y2 = (int(round(v * scale)) for v in o.box)
        c = colour(o.id)
        cv2.rectangle(image, (x1, y1), (x2, y2), c, 2)
        label = f"ID {o.id}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1 - h - 8, 0)  # keep the label visible when the box touches the top edge
        cv2.rectangle(image, (x1, top), (x1 + w + 6, top + h + 8), c, -1)
        cv2.putText(image, label, (x1 + 3, top + h + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def _start_encoder(path: Path, width: int, height: int, fps: float) -> subprocess.Popen:
    """H.264 in MP4, which every current browser can play. OpenCV's own writer cannot make it."""
    return subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.4f}", "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )


def track_clip(clip: Clip, detector, output: Path, on_progress: Callable[[int], None]) -> dict:
    """Run the whole pipeline. One frame is in memory at a time."""
    started = time.perf_counter()
    scale = min(1.0, MAX_OUTPUT_WIDTH / clip.width)
    out_w, out_h = (int(clip.width * scale) // 2 * 2, int(clip.height * scale) // 2 * 2)  # H.264 needs even sizes
    tracker = Tracker(APP, fps=clip.fps)
    seen: dict[int, list[int]] = {}  # id -> [first frame, last frame, frames visible]
    detect_s = track_s = 0.0
    max_frames = int((MAX_SECONDS + TOLERANCE) * clip.fps) + 1  # in case the header understated the length

    capture = cv2.VideoCapture(str(clip.path))
    encoder = _start_encoder(output, out_w, out_h, clip.fps)
    frame = 0
    try:
        while frame < max_frames:
            ok, image = capture.read()
            if not ok:
                break
            t0 = time.perf_counter()
            boxes, scores = detector(image)
            t1 = time.perf_counter()
            outputs = tracker.update(boxes, scores)
            t2 = time.perf_counter()
            detect_s, track_s = detect_s + t1 - t0, track_s + t2 - t1
            for o in outputs:
                entry = seen.setdefault(o.id, [frame, frame, 0])
                entry[1] = frame
                entry[2] += 1
            canvas = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_AREA)
            draw(canvas, outputs, scale)
            encoder.stdin.write(canvas.tobytes())
            frame += 1
            on_progress(frame)
    finally:
        capture.release()
        encoder.stdin.close()
        encoder.wait()
    if frame == 0 or encoder.returncode != 0:
        raise RuntimeError("the annotated video could not be written")

    return {
        "tracks": [
            {"id": i, "first_seen": round(first / clip.fps, 2), "last_seen": round(last / clip.fps, 2),
             "frames_visible": n}
            for i, (first, last, n) in sorted(seen.items())
        ],
        "frames_processed": frame,
        "processing_seconds": round(time.perf_counter() - started, 2),
        "video": {"width": clip.width, "height": clip.height, "fps": round(clip.fps, 2),
                  "duration": round(frame / clip.fps, 2)},
        "timing_ms_per_frame": {"detector": round(1000 * detect_s / frame, 2),
                                "tracker": round(1000 * track_s / frame, 2)},
    }
