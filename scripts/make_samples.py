"""Make the clips in samples/ from OpenCV's public sample video vtest.avi.

    python scripts/make_samples.py path/to/vtest.avi

vtest.avi: https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi
"""

import math
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg

OUT = Path(__file__).resolve().parents[1] / "samples"
FPS = 10


def encoder(name: str, width: int, height: int) -> subprocess.Popen:
    return subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "26",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT / name)], stdin=subprocess.PIPE)


def main(source: str) -> None:
    OUT.mkdir(exist_ok=True)
    capture = cv2.VideoCapture(source)
    still, moving, too_long = (encoder("still_camera.mp4", 768, 576), encoder("moving_camera.mp4", 576, 432),
                               encoder("too_long.mp4", 384, 288))
    for i in range(25 * FPS):
        ok, image = capture.read()
        if not ok:
            sys.exit(f"ERROR: could not read 25 seconds from {source}")
        too_long.stdin.write(cv2.resize(image, (384, 288)).tobytes())
        if i < 15 * FPS:
            still.stdin.write(image.tobytes())
            # A smaller window that sways across the frame acts like a camera on a small boat.
            t = i / FPS
            x = round(96 + 80 * math.sin(2 * math.pi * t / 5))
            y = round(72 + 30 * math.sin(2 * math.pi * t / 3) + 10 * math.sin(2 * math.pi * t / 0.9))
            moving.stdin.write(image[y:y + 432, x:x + 576].tobytes())
    for process in (still, moving, too_long):
        process.stdin.close()
        process.wait()
    (OUT / "not_a_video.mp4").write_text("This is a text file with a video's name.\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
