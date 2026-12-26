"""Fetch the pretrained YOLOX-tiny weights and check that the file is intact.

Source: https://github.com/Megvii-BaseDetection/YOLOX (Apache-2.0), official 0.1.1rc0 release.
Run `python -m detector.model_loader` to download ahead of time.
"""

import hashlib
import logging
import os
import urllib.request
from pathlib import Path

log = logging.getLogger("detector")

MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
MODEL_SHA256 = "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"
MODEL_PATH = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "models")) / "yolox_tiny.onnx"


class ModelError(RuntimeError):
    """The detector weights are missing or damaged and could not be fetched."""


def is_intact(path: Path) -> bool:
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA256


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Return a verified model file, downloading it (20 MB) if it is missing or damaged."""
    if is_intact(path):
        log.info("model ready: %s", path)
        return path
    log.info("model missing or damaged, downloading %s", MODEL_URL)
    part = path.with_suffix(".part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            part.write_bytes(response.read())
    except OSError as error:  # URLError and timeouts are OSErrors too
        raise ModelError(f"Could not download the detector model from {MODEL_URL}: {error}") from error
    if not is_intact(part):
        part.unlink()
        raise ModelError("The downloaded detector model failed its checksum. Check the network and restart.")
    part.replace(path)
    log.info("model downloaded: %s", path)
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ensure_model()
