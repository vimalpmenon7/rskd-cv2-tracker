"""HTTP API of the tracking service."""

import logging
import os
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

import tracker
from detector.model_loader import ModelError, ensure_model
from detector.person_detector import PersonDetector

from .jobs import JobStore
from .video import MAX_SECONDS, InvalidClip, open_clip

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("service")

ALLOWED = {".mp4", ".webm", ".avi", ".mov", ".mkv"}
MAX_UPLOAD_MB = 200
JOBS_DIR = Path(os.environ.get("JOBS_DIR", Path(tempfile.gettempdir()) / "tracker-jobs"))


class DetectorStatus:
    """Loaded in the background, so /health can answer while the model is still downloading."""

    detector: PersonDetector | None = None
    message = "loading"


status = DetectorStatus()
store = JobStore(JOBS_DIR)


def load_detector() -> None:
    try:
        status.detector = PersonDetector(ensure_model())
        status.message = "ready"
    except ModelError as error:
        status.message = str(error)
    except Exception as error:
        log.exception("detector failed to load")
        status.message = f"The detector could not be loaded: {error}"
    log.info("detector: %s", status.message)


@asynccontextmanager
async def lifespan(app: FastAPI):
    shutil.rmtree(JOBS_DIR, ignore_errors=True)  # results of an earlier run are unreachable
    threading.Thread(target=load_detector, daemon=True).start()
    yield


app = FastAPI(title="Keep the ID tracker", version=tracker.__version__, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {
        "service": "keep-the-id-tracker",
        "tracker_version": tracker.__version__,
        "ready": status.detector is not None,
        "detector": {"model": "yolox_tiny", "ready": status.detector is not None, "message": status.message},
        "limits": {"max_seconds": MAX_SECONDS, "max_upload_mb": MAX_UPLOAD_MB, "formats": sorted(ALLOWED)},
    }


@app.post("/track", status_code=202)
def start_tracking(file: UploadFile) -> dict:
    """Check the clip, queue it and answer straight away with a job ID."""
    if status.detector is None:
        raise HTTPException(503, f"The detector is not ready yet: {status.message}")
    if store.is_full():
        raise HTTPException(429, "Too many clips are waiting. Please try again in a minute.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(415, f"'{suffix or 'no extension'}' is not supported. Use {', '.join(sorted(ALLOWED))}.")

    job_id, folder = store.new_folder()
    try:
        path = folder / f"input{suffix}"  # the user's file name is never used as a path
        save_upload(file, path)
        clip = open_clip(path)
    except (HTTPException, InvalidClip) as error:
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(error, InvalidClip):
            raise HTTPException(422, str(error)) from error
        raise
    job = store.submit(job_id, clip, status.detector)
    return {"job_id": job.id, "status": job.status, "status_url": f"/track/{job.id}"}


def save_upload(file: UploadFile, path: Path) -> None:
    size = 0
    with open(path, "wb") as out:
        while chunk := file.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1_000_000:
                raise HTTPException(413, f"The file is larger than {MAX_UPLOAD_MB} MB.")
            out.write(chunk)
    if size == 0:
        raise HTTPException(422, "The uploaded file is empty.")


def find_job(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "No job with this ID. It may have expired, or the service was restarted.")
    return job


@app.get("/track/{job_id}")
def job_status(job_id: str) -> dict:
    job = find_job(job_id)
    answer = {"job_id": job.id, "status": job.status, "frames_done": job.frames_done,
              "total_frames": job.total_frames}
    if job.status == "done":
        return answer | {"progress": 100, "video_url": f"/track/{job.id}/video"} | job.result
    # 100 is kept for "done", because the header's frame count can be slightly off.
    answer["progress"] = min(99, int(100 * job.frames_done / max(job.total_frames, 1)))
    if job.status == "failed":
        answer["error"] = job.error
    return answer


@app.get("/track/{job_id}/video")
def job_video(job_id: str) -> FileResponse:
    job = find_job(job_id)
    if job.status != "done":
        raise HTTPException(409, f"The video is not ready. Job status: {job.status}.")
    return FileResponse(job.output, media_type="video/mp4", filename=f"tracked-{job.id[:8]}.mp4",
                        content_disposition_type="inline")
