"""Background jobs: one worker thread takes clips from a queue, one at a time.

One at a time is deliberate. The detector already uses every CPU core, so two clips at once
would both run at half speed and use twice the memory. Jobs live in memory, so a restart
forgets them.
"""

import logging
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .video import Clip, track_clip

log = logging.getLogger("service")

MAX_WAITING = 5      # more uploads than this get a "busy" answer
KEEP_FINISHED = 20   # older results are deleted to save disk space


@dataclass
class Job:
    id: str
    folder: Path
    total_frames: int
    status: str = "queued"  # queued -> processing -> done | failed
    frames_done: int = 0
    error: str | None = None
    result: dict = field(default_factory=dict)

    @property
    def output(self) -> Path:
        return self.folder / "annotated.mp4"


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tracking")

    def new_folder(self) -> tuple[str, Path]:
        job_id = uuid.uuid4().hex
        folder = self.root / job_id
        folder.mkdir(parents=True)
        return job_id, folder

    def is_full(self) -> bool:
        with self.lock:
            return sum(j.status in ("queued", "processing") for j in self.jobs.values()) > MAX_WAITING

    def get(self, job_id: str) -> Job | None:
        with self.lock:
            return self.jobs.get(job_id)

    def submit(self, job_id: str, clip: Clip, detector) -> Job:
        job = Job(job_id, clip.path.parent, clip.frames)
        with self.lock:
            self.jobs[job_id] = job
            finished = [j for j in self.jobs.values() if j.status in ("done", "failed")]
            for old in finished[:-KEEP_FINISHED]:
                del self.jobs[old.id]
                shutil.rmtree(old.folder, ignore_errors=True)
        self.worker.submit(self._run, job, clip, detector)
        return job

    def _run(self, job: Job, clip: Clip, detector) -> None:
        job.status = "processing"

        def on_progress(frames: int) -> None:
            job.frames_done = frames

        try:
            job.result = track_clip(clip, detector, job.output, on_progress)
            job.status = "done"
        except Exception:
            log.exception("job %s failed", job.id)
            job.error = "Tracking stopped because of an internal error. Please try again or use another clip."
            job.status = "failed"
        finally:
            clip.path.unlink(missing_ok=True)  # the original upload is no longer needed
