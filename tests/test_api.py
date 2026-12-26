"""API behaviour with a fake detector, so the tests need no model and no dataset."""

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from service import main


class FakeDetector:
    """Reports the bright rectangle that make_video draws."""

    def __call__(self, image):
        ys, xs = np.where(image[:, :, 1] > 128)
        if len(xs) == 0:
            return np.empty((0, 4)), np.empty(0)
        return np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], float), np.array([0.9])


class BrokenDetector:
    def __call__(self, image):
        raise ValueError("boom")


def make_video(path, seconds, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(int(seconds * fps)):
        image = np.zeros((240, 320, 3), np.uint8)
        x = 10 + i % 200
        cv2.rectangle(image, (x, 60), (x + 40, 160), (255, 255, 255), -1)
        writer.write(image)
    writer.release()
    return path


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "load_detector", lambda: None)
    monkeypatch.setattr(main.status, "detector", FakeDetector())
    with TestClient(main.app) as c:
        yield c


def upload(client, path, name=None):
    with open(path, "rb") as f:
        return client.post("/track", files={"file": (name or path.name, f)})


def wait(client, job_id):
    for _ in range(200):
        body = client.get(f"/track/{job_id}").json()
        assert 0 <= body["progress"] <= 100
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.05)
    pytest.fail("job did not finish")


def test_health(client):
    body = client.get("/health").json()
    assert body["ready"] is True and body["tracker_version"] == "1.0.0"


def test_not_ready_gives_503(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main.status, "detector", None)
    assert client.get("/health").json()["ready"] is False
    assert upload(client, make_video(tmp_path / "a.mp4", 1)).status_code == 503


def test_valid_clip_from_upload_to_result(client, tmp_path):
    response = upload(client, make_video(tmp_path / "a.mp4", 3))
    assert response.status_code == 202
    body = wait(client, response.json()["job_id"])
    assert body["status"] == "done" and body["progress"] == 100 and body["frames_processed"] == 30
    # Confirmation takes three frames, so the ID first shows on frame index 2 (0.2 s).
    assert body["tracks"] == [{"id": 1, "first_seen": 0.2, "last_seen": 2.9, "frames_visible": 28}]
    video = client.get(body["video_url"])
    assert video.headers["content-type"] == "video/mp4"
    (tmp_path / "out.mp4").write_bytes(video.content)
    assert cv2.VideoCapture(str(tmp_path / "out.mp4")).get(cv2.CAP_PROP_FRAME_COUNT) == 30


def test_clip_over_20_seconds_is_rejected(client, tmp_path):
    response = upload(client, make_video(tmp_path / "long.mp4", 25))
    assert response.status_code == 422 and "25.0 seconds" in response.json()["detail"]


def test_exactly_20_seconds_is_accepted(client, tmp_path):
    assert upload(client, make_video(tmp_path / "ok.mp4", 20)).status_code == 202


def test_file_that_is_not_a_video(client, tmp_path):
    fake = tmp_path / "fake.mp4"
    fake.write_text("this is only text")
    response = upload(client, fake)
    assert response.status_code == 422 and "could not be read as a video" in response.json()["detail"]


def test_empty_file(client, tmp_path):
    empty = tmp_path / "empty.mp4"
    empty.touch()
    assert upload(client, empty).status_code == 422


def test_unsupported_extension(client, tmp_path):
    response = upload(client, make_video(tmp_path / "a.mp4", 1), name="notes.txt")
    assert response.status_code == 415 and ".mp4" in response.json()["detail"]


def test_missing_file_field(client):
    assert client.post("/track").status_code == 422


def test_unknown_job(client):
    assert client.get("/track/nope").status_code == 404
    assert client.get("/track/nope/video").status_code == 404


def test_crash_while_tracking_is_reported_not_hidden(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main.status, "detector", BrokenDetector())
    job_id = upload(client, make_video(tmp_path / "a.mp4", 1)).json()["job_id"]
    body = wait(client, job_id)
    assert body["status"] == "failed" and "boom" not in body["error"]
    assert client.get(f"/track/{job_id}/video").status_code == 409
