# Keep the ID: tracking from a moving camera

Upload a clip of people walking (up to 20 seconds) and get it back with a box and a lasting ID on each person,
plus a list of when each ID was first and last seen. The matching logic is written in this repository. It is
scored on MOT17 pedestrian video, with a still and a moving camera.

## Run it

```bash
docker compose up --build
```

Open <http://localhost:8080>. The first build downloads about 300 MB, including the 20 MB detector. It needs no GPU.
To use another port: `PORT=9000 docker compose up --build`. Sample clips, including two bad inputs, are in [`samples/`](samples).

```bash
curl -F file=@samples/still_camera.mp4 http://localhost:8080/track       # {"job_id":"8e64...", ...}
curl http://localhost:8080/track/JOB_ID                                  # progress, then video_url and tracks
curl -o tracked.mp4 http://localhost:8080/track/JOB_ID/video
curl http://localhost:8080/health                                        # tracker version and readiness
```

A finished job lists its tracks like this: `{"id": 2, "first_seen": 0.2, "last_seen": 9.2, "frames_visible": 73}`.

## How it works

```
browser ─► gateway (nginx, :8080) ─┬─► web: the page
                                   └─► api: check clip ─► queue ─► YOLOX-tiny ─► tracker ─► H.264 video
```

For each frame, [`tracker/tracker.py`](tracker/tracker.py):

1. **Predicts** where each target will be, with a constant-velocity Kalman filter that uses real elapsed time.
2. **Scores** each target-detection pair by 1 - IoU, and forbids pairs with IoU under 0.4 or outside the 95% Mahalanobis gate.
3. **Matches** them one to one with the Hungarian algorithm. Targets that already have an ID choose first.
4. **Second pass (the improvement):** targets seen in the last frame but still unmatched may take a weak detection (score 0.05 to 0.6). Weak detections never start an ID.
5. **Starts and ends tracks:** an ID is shown after 2 matches in a row and kept for 3 seconds without one.

All settings are in [`tracker/config.py`](tracker/config.py). Uploaded videos use slightly different ones (`APP`), because the detector is different.

## Results

Tuned on MOT17-02 and 05, tested on 04 and 11. The [split](docs/sequence_split.md) was committed before any tracker code, and [tuning](docs/tuning.md) never read the test sequences.

| Version | Sequence | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|
| Baseline | still camera (MOT17-04) | 54.61 | 64.56 | 53.68 | 31 |
| Baseline | moving camera (MOT17-11) | 52.08 | 59.36 | 56.33 | 56 |
| With improvement | still camera (MOT17-04) | 53.81 | 63.39 | 54.07 | 30 |
| With improvement | moving camera (MOT17-11) | 51.84 | 58.75 | 56.74 | 54 |

Scored with TrackEval on a cloud machine with 4 cores of an Intel Xeon at 2.1 GHz and 16 GB of memory, no GPU.

**The improvement did not help identity.** IDF1 matters most here, because it measures how much of the time a person has
one correct ID. It rose on the tuning pair (+0.2 and +1.8) but fell on both test sequences (-1.2 and -0.6). The second pass did what it is meant to do
at the box level: fewer missed boxes, so MOTA rose slightly. But there are only about 0.5 weak detections per frame to recover, and a
badly placed one can spoil the motion estimate. One such box, scoring 0.09, split one person on MOT17-04 into two IDs. That alone lost 354 correctly identified boxes, as many as the whole sequence lost on balance.
[Three ID switches are explained here](docs/id_switch_analysis.md), with frames.

**Hidden for two seconds?** The ID is kept for 3 seconds, but only returns if the prediction still overlaps the person. After gaps of 1 to 2 seconds
that worked 12 of 21 times with the still camera and 0 of 6 with the moving one.

## One decision and what it cost

I used YOLOX-tiny instead of the smaller YOLOX-nano. On the tuning videos it found more people at the same score limit (32% against 31% on
MOT17-02, 81% against 76% on MOT17-05), and on MOT17-02 more of its boxes were right (86% against 74%). The cost is speed: about 27 ms per frame instead of 11.
A 20-second clip at 30 FPS took 30 seconds to process. The tracker adds about 1 ms per frame, and the second pass under 0.5 ms.

## What still fails

- **Camera motion.** Predictions do not correct for it, so a jerk or a pan can swap IDs. This is what I would build next.
- **Similar targets crossing.** Nothing compares appearance, so an ID can pass to another person.
- **Small or distant people** are missed: the detector sees the frame at 416 pixels.
- **Uploaded videos are not scored.** The benchmark uses the MOT17 detections, not YOLOX.
- Jobs are kept in memory, run one at a time, and are lost on restart.

## Tests and evaluation

Needs Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest tests                               # 32 tests, no dataset needed (2 skip without TrackEval)
python scripts/download_data.py                      # 41 MB: MOT17 labels, 4 preview videos, TrackEval
python scripts/run_evaluation.py --part test         # reproduces the table above
```

More on the data: [docs/DATASET.md](docs/DATASET.md).

## Credits

- **AI:** Claude Code wrote most of the code and documents. Details: [docs/AI_USAGE.md](docs/AI_USAGE.md).
- **Ideas:** Kalman state and noise weights from DeepSORT (Wojke et al., 2017); second pass from ByteTrack (Zhang et al., 2022). No tracker code was copied.
- **Used as is:** [YOLOX-tiny](https://github.com/Megvii-BaseDetection/YOLOX) weights (Apache-2.0), SciPy's assignment solver, NumPy, OpenCV, ONNX Runtime, FastAPI, nginx, FFmpeg through imageio-ffmpeg, and [TrackEval](https://github.com/JonathonLuiten/TrackEval) for scoring.
- **Data:** [MOT17](https://motchallenge.net/data/MOT17/) (CC BY-NC-SA 3.0), used for scoring and the evidence images. Sample clips are cut from OpenCV's `vtest.avi`.
