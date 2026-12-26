# Submission packet

Everything the form asks for. The deadline is 26 December 2026, 11:59 PM IST. The form link is in your email and is
deliberately not in this repository.

## A. Repository link

`https://github.com/YOUR_USERNAME/rskd-cv2-tracker` (placeholder: create it with [docs/publish_repository.md](docs/publish_repository.md))

## B. Final commit ID

A file cannot contain the ID of the commit it is part of. After your last push, run `git rev-parse HEAD` and paste the result.

## C. Walkthrough video link

Placeholder: paste your unlisted YouTube link. Script: [docs/video_walkthrough_script.md](docs/video_walkthrough_script.md)

## D. Five scaling answers

### 1. Crowded scene

Building the matching matrix grows fastest, because every track is compared with every detection: 20 × 20 = 400 pairs becomes 500 × 500 = 250,000, which is 625 times more. My timings per frame, for 20 and then 500 targets:

- IoU matrix: 0.08 to 14.2 ms (187×)
- Hungarian: 0.009 to 1.5 ms (164×)
- Mahalanobis gate: 0.37 to 19.2 ms (52×)
- Kalman predict: 0.30 to 5.6 ms (19×)
- Whole update: 1.6 to 55.7 ms (34×)

Hungarian is O(n³) in the worst case, but gating leaves few real choices, so it stays small. At 30 FPS the budget is 33 ms, so 500 targets do not fit.

I would change, in order:

1. Run the gate and Kalman steps as array operations, not a Python loop over tracks.
2. Put boxes in a coarse grid and compare only neighbours. With about 10 neighbours each (my assumption), 250,000 pairs become 5,000, 50 times fewer.
3. Solve each separate cluster on its own.

**Cost:** more code, and a grid size to choose. If cells are too small, a fast target leaves its neighbourhood and loses its ID.

### 2. Many streams

40 × 15 = 600 frames per second. Tracking takes about 2 ms per frame, so 600 × 2 = 1.2 s of work per second, just over one core. YOLOX-tiny reaches 46 FPS on my four cores, so detection is 600 / 46 = 13 times too slow. This machine carries about 3 cameras.

**Shared or batched:** decoding workers, resizing and detection. Frames from different cameras can share a GPU batch, because detection has no memory. My ONNX file is fixed at batch 1, so I would re-export it.

**In order per camera:** predict, match, update. Each camera keeps its own `Tracker` object.

**Isolation:** each camera has a queue holding only its newest frame. The batcher takes what is ready, waits at most 10 ms, and never waits for one particular camera. A slow camera loses its own frames, not other cameras' time. Dropped frames are safe because `Tracker.update` accepts the real elapsed time.

**Cost:** batching adds up to 10 ms. Detecting at 5 FPS (200 in total) saves two thirds of the work, but larger jumps between frames mean more switches.

**Proof:** replay 40 recordings, make one stall, and check the others' 95th-percentile delay.

### 3. Uneven frames

**Already handled:** `Tracker.update` accepts elapsed seconds, and prediction, process noise and `max_lost_seconds` use it. I added this after per-frame counting split my 10 FPS swaying clip into 35 IDs instead of 16.

**What breaks:**

- `min_iou = 0.4`. A person 40 pixels wide moving 60 px/s shifts 4 pixels at 15 FPS (IoU 0.82) but 30 pixels at 2 FPS (IoU 0.14). Until the speed is learned, nothing matches.
- `confirm_hits = 2` takes 0.07 s at 15 FPS but 0.5 s at 2 FPS.
- The second pass trusts "seen last frame", which may be 0.5 s ago.

**Rewrite:**

- Use capture timestamps, not arrival times.
- Below 5 FPS, replace the IoU limit with centre distance and the Mahalanobis gate, which widens with elapsed time.
- Confirm on 2 hits within 0.5 s, or one above 0.9.
- Allow the second pass only within 0.2 s of the last match.

**Late frames:** hold frames 150 ms and sort by timestamp. Drop anything older than the last processed frame.

**Cost:** 150 ms delay, and wider gates cause more wrong matches in crowds. I would tune on MOT17-02 and 05 with frames removed at random.

### 4. Same vessel, two cameras

My product does not do this today.

**Each camera sends**, per confirmed track, 5 times a second: camera ID, track ID, capture time, position on the water plane with uncertainty, velocity, score and a small appearance vector. At about 1 KB, 20 tracks need 100 KB/s, and no video.

**Position:** pixels from two cameras cannot be compared. Each camera needs a calibrated mapping from the box's bottom centre to the water plane. On a rolling boat it also needs the IMU.

**Matching:** a central service reuses my association step with a new cost: distance on the water plane plus appearance distance. A pair must agree for 2 seconds before sharing a global ID.

**Clocks:** at 10 m/s, half a second is a 5 m error, enough to swap two close vessels. Sync with NTP or GPS, then measure the rest: slide one camera's tracks from -1 to +1 s and keep the offset with the smallest distance over many vessels. Predict both tracks to one common time, and widen the uncertainty by speed × clock error.

**Cost:** calibration at every site, a 2-second delay for shared IDs, and a wrong merge spoils both cameras.

### 5. Air-gapped site

**Save:** per target and frame, the box, score, track ID, IoU, gate value, matching pass and version. At 20 targets, 15 FPS and 100 bytes, that is 30 KB/s or 2.6 GB a day, kept 14 days. When an operator presses "ID swapped", also save 10 seconds of encrypted video on site.

**Review:** a named, cleared person on site labels each clip as missed detection, drift or wrong match. Only counts and numeric logs leave, after site approval.

**First suspect:** rain lowers scores, and my second pass accepts scores down to 0.05. In my tests a box scoring 0.09 caused a real switch.

**Deliver:** a signed Docker image on approved media, with a checksum. My image already contains the model, so it runs offline. The old image stays loaded, so rollback is one command.

**Prove:** rain clips are labelled *before* the fix arrives. Old and new versions run on them on site, and on dry clips to catch harm. Only IDF1 and switch counts are exported. The new version then runs silently beside the old for a week.

**Cost:** reviewer hours, about 37 GB of disk for logs, and days per fix instead of minutes.

## E. Checklist

Done:

- [x] README complete, with the results table
- [x] Sequence split committed before tuning
- [x] Baseline and improvement measured with TrackEval
- [x] Three real ID switches with images
- [x] Docker Compose build and API checked from a fresh clone (see the caveat in [FINAL_AUDIT.md](FINAL_AUDIT.md))
- [x] Five scaling answers ready
- [x] AI assistance disclosed

For you to do:

- [ ] `docker compose up --build` works on your laptop
- [ ] Repository pushed
- [ ] Video recorded, uploaded as unlisted, and opened in a private window
- [ ] Repository made public
- [ ] Final commit ID checked against GitHub
- [ ] Form submitted
