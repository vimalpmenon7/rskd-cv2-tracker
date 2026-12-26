# How the parameters were chosen

Only MOT17-02 and MOT17-05 were used. `scripts/tune.py` cannot load the test sequences. Settings are
ranked by mean IDF1 over the two sequences, with HOTA as the tie-breaker. Full grids are in
[`results/tuning/`](../results/tuning).

| Step | Settings tried | What it showed on the tuning pair |
|---|---|---|
| 1. Coarse baseline | 216 | Best mean IDF1 48.24. It took the largest `min_iou` (0.3) and `max_lost_seconds` (2.0) on offer. The Mahalanobis gate made no difference to the best settings, so it keeps its 95% default. |
| 2. Finer baseline | 72 | `confirm_hits=1` scored about 0.5 IDF1 higher than 2 (49.25 against 48.74), but it shows every one-frame false alarm as a new ID. I kept 2 and took the best setting with it. |
| 3. Second pass | 16 | Baseline values frozen. `low_score=0.05` was clearly best (49.76 against at most 48.94 for higher limits). `second_min_iou` hardly matters. |

| Parameter | Value | Set in step |
|---|---|---|
| `high_score`, `new_track_score` | 0.6 | 2 |
| `min_iou` | 0.4 | 2 |
| `gate` | 9.4877 | default |
| `confirm_hits` | 2 | 2, by judgement |
| `max_lost_seconds` | 3.0 | 2 |
| `low_score` | 0.05 | 3 |
| `second_min_iou` | 0.5 | 3 |

**Limits of this method.** Differences between the top settings are around 0.1 IDF1, too small to call
one of them truly better on two sequences. `max_lost_seconds=3.0` and `low_score=0.05` are at the edge
of what was tried; 0.05 is also the lowest score in the FRCNN files.

## Which detector for the app

I compared the two smallest YOLOX models on the tuning videos: every 8th frame, score at least 0.5, IoU at least 0.5, and only
labelled people who are at least 30% visible. This is a rough check, not an official metric.

| Model | People found, 02 | Boxes that matched a person, 02 | People found, 05 | Boxes that matched a person, 05 | Time per frame |
|---|---|---|---|---|---|
| YOLOX-nano | 30.6% | 74.3% | 76.4% | 81.2% | 11 ms |
| YOLOX-tiny | 32.2% | 86.4% | 81.2% | 81.0% | 27 ms |
