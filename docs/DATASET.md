# Getting the data

Nothing from MOT17 is stored in this repository except the cropped evidence images. To fetch what the scripts need (about 41 MB):

```bash
python scripts/download_data.py              # or --no-videos: labels and TrackEval only, enough for scoring
python -m detector.model_loader              # 20 MB detector, needed by the next check
python scripts/prepare_mot17.py              # checks sizes, frame counts, box scale and alignment
```

| What | From | Goes to |
|---|---|---|
| Labels and FRCNN detections | `motchallenge.net/data/MOT17Labels.zip` | `data/MOT17/` (only the `-FRCNN` folders) |
| Preview videos 02, 04, 05, 11 | `motchallenge.net/sequenceVideos/` | `data/videos/` |
| TrackEval, fixed commit `12c8791` | `github.com/JonathonLuiten/TrackEval` | `data/TrackEval/` |

`data/` is ignored by Git. The 5.9 GB image set is never downloaded.

**What the check found:** every video has as many frames as `seqinfo.ini` says, and the labels line up with the video frames.
The previews of 02, 04 and 11 are 960x540 while their labels are for 1920x1080, so boxes are scaled by 0.5 when drawn.
MOT17-05 is 640x480 in both. Scoring needs no video, only the label files.

Frames are numbered from 1, and boxes are stored as left, top, width, height.
