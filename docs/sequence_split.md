# Sequence split

This file was committed before any tracker code existed, so before any parameter was
tuned and before any score was seen. The scripts read the same split from
[`configs/sequences.json`](../configs/sequences.json).

| Purpose | Still camera | Moving camera |
|---|---|---|
| Tuning | MOT17-02 | MOT17-05 |
| Test | MOT17-04 | MOT17-11 |

## Why these four

- The task brief lists 02, 04 and 09 as still and 05, 10, 11 and 13 as moving, and it asks
  for a moving camera in each pair.
- Still pair: 02 and 04 are different street scenes, so a setting that only suits one view
  should show up as a drop on the test sequence.
- Moving pair: 05 and 11 are both filmed by a camera carried through pedestrians.
- 09, 10 and 13 are not used, so there is unseen data left for a later check.

## Rules

1. Only MOT17-02 and MOT17-05 may be used to choose parameters.
2. MOT17-04 and MOT17-11 are scored with frozen parameters.
3. The split does not change after a test result has been seen.
4. If a file is missing, the evaluation stops with an error. It never swaps in another sequence.
5. Detections come from the `-FRCNN` folders only.
