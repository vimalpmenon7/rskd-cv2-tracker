# Three ID switches, traced to the logic

All three come from the improved tracker on the test sequences, from the same result files that TrackEval
scored. `scripts/find_id_switches.py` finds 30 switches on MOT17-04 and 54 on MOT17-11, the same counts as
TrackEval. White box: labelled person. Orange: the two track IDs involved. Green: other tracks.

To redraw one: `python scripts/find_id_switches.py --draw MOT17-04 685 92` (sequence, "after" frame, person).

## 1. A weak box teaches the filter a wrong speed (MOT17-04, person 92, frames 642 to 685)

![ID 17 becomes ID 77](evidence/id_switch_1.png)

**What happened.** The person in the yellow shirt stands almost still. At frame 642 someone walks in front, and
the only detection left scores 0.09. The second pass accepts it because it overlaps the prediction by 0.81. But
the weak box is taller and lower, so the filter learns a downward speed of 1 pixel per frame. The target is then
lost, and for 40 frames the prediction slides down by about 40 pixels while the person does not move. When a
strong detection returns at 685, it overlaps the drifted prediction by about 0.3. That is under `min_iou` (0.4), so ID 77
is created.

**What the tracker got wrong.** The improvement caused this one: the baseline ignores the 0.09 box and keeps ID 17
for this person throughout. `mark_matched` in `tracker/track.py` trusts a weak box as much as a strong one.

**What would reduce it.** Give weak boxes more measurement noise, or let them keep the track alive without
changing its velocity. Slowing the velocity towards zero while a target is lost would also help.

## 2. The camera jerks and a stale track fits better (MOT17-11, person 28, frames 21 to 22)

![ID 7 becomes ID 8](evidence/id_switch_2.png)

**What happened.** The person is fully visible. Between these two frames the camera moves and they shift 14 pixels to
the right. Track 7 was barely moving, so its prediction overlaps the new box by only 0.41. Track 8 lost its own
target a few frames earlier, and its old prediction happens to lie where the person now is, with overlap 0.57. The
Hungarian step picks the lower cost and hands the person to track 8.

**What the tracker got wrong.** Pass 1 in `tracker/tracker.py` lets lost and visible tracks compete as equals, and
the motion model treats a camera jerk as if each person had moved.

**What would reduce it.** Estimate the camera shift between frames and move all predictions by it before matching.
Matching visible tracks before lost ones would also have prevented this switch.

## 3. Hidden for 0.6 seconds while the camera changes direction (MOT17-11, person 1, frames 744 to 762)

![ID 1 becomes ID 55](evidence/id_switch_3.png)

**What happened.** The person in the red shirt is drifting left in the picture at 8 pixels per frame when a passer-by covers
them. During the 17 hidden frames they stop drifting in the picture, but the filter keeps moving ID 1 left. When the person
reappears, ID 1's prediction overlaps them by 0.35, below the limit. Stale track 55 overlaps by 0.45 and takes the
detection. Later, ID 1 is reused for a different person (label 35), which is worse than a new ID.

**What the tracker got wrong.** The constant-velocity prediction in `tracker/kalman_filter.py` cannot tell camera
motion from walking, and nothing in the cost checks what the person looks like.

**What would reduce it.** Camera-motion correction for the drift, and an appearance check before a lost track may
take a detection: a red shirt would not match track 55's earlier target.

## The pattern

How often a person has the same ID after a gap, with the improved tracker:

| Gap | MOT17-04, still | MOT17-11, moving |
|---|---|---|
| under 0.5 s | 16 of 16 | 10 of 28 |
| 0.5 to 1 s | 23 of 27 | 2 of 12 |
| 1 to 2 s | 12 of 21 | 0 of 6 |
| 2 to 3 s | 2 of 6 | 0 of 2 |
| over 3 s | 0 of 13 | 0 of 4 |

With a still camera the prediction usually survives a second. With a moving camera it rarely does. So camera-motion
correction, not more detections, is the next thing to build.
