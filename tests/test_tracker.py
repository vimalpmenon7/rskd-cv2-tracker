"""Tracker behaviour on small hand-made scenes. Run with: python -m pytest tests"""

from dataclasses import replace

import numpy as np
import pytest

from tracker import BASELINE, IMPROVED, Tracker
from tracker.association import FORBIDDEN, associate, cost_matrix, iou_matrix, solve
from tracker.track import State, Track

CFG = replace(BASELINE, high_score=0.5, new_track_score=0.5, min_iou=0.2, confirm_hits=3, max_lost_seconds=1.0)
CFG2 = replace(CFG, second_pass=True, low_score=0.1, second_min_iou=0.5)


def person(x, y=100.0, w=40.0, h=100.0):
    return [x, y, x + w, y + h]


def step(tracker, boxes, scores=None):
    return tracker.update(np.array(boxes).reshape(-1, 4), np.array(scores if scores is not None else [0.9] * len(boxes)))


def walk(tracker, frames, start=0.0, speed=3.0):
    """Walk one person to the right; return the outputs and the next x position."""
    out = []
    for i in range(frames):
        out = step(tracker, [person(start + speed * i)])
    return out, start + speed * frames


def test_iou_values():
    iou = iou_matrix(np.array([[0, 0, 10, 10.0]]), np.array([[0, 0, 10, 10.0], [5, 0, 15, 10], [20, 20, 30, 30]]))
    assert iou[0] == pytest.approx([1.0, 1 / 3, 0.0])


def test_new_track_is_shown_only_after_confirmation():
    t = Tracker(CFG)
    assert step(t, [person(0)]) == []
    assert step(t, [person(3)]) == []
    assert [o.id for o in step(t, [person(6)])] == [1]


def test_one_frame_false_alarm_never_gets_shown():
    t = Tracker(CFG)
    step(t, [person(0)])
    step(t, [])
    assert t.tracks == []


def test_id_is_stable_for_a_moving_target():
    t = Tracker(CFG)
    ids = {o.id for i in range(60) for o in step(t, [person(5.0 * i)])}
    assert ids == {1}


def test_detections_go_to_the_right_tracks_in_any_order():
    t = Tracker(CFG)
    for i in range(5):
        step(t, [person(0 + i), person(300 - i)])
    before = {o.id: o.box[0] for o in step(t, [person(5), person(295)])}
    after = {o.id: o.box[0] for o in step(t, [person(294), person(6)])}  # order swapped
    for track_id, x in before.items():
        assert after[track_id] == pytest.approx(x, abs=5)


def test_short_occlusion_keeps_the_id():
    t = Tracker(CFG, fps=30)
    _, x = walk(t, 20)
    for i in range(15):  # hidden for half a second while still walking
        assert step(t, []) == []
    assert t.tracks[0].state is State.LOST
    assert [o.id for o in step(t, [person(x + 3.0 * 15)])] == [1]


def test_two_second_occlusion_gets_a_new_id_with_a_one_second_limit():
    t = Tracker(CFG, fps=30)
    _, x = walk(t, 20)
    for _ in range(60):
        step(t, [])
    assert t.tracks == []
    out, _ = walk(t, 3, start=x + 180)
    assert out[0].id != 1


def test_frame_rate_does_not_change_the_result():
    """The same walk filmed at 10 and at 30 FPS keeps one ID through a half-second gap."""
    for fps in (10, 30):
        t = Tracker(CFG, fps=fps)
        for i in range(2 * fps):
            step(t, [person(90.0 * i / fps)])
        for _ in range(fps // 2):
            step(t, [])
        assert [o.id for o in step(t, [person(90.0 * 2.5)])] == [1]


def test_uneven_frame_times_are_used():
    # Five regular frames first: until the speed is known, a 0.5 s jump cannot be bridged.
    t = Tracker(CFG)
    now = 0.0
    for gap in [0.1] * 5 + [0.5, 0.07, 0.3, 0.1, 0.5, 0.2] * 3:  # 2 to 15 FPS
        now += gap
        out = t.update(np.array([person(60.0 * now)]), np.array([0.9]), elapsed=gap)
    assert [o.id for o in out] == [1]


def test_expiry_happens_exactly_after_the_limit():
    t = Tracker(CFG, fps=30)
    walk(t, 10)
    for _ in range(30):
        step(t, [])
    assert len(t.tracks) == 1
    step(t, [])
    assert t.tracks == []


def test_competing_detections_use_the_best_total_not_the_greedy_choice():
    # Greedy takes 0.1 first and is left with 0.9 (total 1.0). The best total is 0.5.
    cost = np.array([[0.1, 0.2], [0.3, 0.9]])
    assert solve(cost) == [(0, 1), (1, 0)]


def test_two_detections_one_track_keeps_the_closer_one():
    t = Tracker(CFG)
    _, x = walk(t, 10)
    out = step(t, [person(x + 15), person(x)])
    assert out[0].id == 1 and out[0].box[0] == pytest.approx(x, abs=3)


def test_impossible_pairs_are_never_matched():
    track = Track(1, np.array(person(0)), 0.9, 1)
    track.predict(1 / 30)
    boxes = np.array([person(500)])
    assert cost_matrix([track], boxes, 0.2, 9.4877)[0, 0] == FORBIDDEN
    assert associate([track], boxes, 0.2, 9.4877) == ([], [0], [0])


def test_mahalanobis_gate_blocks_an_overlapping_but_implausible_box():
    track = Track(1, np.array(person(0)), 0.9, 1)
    for _ in range(20):
        track.predict(1 / 30)
        track.mark_matched(np.array(person(0)), 0.9)
    track.predict(1 / 30)
    half_height = np.array([person(0, h=50)])  # IoU 0.5, but people do not shrink in one frame
    assert iou_matrix(track.box[None], half_height)[0, 0] > 0.4
    assert associate([track], half_height, 0.2, 9.4877)[0] == []


def test_empty_and_degenerate_input():
    t = Tracker(CFG)
    assert step(t, []) == []
    assert step(t, [[10, 10, 10, 50]]) == []  # zero width
    assert t.tracks == []


def test_second_pass_keeps_a_target_whose_score_drops():
    for cfg, expected in ((CFG, []), (CFG2, [1])):
        t = Tracker(cfg)
        _, x = walk(t, 10)
        assert [o.id for o in step(t, [person(x)], [0.3])] == expected


def test_weak_detection_never_starts_a_track():
    t = Tracker(CFG2)
    for _ in range(10):
        step(t, [person(0)], [0.3])
    assert t.tracks == []


def test_weak_detection_does_not_revive_a_lost_track():
    t = Tracker(CFG2)
    _, x = walk(t, 10)
    step(t, [])
    assert step(t, [person(x + 3)], [0.3]) == []
    assert t.tracks[0].state is State.LOST


def test_improvement_differs_from_baseline_only_in_the_second_pass():
    assert replace(IMPROVED, second_pass=False) == replace(BASELINE, low_score=IMPROVED.low_score, second_min_iou=IMPROVED.second_min_iou)
