from datetime import datetime, timedelta

import numpy as np
import torch

from handwash.coach import final_faults, live_faults, next_step
from handwash.grader import Grader, HandCrop
from handwash.live import draw
from handwash.model import StepNet
from handwash.scoring import Rules, grade

HAND, NONE = np.array([[0.4, 0.4, 0.6, 0.6]], np.float32), np.zeros((0, 4), np.float32)


def grader(tmp_path, hand):
    net = StepNet(in_dim=8, d=8)
    (tmp_path / "m").mkdir()
    torch.save(dict(model=net.state_dict(), config=net.config), tmp_path / "m" / "model.pt")
    return Grader(tmp_path / "m" / "model.pt", Rules(), embed=lambda c: np.zeros((len(c), 8), np.float32), hands=hand)


def test_session_starts_and_ends_with_the_hands(tmp_path):
    shown = {"hand": False}
    g = grader(tmp_path, lambda rgb: HAND if shown["hand"] else NONE)
    t, out, f = datetime(2026, 1, 1).astimezone(), [], np.zeros((480, 640, 3), np.uint8)
    for i in range(300):
        shown["hand"] = 50 <= i < 200
        r = g.push(f, t + timedelta(seconds=i / 10))
        if r:
            out.append((i, r))
    assert len(out) == 1
    i, r = out[0]
    assert 200 < i < 240 and r.model_version == "m"
    length = datetime.fromisoformat(r.ended_at) - datetime.fromisoformat(r.started_at)
    assert 14 <= length.total_seconds() <= 16
    assert "frame" not in r.to_dict()


def test_a_passing_hand_is_not_a_rub(tmp_path):
    n = {"i": 0}
    g = grader(tmp_path, lambda rgb: HAND if 10 <= n["i"] < 25 else NONE)
    for n["i"] in range(100):
        assert g.push(np.zeros((240, 320, 3), np.uint8)) is None


def test_draw_every_state(tmp_path):
    f = np.zeros((480, 640, 3), np.uint8)
    bad = grade(np.zeros(50, int), np.ones(50, bool), Rules(), 10)
    for cur, last in ((None, None), (bad, None), (None, bad)):
        assert draw(f, cur, last, Rules(), 3).shape == (720, 1380, 3)


def test_crop_follows_hands_and_holds_when_they_vanish():
    c = HandCrop()
    assert np.allclose(c(NONE, 480, 640), [320, 240, 408])
    first = c(HAND, 480, 640)
    assert np.allclose(first[:2], [320, 240])
    far = HAND + np.array([0.3, 0, 0.3, 0], np.float32)
    for _ in range(20):
        moved = c(far, 480, 640)
    assert moved[0] > 500
    assert np.allclose(c(NONE, 480, 640), moved)


def codes(step, rub, **k):
    return [f.code for f in live_faults(np.array(step), np.array(rub, bool), k.pop("gone", 0), Rules(), 10, **k)]


def test_live_faults():
    assert codes([1] * 20, [1] * 20) == []
    assert codes([1] * 20, [1] * 20, gone=1.5) == ["hands_lost"]
    assert codes([1] * 20 + [0] * 15, [1] * 20 + [0] * 15) == ["paused"]
    assert codes([1] * 20 + [0] * 25, [1] * 45) == ["not_a_step"]
    assert codes([5] * 6 + [1] * 5, [1] * 11) == ["too_short"]
    assert codes([5] * 6 + [1] * 60, [1] * 66) == []            # the warning goes away after a while
    assert codes([5] * 6, [1] * 6) == []                        # still doing it
    assert codes([1] * 20, [1] * 20, brightness=10, hand_size=0.05) == ["too_dark", "too_far"]


def test_final_faults_and_next_step():
    r = grade(np.repeat([1, 2, 5], [30, 30, 6]), np.ones(66, bool), Rules(), 10)
    f = {x.step: x.code for x in final_faults(r, Rules())}
    assert f == {3: "missed", 4: "missed", 5: "too_short", 6: "missed", 7: "missed", None: "short_rub"}
    assert next_step(r, Rules()) == 3 and next_step(None, Rules()) == 1


def test_camera_size_change(tmp_path):
    g = grader(tmp_path, lambda rgb: HAND)
    for i in range(40):
        g.push(np.zeros((480, 640, 3) if i < 20 else (720, 1280, 3), np.uint8))
    assert g.on and g.recent[-1].shape == (240, 427, 3)


def test_movement_keeps_a_rub_going_when_hands_are_missed(tmp_path):
    from datetime import datetime, timedelta
    seen = {"hand": True}
    g = grader(tmp_path, lambda rgb: HAND if seen["hand"] else NONE)
    t, rng, out = datetime(2026, 1, 1).astimezone(), np.random.default_rng(0), []
    for i in range(200):
        seen["hand"] = i < 20                       # hand finder loses the hands after 2 s ...
        moving = i < 150                            # ... but the hands keep rubbing until 15 s
        f = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8) if moving else np.zeros((240, 320, 3), np.uint8)
        r = g.push(f, t + timedelta(seconds=i / 10))
        if r:
            out.append((i, r))
    assert len(out) == 1 and 150 <= out[0][0] <= 190 and out[0][1].duration_s >= 14
