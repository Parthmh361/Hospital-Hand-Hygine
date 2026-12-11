import numpy as np
import pytest
import torch

from handwash.labels import (IGNORE, OTHER_OR_WRISTS, ZENODO_TO_OURS, consensus, mask_transitions,
                             parse_kaggle_name, strict_majority)
from handwash.model import StepNet, step_loss
from handwash.scoring import Rules, decode, grade, runs, smooth
from handwash.sources import Video, check_no_leak, metc_participant

FPS = 10


def test_faucet_is_never_wrists():
    assert ZENODO_TO_OURS[7] == 0 and list(ZENODO_TO_OURS[:7]) == [0, 1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("name,expect", [
    ("HandWash_001_A_11_G_01.mp4", ("001", 7, "01")),
    ("HandWash_025_A_01_G05.mp4", ("025", 1, "05")),
    ("HandWash_010_A_03_G_02.mp4", ("010", 2, "02"))])
def test_kaggle_names(name, expect):
    assert parse_kaggle_name(name) == expect


def test_majority_needs_more_than_half():
    v = np.array([[1, 1, 2], [1, 2, 2]])
    assert strict_majority(v, 8).tolist() == [1, IGNORE, 2]


def test_consensus_marks_unlabelled_wrists():
    codes = np.array([[0, 3, 0], [0, 3, 0]])
    wash = np.array([[0, 1, 1], [0, 1, 1]])
    step, active = consensus(codes, wash, wrists_labelled=False)
    assert step.tolist() == [0, 3, OTHER_OR_WRISTS] and active.tolist() == [0, 1, 1]
    assert consensus(codes, wash, wrists_labelled=True)[0].tolist() == [0, 3, 0]


def test_transition_margin():
    out = mask_transitions(np.array([1] * 5 + [2] * 5), 2)
    assert out.tolist() == [1, 1, 1, -1, -1, -1, -1, 2, 2, 2]


def test_metc_participants():
    assert metc_participant("2021-06-30_10-21-13-2-2_labots") == "2"
    assert metc_participant("2021-08-13_13-21-07-76-3") == "76"
    assert metc_participant("2021-06-30_09-50-42-13") == "1"
    assert metc_participant("2021-08-12_13-29-59-64+-2") == "64"


def test_split_leak_is_caught():
    a = Video("a", "pskus", None, "ICU", "test")
    b = Video("b", "pskus", None, "ICU", "train")
    with pytest.raises(ValueError):
        check_no_leak([a, b])


def test_model_shapes_and_partial_loss():
    net = StepNet(in_dim=16, d=8)
    s, a = net(torch.randn(2, 30, 16))
    assert s.shape == (2, 30, 8) and a.shape == (2, 30)
    cw, fw = torch.ones(8), torch.ones(1, 1)
    t = torch.tensor([[OTHER_OR_WRISTS]])

    def loss(cls):
        z = torch.full((1, 1, 8), -10.0)
        z[0, 0, cls] = 10.0
        return step_loss(z, t, cw, fw).item()
    assert loss(0) < 1e-3 and 1 < loss(7) < 5 < loss(4)     # wrists allowed, but at a cost
    assert step_loss(torch.randn(1, 1, 8), torch.tensor([[IGNORE]]), cw, fw).item() == 0


def prob(steps):
    return np.eye(8)[np.array(steps)] * 0.9 + 0.0125


def test_full_rub_passes():
    st = np.repeat(np.arange(1, 8), 3 * FPS)
    s, r = decode(prob(st), np.ones(len(st)), Rules(), FPS)
    res = grade(s, r, Rules(), FPS)
    assert res.passed and res.steps_covered == [1, 2, 3, 4, 5, 6, 7] and res.duration_s == 21


def test_demo_mistake_message():
    st = np.r_[np.repeat([1, 2, 3, 4], 25), np.repeat(7, 20)]
    s, r = decode(prob(st), np.ones(len(st)), Rules(), FPS)
    res = grade(s, r, Rules(), FPS)
    assert not res.passed and res.message == "Missed: thumbs, fingertips. 12 s of 20 s"


def test_interrupted_step_still_counts_but_flicker_does_not():
    st = np.zeros(100, int)
    st[10:18] = st[50:58] = 5
    st[80:82] = 6
    s, r = decode(prob(st), np.ones(100), Rules(smooth_s=0.1), FPS)
    res = grade(s, r, Rules(), FPS)
    assert 5 in res.steps_covered and res.per_step_seconds[6] == 0


def test_duration_only_profile_ignores_steps():
    rules = Rules(profile="duration_only")
    s, r = decode(prob(np.zeros(210, int)), np.ones(210), rules, FPS)
    assert grade(s, r, rules, FPS).passed


def test_no_hands_and_empty():
    s, r = decode(prob(np.ones(50, int)), np.zeros(50), Rules(), FPS)
    res = grade(s, r, Rules(), FPS)
    assert res.duration_s == 0 and not res.steps_covered
    s, r = decode(np.zeros((0, 8)), np.zeros(0), Rules(), FPS)
    assert not grade(s, r, Rules(), FPS).passed


def test_smooth_and_runs():
    assert np.allclose(smooth(np.ones(5), 3), 1)
    assert runs(np.array([1, 1, 2])) == [(1, 0, 2), (2, 2, 3)]


def test_disagreement_is_not_masked_twice():
    x = np.array([3] * 6 + [IGNORE] * 2 + [3] * 6)
    assert (mask_transitions(x, 3) == x).all()
    y = np.array([0] * 4 + [OTHER_OR_WRISTS] * 4)
    assert (mask_transitions(y, 2) == y).all()


def test_faucet_frames_are_certainly_not_wrists():
    codes, wash = np.zeros((2, 2), int), np.ones((2, 2), int)
    step, _ = consensus(codes, wash, False, faucet=np.array([[True, False], [False, False]]))
    assert step.tolist() == [0, OTHER_OR_WRISTS]


def test_crop_follows_motion():
    from handwash.extract import crop, track
    f = np.full((40, 240, 320, 3), 90, np.uint8)
    for i in range(40):
        x = 240 + 8 * (i % 2)
        f[i, 40:80, x:x + 40] = 220
    b = track(f, 0.6)
    assert b.shape == (40, 3) and np.abs(b[20, 0] - 264) < 30 and b[20, 1] < 95
    assert crop(f, b, np.random.default_rng(0)).shape == (40, 224, 224, 3)


def test_sampler_windows():
    from handwash.train import WINDOW, Sampler
    rng = np.random.default_rng(0)

    def vid(src, person, step):
        t = len(step)
        return dict(uid=person, source=src, group=person, person=person, emb=rng.normal(size=(2, t, 6)).astype(np.float16),
                    w=1.0, n_ann=2, step=np.array(step), active=np.ones(t, int))
    s = Sampler([vid("pskus", "a", [100] * 40 + [5] * 30), vid("kaggle", "k1", [7] * 80), vid("kaggle", "k1", [2] * 50)], rng)
    x, st, a, w, keep = s.batch(16)
    assert x.shape == (16, WINDOW, 6) and ((st != IGNORE) <= (keep > 0)).all()
    cw = s.class_weights(3)
    assert cw[7] > 0 and cw[4] == 0


def test_uncertain_recorder_frames_are_ignored(tmp_path):
    import json
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"class_scheme": "ours8", "uncertain_frames": [[2, 4]],
                             "labels": [{"code": 0 if i in (2, 3) else 7, "is_washing": 1} for i in range(8)]}))
    v = Video("c", "own", None, "p01", "train", [f], wrists_labelled=True)
    step, active, n = v.frame_labels(8, 0)
    assert step.tolist() == [7, 7, -1, -1, 7, 7, 7, 7] and n == 1 and active.all()


def test_unreadable_annotation_is_skipped(tmp_path):
    import json
    from handwash.sources import Video
    good, cut = tmp_path / "a.json", tmp_path / "b.json"
    good.write_text(json.dumps(dict(labels=[dict(code=1, is_washing=1)] * 10)))
    cut.write_text('{"labels": [{"code": 1, "is_wash')
    step, active, n = Video("x", "pskus", tmp_path / "x.mp4", "g", "train", [good, cut]).frame_labels(10, 0)
    assert n == 1 and (step == 1).all()


def test_unsure_frames_do_not_credit_a_step_and_flag_it():
    import numpy as np
    from handwash.coach import final_faults, live_faults
    from handwash.scoring import Calibration, Rules, decode_detail, grade
    cal = Calibration((0.0, 0.5, 0.8, 1.01), {c: (0.3, 0.6, 0.95) for c in range(1, 8)}, {c: 0.8 for c in range(1, 8)})
    p = np.zeros((60, 8))
    p[:30, 1] = 0.95                     # palm to palm, clearly
    p[30:, 4] = 0.6                      # backs of fingers, but not clearly
    p[:, 0] = 1 - p.max(1)
    step, rub, conf, sure, q = decode_detail(p, np.ones(60), Rules(smooth_s=0.1), 10, cal)
    assert sure[:30].all() and not sure[30:].any() and q[0] == 0.95 and q[-1] == 0.6
    r = grade(step, rub, Rules(), 10, sure=sure, quality=q)
    assert 1 in r.steps_covered and 4 in r.steps_improper and r.per_step_unclear[4] == 3.0
    assert "Not done properly: backs of fingers." in r.message and "Missed: back of hands" in r.message
    assert any(f.code == "improper" and "Interlock" in f.text for f in final_faults(r, Rules()))
    assert "unclear" in [f.code for f in live_faults(step, rub, 0, Rules(), 10, sure=sure)]
    assert Calibration.load(__import__("pathlib").Path("/nonexistent")) is None


def test_skeleton_features_ignore_rotation_and_mirror_matches():
    import numpy as np
    from handwash.skeleton import features, flip
    rng = np.random.default_rng(0)
    lm = np.zeros((1, 2, 21, 3), np.float32)
    lm[0, 0, :, :2] = rng.uniform(0.2, 0.4, (21, 2)); lm[0, 1, :, :2] = rng.uniform(0.5, 0.7, (21, 2))
    lm[..., 2] = rng.normal(0, 0.01, (1, 2, 21))
    lm[0, :, 9, :2] = lm[0, :, 0, :2] + [[0.02, -0.12], [-0.03, -0.1]]     # realistic hand size (wrist to knuckle)
    n = np.array([2])
    f = features(lm, n, aspect=1.0)
    # rotate the whole picture by 30 degrees about its centre: per-hand coordinates must not change
    a = np.deg2rad(30); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    rot = lm.copy(); rot[..., :2] = (lm[..., :2] - 0.5) @ R.T + 0.5
    assert np.allclose(features(rot, n, aspect=1.0)[:, :126], f[:, :126], atol=1e-4)
    # mirror the picture: hands swap order; flip() must predict the features of the mirror image
    mir = lm.copy(); mir[..., 0] = 1 - lm[..., 0]; mir = mir[:, ::-1]
    assert np.allclose(flip(f), features(mir, n, aspect=1.0), atol=1e-4)
    assert np.allclose(flip(flip(f)), f, atol=1e-5)


def test_easy_credits_a_close_second_choice():
    import numpy as np
    from handwash.scoring import Rules, grade
    step = np.full(30, 3)
    credit = {s: np.zeros(30, bool) for s in range(1, 8)}
    credit[3][:] = True
    credit[1][:12] = True                       # palm to palm was a close second for 1.2 s
    r = grade(step, np.ones(30, bool), Rules(min_step_s=0.8), 10, credit=credit)
    assert r.per_step_seconds[1] == 1.2 and 1 in r.steps_covered and 3 in r.steps_covered


def test_hands_in_view_count_as_rubbing_when_the_model_doubts_it():
    import numpy as np
    from handwash.scoring import Rules, decode_detail, grade
    p = np.zeros((50, 8)); p[:, 4] = 0.7; p[:, 0] = 0.3      # backs of fingers, clearly
    active = np.full(50, 0.1)                                 # but the model thinks no one is rubbing
    strict = decode_detail(p, active, Rules(), 10)
    assert grade(strict[0], strict[1], Rules(), 10).duration_s == 0
    easy = decode_detail(p, active, Rules(active_threshold=0.25, min_run_s=0.2), 10, present=np.ones(50, bool))
    r = grade(easy[0], easy[1], Rules(min_step_s=0.5), 10)
    assert r.duration_s == 5.0 and 4 in r.steps_covered


def test_flow_input_trains_and_mirrors():
    import numpy as np
    import torch
    from handwash.flow import DIM, flip
    from handwash.model import StepNet
    from handwash.train import Sampler
    m = StepNet(in_dim=8, d=8, skel_dim=DIM, extra="flow")
    assert m.config["extra"] == "flow" and m(torch.zeros(2, 10, 8 + DIM))[0].shape == (2, 10, 8)
    f = np.random.default_rng(0).normal(size=(5, DIM)).astype(np.float32)
    assert np.allclose(flip(flip(f)), f)
    data = [dict(source="kaggle", person="p", step=np.full(70, 2), active=np.ones(70, int), w=1.0, clip=True,
                 emb=np.random.rand(2, 70, 8 + DIM).astype(np.float16))]
    s = Sampler(data, np.random.default_rng(0), DIM, extra="flow")
    x, *_ = s.batch(4)
    assert x.shape == (4, 64, 8 + DIM)
