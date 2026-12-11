import pytest

from tools.recorder import protocols as P

FPS = 30.0


def nframes(s):
    return int(round(s.total_seconds * FPS))


def test_per_step_schedule_durations():
    s = P.build_schedule("per_step", step=3)
    kinds = [x.kind for x in s.segments]
    assert kinds == ["countdown", "go", "tail"]
    assert s.rub_seconds == pytest.approx(6.0)
    assert s.total_seconds == pytest.approx(3 + 6 + 1)
    assert s.prompted_step == 3 and s.prompted_sequence is None and s.step_or_seq == "s3"


def test_per_step_labels_length_and_values():
    s = P.build_schedule("per_step", step=5)
    n = nframes(s)
    labels, unc = P.frame_labels(s, FPS, n)
    assert len(labels) == n and unc == []
    assert all(l["code"] == 0 and l["is_washing"] == 0 for l in labels[:90])  # countdown
    assert all(l["code"] == 5 and l["is_washing"] == 1 for l in labels[90:270])  # go
    assert all(l["code"] == 0 and l["is_washing"] == 0 for l in labels[270:])  # tail


def test_labels_length_matches_any_num_frames():
    s = P.build_schedule("full_rub")
    for n in (0, 1, 100, nframes(s), nframes(s) + 50):
        labels, _ = P.frame_labels(s, FPS, n)
        assert len(labels) == n


def test_full_rub_boundary_margins():
    s = P.build_schedule("full_rub")  # 3 s steps, countdown 3 s, 0.5 s margin
    n = nframes(s)
    labels, unc = P.frame_labels(s, FPS, n)
    assert s.prompted_sequence == [1, 2, 3, 4, 5, 6, 7]
    # boundary between step 1 and 2 at t=6 s (frame 180): [165, 195) uncertain
    assert [165, 195] in unc
    assert all(labels[i] == {"code": 0, "is_washing": 1} for i in range(165, 195))
    assert labels[164] == {"code": 1, "is_washing": 1}
    assert labels[195] == {"code": 2, "is_washing": 1}
    assert labels[90 + 14] == {"code": 0, "is_washing": 1}  # first 0.5 s after go
    assert labels[90 + 15] == {"code": 1, "is_washing": 1}
    assert labels[n - 1] == {"code": 0, "is_washing": 0}  # tail
    assert sum(b - a for a, b in unc) == 15 + 6 * 30 + 15
    # configurable margin
    s0 = P.build_schedule("full_rub", margin_seconds=0.0)
    assert P.frame_labels(s0, FPS, n)[1] == []


def test_skip_steps_omits_5_and_6():
    s = P.build_schedule("skip_steps")
    assert s.prompted_sequence == [1, 2, 3, 4, 7]
    assert s.skipped_steps == [5, 6] and s.mistake_type == "skip_steps"
    assert s.rub_seconds == pytest.approx(12.0)
    labels, _ = P.frame_labels(s, FPS, nframes(s))
    codes = {l["code"] for l in labels}
    assert 5 not in codes and 6 not in codes and {1, 2, 3, 4, 7} <= codes
    assert "Missed" in s.notice


def test_short_rub_total_and_wrong_order():
    s = P.build_schedule("short_rub")
    assert s.rub_seconds == pytest.approx(12.0) and s.mistake_type == "short_rub"
    assert len(s.prompted_sequence) == 7
    w = P.build_schedule("wrong_order")
    assert sorted(w.prompted_sequence) == [1, 2, 3, 4, 5, 6, 7] and w.prompted_sequence != [1, 2, 3, 4, 5, 6, 7]
    assert w.mistake_type == "wrong_order"


def test_prompt_at_countdown_and_go():
    s = P.build_schedule("per_step", step=2)
    assert P.prompt_at(s, 0.1)["countdown"] == 3
    assert P.prompt_at(s, 1.5)["countdown"] == 2
    assert P.prompt_at(s, 2.9)["countdown"] == 1
    g = P.prompt_at(s, 4.0)
    assert g["phase"] == "go" and g["step"] == 2 and "BACK OF HANDS" in g["title"]
    assert P.prompt_at(s, s.total_seconds)["phase"] == "done"


def test_names_come_from_handwash_labels_and_csv_format():
    from handwash.labels import CLASSES
    assert P.KEYS == [c.replace(" ", "_") for c in CLASSES]
    assert P.KEYS[7] == "wrists"
    csv = P.labels_csv([{"code": 3, "is_washing": 1}, {"code": 0, "is_washing": 0}], 30.0)
    assert csv.splitlines() == ["frame_time,is_washing,movement_code", "0.000,1,3", "33.333,0,0"]


def test_mask_source_and_clip_id():
    assert P.mask_source("0") == "webcam:0"
    assert P.mask_source("http://192.168.1.7:8080/video") == "http://<ip>:8080/video"
    from datetime import datetime
    cid = P.make_clip_id("p01", datetime(2026, 1, 2, 3, 4, 5), "per_step", "s3", 2)
    assert cid == "p01_20260102-030405_per_step_s3_2"
    with pytest.raises(ValueError):
        P.make_clip_id("real_name", datetime.now(), "per_step", "s3", 1)


def test_bad_inputs():
    with pytest.raises(ValueError):
        P.build_schedule("per_step")  # no step
    with pytest.raises(ValueError):
        P.build_schedule("nope")
