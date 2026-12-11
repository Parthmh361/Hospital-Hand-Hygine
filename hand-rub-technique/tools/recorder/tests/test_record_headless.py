import json

import cv2

from tools.recorder import record_guided as R


def run(tmp_path, *extra, consent=True, frames="60"):
    argv = ["--person", "p01", "--source", "synthetic", "--out", str(tmp_path), "--headless-frames", frames,
            "--background", "b2", "--lighting", "l1", *extra]
    if consent:
        argv.append("--consent")
    return R.main(argv)


def test_refuses_without_consent(tmp_path):
    assert run(tmp_path, "--protocol", "per_step", "--reps", "1", consent=False) == 2
    assert not list(tmp_path.rglob("*"))


def test_headless_two_reps_files_and_frame_counts(tmp_path):
    assert run(tmp_path, "--protocol", "per_step", "--steps", "3", "--reps", "2", frames="150") == 0
    vids = sorted((tmp_path / "p01" / "Videos").glob("*.mp4"))
    assert len(vids) == 2
    for v in vids:
        cid = v.stem
        meta = json.loads((tmp_path / "p01" / "meta" / f"{cid}.json").read_text())
        lab = json.loads((tmp_path / "p01" / "Annotations" / "Annotator1" / f"{cid}.json").read_text())
        assert (tmp_path / "p01" / "Annotations" / "Annotator1" / f"{cid}.csv").exists()
        cap = cv2.VideoCapture(str(v))
        frames = 0
        while cap.read()[0]:
            frames += 1
        cap.release()
        assert frames == 150 == meta["num_frames"] == len(lab["labels"]) == lab["num_frames"]
        assert meta["person_id"] == "p01" and meta["consent"] is True and meta["source"] == "synthetic"
        assert meta["prompted_step"] == 3 and meta["protocol"] == "per_step" and meta["fps"] > 0
        assert meta["background_id"] == "b2" and meta["lighting_id"] == "l1"
        assert lab["annotator"] == "auto-guided" and lab["class_scheme"] == "ours8" and lab["weak"] is True
        assert lab["schema"] == "handwash-own-v1"
        assert lab["labels"][0] == {"code": 0, "is_washing": 0} and lab["labels"][100] == {"code": 3, "is_washing": 1}


def test_headless_skip_steps_has_uncertain_frames_and_no_steps_5_6(tmp_path):
    assert run(tmp_path, "--protocol", "skip_steps", "--reps", "1", frames="480") == 0
    (lj,) = (tmp_path / "p01" / "Annotations" / "Annotator1").glob("*.json")
    lab = json.loads(lj.read_text())
    codes = {l["code"] for l in lab["labels"]}
    assert 5 not in codes and 6 not in codes and 7 in codes
    assert lab["uncertain_frames"] and len(lab["labels"]) == 480
    (mj,) = (tmp_path / "p01" / "meta").glob("*.json")
    meta = json.loads(mj.read_text())
    assert meta["skipped_steps"] == [5, 6] and meta["mistake_type"] == "skip_steps"
    assert meta["prompted_sequence"] == [1, 2, 3, 4, 7] and meta["prompted_step"] is None


def test_bad_person_rejected(tmp_path):
    argv = ["--person", "Real_Name", "--source", "synthetic", "--out", str(tmp_path), "--headless-frames", "5", "--consent"]
    assert R.main(argv) == 2


def test_overlay_draws_without_window():
    from tools.recorder import protocols as P
    s = P.build_schedule("skip_steps")
    frame = R.SyntheticSource().read()[1]
    for t in (0.5, 4.0, 15.9):
        out = R.draw_overlay(frame, P.prompt_at(s, t), "status", "clip 1/1", True)
        assert out.shape == frame.shape and (out != frame).any()
    assert R.draw_overlay(frame, None, "s", "r", False).shape == frame.shape
