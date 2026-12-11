import json

import cv2
import numpy as np
import pytest

from tools.tagger import label_io as lio
from tools.tagger.tagger import Session, main, parse_script, run_script


def write_video(path, n=90, fps=30.0, size=(160, 120)):
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert vw.isOpened()
    for i in range(n):
        img = np.full((size[1], size[0], 3), (i * 2) % 255, np.uint8)
        cv2.putText(img, str(i), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        vw.write(img)
    vw.release()


FULL_SCRIPT = """
# step 1 for frames 0-29, step 5 for 30-59, step 7 (wrists) for 60-89
1
p
wait 30
5
wait 30
7
wait 29
p
g
save
quit
"""


@pytest.fixture
def clip(tmp_path):
    v = tmp_path / "own" / "alice" / "Videos" / "clip1.mp4"
    write_video(v)
    return v


def test_headless_end_to_end(clip, tmp_path):
    script = tmp_path / "keys.txt"
    script.write_text(FULL_SCRIPT)
    assert main([str(clip), "--annotator", "bob", "--headless-script", str(script)]) == 0
    out = clip.parent.parent / "Annotations" / "Annotator2" / "clip1.json"
    d = json.loads(out.read_text())
    assert len(d["labels"]) == 90 and d["num_frames"] == 90
    codes = [x["code"] for x in d["labels"]]
    assert codes == [1] * 30 + [5] * 30 + [7] * 30
    assert all(x["is_washing"] == 1 for x in d["labels"])
    assert d["class_scheme"] == "ours8" and d["schema"] == "handwash-own-v1"
    assert d["annotator"] == "bob" and d["video"] == "clip1.mp4"
    assert d["is_ring_present"] == 1 and d["is_armband_present"] == 0
    assert abs(d["fps"] - 30.0) < 1e-6 and "partial" not in d
    rows = out.with_suffix(".csv").read_text().splitlines()
    assert rows[0] == "frame_time,is_washing,movement_code" and len(rows) == 91
    assert rows[31] == "1000.000,1,5"


def test_headless_refuses_partial_and_keeps_draft(clip):
    s = Session(clip, "bob")
    run_script(s, parse_script("1\np\nwait 10\nquit"))
    out = clip.parent.parent / "Annotations" / "Annotator2" / "clip1.json"
    assert not out.exists()
    assert s.saved_ok is False and "NOT written" in s.state.message
    assert out.with_name("clip1.json.draft").exists()
    # resuming picks the draft up, finishing the clip writes the real file and removes the draft
    s2 = Session(clip, "bob")
    assert s2.state.num_unlabelled() == 90 - 11
    run_script(s2, parse_script("seek 11\n2\np\nwait 78\nsave\nquit"))
    assert s2.saved_ok is True and out.exists() and not out.with_name("clip1.json.draft").exists()
    assert lio.load_labels(out, num_frames=90).codes.tolist() == [1] * 11 + [2] * 79


def test_headless_allow_partial(clip, tmp_path):
    script = tmp_path / "k.txt"
    script.write_text("3\np\nwait 5\nsave\nquit\n")
    main([str(clip), "--annotator", "bob", "--headless-script", str(script), "--allow-partial"])
    out = clip.parent.parent / "Annotations" / "Annotator2" / "clip1.json"
    d = json.loads(out.read_text())
    assert d["partial"] is True and len(d["labels"]) == 90
    assert d["labels"][50] == {"code": 0, "is_washing": 0}
    assert [x["code"] for x in d["labels"][:6]] == [3] * 6


def test_folder_mode_skips_fully_labelled_unless_redo(tmp_path, capsys):
    vids = tmp_path / "own" / "p" / "Videos"
    for name in ("a", "b"):
        write_video(vids / f"{name}.mp4", n=20)
    script = tmp_path / "k.txt"
    script.write_text("4\np\nwait 19\nsave\nquit\n")
    root = str(tmp_path / "own" / "p")
    args = ["--annotator", "bob", "--headless-script", str(script)]
    assert main([root, *args]) == 0
    ann = tmp_path / "own" / "p" / "Annotations" / "Annotator2"
    assert sorted(p.name for p in ann.glob("*.json")) == ["a.json", "b.json"]
    (ann / "b.json").unlink()
    capsys.readouterr()
    main([root, *args])
    out = capsys.readouterr().out
    assert "skip (already labelled): a.mp4" in out and "tagging b.mp4" in out
    capsys.readouterr()
    main([root, *args, "--redo"])
    assert "skip" not in capsys.readouterr().out


def test_review_mode_and_prompted_step(clip, tmp_path):
    (clip.parent.parent / "meta").mkdir()
    (clip.parent.parent / "meta" / "clip1.json").write_text(json.dumps({"prompted_step": 3}))
    pred = tmp_path / "pred.json"
    pred.write_text(json.dumps({"frames": [1] * 45 + [2] * 45}))
    s = Session(clip, "bob", review=pred)
    assert s.state.prompted_step == "3 between fingers"
    run_script(s, parse_script("1\np\nwait 89\np\nj"))
    assert s.state.pos == 45  # first frame where our 1 differs from predicted 2


@pytest.mark.parametrize("size", [(320, 240), (1920, 1080)])
def test_render_offscreen_scales_to_about_1280_wide(tmp_path, size):
    from tools.tagger.tagger import FrameReader, render
    v = tmp_path / "Videos" / "big.mp4"
    write_video(v, n=10, size=size)
    pred = tmp_path / "pred.json"
    pred.write_text(json.dumps({"frames": [1] * 10}))
    s = Session(v, "bob", review=pred)
    run_script(s, parse_script("2\np\nwait 4\np"))
    reader = FrameReader(v)
    canvas, bars = render(s, reader.get(s.state.pos))
    reader.close()
    assert canvas.shape[1] == 1280 and canvas.shape[0] > 240 and bars["w"] == 1280 - 16
    assert canvas.dtype == np.uint8
