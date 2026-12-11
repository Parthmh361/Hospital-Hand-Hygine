import json

import cv2
import numpy as np

from tools.recorder import ingest as I
from tools.recorder import record_guided as R


def make_video(path, fourcc, n=30, fps=25):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (96, 64))
    for i in range(n):
        w.write(np.full((64, 96, 3), (i * 7) % 255, np.uint8))
    w.release()


def test_ingest_avi_and_mp4_copy_and_meta(tmp_path, capsys):
    src, out = tmp_path / "in", tmp_path / "own"
    src.mkdir()
    make_video(src / "a.avi", "MJPG")
    make_video(src / "b.mp4", "mp4v", n=20)
    assert I.main([str(src / "a.avi"), "--person", "p03", "--step", "5", "--consent", "--out", str(out)]) == 0
    assert I.main([str(src / "b.mp4"), "--person", "p03", "--consent", "--out", str(out)]) == 0
    assert (src / "a.avi").exists() and (src / "b.mp4").exists()  # copied, never moved
    metas = {json.loads(m.read_text())["num_frames"]: json.loads(m.read_text())
             for m in (out / "p03" / "meta").glob("*.json")}
    assert set(metas) == {30, 20}
    a = metas[30]
    assert a["prompted_step"] == 5 and a["reencoded"] and a["width"] == 96 and a["consent"] is True
    lab = json.loads((out / "p03" / "Annotations" / "Annotator1" / f"{a['clip_id']}.json").read_text())
    assert len(lab["labels"]) == 30 and all(l == {"code": 5, "is_washing": 1} for l in lab["labels"])
    assert lab["annotator"] == "auto-guided"
    b = metas[20]
    assert b["prompted_step"] is None
    assert not list((out / "p03" / "Annotations").glob(f"*/{b['clip_id']}.json"))
    assert "needs manual tagging" in capsys.readouterr().out
    # re-ingesting the same file is a no-op
    assert I.main([str(src / "a.avi"), "--person", "p03", "--step", "5", "--consent", "--out", str(out)]) == 0
    assert len(list((out / "p03" / "Videos").glob("*.mp4"))) == 2


def test_ingest_requires_consent(tmp_path):
    make_video(tmp_path / "a.avi", "MJPG")
    assert I.main([str(tmp_path / "a.avi"), "--person", "p03", "--out", str(tmp_path / "own")]) == 2
    assert not (tmp_path / "own").exists()


def test_check_flags_broken_label(tmp_path, capsys):
    out = tmp_path / "own"
    assert R.main(["--person", "p01", "--source", "synthetic", "--protocol", "per_step", "--steps", "2", "--reps", "2",
                   "--headless-frames", "40", "--out", str(out), "--consent"]) == 0
    assert I.main(["--check", "--out", str(out)]) == 0
    capsys.readouterr()
    lj = sorted((out / "p01" / "Annotations" / "Annotator1").glob("*.json"))[0]
    doc = json.loads(lj.read_text())
    doc["labels"] = doc["labels"][:-5]
    lj.write_text(json.dumps(doc))
    meta_file = sorted((out / "p01" / "meta").glob("*.json"))[1]
    meta_file.unlink()
    assert I.main(["--check", "--out", str(out)]) == 1
    text = capsys.readouterr().out
    assert "label length 35 != frame count 40" in text
    assert "missing meta" in text
    assert "p01" in text and "/10" in text
