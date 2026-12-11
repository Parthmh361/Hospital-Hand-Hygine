import json

import numpy as np

import handwash.sources as hs
from tools.validate import sources, validate_dataset as vd


def _ann(path, n, code=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"labels": [{"code": code, "is_washing": 1}] * n}))


def test_discover_and_corrupt_json(tmp_path):
    part = tmp_path / "jurmala" / "extracted" / "Location_9"
    (part / "Videos").mkdir(parents=True)
    (part / "Videos" / "a.mp4").write_bytes(b"x" * 100)
    _ann(part / "Annotations" / "Annotator_1" / "a.json", 10)
    (part / "Annotations" / "Annotator_2").mkdir(parents=True)
    (part / "Annotations" / "Annotator_2" / "a.json").write_text("{not json")
    _ann(part / "Annotations" / "Annotator_1" / "orphan.json", 10)
    kd = tmp_path / "kaggle6" / "extracted" / "kaggle-dataset-6classes" / "0"
    kd.mkdir(parents=True)
    (kd / "HandWash_001_A_11_G01.mp4").write_bytes(b"y" * 50)
    videos, missing = sources.discover(tmp_path, ["jurmala", "kaggle", "metc"])
    assert {v.source for v in videos} == {"jurmala", "kaggle"} and "metc" in missing
    k = [v for v in videos if v.source == "kaggle"][0]
    assert k.clip_label == 7 and k.group == "kaggle_g01"
    assert sources.scan_orphans(tmp_path, "jurmala")["annotations_without_video"]
    j = [v for v in videos if v.source == "jurmala"][0]
    a = vd.load_ann(j.annotations[1])
    assert not a["ok"] and "error" in a                 # reported, not raised
    assert vd.load_ann(j.annotations[0])["ok"]
    hs.RAW = hs.ROOT / "data" / "raw"
