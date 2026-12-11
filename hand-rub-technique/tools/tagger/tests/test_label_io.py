import csv
import json
from pathlib import Path

import numpy as np
import pytest

from tools.tagger import label_io as lio

REAL = (Path(__file__).resolve().parents[3] / "data/raw/pskus/extracted/DataSet4/"
            "Annotations/Annotator1/2020-06-26_21-26-56_camera104.json")


def make(codes, washing=None, fps=30.0):
    codes = np.array(codes)
    washing = np.where(codes > 0, 1, 0) if washing is None else np.array(washing)
    return lio.LabelData(codes=codes, washing=washing, fps=fps, annotator="t", video="c.mp4")


def test_round_trip_json_and_csv(tmp_path):
    p = tmp_path / "Annotations" / "Annotator1" / "c.json"
    data = make([0, 1, 1, 7, 7, 3], fps=30.0)
    data.ring = 1
    lio.save_labels(p, data)
    back = lio.load_labels(p, num_frames=6)
    assert back.codes.tolist() == [0, 1, 1, 7, 7, 3]
    assert back.washing.tolist() == [0, 1, 1, 1, 1, 1]
    assert back.ring == 1 and back.fps == 30.0 and back.annotator == "t"
    raw = json.loads(p.read_text())
    assert raw["schema"] == "handwash-own-v1" and raw["class_scheme"] == "ours8"
    assert raw["num_frames"] == 6 and len(raw["labels"]) == 6 and "partial" not in raw
    rows = list(csv.reader(p.with_suffix(".csv").open()))
    assert rows[0] == ["frame_time", "is_washing", "movement_code"]
    assert rows[1] == ["0.000", "0", "0"]
    assert rows[2] == ["33.333", "1", "1"]
    assert rows[4][2] == "7"
    assert not list(p.parent.glob("*.tmp"))


def test_validation_errors(tmp_path):
    with pytest.raises(lio.LabelError):
        lio.validate_arrays(np.array([0, 8]), np.array([0, 1]))
    with pytest.raises(lio.LabelError):
        lio.validate_arrays(np.array([0, 1]), np.array([0, 2]))
    with pytest.raises(lio.LabelError):
        lio.validate_arrays(np.array([0, 1]), np.array([0, 1]), num_frames=3)
    with pytest.raises(lio.LabelError):
        lio.validate_arrays(np.array([0, -1]), np.array([0, 0]))
    lio.validate_arrays(np.array([0, -1]), np.array([0, 0]), allow_unlabelled=True)
    good = {"labels": [{"code": 0, "is_washing": 0}], "is_ring_present": 0,
            "is_armband_present": 0, "is_long_nails_present": 0}
    lio.validate_dict(good, num_frames=1)
    with pytest.raises(lio.LabelError):
        lio.validate_dict({k: v for k, v in good.items() if k != "is_ring_present"})
    with pytest.raises(lio.LabelError):
        lio.validate_dict(good, num_frames=2)
    bad = dict(good, labels=[{"code": 9, "is_washing": 0}])
    with pytest.raises(lio.LabelError):
        lio.validate_dict(bad)
    p = tmp_path / "x.json"
    p.write_text(json.dumps(bad))
    with pytest.raises(lio.LabelError):
        lio.load_labels(p)


def test_pskus_maps_7_to_0_but_ours8_keeps_7(tmp_path):
    d = {"labels": [{"code": c, "is_washing": 1} for c in [0, 6, 7]], "is_ring_present": 0,
         "is_armband_present": 0, "is_long_nails_present": 0}
    p = tmp_path / "a.json"
    p.write_text(json.dumps(d))
    assert lio.load_labels(p, class_scheme="pskus").codes.tolist() == [0, 6, 0]
    assert lio.load_labels(p, class_scheme="ours8").codes.tolist() == [0, 6, 7]
    assert lio.load_labels(p).codes.tolist() == [0, 6, 0]  # no class_scheme key -> PSKUS
    d["class_scheme"] = "ours8"
    p.write_text(json.dumps(d))
    assert lio.load_labels(p).codes.tolist() == [0, 6, 7]  # file says ours8


def test_refuse_partial_then_allow_partial(tmp_path):
    p = tmp_path / "c.json"
    data = make([0, -1, -1, 2, 2], washing=[0, 0, 0, 1, 1])
    with pytest.raises(lio.PartialLabelError):
        lio.save_labels(p, data)
    assert not p.exists()
    lio.save_labels(p, data, allow_partial=True)
    raw = json.loads(p.read_text())
    assert raw["partial"] is True
    assert [x["code"] for x in raw["labels"]] == [0, 0, 0, 2, 2]
    assert raw["labels"][1]["is_washing"] == 0
    back = lio.load_labels(p)
    assert back.partial and back.codes.tolist() == [0, -1, -1, 2, 2]
    assert not lio.is_fully_labelled(p)


def test_segments_round_trip_and_rle():
    codes, wash = lio.segments_to_frames(
        [lio.Segment(0, 3, 1), lio.Segment(3, 5, 5), lio.Segment(5, 8, 0, 0)], 10)
    assert codes.tolist() == [1, 1, 1, 5, 5, 0, 0, 0, -1, -1]
    assert wash.tolist() == [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    segs = lio.frames_to_segments(codes, wash)
    assert [(s.start, s.end, s.code) for s in segs] == [(0, 3, 1), (3, 5, 5), (5, 8, 0), (8, 10, -1)]
    assert lio.run_length_encode([2, 2, 3, 3, 3, 2]) == [(2, 0, 2), (3, 2, 3), (2, 5, 1)]
    assert lio.run_length_encode([]) == []
    with pytest.raises(lio.LabelError):
        lio.segments_to_frames([lio.Segment(0, 20, 1)], 10)


def test_kappa_and_agreement_on_known_arrays():
    a = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    assert lio.cohens_kappa(a, a) == pytest.approx(1.0)
    assert lio.cohens_kappa(a, 1 - a) == pytest.approx(-1.0)
    b = np.array([1, 1, 1, 0, 0, 0, 0, 1])  # po=.75, pe=.5 -> kappa=.5
    assert lio.cohens_kappa(a, b) == pytest.approx(0.5)
    assert lio.agreement(a, b) == pytest.approx(0.75)
    skip = np.array([1, -1, 1, 1, 0, 0, 0, 0])
    assert lio.agreement(a, skip) == 1.0
    try:
        from sklearn.metrics import cohen_kappa_score
        assert lio.cohens_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    except ImportError:
        pass
    m = lio.merge_annotators(make(a), make(b))
    assert m.codes.tolist() == [1, 1, 1, -1, 0, 0, 0, -1]
    assert lio.compare_annotators(make(a), make(b))["disagreement_frames"] == 2


def test_load_predictions_formats(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"frames": [1, 2, 3]}))
    (tmp_path / "b.json").write_text(json.dumps({"labels": [{"code": 4, "is_washing": 1}] * 2}))
    assert lio.load_predictions(tmp_path / "a.json", 5).tolist() == [1, 2, 3, -1, -1]
    assert lio.load_predictions(tmp_path / "b.json").tolist() == [4, 4]


def test_paths(tmp_path):
    v = tmp_path / "p1" / "Videos" / "c.mp4"
    assert lio.annotation_path(v, 2) == tmp_path / "p1" / "Annotations" / "Annotator2" / "c.json"
    assert lio.meta_path(v) == tmp_path / "p1" / "meta" / "c.json"


@pytest.mark.skipif(not REAL.exists(), reason="PSKUS DataSet4 not present")
def test_real_pskus_annotation_loads_in_pskus_mode():
    d = lio.load_labels(REAL, class_scheme="pskus", num_frames=569)
    assert d.num_frames == 569 and d.codes.min() >= 0 and d.codes.max() <= 6
    assert set(np.unique(d.washing)) <= {0, 1}
    raw = json.loads(REAL.read_text())
    assert d.codes.tolist() == [x["code"] for x in raw["labels"]]  # no 7s in this file
