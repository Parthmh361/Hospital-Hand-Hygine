import json
import types
from pathlib import Path

import numpy as np

from tools.validate import visual_qa as vq


def _video(tmp_path, name, group, codes_per_annotator, washing=None):
    ann = []
    for k, codes in enumerate(codes_per_annotator):
        p = tmp_path / f"{name}_{k}.json"
        w = washing[k] if washing else [1] * len(codes)
        p.write_text(json.dumps({"labels": [{"code": int(c), "is_washing": int(x)} for c, x in zip(codes, w)]}))
        ann.append(p)
    return types.SimpleNamespace(source="pskus", path=Path(f"{name}.mp4"), group=group, clip_label=None, annotations=ann)


def test_agreement_and_margin(tmp_path):
    a = [0] * 20 + [1] * 60 + [2] * 60
    b = [0] * 20 + [1] * 60 + [3] * 60          # disagree on the last 60 frames
    cls = vq.frame_classes(_video(tmp_path, "v", "d", [a, b]), margin=15)
    assert (cls[:5] == 0).all() and (cls[20 - 15:20 + 15] == -1).all()   # margin around the 0->1 change
    assert (cls[40:60] == 1).all() and (cls[80:] == -1).all()            # annotators disagree -> ignored


def test_code7_is_other_and_not_washing(tmp_path):
    codes = [7] * 50 + [0] * 50
    wash = [[1] * 50 + [0] * 50]
    cls = vq.frame_classes(_video(tmp_path, "v", "d", [codes], wash), margin=5)
    assert cls[10] == 0 and cls[90] == vq.NOT_WASHING


def test_sampler_spreads_groups_and_respects_n(tmp_path):
    vids = [(_video(tmp_path, f"v{i}", "A" if i < 8 else "B", [[1] * 100]), np.arange(100)) for i in range(9)]
    picks = vq.sample_balanced(vids, 10, np.random.default_rng(0))
    assert len(picks) == 10
    assert {v.group for v, _ in picks} == {"A", "B"} and sum(v.group == "B" for v, _ in picks) == 5
    assert len(set((str(v.path), i) for v, i in picks)) == 10             # no duplicate frames


def test_grid_size():
    tiles = [vq.make_tile(np.zeros((240, 320, 3), np.uint8), ("a", "b")) for _ in range(24)]
    sheet = vq.make_sheet(tiles)
    assert sheet.size == (vq.COLS * vq.TILE_W, 4 * (vq.IMG_H + vq.CAP_H)) and sheet.width <= 1600
