import numpy as np
import torch

from handwash import personal
from handwash.model import StepNet
from handwash.train import Ensemble, load_model, members, predict, save_model


def test_ensemble_round_trip(tmp_path):
    nets = [StepNet(in_dim=8, d=8), StepNet(in_dim=8, d=8)]
    save_model(tmp_path / "m" / "model.pt", nets)
    m, dev = load_model(tmp_path / "m" / "model.pt", "cpu")
    assert isinstance(m, Ensemble) and len(members(m)) == 2
    p, a = predict(m, np.random.rand(30, 8), dev)
    assert p.shape == (30, 8) and np.allclose(p.sum(1), 1, atol=1e-5) and a.shape == (30,)


def test_single_model_files_still_load(tmp_path):
    net = StepNet(in_dim=8, d=8)
    torch.save(dict(model=net.state_dict(), config=net.config), tmp_path / "model.pt")
    m, _ = load_model(tmp_path / "model.pt", "cpu")
    assert isinstance(m, StepNet)


def test_teaching_learns_two_movements(tmp_path, monkeypatch):
    monkeypatch.setattr(personal, "STORE", tmp_path / "own")
    rng = np.random.default_rng(0)
    centre = {1: rng.normal(0, 1, 8), 2: rng.normal(0, 1, 8)}
    for r in (1, 2):
        for s in (1, 2):
            personal.save_clip("me", r, s, centre[s] + 0.3 * rng.normal(0, 1, (3, 60, 8)))
    save_model(tmp_path / "base" / "model.pt", [StepNet(in_dim=8, d=16, p=0.0)])
    first, second = personal.load_clips("me", 1), personal.load_clips("me", 2)
    assert len(first) == 2 and first[0][1].shape == (3, 60, 8)
    net, dev = personal.fine_tune(tmp_path / "base" / "model.pt", first, tmp_path / "p" / "model.pt", steps=150, lr=3e-3)
    acc = personal.clip_accuracy(net, dev, second)
    assert acc["clips"] == 2 and acc["frames"] > 0.8


def test_personal_model_remembers_its_base(tmp_path):
    import json
    from handwash.train import built_on, model_name
    save_model(tmp_path / "final" / "model.pt", [StepNet(in_dim=8, d=8)])
    assert model_name(tmp_path / "final" / "model.pt") == "final"
    (tmp_path / "final" / "card.json").write_text(json.dumps(dict(name="final_20261210-2330")))
    assert model_name(tmp_path / "final" / "model.pt") == "final_20261210-2330"
    personal.fine_tune(tmp_path / "final" / "model.pt", [(1, np.zeros((1, 30, 8))), (2, np.ones((1, 30, 8)))],
                       tmp_path / "p" / "model.pt", steps=2)
    assert built_on(tmp_path / "p" / "model.pt") == "final_20261210-2330"


def test_taught_split_holds_out_a_whole_person(tmp_path, monkeypatch):
    from handwash.train import load_taught
    monkeypatch.setattr(personal, "STORE", tmp_path)
    for r in (1, 2):
        personal.save_clip("p01", r, 1, np.zeros((2, 30, 8)))
    assert [d["uid"] for d in load_taught("val")] == ["taught_p01_r2_s1"]     # one person: Check recordings
    for r in (1, 2):
        personal.save_clip("p02", r, 3, np.zeros((2, 30, 8)))
    assert {d["person"] for d in load_taught("val")} == {"taught_p02"}       # two: a whole unseen person
    assert {d["person"] for d in load_taught("train")} == {"taught_p01"}
    assert personal.people() == {"p01": 2, "p02": 2} and len(personal.load_clips(None, 1)) == 2


def test_live_grader_adds_movement_for_a_flow_model(tmp_path):
    from datetime import datetime, timedelta
    from handwash.flow import DIM
    from handwash.grader import Grader
    from handwash.scoring import Rules
    save_model(tmp_path / "m" / "model.pt", [StepNet(in_dim=8, d=8, skel_dim=DIM, extra="flow")])
    hand = np.array([[0.4, 0.4, 0.6, 0.6]], np.float32)
    g = Grader(tmp_path / "m" / "model.pt", Rules(), embed=lambda c: np.zeros((len(c), 8), np.float32), hands=lambda rgb: hand)
    assert g.extra == "flow"
    t = datetime(2026, 1, 1).astimezone()
    rng = np.random.default_rng(0)
    for i in range(40):
        g.push(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), t + timedelta(seconds=i / 10))
    assert g.on and np.concatenate(g.feats).shape[1] == 8 + DIM and np.abs(np.concatenate(g.feats)[5:, 8:]).sum() > 0


def test_teaching_clips_carry_movement(tmp_path, monkeypatch):
    monkeypatch.setattr(personal, "STORE", tmp_path)
    personal.save_clip("p01", 1, 2, np.zeros((2, 30, 8)), flow=np.ones((30, 33)))
    personal.save_clip("p01", 1, 3, np.zeros((2, 30, 8)))                     # older clip, no movement
    assert [c[1].shape for c in personal.load_clips(None, 1, extra="flow")] == [(2, 30, 41)]
    assert len(personal.load_clips(None, 1)) == 2
