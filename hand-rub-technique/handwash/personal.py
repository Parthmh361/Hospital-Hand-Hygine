"""Teach the model one camera and one pair of hands.

The backbone stays frozen, so a short guided recording is enough to adjust the small step network.
Only feature vectors are stored, never pictures. Training examples from the public datasets are mixed
in so the model does not forget what it already knows.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .labels import NUM_CLASSES
from .model import StepNet, active_loss, step_loss
from .sources import ROOT
from .train import WINDOW, load_model, members, model_name, predict, save_model

STORE = ROOT / "data" / "own_features"
EDGE = 3        # frames at each join that get no label


def save_clip(profile: str, round_no: int, step: int, views: np.ndarray, backbone: str | None = None,
              flow: np.ndarray | None = None) -> Path:
    """views [V, T, D]; view 0 is the unchanged one. backbone: the image model that made them."""
    from .extract import BACKBONE
    d = STORE / profile
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"r{round_no}_s{step}.npz"
    extra = {} if flow is None else dict(flow=flow.astype(np.float16))          # movement features of view 0
    np.savez_compressed(f, emb=views.astype(np.float16), step=step, round=round_no, backbone=backbone or BACKBONE, **extra)
    return f


def people() -> dict[str, int]:
    """Person code -> number of recordings."""
    return {d.name: len(list(d.glob("r*_s*.npz"))) for d in sorted(STORE.glob("*")) if d.is_dir() and any(d.glob("r*_s*.npz"))}


def load_clips(profile: str | None, round_no: int | None = None, backbone: str | None = None,
               extra: str | None = None) -> list[tuple[int, np.ndarray]]:
    """One person's recordings, or everyone's when profile is None; only those made with the given image model."""
    from .extract import DEFAULT_BACKBONE
    out = []
    for f in sorted((STORE / profile).glob("r*_s*.npz") if profile else STORE.glob("*/r*_s*.npz")):
        with np.load(f) as z:
            made = str(z["backbone"]) if "backbone" in z else DEFAULT_BACKBONE
            if extra == "flow" and "flow" not in z:
                continue                       # recorded before movement features existed
            if (round_no is None or int(z["round"]) == round_no) and (backbone is None or made == backbone):
                emb = z["emb"]
                if extra == "flow":
                    fl = np.broadcast_to(z["flow"], (emb.shape[0], *z["flow"].shape)).astype(emb.dtype)
                    emb = np.concatenate([emb, fl], -1)
                out.append((int(z["step"]), emb))
    return out


def clip_accuracy(model, device, clips) -> dict:
    """Share of frames named correctly, and whether each clip as a whole was."""
    right = total = 0
    per = {}
    for step, emb in clips:
        p = predict(model, emb[0], device)[0].argmax(1)
        right, total = right + int((p == step).sum()), total + len(p)
        per[step] = bool(np.bincount(p, minlength=NUM_CLASSES).argmax() == step)
    return dict(frames=right / max(total, 1), clips=sum(per.values()), n=len(per), per_step=per)


def _batch(clips, replay, n, rng):
    dim = clips[0][1].shape[-1]
    x = np.zeros((n, WINDOW, dim), np.float32)
    s, a = np.full((n, WINDOW), -1), np.full((n, WINDOW), -1)
    k = n // 2 if replay is not None else n
    for b in range(k):
        at, view = 0, rng.integers(len(clips[0][1]))
        while at < WINDOW:
            step, emb = clips[rng.integers(len(clips))]
            length = min(WINDOW - at, int(rng.integers(15, 45)), emb.shape[1])
            lo = rng.integers(emb.shape[1] - length + 1)
            x[b, at:at + length] = emb[min(view, len(emb) - 1), lo:lo + length]
            s[b, at + (EDGE if at else 0):at + length - EDGE] = step
            # "none of these" clips show hands that are not rubbing
            a[b, at + (EDGE if at else 0):at + length - EDGE] = int(step > 0)
            at += length
    if replay is not None:
        i = rng.integers(len(replay["x"]), size=n - k)
        x[k:], s[k:], a[k:] = replay["x"][i], replay["step"][i], replay["active"][i]
    return torch.from_numpy(x), torch.from_numpy(s), torch.from_numpy(a)


def fine_tune(base: Path, clips, out: Path, steps: int = 200, lr: float = 5e-4, batch: int = 32, seed: int = 0, progress=None):
    """Adjust every member of the base model and save the result as a new model."""
    f = base.parent / "replay.npz"
    replay = dict(np.load(f)) if f.exists() else None
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net, device = load_model(base)
    nets: list[StepNet] = members(net)
    weight = torch.ones(NUM_CLASSES, device=device)
    for m, model in enumerate(nets):
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
        for it in range(steps):
            x, s, a = (t.to(device) for t in _batch(clips, replay, batch, rng))
            x = x + 0.1 * x.std() * torch.randn_like(x)
            w = torch.ones(x.shape[:2], device=device)
            ls, la = model(x)
            loss = step_loss(ls, s, weight, w) + 0.3 * active_loss(la, a, w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if progress and it % 10 == 0:
                progress((m + it / steps) / len(nets))
        model.eval()
    save_model(out, nets, base=model_name(base))
    return load_model(out)
