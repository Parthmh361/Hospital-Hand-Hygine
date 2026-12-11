"""Train StepNet on cached features.

    python -m handwash.train --name base [--sources pskus,metc,kaggle] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from .extract import BACKBONE, DEFAULT_BACKBONE, FEATURES, best_device
from .labels import IGNORE, NUM_CLASSES, OTHER_OR_WRISTS, WRISTS
from .model import StepNet, active_loss, step_loss
from .sources import ROOT, SOURCES, discover

RUNS = ROOT / "runs"
WINDOW = 64                        # 6.4 s
MARGIN_S = {"metc": 0.5}           # METC labels were entered live and lag the movement
DEFAULT_MARGIN_S = 0.25
SOURCE_MIX = {"pskus": 0.40, "metc": 0.25, "kaggle": 0.25, "jurmala": 0.10, "own": 1.0}
SPEED = (1.0, 1.0)   # tried (0.75, 1.4): Kaggle test macro-F1 fell 0.70 -> 0.51, METC unchanged, so it is off
SINGLE_ANNOTATOR_WEIGHT = 0.5      # no second opinion on the label


def load_labels(v, z, margin_s: float | None = None):
    """Labels at the feature frame rate, computed from the annotation files every time."""
    m = MARGIN_S.get(v.source, DEFAULT_MARGIN_S) if margin_s is None else margin_s
    step, active, n_ann = v.frame_labels(int(z["n"]), round(m * float(z["native"])))
    return step[z["idx"]].astype(np.int64), active[z["idx"]].astype(np.int64), n_ann


def extra_module(kind: str):
    from . import flow, skeleton
    return {"skeleton": skeleton, "flow": flow}[kind]


def with_skeleton(uid: str, emb: np.ndarray, kind: str = "skeleton") -> np.ndarray:
    """Append the extra features (hand skeleton or movement) to every view of a video's image features (zeros where none)."""
    m = extra_module(kind)
    DIM, load = m.DIM, m.load
    sk = load(uid, emb.shape[1])
    sk = np.zeros((emb.shape[1], DIM), np.float32) if sk is None else sk
    return np.concatenate([emb, np.broadcast_to(sk, (emb.shape[0], *sk.shape)).astype(emb.dtype)], -1)


def load_split(sources, split: str, override=None, skeleton: bool | str = False) -> list[dict]:
    """Feature files of one split, fully in memory (float16)."""
    out = []
    for v in discover(sources):
        s = override(v) if override else v.split
        f = FEATURES / f"{v.uid}.npz"
        if s != split or not f.exists():
            continue
        with np.load(f) as z:
            emb = z["emb"] if split == "train" else z["emb"][:1]
            step, active, n_ann = load_labels(v, z)
        if skeleton:
            emb = with_skeleton(v.uid, emb, "skeleton" if skeleton is True else skeleton)
        if n_ann == 0:
            continue
        if v.source == "metc":       # "other" there includes wrongly done steps and an empty sink
            step[eval_target(step) == 0] = IGNORE
            active[:] = IGNORE
        w = SINGLE_ANNOTATOR_WEIGHT if v.source in ("pskus", "jurmala") and n_ann == 1 else 1.0
        out.append(dict(uid=v.uid, source=v.source, group=v.group, person=v.uid[:20] if v.source == "kaggle" else v.group,
                        emb=emb, w=w, n_ann=n_ann, step=step, active=active, clip=v.source == "kaggle"))
    if "own" in sources and skeleton in (False, "flow"):     # teaching recordings have no skeletons
        out += load_taught(split, "flow" if skeleton == "flow" else None)
    return out


def load_taught(split: str, extra: str | None = None) -> list[dict]:
    """Clips recorded with the app's "Teach" panel. Each clip shows one movement, so the sampler joins pieces
    of them like the Kaggle clips.

    With one person: Teach recordings train, Check recordings validate (same hands, another recording).
    With two or more: one whole person validates, so the score says how well it does on hands it has never
    seen. That person is the last code in alphabetical order, or those listed in data/own_features/val_people.txt.
    """
    from .personal import STORE, people
    who = list(people())
    chosen = STORE / "val_people.txt"
    held = set(chosen.read_text().split()) if chosen.exists() else set(who[-1:]) if len(who) >= 2 else set()
    out = []
    for f in sorted(STORE.glob("*/r*_s*.npz")):
        with np.load(f) as z:
            rnd, step, emb = int(z["round"]), int(z["step"]), z["emb"]
            made = str(z["backbone"]) if "backbone" in z else DEFAULT_BACKBONE
            fl = z["flow"] if "flow" in z else None
        if extra == "flow":
            if fl is None:
                continue                     # recorded before movement features existed
            emb = np.concatenate([emb, np.broadcast_to(fl, (emb.shape[0], *fl.shape)).astype(emb.dtype)], -1)
        if made != BACKBONE:                 # recorded with another image model: its numbers mean something else
            continue
        person = f.parent.name
        is_val = person in held if held else rnd == 2
        if is_val != (split == "val"):
            continue
        n = emb.shape[1]
        out.append(dict(uid=f"taught_{person}_{f.stem}", source="own", group=f"taught_{person}",
                        person=f"taught_{person}", emb=emb if split == "train" else emb[:1], w=1.0, n_ann=1,
                        step=np.full(n, step), active=np.full(n, int(step > 0)), clip=True))
    return out


def eval_target(step: np.ndarray) -> np.ndarray:
    """Labels for scoring: unlabelled 'other or wrists' counts as other."""
    return np.where(step == OTHER_OR_WRISTS, 0, step)


class Sampler:
    """Random 6.4 s windows: a fixed mix of sources, half of them centred on a random step."""

    def __init__(self, data: list[dict], rng: np.random.Generator, skel_dim: int = 0, mix: dict | None = None,
                 extra: str = "skeleton"):
        self.rng, self.by_source, self.skel_dim, self.extra = rng, {}, skel_dim, extra
        for src in sorted({d["source"] for d in data}):
            ds = [d for d in data if d["source"] == src]
            at = {c: [(d, np.flatnonzero(d["step"] == c)) for d in ds if (d["step"] == c).any()] for c in range(1, NUM_CLASSES)}
            people = {}
            for d in ds:
                people.setdefault(d["person"], []).append(d)
            p = np.sqrt([len(d["step"]) for d in ds])
            self.by_source[src] = dict(ds=ds, p=p / p.sum(), at={c: v for c, v in at.items() if v}, people=list(people.values()))
        self.names = list(self.by_source)
        m = np.array([(mix or SOURCE_MIX)[n] for n in self.names])
        self.mix = m / m.sum()
        self.std = float(np.concatenate([d["emb"][0][::20, :d["emb"].shape[-1] - skel_dim] for d in data]).astype(np.float32).std())

    def _cut(self, d, centre=None, length=WINDOW):
        """A window of `length` frames, played back at a random speed between SPEED[0] and SPEED[1]."""
        n, speed = len(d["step"]), self.rng.uniform(*SPEED)
        span = max(2, round(length * speed))
        start = int(self.rng.integers(max(1, n - span + 1))) if centre is None else centre - span // 2
        lo, hi = max(0, start), min(n, start + span)
        idx = np.round(np.linspace(lo, hi - 1, max(1, round((hi - lo) / speed)))).astype(int)[:length]
        view = self.rng.integers(len(d["emb"]))
        return d["emb"][view, idx].astype(np.float32), d["step"][idx].copy(), d["active"][idx].copy(), np.full(len(idx), d["w"], np.float32)

    def _splice(self, people):
        """Kaggle clips show a single step. Join pieces so the model also sees steps change."""
        clips, parts, left = people[self.rng.integers(len(people))], [], WINDOW
        while left > 0:
            length = min(left, int(self.rng.integers(15, 50)))
            x, s, a, w = self._cut(clips[self.rng.integers(len(clips))], length=length)
            if left < WINDOW:
                s[:3] = IGNORE
            s[-3:] = IGNORE
            parts.append((x, s, a, w))
            left -= len(s)
        return [np.concatenate(q)[:WINDOW] for q in zip(*parts)]

    def window(self):
        src = self.by_source[self.names[self.rng.choice(len(self.names), p=self.mix)]]
        if src["ds"][0].get("clip"):
            return self._splice(src["people"])
        if self.rng.random() < 0.5 and src["at"]:
            c = list(src["at"])[self.rng.integers(len(src["at"]))]
            d, frames = src["at"][c][self.rng.integers(len(src["at"][c]))]
            return self._cut(d, int(frames[self.rng.integers(len(frames))]))
        return self._cut(src["ds"][self.rng.choice(len(src["ds"]), p=src["p"])])

    def batch(self, n: int):
        dim = self.by_source[self.names[0]]["ds"][0]["emb"].shape[-1]
        x = np.zeros((n, WINDOW, dim), np.float32)
        s, a = np.full((n, WINDOW), IGNORE), np.full((n, WINDOW), IGNORE)
        w, keep = np.zeros((n, WINDOW), np.float32), np.zeros((n, WINDOW), np.float32)
        for b in range(n):
            xb, sb, ab, wb = self.window()
            k = len(sb)
            x[b, :k], s[b, :k], a[b, :k], w[b, :k], keep[b, :k] = xb, sb, ab, wb, 1
        img = x.shape[-1] - self.skel_dim
        x[..., :img] += self.rng.normal(0, 0.1 * self.std, x[..., :img].shape).astype(np.float32) * keep[..., None]
        if self.skel_dim:
            flip = extra_module(self.extra).flip
            for b in range(n):
                if self.rng.random() < 0.5:
                    x[b, :, img:] = flip(x[b, :, img:])
                if self.extra == "skeleton" and self.rng.random() < 0.3:     # learn to manage when no hand is found
                    x[b, :, img:] = 0
        return map(torch.from_numpy, (x, s, a, w, keep))

    def class_weights(self, batches: int = 20) -> np.ndarray:
        """(median / frequency) ^ 0.5 over what the sampler actually serves."""
        n = np.zeros(NUM_CLASSES)
        for _ in range(batches):
            t = eval_target(list(self.batch(32))[1].numpy())
            n += np.bincount(t[t >= 0], minlength=NUM_CLASSES)
        return np.clip(np.sqrt(np.median(n[n > 0]) / np.maximum(n, 1)), 0.25, 4.0) * (n > 0)


@torch.inference_mode()
def predict(model, emb: np.ndarray, device) -> tuple[np.ndarray, np.ndarray]:
    s, a = model(torch.from_numpy(emb.astype(np.float32))[None].to(device))
    return s[0].softmax(-1).cpu().numpy(), a[0].sigmoid().cpu().numpy()


def fold_wrists(pred: np.ndarray, source: str) -> np.ndarray:
    """Zenodo sets never label wrists, so a wrists prediction there is scored as 'other'."""
    return np.where(pred == WRISTS, 0, pred) if source in ("pskus", "jurmala", "metc") else pred


def frame_f1(model, data, device) -> dict:
    """Macro-F1 per source over the classes that source contains, on multi-annotator PSKUS only."""
    res = {}
    for src in sorted({d["source"] for d in data}):
        ds = [d for d in data if d["source"] == src and (src != "pskus" or d["n_ann"] >= 2)]
        if not ds:
            continue
        y = np.concatenate([eval_target(d["step"]) for d in ds])
        p = fold_wrists(np.concatenate([predict(model, d["emb"][0], device)[0].argmax(1) for d in ds]), src)
        k = y != IGNORE
        labels = np.unique(y[k])
        res[src] = float(f1_score(y[k], p[k], labels=labels, average="macro", zero_division=0))
    return res


def train(train_data, val_data, out: Path, seed=0, steps=12000, batch=64, lr=1e-3, every=300, patience=8, log=print,
          model_kw: dict | None = None, wd: float = 0.05, mix: dict | None = None):
    """Up to `steps` updates; stops after `patience` validation checks (every `every` steps) without improvement.
    With 4,000+ videos, networks were still improving at 6,000 steps, hence 12,000."""
    torch.manual_seed(seed)
    device = best_device()
    skel_dim = (model_kw or {}).get("skel_dim", 0)
    sampler = Sampler(train_data, np.random.default_rng(seed), skel_dim, mix, (model_kw or {}).get("extra", "skeleton"))
    counts = np.bincount(np.concatenate([eval_target(d["step"])[eval_target(d["step"]) >= 0] for d in train_data]),
                         minlength=NUM_CLASSES)
    log("train seconds per class", dict(enumerate((counts / 10).round().astype(int).tolist())))
    cw = torch.tensor(sampler.class_weights(), dtype=torch.float32, device=device)
    log("class weights", [round(c, 2) for c in cw.tolist()])
    model = StepNet(in_dim=train_data[0]["emb"].shape[-1] - skel_dim, **(model_kw or {})).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    best, bad, t0, hist = -1.0, 0, time.time(), []
    for it in range(1, steps + 1):
        model.train()
        x, s, a, w, keep = (t.to(device) for t in sampler.batch(batch))
        ls, la = model(x, keep)
        loss = step_loss(ls, s, cw, w) + 0.3 * active_loss(la, a, w)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % every == 0:
            model.eval()
            f1 = frame_f1(model, val_data, device)
            score = float(np.mean(list(f1.values())))
            hist.append(dict(step=it, loss=float(loss), val=f1))
            log(f"{it:5d} loss {float(loss):.3f} val {({k: round(v, 3) for k, v in f1.items()})} mean {score:.3f} {time.time() - t0:.0f}s")
            if score > best:
                best, bad = score, 0
                out.mkdir(parents=True, exist_ok=True)
                torch.save(dict(model=model.state_dict(), config=model.config, val=f1, step=it, seed=seed), out / "model.pt")
            else:
                bad += 1
                if bad >= patience:
                    break
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    return best


class Ensemble(torch.nn.Module):
    """Average of several StepNets trained from different starting points."""

    def __init__(self, nets: list[StepNet]):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    def forward(self, x, keep=None):
        s, a = zip(*(n(x, keep) for n in self.nets))
        return torch.stack([q.log_softmax(-1) for q in s]).mean(0), torch.stack(a).mean(0)


def members(net) -> list[StepNet]:
    return list(net.nets) if isinstance(net, Ensemble) else [net]


def save_model(path: Path, nets: list[StepNet], **info) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(models=[{k: v.cpu() for k, v in n.state_dict().items()} for n in nets], config=nets[0].config,
                    backbone=info.pop("backbone", BACKBONE), **info), path)


def model_backbone(path: Path) -> str:
    """The image model whose features this model reads (older files: the default one)."""
    from .extract import DEFAULT_BACKBONE
    return torch.load(path, map_location="cpu", weights_only=True).get("backbone", DEFAULT_BACKBONE)


def model_name(path: Path) -> str:
    """The name in card.json next to a model file, else its folder name."""
    card = path.parent / "card.json"
    return json.loads(card.read_text()).get("name", path.parent.name) if card.exists() else path.parent.name


def built_on(path: Path) -> str | None:
    """For a personal model: the name of the base model it was taught from."""
    return torch.load(path, map_location="cpu", weights_only=True).get("base")


def load_model(path: Path, device=None):
    device = device or best_device()
    ck = torch.load(path, map_location=device, weights_only=True)
    nets = []
    for state in ck.get("models") or [ck["model"]]:
        n = StepNet(**ck["config"])
        n.load_state_dict(state)
        nets.append(n)
    net = nets[0] if len(nets) == 1 else Ensemble(nets)
    return net.to(device).eval(), device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args()
    src = a.sources.split(",")
    tr, va = load_split(src, "train"), load_split(src, "val")
    print(f"{len(tr)} train videos, {len(va)} val videos", flush=True)
    best = train(tr, va, RUNS / a.name, a.seed, a.steps, log=lambda *x: print(*x, flush=True))
    print("best val", round(best, 4))


if __name__ == "__main__":
    main()
