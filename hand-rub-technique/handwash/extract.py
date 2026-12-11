"""Video -> hand crop -> DINOv2 features, saved once per video so training never touches video again.

    python -m handwash.extract [--sources pskus,metc,kaggle] [--views 2]

View 0 is the clean crop. Views 1.. are augmented (one random rotation/zoom/flip/colour change per
video, so motion stays consistent) and exist for training videos only. Labels are NOT
stored here: they are computed at training time, so label rules can change freely. Resumable.
"""
from __future__ import annotations

import argparse
import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .sources import ROOT, SOURCES, Video, discover

FPS = 10
SIZE = 224
MAX_SECONDS = 300
DEFAULT_BACKBONE = "vit_small_patch14_reg4_dinov2.lvd142m"
# HANDWASH_BACKBONE picks another image model (e.g. vit_base_patch14_reg4_dinov2.lvd142m); its features are
# kept in their own folder so models built on different image models never mix.
BACKBONE = os.environ.get("HANDWASH_BACKBONE", DEFAULT_BACKBONE)
FEATURES = ROOT / "data" / ("features" if BACKBONE == DEFAULT_BACKBONE else f"features_{BACKBONE.split('.')[0]}")


def best_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
WORK_H = 240      # all sources are reduced to this height, like the CCTV footage
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_video(path: Path, fps_out: float = FPS, max_s: float = MAX_SECONDS):
    """-> (frames uint8 RGB [T,H,W,3], index of each kept frame, native fps, native frame count)."""
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, idx, i, nxt = [], [], 0, 0.0
    while cap.grab():
        if i >= nxt - 1e-6 and len(frames) < max_s * fps_out:
            ok, f = cap.retrieve()
            if ok:
                h, w = f.shape[:2]
                if h != WORK_H:
                    f = cv2.resize(f, (round(w * WORK_H / h), WORK_H), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                idx.append(i)
            nxt += native / fps_out
        i += 1
    cap.release()
    return (np.stack(frames) if frames else np.zeros((0, WORK_H, 320, 3), np.uint8)), np.array(idx, int), native, i


def crop_side(source: str) -> float:
    """Crop size as a share of the shorter image side. CCTV hands are smaller in the frame."""
    return 0.62 if source in ("pskus", "jurmala") else 0.85


def track(frames: np.ndarray, side_frac: float, fps: float = FPS) -> np.ndarray:
    """Square crop per frame, [T, 3] = (cx, cy, side), following where things move.

    Rubbing hands are the strongest motion in view. Each frame looks at motion within about 1 s,
    plus a weak whole-clip average that keeps the crop steady when the hands pause. Uses no labels.
    """
    t, h, w = frames.shape[:3]
    side = side_frac * min(h, w)
    home = np.tile([w / 2, h / 2, side], (t, 1))
    if t < 3:
        return home
    g = 8
    small = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (w // g, h // g), interpolation=cv2.INTER_AREA)
                      for f in frames]).astype(np.float32)
    d = np.clip(np.abs(np.diff(small, axis=0, prepend=small[:1])) - 6, 0, 40)
    c = np.concatenate([np.zeros((1, *d.shape[1:]), np.float64), np.cumsum(d, 0, dtype=np.float64)])
    r, i = round(fps), np.arange(t)
    lo, hi = np.maximum(0, i - r), np.minimum(t, i + r + 1)
    heat = (c[hi] - c[lo]) / (hi - lo)[:, None, None] + 0.3 * d.mean(0)
    k = max(3, int(0.7 * side / g)) | 1
    out = home.copy()
    for j in range(t):
        b = cv2.blur(heat[j], (k, k), borderType=cv2.BORDER_CONSTANT)
        if b.max() > 0.05:
            ys, xs = np.nonzero(b >= 0.9 * b.max())
            out[j, :2] = xs.mean() * g + g / 2, ys.mean() * g + g / 2
    for ax, size in ((0, w), (1, h)):
        pad = np.pad(out[:, ax], r, mode="edge")
        out[:, ax] = np.clip(np.convolve(pad, np.ones(2 * r + 1) / (2 * r + 1), "valid"), side / 2, size - side / 2)
    return out


def crop(frames: np.ndarray, boxes: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Crop to SIZE x SIZE. With rng, apply one random view change to the whole clip."""
    angle, flip, gain, bias, zoom, shift = 0.0, False, np.ones(3), 0.0, 1.0, np.zeros(2)
    if rng is not None:
        angle, flip, zoom = rng.uniform(-180, 180), rng.random() < 0.5, rng.uniform(0.75, 1.3)
        shift = rng.uniform(-0.08, 0.08, 2)
        gain, bias = rng.uniform(0.7, 1.35) * rng.uniform(0.88, 1.12, 3), rng.uniform(-20, 20)
    lut = np.clip(np.arange(256)[:, None] * gain + bias, 0, 255).astype(np.uint8).reshape(1, 256, 3)
    out = np.empty((len(frames), SIZE, SIZE, 3), np.uint8)
    for i, (f, (cx, cy, side)) in enumerate(zip(frames, boxes)):
        side = side * zoom
        cx, cy = cx + shift[0] * side, cy + shift[1] * side
        M = cv2.getRotationMatrix2D((cx, cy), angle, SIZE / side)
        M[:, 2] += SIZE / 2 - np.array([cx, cy])
        g = cv2.warpAffine(f, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                           borderValue=(114, 114, 114))
        if rng is not None:
            g = cv2.LUT(g, lut)
            g = g[:, ::-1] if flip else g
        out[i] = g
    return out


class Backbone:
    """Frozen DINOv2 ViT-S/14. Feature = CLS token + mean patch token (768 numbers per frame)."""
    dim = 768

    def __init__(self, device: str | None = None, name: str | None = None):
        import timm
        self.name = name or BACKBONE
        self.device = device or best_device()
        self.half = self.device != "cpu"
        m = timm.create_model(self.name, pretrained=True, num_classes=0, img_size=SIZE).eval().to(self.device)
        self.dim = 2 * m.num_features
        self.model = m.half() if self.half else m
        self.mean = torch.tensor(MEAN * 255, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD * 255, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, crops: np.ndarray, batch: int = 128) -> np.ndarray:
        out = []
        for i in range(0, len(crops), batch):
            x = torch.from_numpy(crops[i:i + batch]).to(self.device).permute(0, 3, 1, 2).float()
            x = (x - self.mean) / self.std
            t = self.model.forward_features(x.half() if self.half else x)
            n = self.model.num_prefix_tokens
            out.append(torch.cat([t[:, 0], t[:, n:].mean(1)], 1).float().cpu().numpy())
        return np.concatenate(out).astype(np.float16) if out else np.zeros((0, self.dim), np.float16)


def load(video: Video, views: int):
    frames, idx, native, n = read_video(video.path)
    if len(frames) < FPS:
        return video, None
    boxes = track(frames, crop_side(video.source))
    # Kaggle, METC and own clips get augmented views in every split so people can be rotated
    # through train and test later. Scoring always uses view 0.
    many = video.split == "train" or video.source in ("kaggle", "metc", "own")
    crops = [crop(frames, boxes)]
    for v in range(1, views if many else 1):
        crops.append(crop(frames, boxes, np.random.default_rng(zlib.crc32(f"{video.uid}/{v}".encode()))))
    return video, dict(crops=crops, idx=idx, native=native, n=n, boxes=boxes.astype(np.float32))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", default="0/1", help="i/n: do every n-th video starting at i (one process per GPU)")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    FEATURES.mkdir(parents=True, exist_ok=True)
    todo = [v for v in discover(a.sources.split(",")) if v.split != "skip" and not (FEATURES / f"{v.uid}.npz").exists()]
    todo.sort(key=lambda v: v.split == "train")       # held-out videos first: they are needed to score the model
    i, n = map(int, a.shard.split("/"))
    todo = todo[i::n][:a.limit]
    print(f"{len(todo)} videos to extract", flush=True)
    net, done, skipped, frames = Backbone(), 0, [], 0
    import time
    t0 = time.time()
    with ThreadPoolExecutor(6) as pool:
        for s in range(0, len(todo), 12):     # small chunks keep memory bounded
            for video, d in pool.map(lambda v: load(v, a.views), todo[s:s + 12]):
                if d is None:
                    skipped.append(video.uid)
                    continue
                crops = d.pop("crops")
                emb = np.stack([net(c) for c in crops])           # [views, T, 768]
                tmp = FEATURES / f".{video.uid}.tmp.npz"
                np.savez(tmp, emb=emb, **d)
                os.replace(tmp, FEATURES / f"{video.uid}.npz")
                done += 1
                frames += emb.shape[0] * emb.shape[1]
            el = time.time() - t0
            print(f"{s + 12}/{len(todo)}  {frames / el:.0f} img/s  {el / 60:.1f} min", flush=True)
    print("done", done, "skipped", len(skipped), skipped[:20], flush=True)


if __name__ == "__main__":
    main()
