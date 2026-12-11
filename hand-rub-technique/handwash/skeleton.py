"""Hand skeletons (MediaPipe, 21 points per hand) as a second input next to the image features.

    python -m handwash.skeleton --sources kaggle,metc [--workers 4]

Skeleton points do not depend on wet or dry skin, background or light, which is where the image model
struggles on new cameras. They are unreliable when the hands hide each other, so they are an extra input,
never the only one. Frames are sampled exactly like handwash.extract, so row t matches feature row t.
Saved per video in data/skeleton/<uid>.npz: lm [T, 2, 21, 3] (hands ordered left to right), n [T] hands found.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .sources import ROOT, discover

SKELETON = ROOT / "data" / "skeleton"
DIM = 2 * 21 * 3 + 2 + 5           # two canonical hands, presence, relation between the hands


def landmarks(frames, video_mode: bool = True):
    """frames: RGB images -> lm [T, 2, 21, 3] in image shares (x, y) and MediaPipe depth, n [T]."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models" / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3, min_tracking_confidence=0.3))
    lm, n = np.zeros((len(frames), 2, 21, 3), np.float32), np.zeros(len(frames), np.int8)
    for t, f in enumerate(frames):
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f))
        res = det.detect_for_video(img, t * 100) if video_mode else det.detect(img)
        hands = sorted((np.array([[p.x, p.y, p.z] for p in h], np.float32) for h in res.hand_landmarks), key=lambda h: h[0, 0])
        for k, h in enumerate(hands[:2]):
            lm[t, k] = h
        n[t] = min(len(hands), 2)
    det.close()
    return lm, n


def features(lm: np.ndarray, n: np.ndarray, aspect: float = 4 / 3) -> np.ndarray:
    """[T, DIM]: each hand in its own frame (wrist at 0, wrist->middle knuckle pointing up, unit size),
    which does not change with rotation, distance or position; plus presence and how the hands sit together."""
    T = len(n)
    out = np.zeros((T, DIM), np.float32)
    p = lm.copy()
    p[..., 0] *= aspect                                  # make x and y the same scale
    axes = []
    for k in range(2):
        has = n > k
        v = p[:, k, 9, :2] - p[:, k, 0, :2]
        size = np.linalg.norm(v, axis=1) + 1e-6
        c, s = v[:, 1] / size, v[:, 0] / size            # rotate so the hand points along +y
        rel = (p[:, k, :, :2] - p[:, k, :1, :2]) / size[:, None, None]
        x = rel[..., 0] * c[:, None] - rel[..., 1] * s[:, None]
        y = rel[..., 0] * s[:, None] + rel[..., 1] * c[:, None]
        z = (p[:, k, :, 2] - p[:, k, :1, 2]) / size[:, None]
        block = np.stack([x, y, z], -1).reshape(T, 63)
        out[:, 63 * k:63 * (k + 1)] = np.where(has[:, None], block, 0)
        out[:, 126 + k] = has
        axes.append((v / size[:, None], size))
    both = n >= 2
    (a, sa), (b, sb) = axes
    d = (p[:, 1, 0, :2] - p[:, 0, 0, :2]) / sa[:, None]
    rel = np.stack([d[:, 0], d[:, 1], (a * b).sum(1), a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.log(sb / sa)], 1)
    out[:, 128:] = np.where(both[:, None], np.clip(rel, -5, 5), 0)
    return out


def flip(f: np.ndarray) -> np.ndarray:
    """The same features for the mirror image. In each hand's own frame only x changes sign; the left-to-right
    order of the hands swaps; the second wrist seen from the first becomes (dx, -dy) * size ratio; the angle
    terms keep their value and the size ratio inverts."""
    g = f.copy()
    h = f[:, :126].reshape(-1, 2, 21, 3).copy()
    h[..., 0] *= -1
    g[:, :126] = h[:, ::-1].reshape(-1, 126)
    g[:, 126], g[:, 127] = f[:, 127], f[:, 126]
    both = (f[:, 126] * f[:, 127]) > 0
    ratio = np.exp(-f[:, 132])                           # size of hand A / hand B
    g[:, 128] = np.where(both, f[:, 128] * ratio, 0)
    g[:, 129] = np.where(both, -f[:, 129] * ratio, 0)
    g[:, 132] = -f[:, 132]
    g[:, 128:] = np.clip(g[:, 128:], -5, 5)
    return g


def load(uid: str, length: int) -> np.ndarray | None:
    f = SKELETON / f"{uid}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        lm, n = z["lm"], z["n"]
    if len(n) != length:
        return None
    return features(lm, n)


def _one(v):
    from .evaluate_live import frames_at_10fps
    frames, idx, native, total = frames_at_10fps(v.path)
    lm, n = landmarks(frames)
    tmp = SKELETON / f".{v.uid}.tmp.npz"
    np.savez_compressed(tmp, lm=lm, n=n, idx=idx)
    os.replace(tmp, SKELETON / f"{v.uid}.npz")
    return v.uid, len(n), float((n > 0).mean()), float((n == 2).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="kaggle,metc")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    SKELETON.mkdir(parents=True, exist_ok=True)
    todo = [v for v in discover(a.sources.split(",")) if v.split != "skip" and not (SKELETON / f"{v.uid}.npz").exists()]
    todo.sort(key=lambda v: v.split == "train")
    print(f"{len(todo)} videos", flush=True)
    t0, seen = time.time(), []
    with Pool(a.workers) as pool:
        for i, (uid, T, one, two) in enumerate(pool.imap_unordered(_one, todo), 1):
            seen.append((one, two))
            if i % 20 == 0 or i == len(todo):
                s = np.array(seen)
                print(f"{i}/{len(todo)}  {(time.time() - t0) / 60:.1f} min  hands found: one or more {s[:, 0].mean():.0%}, both {s[:, 1].mean():.0%}", flush=True)


if __name__ == "__main__":
    main()
