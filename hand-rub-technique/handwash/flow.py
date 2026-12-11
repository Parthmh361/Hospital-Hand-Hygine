"""Movement features (dense optical flow) inside the hand crop, as an extra input next to the image features.

    python -m handwash.flow --sources pskus,metc,kaggle [--workers 8]

Rubbing steps differ in how the hands move: thumbs, fingertips and wrists turn in circles, palm to palm and back of
hands slide back and forth. Optical flow sees that even when the hands hide each other, where hand points cannot.
Per frame (10 fps), from the motion between the previous and the current crop (the same crop as feature view 0):
  16  how much moves in each cell of a 4 x 4 grid
   8  direction histogram, turned so the strongest direction comes first (the camera's rotation does not matter)
   9  rotation (curl), spreading (divergence), speed, share of moving pixels, turning speed of the main direction
Saved per video in data/flow/<uid>.npz (f [T, DIM]); rows match the feature rows.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np

from .extract import FEATURES, FPS, crop, read_video
from .sources import ROOT, discover

FLOW = ROOT / "data" / "flow"
DIM = 33
SIDE = 112


def frame_features(flow: np.ndarray, prev_angle: float) -> tuple[np.ndarray, float]:
    dx, dy = flow[..., 0], flow[..., 1]
    mag = np.hypot(dx, dy) / SIDE * FPS                      # crop widths per second
    out = np.zeros(DIM, np.float32)
    g = mag.reshape(4, SIDE // 4, 4, SIDE // 4).mean((1, 3))
    out[:16] = g.ravel()
    ang = np.arctan2(dy, dx)
    hist = np.bincount(((ang.ravel() + np.pi) / (2 * np.pi) * 8).astype(int) % 8, weights=mag.ravel(), minlength=8)
    hist = hist / (hist.sum() + 1e-6)
    out[16:24] = np.roll(hist, -int(hist.argmax()))
    du_dy, du_dx = np.gradient(dx)
    dv_dy, dv_dx = np.gradient(dy)
    curl, div = dv_dx - du_dy, du_dx + dv_dy
    w = mag / (mag.sum() + 1e-6)
    main = float(np.arctan2((dy * mag).sum(), (dx * mag).sum()))
    turn = (main - prev_angle + np.pi) % (2 * np.pi) - np.pi if np.isfinite(prev_angle) else 0.0
    out[24:] = [(curl * w).sum(), np.abs(curl).mean(), (div * w).sum(), np.abs(div).mean(),
                mag.mean(), mag.std(), (mag > 0.05).mean(), turn * FPS / np.pi, abs(turn) * FPS / np.pi]
    return np.clip(out, -20, 20), main


def crop_flow(crops: np.ndarray, prev_gray: np.ndarray | None = None, prev_angle: float = np.nan):
    """Movement features for consecutive hand crops (RGB, any size). Returns (features [T, DIM], last gray, last angle)
    so a live stream can continue where the previous chunk ended."""
    gray = [cv2.resize(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), (SIDE, SIDE), interpolation=cv2.INTER_AREA) for c in crops]
    out = np.zeros((len(gray), DIM), np.float32)
    for t, g in enumerate(gray):
        if prev_gray is not None:
            f = cv2.calcOpticalFlowFarneback(prev_gray, g, None, 0.5, 3, 13, 3, 5, 1.1, 0)
            out[t], prev_angle = frame_features(f, prev_angle)
        elif t + 1 < len(gray):
            out[t] = 0
        prev_gray = g
    return out, prev_gray, prev_angle


def video_features(frames: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    out, _, _ = crop_flow(crop(frames, boxes))
    if len(out) > 1:
        out[0] = out[1]                      # the first frame has no previous one
    return out


def flip(f: np.ndarray) -> np.ndarray:
    """The same features for the mirror image: grid columns reverse, the turned histogram reverses after its first
    bin, and rotation and turning change sign."""
    g = f.copy()
    g[:, :16] = f[:, :16].reshape(-1, 4, 4)[:, :, ::-1].reshape(-1, 16)
    g[:, 17:24] = f[:, 23:16:-1]
    g[:, 24] = -f[:, 24]
    g[:, 31] = -f[:, 31]
    return g


def load(uid: str, length: int) -> np.ndarray | None:
    f = FLOW / f"{uid}.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        x = z["f"]
    return x if len(x) == length else None


def _one(v):
    cv2.setNumThreads(1)
    with np.load(FEATURES / f"{v.uid}.npz") as z:
        boxes, n_rows = z["boxes"], z["emb"].shape[1]
    frames, _, _, _ = read_video(v.path)
    frames = frames[:n_rows]
    if len(frames) != n_rows or len(boxes) != n_rows:
        return v.uid, "length mismatch"
    tmp = FLOW / f".{v.uid}.tmp.npz"
    np.savez(tmp, f=video_features(frames, boxes))
    os.replace(tmp, FLOW / f"{v.uid}.npz")
    return v.uid, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="pskus,metc,kaggle")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    FLOW.mkdir(parents=True, exist_ok=True)
    todo = [v for v in discover(a.sources.split(",")) if v.split != "skip" and (FEATURES / f"{v.uid}.npz").exists()
            and not (FLOW / f"{v.uid}.npz").exists()]
    todo.sort(key=lambda v: v.split == "train")
    print(f"{len(todo)} videos", flush=True)
    t0, bad = time.time(), []
    with Pool(a.workers) as pool:
        for i, (uid, status) in enumerate(pool.imap_unordered(_one, todo, chunksize=4), 1):
            if status != "ok":
                bad.append(uid)
            if i % 100 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {(time.time() - t0) / 60:.1f} min  problems {len(bad)}", flush=True)
    print("done; problems:", bad[:10], flush=True)


if __name__ == "__main__":
    main()
