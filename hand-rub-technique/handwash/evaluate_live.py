"""Score the app's own path on labelled held-out videos: frames -> hand finding -> crop -> model.

    python -m handwash.evaluate_live --split val --sources kaggle,metc [--follow hands|motion|both]

The offline evaluation (handwash.evaluate) uses features computed with the motion-following crop used in
training. The app finds hands with MediaPipe and crops around them instead. This checks that the app is
as accurate as the offline numbers say. PSKUS is left out by default: its ceiling cameras are not what the
app is for.
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
from sklearn.metrics import f1_score

from .extract import FPS, Backbone, crop, crop_side, track
from .grader import DETECT_H, WORK_H, HandCrop, Hands
from .labels import CLASSES, IGNORE
from .sources import ROOT, discover
from .train import RUNS, eval_target, fold_wrists, load_labels, load_model, predict


def frames_at_10fps(path):
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, idx, i, nxt = [], [], 0, 0.0
    while cap.grab():
        if i >= nxt - 1e-6 and len(out) < 300 * FPS:
            ok, f = cap.retrieve()
            if ok:
                h, w = f.shape[:2]
                out.append(cv2.cvtColor(cv2.resize(f, (round(w * DETECT_H / h), DETECT_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
                idx.append(i)
            nxt += native / FPS
        i += 1
    return out, np.array(idx), native, i


def crops_for(frames, source, follow):
    small = np.stack([cv2.resize(f, (round(f.shape[1] * WORK_H / f.shape[0]), WORK_H), interpolation=cv2.INTER_AREA) for f in frames])
    if follow == "motion":
        return crop(small, track(small, crop_side(source))), None
    hands, place, boxes, found = Hands(), HandCrop(), [], []
    for f in frames:
        b = hands(f)
        found.append(len(b) > 0)
        boxes.append(place(b, *small.shape[1:3]))
    return crop(small, np.stack(boxes)), float(np.mean(found))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(RUNS / "final" / "model.pt"))
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--sources", default="kaggle,metc")
    ap.add_argument("--follow", default="both", choices=["hands", "motion", "both"])
    a = ap.parse_args()
    from pathlib import Path
    net, device = load_model(Path(a.model))
    bb = Backbone()
    modes = ["motion", "hands"] if a.follow == "both" else [a.follow]
    res = {}
    for src in a.sources.split(","):
        vids = [v for v in discover([src]) if v.split == a.split]
        ys, ps, seen = [], {m: [] for m in modes}, []
        for v in vids:
            frames, idx, native, n = frames_at_10fps(v.path)
            if len(frames) < FPS:
                continue
            step, _, n_ann = load_labels(v, dict(n=n, native=native, idx=idx), 0.5)
            if n_ann == 0:
                continue
            y = eval_target(step)
            if src == "metc":
                y = np.where(y == 0, IGNORE, y)
            ys.append(y)
            for m in modes:
                c, share = crops_for(frames, src, m)
                if share is not None:
                    seen.append(share)
                p, _ = predict(net, bb(c), device)
                ps[m].append(fold_wrists(p.argmax(1), src))
        y = np.concatenate(ys)
        k = y != IGNORE
        labels = np.unique(y[k])
        res[src] = dict(videos=len(ys), hands_found=round(float(np.mean(seen)), 3) if seen else None)
        for m in modes:
            p = np.concatenate(ps[m])
            res[src][m] = dict(macro_f1=round(float(f1_score(y[k], p[k], labels=labels, average="macro", zero_division=0)), 3),
                               accuracy=round(float((p[k] == y[k]).mean()), 3),
                               per_class={CLASSES[c]: round(float(f), 2) for c, f in
                                          zip(labels, f1_score(y[k], p[k], labels=labels, average=None, zero_division=0))})
        print(src, json.dumps(res[src]), flush=True)
    out = ROOT / "reports" / f"eval_live_{Path(a.model).parent.name}_{a.split}.json"
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
