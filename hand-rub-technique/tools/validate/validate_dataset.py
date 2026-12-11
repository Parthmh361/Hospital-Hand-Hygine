"""Dataset validation. python -m tools.validate.validate_dataset --data-root <raw> [--sources ...] [--full-decode]

Checks: label length vs frame count, annotator agreement/kappa, duplicates across splits,
class seconds per split. Per-video results are cached in cache/validation/<source>/<uid>.json
(keyed by size+mtime of video and annotations), so re-runs only process new videos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from handwash.labels import CLASSES, IGNORE, OTHER_OR_WRISTS, ZENODO_TO_OURS
from . import checks
from .sources import SOURCE_NAMES, discover, scan_orphans

ROOT = Path(__file__).resolve().parents[2]
MARGIN = 15          # +-0.5 s at 30 fps, as specified
TRAIN_MARGIN_S = 0.25  # what handwash.extract uses


def head_hash(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha1(f.read(4 << 20)).hexdigest()


def full_hash(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def probe_video(path: Path, full: bool) -> dict:
    r = {"opened": False, "size": path.stat().st_size}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return r
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    r.update(opened=True, declared_frames=n, fps=fps, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
             height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), duration_s=(n / fps if fps else None))
    ok = {}
    for name, idx in (("first", 0), ("middle", n // 2), ("last", max(n - 1, 0))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok[name] = bool(cap.read()[0])
    r["decode_ok"] = ok
    if full:
        cap.release()
        cap = cv2.VideoCapture(str(path))
        c = 0
        while cap.grab():
            c += 1
        r["decoded_frames"] = c
    cap.release()
    return r


def load_ann(path: Path) -> dict:
    try:
        d = json.loads(path.read_text())
        lab = d["labels"]
        codes = np.array([x["code"] for x in lab])
        wash = np.array([int(x["is_washing"]) for x in lab])
        return {"ok": True, "codes": codes, "washing": wash,
                "flags": {k: int(d.get(k, 0)) for k in ("is_ring_present", "is_armband_present", "is_long_nails_present")}}
    except Exception as e:  # noqa: BLE001 - report, never crash
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:100]}"}


def csv_consistent(json_path: Path, codes: np.ndarray, wash: np.ndarray):
    p = json_path.with_suffix(".csv")
    if not p.exists():
        return None
    try:
        rows = [r.split(",") for r in p.read_text().strip().splitlines()[1:]]
        w = np.array([int(r[1]) for r in rows]); c = np.array([int(r[2]) for r in rows])
        return bool(len(w) == len(wash) and (w == wash).all() and (c == codes).all())
    except Exception:  # noqa: BLE001
        return False


def analyze(args) -> dict:
    v, full = args
    rec = {"uid": v.uid, "source": v.source, "path": str(v.path), "group": v.group, "split": v.split,
           "name": v.path.name}
    rec["video"] = probe_video(v.path, full)
    rec["head_sha1"] = head_hash(v.path)
    vid = rec["video"]
    n = vid.get("decoded_frames", vid.get("declared_frames", 0)) if vid["opened"] else 0
    rec["n_frames_used"] = n
    rec["frames_are_decoded"] = "decoded_frames" in vid
    fps = vid.get("fps") or 30.0
    if v.clip_label is not None:
        rec["clip_label"] = v.clip_label
        rec["train_counts"] = {str(v.clip_label): n}
        rec["annotators"] = []
        return rec
    anns, parsed = [], []
    for p in v.annotations:
        a = load_ann(p)
        info = {"name": p.parent.name, "ok": a["ok"]}
        if a["ok"]:
            info.update(n_labels=len(a["codes"]), bad_codes=int(((a["codes"] < 0) | (a["codes"] > 7)).sum()),
                        len_matches_video=len(a["codes"]) == n,
                        len_diff=len(a["codes"]) - n, csv_consistent=csv_consistent(p, a["codes"], a["washing"]),
                        washing_s=float(a["washing"].sum() / fps), flags=a["flags"],
                        zen_seconds=[float(((a["codes"] == c) & (a["washing"] == 1)).sum() / fps) for c in range(8)])
            parsed.append((p.parent.name, a))
        else:
            info["error"] = a["error"]
        anns.append(info)
    rec["annotators"] = anns
    use = [(nm, a) for nm, a in parsed if len(a["codes"]) == n and not ((a["codes"] < 0) | (a["codes"] > 7)).any()]
    rec["n_annotators_used"] = len(use)
    rec["annotator_names_used"] = [nm for nm, _ in use]
    if use:
        codes = ZENODO_TO_OURS[np.stack([a["codes"] for _, a in use])]
        wash = np.stack([a["washing"] for _, a in use])
        step, active = checks.consensus(codes, wash, v.wrists_labelled)
        kept, lost = checks.consensus_loss(step, MARGIN)
        rec["consensus"] = {"frames": n, "majority_kept": kept, "lost_to_margin15": lost,
                            "washing_s": float((active == 1).sum() / fps)}
        if len(use) >= 2:
            rec["agreement"] = checks.agreement_stats(codes, wash, MARGIN)
            rec["agreement"]["names"] = [nm for nm, _ in use]
    # exactly what training sees
    step, active, n_ann = v.frame_labels(n, round(TRAIN_MARGIN_S * fps))
    vals, cnt = np.unique(step, return_counts=True)
    rec["train_counts"] = {str(int(a)): int(b) for a, b in zip(vals, cnt)}
    rec["train_n_annotators"] = n_ann
    return rec


def cache_key(v) -> str:
    parts = [v.path] + list(v.annotations)
    return "|".join(f"{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in parts)


def run_one(args):
    v, full, cache_dir = args
    cf = cache_dir / v.source / f"{v.uid}.json"
    key = cache_key(v) + f"|full={full}"
    if cf.exists():
        try:
            c = json.loads(cf.read_text())
            if c.get("_key") == key:
                return c["rec"]
        except Exception:  # noqa: BLE001
            pass
    try:
        rec = analyze((v, full))
    except Exception as e:  # noqa: BLE001
        rec = {"uid": v.uid, "source": v.source, "path": str(v.path), "group": v.group, "split": v.split,
               "name": v.path.name, "error": f"{type(e).__name__}: {e}", "annotators": [], "video": {"opened": False}}
    cf.parent.mkdir(parents=True, exist_ok=True)
    cf.write_text(json.dumps({"_key": key, "rec": rec}))
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--sources", default=",".join(SOURCE_NAMES))
    ap.add_argument("--full-decode", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--cache", default=str(ROOT / "cache" / "validation"))
    a = ap.parse_args(argv)
    names = [s for s in a.sources.split(",") if s]
    videos, missing = discover(Path(a.data_root), names)
    cache = Path(a.cache)
    jobs = [(v, a.full_decode, cache) for v in videos]
    with mp.Pool(min(a.workers, 3)) as pool:
        recs = list(tqdm(pool.imap(run_one, jobs, chunksize=4), total=len(jobs), desc="videos"))
    from .report import aggregate, write_reports
    orphans = {n: scan_orphans(Path(a.data_root), n) for n in names}
    agg = aggregate(recs, missing, orphans, a.full_decode)
    # duplicates: head hash + size, then full hash on collisions
    groups = defaultdict(list)
    for r in recs:
        if r["video"].get("opened") or r["video"].get("size"):
            groups[(r["head_sha1"], r["video"]["size"])].append(r)
    dups = []
    for (h, sz), rs in groups.items():
        if len(rs) > 1:
            by_full = defaultdict(list)
            for r in rs:
                by_full[full_hash(Path(r["path"]))].append(r)
            for fh, same in by_full.items():
                if len(same) > 1:
                    dups.append({"sha1": fh, "files": [x["uid"] for x in same], "splits": sorted({x["split"] for x in same}),
                                 "groups": sorted({f'{x["source"]}/{x["group"]}' for x in same}),
                                 "cross_split": len({x["split"] for x in same}) > 1})
    agg["duplicates"] = dups
    write_reports(Path(a.out), recs, agg)
    print(f"wrote {a.out}/dataset_validation.json and .md; {len(recs)} videos; missing={list(missing)}")


if __name__ == "__main__":
    sys.exit(main())
