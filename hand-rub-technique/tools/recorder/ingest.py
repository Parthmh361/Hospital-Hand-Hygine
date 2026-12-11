"""Ingest clips recorded outside the tool (phone gallery) into data/own, and check the collection.

python -m tools.recorder.ingest <files_or_folder> --person p01 [--protocol none|per_step --step K] \
    [--background b1] [--lighting l1] --consent
python -m tools.recorder.ingest --check [--out data/own]
Files are COPIED (never moved). Non-mp4 containers are re-encoded to mp4 (mp4v) with OpenCV.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2

from tools.recorder import protocols as P
from tools.recorder.record_guided import clip_paths, next_index

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".3gp", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg"}
TARGET_PER_STEP = 10
TARGET_PEOPLE = 4


def find_videos(inputs: list[str]) -> list[Path]:
    found: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            found += sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXTS and not f.name.startswith("."))
        elif p.is_file():
            found.append(p)
        else:
            print(f"not found: {p}", file=sys.stderr)
    return found


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(path: Path) -> tuple[float, int, int, int]:
    """(fps, width, height, frames counted by decoding)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    if not fps or fps < 1 or fps > 240:
        fps = 30.0
    return float(fps), w, h, n


def transcode(src: Path, dst: Path, fps: float) -> int:
    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        wr.write(fr)
        n += 1
    cap.release()
    wr.release()
    return n


def known_hashes(out: Path, person: str) -> set[str]:
    hs = set()
    for m in (out / person / "meta").glob("*.json") if (out / person / "meta").exists() else []:
        try:
            hs.add(json.loads(m.read_text()).get("source_sha1", ""))
        except Exception:  # noqa: BLE001
            pass
    return hs


def ingest_one(src: Path, args, out: Path) -> str | None:
    digest = sha1_of(src)
    if digest in known_hashes(out, args.person):
        print(f"skip (already ingested): {src.name}")
        return None
    fps, w, h, n = probe(src)
    if n == 0:
        print(f"skip (no decodable frames): {src}", file=sys.stderr)
        return None
    when = datetime.fromtimestamp(src.stat().st_mtime)
    step = args.step if args.protocol == "per_step" else None
    protocol = "per_step" if step else "ingest"
    sos = f"s{step}" if step else "unk"
    cid = P.make_clip_id(args.person, when, protocol, sos, next_index(out, args.person, protocol, sos))
    paths = clip_paths(out, args.person, cid)
    paths["video"].parent.mkdir(parents=True, exist_ok=True)
    reencoded = src.suffix.lower() != ".mp4"
    if reencoded:
        n = transcode(src, paths["video"], fps)
    else:
        shutil.copy2(src, paths["video"])
    meta = {"clip_id": cid, "person_id": args.person, "recorded_at": when.astimezone().isoformat(timespec="seconds"),
            "source": "phone-import", "fps": round(fps, 3), "width": w, "height": h, "num_frames": n,
            "duration_s": round(n / fps, 3), "protocol": "per_step" if step else "none",
            "prompted_step": step, "prompted_sequence": None, "mistake_type": None, "skipped_steps": [],
            "background_id": args.background, "lighting_id": args.lighting, "consent": True, "notes": args.notes,
            "schema": P.SCHEMA, "class_scheme": P.CLASS_SCHEME, "ingested": True, "reencoded": reencoded,
            "original_suffix": src.suffix.lower(), "source_sha1": digest}
    paths["meta"].parent.mkdir(parents=True, exist_ok=True)
    if step:
        labels = P.whole_clip_labels(step, n)
        doc = P.label_document(labels, fps, cid)
        paths["label_json"].parent.mkdir(parents=True, exist_ok=True)
        paths["label_json"].write_text(json.dumps(doc), encoding="utf-8")
        paths["label_csv"].write_text(P.labels_csv(labels, fps), encoding="utf-8")
        meta["label_source"] = "auto-guided (weak whole-clip label)"
    else:
        print(f"needs manual tagging: {paths['video']}")
    paths["meta"].write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"ingested {src.name} -> {cid} ({n} frames, {fps:.2f} fps{', re-encoded' if reencoded else ''})")
    return cid


# ------------------------------------------------------------------ --check
def _step_of(cid: str, meta: dict | None) -> int | None:
    if meta and meta.get("prompted_step"):
        return int(meta["prompted_step"])
    m = re.search(r"_s([1-7])_\d+$", cid)
    return int(m.group(1)) if m else None


def check(out: Path, target: int = TARGET_PER_STEP, min_people: int = TARGET_PEOPLE) -> tuple[int, list[str], str]:
    problems: list[str] = []
    counts: dict[str, dict[str, int]] = {}
    for pdir in sorted(d for d in out.glob("*") if (d / "Videos").is_dir()):
        person = pdir.name
        row = counts.setdefault(person, {**{str(s): 0 for s in range(1, 8)}, "seq": 0, "other": 0})
        for vid in sorted((pdir / "Videos").glob("*.mp4")):
            cid = vid.stem
            mpath = pdir / "meta" / f"{cid}.json"
            meta = None
            if not mpath.exists():
                problems.append(f"missing meta: {mpath}")
            else:
                try:
                    meta = json.loads(mpath.read_text())
                except Exception as e:  # noqa: BLE001
                    problems.append(f"bad meta json: {mpath} ({e})")
            labels = sorted((pdir / "Annotations").glob(f"Annotator*/{cid}.json"))
            cap = cv2.VideoCapture(str(vid))
            vframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if meta and meta.get("num_frames") not in (None, vframes):
                problems.append(f"meta num_frames {meta['num_frames']} != video frames {vframes}: {vid}")
            if not labels:
                problems.append(f"missing labels (needs tagging): {vid}")
            labelled_ok = False
            for lp in labels:
                try:
                    doc = json.loads(lp.read_text())
                    ln = len(doc["labels"])
                    if ln != vframes:
                        problems.append(f"label length {ln} != frame count {vframes}: {lp}")
                    else:
                        labelled_ok = True
                    bad = [x for x in doc["labels"] if not (0 <= x.get("code", -1) <= 7 and x.get("is_washing") in (0, 1))]
                    if bad:
                        problems.append(f"invalid label entries ({len(bad)}): {lp}")
                except Exception as e:  # noqa: BLE001
                    problems.append(f"unreadable label: {lp} ({e})")
            if not labelled_ok:
                continue
            step = _step_of(cid, meta)
            if step and (not meta or not meta.get("mistake_type")):
                row[str(step)] += 1
            elif meta and meta.get("prompted_sequence"):
                row["seq"] += 1
            else:
                row["other"] += 1
    cols = [str(s) for s in range(1, 8)] + ["seq", "other"]
    lines = ["person  " + " ".join(f"{('s' + c) if c.isdigit() else c:>5}" for c in cols)]
    for person, row in counts.items():
        lines.append(f"{person:<8}" + " ".join(f"{row[c]:>5}" for c in cols))
    lines.append(f"{'target':<8}" + " ".join(f"{target:>5}" for _ in range(7)) + "    -     -")
    for person, row in counts.items():
        short = [f"s{s}:{row[str(s)]}/{target}" for s in range(1, 8) if row[str(s)] < target]
        if short:
            lines.append(f"  {person} below target: {', '.join(short)}")
    done = sum(1 for r in counts.values() if all(r[str(s)] >= target for s in range(1, 8)))
    lines.append(f"people: {len(counts)} recorded, {done} complete (target >= {min_people} people with {target} per step)")
    return (1 if problems else 0), problems, "\n".join(lines)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Ingest outside-recorded clips into data/own, or --check the collection.")
    ap.add_argument("inputs", nargs="*", help="video files or folders")
    ap.add_argument("--person")
    ap.add_argument("--protocol", default="none", choices=["none", "per_step"])
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--background", default="b1")
    ap.add_argument("--lighting", default="l1")
    ap.add_argument("--notes", default="")
    ap.add_argument("--consent", action="store_true")
    ap.add_argument("--out", default="data/own")
    ap.add_argument("--check", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out)
    if args.check:
        rc, problems, table = check(out)
        print(table)
        print(f"\n{len(problems)} problem(s)")
        for p in problems:
            print("  - " + p)
        return rc
    if not args.consent:
        print("REFUSED: pass --consent to confirm the person filmed agreed to be recorded.", file=sys.stderr)
        return 2
    if not args.person or not P.PERSON_RE.match(args.person):
        print("REFUSED: --person must be a pseudonym like p01.", file=sys.stderr)
        return 2
    if args.protocol == "per_step" and not (args.step and 1 <= args.step <= 7):
        print("--protocol per_step needs --step K (1..7)", file=sys.stderr)
        return 2
    if args.protocol == "none" and args.step:
        args.protocol = "per_step"  # --step K implies a per-step clip
    vids = find_videos(args.inputs)
    if not vids:
        print("no videos found", file=sys.stderr)
        return 1
    done = [c for c in (ingest_one(v, args, out) for v in vids) if c]
    print(f"{len(done)}/{len(vids)} clip(s) ingested")
    return 0


if __name__ == "__main__":
    sys.exit(main())
