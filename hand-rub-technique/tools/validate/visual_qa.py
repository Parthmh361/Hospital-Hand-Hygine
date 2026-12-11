"""Visual QA contact sheets + motion-box crop check.

    python -m tools.validate.visual_qa --data-root data/raw --out reports/visual_qa [--per-class 24] [--seed 0]
    python -m tools.validate.visual_qa --data-root data/raw --out reports/visual_qa --crop-check --model models/hand_landmarker.task
"""
from __future__ import annotations

import argparse
import json
import os
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from handwash import sources
from handwash.labels import CLASSES, IGNORE, ZENODO_TO_OURS, mask_transitions

NOT_WASHING = 8
CLASS_NAMES = list(CLASSES) + ["not washing"]
TILE_W, IMG_H, CAP_H, COLS = 256, 192, 30, 6


def discover_videos(data_root, names=("pskus", "jurmala", "metc", "kaggle")):
    sources.RAW = Path(data_root)
    out = []
    for n in names:
        try:
            out += sources.SOURCES[n]()
        except (FileNotFoundError, OSError):
            print(f"source {n}: not available", flush=True)
    return out


def frame_classes(video, margin=15):
    """Per-frame class (0-7, 8 = all annotators say not washing, -1 = ignore) or None. Only frames where
    ALL annotators agree and are >= margin frames from any change."""
    if video.clip_label is not None:
        cap = cv2.VideoCapture(str(video.path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
        if n < 4 * margin:
            return None
        c = np.full(n, video.clip_label); c[:max(margin, n // 10)] = IGNORE; c[-max(margin, n // 10):] = IGNORE
        return c
    codes, washing = [], []
    for p in video.annotations:
        lab = json.loads(Path(p).read_text())["labels"]
        codes.append(ZENODO_TO_OURS[np.array([x["code"] for x in lab])])
        washing.append(np.array([int(x["is_washing"]) for x in lab]))
    if not codes:
        return None
    n = np.bincount([len(c) for c in codes]).argmax()
    keep = [i for i, c in enumerate(codes) if len(c) == n]
    codes, washing = np.stack([codes[i] for i in keep]), np.stack([washing[i] for i in keep])
    agree_c, agree_w1, agree_w0 = (codes == codes[0]).all(0), (washing == 1).all(0), (washing == 0).all(0)
    cls = np.where(agree_w0, NOT_WASHING, np.where(agree_c & agree_w1, codes[0], IGNORE))
    return mask_transitions(cls, margin)


def build_pools(videos, margin=15):
    """{source: {class: [(video, frame index array)]}}"""
    pools = {}
    for v in videos:
        c = frame_classes(v, margin)
        if c is None:
            continue
        for k in np.unique(c[c >= 0]):
            pools.setdefault(v.source, {}).setdefault(int(k), []).append((v, np.flatnonzero(c == k)))
    return pools


def sample_balanced(pool, n, rng):
    """Round-robin over groups (department/person), then over videos, random frames."""
    by_group = {}
    for v, idx in pool:
        by_group.setdefault(v.group, []).append([v, rng.permutation(idx), 0])
    groups = list(by_group)
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(by_group[g])
    cur, picks = {g: 0 for g in groups}, []
    while len(picks) < n:
        moved = False
        for g in groups:
            vids = by_group[g]
            for _ in range(len(vids)):
                e = vids[cur[g] % len(vids)]; cur[g] += 1
                if e[2] < len(e[1]):
                    picks.append((e[0], int(e[1][e[2]]))); e[2] += 1; moved = True
                    break
            if len(picks) >= n:
                break
        if not moved:
            break
    return picks


def read_frames(path, indices):
    out, pos = {}, 0
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return out
    for i in sorted(set(indices)):
        if i < pos or i - pos > 60:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i); pos = i
        while pos < i and cap.grab():
            pos += 1
        ok, f = cap.read(); pos += 1
        if ok:
            out[i] = f
    cap.release()
    return out


def ascii_(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()


def caption(v, idx, cls):
    who = ascii_(v.group)
    if v.source == "kaggle":
        who = f"p{v.path.name.split('_')[1]} {v.group[-3:]}"
    return f"{v.source} | {who[:18]} | c{cls} {CLASS_NAMES[cls]}", f"{v.path.stem.replace('.avi-fix', '')[-30:]} f{idx}"


def make_tile(bgr, lines):
    h, w = bgr.shape[:2]
    s = min(TILE_W / w, IMG_H / h)
    img = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    tile = Image.new("RGB", (TILE_W, IMG_H + CAP_H), "black")
    tile.paste(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), ((TILE_W - img.shape[1]) // 2, (IMG_H - img.shape[0]) // 2))
    d = ImageDraw.Draw(tile)
    f = ImageFont.load_default(size=10)
    for k, t in enumerate(lines):
        d.text((2, IMG_H + 2 + 13 * k), t, fill=(255, 255, 255), font=f)
    return tile


def make_sheet(tiles, cols=COLS):
    rows = -(-len(tiles) // cols)
    sheet = Image.new("RGB", (cols * TILE_W, rows * (IMG_H + CAP_H)), "black")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * TILE_W, (i // cols) * (IMG_H + CAP_H)))
    return sheet


def save_jpeg(img, path):
    if img.width > 1600:
        img = img.resize((1600, round(img.height * 1600 / img.width)))
    img.save(path, quality=85)


def sheet_for(picks, cls, rng_name=None):
    tiles = []
    by_video = {}
    for v, i in picks:
        by_video.setdefault(v.path, []).append(i)
    frames = {p: read_frames(p, ix) for p, ix in by_video.items()}
    for v, i in picks:
        f = frames[v.path].get(i)
        if f is not None:
            tiles.append(make_tile(f, caption(v, i, cls)))
    return tiles


def run_sheets(videos, out, per_class, seed):
    rng = np.random.default_rng(seed)
    pools = build_pools(videos)
    lines = []
    for src, byc in pools.items():
        for cls in sorted(byc):
            picks = sample_balanced(byc[cls], per_class, rng)
            tiles = sheet_for(picks, cls)
            if not tiles:
                continue
            name = f"{src}_c{cls}_{CLASS_NAMES[cls].replace(' ', '_')}.jpg"
            save_jpeg(make_sheet(tiles), out / name)
            lines.append((src, name, cls, len(tiles), len({v.path for v, _ in picks})))
            print(name, len(tiles), flush=True)
    return lines


def run_crop_check(videos, out, model, per_source=20, frames_per_video=8, conf=0.3, seed=0):
    from handwash.extract import crop_side, read_video, track, WORK_H   # imports torch (slow but fine)
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=conf, min_hand_presence_confidence=conf, min_tracking_confidence=conf))
    rng = np.random.default_rng(seed)
    pools = build_pools(videos)
    stats, lines = {}, []
    for src, byc in pools.items():
        cand = [(v, idx) for c, pool in byc.items() if 1 <= c <= 7 for v, idx in pool]
        vids = {}
        for v, idx in cand:
            vids.setdefault(v.path, [v, []])[1].append(idx)
        entries = [(v, np.concatenate(l)) for v, l in vids.values()]
        picks = sample_balanced(entries, per_source, rng)   # one frame per video-slot, spread over groups
        chosen = list({v.path: v for v, _ in picks}.values())[:per_source]
        tiles, n_frames, n_det, hands_n, hands_centre_out, hands_any_out, frames_two, two_out = 0, 0, 0, 0, 0, 0, 0, 0
        tile_list = []
        for v in chosen:
            frames, idx, native, n = read_video(v.path)
            if len(frames) < 10:
                continue
            boxes = track(frames, crop_side(v.source))
            lab = frame_classes(v)
            ok = np.array([lab is not None and 0 <= j < len(lab) and 1 <= lab[j] <= 7 for j in idx])
            cands = np.flatnonzero(ok)
            if len(cands) == 0:
                continue
            sel = np.sort(rng.choice(cands, min(frames_per_video, len(cands)), replace=False))
            h, w = frames.shape[1:3]
            shown = False
            for t in sel:
                cx, cy, side = boxes[t]
                x0, y0, x1, y1 = cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2
                bgr = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
                res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frames[t])))
                n_frames += 1
                hb = []
                for lms in res.hand_landmarks:
                    xs = np.array([p.x for p in lms]) * w; ys = np.array([p.y for p in lms]) * h
                    hb.append((xs.min(), ys.min(), xs.max(), ys.max()))
                if hb:
                    n_det += 1
                outs = []
                for (a, b, c, d) in hb:
                    centre_out = not (x0 <= (a + c) / 2 <= x1 and y0 <= (b + d) / 2 <= y1)
                    any_out = a < x0 - 2 or b < y0 - 2 or c > x1 + 2 or d > y1 + 2
                    hands_n += 1; hands_centre_out += centre_out; hands_any_out += any_out
                    outs.append(any_out)
                if len(hb) == 2:
                    frames_two += 1; two_out += any(outs)
                if not shown and len(tile_list) < 24:
                    cv2.rectangle(bgr, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 0), 1)
                    for (a, b, c, d) in hb:
                        cv2.rectangle(bgr, (int(a), int(b)), (int(c), int(d)), (0, 0, 255), 1)
                    cls = int(lab[idx[t]])
                    l1, l2 = caption(v, int(idx[t]), cls)
                    tile_list.append(make_tile(bgr, (l1, l2 + f" hands={len(hb)}")))
                    shown = True
        if tile_list:
            save_jpeg(make_sheet(tile_list), out / f"{src}_crop_box.jpg")
        stats[src] = dict(videos=len(chosen), frames=n_frames, frames_with_hand=n_det, hands=hands_n,
                          hands_centre_outside_pct=round(100 * hands_centre_out / max(hands_n, 1), 1),
                          hands_any_part_outside_pct=round(100 * hands_any_out / max(hands_n, 1), 1),
                          two_hand_frames=frames_two,
                          two_hand_frames_with_a_hand_outside_pct=round(100 * two_out / max(frames_two, 1), 1))
        print(src, stats[src], flush=True)
    (out / "crop_check.json").write_text(json.dumps(stats, indent=1))
    return stats


def crop_table(stats):
    md = ["## Motion-box crop check (handwash.extract.track, MediaPipe conf 0.3 on 240-px-high frames)", "",
          "Measured only on frames where MediaPipe found a hand, so frames where the hands were missed (and maybe outside the box) are not counted.", "",
          "| source | videos | frames | frames with hand | hands | hand centre outside crop % | any part outside % | 2-hand frames with a hand outside % |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {s} | {d['videos']} | {d['frames']} | {d['frames_with_hand']} | {d['hands']} | {d['hands_centre_outside_pct']} | "
           f"{d['hands_any_part_outside_pct']} | {d['two_hand_frames_with_a_hand_outside_pct']} |" for s, d in stats.items()]
    return "\n".join(md) + "\n"


def write_index(out, lines, stats, args):
    md = ["# Visual QA contact sheets", "",
          f"Sampled with seed {args.seed}, up to {args.per_class} frames per source and class, frames where all annotators agree "
          "(is_washing=1), >= 15 frames from any label change, spread over departments/persons. JPEGs stay local (not committed).", ""]
    for src in dict.fromkeys(l[0] for l in lines):
        md += [f"## {src}", ""] + [f"- `{n}`: class {c} ({CLASS_NAMES[c]}), {k} frames from {nv} videos" for s, n, c, k, nv in lines if s == src]
        if (out / f"{src}_crop_box.jpg").exists():
            md.append(f"- `{src}_crop_box.jpg`: track crop (green) and MediaPipe hand boxes (red)")
        md.append("")
    (out / "index.md").write_text("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/raw"); ap.add_argument("--out", default="reports/visual_qa")
    ap.add_argument("--per-class", type=int, default=24); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop-check", action="store_true"); ap.add_argument("--model", default="models/hand_landmarker.task")
    ap.add_argument("--no-sheets", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    videos = discover_videos(a.data_root)
    print({s: sum(v.source == s for v in videos) for s in sources.SOURCES if s != "own"}, flush=True)
    lines = [] if a.no_sheets else run_sheets(videos, out, a.per_class, a.seed)
    stats = run_crop_check(videos, out, a.model, seed=a.seed) if a.crop_check else None
    if lines:
        write_index(out, lines, None, a)
    if stats:
        idx = out / "index.md"
        text = idx.read_text() if idx.exists() else "# Visual QA contact sheets\n"
        text = text.split("## Motion-box crop check")[0].rstrip() + "\n\n" + crop_table(stats)
        idx.write_text(text)

if __name__ == "__main__":
    main()
