"""Guided recorder: prompts a hand-rub step, records the clip, writes meta + weak auto labels.

python -m tools.recorder.record_guided --person p01 --source 0 --protocol per_step --reps 10 \
    --background b1 --lighting l1 --consent
Keys: SPACE start next rep, R redo last rep (deletes its files), Q quit.
Only the clip being recorded is ever written; preview frames are never saved.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from tools.recorder import protocols as P

SYNTH_FPS = 30.0


class SyntheticSource:
    """Moving coloured shapes; no camera. Never sleeps (fast headless tests)."""

    def __init__(self, width: int = 320, height: int = 240, fps: float = SYNTH_FPS):
        self.w, self.h, self.nominal_fps, self.i = width, height, fps, 0

    def read(self):
        i = self.i
        self.i += 1
        f = np.full((self.h, self.w, 3), (40 + (i * 3) % 60, 60, 80), np.uint8)
        x = int((self.w - 60) * (0.5 + 0.5 * np.sin(i / 10.0)))
        y = int((self.h - 60) * (0.5 + 0.5 * np.cos(i / 13.0)))
        cv2.circle(f, (x + 30, y + 30), 28, (0, 200, 255), -1)
        cv2.rectangle(f, (self.w - x - 50, self.h - y - 50), (self.w - x - 10, self.h - y - 10), (255, 120, 0), -1)
        return True, f

    def release(self):
        pass


class CamSource:
    def __init__(self, source: str):
        self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not self.cap.isOpened():
            raise RuntimeError("could not open video source")
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        rep = self.cap.get(cv2.CAP_PROP_FPS)
        self.nominal_fps = rep if rep and 1 < rep < 120 else 30.0

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()


def build_jobs(protocol: str, reps: int, steps: list[int]) -> list[dict]:
    """Round-robin over steps for per_step (rep-major), `reps` repeats for sequence protocols."""
    cfg = P.load_config()
    kind = cfg["protocols"][protocol]["kind"]
    if kind == "single_step":
        return [{"protocol": protocol, "step": s, "rep": r + 1} for r in range(reps) for s in steps]
    return [{"protocol": protocol, "step": None, "rep": r + 1} for r in range(reps)]


def next_index(out: Path, person: str, protocol: str, step_or_seq: str) -> int:
    vids = (out / person / "Videos")
    if not vids.exists():
        return 1
    pat = f"{person}_*_{protocol}_{step_or_seq}_*.mp4"
    return len(list(vids.glob(pat))) + 1


def rewrite_with_fps(path: Path, fps: float) -> None:
    """Re-encode a clip with the measured fps so playback speed matches wall-clock."""
    tmp = path.with_name(path.stem + ".tmp.mp4")
    cap = cv2.VideoCapture(str(path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        wr.write(fr)
    cap.release()
    wr.release()
    tmp.replace(path)


def clip_paths(out: Path, person: str, clip_id: str) -> dict[str, Path]:
    return {"video": out / person / "Videos" / f"{clip_id}.mp4",
            "label_json": out / person / "Annotations" / "Annotator1" / f"{clip_id}.json",
            "label_csv": out / person / "Annotations" / "Annotator1" / f"{clip_id}.csv",
            "meta": out / person / "meta" / f"{clip_id}.json"}


def write_clip_files(paths: dict[str, Path], schedule: P.Schedule, clip_id: str, fps: float,
                     width: int, height: int, n: int, meta_common: dict) -> dict:
    labels, uncertain = P.frame_labels(schedule, fps, n)
    doc = P.label_document(labels, fps, clip_id, uncertain=uncertain if schedule.apply_margin else None)
    for k in ("label_json", "label_csv", "meta"):
        paths[k].parent.mkdir(parents=True, exist_ok=True)
    paths["label_json"].write_text(json.dumps(doc), encoding="utf-8")
    paths["label_csv"].write_text(P.labels_csv(labels, fps), encoding="utf-8")
    meta = dict(meta_common)
    meta.update({"clip_id": clip_id, "fps": round(fps, 3), "width": width, "height": height, "num_frames": n,
                 "duration_s": round(n / fps, 3), "protocol": schedule.protocol,
                 "prompted_step": schedule.prompted_step, "prompted_sequence": schedule.prompted_sequence,
                 "mistake_type": schedule.mistake_type, "skipped_steps": schedule.skipped_steps,
                 "label_source": "auto-guided (weak, whole-window labels)"})
    paths["meta"].write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


# ------------------------------------------------------------------ overlay
def _text(img, s, org, scale, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _wrap(s: str, width: int) -> list[str]:
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + ([cur] if cur else [])


def draw_overlay(frame, prompt: dict | None, status: str, rep_text: str, recording: bool):
    img = frame.copy()
    h, w = img.shape[:2]
    sc = max(0.5, w / 800.0)
    if prompt is None:
        _text(img, "Press SPACE to start next rep", (10, int(40 * sc)), 0.9 * sc, (0, 255, 255))
    else:
        col = (0, 255, 0) if prompt["phase"] == "go" else (0, 200, 255)
        _text(img, prompt["title"], (10, int(45 * sc)), 1.1 * sc, col, 3)
        for k, line in enumerate(_wrap(prompt["instruction"], max(20, int(w / (14 * sc))))):
            _text(img, line, (10, int((85 + 30 * k) * sc)), 0.7 * sc)
        if prompt["notice"]:
            _text(img, prompt["notice"], (10, int(h - 60 * sc)), 0.8 * sc, (0, 0, 255))
        if prompt["countdown"]:
            _text(img, str(prompt["countdown"]), (int(w / 2 - 50 * sc), int(h / 2 + 60 * sc)), 6 * sc, (0, 255, 255), 8)
        bar_y = h - int(30 * sc)
        cv2.rectangle(img, (10, bar_y), (w - 10, bar_y + int(14 * sc)), (255, 255, 255), 1)
        cv2.rectangle(img, (10, bar_y), (10 + int((w - 20) * prompt["progress"]), bar_y + int(14 * sc)), (0, 200, 0), -1)
    _text(img, rep_text, (w - int(330 * sc), int(30 * sc)), 0.7 * sc, (255, 255, 0))
    _text(img, status, (10, h - 8), 0.5 * sc, (200, 200, 200), 1)
    if recording:
        cv2.circle(img, (w - 20, int(60 * sc)), 8, (0, 0, 255), -1)
    return img


# ------------------------------------------------------------------ main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Guided hand-rub recorder (weak auto labels).")
    ap.add_argument("--person", required=True, help="pseudonym such as p01 (never a real name)")
    ap.add_argument("--source", default="0", help="0 | URL (http://<phone-ip>:8080/video) | synthetic")
    ap.add_argument("--protocol", default="per_step", choices=sorted(P.load_config()["protocols"]))
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--steps", default="1,2,3,4,5,6,7", help="per_step only: comma list of steps to record")
    ap.add_argument("--background", default="b1")
    ap.add_argument("--lighting", default="l1")
    ap.add_argument("--notes", default="")
    ap.add_argument("--consent", action="store_true", help="required: recorder confirms they consent")
    ap.add_argument("--out", default="data/own")
    ap.add_argument("--step-seconds", type=float, default=None)
    ap.add_argument("--margin-seconds", type=float, default=None)
    ap.add_argument("--config", default=None, help="alternative protocols.json")
    ap.add_argument("--headless-frames", type=int, default=0, help="no window: record N frames per rep and exit")
    return ap.parse_args(argv)


def _finish(out, person, schedule, fps, w, h, n, meta_common, clip_id, paths):
    return write_clip_files(paths, schedule, clip_id, fps, w, h, n, meta_common)


def run(args) -> int:
    if not args.consent:
        print("REFUSED: pass --consent to confirm the person being filmed has agreed to be recorded.", file=sys.stderr)
        return 2
    if not P.PERSON_RE.match(args.person):
        print("REFUSED: --person must be a pseudonym like p01 (letters/digits/'-', no underscore).", file=sys.stderr)
        return 2
    try:
        steps = [int(s) for s in args.steps.split(",") if s.strip()]
        cfg = P.load_config(args.config)
        jobs = build_jobs(args.protocol, args.reps, steps)
        if any(not 1 <= s <= 7 for s in steps):
            raise ValueError("steps must be 1..7")
    except Exception as e:  # noqa: BLE001
        print(f"bad arguments: {e}", file=sys.stderr)
        return 2
    out = Path(args.out)
    headless = args.headless_frames > 0
    try:
        src = SyntheticSource() if args.source == "synthetic" else CamSource(args.source)
    except Exception as e:  # noqa: BLE001
        print(f"cannot open source: {e}", file=sys.stderr)
        return 3
    if not headless and args.source == "synthetic":
        print("synthetic source requires --headless-frames N", file=sys.stderr)
        return 2

    def new_job_ctx(job):
        sched = P.build_schedule(job["protocol"], job["step"], cfg, step_seconds=args.step_seconds,
                                 margin_seconds=args.margin_seconds)
        when = datetime.now()
        n = next_index(out, args.person, sched.protocol, sched.step_or_seq)
        cid = P.make_clip_id(args.person, when, sched.protocol, sched.step_or_seq, n)
        meta = {"person_id": args.person, "recorded_at": when.astimezone().isoformat(timespec="seconds"),
                "source": P.mask_source(args.source), "background_id": args.background,
                "lighting_id": args.lighting, "consent": True, "notes": args.notes,
                "schema": P.SCHEMA, "class_scheme": P.CLASS_SCHEME, "rep_index": job["rep"],
                "synthetic": args.source == "synthetic"}
        return sched, cid, clip_paths(out, args.person, cid), meta

    recorded: list[dict] = []
    try:
        if headless:
            for job in jobs:
                sched, cid, paths, meta = new_job_ctx(job)
                paths["video"].parent.mkdir(parents=True, exist_ok=True)
                ok, fr = src.read()
                if not ok:
                    print("source returned no frame", file=sys.stderr)
                    break
                h, w = fr.shape[:2]
                fps_nom = src.nominal_fps
                wr = cv2.VideoWriter(str(paths["video"]), cv2.VideoWriter_fourcc(*"mp4v"), fps_nom, (w, h))
                n, t0 = 0, time.monotonic()
                while ok and n < args.headless_frames:
                    wr.write(fr)
                    n += 1
                    if n < args.headless_frames:
                        ok, fr = src.read()
                wr.release()
                fps = fps_nom if args.source == "synthetic" else n / max(time.monotonic() - t0, 1e-6)
                if args.source != "synthetic" and abs(fps - fps_nom) / fps_nom > 0.03:
                    rewrite_with_fps(paths["video"], fps)
                recorded.append(write_clip_files(paths, sched, cid, fps, w, h, n, meta))
                print(f"recorded {cid} frames={n} fps={fps:.2f}")
            return 0 if recorded else 3
        return interactive(args, src, jobs, new_job_ctx, recorded)
    finally:
        src.release()


def interactive(args, src, jobs, new_job_ctx, recorded) -> int:
    win = "hand-rub recorder"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    stamps: deque = deque(maxlen=45)
    idx, last = 0, None  # last = (paths, job_index)
    rec = None  # dict while recording
    status = "SPACE start | R redo last | Q quit"
    while idx < len(jobs) or rec is not None:
        ok, frame = src.read()
        if not ok:
            if cv2.waitKey(10) & 0xFF == ord("q"):     # camera dropped out: still allow quitting
                if rec is not None:
                    rec["writer"].release()
                    rec["paths"]["video"].unlink(missing_ok=True)
                break
            if rec is None:
                continue
            ok2, frame = src.read()
            if not ok2:
                continue
        now = time.monotonic()
        stamps.append(now)
        h, w = frame.shape[:2]
        prompt, recording = None, False
        job = jobs[idx] if idx < len(jobs) else None
        if rec is not None:
            t = now - rec["t0"]
            rec["writer"].write(frame)
            rec["n"] += 1
            prompt = P.prompt_at(rec["sched"], t)
            recording = True
            if prompt["phase"] == "done":
                rec["writer"].release()
                dur = max(now - rec["t0"], 1e-6)
                fps = rec["n"] / dur
                if abs(fps - rec["fps_w"]) / rec["fps_w"] > 0.03:
                    rewrite_with_fps(rec["paths"]["video"], fps)
                meta = write_clip_files(rec["paths"], rec["sched"], rec["cid"], fps, w, h, rec["n"], rec["meta"])
                recorded.append(meta)
                print(f"recorded {rec['cid']} frames={rec['n']} fps={fps:.2f}")
                last = (rec["paths"], idx)
                idx += 1
                rec, prompt, recording = None, None, False
                status = f"saved {meta['clip_id']} | SPACE next | R redo | Q quit"
        if job is not None:
            rep_text = f"clip {min(idx + 1, len(jobs))}/{len(jobs)}" + (f"  step {job['step']}" if job["step"] else "")
        else:
            rep_text = "ALL DONE - press Q"
        cv2.imshow(win, draw_overlay(frame, prompt, status, rep_text, recording))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            if rec is not None:
                rec["writer"].release()
                rec["paths"]["video"].unlink(missing_ok=True)
            break
        if key == ord(" ") and rec is None and job is not None:
            sched, cid, paths, meta = new_job_ctx(job)
            paths["video"].parent.mkdir(parents=True, exist_ok=True)
            fps_est = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 10 and stamps[-1] > stamps[0] else src.nominal_fps
            wr = cv2.VideoWriter(str(paths["video"]), cv2.VideoWriter_fourcc(*"mp4v"), fps_est, (w, h))
            rec = {"sched": sched, "cid": cid, "paths": paths, "meta": meta, "writer": wr, "n": 0,
                   "t0": time.monotonic(), "fps_w": fps_est}
        elif key == ord("r") and rec is None and last is not None:
            for p in last[0].values():
                Path(p).unlink(missing_ok=True)
            idx = last[1]
            if recorded:
                recorded.pop()
            last = None
            status = "last rep deleted - SPACE to redo it"
    cv2.destroyAllWindows()
    return 0


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
