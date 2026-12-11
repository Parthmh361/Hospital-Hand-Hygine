"""Grade hand rubs from a webcam, a phone (IP Webcam app) or a video file.

    python -m handwash.live --source 0
    python -m handwash.live --source http://<phone-ip>:8080/video --events events.jsonl
    python -m handwash.live --source clip.mp4 --no-window

No frame is ever written to disk. Only the result of each rub is kept.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .extract import FPS
from .grader import Grader
from .labels import CLASSES, STEPS, WRISTS
from .scoring import RubResult, Rules
from .train import RUNS


def draw(bgr: np.ndarray, cur: RubResult | None, last: RubResult | None, rules: Rules, now_step: int) -> np.ndarray:
    h = 720
    img = cv2.resize(bgr, (round(bgr.shape[1] * h / bgr.shape[0]), h))
    panel = np.full((h, 420, 3), 32, np.uint8)
    show = cur or last

    def text(s, x, y, scale=0.7, col=(240, 240, 240), thick=1):
        cv2.putText(panel, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)
    if cur is None and last is not None:
        panel[:90] = (60, 140, 30) if last.passed else (40, 40, 190)
        text("PASSED" if last.passed else "NOT COMPLETE", 20, 58, 1.2, thick=3)
    else:
        text("Rubbing" if cur else "Waiting for hands", 20, 58, 1.1, thick=2)
    for i, s in enumerate(STEPS):
        y = 140 + 52 * i
        graded = s in rules.required_steps
        done = bool(show) and s in show.steps_covered
        col = (90, 200, 90) if done else (110, 110, 110)
        cv2.circle(panel, (38, y - 7), 15, col, -1 if done else 2)
        if done:
            cv2.polylines(panel, [np.array([[31, y - 7], [36, y - 1], [46, y - 14]])], False, (255, 255, 255), 2, cv2.LINE_AA)
        text(CLASSES[s], 68, y, 0.75, (0, 230, 255) if cur and now_step == s else (240, 240, 240) if graded else (130, 130, 130))
        text(f"{show.per_step_seconds[s]:.1f} s" if graded and show else "" if graded else "not graded", 300, y, 0.6)
    secs = show.duration_s if show else 0
    cv2.rectangle(panel, (20, 530), (400, 552), (90, 90, 90), 1)
    cv2.rectangle(panel, (20, 530), (20 + int(380 * min(1, secs / rules.min_total_s)), 552), (90, 200, 90), -1)
    text(f"{secs:.0f} s of {rules.min_total_s:g} s", 20, 590, 0.8)
    if cur is None and last is not None and not last.passed:
        line, y = "", 630
        for w in last.message.split() + [""]:
            if not w or len(line) + len(w) > 36:
                text(line, 20, y, 0.6)
                line, y = "", y + 28
            line += w + " "
    return np.hstack([img, panel])


def emit(res: RubResult, events: Path | None, post: str | None) -> None:
    line = json.dumps(res.to_dict())
    print(f"{'PASS' if res.passed else 'FAIL'}  {res.message}\n{line}", flush=True)
    if events:
        with open(events, "a") as f:
            f.write(line + "\n")
    if post:
        try:
            urllib.request.urlopen(urllib.request.Request(post, line.encode(), {"Content-Type": "application/json"}), timeout=3)
        except OSError as e:
            print(f"could not send the event: {e}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera number, stream URL or video file")
    ap.add_argument("--model", type=Path, default=RUNS / "final" / "model.pt")
    ap.add_argument("--min-step", type=float, default=Rules.min_step_s)
    ap.add_argument("--min-total", type=float, default=Rules.min_total_s)
    ap.add_argument("--profile", choices=["full", "duration_only"], default="full")
    ap.add_argument("--skip-wrists", action="store_true", help="report wrists as 'not graded'")
    ap.add_argument("--person")
    ap.add_argument("--events", type=Path, help="append each result to this JSON-lines file")
    ap.add_argument("--post", help="also send each result to this URL")
    ap.add_argument("--follow", choices=["hands", "motion"], default="hands", help="what the crop follows; motion suits fixed cameras")
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()
    required = tuple(s for s in STEPS if not (a.skip_wrists and s == WRISTS))
    rules = Rules(min_step_s=a.min_step, min_total_s=a.min_total, profile=a.profile, required_steps=required)
    g = Grader(a.model, rules, person_id=a.person, follow=a.follow)
    is_file = Path(a.source).exists()
    cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    if not cap.isOpened():
        print(f"cannot open {a.source}", file=sys.stderr)
        return 1
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start, t0, i, nxt, last = datetime.now().astimezone(), time.monotonic(), 0, 0.0, None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = i / native if is_file else time.monotonic() - t0
        i += 1
        if t >= nxt - 1e-6:
            nxt = max(nxt + 1 / FPS, t - 0.5)          # catch up after a stall instead of bursting
            res = g.push(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), start + timedelta(seconds=t))
            if res:
                last = res
                emit(res, a.events, a.post)
        if not a.no_window:
            cv2.imshow("Hand rub check (q to quit)", draw(f, g.current, last, rules, g.now_step))
            if cv2.waitKey(max(1, int(1000 / native)) if is_file else 1) & 0xFF == ord("q"):
                break
    res = g.finish(start + timedelta(seconds=i / native) if is_file else None)
    if res:
        emit(res, a.events, a.post)
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
