"""python fairtest/run.py: runs the locked rules on the unseen scenes once and scores them against the auditors.

A moment counts as caught if the same moment is judged from 6 s before its caption to 6 s after (a miss: up to 35 s after,
because the rules wait for the time limit). Right = the outcome matches too. Any other "missed" is a false alarm.
"""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from paths import DATA, HERE
import cv2
from engine import Engine
from scenes import SCENES
from vision import Vision

X1, Y1, X2, Y2 = 528, 320, 1680, 968
STEP = .1           # seconds between pictures, the speed of the live app
vision = Vision()
vision.items = None
report, total = [], {"moments": 0, "right": 0, "wrong outcome": 0, "not caught": 0, "false alarms": 0}
for name, scene in SCENES.items():
    engine, events, rubs, views = Engine([]), [], list(scene["rubs"]), list(scene["views"])
    if getattr(vision.pose.predictor, "trackers", None):
        vision.pose.predictor.trackers[0].reset()
    video, i, due = cv2.VideoCapture(str(DATA / "films" / "self" / f"{name}.mp4")), 0, views[0][0]
    end, fps = views[-1][1], video.get(cv2.CAP_PROP_FPS)
    while video.grab() and i / fps <= end:
        t, i = i / fps, i + 1
        if t < due:
            continue
        due = t + STEP - 1e-6
        engine.zones = next(z for a, b, z in views if a <= t <= b + 1 / fps)
        people = vision.people(video.retrieve()[1][Y1:Y2, X1:X2])
        events += engine.update(t, people)
        while rubs and t >= rubs[0][0]:     # stands in for the hand-rub module: the person whose hands are there
            _, x, y = rubs.pop(0)
            near = [(min((k[0] - x / 240) ** 2 + (k[1] - y / 240) ** 2 for k in (p["kp"][9], p["kp"][10])), p["id"])
                    for p in people if engine.tracks[p["id"]].staff]
            if near:
                engine.tracks[min(near)[1]].last_rub = t
    while t < end + 40:                     # nobody in view: lets the time limits run out
        t += STEP
        events += engine.update(t, [])
    judged = [e for e in events if e["moment"] and e["result"] in ("compliant", "missed")]
    for n, (moment, a, b, rubbed) in enumerate(scene["answers"]):
        want = "compliant" if rubbed else "missed"
        near = [e for e in judged if e["moment"] == moment and a - 6 <= e["t"] <= b + (6 if rubbed else 35)]
        best = next((e for e in near if e["result"] == want), near[0] if near else None)
        outcome = "not caught" if not best else "right" if best["result"] == want else "wrong outcome"
        if best:
            judged.remove(best)
        total["moments"] += 1
        total[outcome] += 1
        report.append({"scene": name, "moment": moment, "at": a, "auditors": want, "ours": best and best["result"],
                       "score": outcome, "close_up": n in scene["close"]})
    for e in judged:
        if e["result"] == "missed":
            total["false alarms"] += 1
            report.append({"scene": name, "moment": e["moment"], "at": e["t"], "auditors": None, "ours": "missed",
                           "score": "false alarm", "why": e["detail"]})
for r in report:
    print(*(f"{k}={v}" for k, v in r.items() if v not in (None, False)))
print(total)
(HERE / "fairtest" / "result.json").write_text(json.dumps({"total": total, "rows": report}, indent=1))
