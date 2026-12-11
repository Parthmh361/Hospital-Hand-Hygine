"""Build the app's test videos from Kaggle people the model never trained on (sink group 03, the test set).

    python -m app.make_samples

Each video joins one clip per step, so what really happens and when is known exactly. Written to
app/static/samples/<name>.mp4 with app/static/samples/samples.json (true timeline, expected verdict, rules).
Source: Kaggle Hand Wash Dataset sample, CC BY-SA 4.0.
"""
import json

import cv2
import numpy as np

from handwash.labels import CLASSES
from handwash.sources import discover

from .server import STATIC

OUT = STATIC / "samples"
W, H, FPS = 640, 426, 15
# name -> (person, steps in order, seconds per step, description, expected verdict, button label)
SAMPLES = {
    "not_done_properly": ("012", [1, 2, 1, 2, 1, 2], 6.7,
                          "Hand wash not done properly: 40 s of rubbing, long enough, but only palm to palm and back of "
                          "hands, over and over. Between fingers, backs of fingers, thumbs and fingertips are never done.",
                          "Not complete: missed between fingers, backs of fingers, thumbs, fingertips",
                          "✗ Hand wash not done properly"),
}


def frames_of(path, seconds: float, offset: float = 0.0):
    """`seconds` of a clip at FPS, resized to W x H: the middle part, or from `offset` s when a step repeats
    (so a repeated step shows new footage, wrapping round if the clip is short)."""
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    take = int(seconds * native)
    start = max(0, (total - take) // 2) if not offset else int(offset * native) % max(1, total - take)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out, i, nxt = [], 0, 0.0
    while i < take and cap.grab():
        if i >= nxt:
            ok, f = cap.retrieve()
            if ok:
                out.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
            nxt += native / FPS
        i += 1
    return out


# Real, uncut washes from people and a hospital department the model never trained on (test split), chosen by what the
# annotators labelled, not by how well the app does on them. Tap, soap and rinsing show as "no step".
REAL = [
    ("best_wash", "metc_Interface_number_2_2021-08-12_13-31-16-65-2", "✓ Best hand wash",
     "Best hand wash: a real, uncut wash at a basin by a person the model never saw. Water, then all six steps, "
     "7-13 s each, 54 s in all."),
]


def breakdown(m: dict) -> list[str]:
    """What happens when, and which required steps never happen."""
    merged = []
    for c, a, b in m["truth"]:
        if merged and merged[-1][0] == c:
            merged[-1][2] = b
        elif b - a >= 1.0 or c:
            merged.append([c, a, b])
    lines = [f"{a:.0f}-{b:.0f} s: {CLASSES[c] if c else 'water, soap or no step'}" for c, a, b in merged if b - a >= 1.0]
    done = {c for c, a, b in m["truth"] if c}
    missing = [CLASSES[c] for c in m["rules"]["required"] if c not in done]
    lines.append("Never done: " + ", ".join(missing) if missing else "Every required step is done.")
    return lines


def real_sample(name: str, uid: str, label: str, text: str) -> dict:
    """Copy a labelled test video unchanged (re-encoded for the browser) with its annotators' timeline."""
    from handwash.labels import OTHER_OR_WRISTS
    from handwash.scoring import runs
    v = next(x for x in discover([uid.split("_")[0]]) if x.uid == uid)
    cap = cv2.VideoCapture(str(v.path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(OUT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()
    step, active, _ = v.frame_labels(len(frames), 0)
    step = np.where((step == OTHER_OR_WRISTS) | (step < 0), 0, step)
    truth = [[int(c), round(a / fps, 2), round(b / fps, 2)] for c, a, b in runs(step)]
    secs = {c: (step == c).sum() / fps for c in range(1, 7)}
    washing = float((active == 1).sum() / fps)
    missed = [CLASSES[c] for c in range(1, 7) if secs[c] < 1.0]
    expected = "Passed" if not missed and washing >= 40 else "Not complete: " + "; ".join(
        ([f"missed {', '.join(missed)}"] if missed else []) + ([f"{washing:.0f} s of washing, under 40 s"] if washing < 40 else []))
    return dict(name=name, label=label, file=f"/static/samples/{name}.mp4", text=text, expected=expected, person=v.group,
                truth=truth, steps=[CLASSES[c] for c in range(1, 7) if secs[c] >= 1.0], seconds=round(len(frames) / fps, 1),
                real=True, camera="ceiling" if v.source in ("pskus", "jurmala") else "close",
                rules=dict(min_total_s=40, required=[1, 2, 3, 4, 5, 6]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clips = [v for v in discover(["kaggle"]) if v.split == "test"]
    meta = []
    for name, (person, steps, secs, text, verdict, label) in SAMPLES.items():
        writer = cv2.VideoWriter(str(OUT / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
        truth, t = [], 0.0
        for s in steps:
            v = next(c for c in clips if c.uid.startswith(f"kaggle_HandWash_{person}_") and c.clip_label == s)
            fr = frames_of(v.path, secs, offset=steps[:len(truth)].count(s) * secs)
            for f in fr:
                writer.write(f)
            truth.append([s, round(t, 2), round(t + len(fr) / FPS, 2)])
            t += len(fr) / FPS
        writer.release()
        meta.append(dict(name=name, label=label, file=f"/static/samples/{name}.mp4", text=text, expected=verdict, person=person,
                         truth=truth, steps=[CLASSES[s] for s in steps], seconds=round(t, 1),
                         rules=dict(min_total_s=40, required=[1, 2, 3, 4, 5, 6])))
        print(name, f"{t:.1f} s", [CLASSES[s] for s in steps])
    real = []
    for name, uid, label, text in REAL:
        real.append(real_sample(name, uid, label, text))
        print(name, real[-1]["seconds"], "s |", real[-1]["expected"])
    for m in meta:                                   # the joined ones are kept, marked as built from clips
        m["label"] = m["label"].replace("▶ ", "▶ Built: ")
    for m in real + meta:
        m["notes"] = breakdown(m)
    for f in OUT.glob("*.mp4"):                       # only the two videos in use stay
        if f.stem not in {m["name"] for m in real + meta}:
            f.unlink()
    (OUT / "samples.json").write_text(json.dumps(real + meta, indent=1))


if __name__ == "__main__":
    main()
