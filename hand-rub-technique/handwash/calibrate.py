"""Measure how far the model can be trusted, step by step, and choose when a step counts.

    python -m handwash.calibrate --name final [--target 0.85]

On the validation videos only: for each step and each confidence level, the share of frames the model
called that step that really showed it (precision). That table turns the live confidence into "how likely
this step is really being done right". For each step, the lowest confidence with precision >= target becomes
its threshold: below it the frame is "unclear" and does not count towards the step. The same thresholds are
then checked once on the test videos and reported, so the gain is not just tuned to validation.

Writes runs/<name>/calibration.json and reports/calibration_<model>.md.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .evaluate import collect
from .extract import FPS
from .labels import CLASSES, IGNORE, STEPS, WRISTS
from .scoring import Calibration, Rules, smooth
from .sources import ROOT
from .train import RUNS, load_model, model_name

EDGES = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001)
WRIST_SOURCES = ("kaggle", "own")          # the only data where "wrists" is labelled


def frames(rows: list[dict], smooth_s: float):
    """Per source: predicted step, its smoothed confidence, the true label."""
    w = max(1, round(smooth_s * FPS)) | 1
    out = {}
    for r in rows:
        sp = smooth(r["p"], w)
        pred = sp.argmax(1)
        d = out.setdefault(r["source"], [[], [], []])
        d[0].append(pred), d[1].append(sp[np.arange(len(sp)), pred]), d[2].append(r["y"])
    return {s: tuple(np.concatenate(x) for x in v) for s, v in out.items()}


def table(data: dict, c: int):
    """Precision of 'step c' calls per confidence bin, each source weighted equally; plus counts."""
    num, den = np.zeros(len(EDGES) - 1), np.zeros(len(EDGES) - 1)
    calls = []
    for src, (pred, conf, y) in data.items():
        if c == WRISTS and src not in WRIST_SOURCES:
            continue
        k = (pred == c) & (y != IGNORE)
        if not k.any():
            continue
        b = np.clip(np.searchsorted(EDGES, conf[k], side="right") - 1, 0, len(EDGES) - 2)
        w = 1.0 / k.sum()
        num += np.bincount(b, weights=(y[k] == c) * w, minlength=len(EDGES) - 1)
        den += np.bincount(b, minlength=len(EDGES) - 1) * w
        calls.append((conf[k], y[k] == c, w))
    return num, den, calls


def monotone(p: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Pool adjacent bins until precision never falls as confidence rises (weighted by bin size)."""
    blocks = [[p[i] * n[i], n[i], 1] for i in range(len(p))]
    out = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and out[-2][0] / max(out[-2][1], 1e-9) > out[-1][0] / max(out[-1][1], 1e-9):
            a, z = out.pop(), out.pop()
            out.append([a[0] + z[0], a[1] + z[1], a[2] + z[2]])
    res = []
    for s, w, k in out:
        res += [s / w if w > 0 else np.nan] * k
    res = np.array(res)
    return np.where(np.isnan(res), np.nanmean(res) if np.isfinite(res).any() else 1.0, res)


def at(calls, t: float):
    """Precision of the calls kept at threshold t, and the share of correct calls kept."""
    kept_right = kept = right = 0.0
    for conf, ok, w in calls:
        keep = conf >= t
        kept_right += (ok & keep).sum() * w
        kept += keep.sum() * w
        right += ok.sum() * w
    return (kept_right / kept if kept else float("nan")), (kept_right / right if right else float("nan"))


def calibrate(name: str, sources: list[str], target: float) -> dict:
    path = RUNS / name / "model.pt"
    model, device = load_model(path)
    rules_f = path.parent / "rules.json"
    smooth_s = json.loads(rules_f.read_text()).get("smooth_s", Rules.smooth_s) if rules_f.exists() else Rules.smooth_s
    val = frames(collect(model, device, "val", sources), smooth_s)
    test = frames(collect(model, device, "test", sources), smooth_s)
    precision, min_conf, rep = {}, {}, {}
    for c in STEPS:
        num, den, calls = table(val, c)
        if not calls:
            continue
        precision[c] = [round(float(x), 3) for x in monotone(num / np.maximum(den, 1e-12), den)]
        cands = [t for t in EDGES[:-1] if not np.isnan(at(calls, t)[0])]
        ok = [t for t in cands if at(calls, t)[0] >= target and at(calls, t)[1] >= 0.3]
        # if no threshold reaches the target, take the one with the best balance of precision and kept calls
        t = ok[0] if ok else max(cands, key=lambda t: 2 * at(calls, t)[0] * at(calls, t)[1] / (at(calls, t)[0] + at(calls, t)[1] + 1e-9))
        min_conf[c] = float(t)
        tcalls = table(test, c)[2]
        rep[CLASSES[c]] = dict(threshold=t, val_before=at(calls, 0.0), val_after=at(calls, t),
                               test_before=at(tcalls, 0.0) if tcalls else None, test_after=at(tcalls, t) if tcalls else None)
    cal = dict(model=model_name(path), target=target, smooth_s=smooth_s, edges=list(EDGES), precision=precision,
               min_conf=min_conf, report=rep)
    (path.parent / "calibration.json").write_text(json.dumps(cal, indent=1))
    Calibration.load(path.parent / "calibration.json")             # must load, or the app would ignore it
    own = RUNS / cal["model"]
    if own != path.parent and own.is_dir():                         # keep it with the model's own folder too
        (own / "calibration.json").write_text(json.dumps(cal, indent=1))
    f = lambda pr: "-" if pr is None or np.isnan(pr[0]) else f"{pr[0]:.0%} precise, keeps {pr[1]:.0%}"
    L = [f"# When a step counts: {cal['model']}", "",
         f"Target: a credited step frame is right at least {target:.0%} of the time, on validation videos. "
         "Each source counts equally. Test videos were used once, only to check.", "",
         "| Step | Needs confidence | Validation: all calls | Validation: with threshold | Test: all calls | Test: with threshold |",
         "|---|---|---|---|---|---|"]
    for k, v in rep.items():
        L.append(f"| {k} | {v['threshold']:.2f} | {f(v['val_before'])} | {f(v['val_after'])} | {f(v['test_before'])} | {f(v['test_after'])} |")
    L += ["", "\"Keeps\" = share of the correctly recognised frames that still count after the threshold. "
          "The rest show as \"not done properly\" if they were the only evidence for a step."]
    (ROOT / "reports" / f"calibration_{cal['model']}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return cal


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="final")
    ap.add_argument("--sources", default="pskus,metc,kaggle,own")
    ap.add_argument("--target", type=float, default=0.85)
    a = ap.parse_args()
    calibrate(a.name, a.sources.split(","), a.target)


if __name__ == "__main__":
    main()
