"""python activity/evaluate.py SET [method ...]: how many of the 5 activities are recognised, ignoring hand rubs.

Found = the same moment is reported near the time it happened, one report for one activity.
  Practice scenes: within 3 s of my own label.
  Validation and final: from 12 s before the auditors' caption to 2 s into it, because the caption follows the activity.
False = any other report. Two overlaps are not counted as false, because auditors name only the more specific one:
arriving for a procedure (2) is also a first touch (1), and leaving body fluid (3) is also leaving the patient (4).
"""
import json
import pickle
import sys
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from paths import WEIGHTS  # first: sets cache folders
import scenes_film as film
from engine import Engine
from recognise import Recogniser, Steady

ENGINE = {"exit_after": 1.5}
METHODS = ("old system", "people remembered", "full")


def truth(scene):
    """[(moment, earliest, latest)]"""
    if scene in film.SPLIT["practice"]:
        from scenes_practice import ACTIVITIES
        return [(m, t - 3, t + 3) for m, t, _ in ACTIVITIES[scene]]
    return [(m, a - 12, a + 2) for m, a, b, _ in json.loads((HERE / "captions.json").read_text())[scene]["labels"]]


def touch_for(scene):
    """Practice scenes are always judged by models that never saw them."""
    if scene in film.SPLIT["practice"]:
        return pickle.loads((WEIGHTS / "touch_left_out.pkl").read_bytes())[scene]
    return pickle.loads((WEIGHTS / "touch.pkl").read_bytes())


CHANCES = {}


def judged(scene):
    """Settled rows with each staff member's chances; saved, because only what follows is being compared."""
    if scene not in CHANCES:
        recogniser = Recogniser(touch_for(scene))
        CHANCES[scene] = [recogniser.judge(row) for row in film.settle_all(scene)]
    return CHANCES[scene]


def recognise(scene, method="full", steady=None, engine=None):
    """[(moment, film time, zone)]"""
    out, rows = [], film.settle_all(scene)
    core = Engine([], engine or ENGINE)

    def step(t, zones, people):
        core.zones = zones
        out.extend((e["moment"], film.film_time(e["info"]["at"], rows), e["zone"])
                   for e in core.update(t, people) if e["result"] == "activity")

    if method == "full":
        contacts, smooth = Recogniser(None).contacts, steady or Steady()
        for row in judged(scene):
            for done in smooth({**row, "people": [dict(p) for p in row["people"]]}):
                contacts_row = contacts(done)
                step(done["t"], done["zones"], contacts_row["people"])
        for done in smooth({"t": rows[-1]["t"] + smooth.lag + .01, "zones": rows[-1]["zones"], "people": []}):
            step(done["t"], done["zones"], contacts(done)["people"])
    elif method == "people remembered":     # right people and roles, but a wrist over a zone still counts as a touch
        for row in rows:
            step(row["t"], row["zones"], [{k: p[k] for k in ("id", "role", "kp", "items")} for p in row["people"]])
    else:                                   # the tracker's own numbers
        for row in film.replay(scene):
            step(row["t"], row["zones"], row["people"])
    return out


def score(found, true):
    """Match each report to at most one activity, nearest first. Returns (matched true indexes, false reports)."""
    pairs = sorted((abs(t - (a + b) / 2), i, j) for i, (m, t, _) in enumerate(found)
                   for j, (n, a, b) in enumerate(true) if m == n and a <= t <= b)
    used, hit = set(), set()
    for _, i, j in pairs:
        if i not in used and j not in hit:
            used.add(i)
            hit.add(j)
    implied = {1: 2, 4: 3}
    false = [f for i, f in enumerate(found) if i not in used and not any(
        n == implied.get(f[0]) and a - 3 <= f[1] <= b + 3 for n, a, b in true)]
    return hit, false


def margin(k, n):
    """95% Wilson interval in percent."""
    if not n:
        return "-"
    z, p = 1.96, k / n
    mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return f"{100 * (mid - half):.0f}-{100 * (mid + half):.0f}%"


def evaluate(scenes, show=False, **how):
    table = {m: [0, 0, 0] for m in range(1, 6)}         # found, real, false
    for scene in scenes:
        real, reports = truth(scene), recognise(scene, **how)
        hit, false = score(reports, real)
        for j, (m, *_) in enumerate(real):
            table[m][0] += j in hit
            table[m][1] += 1
        for m, *_ in false:
            table[m][2] += 1
        if show:
            missed = [f"M{m}@{(a + b) / 2:.0f}" for j, (m, a, b) in enumerate(real) if j not in hit]
            print(f"  {scene}: found {len(hit)} of {len(real)}, missed {missed}, false "
                  f"{[f'M{m}@{t:.0f}' for m, t, _ in false]}")
    return table


def f1(table, moments=range(1, 6)):
    k, n, bad = (sum(table[m][i] for m in moments) for i in range(3))
    return k, n, bad, 2 * k / max(1, n + k + bad)


def line(name, table):
    k, n, bad, f = f1(table)
    return (f"{name:34} found {k:2} of {n:2} ({100 * k / n:3.0f}%)  false {bad:2}  correct {100 * k / max(1, k + bad):3.0f}%"
            f"  F1 {f:.2f}  | " + "  ".join(f"M{m} {a}/{b} +{c}" for m, (a, b, c) in table.items()))


if __name__ == "__main__":
    scenes = film.SPLIT[sys.argv[1]]
    for method in sys.argv[2:] or METHODS:
        table = evaluate(scenes, show=method == "full", method=method)
        print(line(method, table))
        k, n, bad, _ = f1(table)
        print(f"  95% margin: found {margin(k, n)}, correct {margin(k, k + bad)}")
