"""python activity/sanitised.py: was each hand rub seen, and was each moment judged right? Practice scenes only.

1. Rubs: how many were found, how many were false, and how far off the start is, against my labels.
2. Stage 2 alone: the true activities are given. Who is who, the rubs and the rules are the system's own.
3. End to end: the activities are Stage 1's own.
The weights used on a scene are always learned from the other 11. The ones for sanitise.py, from all 12, are printed last.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import evaluate as ev  # first: sets cache folders
import numpy as np
from engine import Engine
from sanitise import Rubbing, cues
from scenes_practice import ACTIVITIES
from sklearn.linear_model import LogisticRegression

film, SCENES = ev.film, ev.film.SPLIT["practice"]

# Every hand rub, in film seconds: (from, to[, L or R when two staff are in view: the left or right one]). Made by eye from
# still pictures, 0.2 s apart, before any detection was run. A rub starts when the hands come together, after the pump.
# Not rubs: hands folded at rest (022: 4-7 and 41-48) and gloves going on or off (004: 43-46, 033: 5-18, 034: 82-84).
RUBS = {
    "004": [(9.9, 13.6), (49.2, 59.1)],
    "008": [(9.9, 16.6), (30.1, 35.0)],
    "009": [(7.5, 12.1), (32.0, 37.6)],
    "012": [(16.5, 19.0)],
    "019": [(6.9, 9.2, "R"), (17.4, 24.9, "R"), (27.6, 33.3, "L"), (67.7, 73.7)],
    "022": [(9.5, 14.2), (48.8, 53.6, "L"), (56.8, 61.1)],
    "023": [(5.8, 10.3)],
    "024": [],
    "030": [(5.9, 14.5), (33.1, 41.0)],
    "031": [(3.5, 9.9), (32.6, 37.7), (38.3, 44.9), (73.2, 79.1)],
    "033": [(1.7, 4.9), (38.3, 39.2), (41.8, 47.1)],
    "034": [(2.0, 7.7), (22.0, 23.9), (36.3, 47.5), (85.6, 92.9), (106.4, 115.3)],
}
WHO = {"019": "RRRL---", "022": "L-RL-"}        # who did each of ACTIVITIES, where two staff are in view
MISSED = {("012", 57.0), ("019", 48.0), ("022", 16.5), ("024", 11.0), ("024", 39.0)}    # the auditors marked all others done
OUTCOMES = {"compliant": "done", "missed": "missed", "unknown": "cannot tell"}
SETTINGS = [(c, p) for c in (.5, 1., 1.5) for p in (.8, 1.2, 1.8)]      # (caution, patience) to choose from
LOOK = 1.3                                      # s an answer of the second opinion holds, as in sanitise.py


# ---- labels and weights ----

def someone(row, side="-"):
    """The staff member a label is about: the left or right one of two, else the tallest."""
    staff = sorted((p for p in row["people"] if p["role"] == "staff"), key=lambda p: p["kp"][5][0] + p["kp"][6][0])
    if len(staff) < (1 if side == "-" else 2):
        return None
    height = lambda p: max(k[1] for k in p["kp"]) - min(k[1] for k in p["kp"])
    return staff[0] if side == "L" else staff[-1] if side == "R" else max(staff, key=height)


def labelled(scene):
    """For each rub in RUBS: {time: person} for the pictures in which the ward camera could see it."""
    return [{row["t"]: p["id"] for row in film.settle_all(scene) if a <= row["film"] <= b
             for p in [someone(row, *side or "-")] if p} for a, b, *side in RUBS[scene]]


def examples(scene):
    """[(cues, rubbing or not)] every 0.4 s"""
    asked, out, rubs = {}, [], {(t, i) for rub in labelled(scene) for t, i in rub.items()}
    for n, row in enumerate(film.settle_all(scene)):
        for p in row["people"]:
            if (row["t"], p["raw"]) in row["asked"]:
                asked[p["id"]] = row["t"], row["asked"][row["t"], p["raw"]]
            when, answer = asked.get(p["id"], (-9, None))
            answer = answer if row["t"] - when <= LOOK else None
            if n % 4 == 0 and p["role"] == "staff" and (p["hands"] or answer):
                out.append((cues(p["hands"], answer), (row["t"], p["id"]) in rubs))
    return out


def fit(scenes):
    """The weights for sanitise.cues. Every scene counts the same, however long it is."""
    data = [(x, y, 1 / len(EXAMPLES[s])) for s in scenes for x, y in EXAMPLES[s]]
    x, y, w = (np.array(c) for c in zip(*data))
    scale = np.append(x[:, :-1].std(0), 1)
    return LogisticRegression(class_weight="balanced", fit_intercept=False, max_iter=3000).fit(
        x / scale, y, sample_weight=w / w.mean()).coef_[0] / scale


# ---- 1. rubs ----

def watch(scene, *settings):
    """Marks in every row who is rubbing since when, and returns the rubs the engine counts: [(person, from, to)]"""
    rubbing, engine, rows = Rubbing(LEFT_OUT[scene], *settings), Engine([], ev.ENGINE), film.settle_all(scene)
    events = [e for row in rows for e in engine.update(row["t"], [{**p, "touch": {}} for p in rubbing(row)["people"]])]
    events += engine.update(rows[-1]["t"] + 4, [])
    return [(e["track"], e["info"]["began"], e["info"]["began"] + e["info"]["seconds"]) for e in events if e["result"] == "rub"]


def check_rubs(scene, found):
    """({label: (start, end) off by how many s} for those found, false rubs, labels in view for at least 1 s)"""
    labels = labelled(scene)
    hits, false = {}, []
    for person, a, b in found:
        same = [n for n, rub in enumerate(labels) if any(a <= t <= b and who == person for t, who in rub.items())]
        for n in same:
            hits.setdefault(n, (a - min(labels[n]), b - max(labels[n])))
        if not same:
            false.append((a, b))
    seen = [n for n, rub in enumerate(labels) if len(rub) >= 10]
    return {n: e for n, e in hits.items() if n in seen}, false, seen


def quality(results):
    """(found, false, real, F1)"""
    k, bad, n = (sum(len(r[i]) for r in results) for i in range(3))
    return k, bad, n, 2 * k / (n + k + bad)


# ---- 2. the true activities ----

def given(scene):
    """{number of the activity: the engine's outcome}. The engine recognises no contact itself here; it is told."""
    rows, engine, out, touched, held = film.settle_all(scene), Engine([], ev.ENGINE), {}, {}, {}
    todo = {}
    for n, (moment, at, _) in enumerate(ACTIVITIES[scene]):
        near = [(abs(r["film"] - at), k) for k, r in enumerate(rows) if someone(r, WHO.get(scene, "-" * 9)[n])]
        todo.setdefault(min(near)[1], []).append(n)
    end = rows[-1]["t"]
    for k, row in enumerate([*rows, *({"t": end + s, "people": []} for s in range(1, 60))]):
        events = engine.update(row["t"], [{**p, "touch": {}} for p in row["people"]])
        for n in todo.get(k, []):
            moment, who = ACTIVITIES[scene][n][0], someone(row, WHO.get(scene, "-" * 9)[n])["id"]
            if moment < 3:          # for a procedure, touching the patient counts as a contact too
                before = max((x for x in (touched.get(who), held.get(who) if moment == 2 else None) if x), default=None)
                events.append(engine.judge_before(who, engine.tracks[who], str(n), moment, row["t"], before, "it"))
                held[who] = row["t"]
            else:
                engine.after(who, engine.tracks[who], moment, str(n), row["t"])
                touched[who] = held[who] = row["t"]
        out.update({int(e["zone"]): e for e in events if e["result"] in OUTCOMES and e["moment"]})
    return out


# ---- 3. Stage 1's activities ----

def recognised(scene):
    """[(moment, film second, outcome or None)] for every activity Stage 1 reports. None: the same visit simply went on."""
    log = []

    class Watched(Engine):
        def update(self, t, people):
            assert all("rubbing" in p for p in people if p["role"] == "staff"), "the rubs did not reach the engine"
            events = super().update(t, people)
            log.extend([(self, e) for e in events])
            return events

    plain, ev.Engine = ev.Engine, Watched
    try:
        found = ev.recognise(scene)
    finally:
        ev.Engine = plain
    activities = [e for _, e in log if e["result"] == "activity"]
    if log:                                     # nobody in view after the film: lets the limits run out
        engine = log[0][0]
        for s in range(1, 60):
            engine.update(engine.now + 1, [])
    outcomes = [e for _, e in log if e["result"] in OUTCOMES and e["moment"]]
    return [(moment, at, next((o for o in outcomes if (o["track"], o["moment"]) == (a["track"], moment)
                               and abs(o["t"] - o["info"]["since"] - a["info"]["at"]) < .2), None))
            for (moment, at, _), a in zip(found, activities)]


def paired(reports, real):
    """{number of the true activity: number of the report}, nearest first, as evaluate.score counts them"""
    out = {}
    for _, i, j in sorted((abs(t - at), i, j) for i, (m, t, _) in enumerate(reports)
                          for j, (n, at, _) in enumerate(real) if m == n and abs(t - at) <= 3):
        if j not in out and i not in out.values():
            out[j] = i
    return out


# ---- reports ----

def table(name, answers):
    """answers: {(scene, number): outcome event, or None if the activity was not recognised}"""
    print(f"\n{name}")
    marked = [(s, n, moment, at) for s in SCENES for n, (moment, at, by_auditors) in enumerate(ACTIVITIES[s]) if by_auditors]
    right = 0
    for truth in ("done", "missed"):
        mine = [m for m in marked if ((m[0], m[3]) in MISSED) == (truth == "missed")]
        said = {m: OUTCOMES[answers[m[:2]]["result"]] if answers.get(m[:2]) else "not recognised" for m in mine}
        count = {o: sum(v == o for v in said.values()) for o in ("done", "missed", "cannot tell", "not recognised")}
        right += count[truth]
        print(f"  auditors said {truth:6} ({len(mine):2}): " + ", ".join(f"{o} {c}" for o, c in count.items() if c)
              + f"   right {count[truth]} of {len(mine)} (95% margin {ev.margin(count[truth], len(mine))})")
        for (s, n, moment, at), o in said.items():
            if o != truth or truth == "missed":
                why = answers[s, n]["detail"] if answers.get((s, n)) else ""
                print(f"      {s} M{moment} at {at:5.1f}: {o}. {why}")
    print(f"  right in all {right} of {len(marked)} (95% margin {ev.margin(right, len(marked))}); "
          f"always answering done: {len(marked) - len(MISSED)} of {len(marked)}")


if __name__ == "__main__":
    EXAMPLES = {s: examples(s) for s in SCENES}
    LEFT_OUT = {s: fit([q for q in SCENES if q != s]) for s in SCENES}

    tried = {g: {s: check_rubs(s, watch(s, *g)) for s in SCENES} for g in SETTINGS}
    blind = {s: max(SETTINGS, key=lambda g: quality([tried[g][q] for q in SCENES if q != s])[3]) for s in SCENES}
    results = {s: check_rubs(s, watch(s)) for s in SCENES}          # last, so the rows keep the marks of the real settings
    print("1. Hand rubs")
    for s, (hits, false, seen) in results.items():
        at = lambda t: film.film_time(t, film.settle_all(s))
        print(f"  {s}: found {len(hits)} of {len(seen)}" + "".join(f", missed {RUBS[s][n][0]}" for n in seen if n not in hits)
              + "".join(f", false {at(a):.0f}-{at(b):.0f}" for a, b in false))
    hidden = sum(map(len, RUBS.values())) - sum(len(r[2]) for r in results.values())
    for name, r in (("settings as in sanitise.py", list(results.values())), ("settings chosen on the other scenes", [tried[blind[s]][s] for s in SCENES])):
        k, bad, n, f = quality(r)
        off = np.abs([e[0] for hits, *_ in r for e in hits.values()])
        print(f"  {name:36} found {k} of {n} (95% margin {ev.margin(k, n)}), false {bad}, correct {k} of {k + bad} ({ev.margin(k, k + bad)}), F1 {f:.2f}; "
              f"start off by {np.median(off):.1f} s (half of them), {np.percentile(off, 90):.1f} s (9 in 10)")
    print(f"  {hidden} more rubs were in view for less than 1 s, because the film shows them in a close-up")

    answers = {s: given(s) for s in SCENES}
    table("2. Stage 2 alone: the true activities given", {(s, n): e for s in SCENES for n, e in answers[s].items()})

    reports, flags = {}, []
    for s in SCENES:
        found = recognised(s)
        pairs = paired(found, ACTIVITIES[s])
        reports.update({(s, j): found[i][2] for j, i in pairs.items()})
        truly = {i for j, i in pairs.items() if (s, ACTIVITIES[s][j][1]) in MISSED}
        flags += [(s, m, at, o["detail"], i in truly) for i, (m, at, o) in enumerate(found) if o and o["result"] == "missed"]
    table("3. End to end: the activities Stage 1 recognised", reports)
    seconds = sum(film.settle_all(s)[-1]["t"] - film.settle_all(s)[0]["t"] for s in SCENES)
    print(f"  flags raised {len(flags)}, of which {sum(f[-1] for f in flags)} on an activity the auditors marked as missed, in {seconds / 60:.0f} min of film")
    for s, moment, at, why, true in flags:
        print(f"      {s} M{moment} at {at:5.1f}: {'right' if true else 'WRONG'}. {why}")

    print("\nweights for sanitise.py:", np.round(fit(SCENES), 2).tolist())
