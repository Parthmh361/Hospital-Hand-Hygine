"""python activity/train.py: learns "hands on the patient / the surroundings / neither" from the labelled scenes.

Three small models sit on top of large, unchanged ones (pose, depth, image and vision-language models):
  hands: a forest on 12 measurements of each hand (contact.py)
  looks: a linear layer on what the image model sees (look.py)
  mix:   weighs those two and the second opinion (verify.py), 6 inputs
Every score printed is for scenes left out of all three. The saved models use all labelled scenes.
"""
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from paths import WEIGHTS  # first: sets cache folders
import numpy as np
import scenes_film as film
from recognise import KINDS, Touch, near
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def labelled(scene):
    """[(row, person, label)] for each picture I labelled, picking the staff member the label is about."""
    from scenes_practice import HANDS
    out = []
    for row in film.settle_all(scene):
        staff = sorted((p for p in row["people"] if p["role"] == "staff"), key=lambda p: p["kp"][5][0] + p["kp"][6][0])
        for a, b, label, *side in HANDS[scene]:
            if a <= row["film"] <= b and len(staff) >= (2 if side else 1):
                out.append((row, staff[0] if side == ["L"] else staff[-1] if side == ["R"] else max(
                    staff, key=lambda p: max(k[1] for k in p["kp"]) - min(k[1] for k in p["kp"])), label))
    return out


def examples(scene):
    """Hard cases only: hands far from every zone need no model. One example every 0.4 s, when the image model looked."""
    held, out = {}, []
    for row in film.settle_all(scene):      # answers hold for 1.3 s, as when running live
        for p in row["people"]:
            for kind in ("seen", "asked"):
                if (row["t"], p["raw"]) in row[kind]:
                    held[kind, p["id"]] = row["t"], row[kind][row["t"], p["raw"]]
            p["asked"] = next((a for t, a in [held.get(("asked", p["id"]), (-9, None))] if row["t"] - t <= 1.3), None)
    for row, p, label in labelled(scene):
        hands = [x for x, _ in p["hands"].values() if near(x)]
        if hands and (row["t"], p["raw"]) in row["seen"]:
            out.append({"hands": hands, "seen": row["seen"][row["t"], p["raw"]], "asked": p["asked"], "label": KINDS.index(label)})
    return out


def gather(data, scenes, values):
    """values(example) -> list of inputs. Every scene counts the same, however long it is."""
    x, y, w = [], [], []
    for s in scenes:
        rows = [(v, e["label"]) for e in data[s] for v in values(e)]
        x += [v for v, _ in rows]
        y += [label for _, label in rows]
        w += [1 / max(1, len(rows))] * len(rows)
    return np.array(x), np.array(y), np.array(w) / np.mean(w)


def fit_hands(data, scenes):
    x, y, w = gather(data, scenes, lambda e: e["hands"])
    return RandomForestClassifier(200, max_depth=5, min_samples_leaf=8, max_features=4, class_weight="balanced_subsample",
                                  random_state=0).fit(x, y, sample_weight=w)


def fit_looks(data, scenes):
    x, y, w = gather(data, scenes, lambda e: [e["seen"]])
    return make_pipeline(StandardScaler(), LogisticRegression(C=1e-3, max_iter=3000, class_weight="balanced")).fit(
        x, y, logisticregression__sample_weight=w)


def fit_mix(data, scenes, evidence):
    x, y, w = gather(evidence, scenes, lambda e: [e["x"]])
    return LogisticRegression(C=.3, max_iter=3000, class_weight="balanced").fit(x, y, sample_weight=w)


def fit(data, scenes):
    """All three models. The mix learns from what the other two say about scenes they were not trained on."""
    evidence = {}
    for s in scenes:
        rest = [q for q in scenes if q != s]
        partial = Touch(fit_hands(data, rest), fit_looks(data, rest), None)
        rows = partial.evidence([(e["hands"], e["seen"], e["asked"]) for e in data[s]]) if data[s] else []
        evidence[s] = [{"x": x, "label": e["label"]} for x, e in zip(rows, data[s])]
    return Touch(fit_hands(data, scenes), fit_looks(data, scenes), fit_mix(data, scenes, evidence))


def report(name, truth, p):
    """p: chances in the order P, S, N."""
    truth, p = np.array(truth), np.array(p)
    touch, kind = truth != 2, truth < 2
    print(f"{name:22} touching or not {roc_auc_score(touch, 1 - p[:, 2]):.3f}   patient or surroundings "
          f"{roc_auc_score(truth[kind] == 0, p[kind, 0] / (p[kind, 0] + p[kind, 1] + 1e-9)):.3f}   all three right "
          f"{np.mean([np.mean(p[truth == k].argmax(1) == k) for k in range(3)]):.0%}", flush=True)


if __name__ == "__main__":
    data = {s: examples(s) for s in film.SPLIT["practice"]}
    print({s: {k: sum(e["label"] == i for e in d) for i, k in enumerate(KINDS)} for s, d in data.items()})
    left_out, truth, said = {}, [], {"12 measurements": [], "image model": [], "second opinion": [], "all three": []}
    for s in data:
        left_out[s] = fit(data, [q for q in data if q != s])
        truth += [e["label"] for e in data[s]]
        for e in data[s]:
            h, a = left_out[s].hands.predict_proba(np.array(e["hands"])), e["asked"]
            said["12 measurements"].append(h[h[:, 2].argmin()])
            said["second opinion"].append([a["patient"] + a["equipment"], a["surroundings"], a["rubbing"] + a["free"]] if a else [1 / 3] * 3)
        said["image model"] += list(left_out[s].looks.predict_proba(np.array([e["seen"] for e in data[s]])))
        said["all three"] += list(left_out[s]([(e["hands"], e["seen"], e["asked"]) for e in data[s]]))
    for name, p in said.items():
        report(name, truth, p)
    (WEIGHTS / "touch_left_out.pkl").write_bytes(pickle.dumps(left_out))
    final = fit(data, list(data))
    (WEIGHTS / "touch.pkl").write_bytes(pickle.dumps(final))
    print("weights of the mix (rows P, S, N):\n", np.round(final.mix.coef_, 2))
