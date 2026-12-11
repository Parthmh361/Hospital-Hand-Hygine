"""Score a trained model on held-out people / departments.

    python -m handwash.evaluate --name base [--split test]

Thresholds are tuned on the validation split only, then applied unchanged to the test split.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from .extract import FEATURES, FPS
from .labels import CLASSES, IGNORE, NUM_CLASSES
from .scoring import Rules, decode, grade
from .sources import ROOT, SOURCES, discover
from .train import RUNS, eval_target, fold_wrists, load_labels, load_model, load_taught, members, predict, with_skeleton

TRUE_MIN_S = 1.0     # a step was "really done" if annotators marked it for at least this long in total


def collect(model, device, split: str, sources, override=None) -> list[dict]:
    """Predictions and labels per held-out video. margin: 0.5 s, the dataset authors' protocol."""
    out = []
    for v in discover(sources):
        f = FEATURES / f"{v.uid}.npz"
        if (override(v) if override else v.split) != split or not f.exists():
            continue
        with np.load(f) as z:
            emb = z["emb"][0]
            cfg = members(model)[0].config
            if cfg.get("skel_dim"):
                emb = with_skeleton(v.uid, z["emb"][:1], cfg.get("extra", "skeleton"))[0]
            step, _, n_ann = load_labels(v, z, 0.5)
            full, active, _ = load_labels(v, z, 0.0)
        if n_ann == 0 or (v.source in ("pskus", "jurmala") and n_ann < 2):
            continue                                   # no consensus, not trustworthy as a test label
        p, a = predict(model, emb, device)
        y = eval_target(step)
        if v.source == "metc":
            y = np.where(y == 0, IGNORE, y)            # "other" is unreliable in METC
        person = v.uid[:20] if v.source == "kaggle" else v.group if v.source == "metc" else v.uid
        r = dict(uid=v.uid, source=v.source, person=person, p=p, a=a, y=y)
        if v.clip_label is None:
            r["true_step"], r["true_active"] = np.maximum(eval_target(full), 0), active == 1
        out.append(r)
    if split == "val" and "own" in sources:            # the app's Check recordings, if any
        for d in load_taught("val"):
            p, a = predict(model, d["emb"][0], device)
            out.append(dict(uid=d["uid"], source="own", person=d["person"], p=p, a=a, y=d["step"]))
    return out


def frame_report(rows: list[dict]) -> dict:
    y = np.concatenate([r["y"] for r in rows])
    p = np.concatenate([fold_wrists(r["p"].argmax(1), r["source"]) for r in rows])
    k = y != IGNORE
    y, p = y[k], p[k]
    labels = np.unique(y)
    pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    return dict(frames=int(k.sum()), accuracy=float((y == p).mean()),
                always_most_common=float(np.bincount(y).max() / len(y)),
                macro_f1=float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
                per_class={CLASSES[c]: dict(precision=float(a), recall=float(b), f1=float(d), seconds=round(int(m) / FPS))
                           for c, a, b, d, m in zip(labels, pr, rc, f1, n)},
                confusion=confusion_matrix(y, p, labels=range(NUM_CLASSES)).tolist())


def confidence(rows: list[dict], n: int = 400, seed: int = 0) -> list[float]:
    """95% range of the frame macro-F1 when the test people are drawn again (bootstrap over people)."""
    people = sorted({r["person"] for r in rows})
    by = {q: [r for r in rows if r["person"] == q] for q in people}
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        pick = [r for q in rng.choice(people, len(people)) for r in by[q]]
        y = np.concatenate([r["y"] for r in pick])
        p = np.concatenate([fold_wrists(r["p"].argmax(1), r["source"]) for r in pick])
        k = y != IGNORE
        out.append(f1_score(y[k], p[k], labels=np.unique(y[k]), average="macro", zero_division=0))
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


def clip_report(rows: list[dict]) -> dict:
    """Kaggle: each clip shows one step; take the step with the most total probability."""
    y = np.array([r["y"][0] for r in rows])
    p = np.array([r["p"].mean(0).argmax() if (y == 0).any() else r["p"][:, 1:].mean(0).argmax() + 1 for r in rows])
    return dict(clips=len(rows), accuracy=float((y == p).mean()),
                per_class={CLASSES[c]: f"{int((p[y == c] == c).sum())}/{int((y == c).sum())}" for c in np.unique(y)})


def episode_report(rows: list[dict], rules: Rules) -> dict:
    """Which of steps 1-6 were done, and PASS/FAIL, against the human annotation."""
    steps = [1, 2, 3, 4, 5, 6]
    rules = replace(rules, required_steps=tuple(steps))
    T, P, tp_, pp_ = [], [], [], []
    for r in rows:
        done = [(r["true_step"] == s).sum() / FPS >= TRUE_MIN_S for s in steps]
        s, rub = decode(r["p"], r["a"], rules, FPS)
        res = grade(s, rub, rules, FPS)
        T.append(done)
        P.append([x in res.steps_covered for x in steps])
        tp_.append(all(done) and r["true_active"].sum() / FPS >= rules.min_total_s)
        pp_.append(res.passed)
    T, P, tp_, pp_ = map(np.array, (T, P, tp_, pp_))
    return dict(episodes=len(rows), step_agreement=float((T == P).mean()),
                step_f1=float(f1_score(T.ravel(), P.ravel(), zero_division=0)),
                missed_step_recall=float((~P[~T]).mean()) if (~T).any() else None,
                done_step_recall=float(P[T].mean()) if T.any() else None,
                all_six_exact=float((T == P).all(1).mean()),
                true_pass=int(tp_.sum()), predicted_pass=int(pp_.sum()), pass_agreement=float((tp_ == pp_).mean()),
                false_pass=int((pp_ & ~tp_).sum()), false_fail=int((~pp_ & tp_).sum()))


def tune(rows: list[dict]) -> Rules:
    best, rules = -1.0, Rules()
    for m in (0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0):
        for w in (0.3, 0.7, 1.1, 1.5):
            r = Rules(min_step_s=m, smooth_s=w)
            e = episode_report(rows, r)
            balanced = ((e["missed_step_recall"] or 0) + (e["done_step_recall"] or 0)) / 2
            if balanced > best:
                best, rules = balanced, r
    return rules


def evaluate(name: str, split: str, sources) -> dict:
    model, device = load_model(RUNS / name / "model.pt")
    val = [r for r in collect(model, device, "val", sources) if "true_step" in r]
    rules = tune(val) if val else Rules()
    rep = dict(model=name, split=split, min_step_s=rules.min_step_s, smooth_s=rules.smooth_s, sources={})
    rows = collect(model, device, split, sources)
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == src]
        d = dict(frames=frame_report(rs), people=len({r["person"] for r in rs}))
        if split == "test":
            d["macro_f1_95"] = confidence(rs)
        ep = [r for r in rs if "true_step" in r]
        d.update(episodes=episode_report(ep, rules) if ep else None, clips=None if ep else clip_report(rs))
        rep["sources"][src] = d
    return rep


def pct(x: float | None) -> str:
    return "none to find" if x is None else f"{x:.1%}"


def to_markdown(rep: dict) -> str:
    L = [f"# Results: {rep['model']} on held-out {rep['split']} data", "",
         f"Tuned on validation only: a step counts at {rep['min_step_s']} s in total, smoothing {rep['smooth_s']} s.", ""]
    for src, d in rep["sources"].items():
        f = d["frames"]
        L += [f"## {src}", "", f"- Frames scored: {f['frames']}",
              f"- Frame accuracy: {f['accuracy']:.1%} (always guessing the most common class: {f['always_most_common']:.1%})",
              f"- Macro-F1: {f['macro_f1']:.3f}" + (f" (95% range over people: {d['macro_f1_95'][0]:.2f} to {d['macro_f1_95'][1]:.2f}, {d['people']} people or videos)" if d.get("macro_f1_95") else ""), "", "| Class | Precision | Recall | F1 | Seconds |", "|---|---|---|---|---|"]
        L += [f"| {c} | {v['precision']:.2f} | {v['recall']:.2f} | {v['f1']:.2f} | {v['seconds']} |" for c, v in f["per_class"].items()]
        if d["clips"]:
            L += ["", f"- Whole clips named correctly: {d['clips']['accuracy']:.1%} of {d['clips']['clips']}", f"- Per step: {d['clips']['per_class']}"]
        if d["episodes"]:
            e = d["episodes"]
            L += ["", f"- Episodes: {e['episodes']}; step done / not done agrees with annotators: {e['step_agreement']:.1%}",
                  f"- Done steps found: {pct(e['done_step_recall'])}; skipped steps flagged: {pct(e['missed_step_recall'])}",
                  f"- PASS/FAIL agreement: {e['pass_agreement']:.1%} ({e['true_pass']} true passes, {e['false_pass']} false passes, {e['false_fail']} false fails)"]
        L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--sources", default=",".join(SOURCES))
    a = ap.parse_args()
    rep = evaluate(a.name, a.split, a.sources.split(","))
    (ROOT / "reports").mkdir(exist_ok=True)
    stem = ROOT / "reports" / f"eval_{a.name}_{a.split}"
    stem.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    stem.with_suffix(".md").write_text(to_markdown(rep))
    print(to_markdown(rep))


if __name__ == "__main__":
    main()
