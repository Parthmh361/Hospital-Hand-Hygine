"""Train the model the app uses, keep it, and only replace the one in use if it is better.

    python -m handwash.train_final [--sources pskus,metc,kaggle,own] [--seeds 3]

Each run is kept in runs/final_<date-time>/ with:
  model.pt     three networks from different seeds, averaged
  rules.json   smoothing chosen on validation data only
  replay.npz   training windows, mixed into personal teaching so the model keeps what it knows
  card.json    what it was trained on and how it scored
  report.md    scores on the held-out test people and departments
The run is copied to runs/final/, which the app loads, only if it scores higher on the validation data
than the model already there. Both are scored on the same videos, so the comparison is fair.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import Counter
from datetime import datetime

import numpy as np

from .evaluate import collect, evaluate, to_markdown, tune
from .experiment import SETTINGS
from .extract import BACKBONE
from .train import RUNS, Sampler, load_model, load_split, members, save_model, train

REPLAY_WINDOWS = 512
LIVE = RUNS / "final"


def val_score(name: str, sources) -> tuple[float, dict]:
    """Mean frame macro-F1 over the validation sources: the number used to compare models."""
    rep = evaluate(name, "val", sources)
    per = {s: round(d["frames"]["macro_f1"], 4) for s, d in rep["sources"].items()}
    return float(np.mean(list(per.values()))), per


def summary(rep: dict) -> dict:
    out = {}
    for s, d in rep["sources"].items():
        out[s] = dict(macro_f1=round(d["frames"]["macro_f1"], 3), accuracy=round(d["frames"]["accuracy"], 3))
        if d.get("clips"):
            out[s]["clips_right"] = round(d["clips"]["accuracy"], 3)
        if d.get("episodes"):
            e = d["episodes"]
            out[s].update(step_done_agreement=round(e["step_agreement"], 3), done_steps_found=e["done_step_recall"],
                          skipped_steps_flagged=e["missed_step_recall"], pass_fail_agreement=round(e["pass_agreement"], 3))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="pskus,metc,kaggle,own")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--decide-on", default="all",
                    help="sources whose validation scores decide whether this model replaces the one in use, e.g. "
                         "metc,pskus when the model in use was trained on part of the current Kaggle validation set")
    ap.add_argument("--setting", default="base", help="a setting from handwash.experiment, picked on validation data")
    ap.add_argument("--force", action="store_true", help="put this model in use even if it scores lower")
    a = ap.parse_args()
    src = a.sources.split(",")
    name = datetime.now().strftime("final_%Y%m%d-%H%M")
    out = RUNS / name
    mk = SETTINGS[a.setting].get("model_kw", {})
    extra = mk.get("extra", "skeleton") if mk.get("skel_dim") else False      # movement or skeleton input
    tr, va = load_split(src, "train", skeleton=extra), load_split(src, "val", skeleton=extra)
    print(f"{name}: {len(tr)} train videos, {len(va)} validation videos", flush=True)

    nets, seed_val = [], []
    for seed in range(a.seeds):
        print(f"--- network {seed + 1} of {a.seeds}", flush=True)
        kw = dict(SETTINGS[a.setting])
        steps = kw.pop("steps", a.steps)
        seed_val.append(round(train(tr, va, out / f"seed{seed}", seed, steps, log=lambda *x: print(*x, flush=True), **kw), 4))
        nets += members(load_model(out / f"seed{seed}" / "model.pt")[0])
    save_model(out / "model.pt", nets, sources=src)
    for seed in range(a.seeds):
        shutil.rmtree(out / f"seed{seed}")

    model, device = load_model(out / "model.pt")
    rules = tune([r for r in collect(model, device, "val", src) if "true_step" in r])
    # The step minimum tuned on soap-and-water washing (long steps) is too strict for a 20 s rub,
    # so only the smoothing is carried over. The minimum stays adjustable in the app.
    (out / "rules.json").write_text(json.dumps(dict(smooth_s=rules.smooth_s)))
    s = Sampler(tr, np.random.default_rng(99))
    x, st, ac = [], [], []
    for _ in range(REPLAY_WINDOWS // 64):
        xb, sb, ab, _, _ = s.batch(64)
        x.append(xb.numpy().astype(np.float16)), st.append(sb.numpy()), ac.append(ab.numpy())
    np.savez(out / "replay.npz", x=np.concatenate(x), step=np.concatenate(st), active=np.concatenate(ac))

    print("scoring on validation and test data", flush=True)
    score, per = val_score(name, src)
    test = evaluate(name, "test", src)
    (out / "report.md").write_text(to_markdown(test))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    card = dict(name=name, created=datetime.now().astimezone().isoformat(timespec="seconds"), code=commit,
                sources=src, setting=a.setting, backbone=BACKBONE, networks=a.seeds, smooth_s=rules.smooth_s,
                train_videos=dict(Counter(d["source"] for d in tr)), val_videos=dict(Counter(d["source"] for d in va)),
                network_val=seed_val, val_macro_f1=round(score, 4), val_per_source=per, test=summary(test))

    if (LIVE / "model.pt").exists():
        old, old_per = val_score("final", src)
        old_name = json.loads((LIVE / "card.json").read_text())["name"] if (LIVE / "card.json").exists() else "final"
        card["compared_with"] = dict(name=old_name, val_macro_f1=round(old, 4), val_per_source=old_per)
        on = list(per) if a.decide_on == "all" else [x for x in a.decide_on.split(",") if x in per and x in old_per]
        new_d, old_d = float(np.mean([per[x] for x in on])), float(np.mean([old_per[x] for x in on]))
        card["decided_on"] = on
        promote = a.force or new_d > old_d
        verdict = (f"{'better' if new_d > old_d else 'not better'} than {old_name} on {'+'.join(on)} "
                   f"({new_d:.3f} vs {old_d:.3f}); all sources: {score:.3f} vs {old:.3f}")
    else:
        promote, verdict = True, "first model"
    card["in_use"] = promote
    (out / "card.json").write_text(json.dumps(card, indent=1))
    if promote:
        if LIVE.exists():
            shutil.rmtree(LIVE)
        shutil.copytree(out, LIVE)
    print(to_markdown(test))
    print(f"{name}: validation macro-F1 {score:.3f}, {verdict}. "
          f"{'Now in use: runs/final/' if promote else 'Kept in ' + str(out) + ' but NOT put in use.'}", flush=True)


if __name__ == "__main__":
    main()
