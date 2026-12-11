"""Compare training settings on the validation data only (the test data is never used here).

    python -m handwash.experiment base context wide ...

Every setting is trained with the same seed on the same data, and its best validation macro-F1 per source
is appended to reports/experiments.jsonl.
"""
from __future__ import annotations

import json
import sys
import time

from .sources import ROOT
from .extract import BACKBONE
from .train import RUNS, load_split, train

SETTINGS = {
    "base": dict(),
    "context": dict(model_kw=dict(dilations=(1, 2, 4, 8, 16))),                       # sees 3.1 s either side
    "context2": dict(model_kw=dict(dilations=(1, 2, 4, 8, 16, 32))),                  # 6.3 s either side
    "wide": dict(model_kw=dict(d=320)),
    "lowdrop": dict(model_kw=dict(p=0.15)),
    "slow": dict(lr=5e-4, steps=9000),
    "context_wide": dict(model_kw=dict(d=320, dilations=(1, 2, 4, 8, 16))),
    # same as above, with the hand skeleton as a second input (needs: python -m handwash.skeleton)
    "skel": dict(model_kw=dict(skel_dim=133)),
    "context_skel": dict(model_kw=dict(dilations=(1, 2, 4, 8, 16), skel_dim=133)),
    # with movement features (dense optical flow in the hand crop; needs: python -m handwash.flow)
    "flow": dict(model_kw=dict(skel_dim=33, extra="flow")),
    "context_flow": dict(model_kw=dict(dilations=(1, 2, 4, 8, 16), skel_dim=33, extra="flow")),
    # more weight on basin-like videos (top-down Kaggle, lab sink METC), less on ceiling CCTV
    "context_basin": dict(model_kw=dict(dilations=(1, 2, 4, 8, 16)),
                          mix=dict(pskus=0.25, metc=0.35, kaggle=0.35, jurmala=0.05, own=1.0)),
}


def main() -> None:
    args = sys.argv[1:]
    src = ["pskus", "metc", "kaggle", "own"]
    seeds = [0]
    while args and args[0].startswith("--"):
        if "=" not in args[0]:
            print(__doc__ + "\nOptions: --sources=a,b,c --seeds=0,1,2   Settings: " + ", ".join(SETTINGS))
            return
        key, val = args[0][2:].split("=", 1)
        if key == "sources":
            src = val.split(",")
        elif key == "seeds":
            seeds = [int(x) for x in val.split(",")]
        args = args[1:]
    names = args or ["base", "context"]
    skel = "flow" if any("flow" in n for n in names) else "skeleton" if any("skel" in n for n in names) else False
    extra_dim = {"flow": 33, "skeleton": 133}.get(skel or "", 0)
    # with a skeleton setting in the list, every setting gets the same data (zeros fill the skeleton part
    # for settings that do not use it), so the comparison is fair
    tr, va = load_split(src, "train", skeleton=skel), load_split(src, "val", skeleton=skel)
    n_train = {s: sum(d["source"] == s for d in tr) for s in src}
    print("train videos", n_train, flush=True)
    for name, seed in [(n, s) for s in seeds for n in names]:
        kw = dict(SETTINGS[name])
        if skel and "skel_dim" not in kw.get("model_kw", {}):
            kw["model_kw"] = {**kw.get("model_kw", {}), "skel_dim": 0}
            kw["drop_skeleton"] = True
        steps = kw.pop("steps", 12000)
        hist = []
        t0 = time.time()
        drop = kw.pop("drop_skeleton", False)
        trd = [{**d, "emb": d["emb"][..., :-extra_dim]} for d in tr] if drop else tr
        vad = [{**d, "emb": d["emb"][..., :-extra_dim]} for d in va] if drop else va
        tag = (f"exp_{name}" + ("" if BACKBONE.startswith("vit_small") else "_" + BACKBONE.split("_")[1])
               + ("_" + "_".join(src) if src != ["pskus", "metc", "kaggle", "own"] else "") + (f"_seed{seed}" if seed else ""))
        train(trd, vad, RUNS / tag, seed, steps, log=lambda *x: (hist.append(x), print(name, *x, flush=True)), **kw)
        h = json.loads((RUNS / tag / "history.json").read_text())
        best = max(h, key=lambda r: sum(r["val"].values()))
        row = dict(setting=name, seed=seed, backbone=BACKBONE, sources=src, train_videos=n_train, best_step=best["step"], val=best["val"],
                   mean=round(sum(best["val"].values()) / len(best["val"]), 4), minutes=round((time.time() - t0) / 60, 1))
        print("RESULT", json.dumps(row), flush=True)
        with open(ROOT / "reports" / "experiments.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
