"""Check every video the model trains or is scored on, before training. Nothing is changed.

    python tools/audit_training_data.py        -> reports/training_data_audit.md

Per source: videos found, with features, unreadable videos, labels that do not match the video length,
feature files that are damaged or contain NaN/inf, feature rows that do not match the sampled frames,
videos with no usable label, and label time per class (seconds) per split.
"""
import collections
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handwash.extract import FEATURES                                    # noqa: E402
from handwash.labels import CLASSES, IGNORE, OTHER_OR_WRISTS                # noqa: E402
from handwash.sources import ROOT, discover                                 # noqa: E402
from handwash.train import load_labels                                      # noqa: E402


def main() -> None:
    stats = collections.defaultdict(lambda: collections.Counter())
    secs = collections.defaultdict(lambda: np.zeros(len(CLASSES) + 1))
    problems = collections.defaultdict(list)
    for v in discover(["pskus", "metc", "kaggle", "jurmala"]):
        s = stats[v.source]
        s["videos"] += 1
        s[f"split {v.split}"] += 1
        if v.split == "skip":
            continue
        f = FEATURES / f"{v.uid}.npz"
        if not f.exists():
            s["no features"] += 1
            problems[v.source].append(f"no features: {v.uid}")
            continue
        try:
            with np.load(f) as z:
                emb, idx, n, native = z["emb"], z["idx"], int(z["n"]), float(z["native"])
                buf = io.StringIO()
                with redirect_stdout(buf):                     # the loader prints length mismatches
                    step, active, n_ann = load_labels(v, z)
        except Exception as e:                                  # damaged file
            s["damaged features"] += 1
            problems[v.source].append(f"damaged: {v.uid}: {e}")
            continue
        s["with features"] += 1
        if not np.isfinite(emb.astype(np.float32)).all():
            s["NaN/inf in features"] += 1
            problems[v.source].append(f"NaN/inf: {v.uid}")
        if emb.shape[1] != len(idx) or (len(idx) and idx.max() >= n):
            s["rows do not match frames"] += 1
            problems[v.source].append(f"rows/frames: {v.uid}")
        if buf.getvalue():
            s["annotation length mismatch (that annotator ignored)"] += 1
        if n_ann == 0:
            s["no usable label"] += 1
            continue
        y = np.where(step == OTHER_OR_WRISTS, len(CLASSES), step)
        k = y != IGNORE
        secs[(v.source, v.split)] += np.bincount(y[k], minlength=len(CLASSES) + 1) / 10
    L = ["# Training data check", "", "Every video the model trains or is scored on. Nothing was changed.", "",
         "| Source | " + " | ".join(sorted({k for s in stats.values() for k in s})) + " |",
         "|---|" + "---|" * len({k for s in stats.values() for k in s})]
    keys = sorted({k for s in stats.values() for k in s})
    for src, s in stats.items():
        L.append(f"| {src} | " + " | ".join(str(s.get(k, 0)) for k in keys) + " |")
    L += ["", "## Labelled seconds per class", "", "| Source / split | " + " | ".join(list(CLASSES) + ["other or wrists"]) + " |",
          "|---|" + "---|" * (len(CLASSES) + 1)]
    for (src, split), v in sorted(secs.items()):
        L.append(f"| {src} {split} | " + " | ".join(f"{x:.0f}" for x in v) + " |")
    L += ["", "## Problems (first 10 per source)", ""]
    for src, p in problems.items():
        L += [f"- {src}: {len(p)}"] + [f"  - {x}" for x in p[:10]]
    if not problems:
        L.append("- none")
    out = ROOT / "reports" / "training_data_audit.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
