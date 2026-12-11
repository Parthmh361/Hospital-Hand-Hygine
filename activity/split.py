"""Which ward scenes are for what. Run once; the result is locked in split.json.

Scenes that share footage (measured picture by picture) never cross sets, and only one of each such group is scored, so the
same footage is never counted twice. Validation and final test are chosen to hold similar numbers of each moment.
"""
import itertools
import json
import random
from pathlib import Path

HERE = Path(__file__).parent
PRACTICE = ["004", "008", "009", "012", "019", "022", "023", "024", "030", "031", "033", "034"]    # already looked at
SHARED = [["001", "015"], ["002", "018"], ["007", "029"], ["010", "026"], ["005", "016", "023"]]
if __name__ == "__main__":
    captions, rng = json.loads((HERE / "captions.json").read_text()), random.Random(2026)
    unused = [s for s in captions if s not in PRACTICE and s not in ("005", "016")]
    skipped = [s for group in SHARED[:4] for s in group if s != rng.choice(sorted(group))]
    for group in SHARED[:4]:            # exactly one of each group stays
        keep = [s for s in group if s not in skipped] or [group[0]]
        skipped = [s for s in skipped if s != keep[0]] + [s for s in group if s != keep[0] and s not in skipped]
    pool = [s for s in unused if s not in skipped]
    count = lambda scenes, m: sum(label[0] == m for s in scenes for label in captions[s]["labels"])
    options = [c for c in itertools.combinations(pool, len(pool) // 2)]
    uneven = lambda c: sum(abs(2 * count(c, m) - count(pool, m)) for m in range(1, 6))
    best = min(map(uneven, options))
    validation = rng.choice([c for c in options if uneven(c) == best])
    out = {"practice": PRACTICE, "validation": sorted(validation), "final": sorted(set(pool) - set(validation)),
           "not used, shares footage": sorted(set(skipped) | {"005", "016"})}
    (HERE / "split.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print({k: {m: count(out[k], m) for m in range(1, 6)} for k in ("validation", "final")})
