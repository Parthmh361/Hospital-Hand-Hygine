"""Check every dataset archive in the project: what it holds, whether it duplicates another, whether it
is usable for hand-wash step recognition, and how much of it the model already uses. Nothing is unpacked.

    python tools/audit_zips.py            -> reports/data_audit.md
"""
import collections
import hashlib
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RAW, FEATURES = ROOT / "data" / "raw", ROOT / "data" / "features"
VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".m4v"}
CACHE = RAW / ".md5_cache.json"
EXPECTED = {"Location_1.zip": 3817955258, "Location_2.zip": 13356081, "Location_3.zip": 9442665318, "Location_4.zip": 3678540356}

KNOWN = [  # (name pattern, dataset, source key, what it is)
    (r"^DataSet\d+\.zip$", "PSKUS hospital (Zenodo 4537209)", "pskus", "hospital sink CCTV, washing, per-frame labels by up to 7 annotators"),
    (r"^Interface_number_\d\.zip$", "METC lab (Zenodo 5808789)", "metc", "lab sink, washing, per-frame labels, 1 annotator"),
    (r"^Location_\d\.zip$", "Jurmala hospital (Zenodo 5808764)", "jurmala", "hospital sink CCTV, washing, per-frame labels, 2 annotators"),
    (r"^kaggle-dataset-6classes\.tar$", "Kaggle Hand Wash sample", "kaggle", "top-down sink, one step per clip, includes wrists"),
]


def md5(path: Path, cache: dict) -> str:
    key = f"{path.resolve()}|{path.stat().st_size}|{path.stat().st_mtime_ns}"
    if key not in cache:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        cache[key] = h.hexdigest()
    return cache[key]


def members(path: Path) -> list[tuple[str, int]]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            return [(i.filename, i.file_size) for i in z.infolist() if not i.is_dir()]
    with tarfile.open(path) as t:
        return [(m.name, m.size) for m in t.getmembers() if m.isfile()]


def main() -> None:
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    archives = sorted([p for p in RAW.glob("*/zips/*") if p.suffix in (".zip", ".tar")] + list(RAW.glob("kaggle6/*.tar"))
                      + [p for p in RAW.glob("incoming/*") if p.suffix in (".zip", ".tar")], key=lambda p: (p.name, str(p)))
    feats = {f.stem for f in FEATURES.glob("*.npz")}
    rows, by_hash = [], collections.defaultdict(list)
    for p in archives:
        h = md5(p, cache)
        by_hash[h].append(p)
        kind = next((k for k in KNOWN if re.match(k[0], p.name)), None)
        try:
            files = members(p)
            broken = None
        except (zipfile.BadZipFile, tarfile.TarError, OSError, EOFError) as e:
            files, broken = [], str(e)
        vids = [f for f, _ in files if PurePosixPath(f).suffix.lower() in VIDEO]
        labels = [f for f, _ in files if PurePosixPath(f).suffix.lower() in (".json", ".csv") and "nnotat" in f]
        used = 0
        if kind and kind[2] in ("pskus", "metc", "jurmala"):
            part = p.stem
            used = sum(f"{kind[2]}_{part}_{PurePosixPath(v).stem}" in feats for v in vids)
        elif kind and kind[2] == "kaggle":
            used = sum(f"kaggle_{PurePosixPath(v).stem}" in feats for v in vids)
        rows.append(dict(path=p, hash=h, kind=kind, videos=len(vids), labels=len(labels), used=used, broken=broken,
                         gb=p.stat().st_size / 1e9))
    CACHE.write_text(json.dumps(cache))

    # the copy the project uses is the original; a copy in incoming/ is the duplicate
    first = {h: sorted(ps, key=lambda q: "incoming" in str(q))[0] for h, ps in by_hash.items()}
    L = ["# Dataset archive check", "",
         "Every archive in `data/raw` (including files moved in from Downloads to `data/raw/incoming`).",
         "Nothing was unpacked to make this table; duplicates are found by checksum (MD5).", "",
         "| Archive | GB | Dataset | Videos | Label files | Used by the model | Verdict |", "|---|---|---|---|---|---|---|"]
    flags = []
    for r in rows:
        p, k = r["path"], r["kind"]
        rel = p.relative_to(RAW)
        orig = first[r["hash"]]
        if r["broken"] and p.name in EXPECTED and p.stat().st_size < EXPECTED[p.name]:
            verdict = f"still downloading ({p.stat().st_size / 1e9:.1f} of {EXPECTED[p.name] / 1e9:.1f} GB)"
        elif r["broken"]:
            verdict = f"**FLAG: unreadable archive** ({r['broken'][:60]}). Download again."
        elif orig != p and "incoming" in str(p):
            verdict = f"**FLAG: duplicate** of `{orig.relative_to(RAW)}`, adds nothing. Safe to delete."
        elif r["videos"] == 0:
            verdict = "**FLAG: no videos**" + (" (summary tables only)" if r["gb"] < 0.05 else "")
        elif k is None:
            verdict = "**NEW, unknown format**: check its labels by hand"
        elif k[2] == "kaggle":
            verdict = "useful: one step per clip, labels in folder names; only public wrist clips"
        elif r["labels"] == 0:
            verdict = "**FLAG: videos without labels**: would need tagging"
        elif r["videos"] < 10:
            verdict = f"useful but tiny ({r['videos']} videos)"
        else:
            verdict = "useful: labelled washing videos"
        if verdict.startswith("**FLAG"):
            flags.append((rel, verdict))
        use = f"{r['used']} of {r['videos']}" if r["videos"] else "-"
        L.append(f"| `{rel}` | {r['gb']:.2f} | {k[1] if k else 'unknown'} | {r['videos']} | {r['labels']} | {use} | {verdict} |")
    todo = [(r["path"].relative_to(RAW), r["videos"] - r["used"]) for r in rows
            if r["kind"] and r["videos"] > r["used"] and first[r["hash"]] == r["path"]]
    L += ["", "## Useful but not yet used by the model", ""] + [f"- `{a}`: {n} videos still to process" for a, n in todo]
    L += ["", "## Flagged", ""] + ([f"- `{a}`: {b}" for a, b in flags] or ["- nothing"])
    L += ["", "## What the useful data covers, and what is missing", "",
          "- All public data is soap-and-water **washing at a sink**. None shows **alcohol hand rub**, the use case of the app.",
          "- **Wrists** (step 7) are labelled only in the Kaggle sample (50 clips).",
          "- Closest to a phone or webcam above the hands: **Kaggle** (top-down). PSKUS and Jurmala are ceiling CCTV; METC is a high side view.",
          "- The missing pieces come only from recordings made with the app's Teach panel, by several people."]
    out = ROOT / "reports" / "data_audit.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
