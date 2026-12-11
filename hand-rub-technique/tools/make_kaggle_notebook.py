"""Build notebooks/kaggle_bigger_model.ipynb from the project's own code (so the notebook never drifts from it).

    python tools/make_kaggle_notebook.py

The notebook runs on a free Kaggle GPU: downloads PSKUS, METC and the Kaggle sink sample, computes features
with DINOv2 base (the bigger image model), compares two settings on validation, trains the final 3-network
model with the better one, tests and calibrates it, and leaves two files to download: the model and the features.
"""
import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "kaggle_bigger_model.ipynb"


def md(text: str) -> dict:
    return dict(cell_type="markdown", metadata={}, source=text.strip("\n"))


def code(text: str, exact: bool = False) -> dict:
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text if exact else text.strip("\n"))


INTRO = """
# Hand hygiene steps: train with a bigger image model (DINOv2 base)

What this notebook does, by itself, top to bottom:
1. Downloads the public hand-washing datasets: PSKUS hospital and METC lab (Zenodo, checksums verified) and the Kaggle sink sample (GitHub). About 21 GB.
2. Turns every video into features with **DINOv2 base** (`vit_base_patch14_reg4_dinov2`), the bigger version of the image model the app uses now. Both GPUs are used when the accelerator is "GPU T4 x2".
3. Compares two settings on the validation videos, trains the final 3-network model with the better one, scores it once on the test videos (people and hospital departments it never saw) and calibrates it.
4. Leaves two files in the output: `models_vitb.tar` (the model and its reports) and `features_vitb.tar` (the features, for later experiments).

**Before running:** Settings (right panel) → Accelerator **GPU T4 x2** (or P100), Internet **On** (needs a phone-verified Kaggle account).
**Run it in the background:** "Save Version" → "Save & Run All (Commit)". The browser can be closed; the version finishes on its own (limit 12 hours).

Expected time on GPU T4 x2: setup and downloads 20-35 min, features 70-90 min, comparing settings 20-25 min, final model, test and calibration 35-45 min: **about 2.5-3.5 hours**. On one P100 or one T4: about 4-5 hours.

Data licences: PSKUS CC BY-SA 4.0, METC CC BY 4.0, Kaggle Hand Wash sample CC BY-SA 4.0.
"""

SETUP = """
import os, sys, shutil, subprocess, time, json
import torch
T0 = time.time()
BACKBONE = "vit_base_patch14_reg4_dinov2.lvd142m"     # the bigger image model being tested
SOURCES = "pskus,metc,kaggle"
# the largest writable disk for data; only the final outputs go to /kaggle/working (20 GB limit)
cands = [d for d in ("/kaggle/temp", "/kaggle/tmp", "/tmp", "/kaggle/working") if os.path.isdir(d) and os.access(d, os.W_OK)]
BIG = max(cands, key=lambda d: shutil.disk_usage(d).free)
WORK = os.path.join(BIG, "hh")
for d in ("handwash", "tools", "data/raw/pskus", "reports", "runs"):
    os.makedirs(os.path.join(WORK, d), exist_ok=True)
os.chdir(WORK)
GPUS = torch.cuda.device_count()
print("work folder", WORK, "free GB", round(shutil.disk_usage(BIG).free / 1e9), "| GPUs", GPUS,
      [torch.cuda.get_device_name(i) for i in range(GPUS)], "| CPUs", os.cpu_count())
assert GPUS > 0, "No GPU: Settings -> Accelerator -> GPU T4 x2"
def elapsed(): return f"{(time.time() - T0) / 60:.0f} min"
"""

INSTALL = """
!pip install -q "timm>=1.0.15" scikit-learn
import timm, sklearn; print("timm", timm.__version__)
"""

DOWNLOAD = """
# Zenodo: METC and PSKUS. Each zip is resumed if the connection drops, checked against Zenodo's md5,
# unpacked, and deleted to save disk. The Kaggle sink sample comes from the PSKUS authors' GitHub.
import hashlib, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
RAW = os.path.join(WORK, "data/raw")
RECORDS = {"metc": 5808789, "pskus": 4537209}
def fetch(job):
    name, f = job
    key, size, md5 = f["key"], f["size"], f["checksum"].split(":")[-1]
    ex = os.path.join(RAW, name, "extracted"); os.makedirs(ex, exist_ok=True)
    ok = os.path.join(ex, ".ok_" + key)
    if os.path.exists(ok): return key, "already"
    z = os.path.join(RAW, name, key)
    url = f"https://zenodo.org/api/records/{RECORDS[name]}/files/{key}/content"
    for attempt in range(100):
        have = os.path.getsize(z) if os.path.exists(z) else 0
        if have == size: break
        subprocess.run(["curl", "-sS", "-L", "--speed-limit", "20000", "--speed-time", "60", "-C", "-", "-o", z, url])
        if (os.path.getsize(z) if os.path.exists(z) else 0) == have: time.sleep(min(60, 5 * (attempt + 1)))
    h = hashlib.md5()
    with open(z, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""): h.update(b)
    if h.hexdigest() != md5: os.remove(z); return key, "BAD CHECKSUM"
    with zipfile.ZipFile(z) as zf: zf.extractall(ex)
    os.remove(z); open(ok, "w").close()
    return key, f"ok {elapsed()}"
jobs = []
for name, rec in RECORDS.items():
    d = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{rec}"))
    jobs += [(name, f) for f in d["files"] if f["key"].endswith(".zip")]
with ThreadPoolExecutor(4) as pool:
    for key, status in pool.map(fetch, jobs):
        print(key, status)
k = os.path.join(RAW, "kaggle6"); os.makedirs(os.path.join(k, "extracted"), exist_ok=True)
subprocess.run(["curl", "-sSL", "-o", f"{k}/kaggle-dataset-6classes.tar",
                "https://github.com/atiselsts/data/raw/master/kaggle-dataset-6classes.tar"], check=True)
subprocess.run(["tar", "xf", f"{k}/kaggle-dataset-6classes.tar", "-C", f"{k}/extracted"], check=True)
os.remove(f"{k}/kaggle-dataset-6classes.tar")
print("downloads done", elapsed(), "| free GB", round(shutil.disk_usage(BIG).free / 1e9))
"""

FEATURES = """
# One process per GPU, each on half of the videos. Resumable: re-running skips finished videos.
env = dict(os.environ, HANDWASH_BACKBONE=BACKBONE, PYTHONUNBUFFERED="1")
n = max(1, GPUS)
procs = [subprocess.Popen([sys.executable, "-m", "handwash.extract", "--sources", SOURCES, "--views", "2", "--shard", f"{i}/{n}"],
                          env={**env, "CUDA_VISIBLE_DEVICES": str(i)}, stdout=open(f"extract_{i}.log", "w"), stderr=subprocess.STDOUT)
         for i in range(n)]
while any(p.poll() is None for p in procs):
    time.sleep(120)
    last = [([l for l in open(f"extract_{i}.log").read().splitlines() if "/" in l and "img/s" in l] or ["starting"])[-1] for i in range(n)]
    print(elapsed(), "|", " | ".join(last))
for i in range(n):
    print(open(f"extract_{i}.log").read().splitlines()[-1])
assert all(p.returncode == 0 for p in procs), "feature extraction failed, see extract_*.log"
"""

COMPARE = """
# Two settings, same data and seed, scored on the validation videos only.
r = subprocess.run([sys.executable, "-u", "-m", "handwash.experiment", f"--sources={SOURCES}", "base", "context"],
                   env=dict(os.environ, HANDWASH_BACKBONE=BACKBONE), capture_output=True, text=True)
rows = [json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith("RESULT ")]
for x in rows: print(x["setting"], {k: round(v, 3) for k, v in x["val"].items()}, "mean", x["mean"])
assert rows, r.stdout[-3000:] + r.stderr[-3000:]
BEST = max(rows, key=lambda x: x["mean"])["setting"]
print("best setting:", BEST, "|", elapsed())
"""

FINAL = """
# Final model: 3 networks with the best setting; scored once on the test videos; then calibrated.
env = dict(os.environ, HANDWASH_BACKBONE=BACKBONE)
r = subprocess.run([sys.executable, "-u", "-m", "handwash.train_final", "--setting", BEST, "--sources", SOURCES],
                   env=env, capture_output=True, text=True)
print("\\n".join(l for l in r.stdout.splitlines() if not l.strip().startswith(("300", "600", "900")) and "loss" not in l)[-6000:])
assert r.returncode == 0, r.stderr[-3000:]
r = subprocess.run([sys.executable, "-m", "handwash.calibrate", "--name", "final", "--sources", SOURCES],
                   env=env, capture_output=True, text=True)
print(r.stdout[-2500:]); print("final model done", elapsed())
"""

PACK = """
# Two files to download from the notebook's Output: the model (small) and the features (several GB).
import glob, tarfile
os.chdir(WORK)
with tarfile.open("/kaggle/working/models_vitb.tar", "w") as t:
    for d in glob.glob("runs/final_*"):
        for f in ("model.pt", "card.json", "rules.json", "calibration.json", "report.md", "replay.npz"):
            if os.path.exists(f"{d}/{f}"): t.add(f"{d}/{f}")
    for f in glob.glob("reports/*"): t.add(f)
feat = "data/features_" + BACKBONE.split(".")[0]
with tarfile.open("/kaggle/working/features_vitb.tar", "w") as t:
    t.add(feat)
for f in glob.glob("/kaggle/working/*.tar"): print(f, round(os.path.getsize(f) / 1e9, 2), "GB")
print("all done", elapsed())
"""

BACK = """
## Bringing the results to the Mac

1. Open this notebook version → **Output** → download `models_vitb.tar` (and `features_vitb.tar` for later experiments).
2. In the project folder: `tar xf ~/Downloads/models_vitb.tar` (and `tar xf ~/Downloads/features_vitb.tar`).
3. `python -m tools.models list` shows it next to the other models with its scores. It is compared with the current
   image model trained on the same three datasets (`python -m handwash.experiment --sources=pskus,metc,kaggle base context`).
4. If it is better: `python -m tools.models use <name>` and reload the app page. The app loads DINOv2 base by itself.
"""


def main() -> None:
    cells = [md(INTRO), code(SETUP), code(INSTALL), md("## The project's code (written from the repository)")]
    for f in sorted((ROOT / "handwash").glob("*.py")):
        cells.append(code(f"%%writefile handwash/{f.name}\n" + f.read_text(), exact=True))     # byte-exact copy
    csv = base64.b64encode(gzip.compress((ROOT / "data/raw/pskus/statistics-with-locations.csv").read_bytes())).decode()
    cells.append(code("# which hospital department each PSKUS video comes from (decides train / validation / test)\n"
                      f"import base64, gzip\nCSV = '{csv}'\n"
                      "open('data/raw/pskus/statistics-with-locations.csv', 'wb').write(gzip.decompress(base64.b64decode(CSV)))\n"
                      "print('split file written')"))
    cells += [md("## 1. Download the datasets"), code(DOWNLOAD),
              md("## 2. Features with DINOv2 base"), code(FEATURES),
              md("## 3. Compare settings on validation"), code(COMPARE),
              md("## 4. Final model, test, calibration"), code(FINAL),
              md("## 5. Files to download"), code(PACK), md(BACK)]
    nb = dict(cells=cells, nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                            language_info=dict(name="python"),
                            kaggle=dict(accelerator="nvidiaTeslaT4", isInternetEnabled=True, isGpuEnabled=True)))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1))
    print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB,", len(cells), "cells")


if __name__ == "__main__":
    main()
