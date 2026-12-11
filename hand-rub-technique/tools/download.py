"""Download PSKUS, METC and Jurmala from Zenodo: resumes, checks size + md5, extracts. Safe to re-run.

    python tools/download.py [parallel streams, default 4]
"""
import hashlib, json, subprocess, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent / "data" / "raw"
RECORDS = {"metc": 5808789, "pskus": 4537209, "jurmala": 5808764}   # priority order
STREAMS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def job(args):
    name, f = args
    key, size, md5 = f["key"], f["size"], f["checksum"].split(":")[-1]
    z = ROOT / name / "zips" / key; ex = ROOT / name / "extracted"; ok = ex / f".ok_{z.stem}"
    ex.mkdir(parents=True, exist_ok=True)
    if ok.exists(): return key, "already"
    url = f"https://zenodo.org/api/records/{RECORDS[name]}/files/{key}/content"
    for attempt in range(200):
        have = z.stat().st_size if z.exists() else 0
        if have == size: break
        if have > size: z.unlink(); continue
        subprocess.run(["curl", "-sS", "-L", "--speed-limit", "2000", "--speed-time", "60", "-C", "-", "-o", str(z), url],
                       capture_output=True)
        now = z.stat().st_size if z.exists() else 0
        if now == have: time.sleep(min(60, 5 * (attempt + 1)))
    have = z.stat().st_size if z.exists() else 0
    if have != size: log("INCOMPLETE", name, key, have, size); return key, "incomplete"
    h = hashlib.md5()
    with open(z, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""): h.update(b)
    if h.hexdigest() != md5: log("BADMD5", name, key); z.rename(z.with_suffix(".bad")); return key, "badmd5"
    with zipfile.ZipFile(z) as zf: zf.extractall(ex)
    ok.touch(); log("OK", name, key); return key, "ok"
jobs = []
for name, rec in RECORDS.items():
    d = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{rec}"))
    jobs += [(name, f) for f in sorted(d["files"], key=lambda f: f["size"]) if f["key"].endswith(".zip")]
ORDER = ["Interface_number_3","Interface_number_2","Interface_number_1","DataSet1.","DataSet3.","DataSet4.","DataSet7.","DataSet5.","DataSet2.","DataSet10.","DataSet8.","DataSet6.","DataSet9.","DataSet11.","Location_2","Location_4","Location_1","Location_3"]
jobs.sort(key=lambda j: next(i for i, o in enumerate(ORDER) if j[1]["key"].startswith(o)))
log(len(jobs), "zips,", STREAMS, "streams")
with ThreadPoolExecutor(STREAMS) as p: res = list(p.map(job, jobs))
log("FINISHED", res)
