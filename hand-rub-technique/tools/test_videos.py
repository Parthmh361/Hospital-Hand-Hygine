"""Play the app's test videos through the running app (like a browser) and compare with the truth.

    python tools/test_videos.py [levels, default easy,medium] [--url http://localhost:8000]

Needs the app running. Writes reports/video_test_<model>.md.
"""
import asyncio, aiohttp, struct, json, cv2, collections, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
URL = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--url=")), "http://localhost:8000")
LEVELS = next((a for a in sys.argv[1:] if not a.startswith("--")), "easy,medium").split(",")
OUT = []
SAMPLES = json.load(open(ROOT / "app/static/samples/samples.json"))
NAMES = ["other", "palm to palm", "back of hands", "between fingers", "backs of fingers", "thumbs", "fingertips", "wrists"]

async def run(sm, level):
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(URL + "/ws") as w:
            h = await w.receive_json(); OUT.append(f"Model: {h['model']}") if not OUT else None
            await w.send_json(dict(cmd="camera", mode=sm.get("camera", "close")))
            await w.send_json(dict(cmd="settings", min_step_s=h["levels"][level], min_total_s=40, required=[1, 2, 3, 4, 5, 6], level=level)); await w.receive_json()
            cap = cv2.VideoCapture(str(ROOT / sm["file"].lstrip("/").replace("static", "app/static", 1))); fps = cap.get(cv2.CAP_PROP_FPS); i = 0; start = None; res = None
            while True:
                ok, f = cap.read()
                if not ok: break
                t = 100 + i / fps; i += 1
                if i % 2: continue                                    # the browser sends about 12 a second
                await w.send_bytes(struct.pack("<d", t) + cv2.imencode(".jpg", f)[1].tobytes())
                while True:
                    m = await w.receive_json()
                    if m["type"] == "result": res = m
                    if m["type"] == "state":
                        if m.get("start_t") is not None: start = m["start_t"] - 100
                        break
            await w.send_json(dict(cmd="finish"))
            while res is None:
                m = await w.receive_json()
                if m["type"] in ("result", "note"): res = m
            return res, start

def report(sm, r, start, level):
    truth = {}
    for s_, a, b in sm["truth"]: truth[s_] = truth.get(s_, 0) + b - a
    app = [[s_, a + (start or 0), b + (start or 0)] for s_, a, b in r.get("timeline", [])]
    def at(segs, t): return next((x[0] for x in segs if x[1] <= t < x[2]), 0)
    right = 0; lines = []
    for s_ in range(1, 8):
        really, got, counted = truth.get(s_, 0), r["per_step_seconds"][str(s_)], s_ in r["steps_covered"]
        ok = (really > 0) == counted; right += ok
        note = ""
        if really and not counted:
            c = collections.Counter(at(app, x[1] + k / 10) for x in sm["truth"] if x[0] == s_ for k in range(int((x[2] - x[1]) * 10)))
            note = "read as " + ", ".join(f"{NAMES[k]} {v/10:.1f}s" for k, v in c.most_common(2))
        if counted and not really:
            c = collections.Counter(at(sm["truth"], x[1] + k / 10) for x in app if x[0] == s_ for k in range(int((x[2] - x[1]) * 10)))
            note = "during " + ", ".join(f"{NAMES[k]} {v/10:.1f}s" for k, v in c.most_common(2))
        lines.append(f"   {'OK ' if ok else 'BAD'} {NAMES[s_]:17s} really {really:4.1f}s  app {got:4.1f}s  {note}")
    OUT.append(f"{sm['name']:13s} [{level}] expected: {sm['expected']}\n   app: {'PASSED' if r['passed'] else 'NOT COMPLETE'} - {r['message']} | rubbing counted {r['duration_s']}s of {sm['seconds']}s | steps judged right {right}/7")
    OUT.extend(lines)

async def main():
    for level in LEVELS:
        for sm in SAMPLES:
            r, start = await run(sm, level)
            if r["type"] != "result": print(sm["name"], level, "no result:", r); continue
            report(sm, r, start, level)
def run_all():
    asyncio.run(main())
    text = "\n".join(OUT)
    print(text)
    model = OUT[0].split(": ", 1)[1] if OUT else "unknown"
    (ROOT / "reports" / f"video_test_{model}.md").write_text("# Test videos through the app\n\n```\n" + text + "\n```\n")


if __name__ == "__main__":
    run_all()
