"""Record what the running app shows for the two hand-wash videos, for the showcase page.

    python tools/make_showcase_data.py [--url http://localhost:8000]

Plays app/static/samples/{best_wash,not_done_properly}.mp4 through the app exactly like a browser and saves, every
0.5 s of video, the app's live state (current step, seconds per step, steps done, faults, rub time) and the final
result to showcase/data/<name>.json. Copies the videos to showcase/videos/. Needs the app running.
"""
import asyncio
import json
import shutil
import struct
import sys
from pathlib import Path

import aiohttp
import cv2

ROOT = Path(__file__).resolve().parents[1]
URL = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--url=")), "http://localhost:8000")
OUT = ROOT / "showcase"


async def record(sample: dict) -> dict:
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(URL + "/ws") as w:
            hello = await w.receive_json()
            await w.send_json(dict(cmd="camera", mode="close"))
            await w.send_json(dict(cmd="settings", min_step_s=hello["levels"]["easy"], min_total_s=40,
                                   required=[1, 2, 3, 4, 5, 6], level="easy"))
            await w.receive_json()
            cap = cv2.VideoCapture(str(ROOT / "app/static/samples" / f"{sample['name']}.mp4"))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames, i, next_snap, result = [], 0, 0.0, None
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                t = i / fps
                i += 1
                if i % 2:
                    continue
                await w.send_bytes(struct.pack("<d", 100 + t) + cv2.imencode(".jpg", f)[1].tobytes())
                while True:
                    m = await w.receive_json()
                    if m["type"] == "result":
                        result = m
                    if m["type"] == "state":
                        break
                if t >= next_snap:
                    frames.append(dict(t=round(t, 2), phase=m["phase"], step=m["step"], seconds=m["seconds"],
                                       covered=m["covered"], duration=m["duration"],
                                       faults=[f["text"] for f in m["faults"]]))
                    next_snap += 0.5
            await w.send_json(dict(cmd="finish"))
            while result is None:
                m = await w.receive_json()
                if m["type"] == "result":
                    result = m
    keep = ("passed", "message", "duration_s", "per_step_seconds", "steps_covered", "steps_missed", "timeline", "faults")
    return dict(name=sample["name"], label=sample["label"], text=sample["text"], notes=sample["notes"],
                truth=sample["truth"], model=hello["model"], frames=frames,
                result={k: result[k] for k in keep})


async def main():
    samples = {x["name"]: x for x in json.loads((ROOT / "app/static/samples/samples.json").read_text())}
    for name in ("best_wash", "not_done_properly"):
        data = await record(samples[name])
        (OUT / "data" / f"{name}.json").write_text(json.dumps(data))
        shutil.copy(ROOT / "app/static/samples" / f"{name}.mp4", OUT / "videos" / f"{name}.mp4")
        print(name, "->", "PASSED" if data["result"]["passed"] else "NOT COMPLETE", data["result"]["message"],
              f"| {len(data['frames'])} snapshots | model {data['model']}")
    # the page also works when opened from disk, where fetch() is blocked: embed the data as a script
    blob = {n: json.loads((OUT / "data" / f"{n}.json").read_text()) for n in ("best_wash", "not_done_properly")}
    (OUT / "data" / "rubs.js").write_text("window.RUBS = " + json.dumps(blob) + ";\n")


if __name__ == "__main__":
    asyncio.run(main())
