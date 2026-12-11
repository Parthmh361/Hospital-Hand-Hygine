"""python app.py [source]    source: sim | video file | webcam number | stream URL (default: config.json)

Runs the camera or simulator, applies the rules, logs events, serves the dashboard and sends phone alerts.
"""
import json
import secrets
import sqlite3
import sys
import threading
import time
import urllib.request
from contextlib import asynccontextmanager

from paths import DATA, HERE  # first: sets cache folders

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from typing import Annotated, Literal

import sim
from engine import Engine

CONFIG, ZONES = HERE / "config.json", HERE / "zones.json"
if not CONFIG.exists():
    CONFIG.write_text(json.dumps({"source": "sim", "port": 8000, "rub_token": secrets.token_urlsafe(16),
                                  "ntfy_topic": "ward-" + secrets.token_urlsafe(12), "settings": {}}, indent=2))
config = json.loads(CONFIG.read_text())
source = sys.argv[1] if len(sys.argv) > 1 else str(config["source"])
SIM = source == "sim"

zones = sim.ZONES if SIM else json.loads(ZONES.read_text()) if ZONES.exists() else []
engine = Engine(zones, config["settings"])
lock = threading.Lock()         # guards engine, db and live
db = sqlite3.connect(DATA / ("events-sim.db" if SIM else "events.db"), check_same_thread=False)
db.execute("""CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, time TEXT, track INT, zone TEXT,
              moment INT, result TEXT, detail TEXT, info TEXT, review TEXT, note TEXT)""")
for column in ("info", "review", "note"):       # logs from before incident reports
    if column not in [c[1] for c in db.execute("PRAGMA table_info(events)")]:
        db.execute(f"ALTER TABLE events ADD COLUMN {column} TEXT")
TODAY = "time >= date('now', 'localtime')"
FLAG = "result IN ('missed', 'technique')"
live = {"people": [], "aspect": sim.ASPECT, "status": "starting", "fps": 0, "notify": "no alerts yet", "warnings": []}
frame = None                    # latest frame, memory only, used by zone setup
seen = None                     # (frame, people found in it), memory only, used by the camera picture


def record(events):
    """Save events and send at most one phone alert per batch. Call with the lock held."""
    for e in events:
        db.execute("INSERT INTO events (time, track, zone, moment, result, detail, info) VALUES (?,?,?,?,?,?,?)",
                   (time.strftime("%Y-%m-%d %H:%M:%S"), e["track"], e["zone"], e["moment"], e["result"], e["detail"],
                    json.dumps(e["info"])))
    db.commit()
    alerts = [f"{e['zone']}: " + (f"moment {e['moment']} missed. " if e["moment"] else "rub not complete. ") + e["detail"]
              for e in events if e["alert"]]
    if alerts and config["ntfy_topic"]:
        threading.Thread(target=notify, args=(("[SIM] " if SIM else "") + "; ".join(alerts),), daemon=True).start()


def notify(text):
    try:
        req = urllib.request.Request("https://ntfy.sh/" + config["ntfy_topic"], data=text.encode(),
                                     headers={"Title": "Hand hygiene missed"})
        urllib.request.urlopen(req, timeout=5).close()
        live["notify"] = "last alert sent " + time.strftime("%H:%M:%S")
    except OSError as e:
        live["notify"] = f"last alert FAILED {time.strftime('%H:%M:%S')}: {e}"


def step(t, people, rub=None):
    with lock:
        events = engine.update(t, people)
        if rub:
            events += engine.rub(**rub)[1]
        live["people"] = [{"id": p["id"], "kp": p["kp"], "items": p["items"], **engine.status(p["id"])}
                          for p in people]
        record(events)


def run_sim():
    began, offset = time.monotonic(), 0
    for n, (name, (script, _)) in enumerate(sim.SCENARIOS.items(), 1):
        live["status"] = f"simulator: {name} ({n} of {len(sim.SCENARIOS)})"
        for t, people, rub in sim.play(script, track=n, patient_id=900 + n):
            time.sleep(max(0, offset + t - (time.monotonic() - began)))
            step(offset + t, people, rub)
        offset += t
    live["status"] = "simulator finished"


def run_camera():
    global frame, seen
    from vision import Camera, Vision
    vision = Vision()           # before the camera: a video file starts playing when it is opened
    camera = Camera(source)
    last, next_check = None, 60
    while got := camera.read():
        t, frame = got
        live["aspect"] = engine.aspect = frame.shape[0] / frame.shape[1]
        people = vision.people(frame)
        step(t, people)
        seen = frame, live["people"]
        live["fps"] = round(.9 * live["fps"] + .1 / max(t - last, .001), 1) if last is not None else 0
        live["status"], last = "running", t
        if t > next_check:
            next_check = t + 3600
            threading.Thread(target=check_beds, args=(frame,), daemon=True).start()
    live["status"] = "video finished"


def check_beds(image):
    """Moved-bed check: compare saved beds with what the model sees now."""
    from vision import find_beds, overlap
    found, warnings = find_beds(image), []
    for z in engine.zones:
        if z["type"] == "bed":
            best = max((overlap(z["poly"], b) for b in found), default=None)
            if best is None:
                warnings.append(f"{z['name']}: could not be seen, position not checked")
            elif best < .6:
                warnings.append(f"{z['name']}: may have moved, please confirm its zone")
    live["warnings"] = warnings


def run():
    try:
        run_sim() if SIM else run_camera()
    except BaseException as e:
        live["status"] = f"STOPPED: {e}"
        raise


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=run, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
LOCAL = {"127.0.0.1", "localhost"}


@app.middleware("http")
async def local_only(request: Request, call_next):
    """Other devices may only send rub results. The Host check stops web pages reaching us by DNS tricks."""
    if request.url.path != "/rub" and not (request.client.host in LOCAL and request.url.hostname in LOCAL):
        return JSONResponse({"detail": "dashboard opens only on this laptop"}, 403)
    return await call_next(request)


class Rub(BaseModel):
    passed: bool
    seconds: float = Field(ge=0, le=600)
    missed_steps: list[Annotated[str, Field(max_length=40)]] = Field(default=[], max_length=10)
    station: str = Field(max_length=60)


class Zone(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    type: Literal["bed", "surroundings", "sanitiser", "fluid", "tray"]
    bed: str = Field(default="", max_length=60)
    poly: list[tuple[float, float]] = Field(min_length=3, max_length=40)


@app.post("/rub")
def post_rub(rub: Rub, x_token: str = Header("")):
    if not secrets.compare_digest(x_token.encode(), config["rub_token"].encode()):
        raise HTTPException(401, "wrong X-Token")
    stations = [z["name"] for z in engine.zones if z["type"] == "sanitiser"]
    if rub.station not in stations:
        raise HTTPException(422, f"unknown station, use one of {stations}")
    with lock:
        track, events = engine.rub(**rub.model_dump())
        record(events)
    return {"track_id": track}


@app.get("/state")
def state():
    with lock:
        log = rows(f"""SELECT id, time, track, zone, moment, result, detail FROM events WHERE {TODAY}
                       ORDER BY id DESC LIMIT 60""")
        flags = rows(f"""SELECT id, time, track, zone, moment, result, detail, info, review, note FROM events
                         WHERE {FLAG} AND {TODAY} ORDER BY id DESC LIMIT 100""")
        # a miss marked as a false alarm by a reviewer does not count
        counts = rows(f"""SELECT moment, zone, SUM(result = 'compliant') AS done, COUNT(*) AS total FROM events
                          WHERE moment IS NOT NULL AND result IN ('compliant', 'missed') AND {TODAY}
                          AND review IS NOT 'false_alarm' GROUP BY moment, zone""")
        for f in flags:
            f["info"] = json.loads(f["info"] or "{}")
        return {**live, "zones": engine.zones, "events": log, "flags": flags, "counts": counts,
                "limits": engine.s, "alerts_on": bool(config["ntfy_topic"]), "sim": SIM}


def rows(sql):
    cursor = db.execute(sql)
    names = [c[0] for c in cursor.description]
    return [dict(zip(names, r)) for r in cursor]


class Review(BaseModel):
    verdict: Literal["confirmed", "false_alarm"] | None
    note: str = Field(default="", max_length=500)


@app.post("/flags/{flag}/review")
def review(flag: int, r: Review):
    with lock:
        changed = db.execute(f"UPDATE events SET review = ?, note = ? WHERE id = ? AND {FLAG}", (r.verdict, r.note, flag)).rowcount
        db.commit()
    if not changed:
        raise HTTPException(404, "no such flag")
    return {"saved": True}


@app.put("/zones")
def put_zones(new: list[Zone]):
    if SIM:
        raise HTTPException(409, "the simulator uses fixed zones")
    names = [z.name for z in new]
    beds = {z.name for z in new if z.type == "bed"}
    if len(names) != len(set(names)):
        raise HTTPException(422, "zone names must be different")
    for z in new:
        if z.type == "bed":
            z.bed = z.name
        elif z.type in ("surroundings", "fluid", "tray") and z.bed not in beds:
            raise HTTPException(422, f"{z.name}: choose which bed it belongs to")
    data = [z.model_dump(mode="json") for z in new]
    with lock:
        engine.set_zones(data)
        ZONES.write_text(json.dumps(data, indent=1))
    live["warnings"] = []
    return {"saved": len(data)}


@app.get("/frame.jpg")
def still():
    if frame is None:
        raise HTTPException(404, "no camera picture")
    import cv2
    return Response(cv2.imencode(".jpg", frame)[1].tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/live.jpg")
def live_picture():
    """Camera picture with faces blurred. The people drawn on it travel in a header, so the two always match."""
    if seen is None:
        raise HTTPException(404, "no camera picture")
    import cv2
    from vision import blur_faces
    image, people = seen
    image = blur_faces(image, people)
    if image.shape[1] > 960:
        image = cv2.resize(image, (960, round(960 * image.shape[0] / image.shape[1])))
    short = [{**p, "kp": [[round(v, 3) for v in k] for k in p["kp"]]} for p in people]
    return Response(cv2.imencode(".jpg", image)[1].tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-People": json.dumps(short, separators=(",", ":"))})


@app.get("/beds")
def beds():
    if frame is None:
        raise HTTPException(404, "no camera picture")
    from vision import find_beds
    return find_beds(frame)


@app.get("/font.woff2")
def font():
    return FileResponse(HERE / "font.woff2")


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


if __name__ == "__main__":
    print(f"Dashboard: http://localhost:{config['port']}\nPhone alerts: subscribe to '{config['ntfy_topic']}' in the ntfy app")
    uvicorn.run(app, host="0.0.0.0", port=config["port"], log_level="warning")
