"""Local web app: the browser sends camera frames, this server grades them live.

    python -m app.server            then open http://localhost:8000
    python -m app.server --lan      phones and laptops on the same Wi-Fi too (prints the link)

Runs only on this computer. Frames are graded in memory and never written to disk.
"""
from __future__ import annotations

import argparse
import re
import asyncio
import hmac
import json
import secrets
import socket as socket_lib
import ssl
import subprocess
import struct
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from aiohttp import WSMsgType, web

from handwash import personal
from handwash.extract import FPS, Backbone
from handwash.grader import DEFAULT_LEVEL, LEVELS, Grader, Hands, result_dict
from handwash.labels import CLASSES, STEPS
from handwash.scoring import Rules
from handwash.sources import ROOT
from handwash.train import RUNS, built_on, model_backbone, model_name

STATIC = Path(__file__).parent / "static"
BASE_MODEL = RUNS / "final" / "model.pt"
PERSONAL_MODEL = RUNS / "personal" / "model.pt"
RESULTS = ROOT / "data" / "results.jsonl"
CERTS = ROOT / "data" / "certs"
PERSON_RE = re.compile(r"[A-Za-z0-9_-]{1,20}")
TEACH_VIEWS = 4                 # the unchanged crop plus three altered copies
MAX_CATCH_UP = 5                # frames repeated after a stall, so seconds stay true to the clock


class Engine:
    """Everything that touches the GPU, on one worker thread."""

    def __init__(self, base: Path):
        self.base, self.pool = base, ThreadPoolExecutor(1)
        self.backbone = Backbone(name=model_backbone(base))      # the image model the trained model was built on
        self.backbone(np.zeros((1, 224, 224, 3), np.uint8))
        self.rules = load_rules(base)

    async def run(self, fn, *a):
        return await asyncio.get_running_loop().run_in_executor(self.pool, fn, *a)


def load_rules(base: Path) -> Rules:
    f = base.parent / "rules.json"
    return Rules(**json.loads(f.read_text())) if f.exists() else Rules()


class Session:
    """One open browser page."""

    def __init__(self, engine: Engine):
        self.e = engine
        # read the model and its tuned rules on every new page, so a newly trained model is used after a reload
        self.g = Grader(self.model_path(), replace(load_rules(engine.base), min_step_s=LEVELS[DEFAULT_LEVEL]["min_step"]),
                        embed=engine.backbone, hands=Hands(), chunk=3)
        self.level = DEFAULT_LEVEL
        self.next_t: float | None = None
        self.teach: dict | None = None
        self.person = "me"                   # a code such as p01, never a real name
        self.start_t: float | None = None    # client time of the frame where the current rub started
        self.ms = 0.0

    def personal_ok(self) -> bool:
        """A personal model is used only if it was taught from the base model in use now."""
        return PERSONAL_MODEL.exists() and built_on(PERSONAL_MODEL) == model_name(self.e.base)

    def model_path(self) -> Path:
        return PERSONAL_MODEL if self.personal_ok() else self.e.base

    def info(self) -> dict:
        r = self.g.rules
        card = self.e.base.parent / "card.json"
        test = json.loads(card.read_text()).get("test", {}) if card.exists() else {}
        stale = PERSONAL_MODEL.exists() and not self.personal_ok()
        return dict(type="hello", model=self.g.version, test=test, personal=self.personal_ok(), stale=stale, classes=list(CLASSES), steps=list(STEPS),
                    min_step_s=r.min_step_s, min_total_s=r.min_total_s, required=list(r.required_steps), level=self.level,
                    levels={k: v["min_step"] for k, v in LEVELS.items()},
                    person=self.person, taught=sorted(str(f.stem) for f in (personal.STORE / self.person).glob("*.npz")),
                    people=personal.people())

    def frame(self, t: float, jpeg: bytes) -> list[dict]:
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return [dict(type="error", text="Could not read a camera frame.")]
        start, rgb, out = time.perf_counter(), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), []
        if self.next_t is None or t - self.next_t > 1.0:
            self.next_t = t
        for _ in range(MAX_CATCH_UP):
            if t < self.next_t - 0.02:
                break
            ft = self.next_t
            self.next_t += 1 / FPS
            if self.teach:
                self.teach_frame(rgb)
            else:
                was_on = self.g.on
                res = self.g.push(rgb)
                if not was_on and self.g.on:              # rub started: it includes the 5 frames that started it
                    self.start_t = ft - 4 / FPS
                if res:
                    out.append(self.result(res))
        self.ms += 0.1 * ((time.perf_counter() - start) * 1000 - self.ms)
        out.append(dict(type="state", teach=len(self.teach["crops"][0]) if self.teach else None, ms=round(self.ms),
                        start_t=self.start_t, **self.g.state()))
        return out

    def result(self, res) -> dict:
        d = {**result_dict(res, self.g.rules), "start_t": self.start_t}
        RESULTS.parent.mkdir(exist_ok=True)
        with open(RESULTS, "a") as f:
            f.write(json.dumps(d) + "\n")
        return dict(type="result", **d)

    # --- teaching -------------------------------------------------------------------------------
    def teach_frame(self, rgb):
        self.g.place(rgb)
        for v, rng in enumerate(self.teach["seeds"]):
            self.teach["crops"][v].append(self.g.crops(1, None if rng is None else np.random.default_rng(rng))[0])

    def command(self, m: dict) -> list[dict]:
        c = m.get("cmd")
        if c == "reset":
            self.g.reset()
        elif c == "finish":
            res = self.g.finish()
            return [self.result(res)] if res else [dict(type="note", text="Nothing to grade yet. Rub for at least 3 seconds.")]
        elif c == "settings":
            step, total = float(m["min_step_s"]), float(m["min_total_s"])
            need = tuple(s for s in STEPS if s in m["required"])
            if not (0.3 <= step <= 10 and 3 <= total <= 120 and need):
                return [dict(type="error", text="Those settings are out of range.")]
            self.g.rules = replace(self.g.rules, min_step_s=step, min_total_s=total, required_steps=need)
            level = m.get("level", self.level)
            if level not in LEVELS:
                return [dict(type="error", text="Unknown strictness level.")]
            self.level = level
            self.g.set_level(level)
            return [self.info()]
        elif c == "camera":
            mode = m.get("mode", "close")
            if mode not in ("close", "ceiling"):
                return [dict(type="error", text="Unknown camera mode.")]
            self.g.set_camera(mode)
            return []
        elif c == "person":
            code = str(m.get("person", "")).strip()
            if not PERSON_RE.fullmatch(code):
                return [dict(type="error", text="Use a short code of letters and digits, such as p01. Not a real name.")]
            self.person = code
            return [self.info()]
        elif c == "teach_begin":
            step, rnd = int(m["step"]), int(m["round"])
            if step not in range(len(CLASSES)) or rnd not in (1, 2):
                return [dict(type="error", text="Unknown step.")]
            self.g.reset()
            seed = int(time.time())
            self.teach = dict(step=step, round=rnd, seeds=[None] + [seed + i for i in range(1, TEACH_VIEWS)], crops=[[] for _ in range(TEACH_VIEWS)])
        elif c == "teach_end" and self.teach:
            t, self.teach = self.teach, None
            n = len(t["crops"][0])
            if n < 20:
                return [dict(type="error", text="That recording was too short. Try the step again.")]
            from handwash.flow import crop_flow
            mv = crop_flow(np.stack(t["crops"][0]))[0]
            mv[0] = mv[1]
            personal.save_clip(self.person, t["round"], t["step"], np.stack([self.e.backbone(np.stack(v)) for v in t["crops"]]),
                               backbone=self.e.backbone.name, flow=mv)
            return [dict(type="taught", step=t["step"], round=t["round"], frames=n)]
        elif c == "teach_cancel":
            self.teach = None
        elif c == "teach_forget":
            for f in (personal.STORE / self.person).glob("*.npz"):
                f.unlink()
            PERSONAL_MODEL.unlink(missing_ok=True)
            self.g.use_model(self.model_path())
            return [self.info()]
        return []

    def train(self, progress) -> dict:
        """Everyone's recordings: Teach recordings teach, Check recordings check; the saved model then learns
        from both. The more people have recorded, the better it works for hands it has not seen."""
        bb, extra = self.e.backbone.name, self.g.extra
        if extra == "skeleton":
            return dict(type="error", text="This model uses hand skeletons, which teaching does not record yet.")
        first, second = personal.load_clips(None, 1, bb, extra), personal.load_clips(None, 2, bb, extra)
        if len({s for s, _ in first}) < 2:
            return dict(type="error", text="Record at least two movements first.")
        rep = dict(type="trained", before=None, after=None)
        net, device = personal.load_model(self.e.base)
        if second:
            rep["before"] = personal.clip_accuracy(net, device, second)
            trial = RUNS / "personal" / "trial.pt"
            net, device = personal.fine_tune(self.e.base, first, trial, progress=lambda p: progress(p / 2))
            rep["after"] = personal.clip_accuracy(net, device, second)
            trial.unlink()
        personal.fine_tune(self.e.base, first + second, PERSONAL_MODEL, progress=lambda p: progress(0.5 + p / 2 if second else p))
        self.g.use_model(PERSONAL_MODEL)
        return rep


def allowed(req: web.Request) -> bool:
    """On the Wi-Fi, every request that reaches data or the camera grader must carry the access key."""
    key = req.app.get("key")
    return not key or hmac.compare_digest(req.query.get("key", ""), key)


async def socket(req: web.Request) -> web.WebSocketResponse:
    origin = req.headers.get("Origin")
    if origin and origin.split("://", 1)[-1] != req.host:       # another website must not talk to this server
        raise web.HTTPForbidden()
    if not allowed(req):
        raise web.HTTPForbidden(text="Wrong or missing access key.")
    ws = web.WebSocketResponse(max_msg_size=4 * 2 ** 20, heartbeat=20)
    await ws.prepare(req)
    e: Engine = req.app["engine"]
    loop = asyncio.get_running_loop()
    s = await e.run(Session, e)
    await ws.send_json(s.info())
    async for msg in ws:
        try:
            if msg.type == WSMsgType.BINARY:
                out = await e.run(s.frame, struct.unpack("<d", msg.data[:8])[0], msg.data[8:])
            elif msg.type == WSMsgType.TEXT:
                m = json.loads(msg.data)
                if m.get("cmd") == "teach_train":
                    def progress(p):
                        asyncio.run_coroutine_threadsafe(ws.send_json(dict(type="progress", value=round(p, 2))), loop)
                    out = [await e.run(s.train, progress)]
                    if out[0]["type"] == "trained":
                        out.append(s.info())
                else:
                    out = await e.run(s.command, m)
            else:
                continue
        except Exception as err:            # keep the page alive, and say what happened
            traceback.print_exc()
            out = [dict(type="error", text=f"Something went wrong: {err}")]
        for o in out:
            await ws.send_json(o)
    return ws


async def recent_results(req: web.Request) -> web.Response:
    if not allowed(req):
        raise web.HTTPForbidden()
    lines = RESULTS.read_text().splitlines()[-50:] if RESULTS.exists() else []
    return web.json_response([json.loads(x) for x in lines if x.strip()])


def make_app(base: Path, key: str | None = None) -> web.Application:
    app = web.Application()
    app["key"] = key
    app["engine"] = Engine(base)
    app.router.add_get("/ws", socket)
    app.router.add_get("/api/results", recent_results)
    app.router.add_get("/", lambda r: web.FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"}))
    app.router.add_static("/static", STATIC)
    return app


def wifi_address() -> str:
    """This computer's address on the local network (no traffic is sent)."""
    with socket_lib.socket(socket_lib.AF_INET, socket_lib.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]


def certificate(ip: str) -> ssl.SSLContext:
    """A self-signed certificate for this address. Phones only allow the camera on https pages."""
    CERTS.mkdir(parents=True, exist_ok=True)
    crt, key = CERTS / f"{ip}.crt", CERTS / f"{ip}.key"
    if not crt.exists():
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825", "-subj", "/CN=Hand rub check",
                        "-addext", f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost",
                        "-keyout", str(key), "-out", str(crt)], check=True, capture_output=True)
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(crt, key)
    return ctx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", type=Path, default=BASE_MODEL)
    ap.add_argument("--key", help="access key for --lan (default: a new random one)")
    ap.add_argument("--lan", action="store_true", help="also serve phones and laptops on the same Wi-Fi (https, with an access key)")
    a = ap.parse_args()
    if not a.model.exists():
        raise SystemExit(f"No trained model at {a.model}. Train one first: python -m handwash.train_final")
    print("Loading the model...", flush=True)
    if not a.lan:
        app = make_app(a.model)
        print(f"Open http://localhost:{a.port} in Chrome. Press Ctrl+C here to stop.", flush=True)
        web.run_app(app, host="127.0.0.1", port=a.port, print=None)
        return
    ip, key = wifi_address(), a.key or secrets.token_urlsafe(6)
    ctx = certificate(ip)
    app = make_app(a.model, key)
    print(f"On this computer:      https://localhost:{a.port}/?key={key}", flush=True)
    print(f"On the same Wi-Fi:     https://{ip}:{a.port}/?key={key}", flush=True)
    print("The browser will warn that the certificate is not trusted (it was made on this computer):", flush=True)
    print("choose Advanced / Show details, then Proceed / Visit this website. Share the link only with", flush=True)
    print("people who should use it. Press Ctrl+C here to stop.", flush=True)
    web.run_app(app, host="0.0.0.0", port=a.port, ssl_context=ctx, print=None)


if __name__ == "__main__":
    main()
