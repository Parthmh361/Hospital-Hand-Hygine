"""python demo_ward.py: all 5 moments on staged ward scenes, with live detection.

The scenes are auditor training clips from Hand Hygiene Australia (hha.org.au), (c) all rights reserved. They are
downloaded for local testing only: do not publish them or the demo video, and ask HHA before showing it in public.

Live: people, wrists, tracking, zone contact and every moment decision.
Scripted: the zones (drawn by hand for each camera view) and the rub messages, which stand in for the hand-rub module and
are sent when the film shows a rub. Close-ups from a second camera are cut out.
"""
import sqlite3
import sys
import urllib.request

from paths import DATA  # first: sets cache folders

import cv2

VIDEO, FPS = DATA / "demo_ward.mp4", 15
FILMS = DATA / "films" / "self"
URL = "https://hha.org.au/wp-content/uploads/2026/07/{}_SelfEducation.mp4"
X1, Y1, X2, Y2 = 528, 320, 1680, 968        # the picture inside the film's dark frame


def zone(name, kind, bed, *points):         # points measured on a 384-pixel-wide picture
    return {"name": name, "type": kind, "bed": bed, "poly": [[x / 384, y / 384] for x, y in points]}


NURSE_ROOM = [
    zone("Bed 1", "bed", "Bed 1", (215, 90), (270, 60), (350, 55), (380, 180), (200, 200), (215, 130)),
    zone("Bed 2", "bed", "Bed 2", (50, 92), (190, 92), (190, 112), (50, 112)),
    zone("Urine bag", "fluid", "Bed 1", (100, 132), (185, 132), (185, 175), (100, 175)),
    zone("Sanitiser", "sanitiser", "", (90, 58), (160, 58), (160, 90), (90, 90))]
DIALYSIS = [
    zone("Bed 1", "bed", "Bed 1", (225, 125), (330, 95), (350, 200), (150, 200), (165, 168), (220, 168)),
    zone("Access line", "tray", "Bed 1", (112, 100), (215, 100), (215, 165), (112, 165)),
    zone("Blood line", "fluid", "Bed 1", (114, 102), (213, 102), (213, 163), (114, 163)),
    zone("Sanitiser", "sanitiser", "", (25, 80), (98, 80), (98, 140), (25, 140))]
MEAL = [
    zone("Bed 1", "bed", "Bed 1", (262, 120), (285, 75), (370, 70), (380, 216), (235, 216), (245, 150)),
    zone("Bed 1 area", "surroundings", "Bed 1", (156, 60), (262, 60), (262, 150), (230, 214), (156, 214)),
    zone("Sanitiser", "sanitiser", "", (80, 100), (138, 100), (138, 165), (80, 165))]
CHART_FAR = [
    zone("Bed 2", "bed", "Bed 2", (135, 95), (240, 90), (245, 115), (140, 125)),
    zone("Bed 2 area", "surroundings", "Bed 2", (68, 98), (125, 98), (125, 135), (68, 135)),
    zone("Bed 1", "bed", "Bed 1", (250, 150), (340, 100), (383, 90), (383, 214), (270, 214))]
CHART_NEAR = [
    zone("Bed 1", "bed", "Bed 1", (255, 150), (300, 100), (370, 90), (383, 214), (240, 214)),
    zone("Bed 1 area", "surroundings", "Bed 1", (136, 95), (235, 95), (235, 214), (136, 214))]

# film: [(from, to, zones)] in film seconds, rub messages, what the film's auditors marked, special settings
SCENES = [
    ("030", [(1.3, 40.6, NURSE_ROOM)], [13.5, 39.0], "moment 4 done, moment 1 done, moment 3 done", {}),
    ("033", [(1.3, 23.7, DIALYSIS), (35.9, 46.6, DIALYSIS)], [7.0, 45.5], "moment 2 done, moment 3 done", {}),
    ("009", [(1.3, 12.5, MEAL), (19.6, 37.4, MEAL)], [12.0, 37.0], "moment 5 done", {}),
    # the film ends 5 s after the second miss, so the usual 30 s limit could never run out
    ("024", [(1.3, 17.7, CHART_FAR), (18.2, 44.4, CHART_NEAR)], [], "moment 5 missed twice (limit shortened to 4 s)",
     {"after_window": 4.0})]


def timeline():
    """[(start in the demo video, film, film start, zones, caption, settings, new scene?)], [rub times], length"""
    shots, rubs, t = [], [], 0.0
    for n, (film, parts, film_rubs, marked, settings) in enumerate(SCENES, 1):
        for i, (a, b, zones) in enumerate(parts):
            shots.append((t, film, a, zones, f"Scene {n} of {len(SCENES)}. The film's auditors marked: {marked}",
                          settings, i == 0))
            rubs += [t + r - a for r in film_rubs if a <= r <= b]
            t += b - a
    return shots, rubs, t


def build():
    FILMS.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (X2 - X1, Y2 - Y1))
    shots, _, length = timeline()
    ends = [s[0] for s in shots[1:]] + [length]
    written = 0
    for (start, film, a, *_), end in zip(shots, ends):
        path = FILMS / f"{film}.mp4"
        if not path.exists():
            req = urllib.request.Request(URL.format(film), headers={"User-Agent": "Mozilla/5.0"})
            path.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        video = cv2.VideoCapture(str(path))
        fps, i = video.get(cv2.CAP_PROP_FPS), 0
        while written / FPS < end and video.grab():
            if i / fps >= a + written / FPS - start:
                out.write(video.retrieve()[1][Y1:Y2, X1:X2])
                written += 1
            i += 1
    out.release()


class Director:
    """Changes zones at each camera cut and delivers the scripted rub messages."""

    def __init__(self, engine):
        self.engine, self.defaults = engine, dict(engine.s)
        self.shots, self.rubs, _ = timeline()
        self.caption = ""

    def before(self, t):
        while self.shots and t >= self.shots[0][0]:
            _, _, _, zones, self.caption, settings, new = self.shots.pop(0)
            if new:
                self.engine.tracks.clear()
            self.engine.zones = zones
            self.engine.s = {**self.defaults, **settings}

    def rub_due(self, t):
        if self.rubs and t >= self.rubs[0]:
            self.rubs.pop(0)
            return {"passed": True, "seconds": 20, "missed_steps": [], "station": "Sanitiser"}


if __name__ == "__main__":
    if not VIDEO.exists():
        print("Preparing the demo video...")
        build()
    sys.argv[1:] = [str(VIDEO)]
    import app
    import uvicorn

    table = app.db.execute("SELECT sql FROM sqlite_master WHERE name = 'events'").fetchone()[0]
    app.db = sqlite3.connect(":memory:", check_same_thread=False)
    app.db.execute(table)
    app.config["ntfy_topic"] = ""
    app.check_beds = lambda image: None
    director, step = Director(app.engine), app.step

    def directed(t, people):
        with app.lock:
            director.before(t)
        app.live["warnings"] = [director.caption]
        step(t, people, director.rub_due(t))

    app.step = directed
    print(f"Open http://localhost:{app.config['port']}/?video")
    uvicorn.run(app.app, host="127.0.0.1", port=app.config["port"], log_level="warning")
