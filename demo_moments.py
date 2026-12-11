"""python demo_moments.py: five short videos, each showing the system recognise one of the 5 moments, and a page that plays them.

Nothing shown is placed or timed by hand. The recogniser runs on the 12 practice scenes; this script only chooses which of
its correct reports to show, and the page says how often it is wrong. Run it again whenever the recogniser has changed.
The films are (c) Hand Hygiene Australia, for local testing only: never publish anything in data/demo.
"""
import os
import shutil
from bisect import bisect_right
from functools import lru_cache

from paths import CACHE, DATA, HERE  # first: sets cache folders

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from activity import evaluate as ev
from demo_ward import FILMS, X1, X2, Y1, Y2
from engine import Engine, inside
from recognise import Memory, Steady
from vision import blur_faces

film, OUT = ev.film, DATA / "demo"
MAIN = "full"
METHODS = {"full": "the full system", "people remembered": "a simpler version of the system, not the full one",
           "old system": "the first version of the system, not the full one"}
NAMES = {1: ("Before touching\na patient", "A hand starts touching\nthe patient."),
         2: ("Before a clean\nprocedure", "A hand starts work at\na line or wound."),
         3: ("After body\nfluid risk", "The hand leaves the urine\nbag, drain or procedure site."),
         4: ("After touching\na patient", "Staff leave after touching\nthe patient."),
         5: ("After touching\nsurroundings", "Staff leave after touching only\nthe table, rail or chart.")}
# (scene, about which second): activities that are easy to see, best first. Only these are shown, because I checked
# by eye that faces in them are blurred: the first of each closely, the others once a second, so look again if one is used.
# In 008 from 23 s, 022, 024 from 30 s and 031 from 38 s a face stays visible.
SHOW = {1: [("030", 15), ("019", 25), ("031", 15.5), ("034", 96), ("012", 22.5)],
        2: [("033", 21.5), ("019", 36), ("004", 19)],
        3: [("030", 32), ("004", 47.5), ("019", 48)],
        4: [("034", 105), ("030", 5), ("034", 21.5), ("019", 65)],
        5: [("008", 10), ("024", 11), ("009", 28.5), ("009", 8), ("019", 27.5)]}
BEFORE, AFTER, LEAST = 7, 7, 2      # s of film around the activity: wanted, wanted, and the least that is worth showing
SHORTEST, PANEL = 11, 6             # s: the last picture is held until the video and the panel have lasted this long


# ---- which examples, and when ----

@lru_cache(None)
def watch(scene, method):
    """The recogniser's own run on one scene: what it saw in each picture, and (report, event) for each activity it reported."""
    rows, times = [], {r["t"]: r["film"] for r in film.settle_all(scene)}

    class Watched(Engine):
        def update(self, t, people):
            events = super().update(t, people)
            rows.append({"film": times[t], "t": t, "zones": self.zones, "events": events, "staff": {
                p["id"]: {"kp": np.array(p["kp"]), "doing": p.get("doing"), "touch": touched(p, self.zones)}
                for p in people if self.tracks[p["id"]].staff}})
            return events

    ev.Engine = Watched
    found = ev.recognise(scene, method)
    ev.Engine = Engine
    return rows, list(zip(found, [e for r in rows for e in r["events"] if e["result"] == "activity"], strict=True))


def touched(p, zones):
    """{zone: hand} as the engine takes it: what the recogniser says or, in the older methods, any wrist inside a zone."""
    if "touch" in p:
        return p["touch"]
    return {z["name"]: p["kp"][i][:2] for z in zones for i in (9, 10)
            if p["kp"][i][2] >= .5 and inside(p["kp"][i][:2], z["poly"])}


def clip(at, rows, wrong):
    """(first, last) film second to show: one camera, no wrong report. None if too little is left around the activity."""
    cuts = [(a["film"], b["film"]) for a, b in zip(rows, rows[1:]) if b["film"] - a["film"] > .5 or a["zones"] is not b["zones"]]
    starts = [rows[0]["film"], *(b for _, b in cuts), *(w + .2 for w in wrong)]
    ends = [rows[-1]["film"], *(a for a, _ in cuts), *(w - .2 for w in wrong)]
    first = max([at - BEFORE, *(s for s in starts if s <= at)])
    last = min([max(at + AFTER, first + SHORTEST), *(e for e in ends if e >= at)])
    return (first, last) if at - first >= LEAST and last - at >= LEAST else None


def pick(moment):
    """The best correct example, by the main method if it has one."""
    for method in METHODS:
        options = []
        for scene in {scene for scene, _ in SHOW[moment]}:
            rows, said = watch(scene, method)
            true, found = ev.truth(scene), [f for f, _ in said]
            wrong = ev.score(found, true)[1]
            for f, event in said:
                place = [k for k, (s, t) in enumerate(SHOW[moment]) if s == scene and abs(t - f[1]) <= 3]
                span = clip(f[1], rows, [t for _, t, _ in wrong])
                if f[0] == moment and place and span and f not in wrong and ev.score([f], true)[0]:
                    others = [g for g in found if g is not f and span[0] <= g[1] <= span[1]]
                    before = [r for r in rows if r["film"] <= f[1] and event["track"] in r["staff"]][-1]
                    odd = moment == 4 and hands_now(before["staff"][event["track"]], before["zones"], None)[0] != "On the patient"
                    options.append(((odd, place[0]), {"odd": odd, "scene": scene, "method": method, "at": f[1], "zone": f[2], "span": span,
                                               "rows": rows, "event": event, "others": others}))
        if options:
            return min(options, key=lambda o: o[0])[1]


def check():
    """The rules that choose and time an example, on made-up numbers."""
    one, two = [], []
    rows = [{"film": i / 10, "zones": one if i < 300 else two} for i in range(601)]
    assert clip(15, rows, []) == (8, 22)                    # enough room on both sides
    assert clip(33, rows, []) == (30, 41)                   # starts at the camera cut, so it runs on for longer
    assert clip(27, rows, [22]) == (22.2, 29.9)             # leaves out a wrong report, stops at the cut
    assert clip(29, rows, []) is None and clip(31, rows, []) is None
    true = [(1, 7, 13)]
    assert ev.score([(1, 10, "")], true)[0] and not ev.score([(4, 10, "")], true)[0] and not ev.score([(1, 20, "")], true)[0]


# ---- drawing ----

W, H, PW, PH, BAND = 1280, 720, 960, 540, 116         # the video, the ward picture inside it, the band under the picture
INK, MUTED, GROUND, PANEL_BACK, ACCENT, SOFT = "#12232e", "#4c5f6b", "#e6ecef", "#fbfcfc", "#0a5a86", "#b9c8d0"
BLUE, AMBER, WHITE, DARK = "#7cc9ff", "#ffc04d", "#ffffff", "#0c171e"          # colours and bones as on the dashboard
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
CREDIT = "Training film (c) Hand Hygiene Australia. Local testing only, not for publication."


def bgr(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (5, 3, 1))


@lru_cache(None)
def font(size, weight):
    f = ImageFont.truetype(str(HERE / "font.woff2"), size)
    f.set_variation_by_axes([weight])
    return f


@lru_cache(None)
def arrow(number, height, back, fore, up=False):
    """The numbered marker of the WHO poster, as on the dashboard. Pointing up it marks a place in the picture."""
    k, h, w = 4, height * 4, int(height * 4 * (.78 if up else 1.3))       # drawn 4 times too large, then shrunk: smooth edges
    image = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(image)
    shape = [(w / 2, 0), (w, .36 * h), (w, h), (0, h), (0, .36 * h)] if up else [(0, 0), (.7 * w, 0), (w, h / 2), (.7 * w, h), (0, h)]
    draw.polygon(shape, fill=WHITE if up else back)
    if up:
        edge = .055 * h
        draw.polygon([(w / 2, 1.5 * edge), (w - edge, .38 * h), (w - edge, h - edge), (edge, h - edge), (edge, .38 * h)], fill=back)
    draw.text((w / 2, .64 * h) if up else (.4 * w, h / 2), str(number), font=font(int((.5 if up else .62) * h), 800), fill=fore, anchor="mm")
    return image.resize((w // k, h // k), Image.LANCZOS)


@lru_cache(None)
def side(moment, hands, others):
    """Right of the picture: what this moment is, what the hands are doing, and anything else the system reported."""
    image = Image.new("RGB", (W - PW, PH), PANEL_BACK)
    draw, x = ImageDraw.Draw(image), 20
    draw.rectangle((0, 0, W, 46), fill=INK)
    draw.text((x, 23), "Hand Hygiene Monitor", font=font(20, 700), fill=WHITE, anchor="lm")
    mark = arrow(moment, 32, INK, WHITE)
    image.paste(mark, (x, 70), mark)
    draw.text((x + 54, 86), f"Moment {moment} of 5", font=font(21, 600), fill=MUTED, anchor="lm")
    draw.text((x, 114), NAMES[moment][0], font=font(33, 750), fill=INK, spacing=5)
    draw.text((x, 204), NAMES[moment][1], font=font(20, 400), fill=MUTED, spacing=5)
    draw.rectangle((x, 286, W - PW - x, 384), fill=INK)
    draw.text((x + 14, 300), "Hands, as the system sees them", font=font(17, 500), fill=SOFT)
    draw.text((x + 14, 330), hands, font=font(27, 700), fill=WHITE if hands in ("Free", "Not in view") else BLUE)
    if others:
        draw.text((x, 408), "Also reported", font=font(18, 500), fill=MUTED)
    for i, (n, zone) in enumerate(others):
        mark = arrow(n, 24, MUTED, WHITE)
        image.paste(mark, (x, 438 + 48 * i), mark)
        draw.text((x + 42, 436 + 48 * i), NAMES[n][0].replace("\n", " ") + f"\n({zone})", font=font(18, 600), fill=INK, spacing=2)
    return image


@lru_cache(None)
def band(moment, note):
    """Under the picture: watching, then what was identified. `note` is empty until then."""
    image = Image.new("RGB", (W, H - PH), GROUND)
    draw = ImageDraw.Draw(image)
    if note:
        draw.rectangle((0, 0, W, BAND), fill=ACCENT)
    mark = arrow(moment, 64, WHITE, ACCENT) if note else arrow(moment, 64, "#a9b8c0", GROUND)
    image.paste(mark, (24, (BAND - 64) // 2), mark)
    if note:
        draw.text((130, 14), f"Moment {moment} identified: " + NAMES[moment][0].replace("\n", " ").lower(), font=font(41, 750), fill=WHITE)
        draw.text((130, 70), note, font=font(23, 450), fill="#d9e8f0")
    else:
        draw.text((130, BAND / 2), f"Watching for moment {moment}", font=font(34, 600), fill=MUTED, anchor="lm")
    draw.text((24, BAND + 10), CREDIT + " Faces blurred.", font=font(17, 450), fill=MUTED)
    draw.text((24, BAND + 34), "The pauses, coloured circles and squares, crosses and letters in the picture are the film's own.",
              font=font(17, 450), fill=MUTED)
    return image


@lru_cache(None)
def tag(text, colour):
    """A zone's name, as on the dashboard."""
    image = Image.new("RGBA", (int(font(19, 600).getlength(text)) + 16, 27), DARK + "d0")
    ImageDraw.Draw(image).text((8, 13), text, font=font(19, 600), fill=colour, anchor="lm")
    return image


def plain(name):
    return name.removesuffix(" out")          # one place can be drawn twice: work starts there, body fluid risk ends there


def hands_now(person, zones, special):
    """What the system says about the hands, and the zone it means."""
    if person is None:
        return "Not in view", None
    for kind, text in ((special, "At the {}"), ("bed", "On the patient"), ("fluid", "On the patient"), ("surroundings", "On surroundings")):
        for z in zones:
            if z["type"] == kind and z["name"] in person["touch"]:
                name = plain(z["name"])
                return text.format(name if name.startswith("IV") else name.lower()), z["name"]
    return {"P": "On the patient", "S": "On surroundings"}.get(person["doing"], "Free"), None


def faces(pictures, t):
    """Everyone found within 2 s of this picture, each where found nearest to it, so a missed detection cannot show a face."""
    near = {}
    for row in sorted(pictures, key=lambda r: -abs(r["film"] - t)):
        if abs(row["film"] - t) <= 2:
            near.update((p["id"], p) for p in row["people"])
    return list(near.values())


def outline(picture, points, colour, width, dashed):
    for (xa, ya), (xb, yb) in zip(points, np.roll(points, -1, 0)):
        n = max(1, int(np.hypot(xb - xa, yb - ya) / 9)) if dashed else 1
        for i in range(0, n, 2):
            a, b = i / n, min(1, (i + 1) / n)
            cv2.line(picture, (int(xa + a * (xb - xa)), int(ya + a * (yb - ya))),
                     (int(xa + b * (xb - xa)), int(ya + b * (yb - ya))), colour, width, cv2.LINE_AA)


def scene_picture(frame, zones, lit, kp):
    """The ward picture with zones lightly drawn, the touched one lit, and the skeleton of the person being watched."""
    picture = cv2.resize(frame, (PW, PH), interpolation=cv2.INTER_AREA)
    light = picture.copy()
    for z in zones:
        points, colour = np.int32(np.array(z["poly"]) * PW), bgr(BLUE if z["type"] in ("bed", "surroundings") else AMBER)
        if z["name"] == lit:
            cv2.fillPoly(light, [points], colour)
        outline(picture, points, colour, 4 if z["name"] == lit else 2, z["type"] != "bed")
    picture = cv2.addWeighted(light, .25, picture, .75, 0)
    if kp is not None:
        at = [(int(x * PW), int(y * PW)) if c >= .5 else None for x, y, c in kp]
        for colour, extra in ((DARK, 4), (BLUE if lit else WHITE, 0)):        # dark edge: white lines on a white uniform
            for a, b in BONES:
                if at[a] and at[b]:
                    cv2.line(picture, at[a], at[b], bgr(colour), 3 + extra, cv2.LINE_AA)
            for hand in (at[9], at[10]):
                if hand:
                    cv2.circle(picture, hand, 7 + extra // 2, bgr(colour), -1, cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))


def render(moment, example):
    """Writes the video and reads it back. A half-written file never replaces a good one."""
    rows, (first, last), at, who = example["rows"], example["span"], example["at"], example["event"]["track"]
    films, special = [r["film"] for r in rows], {2: "tray", 3: "fluid"}.get(moment)
    touches = [r["staff"][who]["touch"] for r in rows if r["film"] <= at and r["staff"].get(who, {}).get("touch")]
    kinds = {z["name"]: z["type"] for r in rows for z in r["zones"]}
    place = min(touches[-1].items(), key=lambda p: kinds[p[0]] != (special or "bed"))[1]       # where the hand was at that instant
    pictures = [r for r in film.replay(example["scene"]) if first <= r["film"] <= last]
    video, draft, n = cv2.VideoCapture(str(FILMS / f"{example['scene']}.mp4")), CACHE / f"demo_moment{moment}.mp4", 0
    fps = video.get(cv2.CAP_PROP_FPS)
    out, written = cv2.VideoWriter(str(draft), cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H)), 0
    while n / fps <= last and video.grab():
        t, n = n / fps, n + 1
        if t < first:
            continue
        i = max(0, bisect_right(films, t + .01) - 1)
        row, after = rows[i], rows[min(i + 1, len(rows) - 1)]
        person, then = row["staff"].get(who), after["staff"].get(who)
        hands, lit = hands_now(person, row["zones"], special)
        kp = person and person["kp"]
        if person and then and 0 < after["film"] - row["film"] < .5:            # the system looks 10 times a second: glide in between
            part = min(1, max(0, (t - row["film"]) / (after["film"] - row["film"])))
            kp = (1 - part) * kp + part * then["kp"]
        zones = [z for z in row["zones"] if z["type"] in ("bed", "surroundings", special)]
        canvas = Image.new("RGB", (W, H))
        picture = scene_picture(blur_faces(video.retrieve()[1][Y1:Y2, X1:X2], faces(pictures, t)), zones, lit, kp)
        for z in zones:
            label = tag(plain(z["name"]), BLUE if z["type"] in ("bed", "surroundings") else AMBER)
            x, y = min(z["poly"], key=lambda p: p[1]) if z["type"] == "bed" else (min(p[0] for p in z["poly"]), max(p[1] for p in z["poly"]))
            y = y * PW - (27 if z["type"] == "bed" else 0)              # beds above, the rest below: the marker comes in between
            picture.paste(label, (int(min(max(4, x * PW), PW - label.width - 4)), int(min(max(4, y), PH - 31))), label)
        if t >= at - .01:
            pin = arrow(moment, 78, ACCENT, WHITE, up=True)
            picture.paste(pin, (int(place[0] * PW - pin.width / 2), int(place[1] * PW)), pin)
        canvas.paste(picture, (0, 0))
        canvas.paste(side(moment, hands, tuple((m, z) for m, when, z in example["others"] if t >= when - .01)), (PW, 0))
        canvas.paste(band(moment, example["note"] if t >= at - .01 else ""), (0, PH))
        out.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
        written += 1
    hold = max(0, int(fps * max(SHORTEST - (last - first), PANEL - (last - at))))
    for _ in range(hold):
        out.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    out.release()
    made = cv2.VideoCapture(str(draft))
    assert sum(1 for _ in iter(made.grab, False)) == written + hold > 0, f"{draft} is not complete"
    made.release()
    os.replace(draft, OUT / f"moment{moment}.mp4")
    return (written + hold) / fps


# ---- the page ----

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>The 5 moments, recognised</title>
<style>
  @font-face { font-family:Atkinson; src:url(font.woff2) format("woff2"); font-weight:200 800 }
  :root { --ink:#12232e; --muted:#4c5f6b; --line:#cbd5da; --ground:#e6ecef; --panel:#fbfcfc; --due:#7d4a00; --due-tint:#fff1d6; --r:3px }
  * { box-sizing:border-box }
  body { margin:0; background:var(--ground); color:var(--ink); font:400 17px/1.45 Atkinson,"Segoe UI",sans-serif }
  h1,h2,p,ul { margin:0; padding:0 } .muted { color:var(--muted) }
  :focus-visible { outline:3px solid #f0a526; outline-offset:2px }
  header { display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 28px; padding:14px 24px; background:var(--ink); color:#fff }
  h1 { font-size:20px; font-weight:700 } header span { color:#b9c8d0 }
  .notice { padding:12px 24px; background:var(--due-tint); color:var(--due); font-size:18px }
  main { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,560px),1fr)); gap:16px; padding:16px 24px 32px; max-width:1760px; margin:auto }
  article,section { background:var(--panel); border:1px solid var(--line); border-radius:var(--r); overflow:hidden }
  h2 { display:flex; align-items:center; gap:12px; padding:14px 16px 0; font-size:22px; line-height:1.2 }
  article p,section p { padding:6px 16px 14px } section ul { padding:8px 16px 4px 36px } li { margin:6px 0 }
  video { display:block; width:100%; aspect-ratio:16/9; background:#0c171e }
  .arrow { display:inline-grid; place-items:center start; flex:none; width:40px; height:30px; padding-left:11px; color:#fff; background:var(--ink); font-weight:800; font-size:17px; clip-path:polygon(0 0,70% 0,100% 50%,70% 100%,0 100%) }
</style>
<header><h1>Hand Hygiene Monitor</h1><span>The 5 moments for hand hygiene, recognised by the ward camera</span></header>
<p class="notice"><b>These are selected examples where the system was right. It does not get everything right.</b>
SCORE</p>
<main>
ARTICLES<section>
<h2>What you are looking at</h2>
<ul>
NOTES</ul>
<p><b>CREDIT</b></p>
</section>
</main>
</html>
"""


ODD = (" Just before leaving, the system did not see the hands on the patient. It reports moment 4 because it saw them there "
       "earlier in the same visit.")


def page(examples, score):
    articles = ""
    for m, example in examples.items():
        name, meaning = (text.replace("\n", " ") for text in NAMES[m])
        articles += f'<article>\n<h2><span class="arrow">{m}</span>{name}</h2>\n<p>{meaning}</p>\n'
        if example:
            articles += (f'<video controls muted preload="metadata" src="moment{m}.mp4" aria-label="Moment {m}: {name}"></video>\n'
                         f'<p class="muted">Practice scene {example["scene"]}. Recognised at second {example["at"]:.1f} of the film by '
                         f'{METHODS[example["method"]]}.{ODD if example["odd"] else ""}{" The film&rsquo;s own auditors marked this moment too." if example["marked"] else ""}</p>\n')
        else:
            articles += "<p><b>No video.</b> The system has no correct example of this moment that we can show.</p>\n"
        articles += "</article>\n"
    notes = ["Every recognition is the system&rsquo;s own output, marked at the instant the activity happened. Nothing was placed by hand.",
             f"Live, the answer comes about {score['late']:.0f} seconds later, because the system waits for more pictures before it decides.",
             "An example counts as right when the system&rsquo;s report is within 3 seconds of the time in our own notes on the film.",
             "A clip starts or ends early where the system made a wrong report just before or after it.",
             "The scenes are staged training films, not a real ward.",
             "The zones (beds, urine bag and so on) were drawn by hand for each camera view.",
             "The coloured circles, squares, crosses and letters, and the pauses, are the training film&rsquo;s own. "
             "Our mark is the blue numbered arrow that points at the hand.",
             "Faces were blurred by us."]
    text = (f"On {score['scenes']} practice scenes it finds {score['found']} of {score['real']} activities, "
            f"and it also makes {score['wrong']} wrong reports.")
    (OUT / "index.html").write_text(PAGE.replace("SCORE", text).replace("ARTICLES", articles).replace("CREDIT", CREDIT).replace(
        "NOTES", "".join(f"<li>{n}</li>\n" for n in notes)), encoding="utf-8")
    shutil.copy(HERE / "font.woff2", OUT)
    return text


if __name__ == "__main__":
    check()
    from scenes_practice import ACTIVITIES
    OUT.mkdir(exist_ok=True)
    examples, waits = {m: pick(m) for m in NAMES}, Memory().wait + Steady().lag
    late = []
    for m, example in examples.items():
        if not example:
            (OUT / f"moment{m}.mp4").unlink(missing_ok=True)
            print(f"Moment {m}: no correct example that can be shown, so no video")
            continue
        scene, at = example["scene"], example["at"]
        example["marked"] = any(n == m and abs(t - at) <= 3 and marked for n, t, marked in ACTIVITIES[scene])
        late.append(example["event"]["t"] - example["event"]["info"]["at"] + waits)
        example["note"] = f"Marked at the instant it happened. Live, the answer comes about {late[-1]:.0f} seconds later." \
            if example["method"] == MAIN else f"Found by {METHODS[example['method']]}."
        length = render(m, example)
        print(f"Moment {m}: scene {scene}, second {at:.1f}, {example['zone']}, by '{example['method']}'. Film "
              f"{example['span'][0]:.1f} to {example['span'][1]:.1f}, video {length:.0f} s. Also reported: {example['others'] or 'nothing'}")
    found, real, wrong, _ = ev.f1(ev.evaluate(film.SPLIT["practice"], method=MAIN))
    print(page(examples, {"scenes": len(film.SPLIT["practice"]), "found": found, "real": real, "wrong": wrong,
                          "late": sum(late) / max(1, len(late))}))
    print(f"Open {OUT / 'index.html'}")
