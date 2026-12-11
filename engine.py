"""Moment rules. Pure logic: no camera, network or disk.

Coordinates: x and y are both divided by the frame WIDTH, so distances are the same in each direction.
Person: {"id": int, "kp": 17 COCO keypoints [x, y, confidence]}
        Optional "role": staff|patient. Optional "touch": {zone name: [x, y]} from contact.py, the zones this person's hands really touch. Without it a
        wrist drawn inside a zone counts as a touch, even when the person only stands in front of it.
        Optional "rubbing": since when this person has been rubbing their hands, or None, from sanitise.py.
Zone:   {"name": str, "type": bed|surroundings|sanitiser|fluid|tray, "bed": str, "poly": [[x, y], ...]}
        "bed" names the bed that a surroundings, fluid or tray zone belongs to.
        Fluid equipment (urine bag, drain, line) is attached to the patient, so touching it is touching the patient.
        A tray holds clean supplies for aseptic tasks; waste belongs elsewhere.
Every moment ends in one outcome: "compliant" (rubbed in time), "missed" (not, or too late) or "unknown" (the camera did not
see enough to tell; this counts against nobody).
"""
from math import ceil

L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST, L_HIP, R_HIP, L_ANKLE, R_ANKLE = 5, 6, 9, 10, 11, 12, 15, 16

SETTINGS = {
    "min_conf": 0.5,         # ignore keypoints the pose model is less sure about
    "dwell": 1.0,            # s a wrist must stay in a zone to count as a touch
    "arrival": 1.5,          # s someone must be in view before a touch, or their arrival was not observed (auditors' rule)
    "gap": 0.5,              # s a touch survives missing keypoints
    "exit_after": 2.0,       # s out of the zone before the person has left
    "hidden_wrists": 10.0,   # s a visit continues while both wrists are hidden
    "before_window": 60.0,   # moments 1, 2: rub must be this recent
    "after_window": 30.0,    # moments 4, 5: the rub must start within this
    "fluid_window": 15.0,    # moment 3: the same
    "rub_min": 2.0,          # s of rubbing the ward camera must see to count it; if it was long enough is for the hand-rub module
    "settle": 2.0,           # s after a limit before a miss is called: a rub that began just in time needs this to show
    "rub_grace": 30.0,       # s to wait for the hand-rub module, which reports at the end, if the person is at the sanitiser
    "station_memory": 3.0,   # s after leaving the sanitiser a rub result still belongs to them
    "lost_after": 5.0,       # s unseen before a person is lost
    "forget_after": 120.0,
}


def inside(point, poly):
    x, y = point
    hit = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


class Span:
    """A condition that has been true from start to last, ignoring gaps shorter than `gap`."""

    def __init__(self):
        self.start = self.last = None

    def mark(self, t, gap):
        if self.last is None or t - self.last > gap:
            self.start = t
        self.last = t

    def length(self):
        return 0 if self.last is None else self.last - self.start

    def recent(self, t, within):
        return self.last is not None and t - self.last <= within


class Track:
    def __init__(self, t):
        self.first_seen = self.last_seen = self.wrists_seen = t
        self.spans = {}
        self.visit = None
        self.pending = []           # moments 3, 4 and 5 waiting for a rub
        self.overdue = []           # the same after their limit, flagged, in case the rub still comes
        self.rub_start, self.last_rub = 0.0, None   # start and end of the latest rub
        self.rub_before = 0.0, None                 # the same for the one before it
        self.rubbing = None         # the ward camera sees a rub right now, since this time
        self.unlogged = None        # start of a rub seen by the ward camera that is not in the log yet
        self.reported = -1.0        # time of the hand-rub module's latest result
        self.last_touch = None      # end of the previous bed visit
        self.patient_touch = None   # last time a hand was on any bed
        self.patient_before = None  # the same for the contact before the present one
        self.aseptic = None         # (bed, time last active) of an aseptic task already judged
        self.known = t              # in view without a break since then
        self.entered = None         # came into view at the edge of the picture, not in the middle
        self.staff = False          # seen outside every bed; the patient never is
        self.in_bed = False         # body on a mattress in the latest frame
        self.touched_bed = None     # bed of the previous visit, for explanations
        self.hands = {}             # zone or bed name -> where a wrist last was inside it
        self.flagged = None         # (time, moment) of the latest miss
        self.story = []             # (time, kind, text): what this person did, for the incident report

    def note(self, t, kind, text):
        self.story = [*self.story[-19:], (t, kind, text)]

    def span(self, *key):
        return self.spans.setdefault(key, Span())


class Engine:
    def __init__(self, zones, settings=None):
        self.s = {**SETTINGS, **(settings or {})}
        self.tracks = {}
        self.now = 0.0
        self.aspect = 9 / 16        # picture height / width
        self.set_zones(zones)

    def set_zones(self, zones):
        self.zones = zones
        for tr in self.tracks.values():     # old visits refer to zones that may be gone
            tr.visit, tr.pending, tr.overdue, tr.spans, tr.aseptic = None, [], [], {}, None

    # ---- inputs ----

    def rub(self, passed, seconds, missed_steps, station):
        """Result from the technique camera, sent when the rub ends. Returns (track id or None, events)."""
        present = [(tr.span("station", station).start, i) for i, tr in self.tracks.items()
                   if tr.staff and tr.span("station", station).recent(self.now, self.s["station_memory"])]
        tid = min(present)[1] if present else None
        detail = f"{seconds:g} s" + (f", missed: {', '.join(missed_steps)}" if missed_steps else "")
        if tid is None:
            return None, [self.event(None, station, None, "unassigned", "nobody seen at the sanitiser, " + detail)]
        tr = self.tracks[tid]
        tr.note(self.now, "rub" if passed else "fail", f"Hand rub {'passed' if passed else 'failed'}, {detail}")
        same, tr.unlogged, tr.reported = tr.unlogged, None, self.now        # the ward camera's sighting of this rub
        if not passed:
            if same is not None:
                tr.rub_start, tr.last_rub = tr.rub_before
            why = f"The rub lasted {seconds:g} s" + (f" and skipped {', '.join(missed_steps)}." if missed_steps else ".")
            tr.flagged = (self.now, None)
            return tid, [self.event(tid, station, None, "technique", why, alert=True,
                                    info={"seconds": seconds, "missed_steps": missed_steps})]
        events = [self.event(tid, station, None, "rub", detail)]
        if tr.visit:                # hands at the sanitiser are not on the patient, even at the bed end
            events += self.leave(tid, tr)
        for x in tr.pending:
            x["since"] = min(x["since"], self.now - .01)
        tr.spans = {k: v for k, v in tr.spans.items() if k[0] in ("station", "outside")}
        tr.rub_start, tr.last_rub = min(self.now - seconds, self.now if same is None else same), self.now
        return tid, events

    def update(self, t, people):
        self.now = t
        events = []
        for p in people:
            tr = self.tracks.setdefault(p["id"], Track(t))
            if t - tr.last_seen > self.s["lost_after"]:     # back after a while: nobody saw what the hands did meanwhile
                tr.known, tr.entered = t, None
            tr.last_seen = t
            events += self.person(t, p, tr)
        for tid, tr in list(self.tracks.items()):
            if tr.last_seen < t:
                events += self.ward_rub(t, tid, tr, None)
            if tr.visit and t - tr.last_seen > self.s["lost_after"]:
                events.append(self.event(tid, tr.visit["bed"], None, "unknown", "Lost from view at the bed, so what the hands did next is not known."))
                tr.last_touch, tr.touched_bed, tr.visit = tr.last_seen, tr.visit["bed"], None
            events += self.deadlines(t, tid, tr)
            if t - tr.last_seen > self.s["forget_after"]:
                del self.tracks[tid]
        return events

    # ---- one person, one frame ----

    def person(self, t, p, tr):
        s, kp, tid = self.s, p["kp"], p["id"]
        seen = lambda *idx: [kp[i][:2] for i in idx if kp[i][2] >= s["min_conf"]]
        wrists = seen(L_WRIST, R_WRIST)
        torso = seen(L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
        if tr.entered is None and torso:
            xs, ys = zip(*seen(*range(17)))
            tr.entered = min(xs) < .06 or max(xs) > .94 or max(ys) > .92 * self.aspect

        if "role" in p and (tr.staff or p["role"] == "staff") and tr.staff != (p["role"] == "staff"):
            tr.staff = p["role"] == "staff"             # decided from the person's whole history, not one picture
            tr.in_bed = not tr.staff
            if tr.staff:
                tr.note(tr.first_seen, "seen", "Came into view")
        if not tr.staff and torso:
            centre = [sum(c) / len(torso) for c in zip(*torso)]
            tr.in_bed = any(inside(centre, z["poly"]) for z in self.zones if z["type"] == "bed")
            if not tr.in_bed:
                tr.span("outside").mark(t, s["gap"])
                tr.staff = tr.span("outside").length() >= s["dwell"]
                if tr.staff:
                    tr.note(tr.first_seen, "seen", "Came into view")
        if not tr.staff:
            return []

        body = wrists + seen(L_HIP, R_HIP, L_ANKLE, R_ANKLE)
        for z in self.zones:
            if z["type"] == "sanitiser" and any(inside(b, z["poly"]) for b in body):
                tr.span("station", z["name"]).mark(t, s["station_memory"])
        events = self.ward_rub(t, tid, tr, p.get("rubbing"))

        if wrists:
            tr.wrists_seen = t
        touch = p.get("touch")
        if touch is None:
            touch = {z["name"]: w for z in self.zones for w in wrists if inside(w, z["poly"])}
        bed, on_bed = self.locate(touch, tr)
        for z in self.zones:
            if z["type"] != "sanitiser" and z["name"] in touch:
                tr.hands[z["name"]] = touch[z["name"]]
                if z["type"] == "surroundings":
                    tr.hands[z["bed"]] = touch[z["name"]]
        if bed is None and not wrists and "touch" not in p and tr.visit and t - tr.wrists_seen < s["hidden_wrists"]:
            tr.span("zone", tr.visit["bed"]).last = t
        if bed:
            tr.span("zone", bed).mark(t, s["gap"])
            if on_bed:
                tr.span("bed", bed).mark(t, s["gap"])
            if tr.span("zone", bed).length() >= s["dwell"]:
                events += self.visiting(t, tid, tr, bed)

        for z in self.zones:
            if z["type"] == "fluid":
                events += self.fluid(t, tid, tr, z, z["name"] in touch)
            elif z["type"] == "tray" and z["name"] in touch:
                events += self.tray(t, tid, tr, z)

        if tr.visit and t - tr.span("zone", tr.visit["bed"]).last >= s["exit_after"]:
            events += self.leave(tid, tr)
        return events

    def locate(self, touch, tr):
        """(bed name, wrist is on the mattress). The current bed wins where zones overlap."""
        found = {}
        for z in self.zones:
            if z["type"] in ("bed", "surroundings", "fluid") and z["name"] in touch:
                name = z["name"] if z["type"] == "bed" else z["bed"]
                found[name] = found.get(name, False) or z["type"] != "surroundings"
        if tr.visit and tr.visit["bed"] in found:
            return tr.visit["bed"], found[tr.visit["bed"]]
        return max(found.items(), key=lambda f: f[1], default=(None, False))

    def visiting(self, t, tid, tr, bed):
        s, events = self.s, []
        if tr.visit and tr.visit["bed"] != bed:
            events += self.leave(tid, tr)
        same = [x for x in tr.pending if x.get("visit") and x["bed"] == bed and not self.rubbed(tr, x)]
        if not tr.visit:
            if same:                        # came straight back: same visit goes on
                tr.visit = same[0]["visit"]
                tr.pending.remove(same[0])
                tr.note(t, "touch", f"Came back to {bed}")
            else:
                tr.visit = {"bed": bed, "before": tr.last_touch, "patient": False}
                tr.overdue = []             # from here on a rub no longer answers an earlier miss
                tr.note(tr.span("zone", bed).start, "touch", f"Hand inside the {bed} zone")
        for x in [x for x in tr.pending if x["bed"] != bed]:
            tr.pending.remove(x)
            events.append(self.judge_after(tid, tr, x, f"Went from {x['bed']} to {bed} without rubbing hands in between."))

        v, on_bed = tr.visit, tr.span("bed", bed)
        if on_bed.recent(t, s["gap"]) and on_bed.length() >= s["dwell"]:
            if tr.patient_touch is None or on_bed.start > tr.patient_touch:
                tr.patient_before = tr.patient_touch
            tr.patient_touch = on_bed.last
        if not v["patient"] and on_bed.recent(t, s["gap"]) and on_bed.length() >= s["dwell"]:
            v["patient"] = True
            if on_bed.start - tr.first_seen >= s["arrival"]:
                events.append(self.activity(tid, bed, 1, on_bed.start))
            tr.note(on_bed.start, "touch", f"Hand over the patient in {bed}")
            events.append(self.judge_before(tid, tr, bed, 1, on_bed.start, v["before"], "the patient was touched"))
        return events

    def activity(self, tid, zone, moment, at):
        """One of the 5 activities happened, whether or not hands were rubbed."""
        return self.event(tid, zone, moment, "activity", info={"at": round(at, 2)})

    def leave(self, tid, tr):
        visit = tr.visit
        bed, left = visit["bed"], tr.span("zone", visit["bed"]).last
        tr.last_touch, tr.touched_bed, tr.visit = left, bed, None
        tr.note(left, "leave", f"Left {bed}")
        if not any(k[0] == "tray" and sp.recent(self.now, self.s["gap"]) for k, sp in tr.spans.items()):
            tr.aseptic = None       # a hand still in the tray is the same task
        return self.after(tid, tr, 4 if visit["patient"] else 5, bed, left, visit=visit)

    def after(self, tid, tr, moment, bed, since, **more):
        """Moment 3, 4 or 5 has happened: from now on deadlines() waits for the rub."""
        limit = self.s["fluid_window" if moment == 3 else "after_window"]
        tr.pending.append({"moment": moment, "bed": bed, "since": since, "deadline": since + limit, **more})
        return [self.activity(tid, bed, moment, since)]

    def new_aseptic_task(self, t, tr, bed):
        """Judge a task once, until the person leaves the bed."""
        new = tr.aseptic is None or tr.aseptic[0] != bed or t - tr.aseptic[1] > self.s["before_window"]
        tr.aseptic = (bed, t)
        return new

    def tray(self, t, tid, tr, zone):
        """A hand reaching for clean supplies starts an aseptic task."""
        span = tr.span("tray", zone["name"])
        span.mark(t, self.s["gap"])
        bed = zone.get("bed") or zone["name"]
        if span.length() < self.s["dwell"] or not self.new_aseptic_task(t, tr, bed):
            return []
        events = [self.activity(tid, bed, 2, span.start)] if span.start - tr.first_seen >= self.s["arrival"] else []
        # touching the patient for a moment, right after the rub or right before the work, is part of reaching for it
        contact = tr.span("bed", bed).start
        reaching = contact is not None and span.start - max(contact, tr.last_rub or 0) < self.s["settle"]
        touched = max((x for x in (tr.last_touch, tr.patient_before if reaching else tr.patient_touch) if x is not None), default=None)
        tr.note(span.start, "touch", f"Reached into {zone['name']}")
        return events + [self.judge_before(tid, tr, bed, 2, span.start, touched, f"work started at {zone['name']}", zone["name"])]

    def fluid(self, t, tid, tr, zone, touching):
        span, key = tr.span("fluid", zone["name"]), zone["name"]
        if touching:
            span.mark(t, self.s["gap"])
            if span.length() >= self.s["dwell"]:
                tr.pending = [x for x in tr.pending if x.get("fluid") != key or self.rubbed(tr, x) or t > x["deadline"]]
        elif span.length() >= self.s["dwell"] and t - span.last > self.s["gap"]:
            tr.note(span.start, "touch", f"Hand at {key}")
            tr.note(span.last, "leave", f"Hand left {key}")
            del tr.spans["fluid", key]
            return self.after(tid, tr, 3, zone.get("bed") or key, span.last, fluid=key)
        return []

    def ward_rub(self, t, tid, tr, since):
        """The ward camera sees a rub that began at `since`, or None. It counts after rub_min s and is logged when it is over."""
        tr.rubbing = since if since is not None and since > tr.reported else None
        counts, events = tr.rubbing is not None and t - since >= self.s["rub_min"], []
        if tr.unlogged is not None and (t - tr.last_rub > self.s["station_memory"] or counts and since != tr.unlogged):
            seconds = round(tr.last_rub - tr.unlogged, 1)
            events = [self.event(tid, None, None, "rub", f"{seconds:.0f} s, seen by the ward camera",
                                 info={"began": tr.unlogged, "seconds": seconds})]
            tr.unlogged = None
        if counts:
            if tr.unlogged is None:
                tr.rub_before, tr.unlogged = (tr.rub_start, tr.last_rub), since
                tr.note(since, "rub", "Started rubbing hands")
            tr.rub_start, tr.last_rub = since, t
        return events

    # ---- decisions ----

    def judge_before(self, tid, tr, bed, moment, at, touched, what, place=None):
        """Moments 1 and 2: were hands rubbed in the minute before, and after the last contact that counts (`touched`)?"""
        ok, doubt, seen_for = False, None, at - tr.known
        why = self.why_before(tr, at, touched, what)
        if self.recent_rub(tr, at, touched):
            ok, why = True, f"Hands were rubbed {max(0, at - tr.last_rub):.0f} s before {what}."
        elif seen_for < self.s["before_window"] and (touched is None or touched < tr.known):    # not watched for that whole minute
            if tr.entered and seen_for >= self.s["arrival"]:
                doubt = f"This person had been in view for only {seen_for:.0f} s. A rub before that would not have been seen."
            else:
                ok, why = None, f"This person had been in view for only {max(0, seen_for):.0f} s before {what}, so a rub may not have been seen."
        return self.judge(tid, bed, moment, ok, why, at, place, doubt)

    def deadlines(self, t, tid, tr):
        events = []
        for x in list(tr.pending):
            if not self.rubbed(tr, x):
                if t < x["deadline"] or self.rubbing(t, tr) and t < x["deadline"] + self.s["rub_grace"]:
                    continue
                if t < x["deadline"] + self.s["settle"]:
                    x["visit"] = None           # too late to call a return to the bed the same visit
                    continue
            tr.pending.remove(x)
            events.append(self.judge_after(
                tid, tr, x, f"No hand rub within {x['deadline'] - x['since']:g} s of leaving {x.get('fluid') or x['bed']}."))
            if events[-1]["result"] == "missed" and not self.rubbed(tr, x):
                tr.overdue.append(x)
        if tr.overdue and self.rubbed(tr, tr.overdue[-1]):
            for x in tr.overdue:
                late, why = self.timing(tr, x)
                events.append(self.event(tid, x["bed"], x["moment"], "late", why, info={"late": late}))
            tr.overdue = []
        return events

    def judge_after(self, tid, tr, x, miss):
        """Moments 3, 4 and 5: did a rub start within the limit? `miss` is the sentence for no rub at all."""
        place, late = x.get("fluid") or x["bed"], None
        if self.rubbed(tr, x):
            late, why = self.timing(tr, x)
            ok = late == 0
        elif tr.last_seen < min(self.now, x["deadline"]):
            ok, why = None, f"This person left the picture {max(0, tr.last_seen - x['since']):.0f} s after leaving {place}, so a rub may not have been seen."
        elif tr.known > x["since"]:
            ok, why = None, f"This person was out of the picture for a while after leaving {place}, so a rub may not have been seen."
        else:
            ok, why = False, miss
        return self.judge(tid, x["bed"], x["moment"], ok, why, x["since"], place, late=late)

    def timing(self, tr, x):
        """(s too late, sentence) for the rub that followed."""
        late = max(0, ceil(tr.rub_start - x["deadline"]))
        why = f"The hand rub started {max(0, tr.rub_start - x['since']):.0f} s after leaving {x.get('fluid') or x['bed']}"
        return late, why + (f", {late} s too late." if late else ".")

    def rubbing(self, t, tr):
        """In the middle of a rub, or at the sanitiser, from where the hand-rub module reports only when the rub ends."""
        return tr.rubbing is not None or any(
            k[0] == "station" and sp.recent(t, self.s["station_memory"]) for k, sp in tr.spans.items())

    def rubbed(self, tr, pending):
        """Hands being rubbed touch nothing else, so a contact must go on for `dwell` s after the rub to be a new one."""
        return tr.last_rub is not None and tr.last_rub > pending["since"] - self.s["dwell"]

    def recent_rub(self, tr, t, previous_touch):
        return (tr.last_rub is not None and t - tr.last_rub <= self.s["before_window"]
                and (previous_touch is None or tr.last_rub > previous_touch - self.s["dwell"]))

    def why_before(self, tr, t, previous_touch, what):
        if tr.last_rub is None:
            return f"No hand rub was seen before {what}."
        if previous_touch is not None and tr.last_rub <= previous_touch:
            after = f"{tr.touched_bed} was touched after the last hand rub" if tr.last_touch and tr.last_rub <= tr.last_touch \
                else "the patient was touched after the last hand rub"
            return f"Hands were not clean before {what}: {after}."
        return f"The last hand rub was {t - tr.last_rub:.0f} s before {what}. The limit is {self.s['before_window']:g} s."

    def judge(self, tid, bed, moment, ok, why, since, place=None, doubt=None, late=None):
        """ok: True = rubbed in time, False = missed or too late, None = cannot tell. why says so in one plain sentence.
        place is the zone whose last contact point is marked, the bed unless given."""
        tr = self.tracks[tid]
        result, kind, word = {True: ("compliant", "done", "compliant"), False: ("missed", "miss", "missed"),
                              None: ("unknown", "unknown", "could not be judged")}[ok]
        tr.note(self.now, kind, f"Moment {moment} {word}")
        if ok is False:
            tr.flagged = (self.now, moment)
        return self.event(tid, bed, moment, result, why, alert=ok is False,
                          info={"since": round(self.now - since, 1), "doubt": doubt, "late": late, "point": tr.hands.get(place or bed)})

    def event(self, track, zone, moment, result, detail="", alert=False, info=None):
        """info is the incident report. It gets the story: what the person did in the two minutes before."""
        tr = self.tracks.get(track)
        info = {**(info or {}), "story": [
            [round(t - self.now, 1), kind, text] for t, kind, text in sorted(tr.story) if self.now - t <= 120]} if tr else {}
        return {"t": round(self.now, 2), "track": track, "zone": zone, "moment": moment,
                "result": result, "detail": detail, "alert": alert, "info": info}

    def status(self, tid):
        """What the live view says about a person right now: {"state", "text", "left": seconds or None}."""
        tr, t = self.tracks[tid], self.now
        if not tr.staff:
            return {"state": "patient" if tr.in_bed else "new", "text": "Patient" if tr.in_bed else "Just arrived", "left": None}
        if tr.flagged and t - tr.flagged[0] < 5:
            return {"state": "missed", "text": f"Moment {tr.flagged[1]} missed" if tr.flagged[1] else "Rub not complete", "left": None}
        due = [x for x in tr.pending if not self.rubbed(tr, x)]
        if due:
            x = min(due, key=lambda x: x["deadline"])
            if self.rubbing(t, tr):
                return {"state": "due", "text": "Rubbing hands", "left": None}
            return {"state": "due", "text": f"Rub due after {x.get('fluid') or x['bed']}", "left": round(max(0, x["deadline"] - t), 1)}
        if tr.rubbing is not None:
            return {"state": "clean", "text": "Rubbing hands", "left": None}
        if tr.visit:
            return {"state": "contact", "text": f"At {tr.visit['bed']}", "left": None}
        if self.recent_rub(tr, t, tr.last_touch):
            return {"state": "clean", "text": "Hands clean", "left": round(self.s["before_window"] - (t - tr.last_rub), 1)}
        return {"state": "none", "text": "No recent rub", "left": None}
