"""The methods compared in this study. Each option adds one thing to the one before it."""
from collections import defaultdict

import cv2
import numpy as np

from contact import NEAR, measure, touching
from engine import inside

OPTIONS = {
    "baseline": {},
    "no sharps zone": {"drop": ("Sharps bin",)},
    "memory": {"memory": .88},
    "hand": {"memory": .88, "contact": {"reach": .3}},
    "depth": {"memory": .88, "contact": {"reach": .3, "depth": .10}},
    "body": {"memory": .88, "contact": {"reach": .3, "body": .25}},
    "body+depth": {"memory": .88, "contact": {"reach": .3, "depth": .10, "body": .25}},
}
OPTIONS["trained"] = {"memory": .88, "measure": {"speed": .25, "band": .08, "equipment": .25}}
OPTIONS["with look"] = {"memory": .88, "measure": {**OPTIONS["trained"]["measure"], "look": .5}}
OPTIONS["with second opinion"] = {"memory": .88, "measure": {**OPTIONS["with look"]["measure"], "second": .35}}
OPTIONS["all, calibrated"] = {**OPTIONS["with second opinion"], "calibrate": True}
OPTIONS["with look, calibrated"] = {**OPTIONS["with look"], "calibrate": True}
OPTIONS["calibrated"] = {**OPTIONS["trained"], "calibrate": True}
OPTIONS["chosen"] = {"memory": .88, "measure": {"speed": .25, "band": .1, "equipment": .25, "look": .5, "second": .7},
                     "engine": {"exit_after": 1.5, "arrival": 1.5}}        # best of 144 on practice; all scored 0.51-0.64
OPTIONS["all"] = OPTIONS["body+depth"]


def usable(zones):
    """Practice zones were drawn for the first tests. The sharps bin was a mistake, and a supplies table is surroundings:
    auditors mark the procedure at the patient, not the reach for supplies."""
    return [{**z, "type": "surroundings"} if z["name"] == "Supplies" else z for z in zones if z["name"] != "Sharps bin"]


def alike(a, b):
    """Similarity of two clothing signatures: the chest if both show it, else the thighs."""
    for part in (slice(0, 96), slice(96, 192)):
        x, y = a[part], b[part]
        if x.any() and y.any():
            return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    return 0.0


class Person:
    def __init__(self, number, t):
        self.number, self.look, self.seen, self.since, self.pictures, self.in_bed = number, None, t, t, 0, 0

    def share(self):
        """Part of their time spent in a bed. Patients: nearly all. Staff lean over it now and then."""
        return self.in_bed / self.pictures if self.pictures else 0


class Memory:
    """Who is who. Links a new or returning tracker number to a known person, and notices when the tracker hands one
    person's number to another. Two ways to be recognised: clothing with a clear winner, or succession: one staff member
    vanished a moment ago, one appears now, and their clothing does not contradict it."""

    def __init__(self, needed, forget=120, lead=.03, moment=1.5, contradicts=.6):
        self.needed, self.forget, self.lead, self.moment, self.contradicts = needed, forget, lead, moment, contradicts
        self.people, self.who, self.recent, self.next = {}, {}, defaultdict(list), 1

    def known(self, t, look, taken, fresh, leaning):
        """The known person this is, or None."""
        # t is when this number first appeared: anyone seen after that was in view at the same time, so is someone else
        free = [q for q in self.people.values() if q.number not in taken and -.15 <= t - q.seen <= self.forget]
        if look is not None:
            ranked = sorted(((alike(look, q.look), q.number) for q in free if q.look is not None), reverse=True)
            if ranked and ranked[0][0] >= self.needed and (len(ranked) < 2 or ranked[0][0] - ranked[1][0] >= self.lead):
                return self.people[ranked[0][1]]
            gone = [q for q in free if t - q.seen <= self.moment and q.share() < .75 and q.pictures >= 5]
            if len(gone) == 1 and fresh == 1 and not leaning and (
                    gone[0].look is None or alike(look, gone[0].look) >= self.contradicts):
                return gone[0]
        return None

    def __call__(self, t, people, zones):
        present = {p["id"] for p in people}
        for raw in [r for r in self.who if r not in present]:       # gone: must be recognised again if it returns
            if t - self.who[raw].seen > 1:
                del self.who[raw]
                self.recent.pop(raw, None)
        out, beds = [], {}
        fresh = sum(p["id"] not in self.who or self.who[p["id"]].pictures < 12 and self.who[p["id"]].share() < .75 for p in people)
        for p in people:
            raw, recent = p["id"], self.recent[p["id"]]
            if p["look"] is not None and p["look"][:96].any():
                recent.append(p["look"])
                del recent[:-8]
            look = np.mean(recent, axis=0) if len(recent) >= 4 else None
            person, new = self.who.get(raw), raw not in self.who
            if person and look is not None and person.look is not None and alike(look, person.look) < .7:
                person, new = None, True                            # the number now sits on someone else
            if new or (person.look is None and look is not None):
                taken = {q.number for r, q in self.who.items() if r in present and r != raw}
                # succession counts from when this number first appeared, not from its first clear view
                since = person.since if person else t
                match = self.known(since, look, taken, fresh, person is not None and person.share() > .75)
                if match and match is not person:
                    if person:                                      # it had been given a number of its own meanwhile
                        match.pictures, match.in_bed = match.pictures + person.pictures, match.in_bed + person.in_bed
                        self.people.pop(person.number, None)
                    person = match
                elif person is None:
                    person = self.people[self.next] = Person(self.next, t)
                    self.next += 1
                self.who[raw] = person
            person.seen = t
            if look is not None:
                person.look = look if person.look is None else .97 * person.look + .03 * look
            torso = [p["kp"][i][:2] for i in (5, 6, 11, 12) if p["kp"][i][2] >= .5]
            if torso:
                centre = [sum(c) / len(torso) for c in zip(*torso)]
                person.pictures += 1
                bed = next((z["name"] for z in zones if z["type"] == "bed" and inside(centre, z["poly"])), None)
                person.in_bed += bed is not None
                if bed and person.share() > .75:
                    beds.setdefault(bed, []).append(person)
            out.append({**p, "raw": raw, "id": person.number, "role": "staff"})
        # one bed, one patient: whoever has been in it the most. Anyone else over it is staff leaning in
        patients = {max(them, key=lambda q: (round(q.share(), 1), q.in_bed)).number for them in beds.values()}
        for p in out:
            person = self.people[p["id"]]
            if p["id"] in patients or (person.share() > .75 and not any(person in them for them in beds.values())):
                p["role"] = "patient"
        return out


def calibrate(seen):
    """Each camera position gets its own cut-off, halfway between its low and high readings. Needs no labels: a ward camera
    learns it from its own first hours. With little variety in the readings the cut-off stays near the middle."""
    out = {}
    for view, levels in seen.items():
        low, high = np.percentile(levels, (10, 90))
        out[view] = float(np.clip((low + high) / 2, .35, .8)) if high - low > .25 else .55
    return out


class State:
    def __init__(self, options):
        self.o = options
        self.memory = Memory(options["memory"]) if "memory" in options else None
        self.model = options.get("model")
        self.seen, self.middle = defaultdict(list), options.get("middle", {})
        self.level, self.on, self.hand = defaultdict(lambda: np.zeros(2)), defaultdict(bool), {}
        self.outside = defaultdict(int)         # pictures each person was seen with their body outside every bed

    def people(self, row, zones):
        if "measured" in row:           # saved by evaluate.py, so settings can be compared quickly
            view = tuple(tuple(map(tuple, z["poly"])) for z in zones)
            return [p if "hands" not in p or p.get("role") == "patient" else
                    {**p, "touch": self.judge(p["id"], p["hands"], zones, view, p.get("seen"))} for p in row["measured"]]
        people = self.memory(row["t"], row["people"], zones) if self.memory else row["people"]
        if not {"contact", "measure"} & set(self.o):
            return people
        patients = []
        for k, p in enumerate(people, 1):
            torso = [p["kp"][i][:2] for i in (5, 6, 11, 12) if p["kp"][i][2] >= .5]
            in_bed = torso and any(z["type"] == "bed" and inside([sum(c) / len(torso) for c in zip(*torso)], z["poly"]) for z in zones)
            self.outside[p["id"]] += bool(torso) and not in_bed
            if p["role"] == "patient" if "role" in p else in_bed and self.outside[p["id"]] < 10:
                patients.append(k)
        if "measure" in self.o:
            view = tuple(tuple(map(tuple, z["poly"])) for z in zones)      # same zones = same camera position
            out = []
            for k, p in enumerate(people, 1):
                hands = {} if k in patients else measure(p, k, zones, patients, row["depth"], row["who"])
                q = {**p, "hands": hands}
                if self.model is not None and k not in patients:
                    q["touch"] = self.judge(p["id"], hands, zones, view, None)
                out.append(q)
            return out
        return [p if k in patients else {**p, "touch": touching(
            p, k, people, zones, patients, row["depth"], row["who"], self.o["contact"])} for k, p in enumerate(people, 1)]

    def judge(self, person, hands, zones, view, seen):
        """Zones this person touches, from the trained model, steadied over time so one bad picture does not count."""
        s, zones = self.o["measure"], [z for z in zones if z["type"] != "sanitiser"]
        before = self.level[person]
        if hands:
            p = self.model.predict_proba(np.array([x for x, _ in hands.values()]))
            c = list(self.model.classes_)
            near = np.array([max(x[:3]) > NEAR for x, _ in hands.values()])
            best = int(np.argmax((1 - p[:, c.index("N")]) * near))
            now = np.array([p[best, c.index("P")], p[best, c.index("S")]]) * near[best]
            look, asked = seen or (None, None)
            if look is not None and s.get("look") and now.sum() > 0:
                odds = lambda q: np.log(np.clip(q, .02, .98) / (1 - np.clip(q, .02, .98)))
                total = .75 * (odds(now.sum()) + odds(look)) + (s.get("second", 0) * odds(asked) if asked is not None else 0)
                now = now / now.sum() / (1 + np.exp(-total))
            self.hand[person] = [hand for _, hand in hands.values()][best]
        elif person in self.hand:
            now = before * .97                          # hidden hands: slowly forget
        else:
            return {}
        self.level[person] = level = (1 - s["speed"]) * before + s["speed"] * now
        self.seen[view].append(float(level.sum()))
        middle = self.middle.get(view, .5)
        on = level.sum() > middle + (-s["band"] if self.on[person] else s["band"])
        self.on[person] = on
        if not on:
            return {}
        hand, out = self.hand[person], {}
        size = .08                                      # about a hand's reach, in picture widths
        around = lambda kinds: sorted((-cv2.pointPolygonTest(np.float32(z["poly"]), (float(hand[0]), float(hand[1])), True), z["name"])
                                    for z in zones if z["type"] in kinds)
        for gap, name in around(("fluid", "tray")):
            if gap < size * s["equipment"]:
                out[name] = hand
        first = "bed" if level[0] >= level[1] else "surroundings"
        options = around((first,))                        # no such zone drawn here: not a touch that matters
        if options:
            out[options[0][1]] = hand
        return out

    def filter(self, reports, rows):
        return reports
