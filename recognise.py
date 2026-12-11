"""From what the models see to what people do: who is who, and what their hands are touching.

For each picture: Memory (who is this?), then Touch (how likely is each kind of contact?), then Steady (which contact is it,
over time?). Memory and Steady each wait a moment for more evidence, so answers come about 3 s late and are rarely revised.
"""
from collections import defaultdict, deque

import cv2
import numpy as np

from contact import NEAR, measure
from engine import inside

KINDS = "PSN"       # hands on the patient or attached equipment, on the surroundings, on neither


def alike(a, b):
    """Similarity of two clothing signatures (vision.signature): the chest if both show it, else the thighs."""
    for part in (slice(0, 96), slice(96, 192)):
        x, y = a[part], b[part]
        if x.any() and y.any():
            return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    return 0.0


class Person:
    def __init__(self, number, t):
        self.number, self.clothes, self.since, self.seen, self.pictures, self.in_bed = number, None, t, t, 0, 0

    def share(self):
        """Part of their time spent in a bed. Patients: nearly all. Staff lean over it now and then."""
        return self.in_bed / self.pictures if self.pictures else 0


class Memory:
    """Who is who. A new tracker number gets `wait` seconds to be recognised as somebody already known:
    by clothing, with a clear winner; or by succession: one staff member vanished a moment ago, one appears now, and their
    clothing does not contradict it. People seen at the same time are never the same person."""

    def __init__(self, sure=.88, lead=.03, wait=1.5, forget=120):
        self.sure, self.lead, self.wait, self.forget = sure, lead, wait, forget
        self.people, self.who, self.recent, self.next = {}, {}, defaultdict(list), 1
        self.same = {}                      # number given up -> the number it turned out to be
        self.beds = defaultdict(set)        # bed, in one camera position -> numbers seen over it

    def __call__(self, t, people, zones):
        """Adds "raw" (tracker number) and "id" (person) to each person. Use settle() on it `wait` seconds later."""
        present = {p["id"] for p in people}
        for raw in [r for r, q in self.who.items() if r not in present and t - q.seen > 1]:
            del self.who[raw]
            self.recent.pop(raw, None)
        clothes = {}
        for p in people:
            recent = self.recent[p["id"]]
            if p["clothes"] is not None and p["clothes"][:96].any():
                recent.append(p["clothes"])
                del recent[:-8]
            clothes[p["id"]] = now = np.mean(recent, axis=0) if len(recent) >= 4 else None
            person = self.who.get(p["id"])
            if person and now is not None and person.clothes is not None and alike(now, person.clothes) < .7:
                del self.who[p["id"]]       # the tracker's number now sits on someone else
        out = []
        for p in people:
            raw, now, person = p["id"], clothes[p["id"]], self.who.get(p["id"])
            if person is None:
                person = self.who[raw] = self.people[self.next] = Person(self.next, t)
                self.next += 1
            if t - person.since <= self.wait and now is not None:
                known = self.recognised(person, now, present - {raw}, zones)
                if known:
                    known.pictures, known.in_bed = known.pictures + person.pictures, known.in_bed + person.in_bed
                    del self.people[person.number]
                    self.same[person.number] = known.number
                    for numbers in self.beds.values():
                        if person.number in numbers:
                            numbers.discard(person.number)
                            numbers.add(known.number)
                    person = self.who[raw] = known
            person.seen = t
            if now is not None:
                person.clothes = now if person.clothes is None else .97 * person.clothes + .03 * now
            torso = [p["kp"][i][:2] for i in (5, 6, 11, 12) if p["kp"][i][2] >= .5]
            if torso:
                centre = [sum(c) / len(torso) for c in zip(*torso)]
                person.pictures += 1
                for bed, poly in beds_in(zones):
                    if inside(centre, poly):
                        person.in_bed += 1
                        self.beds[bed].add(person.number)
                        break
            out.append({**p, "raw": raw, "id": person.number})
        return out

    def recognised(self, person, clothes, others, zones):
        taken = {self.who[r].number for r in others if r in self.who}
        free = [q for q in self.people.values() if q is not person and q.number not in taken
                and -.15 <= person.since - q.seen <= self.forget]
        ranked = sorted(((alike(clothes, q.clothes), q.number) for q in free if q.clothes is not None), reverse=True)
        if ranked and ranked[0][0] >= self.sure and (len(ranked) < 2 or ranked[0][0] - ranked[1][0] >= self.lead):
            return self.people[ranked[0][1]]
        patients = self.patients(zones)
        for q in free:              # a patient whose outline broke up: in their own bed, less certainty is enough
            if q.number in patients and person.share() > .75 and q.clothes is not None and alike(clothes, q.clothes) >= .8:
                return q
        gone = [q for q in free if person.since - q.seen <= self.wait and q.number not in patients
                and q.share() < .75 and q.pictures >= 5]
        new = [r for r in others if r in self.who and person.since - .5 <= self.who[r].since and self.who[r].share() < .75]
        leaning = person.share() > .75 and not (patients - {person.number}) & taken     # may be the patient coming back
        if len(gone) == 1 and not new and not leaning and (gone[0].clothes is None or alike(clothes, gone[0].clothes) >= .6):
            return gone[0]
        return None

    def patients(self, zones):
        """One bed, one patient: whoever has been in it the most, even while someone stands in front of them."""
        found = set()
        for bed, _ in beds_in(zones):
            them = [self.people[n] for n in self.beds[bed] if n in self.people and self.people[n].share() > .75]
            if them:
                found.add(max(them, key=lambda q: (round(q.share(), 1), q.in_bed)).number)
        return found

    def settle(self, people, zones):
        """Final numbers and roles for a picture from `wait` seconds ago."""
        patients, best = self.patients(zones), {}
        for p in people:
            number = p["id"]
            while number in self.same:
                number = self.same[number]
            clear = sum(k[2] for k in p["kp"])
            if number not in best or clear > best[number][0]:       # one person outlined twice: keep the clearer one
                best[number] = clear, {**p, "id": number, "role": "patient" if number in patients else "staff"}
        return [p for _, p in best.values()]


def beds_in(zones):
    """[(key, outline)] for each bed. The outline is part of the key, so a moved camera starts afresh."""
    return [((z["name"], tuple(map(tuple, z["poly"]))), z["poly"]) for z in zones if z["type"] == "bed"]


def odds(p):
    p = np.clip(p, .02, .98)
    return np.log(p / (1 - p))


def two_odds(patient, surroundings, neither):
    return odds(1 - neither), odds(patient / (patient + surroundings + 1e-6))


class Touch:
    """How likely a person's hands are on the patient, on the surroundings, or on neither. Three small trained models:
    hands (12 measurements of each hand), looks (what the image model sees) and mix (weighs those two and the second opinion)."""

    def __init__(self, hands, looks, mix):
        self.hands, self.looks, self.mix = hands, looks, mix

    def evidence(self, people):
        """The mix's 6 inputs for each person: touching, and patient rather than surroundings, according to each source.
        people: [(hands, seen, asked)], with hands = [12 numbers] for each hand near a zone, seen = the image model's 768
        numbers or None, asked = the second opinion's answer or None. A source with nothing to say gives 0."""
        out, last = np.zeros((len(people), 6)), np.cumsum([len(h) for h, _, _ in people])
        p = self.hands.predict_proba(np.concatenate([h for h, _, _ in people]))
        for i, (h, _, asked) in enumerate(people):
            mine = p[last[i] - len(h):last[i]]
            out[i, :2] = two_odds(*mine[mine[:, 2].argmin()])       # the hand most likely to be touching
            if asked:       # it also calls charts and tables "equipment"; attached equipment is where a zone is drawn for it
                attached = asked["equipment"] * (max(x[2] for x in h) > -.5)
                out[i, 4:] = two_odds(asked["patient"] + attached, asked["surroundings"] + asked["equipment"] - attached,
                                      asked["rubbing"] + asked["free"])
        looked = [i for i, (_, seen, _) in enumerate(people) if seen is not None]
        if looked:
            q = self.looks.predict_proba(np.array([people[i][1] for i in looked]))
            out[looked, 2:4] = [two_odds(*r) for r in q]
        return out

    def __call__(self, people):
        """Chances in the order of KINDS, one row per person."""
        return self.mix.predict_proba(self.evidence(people))


class Steady:
    """Decides what each person's hands are doing, looking `lag` seconds ahead, so one bad picture cannot start or end a
    contact. A change has to be worth it: `span` is how many seconds of pictures count as one independent look, `typical`
    is how long a contact or a pause usually lasts, `kind` how long people usually stay with the patient or with the
    surroundings before turning to the other."""

    def __init__(self, lag=1.5, span=.3, typical=8.0, kind=30.0):
        self.lag, self.span = lag, span
        self.rate = np.array([[0, 1 / kind, 1 / typical], [1 / kind, 0, 1 / typical], [.5 / typical, .5 / typical, 0]])
        self.rows, self.last = deque(), {}

    def __call__(self, row):
        """Takes a row whose staff have "chances"; returns rows from `lag` seconds ago whose staff also have "doing"."""
        t = row["t"]
        for p in row["people"]:
            if "chances" not in p:
                continue
            before = self.last.get(p["id"])
            if before is None or t - before["t"] > 30:
                p["score"], p["back"], p["before"] = np.log([.05, .05, .9]), None, None
            else:
                passed = t - before["t"]
                change = np.clip(1 - np.exp(-passed * self.rate), 1e-5, .3)
                total = before["score"][:, None] + np.where(np.eye(3, dtype=bool), np.log(1 - change.sum(1) + np.diag(change)), np.log(change))
                p["back"], p["before"] = total.argmax(0), before
                p["score"] = total.max(0) + np.log(np.clip(p["chances"], .02, .98)) * min(passed, .2) / self.span
                p["score"] -= p["score"].max()
            p["t"] = t
            self.last[p["id"]] = p
        self.rows.append(row)
        done = []
        while self.rows and t - self.rows[0]["t"] >= self.lag:
            old = self.rows.popleft()
            for p in old["people"]:
                if "score" in p:
                    entry = self.last[p["id"]]
                    state = int(entry["score"].argmax())
                    while entry is not p and entry["before"] is not None:
                        state, entry = int(entry["back"][state]), entry["before"]
                    p["doing"], p["before"] = KINDS[state], None    # older pictures are no longer needed
            done.append(old)
        return done


class Recogniser:
    """Feed it one picture at a time. Returns settled pictures from about 3 s earlier, ready for engine.update()."""

    def __init__(self, touch, memory=None, steady=None):
        self.touch, self.memory, self.steady = touch, memory or Memory(), steady or Steady()
        self.waiting, self.held, self.hand = deque(), {}, {}

    def __call__(self, row, zones):
        """row: t, people (kp, id, clothes), depth, who; and what is known so far in "seen" and "asked": {(t, raw): ...},
        which may still be filled in while the row waits."""
        row = {**row, "zones": zones, "people": self.memory(row["t"], row["people"], zones)}
        self.waiting.append(row)
        done = []
        while self.waiting and row["t"] - self.waiting[0]["t"] >= self.memory.wait:
            done += self.steady(self.judge(settled(self.memory, self.waiting.popleft())))
        return [self.contacts(r) for r in done]

    def judge(self, row):
        unsure = []
        for p in row["people"]:
            if p["role"] == "staff":
                hands = [x for x, _ in p["hands"].values() if near(x)]
                # hidden hands are no news; hands far from everything need no model
                p["chances"] = np.array([.01, .01, .98]) if p["hands"] else np.full(3, 1 / 3)
                opinions = self.latest("seen", row, p), self.latest("asked", row, p)
                if hands:
                    unsure.append((p, (hands, *opinions)))
        if unsure:
            for (p, _), chances in zip(unsure, self.touch([e for _, e in unsure])):
                p["chances"] = chances
        return row

    def latest(self, kind, row, p):
        """The image model and the second opinion look only now and then; an answer holds for 1.3 s."""
        new = row.get(kind, {}).get((row["t"], p["raw"]))
        if new is not None:
            self.held[kind, p["id"]] = row["t"], new
        when, what = self.held.get((kind, p["id"]), (-9, None))
        return what if row["t"] - when <= 1.3 else None

    def contacts(self, row):
        """Turns "doing" into the zones touched, for the engine."""
        zones = row["zones"]
        for p in row["people"]:
            if p.get("hands"):
                self.hand[p["id"]] = max(p["hands"].values(), key=lambda h: max(h[0][:3]))[1]
            if p["role"] == "staff":
                p["touch"] = touched(p.get("doing", "N"), self.hand.get(p["id"]), zones)
        return row


def near(x):
    """Is this hand close enough to anything that matters for the models to be asked?"""
    return max(x[:3]) > NEAR


def touched(doing, hand, zones):
    if doing == "N" or hand is None:
        return {}

    def closest(*kinds):
        return sorted((-cv2.pointPolygonTest(np.float32(z["poly"]), (float(hand[0]), float(hand[1])), True), z["name"])
                      for z in zones if z["type"] in kinds)
    if doing == "S":
        return {name: hand for _, name in closest("surroundings")[:1]}
    out = {name: hand for _, name in closest("bed")[:1]}
    out.update({name: hand for gap, name in closest("fluid", "tray") if gap < .02})     # within 2% of the picture's width
    return out


def settled(memory, row):
    """Final numbers and roles, then the 12 measurements of each staff hand."""
    people = memory.settle(row["people"], row["zones"])
    number = {p["raw"]: k for k, p in enumerate(row["people"], 1)}          # as used in the map of who is where
    patients = [number[p["raw"]] for p in people if p["role"] == "patient"]
    for p in people:
        p["hands"] = measure(p, number[p["raw"]], row["zones"], patients, row["depth"], row["who"]) if p["role"] == "staff" else {}
    return {**row, "people": people}
