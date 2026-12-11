"""Scripted mock ward: yields the same people data as vision.py, with known correct answers."""
from math import sin

FPS = 10
ASPECT = 9 / 16


def box(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


ZONES = [
    {"name": "Bed A", "type": "bed", "bed": "Bed A", "poly": box(.10, .10, .25, .34)},
    {"name": "Bed A area", "type": "surroundings", "bed": "Bed A", "poly": box(.04, .05, .31, .38)},
    {"name": "Urine bag A", "type": "fluid", "bed": "Bed A", "poly": box(.26, .28, .30, .33)},
    {"name": "Tray A", "type": "tray", "bed": "Bed A", "poly": box(.34, .02, .40, .08)},
    {"name": "Bed B", "type": "bed", "bed": "Bed B", "poly": box(.75, .10, .90, .34)},
    {"name": "Bed B area", "type": "surroundings", "bed": "Bed B", "poly": box(.69, .05, .96, .38)},
    {"name": "Sanitiser A", "type": "sanitiser", "bed": "", "poly": box(.42, .02, .58, .16)},
]
DOOR, MID, STATION = (.5, .50), (.5, .35), (.5, .12)
A, B = (.33, .22), (.67, .22)                       # where staff stand
PATIENT_A, TABLE_A, BAG_A, TRAY_A, PATIENT_B = (.2, .2), (.28, .12), (.28, .30), (.365, .05), (.8, .2)

# Steps: (action, seconds, where[, extra])
#   walk: move there | touch: stand still, hands there
#   rub: at the sanitiser, ending with the technique result | pocket: rub hands on the spot | gone: out of view
ENTER = [("walk", 2, DOOR), ("walk", 2, MID)]
RUB = [("walk", 2, STATION), ("rub", 22, STATION, True)]
EXIT = [("walk", 2, MID), ("walk", 2, DOOR), ("walk", 36, DOOR)]
TOUCH_A = [("walk", 2, A), ("touch", 6, PATIENT_A)]
TOUCH_B = [("walk", 2, B), ("touch", 6, PATIENT_B)]

SCENARIOS = {
    "correct visit": (ENTER + RUB + TOUCH_A + RUB + EXIT, [(1, "Bed A", "compliant"), (4, "Bed A", "compliant")]),
    "moment 1 missed": (ENTER + TOUCH_A + RUB + EXIT, [(1, "Bed A", "missed"), (4, "Bed A", "compliant")]),
    "moment 4 missed": (ENTER + RUB + TOUCH_A + EXIT, [(1, "Bed A", "compliant"), (4, "Bed A", "missed")]),
    "moment 5 missed": (ENTER + [("walk", 2, A), ("touch", 5, TABLE_A)] + EXIT, [(5, "Bed A", "missed")]),
    "bed to bed without a rub": (
        ENTER + RUB + TOUCH_A + [("walk", 3, MID)] + TOUCH_B + RUB + EXIT,
        [(1, "Bed A", "compliant"), (4, "Bed A", "missed"), (1, "Bed B", "missed"), (4, "Bed B", "compliant")]),
    "one rub between two beds": (
        ENTER + RUB + TOUCH_A + RUB + TOUCH_B + RUB + EXIT,
        [(1, "Bed A", "compliant"), (4, "Bed A", "compliant"), (1, "Bed B", "compliant"), (4, "Bed B", "compliant")]),
    "rub ends after the deadline": (
        ENTER + RUB + TOUCH_A + [("walk", 16, MID)] + RUB + EXIT,
        [(1, "Bed A", "compliant"), (4, "Bed A", "compliant")]),
    "failed rub does not count": (
        ENTER + [("walk", 2, STATION), ("rub", 12, STATION, False)] + TOUCH_A + RUB + EXIT,
        [(1, "Bed A", "missed"), (4, "Bed A", "compliant")]),
    "pocket rub": (
        ENTER + [("pocket", 23, MID)] + TOUCH_A + RUB + EXIT, [(1, "Bed A", "compliant"), (4, "Bed A", "compliant")]),
    "back to the same bed": (
        ENTER + RUB + TOUCH_A + [("walk", 5, MID)] + TOUCH_A + RUB + EXIT,
        [(1, "Bed A", "compliant"), (4, "Bed A", "compliant")]),
    "tray: rub, supplies, patient": (
        ENTER + RUB + [("walk", 2, A), ("touch", 3, TRAY_A), ("touch", 6, PATIENT_A)] + RUB + EXIT,
        [(1, "Bed A", "compliant"), (2, "Bed A", "compliant"), (4, "Bed A", "compliant")]),
    "tray: no rub before supplies": (
        ENTER + [("walk", 2, A), ("touch", 3, TRAY_A), ("touch", 6, PATIENT_A)] + RUB + EXIT,
        [(1, "Bed A", "missed"), (2, "Bed A", "missed"), (4, "Bed A", "compliant")]),
    "tray: patient, then supplies without a rub": (
        ENTER + RUB + TOUCH_A + [("touch", 3, TRAY_A), ("touch", 6, PATIENT_A)] + RUB + EXIT,
        [(1, "Bed A", "compliant"), (2, "Bed A", "missed"), (4, "Bed A", "compliant")]),
    "tray: patient, rub, then supplies": (
        ENTER + RUB + TOUCH_A + RUB + [("walk", 2, A), ("touch", 3, TRAY_A), ("touch", 6, PATIENT_A)] + RUB + EXIT,
        [(1, "Bed A", "compliant"), (4, "Bed A", "compliant"), (1, "Bed A", "compliant"), (2, "Bed A", "compliant"),
         (4, "Bed A", "compliant")]),
    "tray: hand only passes over": (ENTER + [("walk", 2, A), ("touch", .6, TRAY_A)] + EXIT, []),
    "moment 3 missed": (
        ENTER + [("walk", 2, A), ("touch", 4, BAG_A)] + EXIT,
        [(1, "Bed A", "missed"), (3, "Bed A", "missed"), (4, "Bed A", "missed")]),    # the bag is part of the patient
    "moment 3 compliant": (
        ENTER + [("walk", 2, A), ("touch", 4, BAG_A)] + RUB + EXIT,
        [(1, "Bed A", "missed"), (3, "Bed A", "compliant"), (4, "Bed A", "compliant")]),
    "rub starts in time, ends late": (
        ENTER + RUB + [("walk", 2, A), ("touch", 4, BAG_A), ("walk", 8, MID), ("pocket", 20, MID)] + EXIT,
        [(1, "Bed A", "compliant"), (3, "Bed A", "compliant"), (4, "Bed A", "compliant")]),
    "rub too late": (
        ENTER + RUB + [("walk", 2, A), ("touch", 4, BAG_A), ("walk", 20, MID), ("pocket", 20, MID)] + EXIT,
        [(1, "Bed A", "compliant"), (3, "Bed A", "missed"), (3, "Bed A", "late"), (4, "Bed A", "compliant")]),
    "leaves the picture before the limit": (
        ENTER + RUB + TOUCH_A + [("walk", 5, MID), ("gone", 40, MID)],
        [(1, "Bed A", "compliant"), (4, "Bed A", "unknown")]),
    "lost at the bed": (ENTER + RUB + TOUCH_A + [("gone", 10, A)], [(1, "Bed A", "compliant"), (None, "Bed A", "unknown")]),
    "first seen at the bed": (
        [("walk", 1.2, A), ("touch", 6, PATIENT_A)] + RUB + EXIT, [(1, "Bed A", "unknown"), (4, "Bed A", "compliant")]),
    "walk past the bed": (ENTER + [("walk", 3, A), ("walk", 3, MID)] + EXIT, []),
}


def skeleton(x, y, hands):
    """Upright person with the body centred on x, y and wrists at the two given points."""
    c = .95
    offsets = [(0, -.07), (-.005, -.075), (.005, -.075), (-.01, -.07), (.01, -.07), (-.02, -.045), (.02, -.045),
               None, None, None, None, (-.012, .01), (.012, .01), (-.012, .035), (.012, .035), (-.012, .06), (.012, .06)]
    kp = [[x + o[0], y + o[1], c] if o else [0, 0, c] for o in offsets]
    for side in (0, 1):
        wrist, shoulder = hands[side], kp[5 + side]
        kp[9 + side] = [*wrist, c]
        kp[7 + side] = [(wrist[0] + shoulder[0]) / 2, (wrist[1] + shoulder[1]) / 2, c]
    return kp


def lying(x, y):
    return [[x, y - .08 + dy, .9] for dy in
            (0, 0, 0, .01, .01, .03, .03, .06, .06, .09, .09, .09, .09, .13, .13, .16, .16)]


def play(script, track=1, patient_id=900):
    """Yields (t, people, rub result or None). A patient lies in Bed A throughout."""
    patient = {"id": patient_id, "kp": lying(.17, .2), "items": []}
    pos, t = script[0][2], 0.0
    for action, seconds, where, *extra in script:
        start, frames, began = pos, round(seconds * FPS), t
        for n in range(1, frames + 1):
            t += 1 / FPS
            rub = None
            if action in ("walk", "rub", "pocket"):
                f = n / frames if action == "walk" else 1
                pos = tuple(a + (b - a) * f for a, b in zip(start, where))
                x, y = pos
                hands = [(x - .022, y + .005), (x + .022, y + .005)]
                if action != "walk":
                    wiggle = .006 * sin(t * 9)
                    hands = [(x - .006, y - .02 + wiggle), (x + .006, y - .02 - wiggle)]
                if action == "rub" and n == frames:
                    rub = {"passed": extra[0], "seconds": seconds, "station": "Sanitiser A",
                           "missed_steps": [] if extra[0] else ["thumbs", "fingertips"]}
            else:
                hands = [where, (where[0] + .008, where[1])]
            people = [patient]
            if action != "gone":
                people.append({"id": track, "kp": skeleton(*pos, hands), "items": [],
                               "rubbing": began if action in ("rub", "pocket") else None})      # as sanitise.py reports it
            yield t, people, rub
