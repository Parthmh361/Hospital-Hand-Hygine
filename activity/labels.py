"""Every contact I could see in the practice scenes, in the same form as labels_unseen.py, and what follows from them."""
from labels_unseen import LABELS as UNSEEN

LABELS = {
    "004": {"nurse": [(1.6, 6.4, "S"), (9.6, 13.2, "R"), (13.7, 15.4, "S"), (16.2, 18, "N"), (19, 29.3, "P"), (47.6, 49, "N"),
                      (49.4, 54.3, "R"), (56.2, 59.3, "N"), (60, 64.4, "S"), (65, 66, "N")]},
    "008": {"nurse": [(1.9, 9.6, "S"), (10.3, 16.4, "R"), (17.1, 29.8, "S"), (30.4, 35.4, "R")]},
    "009": {"attendant": [(3.7, 5.5, "S"), (8, 12.7, "R"), (15.8, 17, "S"), (20.2, 27.8, "S"), (28.4, 31.2, "N"), (32.4, 37.7, "R")]},
    "012": {"radiographer": [(1.6, 14.8, "N"), (17, 20.4, "R"), (20.8, 22.4, "N"), (23, 32.3, "P"), (33, 42.2, "N"),
                             (52.3, 55.5, "P"), (56.3, 86, "N")]},
    "019": {"man": [(2, 2.9, "S", .2), (3, 9.6, "S", .34), (9.8, 15.6, "S", .22), (16, 26, "S", .34), (27.8, 32.6, "R", .3)],
            "woman": [(4.9, 7.4, "S", .68), (10, 16.2, "P", .74), (18, 22.6, "R", .72), (25, 32.6, "P", .76), (33.4, 42.3, "P"),
                      (49, 60.4, "S"), (61, 64, "N"), (67.9, 72.6, "R")]},
    "022": {"left": [(1.8, 3.6, "S", .2), (5, 7, "N", .17), (25.2, 30.4, "P", .2), (38, 44.4, "N", .2), (48.9, 53.4, "R", .32)],
            "right": [(2.8, 4.6, "S", .37), (5, 6.8, "N", .4), (9.9, 13.6, "R"), (25.2, 34.3, "P", .7), (41, 44.4, "N", .72),
                      (54.9, 55.7, "N"), (56.8, 60.6, "R")]},
    "023": {"nurse": [(1, 1.6, "N"), (9.9, 10.6, "N"), (11.8, 12.9, "N"), (21.6, 22.7, "N"), (23.8, 42.7, "P")]},
    "024": {"nurse": [(1.9, 11.4, "S"), (12, 17.5, "N"), (18.4, 38.7, "S"), (39.4, 44.6, "N")]},
    "030": {"nurse": [(1.4, 3.5, "P"), (4.1, 5, "N"), (5.4, 14.2, "R"), (15, 26.6, "P"), (28.9, 31.2, "P"), (31.9, 33, "N"),
                      (33.4, 40.5, "R")]},
    "031": {"nurse": [(2, 4, "N"), (4.4, 9.7, "R"), (10.1, 13.6, "S"), (15.4, 23.7, "P"), (30.2, 31.3, "N"), (38.6, 43.8, "R"),
                      (46, 68.6, "P"), (72.4, 78.7, "R")]},
    "033": {"nurse": [(1, 4.6, "R"), (5, 21.2, "N"), (22.4, 34.5, "P"), (36.2, 37.6, "N"), (38, 46.4, "R")]},
    "034": {"nurse": [(1, 6.8, "R"), (11, 17.2, "P"), (22.2, 24.7, "R"), (25.7, 34.2, "P"), (36, 47, "R"), (51, 71.5, "P"),
                      (73.2, 76.6, "P"), (82, 84.6, "N"), (85.2, 92.7, "R"), (96.3, 104.4, "P"), (106.2, 115.6, "R"), (120, 122, "N")]},
} | UNSEEN


def person_at(row, where):
    """The staff member a label is about: the one standing there, or else the one taking up most of the picture."""
    staff = [p for p in row["people"] if p["role"] == "staff"]
    if where:
        middle = lambda p: (p["kp"][5][0] + p["kp"][6][0]) / 2
        return min((p for p in staff if abs(middle(p) - where[0]) < .15), key=lambda p: abs(middle(p) - where[0]), default=None)
    return max(staff, key=lambda p: max(k[1] for k in p["kp"]) - min(k[1] for k in p["kp"]), default=None)


def changes(scene, pause=5):
    """What a perfect system would report: [(kind, earliest, latest, person)] in film seconds. kind = "arrive" (hands reach
    the patient), "leave" (hands leave after touching the patient) or "leave things" (after touching only surroundings).
    Hands lifted for less than `pause` seconds without a rub have not left. Contact already under way at the start has no arrival."""
    out = []
    for person, spans in LABELS[scene].items():
        visits = []
        for k, (a, b, what, *_) in enumerate(spans):
            if what not in "PS":
                continue
            rubbed = visits and any(w == "R" for x, y, w, *_ in spans if visits[-1][-1][1] <= x and y <= a)
            before = spans[k - 1][1] if k else None
            if visits and a - visits[-1][-1][1] < pause and not rubbed:
                visits[-1].append((a, b, what, before))
            else:
                visits.append([(a, b, what, before)])
        for visit in visits:
            first = next((c for c in visit if c[2] == "P"), None)
            if first and first[3] is not None:
                out.append(("arrive", first[3], first[0], person))
            end = visit[-1][1]
            after = next((s[0] for s in spans if s[0] >= end), None)
            if after is not None:
                out.append(("leave" if first else "leave things", end, after, person))
    return out


def unsure(scene, t):
    """No label covers this moment for somebody in the scene."""
    return any(not any(a - 1 <= t <= b + 1 for a, b, *_ in spans) for spans in LABELS[scene].values())


if __name__ == "__main__":
    LABELS["test"] = {"a": [(0, 2, "N"), (3, 5, "P"), (6, 7, "N"), (8, 9, "S"), (10, 14, "R"), (14.5, 16, "P"), (17, 20, "N")]}
    assert changes("test") == [("arrive", 2, 3, "a"), ("leave", 9, 10, "a"), ("arrive", 14, 14.5, "a"), ("leave", 16, 17, "a")]
    assert all(a < b for s in LABELS.values() for spans in s.values() for a, b, *_ in spans)
    print("labels ok")
