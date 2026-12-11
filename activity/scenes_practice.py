"""Practice scenes: zones (already drawn for the first tests) and every activity I could see, second by second.

Activity = (moment, film second it happens, True if the film's auditors marked it). Moments 1 and 2 happen when the hand
arrives, 3, 4 and 5 when it leaves. One leave can end several things; only the one the auditors name is listed, and the
scorer accepts the others (see evaluate.py). Labels are mine, from still pictures, so good to about a second.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent.parent / p) for p in ("", "fairtest")]
from demo_ward import SCENES as DEMO
from scenes import SCENES as FIRST_TEST

ACTIVITIES = {
    "004": [(5, 8.0, False), (2, 19.0, True), (3, 47.5, True), (5, 64.5, False)],
    "008": [(5, 10.0, True), (5, 30.0, True)],
    "009": [(5, 8.0, False), (5, 28.5, True)],
    "012": [(1, 22.5, True), (4, 57.0, True)],
    "019": [(1, 10.0, True), (4, 17.0, True), (1, 25.0, False), (5, 27.5, True), (2, 36.0, True), (3, 48.0, True),
            (4, 65.0, True)],
    "022": [(5, 7.0, False), (1, 16.5, True), (1, 25.0, True), (4, 48.0, True), (4, 55.5, True)],
    "023": [(2, 23.7, True)],
    "024": [(5, 11.0, True), (5, 39.0, True)],
    "030": [(4, 5.0, True), (1, 15.0, True), (3, 32.0, True)],
    "031": [(1, 15.5, True), (4, 29.5, True), (2, 46.0, True), (3, 70.0, True)],
    "033": [(2, 21.5, True), (3, 36.0, True)],
    "034": [(1, 10.0, True), (4, 21.5, False), (1, 26.0, False), (4, 33.5, True), (2, 51.0, True), (3, 77.0, True),
            (1, 96.0, True), (4, 105.0, True)],
}
VIEWS = {name: scene["views"] for name, scene in FIRST_TEST.items()} | {
    name: parts for name, parts, *_ in DEMO}

# What the hands do, for training: (from, to, P patient or attached equipment / S surroundings / N nothing[, L or R when two
# staff are in view: the left or right one]). Seconds I could not judge from the pictures are left out.
HANDS = {
    "004": [(1.5, 7, "S"), (8, 13.3, "N"), (14.2, 17, "S"), (18, 28.8, "P"), (47.5, 58.5, "N"), (60, 64, "S")],
    "008": [(1.5, 3, "S"), (8.5, 9.7, "S"), (10.2, 15, "N"), (17.2, 18.3, "S"), (28.3, 30, "S"), (30.8, 35, "N")],
    "009": [(3.5, 7.3, "S"), (8.3, 12, "N"), (20, 27.8, "S"), (29.5, 37, "N")],
    "012": [(2, 10.5, "N"), (17, 20, "N"), (23, 31.5, "P"), (33.5, 41.5, "N"), (43.2, 45.3, "P"), (46.5, 51, "N"),
            (52.3, 56, "P"), (57.5, 85, "N")],
    "019": [(5, 13.5, "S", "L"), (16.5, 24, "S", "L"), (28.3, 32.8, "N", "L"), (10.2, 15, "P", "R"), (18, 24, "N", "R"),
            (25.5, 32.5, "P", "R"), (34.5, 41.5, "P"), (50, 59.5, "S"), (66.5, 72, "N")],
    "022": [(9.5, 13.8, "N"), (25.2, 30.5, "P", "L"), (25.2, 33.5, "P", "R"), (38, 44, "N", "L"), (49.3, 53, "N", "L"),
            (57, 60.3, "N")],
    "023": [(5.2, 9.4, "N"), (9.9, 12, "N"), (24, 42, "P")],
    "024": [(1.8, 2.9, "S"), (9.9, 10.9, "S"), (11.8, 17.4, "N"), (18.7, 20.3, "S"), (36.8, 38.8, "S"), (39.8, 44, "N")],
    "030": [(1.4, 4.4, "P"), (5.3, 14, "N"), (15, 26.5, "P"), (28.8, 31, "P"), (32.5, 40, "N")],
    "031": [(2, 9.3, "N"), (10.3, 14.3, "S"), (15.5, 28.8, "P"), (38.2, 44.3, "N"), (46.5, 64, "P"), (69, 78, "N")],
    "033": [(1.5, 19.5, "N"), (21.5, 23.6, "P"), (37, 46, "N")],
    "034": [(1.2, 8, "N"), (22, 24.5, "N"), (25.8, 27.8, "P"), (36, 47.5, "N"), (50.5, 76.3, "P"), (78, 81, "S"),
            (82.5, 92.5, "N"), (97, 104, "P"), (106, 115, "N")],
}
