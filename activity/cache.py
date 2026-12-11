"""python activity/cache.py SET, then with "look", then with "ask": everything the models see in each scene, saved once so
methods can be compared quickly. Saves in data/activity:
  SCENE.pkl   one row per 0.1 s: people (keypoints, tracker number, clothing), a small depth map, a small map of who is where
  SCENE.look  what the image model sees around each person's hands
  SCENE.vlm   the second opinion's answers
"""
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from paths import DATA, WEIGHTS  # first: sets cache folders
import cv2
import scenes_film as film
from contact import Depth, person_map
from look import Look, view_of
from ultralytics import YOLO
from verify import SecondOpinion
from vision import Vision, signature

X1, Y1, X2, Y2, STEP = 528, 320, 1680, 968, .1


def build(name, vision, depth, seg):
    video, rows, i, due = cv2.VideoCapture(str(DATA / "films" / "self" / f"{name}.mp4")), [], 0, 1.0
    fps = video.get(cv2.CAP_PROP_FPS)
    if getattr(vision.pose.predictor, "trackers", None):
        vision.pose.predictor.trackers[0].reset()
    while video.grab():
        t, i = i / fps, i + 1
        if t < due:
            continue
        due = t + STEP - 1e-6
        frame = video.retrieve()[1][Y1:Y2, X1:X2]
        if frame.mean() < 25:           # fade to black
            continue
        people = vision.people(frame)
        for p in people:
            p["look"] = signature(frame, p)
        rows.append({"t": round(t, 2), "people": people, "depth": depth(frame), "who": person_map(seg, frame, people)})
    return rows


def pictures(scene):
    """(row, frame) every 0.4 s of a settled scene."""
    video, n, due = cv2.VideoCapture(str(DATA / "films" / "self" / f"{scene}.mp4")), -1, 0
    fps = video.get(cv2.CAP_PROP_FPS)
    for row in film.settle_all(scene):
        if row["film"] < due:
            continue
        due = row["film"] + .39
        while n < round(row["film"] * fps):
            video.grab()
            n += 1
        yield row, video.retrieve()[1][Y1:Y2, X1:X2]


def looks(scene, look):
    """{(film time, tracker number): what the image model sees around this person's hands, 768 numbers}"""
    keys, batch = [], []
    for row, frame in pictures(scene):
        for p in row["people"]:
            view = view_of(frame, p)
            if view is not None:
                keys.append((row["film"], p["raw"]))
                batch.append(view)
    return dict(zip(keys, (v for i in range(0, len(batch), 64) for v in look(batch[i:i + 64]))))


def answers(scene, second):
    """{(film time, tracker number): the second opinion's answer}, every 0.8 s for staff with a hand in view."""
    return {(row["film"], p["raw"]): second.ask(frame, p) for i, (row, frame) in enumerate(pictures(scene)) if i % 2 == 0
            for p in row["people"] if p["hands"]}


if __name__ == "__main__":
    out, scenes = DATA / "activity", film.SPLIT[sys.argv[1]]
    out.mkdir(exist_ok=True)
    if sys.argv[2:] == ["look"]:
        tool, work, ending = Look(), looks, "look"
    elif sys.argv[2:] == ["ask"]:
        tool, work, ending = SecondOpinion(), answers, "vlm"
    else:
        vision, depth, seg = Vision(), Depth(), YOLO(WEIGHTS / "yolo11s-seg.pt")
        vision.items = None
        tool, work, ending = None, lambda scene, _: build(scene, vision, depth, seg), "pkl"
    for scene in scenes:
        began, found = time.time(), work(scene, tool)
        (out / f"{scene}.{ending}").write_bytes(pickle.dumps(found))
        print(scene, len(found), ending, f"{time.time() - began:.0f} s", flush=True)
