"""python activity/ceiling.py: does the touch test hold up from real ceiling cameras?

98 staff in MVOR operating-room pictures, labelled by eye as touching the patient or not; unclear ones were left out. The
patient's labelled box stands in for the bed zone. MVOR is licensed for non-commercial use: testing only.
"""
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from paths import DATA, WEIGHTS  # first: sets cache folders
import cv2
import methods
import numpy as np
from contact import Depth, person_map, touching
from engine import inside
from ultralytics import YOLO


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def corners(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def samples():
    """Yields (frame, people, patient numbers, zones, depth, who, index of the labelled person or None, touching)."""
    labels = json.loads((HERE / "ceiling_labels.json").read_text())
    notes = json.loads((DATA / "mvor" / "camma_mvor_2018.json").read_text())["annotations"]
    pose, seg, depth, done = YOLO(WEIGHTS / "yolo11s-pose.pt"), YOLO(WEIGHTS / "yolo11s-seg.pt"), Depth(), {}
    with zipfile.ZipFile(DATA / "mvor" / "mvor.zip") as z:
        files = {n.split("dataset/")[-1]: n for n in z.namelist() if "/color/" in n}
        for label in labels:
            if label["file"] not in done:
                frame = cv2.imdecode(np.frombuffer(z.read(files[label["file"]]), np.uint8), 1)
                h, w = frame.shape[:2]
                r = pose.predict(frame, conf=.25, verbose=False)[0]
                boxes = r.boxes.xyxy.cpu().numpy()
                people = [{"id": i, "kp": [[float(x / w), float(y / w), float(c)] for x, y, c in kp]}
                          for i, kp in enumerate(r.keypoints.data.cpu().numpy())]
                beds = [corners(a["bbox"]) for a in notes if a["image_id"] == label["image_id"] and a["person_role"] == "patient"]
                zones = [{"name": f"Bed {i}", "type": "bed", "bed": f"Bed {i}", "poly": [
                    [a / w, b / w], [c / w, b / w], [c / w, d / w], [a / w, d / w]]} for i, (a, b, c, d) in enumerate(beds)]
                patients = [k for k, box in enumerate(boxes, 1) if any(iou(box, b) > .5 for b in beds)]
                done[label["file"]] = frame, people, patients, zones, depth(frame), person_map(seg, frame, people), boxes
            *rest, boxes = done[label["file"]]
            match = max(range(len(boxes)), key=lambda i: iou(boxes[i], corners(label["box"])), default=None)
            if match is None or iou(boxes[match], corners(label["box"])) < .4 or match + 1 in rest[2]:
                match = None
            yield *rest, match, label["touching"]


if __name__ == "__main__":
    data = list(samples())
    print(len(data), "staff,", sum(d[-1] for d in data), "touching the patient;", sum(d[-2] is None for d in data), "not found at all")
    tests = {"wrist in zone": None, **{k: v["contact"] for k, v in methods.OPTIONS.items() if "contact" in v}}
    for name, s in tests.items():
        hit = false = 0
        for frame, people, patients, zones, depth, who, i, truth in data:
            if i is None:
                said = False
            elif s is None:
                said = any(people[i]["kp"][w][2] >= .5 and inside(people[i]["kp"][w][:2], z["poly"]) for w in (9, 10) for z in zones)
            else:
                said = bool(touching(people[i], i + 1, people, zones, patients, depth, who, s))
            hit += said and truth
            false += said and not truth
        real = sum(d[-1] for d in data)
        print(f"{name:14} touches found {hit} of {real} ({hit / real:.0%}), false {false} of {len(data) - real} "
              f"({false / (len(data) - real):.0%}), right overall {(hit + len(data) - real - false) / len(data):.0%}")
