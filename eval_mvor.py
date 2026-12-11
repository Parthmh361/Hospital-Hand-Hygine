"""python eval_mvor.py [model]: how well are people and wrists found from real ceiling cameras?

Needs data/mvor/mvor.zip and camma_mvor_2018.json (links in README). MVOR is licensed for non-commercial use.
"""
import json
import sys
import time
import zipfile
from collections import defaultdict
from math import dist

from paths import DATA, WEIGHTS  # first: sets cache folders

import cv2
import numpy as np
from ultralytics import YOLO

MIN_CONF = .5                       # same as engine.py
WRISTS = {8: 9, 9: 10}              # MVOR index -> COCO index


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


gt = json.loads((DATA / "mvor" / "camma_mvor_2018.json").read_text())
people = defaultdict(list)
for a in gt["annotations"]:
    people[a["image_id"]].append(a)
model = YOLO(WEIGHTS / (sys.argv[1] if len(sys.argv) > 1 else "yolo11n-pose.pt"))

n = defaultdict(int)
times = []
with zipfile.ZipFile(DATA / "mvor" / "mvor.zip") as z:
    files = {name.split("dataset/")[-1]: name for name in z.namelist() if "/color/" in name}
    for image in gt["images"]:
        frame = cv2.imdecode(np.frombuffer(z.read(files[image["file_name"]]), np.uint8), cv2.IMREAD_COLOR)
        began = time.perf_counter()
        r = model.predict(frame, conf=.25, verbose=False)[0]
        times.append(time.perf_counter() - began)
        boxes, kps = r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()
        free = set(range(len(boxes)))
        for a in people[image["id"]]:
            x, y, w, h = a["bbox"]
            n["people"] += 1
            best = max(free, key=lambda i: iou((x, y, x + w, y + h), boxes[i]), default=None)
            found = best is not None and iou((x, y, x + w, y + h), boxes[best]) >= .5
            if found:
                free.discard(best)
                n["people found"] += 1
            if a["only_bbox"]:
                continue
            points = [p for p in zip(*[iter(a["keypoints"])] * 3) if p[0] or p[1]]
            if not points:
                continue
            # correct = within 20% of the labelled skeleton's size, MVOR's own PCK@0.2 rule
            limit = .2 * (max(max(v) - min(v) for v in list(zip(*points))[:2]) + 1)
            for m, c in WRISTS.items():
                gx, gy, visible = a["keypoints"][3 * m:3 * m + 3]
                if not (gx or gy):
                    continue
                right = found and dist((gx, gy), kps[best][c][:2]) <= limit
                n["all wrists"] += 1
                n["all correct"] += right
                if visible != 2:        # 2 = visible in this view
                    continue
                n["wrists"] += 1
                if found and kps[best][c][2] >= MIN_CONF:
                    n["wrists reported"] += 1
                    n["wrists correct"] += right

print(f"people found     {n['people found']} of {n['people']} ({n['people found'] / n['people']:.0%})")
print(f"visible wrists found correctly  {n['wrists correct']} of {n['wrists']} ({n['wrists correct'] / n['wrists']:.0%})")
print(f"reported wrists that are right  {n['wrists correct'] / n['wrists reported']:.0%}")
print(f"MVOR's own measure (hidden wrists included)  {n['all correct'] / n['all wrists']:.0%}"
      "   published: openpose 45%, alphapose 65%")
print(f"speed            {1 / np.median(times):.0f} frames per second")
