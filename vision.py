"""Camera side: people, wrists and held items from a frame, and bed outlines for zone setup."""
import threading
import time
from math import dist

from paths import HERE, WEIGHTS  # first: sets cache folders

import cv2
import numpy as np
from ultralytics import YOLO

BED = 59                     # COCO class
ITEMS = WEIGHTS / "items.pt"  # made by train_items.py; moment 2 stays off without it
ASEPTIC = {"gloves", "syringe"}


class Camera:
    """Latest frame from a file, webcam number or stream URL, at real-time speed."""

    def __init__(self, source):
        self.source = int(source) if str(source).isdigit() else source
        self.is_file = isinstance(self.source, str) and "://" not in self.source
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open video source: {source}")
        self.began, self.frame, self.frame_time, self.ended = time.monotonic(), None, None, False
        if not self.is_file:
            threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        while not self.ended:
            ok, frame = self.cap.read()
            if ok:
                self.frame, self.frame_time = frame, time.monotonic() - self.began
            else:                       # Wi-Fi dropout: keep trying
                time.sleep(2)
                self.cap.release()
                self.cap = cv2.VideoCapture(self.source)

    def read(self):
        """(seconds, frame), or None when a file has ended. Blocks until a new frame."""
        if self.is_file:
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
            while True:                 # skip frames if processing is slower than the video
                if not self.cap.grab():
                    self.ended = True
                    return None
                t = self.cap.get(cv2.CAP_PROP_POS_FRAMES) / fps
                if t >= time.monotonic() - self.began:
                    break
            time.sleep(max(0, t - (time.monotonic() - self.began)))
            return t, self.cap.retrieve()[1]
        last = getattr(self, "_last", None)
        while self.frame_time is None or self.frame_time == last:
            time.sleep(.005)
        self._last = self.frame_time
        return self.frame_time, self.frame


class Vision:
    def __init__(self):
        self.pose = YOLO(WEIGHTS / "yolo11s-pose.pt")   # MVOR: finds 91% of visible wrists, the n size 87%
        self.items = YOLO(ITEMS) if ITEMS.exists() else None
        for model in filter(None, (self.pose, self.items)):     # the first run takes seconds, so get it over with
            model.predict(np.zeros((540, 960, 3), np.uint8), verbose=False)

    def people(self, frame):
        h, w = frame.shape[:2]
        r = self.pose.track(frame, persist=True, tracker=str(HERE / "tracker.yaml"), conf=0.1, verbose=False)[0]
        if r.boxes.id is None:
            return []
        out = []
        for tid, kp in zip(r.boxes.id.int().tolist(), r.keypoints.data.cpu().numpy()):
            out.append({"id": tid, "kp": [[float(x / w), float(y / w), float(c)] for x, y, c in kp], "items": []})
        if self.items:
            self._held_items(frame, w, out)
        return out

    def _held_items(self, frame, w, people):
        kps = [[(x * w, y * w, c) for x, y, c in p["kp"]] for p in people]
        found = list(wrist_crops(frame, kps))
        if found:
            crops, owners = zip(*found)
            for i, r in zip(owners, self.items.predict(list(crops), imgsz=320, conf=.5, verbose=False)):
                names = {r.names[int(c)].lower() for c in r.boxes.cls}
                people[i]["items"] = sorted(set(people[i]["items"]) | (names & ASEPTIC))


def signature(frame, person):
    """Clothing colours as a unit vector: a hue and lightness histogram of the chest and of the thighs. None if hidden."""
    h, w = frame.shape[:2]
    parts = []
    for top, bottom in (((5, 6), (11, 12)), ((11, 12), (13, 14))):
        points = [person["kp"][i] for i in (*top, *bottom)]
        if min(p[2] for p in points) < .5:
            parts.append(np.zeros(96, np.float32))
            continue
        xs, ys = [p[0] * w for p in points], [p[1] * w for p in points]
        pad = max(2, .15 * (max(ys) - min(ys)))
        crop = frame[int(max(0, min(ys))):int(max(ys) + 1), int(max(0, min(xs) - pad)):int(max(xs) + pad)]
        if crop.size < 300:
            parts.append(np.zeros(96, np.float32))
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 3, 4], [0, 180, 0, 256, 0, 256]).ravel()
        parts.append(np.sqrt(hist / hist.sum()).astype(np.float32))
    v = np.concatenate(parts)
    return v / np.linalg.norm(v) if v.any() else None


def blur_faces(frame, people):
    """Copy of the frame with the head of every tracked person blurred."""
    out, w = frame.copy(), frame.shape[1]
    for p in people:
        head = [(x * w, y * w) for x, y, c in p["kp"][:5] if c >= .2]
        if not head:
            continue
        x, y = np.mean(head, axis=0)
        size = max(dist(p["kp"][5][:2], p["kp"][6][:2]) * w * .6, *(1.8 * dist((x, y), h) for h in head), .02 * w)
        x1, y1, x2, y2 = (int(max(0, v)) for v in (x - size, y - size, x + size, y + size))
        face = out[y1:y2, x1:x2]
        if face.size:
            tiny = cv2.resize(face, (6, 6), interpolation=cv2.INTER_AREA)
            out[y1:y2, x1:x2] = cv2.resize(tiny, face.shape[1::-1])
    return out


def wrist_crops(frame, kps):
    """Yields (square picture around a visible wrist, index of the person), from pixel keypoints."""
    for i, kp in enumerate(kps):
        if not len(kp):
            continue
        size = max(dist(kp[5][:2], kp[6][:2]), dist(kp[5][:2], kp[11][:2]) / 2, .03 * frame.shape[1])
        for x, y, c in (kp[9], kp[10]):
            crop = frame[int(max(0, y - size)):int(max(0, y + size)), int(max(0, x - size)):int(max(0, x + size))]
            if c >= .5 and crop.size:
                yield crop, i


_seg, _seg_lock = None, threading.Lock()


def find_beds(frame):
    """Simplified outline of each bed, in frame-width units."""
    global _seg
    with _seg_lock:
        _seg = _seg or YOLO(WEIGHTS / "yolo11m-seg.pt")  # setup only, so accuracy beats speed
        r = _seg.predict(frame, classes=[BED], conf=.25, retina_masks=True, verbose=False)[0]
    beds = []
    for outline in (r.masks.xy if r.masks else []):
        if len(outline) < 3:
            continue
        hull = cv2.convexHull(outline.astype(np.float32))
        poly = cv2.approxPolyDP(hull, .03 * cv2.arcLength(hull, True), True)[:, 0]
        if len(poly) >= 3:
            beds.append((poly / frame.shape[1]).tolist())
    return beds


def overlap(a, b):
    """Intersection over union of two polygons in frame-width units."""
    masks = []
    for poly in (a, b):
        m = np.zeros((500, 500), np.uint8)
        cv2.fillPoly(m, [np.int32(np.array(poly) * 500)], 1)
        masks.append(m)
    union = (masks[0] | masks[1]).sum()
    return float((masks[0] & masks[1]).sum() / union) if union else 0.0
