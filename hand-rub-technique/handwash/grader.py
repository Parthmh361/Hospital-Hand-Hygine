"""Real-time grading of one camera: frames in at 10 fps, live state and results out. Keeps no video."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .coach import final_faults, live_faults, next_step
from .extract import FPS, WORK_H, Backbone, crop, crop_side, track
from .labels import CLASSES, STEPS
from .scoring import Calibration, RubResult, Rules, decode_detail, grade, smooth
from .sources import ROOT
from .train import load_model, members, model_name, predict

# How strict grading is. min_step: seconds a step needs in total. scale: share of the calibrated confidence
# cut-off. second: a step also counts where it is at least this likely while another step is first choice
# (on a new camera the right step is often a close second). active: how sure the model must be that the hands
# are rubbing. hands: time with hands in view also counts as rubbing (on a new camera the rubbing check failed:
# 3-15 s counted in rubs of 40 s and more). min_run: shorter flickers are dropped.
LEVELS = {
    "easy":        dict(min_step=0.5, scale=0.0, second=0.2, active=0.25, hands=True, min_run=0.2),
    "easy_medium": dict(min_step=1.0, scale=0.3, second=None, active=0.5, hands=False, min_run=0.4),
    "medium":      dict(min_step=1.2, scale=0.6, second=None, active=0.5, hands=False, min_run=0.4),
    "strict":      dict(min_step=1.5, scale=1.0, second=None, active=0.5, hands=False, min_run=0.4),
}
DEFAULT_LEVEL = "medium"
CONTEXT = 3 * FPS
MOTION_LEVEL = 2.0          # mean pixel change (0-255) that counts as hands moving, for fixed ceiling cameras
DETECT_H = 480
MAX_SESSION_S = 180
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"


class Hands:
    """MediaPipe hand boxes, [n, 4] = x0, y0, x1, y1 as shares of the picture width and height.

    Rubbing hands hide each other, so often only one is found. That is enough to know where the hands
    are and when a rub starts and ends. It is not enough to tell the steps apart.
    """

    def __init__(self, video: bool = True):
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.video, self.t = video, 0
        self.lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE, num_hands=2,
            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3, min_tracking_confidence=0.3))

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        import mediapipe as mp
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        self.t += 1000 // FPS
        res = self.lm.detect_for_video(img, self.t) if self.video else self.lm.detect(img)
        pts = [np.array([[p.x, p.y] for p in h]) for h in res.hand_landmarks]
        return np.array([[*p.min(0), *p.max(0)] for p in pts], np.float32).reshape(-1, 4)


class HandCrop:
    """Square crop that follows the detected hands smoothly and stays put when detection drops out."""
    # crop side / hand size. In the Kaggle and METC training crops one detected hand spans a median 0.50
    # of the crop and two hands 0.56, so live crops use the same proportions.
    SCALE = {1: 2.0, 2: 1.8}

    def __init__(self):
        self.box: np.ndarray | None = None
        self.size = None                # hand size as a share of the shorter side

    def __call__(self, hands: np.ndarray, h: int, w: int) -> np.ndarray:
        short = min(h, w)
        if len(hands):
            x0, y0 = hands[:, :2].min(0) * (w, h)
            x1, y1 = hands[:, 2:].max(0) * (w, h)
            size = max(x1 - x0, y1 - y0)
            self.size = float(max(hands[:, 2] - hands[:, 0]) * w / short)
            side = np.clip(size * self.SCALE[min(len(hands), 2)], 0.3 * short, short)
            new = np.array([(x0 + x1) / 2, (y0 + y1) / 2, side])
            self.box = new if self.box is None else self.box + 0.35 * (new - self.box)
        elif self.box is None:
            return np.array([w / 2, h / 2, 0.85 * short])
        return self.box.copy()


class Grader:
    """Feed frames at 10 fps with push(); get a RubResult back when a rub ends. state() is for a screen."""

    def __init__(self, model_path: Path, rules: Rules, embed=None, hands=None, gap_s: float = 3.0, min_session_s: float = 3.0,
                 person_id: str | None = None, follow: str = "hands", chunk: int = 5):
        self.embed, self.hands = embed or Backbone(), hands or Hands()
        self.rules, self.gap, self.min_session = rules, gap_s * FPS, min_session_s * FPS
        self.person_id, self.follow, self.chunk = person_id, follow, chunk
        self.crop_kind = "own"
        # strictness 0..1 scales the calibrated cut-offs. The calibration comes from sink videos; on a new camera
        # full strictness can hide steps that were really done, so the default is between easy and medium.
        self.set_level(DEFAULT_LEVEL)
        self.use_model(model_path)
        self.recent: list[np.ndarray] = []
        self.boxes: list[np.ndarray] = []
        self.pending = self.n_hands = 0
        self.moving = False
        self.brightness = None
        self.placer = HandCrop()
        self.reset()

    def set_camera(self, mode: str) -> None:
        """close: a camera near the hands (hand finder, crop around the hands). ceiling: a fixed wide camera."""
        self.follow, self.crop_kind = ("motion", "pskus") if mode == "ceiling" else ("hands", "own")
        self.recent, self.boxes, self.placer = [], [], HandCrop()
        self.reset()

    def set_level(self, name: str) -> None:
        L = LEVELS[name]
        self.level, self.strictness, self.second_choice, self.count_hands = name, L["scale"], L["second"], L["hands"]
        self.rules = replace(self.rules, active_threshold=L["active"], min_run_s=L["min_run"])

    def use_model(self, path: Path) -> None:
        self.net, self.device = load_model(path)
        self.version = model_name(path)
        cfg = members(self.net)[0].config
        # extra input the model was trained with: "flow" (movement, computed live) or "skeleton" (not live: zeros)
        self.extra, self.extra_dim = (cfg.get("extra", "skeleton"), cfg["skel_dim"]) if cfg.get("skel_dim") else (None, 0)
        # a taught model has no calibration of its own: use the one of the base model in use
        self.calib = Calibration.load(path.parent / "calibration.json") or Calibration.load(ROOT / "runs" / "final" / "calibration.json")

    def reset(self) -> None:
        self.feats: list[np.ndarray] = []
        self.present: list[np.ndarray] = []        # hands seen, per embedded frame
        self.prev_gray, self.prev_angle = None, np.nan
        self.on, self.seen, self.since_hand, self.started = False, 0, 0, None
        self.current: RubResult | None = None
        self.step, self.rubbing, self.prob = np.zeros(0, int), np.zeros(0, bool), np.zeros((0, len(CLASSES)))
        self.sure, self.quality = np.zeros(0, bool), np.zeros(0)

    @property
    def now_step(self) -> int:
        return int(self.step[-1]) if len(self.step) else 0

    def _grade(self, n: int, ended: datetime) -> RubResult:
        self.prob, a = predict(self.net, np.concatenate(self.feats)[:n], self.device)
        present = np.concatenate(self.present)[:n] if self.count_hands and self.present else None
        self.step, self.rubbing, conf, _, self.quality = decode_detail(self.prob, a, self.rules, FPS, self.calib, present)
        gated = self.calib is not None and self.strictness > 0
        self.sure = self.calib.sure(self.step, conf, self.strictness) if gated else np.ones(len(self.step), bool)
        credit = None
        if self.second_choice:
            sp = smooth(self.prob, max(1, round(self.rules.smooth_s * FPS)) | 1)
            credit = {s: ((sp[:, s] >= self.second_choice) | (self.step == s)) & self.rubbing for s in STEPS}
        return grade(self.step, self.rubbing, self.rules, FPS, self.version, self.started, ended, self.person_id,
                     sure=self.sure if gated else None, quality=self.quality if self.calib else None, credit=credit)

    def place(self, rgb: np.ndarray) -> np.ndarray:
        """Add one frame to the buffer; returns where the hands are, (cx, cy, side) in pixels of the stored frame.

        Hands are found at DETECT_H, but frames are kept at WORK_H, the size every training video was reduced to,
        so the crops the model sees are as sharp as the ones it learnt from."""
        h, w = rgb.shape[:2]
        small = rgb if h == WORK_H else cv2.resize(rgb, (round(w * WORK_H / h), WORK_H), interpolation=cv2.INTER_AREA)
        big = rgb if h == DETECT_H else cv2.resize(rgb, (round(w * DETECT_H / h), DETECT_H),
                                                    interpolation=cv2.INTER_AREA if h > DETECT_H else cv2.INTER_LINEAR)
        if self.recent and self.recent[-1].shape != small.shape:      # a different camera: start over
            self.recent, self.boxes, self.placer = [], [], HandCrop()
        prev = self.recent[-1] if self.recent and self.recent[-1].shape == small.shape else small
        self.moving = float(np.abs(small[::4, ::4].astype(np.int16) - prev[::4, ::4]).mean()) > MOTION_LEVEL
        if self.follow == "motion":
            # fixed ceiling camera: hands are too small for the hand finder, so movement starts and ends a rub
            # and the crop follows movement, as in the hospital training videos
            self.n_hands = int(self.moving)
            frames = np.stack((self.recent + [small])[-CONTEXT:])
            box = track(frames, crop_side(self.crop_kind))[-1]
        else:
            found = self.hands(big)
            self.n_hands = len(found)
            box = self.placer(found, *small.shape[:2])
        # during a rub, wet and soapy hands are often missed by the hand finder (55 of 94 s in a real lab wash),
        # so ongoing movement also counts as hands being there
        present = self.n_hands > 0 or (self.on and self.moving)
        self.hand_flags = (getattr(self, "hand_flags", []) + [present])[-CONTEXT:]
        self.recent, self.boxes = (self.recent + [small])[-CONTEXT:], (self.boxes + [box])[-CONTEXT:]
        cx, cy, side = box.astype(int)
        patch = small[max(0, cy - side // 2):cy + side // 2:4, max(0, cx - side // 2):cx + side // 2:4]
        self.brightness = float(patch.mean()) if patch.size else None
        return box

    def crops(self, k: int, rng=None) -> np.ndarray:
        """Crops of the last k frames, as the model sees them."""
        return crop(np.stack(self.recent[-k:]), np.stack(self.boxes[-k:]), rng)

    def push(self, rgb: np.ndarray, now: datetime | None = None) -> RubResult | None:
        now = now or datetime.now().astimezone()
        self.place(rgb)
        self.seen = self.seen + 1 if self.n_hands else 0
        self.since_hand = 0 if (self.n_hands or (self.on and self.moving)) else self.since_hand + 1
        self.pending += 1
        if not self.on:
            if self.seen < 5:
                return None
            self.on, self.started, self.pending = True, now - timedelta(seconds=5 / FPS), 5
        elif self.pending < self.chunk:
            return None
        k, self.pending = min(self.pending, len(self.recent)), 0
        c = self.crops(k)
        f = self.embed(c)
        if self.extra == "flow":
            from .flow import crop_flow
            mv, self.prev_gray, self.prev_angle = crop_flow(c, self.prev_gray, self.prev_angle)
            f = np.concatenate([f, mv.astype(f.dtype)], 1)
        elif self.extra:
            f = np.concatenate([f, np.zeros((len(f), self.extra_dim), f.dtype)], 1)
        self.feats.append(f)
        self.present.append(np.array(self.hand_flags[-k:], bool))
        n = sum(map(len, self.feats))
        if self.since_hand >= self.gap or n >= MAX_SESSION_S * FPS:
            return self.finish(now)
        self.current = self._grade(n, now)
        return None

    def finish(self, now: datetime | None = None) -> RubResult | None:
        """End the rub, leaving out the time after the hands left."""
        now = now or datetime.now().astimezone()
        n = sum(map(len, self.feats)) - self.since_hand
        res = None
        if self.on and n >= self.min_session:
            res = self._grade(n, now - timedelta(seconds=self.since_hand / FPS))
        self.reset()
        self.pending = 0
        return res

    def box_share(self) -> list[float] | None:
        """Crop square as shares of the picture: left, top, width, height."""
        if not self.boxes:
            return None
        h, w = self.recent[-1].shape[:2]
        cx, cy, side = self.boxes[-1]
        return [round(float(v), 4) for v in ((cx - side / 2) / w, (cy - side / 2) / h, side / w, side / h)]

    def state(self) -> dict:
        cur, s = self.current, self.now_step
        faults = live_faults(self.step, self.rubbing, self.since_hand / FPS, self.rules, FPS, self.brightness, self.placer.size,
                             self.sure if self.calib and self.strictness > 0 else None) if self.on else []
        req = [x for x in self.rules.required_steps]
        q = cur.per_step_quality if cur else {}
        # how correctly the rub is done so far: each required step counts by its credited time (up to the minimum)
        # times how likely it was really done right
        score = (sum(min(1.0, cur.per_step_seconds[x] / self.rules.min_step_s) * q.get(x, 0.0) for x in req) / len(req)) if cur and req else 0.0
        return dict(phase="rubbing" if self.on else "waiting", hands=self.n_hands, box=self.box_share(), step=s,
                    confidence=round(float(self.quality[-5:].mean()), 2) if len(self.quality) else 0.0,
                    calibrated=self.calib is not None, strictness=self.strictness, quality=q, unclear=cur.per_step_unclear if cur else {},
                    improper=cur.steps_improper if cur else [], score=round(score, 2),
                    seconds=cur.per_step_seconds if cur else {}, covered=cur.steps_covered if cur else [],
                    duration=cur.duration_s if cur else 0.0, timeline=cur.timeline if cur else [], next=next_step(cur, self.rules), faults=[f.to_dict() for f in faults])


def result_dict(res: RubResult, rules: Rules) -> dict:
    return {**res.to_dict(), "faults": [f.to_dict() for f in final_faults(res, rules)], "min_total_s": rules.min_total_s}
