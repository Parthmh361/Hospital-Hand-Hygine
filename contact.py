"""Where hands are in relation to the patient: depth of each pixel, and which person each pixel belongs to."""
from paths import WEIGHTS  # first: sets cache folders

import cv2
import numpy as np
import torch

SMALL = (192, 108)          # size of the saved maps
PERSON = 0                  # COCO class


class Depth:
    """Depth Anything V2 Small. Larger = nearer. Scaled per picture, so only compare values within one picture."""

    def __init__(self):
        from transformers import AutoModelForDepthEstimation
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForDepthEstimation.from_pretrained(WEIGHTS / "depth-small").to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        self.mean = torch.tensor([.485, .456, .406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, frame):
        image = cv2.cvtColor(cv2.resize(frame, (518, 294)), cv2.COLOR_BGR2RGB)
        x = (torch.from_numpy(image).to(self.device).permute(2, 0, 1)[None] / 255 - self.mean) / self.std
        d = self.model(pixel_values=x.to(self.model.dtype)).predicted_depth[0].float().cpu().numpy()
        low, high = np.percentile(d, (2, 98))
        return cv2.resize(((d - low) / max(high - low, 1e-6)).astype(np.float32), SMALL).astype(np.float16)


def person_map(seg, frame, people):
    """Small map: 0 = nobody, k = people[k - 1]. Outlines are matched to tracked people by overlap with their keypoints."""
    out = np.zeros(SMALL[::-1], np.uint8)
    r = seg.predict(frame, classes=[PERSON], conf=.3, verbose=False)[0]
    if r.masks is None:
        return out
    w = frame.shape[1]
    for outline in sorted(r.masks.xy, key=lambda o: -cv2.contourArea(o.astype(np.float32)) if len(o) > 2 else 0):
        if len(outline) < 3:
            continue
        hits = [sum(cv2.pointPolygonTest(outline.astype(np.float32), (x * w, y * w), False) >= 0
                    for x, y, c in p["kp"] if c >= .5) / max(1, sum(c >= .5 for *_, c in p["kp"])) for p in people]
        if hits and max(hits) >= .5:
            cv2.fillPoly(out, [np.int32(outline * SMALL[0] / w)], hits.index(max(hits)) + 1)
    return out


def hand_point(kp, wrist, reach):
    """The hand lies beyond the wrist, along the forearm. Returns [x, y] or None if the wrist is hidden."""
    x, y, c = kp[wrist]
    if c < .5:
        return None
    ex, ey, ec = kp[wrist - 2]
    return [x + reach * (x - ex), y + reach * (y - ey)] if ec >= .5 else [x, y]


def touching(person, index, people, zones, patients, depth, who, s):
    """{zone name: [x, y]} of the zones this person's hands really touch.

    index is the person's number in `who`; patients are the numbers of people lying in a bed; s holds the settings:
    reach (hand beyond wrist, in forearms), depth (largest allowed depth step from the surface), body (largest gap to the
    patient's outline, in shoulder widths, that counts as touching the patient).
    """
    out, width = {}, SMALL[0]
    kp = person["kp"]
    for wrist in (9, 10):
        hand = hand_point(kp, wrist, s.get("reach", 0))
        if hand is None:
            continue
        hx, hy = (int(np.clip(v * width, 0, limit - 1)) for v, limit in zip(hand, SMALL))
        y1, y2, x1, x2 = max(0, hy - 12), hy + 13, max(0, hx - 12), hx + 13
        owner, near = who[y1:y2, x1:x2], depth[y1:y2, x1:x2].astype(np.float32)
        gy, gx = np.mgrid[y1:y1 + owner.shape[0], x1:x1 + owner.shape[1]]
        far = np.hypot(gx - hx, gy - hy)
        mine = (far <= 2.5) & (owner == index)
        at_hand = np.median(near[mine]) if mine.sum() >= 3 else np.median(near[far <= 1.5])
        on_body = np.isin(owner, patients) if patients else np.zeros(owner.shape, bool)
        free = (owner == 0) | on_body           # surfaces, not the person's own body or another staff member
        for z in zones:
            if z["type"] == "sanitiser":
                continue
            poly = np.float32(z["poly"]) * width
            over = cv2.pointPolygonTest(poly, (hand[0] * width, hand[1] * width), False) >= 0 or \
                cv2.pointPolygonTest(poly, (kp[wrist][0] * width, kp[wrist][1] * width), False) >= 0
            if not over:
                continue
            if "depth" in s:
                area = np.zeros(who.shape, np.uint8)
                cv2.fillPoly(area, [np.int32(poly)], 1)
                ring = free & (far >= 3) & (far <= 12) & (area[y1:y2, x1:x2] > 0)
                if ring.sum() >= 12 and at_hand - np.median(near[ring]) > s["depth"]:
                    continue                    # the hand is clearly in front of this surface
            out[z["name"]] = hand
        if "body" in s and on_body.any():       # touching the patient's body, wherever the bed outline is
            scale = max(np.hypot(kp[5][0] - kp[6][0], kp[5][1] - kp[6][1]), .04) * width
            step = at_hand - np.median(near[on_body])
            if far[on_body].min() <= s["body"] * scale and step <= s.get("depth", 9):
                bed = next((z for z in zones if z["type"] == "bed"), None)
                if bed:
                    out[bed["name"]] = hand
    return out


FEATURES = ["bed edge", "surroundings edge", "equipment edge", "patient gap", "depth step", "own body behind",
            "patient around", "hands apart", "hand from body", "lean", "elbow bend", "hand ahead of body"]
NEAR = -.15      # a hand further than this outside every zone (in body sizes) touches nothing we care about


def measure(person, index, zones, patients, depth, who):
    """12 measurements for each visible hand: {wrist: (array, hand point)}. Lengths are in body sizes, so they do not
    depend on how far away the camera is."""
    kp, out, width = person["kp"], {}, SMALL[0]
    shoulders, hips = np.array([kp[5][:2], kp[6][:2]]), np.array([kp[11][:2], kp[12][:2]])
    torso = np.hypot(*(shoulders.mean(0) - hips.mean(0))) if min(kp[11][2], kp[12][2]) >= .3 else 0
    size = max(np.hypot(*(shoulders[0] - shoulders[1])), .7 * torso, .03)
    hands = {w: hand_point(kp, w, .3) for w in (9, 10)}
    apart = np.hypot(*(np.subtract(hands[9], hands[10]))) / size if hands[9] and hands[10] else 1.5
    own = who == index
    own_depth = np.median(depth[own].astype(np.float32)) if own.sum() > 20 else None
    across, down = np.abs(shoulders.mean(0) - hips.mean(0))
    lean = min(across / (down + .02), 2) if torso else .2
    body = np.isin(who, patients) if patients else np.zeros(who.shape, bool)
    gap = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3) / width / size if body.any() else None

    def edge(kinds, hand):      # how far inside (+) or outside (-) the nearest zone of these kinds
        found = [cv2.pointPolygonTest(np.float32(z["poly"]), (float(hand[0]), float(hand[1])), True)
                 for z in zones if z["type"] in kinds]
        return float(np.clip(max(found) / size, -2, 1)) if found else -2.0

    for wrist, hand in hands.items():
        if hand is None:
            continue
        hx, hy = (int(np.clip(v * width, 0, limit - 1)) for v, limit in zip(hand, SMALL))
        y1, y2, x1, x2 = max(0, hy - 12), hy + 13, max(0, hx - 12), hx + 13
        owner, near = who[y1:y2, x1:x2], depth[y1:y2, x1:x2].astype(np.float32)
        gy, gx = np.mgrid[y1:y1 + owner.shape[0], x1:x1 + owner.shape[1]]
        far = np.hypot(gx - hx, gy - hy)
        mine, ring = (far <= 2.5) & (owner == index), (far >= 3) & (far <= 10)
        at_hand = np.median(near[mine]) if mine.sum() >= 3 else np.median(near[far <= 1.5])
        surface = ring & ((owner == 0) | np.isin(owner, patients))
        elbow = kp[wrist - 2]
        upper, fore = np.subtract(kp[wrist - 4][:2], elbow[:2]), np.subtract(kp[wrist][:2], elbow[:2])
        straight = np.arccos(np.clip(upper @ fore / (np.hypot(*upper) * np.hypot(*fore) + 1e-6), -1, 1)) / np.pi
        out[wrist] = np.array([
            edge(("bed",), hand), edge(("surroundings", "tray"), hand), edge(("fluid",), hand),
            min(float(gap[hy, hx]), 3) if gap is not None else 3,
            float(np.clip(at_hand - np.median(near[surface]), -.5, .5)) if surface.sum() >= 10 else 0,
            float((owner[ring] == index).mean()), float(np.isin(owner[ring], patients).mean()) if patients else 0,
            min(apart, 4),
            min(float(np.hypot(*(np.array(hand) - (shoulders.mean(0) + hips.mean(0)) / 2))) / size, 3) if torso else 1,
            lean, float(straight) if elbow[2] >= .3 else .5,
            float(at_hand - own_depth) if own_depth is not None else 0], np.float32), hand
    return out
