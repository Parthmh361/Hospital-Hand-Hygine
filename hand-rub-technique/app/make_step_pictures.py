"""Make the still and the short loop the app shows for each step, from the Kaggle hand wash clips.

    python -m app.make_step_pictures
"""
import cv2
import numpy as np

from handwash.extract import track
from handwash.sources import discover

from .server import STATIC

SINK, SIZE, FPS, SECONDS = "kaggle_g03", 320, 10, 2.4


def main() -> None:
    clips = [v for v in discover(["kaggle"]) if v.group == SINK]
    for step in range(1, 8):
        best = None
        for v in (c for c in clips if c.clip_label == step):
            cap, frames, i = cv2.VideoCapture(str(v.path)), [], 0
            every = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / FPS))
            while cap.grab():
                if i % every == 0:
                    frames.append(cap.retrieve()[1])
                i += 1
            n = int(FPS * SECONDS)
            mid = frames[max(0, len(frames) // 2 - n // 2):][:n]
            sharp = [cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() for f in mid]
            if best is None or np.median(sharp) > best[0]:
                best = (np.median(sharp), mid, int(np.argmax(sharp)))
        _, mid, k = best
        cx, cy, side = np.median(track(np.stack(mid), 0.92), 0).astype(int)
        pics = [cv2.resize(f[max(0, cy - side // 2):cy + side // 2, max(0, cx - side // 2):cx + side // 2], (SIZE, SIZE),
                           interpolation=cv2.INTER_AREA) for f in mid]
        cv2.imwrite(str(STATIC / "steps" / f"{step}.jpg"), pics[k], [cv2.IMWRITE_JPEG_QUALITY, 82])
        a = cv2.Animation()
        loop = pics + pics[-2:0:-1]                # there and back, so the loop has no jump
        a.frames, a.durations, a.loop_count = loop, np.full(len(loop), 1000 // FPS, np.int32), 0
        cv2.imwriteanimation(str(STATIC / "steps" / f"{step}.webp"), a, [cv2.IMWRITE_WEBP_QUALITY, 60])


if __name__ == "__main__":
    main()
