"""python demo.py: live detection on real video (Fall Vision clips, CC0), looping for about 5 minutes.

Same app and rules as app.py, but with its own zones, a temporary event log and no phone alerts.
The clips show a volunteer walking to a bed at home, not a nurse with a patient. Nobody rubs their hands.
"""
import sqlite3
import sys

from paths import DATA  # first: sets cache folders

import cv2

VIDEO, LOOPS, FPS = DATA / "demo.mp4", 15, 30
CLIPS = [DATA / "fallvision" / "nf_raw_b_4" / "nf_raw_b_4" / f"B_D_0{n}.mp4" for n in range(217, 222)]


def build():
    """Join the clips, all filmed by one fixed camera, at their true speed."""
    frames = []
    for clip in CLIPS:
        video = cv2.VideoCapture(str(clip))
        assert video.isOpened(), f"missing {clip}"
        step, due = video.get(cv2.CAP_PROP_FPS) / FPS, 0
        for i in range(int(video.get(cv2.CAP_PROP_FRAME_COUNT))):
            if not video.grab():
                break
            if i >= due:
                frames.append(cv2.resize(video.retrieve()[1], (960, 540)))
                due += step
    out = cv2.VideoWriter(str(VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (960, 540))
    for frame in frames * LOOPS:
        out.write(frame)
    out.release()


if __name__ == "__main__":
    if not VIDEO.exists():
        print("Preparing the demo video, about a minute...")
        build()
    sys.argv[1:] = [str(VIDEO)]
    import app
    import uvicorn

    table = app.db.execute("SELECT sql FROM sqlite_master WHERE name = 'events'").fetchone()[0]
    app.db = sqlite3.connect(":memory:", check_same_thread=False)
    app.db.execute(table)
    app.config["ntfy_topic"] = ""
    bed = [[.104, .255], [.20, .19], [.37, .13], [.545, .16], [.54, .205], [.32, .385]]
    area = [[.05, .25], [.19, .14], [.37, .09], [.59, .12], [.59, .24], [.33, .45]]
    app.engine.set_zones([{"name": "Bed 1", "type": "bed", "bed": "Bed 1", "poly": bed},
                          {"name": "Bed 1 area", "type": "surroundings", "bed": "Bed 1", "poly": area}])
    print(f"Open http://localhost:{app.config['port']}/?video")
    uvicorn.run(app.app, host="127.0.0.1", port=app.config["port"], log_level="warning")
