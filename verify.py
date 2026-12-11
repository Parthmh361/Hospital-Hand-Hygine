"""Second opinion: a small vision-language model on this laptop says what a person's hands are touching.

Runs llama.cpp's server on 127.0.0.1 only. No picture leaves the laptop, and none is written to disk.
python verify.py keeps one copy running for several programs to share.
"""
import atexit
import base64
import json
import math
import subprocess
import time
import urllib.request

from paths import CACHE, WEIGHTS  # first: sets cache folders

import cv2
import numpy as np

SERVER, PORT = CACHE / "llama" / "bin" / "llama-server.exe", 8091
ANSWERS = {"A": "patient", "B": "equipment", "C": "surroundings", "D": "rubbing", "E": "free"}
# Naming "rubbing their own hands" as an answer raised the score on practice scenes from 0.77 to 0.88
QUESTION = """This is a hospital ward. Look only at the person inside the red box. What are that person's hands doing right now?
A. touching the patient's body, clothes or blanket
B. handling equipment attached to the patient: a drip line, pump, tube, catheter or urine bag
C. touching or writing on furniture near the bed: a table, bed rail, chart or locker
D. rubbing or holding their own hands together
E. hanging free, or holding something in the air
Answer with one letter."""


class SecondOpinion:
    def __init__(self, model="2b"):
        if self.ready():                # another program on this laptop already runs it
            return
        self.process = subprocess.Popen(
            [str(SERVER), "-m", str(WEIGHTS / "vlm" / f"{model}.gguf"), "--mmproj", str(WEIGHTS / "vlm" / f"{model}-mmproj.gguf"),
             "--host", "127.0.0.1", "--port", str(PORT), "-ngl", "99", "-c", "4096", "-np", "1"],
            stdout=open(CACHE / "second-opinion.log", "w"), stderr=subprocess.STDOUT, cwd=str(SERVER.parent))
        atexit.register(self.process.kill)
        for _ in range(240):
            if self.ready():
                return
            time.sleep(.5)
            if self.process.poll() is not None:
                raise RuntimeError("the second-opinion model did not start")
        raise RuntimeError("the second-opinion model took too long to start")

    @staticmethod
    def ready():
        try:
            return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).status == 200
        except OSError:
            return False

    def ask(self, frame, person):
        """Returns {patient, equipment, surroundings, rubbing, free: probability}."""
        data = cv2.imencode(".jpg", framed(frame, around(frame, person)))[1].tobytes()
        body = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}},
            {"type": "text", "text": QUESTION}]}], "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 15}
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        reply = json.loads(urllib.request.urlopen(req, timeout=120).read())
        score = dict.fromkeys(ANSWERS.values(), 1e-6)
        for option in reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
            if option["token"].strip() in ANSWERS:
                score[ANSWERS[option["token"].strip()]] += math.exp(option["logprob"])
        total = sum(score.values())
        return {k: v / total for k, v in score.items()}


def around(frame, person):
    """[x1, y1, x2, y2] in pixels around everything visible of this person."""
    h, w = frame.shape[:2]
    points = np.array([k[:2] for k in person["kp"] if k[2] >= .4]) * w
    (x1, y1), (x2, y2) = points.min(0), points.max(0)
    margin = .12 * max(x2 - x1, y2 - y1)
    return [max(0, x1 - margin), max(0, y1 - 1.5 * margin), min(w - 1, x2 + margin), min(h - 1, y2 + margin)]


def framed(frame, box, size=640):
    """The person with the surroundings their arms can reach, outlined in red."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    pad = .5 * max(x2 - x1, (y2 - y1) / 2)
    a, b, c, d = int(max(0, x1 - pad)), int(max(0, y1 - pad / 3)), int(min(w, x2 + pad)), int(min(h, y2 + pad / 3))
    view = frame[b:d, a:c].copy()
    cv2.rectangle(view, (int(x1 - a), int(y1 - b)), (int(x2 - a), int(y2 - b)), (0, 0, 255), max(2, w // 400))
    scale = size / max(view.shape[:2])
    return cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


if __name__ == "__main__":
    SecondOpinion()
    print("second opinion running, Ctrl+C to stop", flush=True)
    while SecondOpinion.ready():
        time.sleep(5)
