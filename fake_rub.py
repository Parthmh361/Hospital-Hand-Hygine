"""python fake_rub.py [pass|fail] [station]: stands in for the hand-rub technique module."""
import json
import sys
import urllib.request
from pathlib import Path

config = json.loads((Path(__file__).parent / "config.json").read_text())
passed = "fail" not in sys.argv[1:2]
body = {"passed": passed, "seconds": 24 if passed else 12, "missed_steps": [] if passed else ["thumbs", "fingertips"],
        "station": sys.argv[2] if len(sys.argv) > 2 else "Sanitiser A"}
req = urllib.request.Request(f"http://127.0.0.1:{config['port']}/rub", json.dumps(body).encode(),
                             {"Content-Type": "application/json", "X-Token": config["rub_token"]})
print(urllib.request.urlopen(req).read().decode())
