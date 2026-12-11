"""Import before torch or ultralytics: keeps their caches and temp files here, not on the C: drive."""
import os
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA, WEIGHTS, CACHE = HERE / "data", HERE / "weights", HERE / ".cache"
for folder in (DATA, WEIGHTS, CACHE / "tmp"):
    folder.mkdir(parents=True, exist_ok=True)
for name in ("TMP", "TEMP", "TMPDIR"):
    os.environ[name] = str(CACHE / "tmp")
tempfile.tempdir = str(CACHE / "tmp")
os.environ["YOLO_CONFIG_DIR"] = os.environ["TORCH_HOME"] = os.environ["MPLCONFIGDIR"] = str(CACHE)
