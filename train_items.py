"""python train_items.py: train the glove/syringe detector (moment 2) and copy it to weights/items.pt.

Needs data/items/items.zip (link in README). The dataset's own split puts neighbouring frames of one clip in both
train and test, so its scores look too good. Here whole clips are held out instead.
It also has no bare hands, so a model trained on it alone calls half of them "gloves". Unlabelled bare-hand pictures
stop that, but the result also misses most real gloves from a ceiling camera, so moment 2 relies on the tray zone: data/fallvision/nf_raw_b_4 (Fall Vision, CC0) and data/metc/metc3.zip (METC Interface_number_3, CC BY 4.0).
Never train on data/fallvision/nf_raw_b_2: it is the false-alarm test.
"""
import ast
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from paths import DATA, HERE, WEIGHTS  # first: sets cache folders

import cv2
from ultralytics import YOLO

from vision import wrist_crops

ROOT = DATA / "items" / "by_clip"


def split_of(filename):
    """Clip number -> train, val or test (80/10/10). Files without a clip number only train."""
    m = re.match(r"frame_\d+_(\d+)", filename)
    return {8: "val", 9: "test"}.get(int(m[1]) % 10 if m else 0, "train")


def prepare():
    if (ROOT / "data.yaml").exists():
        return
    with zipfile.ZipFile(DATA / "items" / "items.zip") as z:
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) == 3 and parts[2] and parts[1] in ("images", "labels"):
                out = ROOT / parts[1] / split_of(parts[2])
                out.mkdir(parents=True, exist_ok=True)
                (out / parts[2]).write_bytes(z.read(name))
        names = ast.literal_eval(re.search(r"names: (\[.*\])", z.read("data.yaml").decode())[1])
    (ROOT / "data.yaml").write_text(json.dumps(     # JSON is valid YAML
        {"path": str(ROOT), "train": "images/train", "val": "images/val", "test": "images/test", "names": names}))


def add_bare_hands():
    """Pictures without a label file teach the model that there is nothing to find."""
    out = ROOT / "images" / "train"
    if any(out.glob("bare_*")):
        return
    pose = YOLO(WEIGHTS / "yolo11s-pose.pt")
    for clip in sorted((DATA / "fallvision" / "nf_raw_b_4").rglob("*.mp4")):
        for i, frame in enumerate(sample(clip, 6)):
            r = pose.predict(frame, verbose=False)[0]
            for j, (crop, _) in enumerate(wrist_crops(frame, r.keypoints.data.cpu().numpy())):
                cv2.imwrite(str(out / f"bare_home_{clip.stem}_{i}_{j}.jpg"), crop)
    with zipfile.ZipFile(DATA / "metc" / "metc3.zip") as z, tempfile.TemporaryDirectory() as tmp:
        for name in z.namelist():
            if name.endswith(".mp4"):
                clip = Path(z.extract(name, tmp))
                for i, frame in enumerate(sample(clip, 20)):
                    cv2.imwrite(str(out / f"bare_metc_{clip.stem}_{i}.jpg"), frame)
                clip.unlink()


def sample(clip, count):
    video = cv2.VideoCapture(str(clip))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in range(count):
        video.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + .5) / count))
        ok, frame = video.read()
        if ok:
            yield frame
    video.release()


if __name__ == "__main__":
    assert split_of("frame_0047_28_jpg") == "val" and split_of("frame_0047_jpg") == "train"
    prepare()
    add_bare_hands()
    # imgsz matches vision.py, which runs this on small crops around each wrist
    model = YOLO(WEIGHTS / "yolo11n.pt")
    model.train(data=str(ROOT / "data.yaml"), imgsz=320, epochs=20, batch=32, workers=4, scale=.7,
                project=str(HERE / "runs"), name="items", exist_ok=True, plots=False, verbose=False)
    best = HERE / "runs" / "items" / "weights" / "best.pt"
    r = YOLO(best).val(data=str(ROOT / "data.yaml"), split="test", imgsz=320, workers=0, plots=False,
                       project=str(HERE / "runs"), name="items_test", exist_ok=True, verbose=False)
    for i, c in enumerate(r.box.ap_class_index):
        print(f"{r.names[int(c)]:18} precision {r.box.p[i]:.2f}  recall {r.box.r[i]:.2f}  mAP50 {r.box.ap50[i]:.2f}")
    shutil.copy(best, WEIGHTS / "items.pt")
