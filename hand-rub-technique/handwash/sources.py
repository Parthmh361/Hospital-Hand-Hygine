"""Find every labelled video on disk and describe it in one common record."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .labels import IGNORE, ZENODO_TO_OURS, consensus, mask_transitions, parse_kaggle_name

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OWN = ROOT / "data" / "own"

# PSKUS is split by hospital department: no person IDs exist, and a department is a
# different sink, camera position and (mostly) different staff. The ICU is the dataset authors' test set.
PSKUS_TEST = "Reanimācija"
PSKUS_VAL = "32.intensīvā"
# Kaggle groups are different sinks with different people.
# Validation uses two sink groups (10 people): one group (5 people) swung 0.49-0.64 between seeds of the
# same recipe, too noisy to choose models with. The test group is unchanged.
KAGGLE_VAL_GROUPS, KAGGLE_TEST_GROUP = ("02", "04"), "03"


@dataclass
class Video:
    uid: str                # unique, used as the feature file name
    source: str             # pskus | jurmala | metc | kaggle | own
    path: Path
    group: str              # never shared between splits
    split: str              # train | val | test | skip
    annotations: list[Path] = field(default_factory=list)
    clip_label: int | None = None   # whole-clip label (Kaggle)
    wrists_labelled: bool = False

    def frame_labels(self, n_frames: int, margin: int) -> tuple[np.ndarray, np.ndarray, int]:
        """(step[T], active[T], number of annotators) at the video's native frame rate."""
        if self.clip_label is not None:
            return np.full(n_frames, self.clip_label), np.ones(n_frames, int), 1
        codes, washing, faucet = [], [], []
        for p in self.annotations:
            try:
                data = json.loads(p.read_text())
            except ValueError:          # one PSKUS file (DataSet2, Annotator3) is cut off in the original release
                print(f"unreadable annotation, ignored: {p}")
                continue
            lab = data["labels"]
            if len(lab) != n_frames:
                print(f"label length {len(lab)} != {n_frames} frames, ignored: {p}")
                continue
            c = np.array([x["code"] for x in lab])
            ours = data.get("class_scheme") == "ours8"
            c_ours = c.copy() if ours else ZENODO_TO_OURS[c]
            for a, b in data.get("uncertain_frames", []) + data.get("unlabelled_ranges", []):
                c_ours[a:b] = IGNORE
            codes.append(c_ours)
            faucet.append((c == 7) & (not ours))
            washing.append(np.array([int(x["is_washing"]) for x in lab]))
        if not codes:
            return np.full(n_frames, IGNORE), np.full(n_frames, IGNORE), 0
        step, active = consensus(np.stack(codes), np.stack(washing), self.wrists_labelled, np.stack(faucet))
        return mask_transitions(step, margin), active, len(codes)


def _zenodo(source: str, split_of) -> list[Video]:
    out = []
    for path in sorted((RAW / source / "extracted").glob("*/Videos/*.mp4")):
        part = path.parent.parent
        ann = sorted((part / "Annotations").glob(f"Annotator*/{path.stem}.json"))
        if ann:
            group, split = split_of(path)
            out.append(Video(f"{source}_{part.name}_{path.stem}", source, path, group, split, ann))
    return out


def pskus() -> list[Video]:
    with open(RAW / "pskus" / "statistics-with-locations.csv", encoding="utf-8") as f:
        dept = {r["filename"]: r["location"] for r in csv.DictReader(f)}

    def split_of(p: Path):
        d = dept.get(p.name, "unknown")
        split = {PSKUS_TEST: "test", PSKUS_VAL: "val", "unknown": "skip"}.get(d, "train")
        return d, split
    return _zenodo("pskus", split_of)


def jurmala() -> list[Video]:
    return _zenodo("jurmala", lambda p: (p.parent.parent.name, "train"))


def metc_participant(stem: str) -> str:
    """'2021-06-30_10-21-13-2-2_labots' and '...-64+-2' -> '2' and '64'. The first recording of
    participant 1 lost a hyphen ('...-13' = participant 1, interface 3)."""
    m = re.match(r"\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d-(\d+)(.*)", stem)
    if not m:
        return stem
    return m.group(1) if re.match(r"\+?-\d", m.group(2)) else m.group(1)[:-1] or m.group(1)


def metc() -> list[Video]:
    def split_of(p: Path):
        person = metc_participant(p.stem)
        k = int(person) % 5 if person.isdigit() else 2
        return f"metc{person}", {0: "test", 1: "val"}.get(k, "train")
    return _zenodo("metc", split_of)


def kaggle() -> list[Video]:
    out = []
    for path in sorted((RAW / "kaggle6" / "extracted" / "kaggle-dataset-6classes").glob("*/*.mp4")):
        person, label, group = parse_kaggle_name(path.name)
        split = "val" if group in KAGGLE_VAL_GROUPS else "test" if group == KAGGLE_TEST_GROUP else "train"
        out.append(Video(f"kaggle_{path.stem}", "kaggle", path, f"kaggle_g{group}", split,
                         clip_label=label, wrists_labelled=True))
    return out


def own(test_people: tuple[str, ...] = (), val_people: tuple[str, ...] = ()) -> list[Video]:
    """The team's clips. A human annotation replaces the recorder's automatic one (Annotator1)."""
    out = []
    for path in sorted(OWN.glob("*/Videos/*.mp4")):
        person = path.parent.parent.name
        ann = sorted((path.parent.parent / "Annotations").glob(f"Annotator*/{path.stem}.json"))
        human = [a for a in ann if not json.loads(a.read_text()).get("weak")]
        if ann:
            split = "test" if person in test_people else "val" if person in val_people else "train"
            out.append(Video(f"own_{person}_{path.stem}", "own", path, f"own_{person}", split,
                             human or ann, wrists_labelled=True))
    return out


SOURCES = {"pskus": pskus, "jurmala": jurmala, "metc": metc, "kaggle": kaggle, "own": own}


def discover(names=tuple(SOURCES)) -> list[Video]:
    videos = drop_duplicates([v for n in names for v in SOURCES[n]()])
    check_no_leak(videos)
    return videos


def drop_duplicates(videos: list[Video]) -> list[Video]:
    """Kaggle and METC contain byte-identical files under different names; keep the first."""
    by_size: dict[int, list[Video]] = {}
    for v in videos:
        by_size.setdefault(v.path.stat().st_size, []).append(v)
    drop = set()
    for same in by_size.values():
        seen = set()
        for v in same if len(same) > 1 else []:
            h = hashlib.md5(v.path.read_bytes()).hexdigest()
            if h in seen:
                drop.add(v.uid)
            seen.add(h)
    return [v for v in videos if v.uid not in drop]


def check_no_leak(videos: list[Video]) -> None:
    seen: dict[str, str] = {}
    for v in videos:
        key = f"{v.source}/{v.group}"
        if seen.setdefault(key, v.split) != v.split:
            raise ValueError(f"group {key} appears in both {seen[key]} and {v.split}")
