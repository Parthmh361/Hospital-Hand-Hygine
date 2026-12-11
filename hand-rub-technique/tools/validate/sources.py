"""Thin adapters over handwash.sources (so validation tests the code we train with) + orphan scans."""
from __future__ import annotations

from pathlib import Path

import handwash.sources as hs

SOURCE_NAMES = ("pskus", "jurmala", "metc", "kaggle")


def discover(data_root: Path, names=SOURCE_NAMES):
    """-> (videos, not_available{source: reason}). Points handwash.sources.RAW at data_root."""
    hs.RAW = Path(data_root)
    videos, missing = [], {}
    for n in names:
        try:
            vs = hs.SOURCES[n]()
        except (FileNotFoundError, KeyError) as e:   # e.g. statistics csv or folder not there yet
            missing[n] = f"{type(e).__name__}: {e}"
            continue
        if not vs:
            missing[n] = "no labelled videos extracted yet"
        videos += vs
    return videos, missing


def scan_orphans(data_root: Path, source: str) -> dict:
    """Zenodo-format layout: videos without annotation and annotations without video."""
    if source == "kaggle":
        return {"videos_without_annotations": [], "annotations_without_video": []}
    vids_no_ann, ann_no_vid = [], []
    for part in sorted((Path(data_root) / source / "extracted").glob("*")):
        vids = {p.stem: p for p in (part / "Videos").glob("*.mp4")}
        anns = {}
        for p in (part / "Annotations").glob("Annotator*/*.json"):
            anns.setdefault(p.stem, []).append(p)
        vids_no_ann += [f"{part.name}/{s}" for s in vids if s not in anns]
        ann_no_vid += [f"{part.name}/{p.parent.name}/{p.name}" for s, ps in anns.items() if s not in vids for p in ps]
    return {"videos_without_annotations": vids_no_ann, "annotations_without_video": ann_no_vid}
