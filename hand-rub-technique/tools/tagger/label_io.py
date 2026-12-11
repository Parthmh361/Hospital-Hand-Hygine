"""Label file I/O and pure label logic for the tagger. No GUI, no OpenCV.

Files (one pair per clip and annotator):
    Annotations/Annotator<k>/<clip>.json   PSKUS-compatible JSON plus our extra keys
    Annotations/Annotator<k>/<clip>.csv    twin: frame_time(ms),is_washing,movement_code

In memory an unlabelled frame has code UNLABELLED (-1). Saving refuses unlabelled frames unless
allow_partial=True, which writes them as code 0 / is_washing 0 and records "partial": true plus
"unlabelled_ranges" so a later session can restore them as unlabelled.

Class names and the Zenodo (PSKUS) -> ours code map come from handwash.labels.
"""
from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from handwash.labels import CLASSES, IGNORE, NUM_CLASSES, ZENODO_TO_OURS

SCHEMA = "handwash-own-v1"
CLASS_SCHEME_OURS = "ours8"
CLASS_SCHEME_PSKUS = "pskus"
UNLABELLED = IGNORE  # -1
CLASS_KEYS = ["other", "palm_to_palm", "back_of_hands", "between_fingers",
              "backs_of_fingers", "thumbs", "fingertips", "wrists"]
CLASS_NAMES = list(CLASSES)
REQUIRED_KEYS = ("labels", "is_ring_present", "is_armband_present", "is_long_nails_present")
FLAG_KEYS = ("is_ring_present", "is_armband_present", "is_long_nails_present")
DRAFT_SUFFIX = ".draft"


class LabelError(ValueError):
    """A label file or label array is invalid."""


class PartialLabelError(LabelError):
    """Tried to save with unlabelled frames and allow_partial=False."""


# ----------------------------------------------------------------------------- data model

@dataclass
class LabelData:
    codes: np.ndarray                      # [T] int, -1 = unlabelled, else 0-7 (our scheme)
    washing: np.ndarray                    # [T] int 0/1
    fps: float = 30.0
    ring: int = 0
    armband: int = 0
    long_nails: int = 0
    annotator: str = ""
    video: str = ""
    partial: bool = False
    updated_at: str = ""
    class_scheme: str = CLASS_SCHEME_OURS
    extra: dict = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(len(self.codes))

    def num_unlabelled(self) -> int:
        return int((self.codes == UNLABELLED).sum())


@dataclass(frozen=True)
class Segment:
    start: int      # first frame
    end: int        # one past the last frame (half open)
    code: int
    washing: int = 1

    @property
    def length(self) -> int:
        return self.end - self.start


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- paths

def _clip_root(video: Path) -> Path:
    """Folder that holds Videos/, Annotations/ and meta/ for this clip."""
    return video.parent.parent if video.parent.name == "Videos" else video.parent


def annotation_path(video: str | Path, annotator_index: int = 1) -> Path:
    video = Path(video)
    return _clip_root(video) / "Annotations" / f"Annotator{annotator_index}" / f"{video.stem}.json"


def meta_path(video: str | Path) -> Path:
    video = Path(video)
    return _clip_root(video) / "meta" / f"{video.stem}.json"


def csv_path(json_path: str | Path) -> Path:
    return Path(json_path).with_suffix(".csv")


def draft_path(json_path: str | Path) -> Path:
    p = Path(json_path)
    return p.with_name(p.name + DRAFT_SUFFIX)


def read_prompted_step(video: str | Path) -> str | None:
    """Best effort: describe the step the recorder asked for, from meta/<clip>.json."""
    p = meta_path(video)
    try:
        meta = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    for key in ("prompted_step", "step", "prompt", "prompted_step_name", "step_name", "class"):
        if key in meta and meta[key] not in (None, ""):
            v = meta[key]
            if isinstance(v, int) and 0 <= v < NUM_CLASSES:
                return f"{v} {CLASSES[v]}"
            return str(v)
    return None


# ----------------------------------------------------------------------------- validation

def validate_arrays(codes: np.ndarray, washing: np.ndarray, num_frames: int | None = None,
                    allow_unlabelled: bool = False) -> None:
    codes = np.asarray(codes)
    washing = np.asarray(washing)
    if codes.ndim != 1 or washing.ndim != 1 or len(codes) != len(washing):
        raise LabelError("codes and washing must be 1-D arrays of equal length")
    if num_frames is not None and len(codes) != num_frames:
        raise LabelError(f"label count {len(codes)} != video frame count {num_frames}")
    lo = UNLABELLED if allow_unlabelled else 0
    if len(codes) and (codes.min() < lo or codes.max() >= NUM_CLASSES):
        raise LabelError(f"codes must be in {lo}..{NUM_CLASSES - 1}")
    if len(washing) and not np.isin(washing, (0, 1)).all():
        raise LabelError("is_washing must be 0 or 1")


def validate_dict(d: dict, num_frames: int | None = None, allow_unlabelled: bool = False) -> None:
    """Validate a decoded label JSON (before scheme mapping)."""
    if not isinstance(d, dict):
        raise LabelError("label file must be a JSON object")
    for k in REQUIRED_KEYS:
        if k not in d:
            raise LabelError(f"missing required key: {k}")
    labels = d["labels"]
    if not isinstance(labels, list):
        raise LabelError("'labels' must be a list")
    if num_frames is not None and len(labels) != num_frames:
        raise LabelError(f"label count {len(labels)} != video frame count {num_frames}")
    if "num_frames" in d and d["num_frames"] != len(labels):
        raise LabelError(f"num_frames {d['num_frames']} != len(labels) {len(labels)}")
    lo = UNLABELLED if allow_unlabelled else 0
    for i, item in enumerate(labels):
        if not isinstance(item, dict) or "code" not in item or "is_washing" not in item:
            raise LabelError(f"labels[{i}] needs 'code' and 'is_washing'")
        code, w = item["code"], item["is_washing"]
        if isinstance(code, bool) or not isinstance(code, int) or not lo <= code < NUM_CLASSES:
            raise LabelError(f"labels[{i}].code={code!r} outside {lo}..{NUM_CLASSES - 1}")
        if w not in (0, 1) or isinstance(w, bool):
            raise LabelError(f"labels[{i}].is_washing={w!r} must be 0 or 1")
    for k in FLAG_KEYS:
        if d[k] not in (0, 1):
            raise LabelError(f"{k} must be 0 or 1")


# ----------------------------------------------------------------------------- save

def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def frame_times_ms(num_frames: int, fps: float) -> np.ndarray:
    return np.arange(num_frames) * 1000.0 / fps


def csv_text(codes: np.ndarray, washing: np.ndarray, fps: float) -> str:
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["frame_time", "is_washing", "movement_code"])
    for t, wash, code in zip(frame_times_ms(len(codes), fps), washing, codes):
        w.writerow([f"{t:.3f}", int(wash), int(code)])
    return buf.getvalue()


def _label_dict(data: LabelData, codes: np.ndarray, washing: np.ndarray, partial: bool,
                unlabelled_ranges: list[list[int]]) -> dict:
    d = {
        "labels": [{"code": int(c), "is_washing": int(w)} for c, w in zip(codes, washing)],
        "is_ring_present": int(data.ring),
        "is_armband_present": int(data.armband),
        "is_long_nails_present": int(data.long_nails),
        "schema": SCHEMA,
        "class_scheme": CLASS_SCHEME_OURS,
        "fps": float(data.fps),
        "num_frames": int(len(codes)),
        "annotator": data.annotator,
        "video": data.video,
        "updated_at": data.updated_at or now_iso(),
    }
    if partial:
        d["partial"] = True
        d["unlabelled_ranges"] = unlabelled_ranges
    return d


def save_labels(json_path: str | Path, data: LabelData, allow_partial: bool = False) -> Path:
    """Write the JSON + CSV twin atomically. Raises PartialLabelError on unlabelled frames."""
    json_path = Path(json_path)
    codes = np.asarray(data.codes).astype(int)
    washing = np.asarray(data.washing).astype(int)
    validate_arrays(codes, washing, allow_unlabelled=True)
    unl = codes == UNLABELLED
    if unl.any() and not allow_partial:
        raise PartialLabelError(f"{int(unl.sum())} unlabelled frame(s); refusing to save "
                                f"(use allow_partial to save them as code 0)")
    ranges = [[s, s + n] for v, s, n in run_length_encode(unl.astype(int)) if v == 1]
    out_codes = np.where(unl, 0, codes)
    out_wash = np.where(unl, 0, washing)
    data.updated_at = now_iso()
    d = _label_dict(data, out_codes, out_wash, bool(unl.any()), ranges)
    # CSV first, JSON last: the JSON is the file that marks the clip as done.
    _atomic_write(csv_path(json_path), csv_text(out_codes, out_wash, data.fps))
    _atomic_write(json_path, json.dumps(d))
    draft = draft_path(json_path)
    if draft.exists():
        draft.unlink()
    return json_path


def save_draft(json_path: str | Path, data: LabelData) -> Path:
    """Autosave of work in progress (unlabelled frames kept as -1). Not a final label file."""
    p = draft_path(json_path)
    codes = np.asarray(data.codes).astype(int)
    washing = np.asarray(data.washing).astype(int)
    validate_arrays(codes, washing, allow_unlabelled=True)
    data.updated_at = now_iso()
    d = _label_dict(data, codes, washing, False, [])
    d["draft"] = True
    _atomic_write(p, json.dumps(d))
    return p


# ----------------------------------------------------------------------------- load

def map_codes(codes: np.ndarray, class_scheme: str) -> np.ndarray:
    """Map file codes into OUR scheme. 'pskus' (Zenodo) turns 7 (faucet) into 0; 'ours8' keeps 7."""
    codes = np.asarray(codes, dtype=int)
    if class_scheme == CLASS_SCHEME_OURS:
        return codes.copy()
    if class_scheme == CLASS_SCHEME_PSKUS:
        out = codes.copy()
        ok = codes >= 0
        out[ok] = ZENODO_TO_OURS[codes[ok]]
        return out
    raise LabelError(f"unknown class_scheme {class_scheme!r}")


def load_labels(path: str | Path, class_scheme: str | None = None, num_frames: int | None = None,
                fps: float | None = None, allow_unlabelled: bool = False) -> LabelData:
    """Read one of our files or a PSKUS file.

    class_scheme: "pskus" maps code 7 -> 0, "ours8" keeps 7. None (default) trusts the file's own
    "class_scheme" key and treats a file without one as PSKUS (ours always carry the key).
    fps is only needed for files without an "fps" key (PSKUS); default 30.
    """
    path = Path(path)
    try:
        d = json.loads(path.read_text())
    except ValueError as e:
        raise LabelError(f"{path}: not valid JSON ({e})") from e
    validate_dict(d, num_frames=num_frames, allow_unlabelled=allow_unlabelled)
    scheme = class_scheme or d.get("class_scheme") or CLASS_SCHEME_PSKUS
    codes = map_codes(np.array([x["code"] for x in d["labels"]], dtype=int), scheme)
    washing = np.array([x["is_washing"] for x in d["labels"]], dtype=int)
    if d.get("partial"):  # restore the frames that were saved as filler
        for s, e in d.get("unlabelled_ranges", []):
            codes[s:e] = UNLABELLED
            washing[s:e] = 0
    known = {"labels", *FLAG_KEYS, "schema", "class_scheme", "fps", "num_frames", "annotator",
             "video", "updated_at", "partial", "unlabelled_ranges", "draft"}
    return LabelData(
        codes=codes, washing=washing, fps=float(d.get("fps") or fps or 30.0),
        ring=d["is_ring_present"], armband=d["is_armband_present"],
        long_nails=d["is_long_nails_present"], annotator=d.get("annotator", ""),
        video=d.get("video", ""), partial=bool(d.get("partial", False)),
        updated_at=d.get("updated_at", ""), class_scheme=CLASS_SCHEME_OURS,
        extra={k: v for k, v in d.items() if k not in known})


def is_fully_labelled(json_path: str | Path, num_frames: int | None = None) -> bool:
    """True when a final (non-partial) valid label file exists for this annotator."""
    try:
        data = load_labels(json_path, num_frames=num_frames)
    except (OSError, LabelError):
        return False
    return not data.partial and data.num_unlabelled() == 0


def load_predictions(path: str | Path, num_frames: int | None = None) -> np.ndarray:
    """Model predictions: our per-frame JSON, {"frames": [codes...]}, or a bare list of codes.

    Returns int codes [T] in our scheme (-1 where missing). Padded/truncated to num_frames.
    """
    d = json.loads(Path(path).read_text())
    items = d.get("frames", d.get("labels")) if isinstance(d, dict) else d
    if items is None:
        raise LabelError("predictions need a 'frames' or 'labels' list")
    codes = np.array([x["code"] if isinstance(x, dict) else x for x in items], dtype=int)
    scheme = d.get("class_scheme", CLASS_SCHEME_OURS) if isinstance(d, dict) else CLASS_SCHEME_OURS
    codes = map_codes(codes, scheme)
    if num_frames is not None and len(codes) != num_frames:
        fixed = np.full(num_frames, UNLABELLED, dtype=int)
        n = min(num_frames, len(codes))
        fixed[:n] = codes[:n]
        codes = fixed
    return codes


# ----------------------------------------------------------------------------- segments / RLE

def run_length_encode(values: Sequence[int] | np.ndarray) -> list[tuple[int, int, int]]:
    """[(value, start, length), ...] for consecutive equal values."""
    v = np.asarray(values)
    if v.size == 0:
        return []
    change = np.flatnonzero(v[1:] != v[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(v)]])
    return [(int(v[s]), int(s), int(e - s)) for s, e in zip(starts, ends)]


def frames_to_segments(codes: np.ndarray, washing: np.ndarray | None = None) -> list[Segment]:
    """Runs of identical (code, is_washing). Unlabelled frames come out as code -1."""
    codes = np.asarray(codes, dtype=int)
    washing = np.zeros_like(codes) if washing is None else np.asarray(washing, dtype=int)
    key = codes * 2 + washing  # distinct for every (code, washing); -1 and 0 never collide
    return [Segment(s, s + n, int(codes[s]), int(washing[s])) for _, s, n in run_length_encode(key)]


def segments_to_frames(segments: Iterable[Segment | tuple], num_frames: int,
                       fill_code: int = UNLABELLED, fill_washing: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Paint half-open segments (later ones win) onto per-frame arrays."""
    codes = np.full(num_frames, fill_code, dtype=int)
    washing = np.full(num_frames, fill_washing, dtype=int)
    for seg in segments:
        s = seg if isinstance(seg, Segment) else Segment(*seg)
        if not 0 <= s.start <= s.end <= num_frames:
            raise LabelError(f"segment {s} outside 0..{num_frames}")
        if not 0 <= s.code < NUM_CLASSES:
            raise LabelError(f"segment code {s.code} outside 0..{NUM_CLASSES - 1}")
        codes[s.start:s.end] = s.code
        washing[s.start:s.end] = s.washing
    return codes, washing


def default_washing(code: int) -> int:
    """Classes 1-7 are rubbing; class 0 is not unless the annotator says so."""
    return 1 if code >= 1 else 0


# ----------------------------------------------------------------------------- compare / merge

def agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of frames where both annotators gave the same label (unlabelled frames skipped)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise LabelError("annotations differ in length")
    ok = (a != UNLABELLED) & (b != UNLABELLED)
    return float((a[ok] == b[ok]).mean()) if ok.any() else float("nan")


def cohens_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa over frames labelled by both. Own implementation (no sklearn needed)."""
    a, b = np.asarray(a), np.asarray(b)
    ok = (a != UNLABELLED) & (b != UNLABELLED)
    a, b = a[ok], b[ok]
    if a.size == 0:
        return float("nan")
    labels = np.union1d(a, b)
    idx = {int(v): i for i, v in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        m[idx[int(x)], idx[int(y)]] += 1
    n = m.sum()
    po = np.trace(m) / n
    pe = float((m.sum(0) * m.sum(1)).sum()) / (n * n)
    if pe >= 1.0:  # both annotators used one identical label throughout
        return 1.0 if po >= 1.0 else 0.0
    return float((po - pe) / (1 - pe))


def compare_annotators(a: LabelData, b: LabelData) -> dict:
    if a.num_frames != b.num_frames:
        raise LabelError("annotations differ in length")
    return {
        "num_frames": a.num_frames,
        "code_agreement": agreement(a.codes, b.codes),
        "washing_agreement": agreement(a.washing, b.washing),
        "code_kappa": cohens_kappa(a.codes, b.codes),
        "washing_kappa": cohens_kappa(a.washing, b.washing),
        "disagreement_frames": int(disagreement_mask(a.codes, b.codes).sum()),
    }


def disagreement_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True where both are labelled and differ."""
    a, b = np.asarray(a), np.asarray(b)
    return (a != UNLABELLED) & (b != UNLABELLED) & (a != b)


def merge_annotators(a: LabelData, b: LabelData) -> LabelData:
    """Frames where the two annotators agree keep their label; the rest become unlabelled (-1)."""
    if a.num_frames != b.num_frames:
        raise LabelError("annotations differ in length")
    same = (a.codes == b.codes) & (a.washing == b.washing)
    return LabelData(
        codes=np.where(same, a.codes, UNLABELLED), washing=np.where(same, a.washing, 0),
        fps=a.fps, ring=int(a.ring or b.ring), armband=int(a.armband or b.armband),
        long_nails=int(a.long_nails or b.long_nails), annotator=f"{a.annotator}+{b.annotator}",
        video=a.video, partial=bool((~same).any()))
