"""Protocol definitions, step schedules and weak per-frame labels. Pure logic, no camera/OpenCV.

Time model: a clip starts at t=0 (start of the countdown). frame i is at t = i / fps.
Segments are half-open [start, end). Label frames: code 0/is_washing 0 outside rubbing,
prompted code/is_washing 1 inside a step window, code 0/is_washing 1 in uncertain margins.
`uncertain_frames` are [start, end) frame-index pairs (end exclusive).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from handwash.labels import CLASSES

CONFIG_PATH = Path(__file__).with_name("protocols.json")
SCHEMA = "handwash-own-v1"
CLASS_SCHEME = "ours8"
KEYS = [c.replace(" ", "_") for c in CLASSES]  # other, palm_to_palm, ... wrists
PERSON_RE = re.compile(r"^[A-Za-z0-9-]+$")  # no underscore: clip_id is underscore-separated
_EPS = 1e-9


def load_config(path: str | Path | None = None) -> dict:
    """Load protocol config (JSON). YAML is not supported (no PyYAML in the venv)."""
    p = Path(path) if path else CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def step_title(step: int, config: dict | None = None) -> str:
    cfg = config or load_config()
    return cfg["steps"][str(step)]["title"]


def step_instruction(step: int, config: dict | None = None) -> str:
    cfg = config or load_config()
    return cfg["steps"][str(step)]["instruction"]


@dataclass
class Segment:
    kind: str  # "countdown" | "go" | "tail"
    start: float
    end: float
    step: int | None = None

    @property
    def code(self) -> int:
        return self.step if (self.kind == "go" and self.step is not None) else 0


@dataclass
class Schedule:
    protocol: str
    kind: str  # "single_step" | "sequence"
    segments: list[Segment]
    prompted_step: int | None
    prompted_sequence: list[int] | None
    mistake_type: str | None
    skipped_steps: list[int]
    notice: str = ""
    margin_seconds: float = 0.5
    apply_margin: bool = False
    countdown_seconds: float = 3.0
    config: dict = field(default_factory=dict, repr=False)

    @property
    def total_seconds(self) -> float:
        return self.segments[-1].end

    @property
    def rub_seconds(self) -> float:
        return sum(s.end - s.start for s in self.segments if s.kind == "go")

    @property
    def step_or_seq(self) -> str:
        if self.prompted_step is not None:
            return f"s{self.prompted_step}"
        return "seq" + "".join(str(s) for s in (self.prompted_sequence or []))


def build_schedule(protocol: str, step: int | None = None, config: dict | None = None,
                   step_seconds: float | None = None, countdown_seconds: float | None = None,
                   tail_seconds: float | None = None, margin_seconds: float | None = None) -> Schedule:
    cfg = config or load_config()
    if protocol not in cfg["protocols"]:
        raise ValueError(f"unknown protocol {protocol!r}; choose from {sorted(cfg['protocols'])}")
    p = cfg["protocols"][protocol]
    d = cfg["defaults"]
    cd = float(countdown_seconds if countdown_seconds is not None else d["countdown_seconds"])
    tail = float(tail_seconds if tail_seconds is not None else d["tail_seconds"])
    margin = float(margin_seconds if margin_seconds is not None else d["boundary_margin_seconds"])
    segs: list[Segment] = []
    t = 0.0
    if cd > 0:
        segs.append(Segment("countdown", 0.0, cd))
        t = cd
    kind = p["kind"]
    prompted_step = None
    seq = None
    skipped: list[int] = []
    if kind == "single_step":
        if step is None or not (1 <= int(step) <= 7):
            raise ValueError("per_step protocol needs a step 1..7")
        prompted_step = int(step)
        dur = float(step_seconds if step_seconds is not None else p["step_seconds"])
        segs.append(Segment("go", t, t + dur, prompted_step))
        t += dur
    elif kind == "sequence":
        skip = [int(s) for s in p.get("skip", [])]
        seq = [int(s) for s in p["order"] if int(s) not in skip]
        skipped = sorted(skip)
        if step_seconds is not None:
            dur = float(step_seconds)
        elif "total_rub_seconds" in p:
            dur = float(p["total_rub_seconds"]) / len(seq)
        else:
            dur = float(p["step_seconds"])
        for s in seq:
            segs.append(Segment("go", t, t + dur, s))
            t += dur
    else:
        raise ValueError(f"unknown protocol kind {kind!r}")
    if tail > 0:
        segs.append(Segment("tail", t, t + tail))
    return Schedule(protocol=protocol, kind=kind, segments=segs, prompted_step=prompted_step,
                    prompted_sequence=seq, mistake_type=p.get("mistake_type"), skipped_steps=skipped,
                    notice=p.get("notice", ""), margin_seconds=margin, apply_margin=(kind == "sequence"),
                    countdown_seconds=cd, config=cfg)


def prompt_at(schedule: Schedule, t: float) -> dict:
    """What the UI should show at time t (seconds since clip start)."""
    total = schedule.total_seconds
    progress = min(max(t / total, 0.0), 1.0) if total > 0 else 1.0
    if t >= total - _EPS:
        return {"phase": "done", "step": None, "countdown": None, "segment_left": 0.0, "progress": 1.0,
                "title": "DONE", "instruction": "", "notice": schedule.notice}
    seg = next(s for s in schedule.segments if s.start - _EPS <= t < s.end - _EPS)
    left = seg.end - t
    out = {"phase": seg.kind, "step": seg.step, "countdown": None, "segment_left": left,
           "progress": progress, "title": "", "instruction": "", "notice": schedule.notice}
    cfg = schedule.config
    if seg.kind == "countdown":
        nxt = schedule.segments[1].step if len(schedule.segments) > 1 else None
        out["countdown"] = max(1, math.ceil(left - _EPS))
        out["step"] = nxt
        out["title"] = "GET READY" + (f": {step_title(nxt, cfg)}" if nxt else "")
        out["instruction"] = step_instruction(nxt, cfg) if nxt else "Get ready to rub"
    elif seg.kind == "go":
        out["title"] = f"STEP {seg.step}: {step_title(seg.step, cfg)}"
        out["instruction"] = step_instruction(seg.step, cfg)
    else:
        out["title"] = "STOP - hold still"
    return out


def _margin_zones(schedule: Schedule) -> list[tuple[float, float]]:
    """Time zones [a, b) around step boundaries and rub start/end, for sequence protocols."""
    if not schedule.apply_margin or schedule.margin_seconds <= 0:
        return []
    go = [s for s in schedule.segments if s.kind == "go"]
    m0 = schedule.margin_seconds
    zones = []
    for i, s in enumerate(go):
        dur = s.end - s.start
        # clamp so very short steps still keep a labelled core
        m = min(m0, 0.25 * dur)
        if i == 0:
            zones.append((s.start, s.start + m))
        else:
            prev = go[i - 1]
            mb = min(m0, 0.25 * dur, 0.25 * (prev.end - prev.start))
            zones.append((s.start - mb, s.start + mb))
        if i == len(go) - 1:
            zones.append((s.end - m, s.end))
    return zones


def frame_labels(schedule: Schedule, fps: float, num_frames: int) -> tuple[list[dict], list[list[int]]]:
    """Weak labels: exactly num_frames dicts {"code","is_washing"} + uncertain [start,end) ranges."""
    if fps <= 0:
        raise ValueError("fps must be > 0")
    zones = _margin_zones(schedule)
    labels: list[dict] = []
    uncertain_flags: list[bool] = []
    for i in range(num_frames):
        t = i / fps + _EPS
        code, washing, unc = 0, 0, False
        for s in schedule.segments:
            if s.start <= t < s.end:
                if s.kind == "go":
                    code, washing = s.code, 1
                break
        if washing and any(a <= t < b for a, b in zones):
            code, unc = 0, True
        labels.append({"code": code, "is_washing": washing})
        uncertain_flags.append(unc)
    ranges: list[list[int]] = []
    i = 0
    while i < num_frames:
        if uncertain_flags[i]:
            j = i
            while j < num_frames and uncertain_flags[j]:
                j += 1
            ranges.append([i, j])
            i = j
        else:
            i += 1
    return labels, ranges


def whole_clip_labels(code: int, num_frames: int) -> list[dict]:
    return [{"code": int(code), "is_washing": 1} for _ in range(num_frames)]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def label_document(labels: list[dict], fps: float, clip_id: str,
                   uncertain: list[list[int]] | None = None, weak: bool = True,
                   annotator: str = "auto-guided") -> dict:
    doc = {"labels": labels, "is_ring_present": 0, "is_armband_present": 0, "is_long_nails_present": 0,
           "schema": SCHEMA, "class_scheme": CLASS_SCHEME, "fps": float(fps), "num_frames": len(labels),
           "annotator": annotator, "video": f"{clip_id}.mp4", "updated_at": now_iso(), "weak": weak}
    if uncertain is not None:
        doc["uncertain_frames"] = uncertain
        doc["uncertain_frames_format"] = "[start, end) frame indices; labelled code 0, is_washing 1"
    return doc


def labels_csv(labels: list[dict], fps: float) -> str:
    rows = ["frame_time,is_washing,movement_code"]
    for i, l in enumerate(labels):
        rows.append(f"{i / fps * 1000.0:.3f},{l['is_washing']},{l['code']}")
    return "\n".join(rows) + "\n"


def make_clip_id(person: str, when: datetime, protocol: str, step_or_seq: str, n: int) -> str:
    if not PERSON_RE.match(person):
        raise ValueError("person id must be a pseudonym like p01 (letters, digits, '-', no underscore)")
    return f"{person}_{when.strftime('%Y%m%d-%H%M%S')}_{protocol}_{step_or_seq}_{n}"


def mask_source(source: str) -> str:
    """'0' -> 'webcam:0'; URL -> same URL with the host replaced by '<ip>'."""
    s = str(source)
    if s == "synthetic":
        return "synthetic"
    if s.isdigit():
        return f"webcam:{s}"
    return re.sub(r"(://)(?:[^@/]*@)?[^/:]+", r"\1<ip>", s, count=1)
