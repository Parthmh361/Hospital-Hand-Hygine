"""Turn per-frame predictions into a PASS / FAIL result for one hand rub."""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .labels import CLASSES, STEPS


@dataclass(frozen=True)
class Rules:
    """A step counts when its TOTAL time reaches min_step_s. Real steps last a median of 1.5 s and
    are often interrupted, so requiring one unbroken 2 s run would reject most genuine steps."""
    min_step_s: float = 1.0
    min_total_s: float = 20.0          # hand rub 20 s; use 40 for soap and water
    smooth_s: float = 0.7
    min_run_s: float = 0.4             # shorter flickers are ignored
    active_threshold: float = 0.5      # how sure the model must be that the hands are rubbing
    required_steps: tuple[int, ...] = STEPS
    profile: str = "full"              # "duration_only": ward boy / attendant rule


@dataclass
class RubResult:
    """Event for the rules engine. Contains no image data."""
    started_at: str
    ended_at: str
    duration_s: float
    per_step_seconds: dict[int, float]
    steps_covered: list[int]
    steps_missed: list[int]
    passed: bool
    message: str
    grading_profile: str
    model_version: str
    not_graded: list[int] = field(default_factory=list)
    per_step_unclear: dict[int, float] = field(default_factory=dict)    # seconds that looked like the step, but not clearly
    per_step_quality: dict[int, float] = field(default_factory=dict)    # 0-1: how likely the step was really done right
    steps_improper: list[int] = field(default_factory=list)            # attempted, but not done properly
    timeline: list[list[float]] = field(default_factory=list)         # [step, start s, end s]; 0 = no step
    person_id: str | None = None
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self) -> dict:
        return asdict(self)


def runs(x: np.ndarray) -> list[tuple[int, int, int]]:
    """[(value, start, end)] for each run of equal values."""
    if len(x) == 0:
        return []
    cut = np.flatnonzero(np.diff(x)) + 1
    s, e = np.r_[0, cut], np.r_[cut, len(x)]
    return [(int(x[a]), int(a), int(b)) for a, b in zip(s, e)]


def smooth(p: np.ndarray, width: int) -> np.ndarray:
    """Centred moving average over time, correct at the edges."""
    if width <= 1 or len(p) == 0:
        return p
    p2 = p if p.ndim == 2 else p[:, None]
    half = width // 2
    c = np.vstack([np.zeros((1, p2.shape[1])), np.cumsum(p2, 0, dtype=np.float64)])
    lo, hi = np.maximum(0, np.arange(len(p2)) - half), np.minimum(len(p2), np.arange(len(p2)) + half + 1)
    out = (c[hi] - c[lo]) / (hi - lo)[:, None]
    return out if p.ndim == 2 else out[:, 0]


@dataclass(frozen=True)
class Calibration:
    """How often the model is right, by step and by confidence, measured on validation videos.

    quality(): the share of validation frames at that confidence that really showed that step.
    min_conf: below it, a frame is counted as "unclear" instead of crediting the step.
    """
    edges: tuple[float, ...]
    precision: dict[int, tuple[float, ...]]
    min_conf: dict[int, float]

    @classmethod
    def load(cls, path: Path) -> "Calibration | None":
        if not path.exists():
            return None
        d = json.loads(path.read_text())
        return cls(tuple(d["edges"]), {int(k): tuple(v) for k, v in d["precision"].items()},
                   {int(k): float(v) for k, v in d["min_conf"].items()})

    def quality(self, step: np.ndarray, conf: np.ndarray) -> np.ndarray:
        b = np.clip(np.searchsorted(self.edges, conf, side="right") - 1, 0, len(self.edges) - 2)
        table = np.array([self.precision.get(c, (1.0,) * (len(self.edges) - 1)) for c in range(int(max(step.max(initial=0), 7)) + 1)])
        return table[step, b]

    def sure(self, step: np.ndarray, conf: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """scale 0 = every recognised frame counts, 1 = the cut-offs tuned on validation."""
        need = scale * np.array([self.min_conf.get(c, 0.0) for c in range(int(max(step.max(initial=0), 7)) + 1)])
        return (step == 0) | (conf >= need[step])


def decode_detail(step_prob: np.ndarray, active_prob: np.ndarray, rules: Rules, fps: float, calib: Calibration | None = None,
                  present: np.ndarray | None = None):
    """-> step [T], rubbing [T] bool, confidence [T], sure [T] bool, quality [T] (0-1).
    present: frames where the hand finder saw hands; with it, those frames also count as rubbing."""
    w = max(1, round(rules.smooth_s * fps)) | 1
    sp = smooth(step_prob, w) if len(step_prob) else np.zeros((0, 8))
    step = sp.argmax(1) if len(sp) else np.zeros(0, int)
    conf = sp[np.arange(len(sp)), step] if len(sp) else np.zeros(0)
    rubbing = smooth(active_prob, w) >= rules.active_threshold
    if present is not None and len(present) == len(rubbing):
        rubbing = rubbing | np.asarray(present, bool)
    step = np.where(rubbing, step, 0)
    for v, a, b in runs(step):
        if v and (b - a) < rules.min_run_s * fps:
            step[a:b] = 0
    if calib is None:
        return step, rubbing, conf, np.ones(len(step), bool), conf
    return step, rubbing, conf, calib.sure(step, conf), calib.quality(step, conf)


def decode(step_prob: np.ndarray, active_prob: np.ndarray, rules: Rules, fps: float):
    """-> (step [T], rubbing [T] bool) after smoothing and flicker removal."""
    return decode_detail(step_prob, active_prob, rules, fps)[:2]


def grade(step: np.ndarray, rubbing: np.ndarray, rules: Rules, fps: float, model_version: str = "",
          started_at: datetime | None = None, ended_at: datetime | None = None, person_id=None,
          sure: np.ndarray | None = None, quality: np.ndarray | None = None,
          credit: dict[int, np.ndarray] | None = None) -> RubResult:
    """A step is credited only with the frames where the model is sure of it (all frames without calibration).
    A required step that would have been credited with its unclear frames is "not done properly"."""
    step = np.asarray(step)
    sure = np.ones(len(step), bool) if sure is None else np.asarray(sure, bool)
    sec = {s: round(float(((step == s) & sure).sum() / fps), 2) for s in STEPS}
    if credit is not None:          # lenient: frames where the step is also a likely second choice count too
        sec = {s: round(float(np.asarray(credit[s]).sum() / fps), 2) for s in STEPS}
    unclear = {s: round(float(((step == s) & ~sure).sum() / fps), 2) for s in STEPS}
    qual = {s: round(float(np.asarray(quality)[step == s].mean()), 2) for s in STEPS
            if quality is not None and (step == s).any()}
    duration = round(float(np.asarray(rubbing).sum() / fps), 1)
    covered = [s for s in STEPS if sec[s] >= rules.min_step_s]
    steps_graded = rules.profile == "full"
    missed = [s for s in rules.required_steps if s not in covered] if steps_graded else []
    improper = [s for s in missed if unclear[s] > 0 and sec[s] + unclear[s] >= rules.min_step_s]
    long_enough = duration >= rules.min_total_s
    parts = []
    if [s for s in missed if s not in improper]:
        parts.append("Missed: " + ", ".join(CLASSES[s] for s in missed if s not in improper) + ".")
    if improper:
        parts.append("Not done properly: " + ", ".join(CLASSES[s] for s in improper) + ".")
    if not long_enough:
        parts.append(f"{int(duration)} s of {rules.min_total_s:g} s")
    now = datetime.now().astimezone()
    return RubResult(
        started_at=(started_at or now).isoformat(), ended_at=(ended_at or now).isoformat(),
        duration_s=duration, per_step_seconds=sec, steps_covered=covered, steps_missed=missed,
        passed=not missed and long_enough, message=" ".join(parts) or f"Passed. {int(duration)} s",
        grading_profile=rules.profile, model_version=model_version, person_id=person_id,
        not_graded=[s for s in STEPS if s not in rules.required_steps] if steps_graded else list(STEPS),
        per_step_unclear=unclear, per_step_quality=qual, steps_improper=improper,
        timeline=[[v, round(a / fps, 1), round(b / fps, 1)] for v, a, b in runs(step)])
