"""Live faults: what is going wrong right now, in words a person can act on."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .labels import CLASSES, STEPS
from .scoring import RubResult, Rules, runs

LOST_S, PAUSED_S, UNKNOWN_S, SHOW_SHORT_S, UNCLEAR_S = 1.0, 1.5, 2.5, 4.0, 1.5

# What to correct when a step is attempted but does not look right (WHO hand hygiene posters).
TIPS = {
    1: "Rub palm against palm, flat, with the fingers together.",
    2: "Put the right palm on the back of the left hand with the fingers interlaced, then swap hands.",
    3: "Palm to palm with the fingers spread and interlaced, sliding between them.",
    4: "Interlock the fingers, bend them, and rub the backs of the fingers against the opposite palm.",
    5: "Clasp each thumb in the other palm and rotate around it; do both thumbs.",
    6: "Rub the fingertips of each hand in circles in the opposite palm, backwards and forwards.",
    7: "Grip each wrist with the other hand and rotate; do both wrists.",
}
DARK, SMALL = 45, 0.13      # mean brightness (0-255); hand size as a share of the picture's shorter side


@dataclass(frozen=True)
class Fault:
    code: str               # hands_lost | paused | not_a_step | too_short | too_dark | too_far | missed | short_rub
    text: str
    step: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def live_faults(step: np.ndarray, rubbing: np.ndarray, since_hand_s: float, rules: Rules, fps: float,
                brightness: float | None = None, hand_size: float | None = None, sure: np.ndarray | None = None) -> list[Fault]:
    """Faults at the last frame of the rub so far, most urgent first."""
    if since_hand_s >= LOST_S:
        return [Fault("hands_lost", "I can't see your hands. Bring them back into the box.")]
    out = []
    if brightness is not None and brightness < DARK:
        out.append(Fault("too_dark", "Too dark to judge. Turn on a light."))
    if hand_size is not None and hand_size < SMALL:
        out.append(Fault("too_far", "Hands are too far away. Move closer to the camera."))
    paused, unknown = round(PAUSED_S * fps), round(UNKNOWN_S * fps)
    if len(step) >= paused and not rubbing[-paused:].any():
        out.append(Fault("paused", "Rubbing has stopped. Keep going."))
    elif len(step) >= unknown and (step[-unknown:] == 0).all():
        out.append(Fault("not_a_step", "That movement isn't one of the steps."))
    unclear = round(UNCLEAR_S * fps)
    if sure is not None and len(step) >= unclear and step[-1] and (step[-unclear:] == step[-1]).all() and not sure[-unclear:].any():
        out.append(Fault("unclear", f"{CLASSES[int(step[-1])].capitalize()} doesn't look right yet. {TIPS[int(step[-1])]}", int(step[-1])))
    done = [(v, b) for v, _, b in runs(step) if v]
    if step.size and step[-1] == 0 and done and len(step) - done[-1][1] < 2:
        done = done[:-1]                      # may still be the same step flickering
    elif step.size and step[-1]:
        done = done[:-1]
    if done:
        s, end = done[-1]
        total = (step == s).sum() / fps
        if s in rules.required_steps and s != step[-1] and total < rules.min_step_s and (len(step) - end) / fps <= SHOW_SHORT_S:
            out.append(Fault("too_short", f"{CLASSES[s].capitalize()} was too short: {total:.1f} s of {rules.min_step_s:g} s.", s))
    return out


def final_faults(res: RubResult, rules: Rules) -> list[Fault]:
    out = []
    for s in res.steps_missed:
        t = res.per_step_seconds[s]
        if s in res.steps_improper:
            out.append(Fault("improper", f"{CLASSES[s].capitalize()}: not done properly. {TIPS[s]}", s))
            continue
        out.append(Fault("too_short", f"{CLASSES[s].capitalize()}: only {t:.1f} s, needs {rules.min_step_s:g} s", s) if t >= rules.min_run_s
                   else Fault("missed", f"{CLASSES[s].capitalize()}: not done", s))
    if res.duration_s < rules.min_total_s:
        out.append(Fault("short_rub", f"Rubbed for {int(res.duration_s)} s, needs {rules.min_total_s:g} s"))
    return out


def next_step(res: RubResult | None, rules: Rules) -> int | None:
    """First required step still to do, in the WHO order."""
    return next((s for s in STEPS if s in rules.required_steps and (res is None or s not in res.steps_covered)), None)
