"""Class scheme, dataset-code mapping and label consensus. Pure numpy, no I/O."""
from __future__ import annotations

import re

import numpy as np

# Our 8 classes. NOTE: in the Zenodo datasets (PSKUS, Jurmala, METC) code 7 means
# "turning off the faucet"; in OUR scheme 7 = wrists.
CLASSES = ["other", "palm to palm", "back of hands", "between fingers",
           "backs of fingers", "thumbs", "fingertips", "wrists"]
NUM_CLASSES = len(CLASSES)
STEPS = tuple(range(1, NUM_CLASSES))
WRISTS = 7
IGNORE = -1
# Training target for "some rubbing that is none of steps 1-6" in datasets that never label
# wrists: it may be class 0 OR class 7, so the loss must not punish either.
OTHER_OR_WRISTS = 100

ZENODO_TO_OURS = np.array([0, 1, 2, 3, 4, 5, 6, 0])
KAGGLE_ACTION_TO_OURS = {1: 1, 2: 2, 3: 2, 4: 3, 5: 4, 6: 4, 7: 5, 8: 5, 9: 6, 10: 6, 11: 7, 12: 7}
_KAGGLE_RE = re.compile(r"HandWash_(\d+)_A_(\d+)_G_?(\d+)")


def parse_kaggle_name(name: str) -> tuple[str, int, str]:
    """File name -> (person, our class, recording group)."""
    m = _KAGGLE_RE.search(name)
    if not m:
        raise ValueError(f"not a Kaggle hand-wash file name: {name}")
    return m.group(1), KAGGLE_ACTION_TO_OURS[int(m.group(2))], m.group(3)


def strict_majority(votes: np.ndarray, num_values: int) -> np.ndarray:
    """votes [annotators, T] -> value chosen by MORE than half of the annotators, else IGNORE."""
    counts = np.stack([(votes == v).sum(0) for v in range(num_values)])
    best = counts.argmax(0)
    return np.where(counts.max(0) * 2 > votes.shape[0], best, IGNORE)


def consensus(codes: np.ndarray, washing: np.ndarray, wrists_labelled: bool,
              faucet: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Combine annotators into (step, active), both [T].

    codes   [A, T] in OUR scheme; washing [A, T] 0/1; faucet [A, T] True where the annotator marked
            "turning off the faucet", which is certainly not wrists.
    step    0-7, OTHER_OR_WRISTS, or IGNORE where annotators disagree.
    active  1 rubbing, 0 not, IGNORE on a tie.
    """
    washing = washing.astype(int)
    active = strict_majority(washing, 2)
    step = strict_majority(np.where((washing == 1) | (codes == IGNORE), codes, 0), NUM_CLASSES)
    if not wrists_labelled:
        maybe = (step == 0) & (active != 0)
        if faucet is not None:
            maybe &= ~faucet.any(0)
        step = np.where(maybe, OTHER_OR_WRISTS, step)
    return step, active


def mask_transitions(labels: np.ndarray, margin: int) -> np.ndarray:
    """Set frames within `margin` frames of a label change to IGNORE (annotator reaction time).

    Entering or leaving an annotator disagreement is not a label change: those frames are already
    ignored, and masking around them again would throw away good step frames.
    """
    out, flat = labels.copy(), np.where(labels == OTHER_OR_WRISTS, 0, labels)
    for c in np.flatnonzero(flat[1:] != flat[:-1]) + 1:
        if flat[c] != IGNORE and flat[c - 1] != IGNORE:
            out[max(0, c - margin):c + margin] = IGNORE
    return out
