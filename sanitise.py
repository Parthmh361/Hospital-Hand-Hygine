"""Is this person rubbing their hands, and since when?

It tells THAT and WHEN hands are rubbed, not how well: technique belongs to the hand-rub module.
Each picture gives a little evidence for or against, from the second opinion (verify.py) and from how the hands are held
(contact.py). Evidence adds up over time, so one bad picture cannot start or end a rub, and a rub is said to have begun
where its evidence began, not where it became convincing.
"""
import numpy as np

from contact import FEATURES
from recognise import odds

APART, LEAN, ELBOW = (FEATURES.index(name) for name in ("hands apart", "lean", "elbow bend"))
ANSWERS = ("rubbing", "patient", "equipment", "surroundings", "free")

# How much each cue speaks for rubbing; the last number is the starting point. Learned from the practice scenes by
# activity/sanitised.py, which prints them. Hands together, body upright, elbows bent, and no table or chart in reach.
WEIGHTS = np.array([.44, .32, -.02, -.98, .01, .81, 5.70, -3.79, -4.25, -6.68, .98])


def cues(hands, asked):
    """What the weights apply to. hands: contact.measure's answer; asked: the second opinion's, or None."""
    said = [odds(asked[a]) for a in ANSWERS] + [1] if asked else [0] * 6
    x = np.mean([x for x, _ in hands.values()], 0) if hands else None
    both = len(hands) == 2
    return np.array([*said, 1 - min(x[APART], 1) if both else 0, both, x[LEAN] if hands else .2, x[ELBOW] if hands else .5, 1], float)


class Rubbing:
    """Feed it the recogniser's rows in order. Adds "rubbing" to each staff member: since when, or None.
    caution: extra evidence asked for, because people rub their hands for only a small part of the time.
    patience: how much evidence starts or ends a rub; clear pictures bring it together in about a second."""

    def __init__(self, weights=WEIGHTS, caution=1.0, patience=1.8):
        self.weights, self.caution, self.patience = weights, caution, patience
        self.asked, self.state = {}, {}

    def __call__(self, row):
        t = row["t"]
        for p in row["people"]:
            if p["role"] != "staff":
                continue
            answer = row.get("asked", {}).get((t, p["raw"]))
            if answer:
                self.asked[p["id"]] = t, answer
            when, asked = self.asked.get(p["id"], (-9, None))
            asked = asked if t - when <= 1.3 else None          # as long as the recogniser trusts an answer
            last, total, began = self.state.get(p["id"], (-9, 0, 0))
            if t - last > 2:                                    # new, or back after a while
                last, total, began = t, -self.patience, t
            if p["hands"] or asked:
                evidence = np.clip(cues(p["hands"], asked) @ self.weights - self.caution, -4, 4)
            else:
                evidence = -.5                                  # hands out of sight: a rub is soon no longer known to go on
            total = np.clip(total + evidence * min(t - last, .2), -self.patience, self.patience)
            if total <= -self.patience:
                began = t
            self.state[p["id"]] = t, total, began
            p["rubbing"] = began if total > 0 else None
        return row
