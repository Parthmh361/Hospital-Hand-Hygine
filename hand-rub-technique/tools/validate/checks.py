"""Pure functions: agreement, kappa, consensus statistics, margins, statistics.csv repair. No I/O."""
from __future__ import annotations

import re

import numpy as np

from handwash.labels import IGNORE, NUM_CLASSES, consensus, mask_transitions

MERGED = re.compile(r"(\d+\.\d)(\d+\.\d)")


def repair_stats_row(row: list[str], header: list[str]) -> dict:
    """Official statistics.csv has a missing comma: washing_duration and movement_1 merged
    ('32.71.1' -> 32.7, 1.1). Returns a dict keyed by the *intended* header; adds '_repaired'."""
    full = list(header)
    if len(row) == len(header) - 1 and "washing_duration" in header:
        i = header.index("washing_duration")
        m = MERGED.fullmatch(row[i])
        if m:
            row = row[:i] + [m.group(1), m.group(2)] + row[i + 1:]
            d = dict(zip(full, row))
            d["_repaired"] = True
            return d
    d = dict(zip(full, row))
    d["_repaired"] = False
    return d


def kappa_from_confusion(c: np.ndarray) -> float:
    """Cohen's kappa from a [k,k] confusion matrix (rows annotator A, cols annotator B)."""
    c = np.asarray(c, float)
    n = c.sum()
    if n == 0:
        return float("nan")
    po = np.trace(c) / n
    pe = (c.sum(0) * c.sum(1)).sum() / n ** 2
    return float("nan") if pe >= 1 else float((po - pe) / (1 - pe))


def cohen_kappa(a: np.ndarray, b: np.ndarray, k: int = NUM_CLASSES) -> float:
    c = np.zeros((k, k))
    np.add.at(c, (np.asarray(a), np.asarray(b)), 1)
    return kappa_from_confusion(c)


def fleiss_kappa(counts: np.ndarray) -> float:
    """counts [N subjects, k categories]; every row sums to the same number of raters."""
    counts = np.asarray(counts, float)
    n = counts.sum(1)[0]
    p_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    pbar = p_i.mean()
    pj = counts.sum(0) / counts.sum()
    pe = (pj ** 2).sum()
    return float("nan") if pe >= 1 else float((pbar - pe) / (1 - pe))


def fleiss_from_pooled(n_frames: float, sum_p: float, cat_totals: np.ndarray, n_raters: int) -> float:
    pj = np.asarray(cat_totals, float) / (n_frames * n_raters)
    pe = (pj ** 2).sum()
    return float("nan") if pe >= 1 else float((sum_p / n_frames - pe) / (1 - pe))


def agreement_stats(codes: np.ndarray, washing: np.ndarray, margin: int, k: int = NUM_CLASSES) -> dict:
    """codes [A,T] in OUR scheme, washing [A,T] 0/1. Sufficient statistics (summable over videos)."""
    codes = np.asarray(codes)
    washing = np.asarray(washing).astype(int)
    a, t = codes.shape
    eff = np.where(washing == 1, codes, 0)
    all_wash = washing.all(0)
    exact = (codes == codes[0]).all(0) & all_wash
    out = {"n_annotators": a, "frames": int(t), "all_washing_frames": int(all_wash.sum()),
           "exact_agree_frames": int(exact.sum()), "pairs": {}}
    for i in range(a):
        for j in range(i + 1, a):
            c_all = np.zeros((k, k), int)
            np.add.at(c_all, (eff[i], eff[j]), 1)
            both = (washing[i] == 1) & (washing[j] == 1)
            c_w = np.zeros((k, k), int)
            np.add.at(c_w, (codes[i][both], codes[j][both]), 1)
            c_2 = np.zeros((2, 2), int)
            np.add.at(c_2, (washing[i], washing[j]), 1)
            out["pairs"][f"{i}-{j}"] = {"all": c_all.tolist(), "wash": c_w.tolist(), "is_washing": c_2.tolist()}
    if a >= 3:
        cnt = np.stack([(eff == v).sum(0) for v in range(k)], 1).astype(float)
        p_i = ((cnt ** 2).sum(1) - a) / (a * (a - 1))
        out["fleiss"] = {"n_raters": a, "sum_p": float(p_i.sum()), "cat_totals": cnt.sum(0).tolist()}
    step, active = consensus(codes, washing, wrists_labelled=False)
    masked = mask_transitions(step, margin)
    out["majority_kept"] = int((step != IGNORE).sum())
    out["margin_kept"] = int((masked != IGNORE).sum())
    out["lost_to_margin"] = out["majority_kept"] - out["margin_kept"]
    out["active_frames"] = int((active == 1).sum())
    return out


def consensus_loss(step: np.ndarray, margin: int) -> tuple[int, int]:
    """(frames with a strict-majority label, frames lost to the +-margin transition mask)."""
    kept = int((step != IGNORE).sum())
    return kept, kept - int((mask_transitions(step, margin) != IGNORE).sum())
