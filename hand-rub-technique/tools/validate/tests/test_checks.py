import numpy as np

from tools.validate import checks


def test_cohen_kappa_perfect_and_chance():
    a = np.array([0, 1, 2, 3, 1, 2])
    assert checks.cohen_kappa(a, a) == 1.0
    assert abs(checks.cohen_kappa(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))) < 1e-9


def test_fleiss_perfect():
    counts = np.array([[3, 0], [0, 3], [3, 0], [0, 3]])
    assert abs(checks.fleiss_kappa(counts) - 1.0) < 1e-9


def test_agreement_and_consensus_margin():
    codes = np.array([[1] * 20 + [2] * 20, [1] * 20 + [2] * 20, [1] * 20 + [3] * 20])
    wash = np.ones_like(codes)
    s = checks.agreement_stats(codes, wash, margin=3)
    assert s["frames"] == 40 and s["all_washing_frames"] == 40
    assert s["exact_agree_frames"] == 20
    assert s["majority_kept"] == 40            # 2 of 3 always agree
    assert s["lost_to_margin"] == 6            # +-3 around the 1->2 change
    assert "fleiss" in s and len(s["pairs"]) == 3


def test_repair_merged_statistics_columns():
    header = "filename,washing_duration,movement_1,movement_2".split(",")
    d = checks.repair_stats_row(["a.csv", "32.71.1", "2.4"], header)
    assert d["washing_duration"] == "32.7" and d["movement_1"] == "1.1" and d["_repaired"]
    d = checks.repair_stats_row(["a.csv", "32.7", "1.1", "2.4"], header)
    assert not d["_repaired"]
