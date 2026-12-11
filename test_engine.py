"""python test_engine.py: run every scripted scenario and compare with the known answers."""
from engine import Engine
from sim import A, DOOR, MID, PATIENT_A, SCENARIOS, ZONES, play


def run(script):
    engine, events = Engine(ZONES), []
    for t, people, rub in play(script):
        events += engine.update(t, people)
        if rub:
            track, new = engine.rub(**rub)
            assert track == 1, f"rub given to {track}"
            events += new
    return events


def test_scenarios():
    failed = 0
    for name, (script, expected) in SCENARIOS.items():
        events = run(script)
        got = [(e["moment"], e["zone"], e["result"]) for e in events if (e["moment"] or e["result"] == "unknown") and e["result"] != "activity"]
        ok = sorted(got, key=str) == sorted(expected, key=str)
        failed += not ok
        print("ok  " if ok else "FAIL", name, "" if ok else f"\n     expected {expected}\n     got      {got}")
        assert not any(e["track"] == 900 for e in events), "the patient was judged"
    assert not failed, f"{failed} scenarios failed"


def test_rub_with_nobody_there():
    track, events = Engine(ZONES).rub(True, 24, [], "Sanitiser A")
    assert track is None and events[0]["result"] == "unassigned"


def test_rub_at_the_bedside():
    """A rub done while standing at the bed ends the contact: the leave counts as clean."""
    script = [("walk", 2, DOOR), ("walk", 2, MID), ("walk", 2, A), ("touch", 6, PATIENT_A)]
    engine, events = Engine(ZONES), []
    for t, people, _ in play(script):
        events += engine.update(t, people)
    engine.tracks[1].span("station", "Sanitiser A").mark(t, 3)
    events += engine.rub(True, 22, [], "Sanitiser A")[1] + engine.update(t + .1, people)
    assert [(e["moment"], e["result"]) for e in events if e["moment"] == 4] == [(4, "activity"), (4, "compliant")]


def test_standing_in_front_of_the_bed():
    """contact.py says no hand touches anything: a wrist drawn over the bed is then not a contact."""
    engine = Engine(ZONES)
    for t, people, _ in play(SCENARIOS["moment 1 missed"][0]):
        assert not [e for e in engine.update(t, [{**p, "touch": {}} for p in people]) if e["moment"]]


def test_activities():
    """Stage 1: the same 5 activities are found whether or not hands were rubbed."""
    found = lambda name: [e["moment"] for e in run(SCENARIOS[name][0]) if e["result"] == "activity"]
    assert found("correct visit") == found("moment 4 missed") == found("moment 1 missed") == [1, 4]
    assert found("moment 5 missed") == [5] and found("walk past the bed") == []
    assert sorted(found("tray: rub, supplies, patient")) == [1, 2, 4]
    assert 3 in found("moment 3 missed")


def test_incident_report():
    """A miss explains itself and marks the bed that was left, not the one reached next."""
    miss = next(e for e in run(SCENARIOS["bed to bed without a rub"][0]) if e["alert"])
    assert miss["moment"] == 4 and "Bed A to Bed B" in miss["detail"]
    assert miss["info"]["point"][0] < .3, miss["info"]["point"]
    assert [text for _, _, text in miss["info"]["story"]][-1] == "Moment 4 missed"
    failed = next(e for e in run(SCENARIOS["failed rub does not count"][0]) if e["result"] == "technique")
    assert failed["info"]["missed_steps"] == ["thumbs", "fingertips"]


def test_timing_of_a_rub():
    """The start of a rub counts, a late one says how late, and the ward camera needs no sanitiser zone."""
    late = next(e for e in run(SCENARIOS["rub too late"][0]) if e["result"] == "late")
    assert late["info"]["late"] == 6 and "6 s too late" in late["detail"] and not late["alert"], late
    seen = next(e for e in run(SCENARIOS["pocket rub"][0]) if e["result"] == "rub")
    assert seen["zone"] is None and 22 <= seen["info"]["seconds"] <= 24, seen
    gone = next(e for e in run(SCENARIOS["leaves the picture before the limit"][0]) if e["moment"] == 4 and e["result"] == "unknown")
    assert not gone["alert"] and "left the picture" in gone["detail"]


if __name__ == "__main__":
    test_scenarios()
    test_rub_at_the_bedside()
    test_standing_in_front_of_the_bed()
    test_activities()
    test_incident_report()
    test_timing_of_a_rub()
    test_rub_with_nobody_there()
    print("all passed")
