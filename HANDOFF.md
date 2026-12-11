# Handoff, 2026-12-11: read this first in a new session

Rub timing work: .cache/HANDOFF_RUB.md (written by its agent)

## Results so far
| Scored against every real contact I labelled | Found | Reports right |
|---|---|---|
| Practice, old system (12 scenes) | 20/44 (45%) | 20/33 (61%) |
| Practice, new version, models never saw the scene | 30/43 (70%) | 30/46 (65%) |
| Validation round 2 (7 scenes) | 13/21 (62%, margin 41-79%) | 13/24 (54%, margin 35-72%) |
| Same, moments 4 and 5 as one | 15/21 (71%) | 15/24 (62%) |

Auditors' marks: 15/17, but DO NOT quote it as accuracy. Its window is 14 s wide, it accepts 1 for 2 and 3 for 4, and at least
4 hits (003 M1, 006 M1, 010 M1, 027 M5) came from reports my labels call wrong. It is not comparable with round 1 (8/17).
Validation rounds used: 2 of 3. Final test: NOT run, no final scene processed; zones and labels locked in activity/locked.sha256.

## New version (experiment code, not yet in recognise.py or the dashboard)
- activity/labels.py, labels_unseen.py: every contact per person; `changes()` gives the true arrivals and leavings.
- .cache/exp2.py: cuts close-ups (012, 022, 034), trains on the full labels. .cache/exp3.py: visits and scoring.
- .cache/round2.py: validation; models in .cache/round2_touch.pkl; output in activity/rounds/round2.txt (hashes next to it).
- Chosen: "joint" mix, default Steady, visit ends after 5 s without touch, or after 1.5 s if rubbing or far away.
- Tried and not better: separate touch and kind models (equal at best), other pauses, longer look-ahead.

## Known weak spots
- 010 is the worst scene (1 of 4): passing things to the patient from the locker. 029 and 027: chart held in the air is lost.
- A new arrival is missed when a rub between two contacts is not recognised (practice 034).
- exp3 reports arrive / leave / leave things. Moments 2 and 3 still need the drawn line or urine-bag zone to name them.

## Next steps
1. Put `visits` into recognise.py as a class; move exp2's training into activity/train.py and exp3's scoring into evaluate.py.
2. Optional: improve on practice only, then validation round 3 (the last).
3. Train on practice + validation, run activity/cache.py for "final" (plain, look, ask), score ONCE, report whatever it is.
4. Connect to run_camera in app.py, measure speed, re-run demo_moments.py (the demo videos use the older version, 23/42).
5. Delete activity/methods.py and contact.touching, update README.md.
Second-opinion server: `python verify.py` (port 8091).
