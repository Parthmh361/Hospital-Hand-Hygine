# Stage 2 handoff: was the hand rub done in time? (2026-12-11)

## Done and how to run it
- `.venv/Scripts/python test_engine.py`: all pass (includes: starts in time/ends late, too late, left the picture, rub away from a sanitiser).
- `.venv/Scripts/python activity/sanitised.py` (about 80 s): all numbers below. Last output: `.cache/rub_score2.txt`.
- `.venv/Scripts/python .cache/rub_same.py`: old and new engine give identical Stage 1 events on the saved rows (12 scenes, 49 events).

## Measured (practice scenes only; weights learned on the other 11 scenes)
1. Rubs, 25 in view: 21 found, 2 false, half start within 0.3 s, 9 in 10 within 1.6 s. FITTED: caution/patience were picked after
   seeing all 12 scenes. Quote instead, settings chosen on the other scenes: 21 of 25 found (65-94%), 6 false, 4.1 s for 9 in 10.
2. True activities given: 22 of 35 right (46-77%). Done: 20 of 30 (3 wrongly missed, 7 cannot tell). Missed: 2 of 5, 3 cannot tell.
3. End to end: 12 of 35 right (21-51%); Stage 1 did not recognise 16. Done 11 of 30, missed 1 of 5. 5 flags raised, only 1 right.
- Always saying "done" scores 30 of 35, so this does not beat it. The auditors marked 35 (30+5), not 32.
- 2 and 3 are not unseen results: I fixed the M2 rule (below) after seeing scene 031 fail.
- The 5 missed, given the true activity: 019 M3 and the first 024 M5 flagged. 012 M4 and the second 024 M5: the person leaves the
  view before 30 s. 022 M1: new identity after a camera cut, 2 s of history. End to end only the first 024 M5 is flagged.
- Films are staged, cut and frozen under captions; says little about a real ward. Minimum 20 s is untestable here.

## Files
- `sanitise.py` (new): `Rubbing()(row)` adds `p["rubbing"]` = start time or None, from the second opinion + hands apart, lean, elbows.
- `engine.py`: judges by rub START; outcomes compliant / missed / unknown, each with a sentence. `late` event = a flagged miss whose rub
  came after all (`info.late` seconds). `pocket_rub` removed. New settings `rub_min` 2 s, `settle` 2 s. `rub_grace` is kept only for
  someone at the sanitiser, because POST /rub arrives at the end. M2: a brief touch right before the work is part of reaching for it.
  Judging M2 from a glove or syringe in the hand is removed (user wants no glove detection).
- `sim.py`, `test_engine.py`: send `rubbing`; 3 new scenarios and 1 new test; 3 syringe scenarios removed.
- `activity/sanitised.py` (new): my rub labels and the scoring. Old copies: `.cache/rub_old_*`.

## Unfinished
- `app.py` and `index.html` are NOT started. Until then the log shows "undefined" for `activity` and now also `late`; a ward camera
  rub (zone null) reads "Hand rub passed". Nothing was tried in a browser.
- An overdue rub recognised late but begun in time gives `late` with `info.late` 0: the flag should then be withdrawn.
- `run_camera` does not call `Rubbing`, so the live app knows only POST /rub rubs.
- README is out of date: glove/syringe in M2, "Check this one" (now only M1/M2 with under 60 s in view), `rub_grace`.

## Not obvious from the code
- Feeding rubs in does change Stage 1 a little, because a rub ends a visit (old rule too). Last measured, earlier settings: 22 vs 23 of
  42 found, 26 vs 24 false. Later settings changed only 022 (+1 false) and 034 (-1 found, +1 false).
- SigLIP features were tried and dropped: they partly learn the coloured caption square drawn on rubbing hands.
- The second opinion often fails on captioned freeze-frames ("free", "equipment"). Putting on or removing gloves looks like a rub.
- 4 rubs are (almost) only in close-ups cut from the replay. That explains 034 M4 and M2 "missed" and 023 M2 "cannot tell".
- Several "cannot tell" come from identity lost at camera cuts (004, 019, 022): `recognise.Memory`, not the rub code.
- M1 for someone who walked in at the picture's edge is still a miss, with a doubt note; mid-picture arrivals are "cannot tell".
- `vision.py` still runs the glove/syringe detector in the live app; its result is now ignored.
- POST /rub is stamped with engine time, about 3 s behind once the recogniser is live, so those starts look up to 3 s early.

## Exact next step
In `app.record()`: skip `activity`; for `late`, UPDATE detail and info of the newest `missed` row with the same track, zone and moment
(if `info.late` is 0, withdraw the flag) instead of inserting. Then in `index.html`: add f.detail to the `key` in showList, word
`late` and `unknown` ("cannot tell"), and say "Hand rub seen" when zone is null. Check with `app.py sim`, ntfy_topic "" and a temp DB.
