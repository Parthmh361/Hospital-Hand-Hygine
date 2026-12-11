# Handoff: demo video of a missed hand rub

**Task:** make one more demo video, next to the five in `data/demo/`, showing the failure case: a staff member does not clean their
hands after a moment, and the system raises a flag. The case is already found and checked; only the video and the page are left.

Background: `TECHNICAL.md` (whole system), `.cache/HANDOFF_RUB.md` (rub rules). Python is `.venv\Scripts\python`, run from `ward\`.

## The case to show: practice scene 024, moment 5
| Film second | What happens |
|---|---|
| 5-10 | Staff member reads the chart of Bed 2 |
| 11 | Puts the chart back |
| **11.6** | **Moment 5 recognised: after touching surroundings.** A rub is now due |
| 12-17 | Walks away, no rub. The film itself freezes and shows a red cross at 13-16 |
| 18-19 | Reaches Bed 1 and takes its chart. The hands pass close to the hand-rub bottle but do not use it |
| **19.6** | **Flag raised: "Went from Bed 2 to Bed 1 without rubbing hands in between."** |

Both the moment and the flag are the system's own output, from models that never saw this scene, and the film's auditors marked the
same miss. Reproduce: `.venv\Scripts\python .cache\flagtime.py` (under a minute). It prints every event in scene 024.

Use **only this case**. Fully automatic, the system raised 5 flags on the 12 practice scenes and the other 4 are wrong
(019 M2, 030 M4, 030 M1, 034 M2). The second miss in 024 (38.5 s) comes out as "cannot tell".

## How to build it
Extend `demo_moments.py`; do not write a second renderer.
1. **Film to show:** about 7 to 23 s. Stay before 30 s: from there a face stays visible.
2. **Get the events:** `demo_moments.watch` runs the engine *without* rub detection and keeps only `activity` events. For this video
   use the rub-aware run: `sanitised.watch("024")`, then `sanitised.recognised("024")`. `.cache/flagtime.py` shows the setup and how
   to catch each event. Take the flag's time and sentence from the event, never type them in.
3. **Camera change:** the zones are drawn anew at 17.7-18.2 s (the camera moves). `clip()` stops at such a change, so it would cut off
   before the flag. Allow this one change here, and use each row's own zones.
4. **Three states under the picture:**
   - before 11.6: `Watching for moment 5`
   - 11.6 to 19.6: `Moment 5 identified. Hand rub due` (amber)
   - from 19.6: `Moment 5 missed: no hand rub` (red), with the event's sentence below it
5. **Panel on the right:** hands as the system sees them, and `Hand rub: not seen`.
6. **Keep** the face blur, the copyright line, and the note that crosses and freezes belong to the film. That note matters here: the
   film's red cross appears *before* our flag, so nobody should think we drew it.
7. **Save** as `data/demo/missed.mp4` and add a sixth card to the page, titled "When the hand rub is missed".

## What the page must say
- "One correct example. On 12 practice scenes the system raised 5 flags and 1 was right."
- "Practice scene, staged training film."
- Live, the flag would appear a few seconds later, because the recogniser waits for more pictures. Measure this, do not guess.

## Done when
- [ ] The video shows the touch, the missing rub and the flag, in that order
- [ ] Flag time and sentence come from the engine event (19.6 s, give or take 0.3)
- [ ] No face is visible: look at stills every 0.4 s from 7 to 23 s, above all 17-23 s, where two people are close to the camera
- [ ] The five existing videos and their page text are unchanged
- [ ] `.venv\Scripts\python test_engine.py` ends with "all passed"

## Do not
- Publish or upload the video: the film is (c) Hand Hygiene Australia, all rights reserved. `data/` is kept out of Git; leave it so.
- Open the validation or final test scenes (see `activity/split.json`).
- Change rules or thresholds to make the example look better.

## Without a film
`.venv\Scripts\python app.py sim` plays scripted people, including missed rubs, on the dashboard. It shows the flags and phone
alerts safely in public, but it is a script, not camera recognition. Say so when showing it. Known fault: some log rows read
"undefined". Phone alerts are on unless `ntfy_topic` in `config.json` is empty.

## Better for a public demo
Film it yourselves in 1 minute: one fixed high camera, a bed with a "patient", and a "nurse" who touches the patient, walks away and
touches a second bed without using the sanitiser. Film a second take where they do rub, to compare. The improved recogniser must
first be connected to the live camera (`HANDOFF.md`, next steps 1 and 4).
