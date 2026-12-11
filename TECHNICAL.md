# Ward hand hygiene monitor: technical details

Status on 2026-12-11. A prototype that recognises the WHO 5 moments for hand hygiene from one ward camera and checks whether hands
were rubbed at the right time. It runs on one laptop (Windows 11, RTX 3050 with 4 GB) and sends no pictures to outside services.

To resume development, read `HANDOFF.md` first. For running the dashboard and the hand-rub connection, see `README.md`.

## 1. What works and what does not

| Part | State |
|---|---|
| Dashboard, zone drawing, event log, phone alerts | Working, with the **older** rules (wrist inside a zone) |
| Five demo videos, one per moment (`data/demo/index.html`) | Done. Selected correct examples from the previous recogniser |
| Improved moment recogniser | Works on saved film scenes. Not connected to the live camera |
| Rub detection and timing verdicts | Works on saved scenes. Not connected to the live camera |
| Dashboard wording for the new event types | Not done. `activity` and `late` events show as "undefined" |
| Final test | Not run. Its zones and answers are locked |

## 2. Pipeline

```
camera picture
  -> people and joints            YOLO11s-pose + ByteTrack
  -> who is who, staff or patient recognise.Memory (clothing, position, time in bed)
  -> evidence for each staff member's hands
       a. 12 measurements         contact.py (zones, depth map, person outlines)
       b. image features          look.py (SigLIP 2)
       c. second opinion          verify.py (Qwen3-VL 2B)
  -> patient / surroundings / neither   recognise.Touch (3 small trained models)
  -> steady answer over time      recognise.Steady
  -> is this person rubbing?      sanitise.Rubbing
  -> moments, verdicts, flags     engine.py
  -> log, dashboard, phone alert  app.py, index.html
```
This is the target design. In the live app today, the middle part (from *who is who* to *rubbing*) is not connected yet.

### Models

| Model | Use | Trained by us? |
|---|---|---|
| YOLO11s-pose | People and 17 joints | No |
| YOLO11s-seg / YOLO11m-seg | Person outlines / suggested bed outline at setup | No |
| Depth Anything V2 Small | Is the hand at the bed or in front of it? | No |
| SigLIP 2 base | 768 numbers describing the area around the hands | No |
| Qwen3-VL 2B (llama.cpp, 127.0.0.1:8091) | Says what the hands are doing, about 0.35 s per question | No |
| Random forest, 200 trees | Judges the 12 measurements | Yes, on practice scenes |
| Logistic regression | Judges the SigLIP 2 features | Yes, on practice scenes |
| Logistic regression | Weighs the three sources (6 inputs) | Yes, on practice scenes |

The large models are used unchanged. Only the small ones learn from our few scenes, which limits overfitting.

### Evidence for a touch
- **12 measurements per hand:** distance to the bed, surroundings and equipment zones; gap to the patient's outline; depth step; own
  body behind the hand; patient around the hand; distance between hands; hand to body; lean; elbow bend; hand ahead of the body.
  Lengths are in body sizes, so they do not depend on camera distance.
- **Second opinion:** one question with five answers: patient, attached equipment, surroundings, rubbing own hands, free. Adding the
  "rubbing" answer raised its score on 171 practice moments from 0.77 to 0.88 (AUC: 0.5 is guessing, 1.0 is perfect).
- **Attached equipment** (pump, drip, catheter, urine bag) counts as the patient.

### Who is who
A person who gets a new tracker number has 1.5 s to be matched by clothing, or by one person vanishing as another appears. People
seen together are never merged. One bed has one patient: whoever spends most time in it.

### Delay
1.5 s to settle identity, 1.5 s look-ahead, plus the engine's wait: about 4 s (3.6 to 4.6 s on 4 scenes), plus computing time.
Live speed of the full pipeline has not been measured.

## 3. Moments and rub rules

| Moment | Happens when | Rub needed |
|---|---|---|
| 1 Before touching a patient | Hands reach the patient | Within the 60 s before |
| 2 Before a clean procedure | Hands reach a marked line, wound or clean tray | Within the 60 s before |
| 3 After body fluid risk | Hands leave a marked urine bag, drain or site | Starts within 15 s |
| 4 After touching a patient | Person leaves after touching the patient | Starts within 30 s |
| 5 After touching surroundings | Person leaves after touching only table, rail or chart | Starts within 30 s |

- These limits are our own settings (`SETTINGS` in `engine.py`, can be overridden in `config.json`), not WHO figures.
- Moments 2 and 3 depend on someone drawing the line, tray or urine bag as a zone at setup.
- **Verdicts:** `compliant`, `missed`, or `unknown` when the camera did not see enough. Unknown counts against nobody.
- A person already at the bed when first seen gets no moment 1, because their arrival was not observed.
- **Improved visit rule (still experimental):** a visit ends after 5 s without touch, or after 1.5 s if the person rubs or moves away.

### Rub detection (`sanitise.py`)
It detects that and when hands are rubbed, not technique. Evidence comes from the second opinion and from posture (hands together,
upright, elbows bent), and adds up over time. The camera must see at least 2 s of rubbing. Glove detection is not used in any verdict.

### Connection to the hand-rub technique module
The other module sends `POST /rub` with an `X-Token` header when a rub ends:
```json
{"passed": true, "seconds": 24, "missed_steps": [], "station": "Sanitiser A"}
```
`station` must match a sanitiser zone. Replies and step names are in `README.md`.

## 4. Data

| Data | Use |
|---|---|
| Hand Hygiene Australia training films, 12 scenes | Practice: building and tuning |
| Same source, 7 scenes | Validation |
| Same source, 8 scenes | Final test, untouched |
| MVOR, 98 people in real ceiling-camera pictures | Check of a high camera angle |

- Six more film scenes share footage with others and are left out of scoring.
- Contacts were labelled by us from still pictures, about one per second. The films' auditors also mark some moments.
- The films are all rights reserved: local testing only. A product would need its own footage and retraining.

## 5. Results

### Finding when contact starts and ends
A report counts if it is within 3 s of a real start or end, by the right person. Reports where our labels are unsure are left out.
This scores arrivals and leavings, **not the exact names of all five moments**.

| Test | Found | Reports that were right |
|---|---|---|
| Old system, practice | 20 of 44 (45%) | 20 of 33 (61%) |
| New version, practice (scene left out of training) | 30 of 43 (70%) | 30 of 46 (65%) |
| **New version, validation** | **13 of 21 (62%)** | **13 of 24 (54%)** |

The 95% margins on validation are 41-79% and 35-72%. The old system was matched without checking the person, which favours it slightly.
Settings were chosen on the practice scenes, so the validation row is the fairer one.

Exact moment names were last scored on the previous version: 23 of 42 on practice (24 false reports), 8 of 17 on validation round 1
(12 false). Targets are 80% for moments 1, 4 and 5 and 60% for 2 and 3. **They are not met.**

### Rub detection and verdicts (practice scenes only)

| Test | Result |
|---|---|
| Rubs found, settings chosen on other scenes | 21 of 25, 6 false |
| Right verdict when given the true moments | 22 of 35 |
| Right verdict fully automatic, previous recogniser | 12 of 35 |
| Flags raised that were right, fully automatic | 1 of 5 |

Always answering "done" would score 30 of 35, so automatic verdicts are **not useful yet**.

### High camera angle (MVOR)
With models trained only on the films, 69% of touches were found, with 1 false among 37 people not touching. This tests single
pictures, not moments.

## 6. How the tests are kept fair
- Scenes are split whole, and scenes that share footage never cross sets.
- Practice scores use models that never saw that scene.
- Zones, answers and labels are locked by checksum (`activity/locked.sha256`). Validation is limited to 3 rounds; 2 are used.
- One exception: the full validation contact labels were made after round 1, and some round 1 output had been seen by then.
- The final test runs once, and that number is reported whatever it is.

## 7. Known limits
1. The films are staged, cut between low side cameras, and freeze under captions. Accuracy in a real ward is unknown.
2. A chart held in the air is often not seen as touching surroundings.
3. People can lose their identity at camera cuts, which causes many "unknown" verdicts.
4. A rub that is not recognised can hide the next moment 1.
5. Anyone who is not the patient is treated as staff, including visitors.

## 8. Privacy and licences
- No video is saved from the live camera, and the dashboard opens only on this laptop. `/rub` accepts other devices with a token.
- The live picture is off by default. When on, faces of people it finds are blurred; someone it misses is not.
- Phone alerts go through ntfy.sh as text. Anyone who knows the topic name can read them.
- YOLO11 is AGPL-3.0, which matters for a commercial product. MVOR is for non-commercial use.

## 9. Files

| File | Purpose |
|---|---|
| `app.py`, `index.html` | Server and dashboard |
| `engine.py` | Moment rules, verdicts, flags |
| `recognise.py` | Identity, touch decision, smoothing |
| `contact.py`, `look.py`, `verify.py` | The three sources of evidence |
| `sanitise.py` | Rub detection |
| `vision.py` | Camera, pose, clothing, face blur, bed outline |
| `sim.py`, `test_engine.py` | Scripted scenarios and rule tests |
| `demo_moments.py` | Makes the five demo videos |
| `activity/` | Scene split, zones, labels, training, scoring |
| `activity/rounds/` | Saved validation results |
| `.cache/exp2.py`, `exp3.py`, `round2.py` | Improved recogniser, still experiment code |
| `.cache/HANDOFF_RUB.md` | Notes on the rub work |

## 10. Commands
Run from `D:\SOLIX_MED_TECH_2026\ward`.
```
.venv\Scripts\python test_engine.py            rule tests
.venv\Scripts\python app.py sim                dashboard with scripted people, http://localhost:8000
.venv\Scripts\python app.py 0                  dashboard with webcam (older rules)
.venv\Scripts\python verify.py                 start the second-opinion model
.venv\Scripts\python activity\sanitised.py     rub and verdict scores
.venv\Scripts\python .cache\exp3.py            improved recogniser on practice scenes
.venv\Scripts\python demo_moments.py           remake the demo videos
```

## 11. Next steps
1. Fix the "undefined" rows in `app.py` and `index.html`.
2. Move the improved recogniser out of `.cache` and connect it, with rub detection, to the live camera. Measure speed.
3. Re-score the verdicts, then run the final test once.
4. Record a test with one fixed, high corner camera. This is the biggest open question.
