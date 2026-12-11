# Ward monitor

Watches patient zones through one raised camera, checks the WHO 5 moments, logs each one, and alerts a phone on a miss.
Grading the hand-rub steps is a separate module that sends its result here.

## Install
Python 3.13, Windows and an NVIDIA card, from this folder:
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python get_models.py
```

## Models
Our own trained models and the YOLO11 files come with the clone. Get the rest (3.1 GB) with `python get_models.py`, or from
this repo with `git lfs pull --include="*" --exclude=""`. GitHub limits LFS downloads per month, so try the script first.
Only load `.pkl` files you trust: opening one can run code. The original planning PDFs are in `docs/`.

## Run
From this folder:
```
.venv\Scripts\python test_engine.py          # check the rules
.venv\Scripts\python app.py sim              # scripted demo, no camera
.venv\Scripts\python demo_ward.py            # staged ward scenes, opens at /?video (local use only, see the file)
.venv\Scripts\python demo.py                 # volunteer at home, opens at /?video
.venv\Scripts\python app.py 0                # webcam
.venv\Scripts\python app.py D:\clips\ward.mp4
.venv\Scripts\python app.py http://<phone-ip>:8080/video    # IP Webcam app
```
Dashboard: http://localhost:8000 (this laptop only).

**First use with a camera:** press *Set up zones*, then draw or suggest each bed, its surroundings, the sanitiser, any
urine bag and the tray of clean supplies, and save. Mount the camera in a high corner, not straight overhead.

**Phone alerts:** install the ntfy app and subscribe to `ntfy_topic` from `config.json`. Anyone who knows the topic name can
read the alerts, so keep it private. Set it to `""` to turn alerts off.

## For the hand-rub developer
Send one request when a rub **ends**:
```
POST http://<laptop-ip>:8000/rub
X-Token: <rub_token from config.json>
Content-Type: application/json

{"passed": true, "seconds": 24, "missed_steps": [], "station": "Sanitiser A"}
```
| Reply | Meaning |
|---|---|
| `200 {"track_id": 3}` | Given to person 3 |
| `200 {"track_id": null}` | Logged, but nobody was seen at the sanitiser |
| `401` | Wrong token |
| `422` | Bad body or unknown station; the message says which |

- `station` must match a sanitiser zone name on the dashboard.
- Send promptly: the person is matched if they are at the sanitiser or left it under 3 s ago.
- `passed: false` raises an alert and does not count as a rub.
- Name skipped steps exactly: `palm to palm`, `back of hands`, `between fingers`, `backs of fingers`, `thumbs`,
  `fingertips`, `wrists`. The flag then shows all 7 steps as done or skipped.
- `python fake_rub.py pass` or `python fake_rub.py fail` sends a test result.

## Rules
Time limits are in `engine.py` (`SETTINGS`). Override them in `config.json`, e.g. `"settings": {"after_window": 45}`.

| Moment | Starts when | Rub needed |
|---|---|---|
| 1 | Wrist on the bed for 1 s | In the 60 s before |
| 2 beta | Wrist in a tray zone for 1 s, or a glove or syringe in hand at the bed | In the 60 s before; for the tray, also after the last patient contact |
| 3 beta | Wrist leaves a fluid zone | Within 15 s |
| 4 / 5 | Person leaves after touching the bed / only its surroundings | Within 30 s and before another bed |

**Tray zone:** draw it where clean gloves, syringes and dressings are kept, and nothing else: throwing waste there would count
as a new aseptic task. Do not rely on the glove and syringe detector from a high camera. It found gloves on only 1 of 235
people in real ceiling images, many of them gloved.

Someone already rubbing at the deadline gets up to 30 s more.

## Flags
Every miss and every incomplete rub becomes a flag with what happened, what should have happened, a timeline of the person's
actions and a ring on the live view where the hand last touched. *Check this one* means the system may have missed a rub:
the person first appeared mid-picture, or was out of view before the limit. A reviewer confirms a flag or marks it as a
false alarm; false alarms are left out of the compliance figures.

## How accurate is it?
`python fairtest/run.py` scores it on 8 randomly drawn ward training scenes it had never seen. Zones and answers were fixed
with checksums first (`fairtest/locked.sha256`). First run, 2026-12-10: **8 of 27 moments right, 7 with the wrong outcome,
12 not caught, 10 false alarms.** The films cut between low side cameras, which breaks person tracking and puts staff in
front of the bed; this system is meant for one fixed, high camera. Accuracy there has **not been measured**. Do not tune the
rules on these scenes and quote the score again: draw new ones.

## Storage and privacy
Everything stays in this folder: `data/` (datasets, event log), `weights/`, `.cache/`, `runs/`. No video frame is saved. The dashboard shows skeletons
only, unless you tick *Show camera picture*; that blurs the face of each person it has found, so someone it misses is not blurred.

## Datasets and licences
- Gloves and syringes: [Simulated phlebotomy images](https://zenodo.org/records/16924786), CC BY 4.0.
- Bare hands, so they are not mistaken for gloves: [Fall Vision](https://doi.org/10.7910/DVN/75QPKK) (files `nf_raw_b_2`,
  `nf_raw_b_4`), CC0, and [METC hand washing](https://zenodo.org/records/5808789) (`Interface_number_3`), CC BY 4.0.
- Bed suggestion check: Wikimedia Commons photos from `get_bed_photos.py`; authors and licences in `data/beds/credits.csv`.
- Pose check only, never shipped: [MVOR](https://github.com/CAMMA-public/MVOR), CC BY-NC-SA 4.0.
- YOLO11 (Ultralytics) is AGPL-3.0: replace it, or buy a licence, before selling a closed product.
