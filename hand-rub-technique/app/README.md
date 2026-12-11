# Hand rub check: local web app

Point a camera at your hands and rub. The page ticks off the seven WHO hand rub steps as you do them, warns
about faults while they happen, and shows PASS or NOT COMPLETE when your hands leave the picture.

## Run it

```
.venv/bin/python -m app.server                 # uses runs/final/model.pt
```
Open **http://localhost:8000** in Chrome and press **Start camera**. Allow camera access when Chrome asks.

### On a phone or another laptop on the same Wi-Fi

```
.venv/bin/python -m app.server --lan            # prints https://<this-mac>:8000/?key=...
```
Browsers allow the camera only on `https` pages (or `localhost`), so `--lan` serves https with a certificate made
on this Mac (kept in `data/certs/`). The browser warns that it is not trusted: choose Advanced / Show details, then
Proceed / Visit this website. The link carries a random access key, new each start; without it the server
refuses the camera socket and the results. Use **Switch camera** on a phone to use the back camera, pointed
down at the hands. Frames go over the Wi-Fi to this Mac, are graded in memory and are never saved.

## What it checks

| Fault | When it shows |
|---|---|
| I can't see your hands | no hand found for 1 s during a rub |
| Rubbing has stopped | no rubbing for 1.5 s |
| That movement isn't one of the steps | 2.5 s of rubbing that matches no step |
| *Step* was too short | a step ended before reaching the minimum (default 1 s in total) |
| Too dark / hands too far away | picture too dark, or hands small in the picture |
| At the end: *step* not done, rubbed for *n* s | any required step missing, or less than 20 s in total |

A rub starts when hands are seen for 0.5 s. It ends 3 s after they leave, or when you press **Finish now**.
The minimum per step, the minimum total and which steps count can be changed under **Rules**.

## Teach it your hands

The model learnt from videos of hand washing at hospital sinks, filmed by other cameras. Your camera, light
and hands look different. **Teach it your hands** fixes most of that in a few minutes:

1. For each step, and for "Not a step", press **Teach** and do the movement for 8 s after the countdown.
2. Press **Check** on each tile for a second, separate recording. These are used only to measure.
3. Press **Update the model**. It takes under a minute. The page reports how many Check recordings were named
   correctly before and after. The updated model is saved and used from then on, also after a restart.

**Forget my recordings** deletes them and goes back to the original model.

## What is saved, and where

| What | Where | Contains |
|---|---|---|
| Base model (3 networks averaged) | `runs/final/model.pt`, `rules.json`, `replay.npz` | weights; tuned smoothing; training examples as numbers |
| Your teaching recordings | `data/own_features/me/r<round>_s<step>.npz` | 768 numbers per frame per view; **no pictures** |
| Your updated model | `runs/personal/model.pt` | weights |
| Results of each rub | `data/results.jsonl` | times, seconds per step, pass/fail, faults; **no pictures** |

Camera frames are graded in memory and dropped. The server listens on this computer only (127.0.0.1) and
refuses WebSocket connections from other websites.

## How it works

Browser → JPEG frames over a WebSocket (12 a second) → server keeps 10 a second → MediaPipe finds the hands →
a square crop around them, sized as in training → DINOv2 ViT-S/14 turns each crop into 768 numbers → the
StepNet ensemble reads the last few seconds and names the step for every frame → the same scoring the
evaluation uses (`handwash/scoring.py`) → faults (`handwash/coach.py`) → back to the page.
About 25 ms per frame on an M-series Mac.

## Files

- `app/server.py`: web server, one grader per open page, teaching commands
- `app/static/index.html`: the page (no internet needed)
- `app/static/steps/`: step pictures and loops, made by `python -m app.make_step_pictures` from the Kaggle Hand
  Wash Dataset sample (CC BY-SA 4.0)
- `handwash/grader.py`: real-time grading engine, shared with `handwash/live.py`
- `handwash/coach.py`: live and final faults
- `handwash/personal.py`: teaching (fine-tunes the small step network, backbone frozen)
- `handwash/train_final.py`: trains the base model the app uses
