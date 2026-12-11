# Showcase page: handoff

`showcase/index.html` is the hackathon presentation: one shift on one ward, told in 8 scenes, from staff arriving
to the ward dashboard. It is a single offline file (no internet, no libraries) that plays local videos.
State on 11 December 2026, commit `ec064ce`, branch `build/technique-model`.

## 1. Run it

1. Make sure `showcase/videos/` holds the 7 videos (section 4). They are not in git.
2. Open `showcase/index.html` in Chrome (double-click, or `open -a "Google Chrome" showcase/index.html`).
3. Press F11 / ⌃⌘F for full screen. Click once on the page so the browser allows sound.

| Control | Does |
|---|---|
| Next ▶ / → / Page Down | next scene |
| ◀ Back / ← / Page Up | previous scene |
| ▶ Play story / Space | runs the whole story by itself; press again to pause |
| 🔔 Sound on | buzzer sound on or off (the buzzer still flashes) |
| dots in the top bar | jump to a scene |

Play story timing: scenes without video stay 14-22 s (`data-hold` on each `<section>`); video scenes move on
6 s after the video ends; scene 6 plays moments 1 to 5 one after another. The whole story is about 4 minutes.

To show it from another laptop, copy the whole `showcase/` folder, videos included. Nothing else is needed.

## 2. The 8 scenes

| # | Title | What the audience sees | Real or simulated |
|---|---|---|---|
| 1 | The system | drawn architecture: three things on the ward (badge sensor module with reader and range, wash station with camera above and badge reader, bed with ceiling camera, bed zone and traffic light), arrows saying what moves, the edge laptop (staff locator, Module A, Module B, rules engine), then dashboard, phone, bed light + buzzer | design |
| 2 | Arrival: badge recognised | ward map; Nurse A and Ward boy B walk in; reader rings at door, dispenser D1, Bed A; badge card and the role's rules; event log | **simulated** (tag on screen) |
| 3 | Hand hygiene done properly | `best_wash.mp4` with the 7 steps ticking, seconds per step, rub timer, then "✓ Passed, 50 s" and "rub saved for Nurse A" | **real system output** |
| 4 | Hand hygiene not done properly | `not_done_properly.mp4`; steps tick; then "✗ Not complete. Missed: between fingers, thumbs, fingertips"; missed steps turn red; phone notification; buzzer | **real system output**; phone mock |
| 5 | The two modules in sync | swimlanes (RFID, Technique, CCTV zones, Rules engine, Alerts) over 09:14-09:19 with a moving cursor; the 60 s rub window | **example shift** (tag) |
| 6 | Patient zones: the 5 moments | tabs 1-5; the zone module's clip; "Hands not sanitised" / "✓ Hands sanitised" chip on the video; traffic light and buzzer at Bed A; rules-engine log. Every clip starts red and ends green (compliant) | moment recognition **real** (the zone module's clips); rub seconds **read from the film**; badges **simulated** (tag) |
| 7 | Per-person hygiene report | pick a person; moments compliant, rubs passed, average rub time, most-missed step; the 5 moments; steps missed; today's events | **sample data** (tag) |
| 8 | Ward dashboard | compliance by role and by moment, most-missed step, live event log; film notice and privacy note | **sample data** (tag) |

"Real system output" means: `tools/make_showcase_data.py` played the video through the running app (model
`final_20261211-0710`) exactly like a browser and recorded the app's live state every 0.5 s. The page replays
that recording in step with the video, so what is shown is what the app really did.

## 3. What the scenes say, and the honest caveats

- Scene 3 best wash: real, uncut wash by a person the model never trained on (METC lab, test split).
  App: Passed, 7/7 steps right.
- Scene 4 not done properly: built from Kaggle clips of a person the model never trained on: only palm to palm
  and back of hands for 40 s. App names 3 of the 4 missed steps; it wrongly credits backs of fingers for 4.3 s.
  If asked: the model recognises the kind of movement; badly done but attempted steps can still be credited.
- Scene 6 timing: the traffic light fires at the second each clip's own banner says "Moment N identified"
  (found from the banner colour): 6.97, 6.97, 2.97, 6.97, 6.91 s. The zone module reports about 4 s after the
  real moment (it waits for more frames); the clips already show this.
- Scene 6: every clip is the training film doing it right, so every moment ends compliant (green). The light is
  red until the person's rub is seen, then green. Moments 1 and 2 ("before"): the rub comes first (2.0 s, 6.0 s),
  so the light turns green before the moment fires and the moment is logged compliant. Moments 3, 4 and 5
  ("after"): the moment fires first (3.0, 7.0, 6.9 s), the light stays red with a short reminder beep, then
  turns green when the rub is seen (10.3, 9.0, 9.0 s). The rub seconds were read from the film by eye; no model
  detects the rub in these clips. If asked: the live system takes the rub from the wash-station camera or the
  dispenser and badge.
- The clips are a staged training film © Hand Hygiene Australia, faces blurred by the team: local testing only,
  not for publication. The page shows this notice in scene 8.

## 4. Files

| Path | In git | What |
|---|---|---|
| `showcase/index.html` | yes | the page (HTML, CSS, script; about 590 lines) |
| `showcase/font.woff2` | yes | Atkinson font from the zone team's clips page (system font is used if missing) |
| `showcase/data/rubs.js` | yes | recorded app output for scenes 3 and 4, loaded as a script so it works from `file://` |
| `showcase/data/best_wash.json`, `not_done_properly.json` | yes | the same data, readable |
| `showcase/videos/best_wash.mp4` (16 MB), `not_done_properly.mp4` (10 MB) | no | copied from `app/static/samples/` by the generator |
| `showcase/videos/moment1.mp4` ... `moment5.mp4` (31-43 MB each, 1280x720, H.264) | no | from the team's Google Drive folder; a copy is in `data/raw/drive_moments/` with the team's `index.html` |
| `tools/make_showcase_data.py` | yes | records the app's output for scenes 3 and 4 and copies their videos |

A missing video shows a dark panel naming the file to add; the scene still works (scene 6 then fires its event
after 0.6 s).

## 5. How to change things

All settings are at the top of the `<script>` in `index.html` or in the scene functions.

| To change | Edit |
|---|---|
| a moment's rub time, person or kind | `MOMENTS`: `rubAt` (seconds into the clip when the rub is seen), `person`, `kind` "before" or "after"; the light and log follow from `at` and `rubAt` |
| when a moment fires | `MOMENTS[..].at` (seconds into the clip) |
| a different clip for a moment | put the file in `showcase/videos/` and set `MOMENTS[..].file` |
| the rub time required in scenes 3 and 4 | `NEED_S` (40 = wash basin; 20 for hand rub) |
| people and roles in scene 2 | `ROLES` (badge number, role, the 3 rule lines); the walk and log are in `arrival()` |
| the swimlane story in scene 5 | `LANE_EVENTS`: `[lane, minutes after 09:14, text, "info"/"good"/"bad"/"warn"]`; `SPAN` = minutes shown |
| report and dashboard numbers | `PEOPLE`: `moments` = 5 pairs [opportunities, compliant], `rubs` = [done, passed], `avg` s, `missed` {step: count}; per-person event lists in `report()`; live log lines in `dashboard()` |
| scene length in Play story | `data-hold` on the `<section>` |
| the buzzer sound | `buzz()`: square wave 2.6 kHz, pulses 0.32 s apart |
| colours, sizes | CSS variables at the top (`--green`, `--amber`, `--red`, `--ink`, ...) |

Adding a scene: copy a `<section class="scene">` block, give it `data-title` (and `data-hold` if it has no video)
and an `id`, and add a line in `enter()` if it needs a start function. The dots and numbering update by themselves.

## 6. Regenerate the recorded output (scenes 3 and 4)

Needed after a new model is put in use, or a different video is chosen:
```
.venv/bin/python -m app.server &                 # the app must be running (http://localhost:8000)
.venv/bin/python -m app.make_samples             # only if the example videos changed
.venv/bin/python tools/make_showcase_data.py     # records both videos (about 2 minutes) and copies them
```
It prints each verdict; check them against `reports/video_test_<model>.md`. The two videos and their labels are
chosen in `app/make_samples.py` (`REAL` and `SAMPLES`).

## 7. Checks done

- All 8 scenes stepped through in headless Chrome at 1440 x 900, no script errors.
- Scene 3 ends "✓ Passed, 50 s"; scene 4 ends "✗ Missed: between fingers, thumbs, fingertips" with the phone
  notification.
- Scene 6, all five clips played in headless Chrome: each starts red and ends green "Compliant". Moment 1 green
  at 2.3 s, compliant at 7.3 s; moment 2 green at 6.3 s; moments 3, 4, 5 red with buzzer at 3.2 / 7.3 / 7.3 s,
  then green at 10.5 / 9.1 / 9.1 s.
- Scene 1 fits a 1440 x 900 screen without scrolling.
- Narrow screens (under 1000 px) stack the columns; built for a 16:9 laptop or projector.

## 8. Known issues and ideas

- Sound needs one click on the page first (browser rule); press Next or Play story with the mouse once.
- Scene 2 and 5 animations restart each time the scene is entered.
- Scene 6 event times are clip-specific; new clips need new `at` values (run the banner check below, or watch
  the clip).
- Not built: a real RFID reader (an RC522 on the Arduino could send badge IDs), a live link from the app and the
  zone module into the page, real reports from `data/results.jsonl`.

Banner check used for the `at` values (first frame where the bottom banner turns blue):
```
.venv/bin/python - <<'E'
import cv2
for n in range(1, 6):
    c = cv2.VideoCapture(f"showcase/videos/moment{n}.mp4"); fps = c.get(5); i = 0
    while True:
        ok, f = c.read()
        if not ok: break
        b = f[int(f.shape[0]*.8):int(f.shape[0]*.9), int(f.shape[1]*.05):int(f.shape[1]*.6)].reshape(-1, 3).mean(0)
        if b[2] < 90 and b[0] > b[2] + 20: print(n, round(i / fps, 2)); break
        i += 1
E
```

## 9. Related documents

- `TECHNICAL.md`: models, preprocessing, training, datasets, results.
- `HANDOFF.md` (project root): the whole project.
- `app/README.md`: the live app the recorded output comes from.
