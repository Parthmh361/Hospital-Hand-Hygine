# Showcase page: handoff

`showcase/index.html` is the presentation for founders, executives and college directors. One offline file that plays local videos.

## Run it

1. `showcase/videos/` must hold the 8 videos (below). They are not in Git.
2. Open `showcase/index.html` in Chrome or Edge and press "Start the presentation". It plays by itself in about 4 minutes.

Keys: right and left arrow for the next and previous scene, Space to play or pause, F for full screen. The chapters are at the bottom.
To show it from another laptop, copy the whole `showcase/` folder, videos included.

## The scenes

| # | Chapter | Where it comes from |
|---|---|---|
| 1 | Title | drawn |
| 2 | Problem | WHO, 2022 global report and 2023 research agenda |
| 3 | Solution | drawn |
| 4 | Wash station: who is at the basin | drawn; the RFID readers are not built yet |
| 5, 6 | Wash station: every step done, steps missed | the app's own recorded output, at twice the speed |
| 7 | Wash station: accuracy | `runs/final/report.md`, METC test set |
| 8 | Patient bed: who is at the bed | drawn; the RFID readers are not built yet |
| 9 | Patient bed: the 5 moments | the system's own output on ward film |
| 10 | Patient bed: a missed hand rub | the system's own output on ward film |
| 11 | Alert | drawn; the bed buzzer is not built yet |
| 12 | Dashboard | everything the system logged on the 12 practice scenes, and our review of its 5 alerts |
| 13 | Next steps | says what works today and what does not yet |

There is no made-up data. Only the staff names are invented, and the last scene says so.

## If asked

- Scene 6: the app names 3 of the 4 missed steps; it wrongly credits backs of fingers for 4.3 s.
- Scenes 9 and 10 are selected examples where the system was right. Scene 10 is its only right alert out of 5; scene 12 shows all 5.
- Scene 9, moment 4: the run that knows the hand rubs calls this one moment 5. Leaving, hand rub and verdict are the same.
- Scene 9, moments 1 and 2: the hand rub is before the clip starts, so the list says "Hands cleaned" from the first second.
- The film's own pauses and symbols are cut out, so waiting times look shorter than in the film.
- The ward film is (c) Hand Hygiene Australia, faces blurred by us: local showing only, never publish the clips. Ask them before a public event.

## Files

| Path | In Git | What |
|---|---|---|
| `index.html`, `font.woff2` | yes | the page |
| `data/rubs.js` and the two `.json` | yes | recorded app output for scenes 5 and 6, from `tools/make_showcase_data.py` |
| `data/moments.js` | yes, with `git add -f` (`data/` is ignored) | times, verdicts and the log for scenes 9, 10 and 12 |
| `videos/best_wash.mp4`, `not_done_properly.mp4` | no | copy them from `app/static/samples/` |
| `videos/clean1.mp4` to `clean5.mp4`, `clean_missed.mp4` | no | made by `python demo_moments.py story` in the repository root, which also writes `data/moments.js` |

## Change it

- Names and roles: `STAFF`. Scene length: `data-hold` on the `<section>`. Speed of the hand wash videos: `SPEED`.
- The rooms are built from small drawing functions (`room`, `sink`, `bed`, `door`), the people by `figure()`. `walk()` moves them, `pose()` sets
  "wash" or "reach". Each scene is one function in `SCENES` with a list of [milliseconds, what happens].
- Colours: green for done, amber for a hand rub that is due, red only for a missed one.
- Look at the faces in every new clip before showing it.
