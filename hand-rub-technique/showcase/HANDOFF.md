# Showcase page: handoff

`showcase/index.html` is the presentation for founders, executives and college directors. One offline file that plays local videos.

## Run it

1. `showcase/videos/` must hold the 10 videos (below). They are not in Git.
2. Open `showcase/index.html` in Chrome or Edge and press Space or the play button. It plays by itself in about 3 and a half minutes.

Keys: the right arrow first finishes a running animation, then goes to the next scene, as in PowerPoint; the left arrow goes back; Space to play or pause, F for full screen. The chapters are at the bottom.
To show it from another laptop, copy the whole `showcase/` folder, videos included.

## The scenes

| # | Chapter | Where it comes from |
|---|---|---|
| 1 | Title | drawn |
| 2, 3, 4 | Introduction: the HAI figures, the question, three photos | the team's PowerPoint, slide 2. The figures have no source yet |
| 5 | Problem statement | the team's PowerPoint, slide 3 |
| 6 | Solution | drawn |
| 7 | Wash station: who is at the basin | drawn; the RFID readers are not built yet |
| 8, 9 | Wash station: every step done, steps missed | the app's own recorded output, at three times the speed |
| 10 | Wash station: live test on a phone | two screen recordings by the team, without sound; the app had been taught this person's hands |
| 11 | Wash station: accuracy | `runs/final/report.md`, METC test set |
| 12 | Patient bed: who is at the bed | drawn; the RFID readers are not built yet |
| 13 | Patient bed: the 5 moments | the system's own output on ward film |
| 14 | Patient bed: a missed hand rub | the system's own output on ward film |
| 15 | Alert | drawn; the bed buzzer is not built yet |
| 16 | Dashboard | everything the system logged on the 12 practice scenes, and our review of its 5 alerts |
| 17 | USP | reviews PMC3687746 and PMC8663600, badge study PMC3129590 (moments 1 and 4 only) |
| 18 | Revenue model | the team's price list for one set (`PARTS`) |
| 19 | Next steps | says what works today and what does not yet |

There is no made-up data. Only the staff names are invented, and the last scene says so.

## If asked

- Scene 9: the app names 3 of the 4 missed steps; it wrongly credits backs of fingers for 4.3 s.
- Scenes 13 and 14 are selected examples where the system was right. Scene 14 is its only right alert out of 5; scene 16 shows all 5.
- Scene 13, moment 4: the run that knows the hand rubs calls this one moment 5. Leaving, hand rub and verdict are the same.
- Scene 13, moments 1 and 2: the hand rub is before the clip starts, so the list says "Hands cleaned" from the first second.
- The film's own pauses and symbols are cut out, so waiting times look shorter than in the film.
- The ward film is (c) Hand Hygiene Australia, faces blurred by us: local showing only, never publish the clips. Ask them before a public event.

## Files

| Path | In Git | What |
|---|---|---|
| `index.html`, `font.woff2`, `images/` | yes | the page |
| `data/rubs.js` and the two `.json` | yes | recorded app output for scenes 8 and 9, from `tools/make_showcase_data.py` |
| `data/moments.js` | yes, with `git add -f` (`data/` is ignored) | times, verdicts and the log for scenes 13, 14 and 16 |
| `videos/best_wash.mp4`, `not_done_properly.mp4` | no | copy them from `app/static/samples/` |
| `videos/test1.mp4`, `test2.mp4` | no | the team's two screen recordings |
| `videos/clean1.mp4` to `clean5.mp4`, `clean_missed.mp4` | no | made by `python demo_moments.py story` in the repository root, which also writes `data/moments.js` |

## Change it

- Names and roles: `STAFF`. Scene length: `data-hold` on the `<section>`. Speed of the hand wash videos: `SPEED`. Speed of everything drawn: `PACE`.
- The rooms are built from small drawing functions (`room`, `sink`, `bed`, `door`), the people by `figure()`. `walk()` moves them, `pose()` sets
  "wash" or "reach". Each scene is one function in `SCENES` with a list of [milliseconds, what happens].
- Colours: green for done, amber for a hand rub that is due, red only for a missed one.
- Look at the faces in every new clip before showing it.
