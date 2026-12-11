# Guided recorder and ingest

Records hand-RUB clips (sanitiser, no water) for the own-data set. Each clip gets a weak, whole-clip auto label
(Annotator1, `"annotator": "auto-guided"`); manual tagging (tools/tagger) only refines boundaries.
Class names/codes come from `handwash/labels.py` (7 = wrists in our scheme).

## Setup for recording
- Phone (or webcam) mounted above the sanitiser dispenser, pointing DOWN at the hands; both hands and wrists in view.
- Phone: Android "IP Webcam" app, start server, use `http://<phone-ip>:8080/video`. Measured fps over Wi-Fi can vary; the
  recorder measures real fps per clip and stores it in meta (clips are re-encoded to the measured fps if it differs >3%).
- Vary the scene: 2-3 backgrounds (`--background b1|b2|b3`) and 2-3 lightings (`--lighting l1|l2|l3`).
- Target: each person does each of the 7 steps ~10 times (`per_step`), at least 4 people. Plus mistake clips for the demo:
  `skip_steps` (misses thumbs + fingertips, 12 s of 20 s), `short_rub` (12 s total), `wrong_order`, and a few `full_rub`.
- Consent and privacy: `--consent` is required (the filmed person agrees). Use a pseudonym id (`p01`), never a real name.
  Keep faces out of frame. The tool only saves the clip being recorded, never preview frames.

## Commands
```
python -m tools.recorder.record_guided --person p01 --source 0 --protocol per_step --reps 10 --background b1 --lighting l1 --consent
python -m tools.recorder.record_guided --person p01 --source http://<phone-ip>:8080/video --protocol skip_steps --reps 3 --consent
python -m tools.recorder.record_guided --person p01 --source synthetic --protocol full_rub --reps 1 --headless-frames 300 --consent --out /tmp/x   # no camera/window
python -m tools.recorder.ingest <files_or_folder> --person p01 --protocol per_step --step 5 --background b1 --lighting l1 --consent
python -m tools.recorder.ingest <files_or_folder> --person p01 --consent        # no labels written: "needs manual tagging"
python -m tools.recorder.ingest --check                                          # missing labels/meta, length mismatches, counts vs target
```
Protocols: `per_step` (use `--steps 1,3` to restrict; round-robin over steps), `full_rub`, `short_rub`, `skip_steps`, `wrong_order`.
Durations/orders are edited in `tools/recorder/protocols.json` (or `--config`, `--step-seconds`, `--margin-seconds`).
Keys: SPACE start next rep, R redo last rep (deletes its files), Q quit.

## Output
`data/own/<person>/Videos|Annotations/Annotator1|meta/<clip_id>.*`, `clip_id = <person>_<YYYYmmdd-HHMMSS>_<protocol>_<stepOrSeq>_<n>`
(`s3` for a single step, `seq1234567` for a sequence). Per-step labels: countdown and tail = code 0/is_washing 0, go window =
step code/is_washing 1. Sequence labels: 0.5 s margin around each boundary and at rub start/end = code 0/is_washing 1,
listed as `uncertain_frames` ([start, end) frame indices; margin shrinks to 25% of a step if the step is very short).
