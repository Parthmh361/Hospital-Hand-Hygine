# Hand rub technique check: handoff

State at 10 December 2026, 8:56 PM IST. Covers Problem 3 of the hackathon plan only.

## 1. Where things stand

Updated 11 December 2026, 4:00 AM IST.

**In use:** `final_20261211-0251` (runs/final/): DINOv2 small features, "context" setting (sees 3 s either side),
3 networks, trained on 5,292 videos (PSKUS 2,562, Jurmala 2,421, Kaggle 186, METC 122, own 1). Calibrated.
Chosen because it beat the previous model on METC + PSKUS validation (0.732 vs 0.685), decided before results.

| Held-out test | Previous model | In use | 95% range |
|---|---|---|---|
| METC lab basin | 0.79 | 0.84 | 0.79-0.89 |
| PSKUS ICU ceiling camera | 0.29 | 0.46 | 0.43-0.50 |
| Kaggle top-down sink (3 people) | 0.71 | 0.67 | 0.66-0.69 |

Test videos through the app (reports/video_test_final_20261211-0251.md): faulty washes always rejected, time counted
exactly; palm to palm never recognised for the 3 Kaggle test people (read as backs of fingers), so the correct wash
fails; skipped thumbs now caught at Easy.

Known gaps: dry hand rub at a webcam is unlike every public video (only Teach recordings fix that); palm to palm on new
sinks; Kaggle validation is only 10 people.

Next: Kaggle notebook (notebooks/kaggle_bigger_model.ipynb, DINOv2 base, 2.5-3.5 h on T4 x2) compared with the same-data
reference (small model, PSKUS+METC+Kaggle: base 0.652, context 0.675 on validation); AWS GPU quota requests are open
cases (no AWS resources exist); skeleton input gave +0.015 over 3 seeds (not adopted).

The app: `Start hand rub app.command` or `python -m app.server [--lan]`; strictness default Easy; "Test with a video"
panel with three held-out test videos and a truth comparison. 93 tests pass.

## 2. What the system does

A phone above the sanitiser points down at the hands. The system labels each moment as one of 8 classes, adds up the time per step, and reports PASS or a message such as "Missed: thumbs, fingertips. 12 s of 20 s".

| Code | Class | Code | Class |
|---|---|---|---|
| 0 | other | 4 | backs of fingers |
| 1 | palm to palm | 5 | thumbs |
| 2 | back of hands | 6 | fingertips |
| 3 | between fingers | 7 | wrists |

In the public hospital datasets, code 7 means "turning off the faucet". The loader turns that into 0. In our own files, 7 is wrists.

**How it works**

1. Read video at 10 frames per second and crop a square that follows the movement of the hands.
2. A frozen, pretrained image model (DINOv2 ViT-S/14, Apache 2.0) turns each crop into 768 numbers.
3. A small network we train looks 1.5 s either side of each frame and predicts the step, and whether the person is rubbing at all.
4. The scoring adds up seconds per step and applies the pass rule.

**Pass rule:** every step done for at least 1 s in total, and at least 20 s of rubbing. Both numbers are settings. A `duration_only` mode covers ward boys and attendants.

## 3. Decisions and why

| Decision | Reason |
|---|---|
| Work from images, not MediaPipe hand points as the brief proposed | On hospital video MediaPipe found both hands in at most 6% of step frames (41 videos from DataSet4). On close-up Kaggle video it found both hands in 1% of "back of hands" frames, 17% of wrists and 42–61% of the other steps. |
| Use MediaPipe only to start and stop a session | It finds at least one hand in 77–100% of close-up frames. |
| Count total time per step, not "2 s in a row" | The median single stretch of a step in the hospital data is 1.5 s. "2 s in a row" accepts only 62% of the steps that annotators marked; "1 s in total" accepts 88%. |
| Split by hospital department, sink or person | PSKUS has no person IDs. The ICU (Reanimācija) is the test set, as in the dataset authors' paper, and 32.intensīvā is validation. |
| Don't train on METC's "other" label | About 11 of 24 sampled frames showed a real step or an empty sink. |
| Let "other" in hospital data also mean wrists, at a discount | Those videos never label wrists, so plain "other" would teach the model that wrist rubbing is wrong. |
| Report wrists as "not graded" until precision and recall both reach 0.6 on unseen people | Only 50 wrist clips exist, all from one dataset. Use `--skip-wrists` in the live grader. |

## 4. Data

Full list with licences and links: `data/raw/SOURCES.md`.

| Dataset | What it is | Licence | Local state |
|---|---|---|---|
| PSKUS hospital (Zenodo 4537209) | 3,185 sink CCTV videos | CC BY-SA 4.0 | DataSet1, 3, 4, 7 ready. The ICU test videos are in DataSet5; the validation department is in DataSet2 and 10. |
| METC lab (Zenodo 5808789) | 212 lab videos, about 72 volunteers | CC BY 4.0 | Complete |
| Jurmala hospital (Zenodo 5808764) | 2,427 sink videos, 17 GB | CC BY 4.0 | Location_2 only (5 videos) |
| Kaggle Hand Wash sample | 300 top-down clips, 25 people, one step per clip | CC BY-SA 4.0 | Complete. The only source of wrist clips we have (50). |
| Mendeley hand hygiene | 7 steps including wrists, 934 MB | CC BY 4.0 | **Needs a manual browser download** |

**Gaps:** no public dataset has alcohol hand rub with step labels. Everything above is washing at a sink.

**Licence duty:** PSKUS and Kaggle are share-alike. Any dataset made from them, including saved features or relabelled clips, must also be CC BY-SA 4.0 if shared. Whether trained weights count is legally unsettled.

**Usable seconds per class** (after annotator majority vote, from the videos available on 10 December):

| Split | Other | Palm to palm | Back of hands | Between fingers | Backs of fingers | Thumbs | Fingertips | Wrists |
|---|---|---|---|---|---|---|---|---|
| Train | 7,058 | 1,986 | 2,378 | 1,603 | 1,897 | 1,815 | 2,010 | 437 |
| Validation | 0 | 342 | 394 | 341 | 342 | 361 | 343 | 58 |
| Test | 0 | 326 | 414 | 278 | 326 | 373 | 415 | 61 |

These were counted before one METC person was moved to the right split and 10 duplicate files were dropped, so expect small changes. Validation and test have no "other" until the PSKUS parts arrive, so false alarms can't be measured yet.

## 5. How to continue

Run everything from the project folder.

```bash
# 1. Finish the downloads (resumes, checks every file, safe to re-run)
.venv/bin/python tools/download.py 5

# 2. Compute features (skips finished videos; re-run when new data arrives)
.venv/bin/python -m handwash.extract --sources kaggle,metc,pskus,jurmala --views 2

# 3. Train, then score on people and departments the model has never seen
.venv/bin/python -m handwash.train --name base
.venv/bin/python -m handwash.evaluate --name base --split test

# 4. Try it on a webcam, a phone or a file
.venv/bin/python -m handwash.live --source 0 --model runs/base/model.pt --skip-wrists

# Tests
.venv/bin/python -m pytest tests tools -q
```

Don't run two copies of step 1 or step 2 at once. Both were running in the background when this was written; check with `pgrep -fl "fetch_all|download.py|handwash.extract"`.

**Record your own clips** (at least 4 people, 2–3 backgrounds and lighting setups):

```bash
.venv/bin/python -m tools.recorder.record_guided --person p01 --source 0 --protocol per_step --reps 10 --background b1 --lighting l1 --consent
.venv/bin/python -m tools.recorder.record_guided --person p01 --source 0 --protocol skip_steps --reps 3 --consent
.venv/bin/python -m tools.recorder.ingest --check        # what is still missing
```

- For a phone, replace `0` with `http://<phone-ip>:8080/video` (IP Webcam app).
- Use codes such as `p01`, never real names.
- `--protocol` can be `per_step`, `full_rub`, `short_rub`, `skip_steps` or `wrong_order`.

**Correct the labels:** `.venv/bin/python -m tools.tagger.tagger data/own/p01 --annotator yourname`. Keys are in `tools/tagger/README.md`.

**New machine:** Python 3.13, then `pip install torch timm numpy pandas scikit-learn opencv-python mediapipe tqdm matplotlib pytest`. Copy `data/` and `models/hand_landmarker.task` too, because git doesn't hold them.

## 6. Next steps, in order

1. Let the extraction finish, then train and evaluate the first model on METC and Kaggle.
2. When DataSet5, 2 and 10 arrive, extract them, retrain, and report the ICU result.
3. Re-extract METC with a larger crop (see issue 1 below) and compare.
4. Try the recorder, tagger and live grader once with a real camera.
5. Record own hand-rub clips, fine-tune on them, and test on a person left out of training. `own()` in `handwash/sources.py` takes `test_people` and `val_people`, but no command-line option sets them yet.
6. Re-tune the pass thresholds on own recordings. People hold each step for about 3 s in a demo, so 2 s per step may be safe and would cut false ticks.

## 7. Known issues and risks

1. **METC hands are still partly cut off in 29% of detected hands** (38% before the crop was improved). Kaggle is at 0.6% and PSKUS at 3.5%. These only count hands MediaPipe could find. `crop_side()` in `handwash/extract.py` sets the size; delete the METC files in `data/features/` before re-extracting.
2. **Washing is not rubbing.** Accuracy on public data won't tell you how it does at the bedside. Only own recordings will.
3. **The labels themselves are noisy.** PSKUS annotators agree on 85.6% of washing frames (kappa about 0.80), so per-frame accuracy much above that isn't realistic. The project brief quotes 0.75 per frame for the dataset authors' own model.
4. **PASS/FAIL can't be judged on the ICU set.** The planner counted only 3 of its 316 videos as a pass. Use METC and own recordings for that.
5. **Wrists rest on 50 clips from one dataset,** with a few byte-identical files stored under different person numbers.
6. **Evaluation differs slightly from the paper.** Ours uses the majority vote for "is washing"; the paper needs all annotators to agree. Say so when comparing numbers.
7. **Live ticks lag by about 1.5 s,** because the model looks ahead that far.
8. **The live grader's default model path, `runs/final/model.pt`, doesn't exist yet.** Pass `--model`.

## 8. What each agent handed over

Six agents worked on this and all are closed. Their code was reviewed, and the fixes are listed below.

### Opus planner
- **Delivered:** the model choice, a review of the core code, the training recipe and the scoring rule. It didn't deliver a full written plan, an evaluation protocol or a risk list; those were cut for time.
- **Fixed from its review:**
  - labels were stored inside the feature files, so later label fixes would have had no effect
  - one METC person was in both training and validation
  - annotator disagreements were masked twice, losing 16% of PSKUS and 82% of Jurmala step frames in its sample
  - the wrist rule made it free to call any rubbing "wrists"
  - faucet frames could count as wrists
  - own clips from two people with the same file name would overwrite each other
- **Its training recipe, as built:** 6.4 s windows, batch 64, AdamW at 1e-3, source mix of PSKUS 40%, METC 25%, Kaggle 25% and Jurmala 10%. Own data gets half of every batch once it exists.
- **Not done from its advice:** speed changes as augmentation, three training seeds, leave-one-sink-out testing on Kaggle, and tuning that must flag at least 90% of skipped steps.

### Dataset validator (`tools/validate/`)
- **Delivered:** `reports/dataset_validation.md`. All 1,123 videos decoded in full, with 0 length mismatches, 0 unreadable files and 0 invalid codes.
- **Found:** 10 pairs of identical files (now dropped automatically) and one Jurmala annotation without a video.
- **Not done:** figures, a README, and the cross-check against the official statistics file.
- **Re-run after new downloads:** `.venv/bin/python -m tools.validate.validate_dataset --data-root data/raw --full-decode --workers 3`

### Visual QA (`tools/validate/visual_qa.py`)
- **Delivered:** 25 sheets of sample frames in `reports/visual_qa/` and the crop check. The sheets stay out of git because they show hospital staff.
- **Found:** all 24 sampled wrist clips look right, and "back of hands" and "between fingers" are clearly different.
- **Clips worth a second look:**
  - between fingers, but looks like palm to palm: `HandWash_016_A_04_G_04`, `HandWash_015_A_04_G_04`, `HandWash_011_A_04_G_02`
  - backs of fingers, hands apart: `HandWash_015_A_06_G_04`, `HandWash_009_A_05_G_02`, `HandWash_010_A_06_G_02`
  - thumbs, hands apart or low: `HandWash_009_A_08_G_02`, `HandWash_009_A_07_G_02`, `HandWash_015_A_08_G_04`
- **Not done:** the full hand-detection benchmark. The figures in section 3 come from smaller checks.

### Tagging tool (`tools/tagger/`)
- **Delivered:** play, step and seek; keys 0–7; paint and segment marking; undo; autosave; a review mode that compares model predictions with labels.
- **Fixed in review:** it skipped every clip made with the recorder. It now opens them with the automatic labels filled in and leaves the uncertain frames for a person.

### Guided recorder (`tools/recorder/`)
- **Delivered:** on-screen prompts, automatic labels, the demo's mistake routines, import of phone clips, and a coverage check. Recording is refused without `--consent`.
- **Fixed in review:** it froze if the camera dropped out. The loader also now ignores the frames it marks as uncertain.
- **Limit:** frame rate over Wi-Fi can vary within a clip.

### Data search (`data/raw/SOURCES.md`)
- **Delivered:** the Kaggle set with its wrist clips identified, parts of METC and Jurmala, and a licence guide.
- **For the rest of the plan (listed, not downloaded):** CEPDOF for overhead people tracking and CPPE-5 for gloves are the best openly available options. It found no public data for the WHO 5 Moments or bed-zone entry.

## 9. Where things are

| Path | Contents |
|---|---|
| `handwash/` | `labels.py` classes and voting, `sources.py` datasets and splits, `extract.py` crops and features, `model.py`, `train.py`, `scoring.py` pass rule and result event, `evaluate.py`, `live.py` |
| `tools/` | `tagger/`, `recorder/`, `validate/`, `download.py` |
| `tests/` | Core tests. Each tool has its own `tests/` folder. |
| `data/raw/`, `data/features/`, `data/own/` | Datasets, saved features, own recordings. Not in git. |
| `runs/`, `reports/` | Trained models, results |
| `staging/` | Unused; drafts were reviewed on the branch instead |

**For the later parts of the plan:** each finished rub produces a `RubResult` event with the times, seconds per step, steps covered and missed, pass or fail, message and an optional person code. `handwash.live` can append it to a file (`--events`) or send it to a URL (`--post`). The zone tracker, rules engine, alerts and dashboard haven't been started.
