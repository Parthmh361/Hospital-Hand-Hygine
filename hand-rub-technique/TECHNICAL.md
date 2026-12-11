# Hand Hygiene Monitor: technical details

Updated 11 December 2026. Covers what is built and measured. Where the build differs from the hackathon plan
(`Hand Hygiene Monitor hackathon plan.pdf`), this file says so.

## 1. System overview

Two detection modules feed one rules engine on an edge laptop. Only events leave the laptop; no video is stored.

```mermaid
flowchart LR
  RFID[RFID / BLE badge readers<br/>ward door, each bed] --> RE
  TC[Technique camera<br/>phone above the sanitiser] --> TM[Module A: hand-rub technique<br/>DINOv2 + optical flow + TCN]
  CC[Overhead camera / CCTV] --> ZM[Module B: patient zones, 5 moments<br/>pose + tracking + zones]
  TM -->|rub passed / failed, per person| RE[Rules engine<br/>role rules, time windows]
  ZM -->|zone entry / exit / contact| RE
  RE --> BZ[Buzzer at the bed]
  RE --> PH[Push notification]
  RE --> DB[Dashboard + per-user report]
```

| Module | Question it answers | Input | Output |
|---|---|---|---|
| A. Technique (this repository) | Was the hand rub or wash done properly? | phone or webcam above the sanitiser or basin | per-second step, missed or unclear steps, rub time, PASS / NOT COMPLETE |
| B. Patient zones (zone team) | Did hand hygiene happen at each of the WHO 5 moments? | overhead camera / CCTV | moment events per person and bed |
| Rules engine | Was this person compliant? | events from A and B, badge identity, role | compliant / missed, alerts |

The plan's rule: a bed-zone entry needs a passed rub in the 60 s before it; leaving a zone needs a rub within 30 s
after. Both windows are starting values for the pilot. Role rules (which moments apply to whom) follow the plan's
table: OPD doctor, ward nurse, aseptic task, ward boy / housekeeping, patient attendant.

## 2. Module A: hand-rub technique, stage by stage

The plan proposed MediaPipe hand keypoints with a small GRU. Tests showed hand keypoints fail when hands rub:
both hands were found together in only 7-11% of frames (rubbing hands hide each other), and a skeleton input added
only +0.015 over 3 seeds. The built model therefore reads the picture and the motion, and uses MediaPipe only to
find where the hands are.

| Stage | What is used | Settings | Why |
|---|---|---|---|
| 1. Capture | browser camera, or a video file | 12 frames/s sent as JPEG (quality 0.75); server keeps 10 frames/s by timestamp | 10 frames/s is enough for rubbing motion and keeps 25 ms/frame on a laptop |
| 2. Find the hands | MediaPipe Hand Landmarker (`hand_landmarker.task`), video mode | frame resized to 480 px height; detection and tracking confidence 0.3; up to 2 hands | locates the hands and starts/ends a rub (hands seen 0.5 s / gone 3 s) |
| 2b. Keep a rub going | frame-difference movement check | mean pixel change > 2 (0-255) | wet, soapy hands under the tap were missed in 55 of 94 s of a real wash; movement keeps the rub open |
| 2c. Ceiling camera mode | motion-following crop instead of the hand finder | crop 0.62 of the short side | ceiling CCTV hands are too small for the hand finder (found in under 6% of frames) |
| 3. Crop | square around the hands | side = 2.0 x one hand or 1.8 x two hands, smoothed (35% per frame), held when hands vanish | matches how much of the crop hands filled in training (median 0.50-0.56) |
| 4. Normalise | resize every frame to 240 px height before cropping; crop 224 x 224; ImageNet mean/std; half precision on GPU | all sources reduced to the same 240 px height as hospital CCTV, so a sharp phone picture and a CCTV picture look alike to the model |
| 5. Image features | DINOv2 ViT-S/14 with registers (`vit_small_patch14_reg4_dinov2.lvd142m`, timm), frozen | CLS token + mean patch token = 768 numbers per frame | strong general image features learnt from 142 M images; frozen so 6,000 videos are enough and it runs live |
| 6. Movement features | Farneback optical flow between consecutive 112 x 112 grey crops | 33 numbers per frame: speed in a 4 x 4 grid (16), direction histogram turned so the strongest direction is first (8), rotation (curl), spreading (divergence), speed, share moving, turning speed (9) | tells rotating steps (thumbs, fingertips, wrists) from sliding ones (palm to palm, back of hands); measured +0.035 validation over 2 seeds; fixed palm to palm on new people |
| 7. Step network | StepNet: temporal convolution network (`handwash/model.py`) | input LayerNorm + dropout 0.3 + linear to 192; movement branch: linear-GELU-linear to 192, added; 5 residual blocks, dilations 1, 2, 4, 8, 16 (sees 3.1 s either side); two heads: 8 classes (7 steps + other) and "is rubbing" | the step depends on movement over seconds, not one picture |
| 8. Ensemble | 3 networks trained from different seeds | average of log-probabilities | steadier than one network (validation 0.765 vs 0.728-0.741 each) |
| 9. Clean up | smoothing over 1.1 s (chosen on validation), flicker runs shorter than 0.2-0.4 s removed | | removes one-frame jumps |
| 10. Judge | seconds per step added up over the whole rub; step done when its total time reaches the minimum; rub time; rules | Easy (default): step 0.5 s, hands in view count as rubbing, a step also counts when it is at least 20% likely; Easy-medium 1.0 s; Medium 1.2 s; Strict 1.5 s; wash basin 40 s and steps 1-6, hand rub 20 s and all 7 | WHO: hand rub 20-30 s, hand wash 40-60 s; real steps are often interrupted, so total time is used, not one unbroken run |
| 11. Calibration | per step, how often the model is right at each confidence on validation videos (isotonic, each source weighted equally) | cut-offs for 85% precision: palm 0.5, back 0.4, between 0.6, backs of fingers 0.6, thumbs 0.6, fingertips 0.8; scaled by strictness (0 to 1) | turns confidence into "% likely right"; Medium/Strict flag "not done properly" |
| 12. Coach | live faults and WHO tips (`handwash/coach.py`) | hands lost 1 s, paused 1.5 s, not a step 2.5 s, step too short, too dark, too far | tells the person what to fix while rubbing |
| 13. Teach a site | fine-tune all 3 networks on recordings made in the app (`handwash/personal.py`) | 200 steps, AdamW 5e-4, half of each batch from saved training windows (replay); Teach recordings train, Check recordings measure; with 2+ people one whole person is held out | the public data is wet washing at sinks; a site's own camera and dry hand rub differ |

Everything above stage 5 runs on the laptop; frames are graded in memory and dropped. Results store times,
seconds per step, faults and verdict only.

## 3. Training

| Item | Choice | Why |
|---|---|---|
| Classes | other, palm to palm, back of hands, between fingers, backs of fingers, thumbs, fingertips, wrists | the 7 steps of the WHO poster plus "other" |
| Label merging | strict majority of annotators per frame; frames without a majority ignored | PSKUS has up to 7 annotators (agreement 85.6%, kappa about 0.80) |
| Transition margins | 0.25 s around step changes ignored (METC 0.5 s, its labels lag) | boundaries are uncertain |
| Wrists in datasets without a wrists label | "other or wrists" partial label: loss accepts other, or wrists at a 0.1 discount | PSKUS / METC / Jurmala never label wrists; the discount stops "wrists" from becoming free |
| Faucet code | PSKUS/Jurmala code 7 (turning off the tap) mapped to other | it is not the wrists step |
| METC "other" | ignored | in METC it includes wrongly done steps |
| Single annotator | weight 0.5 (PSKUS/Jurmala) | no second opinion |
| Windows | 64 frames (6.4 s); half centred on a random step; Kaggle single-step clips joined into sequences | balanced steps; Kaggle clips teach step changes |
| Source mix per batch | PSKUS 0.40, METC 0.25, Kaggle 0.25, Jurmala 0.10, own 1.0 | stops the 5,000 ceiling-camera videos from swamping the basin views |
| Class weights | (median / frequency)^0.5, clipped 0.25-4 | rare steps count more |
| Loss | cross-entropy with label smoothing 0.05 + 0.3 x rubbing loss | |
| Augmentation | 2 feature views per training video: rotation +/-180 deg, mirror, zoom 0.75-1.3, shift 8%, colour gain/offset; feature noise 0.1 sd; movement features mirrored to match | cameras and hands vary; one random change per video keeps motion consistent |
| Optimiser | AdamW, learning rate 1e-3 one-cycle, weight decay 0.05, batch 64, gradient clip 1.0 | |
| Length | up to 12,000 steps, check every 300, stop after 8 checks without gain | with 4,000+ videos networks still improved at 6,000 |
| Choosing a model | best validation macro-F1; a new model replaces the one in use only if better on validation videos neither trained on (METC + PSKUS, decided before results) | the test set is looked at once, never used to choose |

## 4. Datasets

| Dataset | Videos | View | Labels | Licence | Split | Used for |
|---|---|---|---|---|---|---|
| PSKUS hospital (Zenodo 4537209) | 3,185 (3,167 usable) | ceiling CCTV at hospital sinks | per frame, up to 7 annotators | CC BY-SA 4.0 | by department: test = ICU (316), validation = second ICU (289), train 2,562, 18 skipped (unknown department) | training, validation, test |
| METC lab (Zenodo 5808789) | 211 (72 volunteers) | high side view of a basin | per frame, 1 annotator | CC BY 4.0 | by person: test 42, validation 46, train 123 | training, validation, test |
| Kaggle Hand Wash sample (via edi-riga GitHub) | 300 clips, 291 after removing byte-identical duplicates | top-down over a basin (closest to a phone above a basin) | one step per clip; the only wrists data | CC BY-SA 4.0 | by sink group: test = group 03, validation = groups 02 + 04 (10 people), train groups 01 + 05 | training, validation, test |
| Jurmala hospital (Zenodo 5808764) | 2,426 (2,421 usable) | hospital sink cameras | per frame, 2 annotators | CC BY 4.0 | all training | training |
| Own recordings (app "Teach") | 1 clip so far | the user's camera | step per clip | own | Teach = train, Check = validation | site adaptation |
| Mendeley (Tian et al.), Roboflow sets | – | – | – | – | not downloaded (Cloudflare / login) | – |

No public dataset shows dry alcohol hand rub at a phone or webcam; that gap is filled only by own recordings.
Integrity checks: every archive verified against Zenodo's md5; data audit found no damaged or misaligned features
(`reports/training_data_audit.md`, `reports/data_audit.md`).

## 5. Results

Model in use: `final_20261211-0710` (setting context + movement, 3 networks, trained on 5,291 videos).
Held-out test, frame macro-F1, 95% range by resampling people:

| Test set (never trained on) | First model (10 Dec) | Without movement | **In use** |
|---|---|---|---|
| METC lab basin, 14 people | 0.79 | 0.84 | **0.85** (0.80-0.89) |
| Kaggle top-down basin, 3 people | 0.71 | 0.67 | **0.76** (0.74-0.81) |
| PSKUS ICU ceiling camera, 294 washes | 0.29 | 0.46 | **0.51** (0.47-0.55) |

Per wash on METC: 96% of performed steps found; PASS/FAIL agrees with the annotators 86% (32 correct passes,
2 false passes, 4 false fails). On ICU: PASS/FAIL agrees 98%, 92% of skipped steps flagged.
The app's live path (hand finder + crop) loses about 0.03-0.04 against the offline crop on validation videos.

Example videos through the running app (`reports/video_test_final_20261211-0710.md`): a real, uncut best wash
passes with 7/7 steps right; a wash with four steps never done is rejected and 3 of the 4 are named.

What did not help (measured, not adopted): speed augmentation (Kaggle -0.19), MediaPipe skeleton input (+0.015,
noise level), re-weighting the "other" class at decode time (-0.04).

Known limits: steps attempted but done badly are often credited (the model recognises the kind of movement, not
its quality); between fingers vs fingertips is the most confused pair; dry hand rub in front of a webcam differs from
all training data; ceiling mode counts any movement as rubbing time.

## 6. Module B: patient zones and the 5 moments (zone team: please confirm)

From the hackathon plan and the clips page; not built in this repository.
- People: Ultralytics YOLO11-pose for body keypoints, ByteTrack for identities across frames.
- Zones: polygons drawn by hand for each camera view (beds, urine bag, line or wound, surroundings);
  `supervision` PolygonZone fires entry and exit events.
- Moments: 1 before touching a patient, 2 before a clean procedure, 3 after body-fluid risk, 4 after touching a
  patient, 5 after touching surroundings. A moment is reported about 4 s after it happens (the system waits for more
  frames); the clips count as right when within 3 s of the team's notes.
- Footage: staged training films (Hand Hygiene Australia), faces blurred; local testing only.
- Rules: moment vs last passed rub per person (60 s before entry, 30 s after exit), by role.

## 7. Privacy

Frames are turned into features or keypoints and discarded; only events are stored (`data/results.jsonl`).
Technique camera points down at hands. Teaching keeps feature numbers, not pictures. Wi-Fi access needs a
per-session key over https. Reports by role and ward by default. India's DPDP Rules apply consent and notice duties
from May 2027.

## 8. Where things are

| Path | What |
|---|---|
| `handwash/extract.py`, `flow.py`, `skeleton.py` | features: image (DINOv2), movement (optical flow), hand points |
| `handwash/model.py`, `train.py`, `train_final.py`, `experiment.py` | network, training, final 3-network model, comparisons |
| `handwash/scoring.py`, `coach.py`, `calibrate.py`, `grader.py` | judging, faults, calibration, real-time engine |
| `handwash/evaluate.py`, `evaluate_live.py`, `tools/test_videos.py` | test reports, live-path check, example videos through the app |
| `app/` | local web app (camera, examples, teaching, rules, Wi-Fi mode) |
| `runs/<model>/` | each model: weights, card (data and scores), rules, calibration, test report |
| `reports/` | all evaluations, audits and experiment results |
| `showcase/` | end-to-end presentation page |
