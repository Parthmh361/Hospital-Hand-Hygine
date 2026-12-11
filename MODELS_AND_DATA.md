# Models and datasets

Ward hand hygiene monitor, 2026-12-11. More detail and test results: `TECHNICAL.md`.

**Flow:** camera → people → who is who → hand evidence → touching or not → which moment → rub on time? → flag

## Models, in the order they run

| Step | Question | Model | Why this one |
|---|---|---|---|
| 1 | Where are the people and their hands? | **YOLO11s-pose** + ByteTrack (tracking method) | Finds body joints, including wrists, and follows each person. The "s" size found 91% of visible wrists on real ceiling pictures; the smaller "n" size found 87% |
| 2 | Who is who, staff or patient? | No AI model: our **Memory** code | Uses clothing colours and time spent in bed, so people keep their identity |
| 3 | Which pixels belong to the patient? | **YOLO11s-seg** | Gives body outlines, to measure the gap from hand to patient |
| 4 | Is the hand on the bed or just in front of it? | **Depth Anything V2 Small** | Estimates distance. Hands passing in front of the bed were the biggest source of errors |
| 5 | What does the area around the hands look like? | **SigLIP 2** | Understands images without training on thousands of our own pictures |
| 6 | What are the hands doing? | **Qwen3-VL 2B** | A second opinion: patient, equipment, surroundings, rubbing or free. Runs on the laptop |
| 7 | Final call: patient, surroundings or nothing? | **3 small models we trained** (1 random forest, 2 logistic regressions) | Combine steps 3 to 6. Small because we have few scenes, which limits overfitting |
| 8 | Is it steady over time? | No AI model: our **Steady** code | One bad picture cannot start or end a touch |
| 9 | Are they rubbing their hands? | Our **Rubbing** code, with a few learned weights | Uses Qwen's answer plus posture: hands together, elbows bent |
| 10 | Which moment is it, and was the rub on time? | No AI model: **fixed rules** | WHO moments with our own time limits, so every flag can be explained |

**Outside this flow**
- **YOLO11m-seg** suggests the bed outline during setup.
- **A glove and syringe detector** we trained. It was unreliable and gloves are out of scope, so its result is ignored.

**Not live yet:** the live dashboard uses step 1 and an older version of step 10. Steps 2 to 9 only work on saved scenes so far.

## Datasets

| Dataset | What it is | Used for |
|---|---|---|
| **Hand Hygiene Australia films** | Staged ward training clips | Main data: 12 scenes for training, 7 for validation, 8 locked for the final test |
| **MVOR** | Real hospital pictures from ceiling cameras | Testing only: does it work from a high camera? |
| **Fall Vision** | Volunteers at home | An early live demo and false-alarm tests; some pictures for the glove detector |
| **Wikimedia hospital beds** | Openly licensed photos | Collected for the bed-outline work |
| **METC and a glove/syringe set** | Hand and item pictures | Only the glove detector, which is no longer used |

## What we trained and what we did not
The large models are ready-made, trained by their makers on large datasets, and used unchanged. We trained only the small models
in step 7, the rubbing weights in step 9, and the unused glove detector.

## Licences
- Hand Hygiene Australia films: all rights reserved. Local testing only; public showing needs their permission.
- MVOR: non-commercial use only.
- YOLO11: AGPL-3.0, which matters for a commercial product.
- Fall Vision: CC0. METC: CC BY 4.0.
