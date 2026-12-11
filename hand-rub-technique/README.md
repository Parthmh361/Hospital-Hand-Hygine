# Hand rub / hand wash technique module

Grades the WHO hand rub and hand wash steps from a camera, live, and says which steps were missed or not done
properly. It is the "technique" half of the ward hand hygiene monitor; the patient-zone (5 moments) module is in the
repository root.

## Run it

```
cd hand-rub-technique
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m app.server            # then open http://localhost:8000 in Chrome
```

`.venv/bin/python -m app.server --lan` serves it on the local Wi-Fi (https, with an access key it prints) for phones.

The trained model the app uses is included in `runs/final/` (model, rules, calibration, test report).

## Read next

- `TECHNICAL.md`: models, every preprocessing and normalisation step, training, datasets, results.
- `HANDOFF.md`: state of the work and how to continue.
- `showcase/`: the end-to-end presentation page; `showcase/HANDOFF.md` explains it.

## Not included (large or licensed; stay local)

- Datasets, extracted features and teaching recordings (`data/`): download with `tools/download.py`.
- Other training runs and backups (`runs/`, `backups/`), and `runs/final/replay.npz` (53 MB, only used to keep
  "Update the model" from forgetting; teaching still works without it).
- The moment clips in `showcase/videos/` (Hand Hygiene Australia training film, local testing only) and the two
  hand-wash showcase videos (rebuild with `tools/make_showcase_data.py`).
