# Trained models

The app loads `runs/final/`, a copy of **final_20261211-0710**. Scores are macro-F1, 0 to 1:
validation decides which model is used; test is held-out people and departments, looked at once.

| Model | Kind | In use | Loads | Validation | Test | Trained on |
|---|---|---|---|---|---|---|
| `exp_base` | experiment (one network) |  | yes | kaggle 0.85, metc 0.76, pskus 0.56 (mean 0.7216) | - | - |
| `exp_base_kaggle_metc` | experiment (one network) |  | yes | kaggle 0.49, metc 0.76 (mean 0.6263) | - | - |
| `exp_base_kaggle_metc_seed1` | experiment (one network) |  | yes | kaggle 0.64, metc 0.74 (mean 0.6893) | - | - |
| `exp_base_kaggle_metc_seed2` | experiment (one network) |  | yes | kaggle 0.57, metc 0.79 (mean 0.6776) | - | - |
| `exp_base_pskus_metc_kaggle` | experiment (one network) |  | yes | kaggle 0.70, metc 0.72, pskus 0.54 (mean 0.6524) | - | - |
| `exp_base_pskus_metc_kaggle_jurmala_own` | experiment (one network) |  | yes | kaggle 0.59, metc 0.75, pskus 0.55 (mean 0.6286) | - | - |
| `exp_context` | experiment (one network) |  | yes | kaggle 0.89, metc 0.80, pskus 0.62 (mean 0.7708) | - | - |
| `exp_context_basin_pskus_metc_kaggle_jurmala_own` | experiment (one network) |  | yes | kaggle 0.60, metc 0.82, pskus 0.54 (mean 0.6547) | - | - |
| `exp_context_flow_pskus_metc_kaggle` | experiment (one network) |  | yes | kaggle 0.70, metc 0.83, pskus 0.66 (mean 0.7296) | - | - |
| `exp_context_flow_pskus_metc_kaggle_seed1` | experiment (one network) |  | yes | kaggle 0.65, metc 0.83, pskus 0.62 (mean 0.701) | - | - |
| `exp_context_pskus_metc_kaggle` | experiment (one network) |  | yes | kaggle 0.64, metc 0.80, pskus 0.59 (mean 0.6747) | - | - |
| `exp_context_pskus_metc_kaggle_jurmala_own` | experiment (one network) |  | yes | kaggle 0.65, metc 0.81, pskus 0.64 (mean 0.6961) | - | - |
| `exp_context_pskus_metc_kaggle_seed1` | experiment (one network) |  | yes | kaggle 0.64, metc 0.81, pskus 0.61 (mean 0.6858) | - | - |
| `exp_skel_kaggle_metc` | experiment (one network) |  | yes | kaggle 0.58, metc 0.79 (mean 0.6821) | - | - |
| `exp_skel_kaggle_metc_seed1` | experiment (one network) |  | yes | kaggle 0.59, metc 0.78 (mean 0.6808) | - | - |
| `exp_skel_kaggle_metc_seed2` | experiment (one network) |  | yes | kaggle 0.59, metc 0.75 (mean 0.6731) | - | - |
| `final_20261210-2304` | app model, base |  | yes | kaggle 0.93, metc 0.78, pskus 0.59 (mean 0.7669) | kaggle 0.71, metc 0.79, pskus 0.29 | pskus 678, metc 122, kaggle 222 |
| `final_20261211-0021` | app model, context |  | yes | kaggle 0.81, metc 0.81, pskus 0.60 (mean 0.7399) | kaggle 0.72, metc 0.82, pskus 0.38 | pskus 2035, metc 122, kaggle 222, own 1 |
| `final_20261211-0140` | app model, base |  | yes | kaggle 0.67, metc 0.77, pskus 0.58 (mean 0.6742) | kaggle 0.78, metc 0.81, pskus 0.38 | pskus 2562, metc 122, kaggle 222, jurmala 1449, own 1 |
| `final_20261211-0251` | app model, context |  | yes | kaggle 0.72, metc 0.83, pskus 0.64 (mean 0.726) | kaggle 0.67, metc 0.84, pskus 0.46 | pskus 2562, metc 122, kaggle 186, jurmala 2421, own 1 |
| `final_20261211-0710` | app model, context_flow | **yes** | yes | kaggle 0.78, metc 0.85, pskus 0.66 (mean 0.7654) | kaggle 0.76, metc 0.85, pskus 0.51 | pskus 2562, metc 122, kaggle 186, jurmala 2421 |
| `try_km` | experiment (one network) |  | yes | kaggle 0.66, metc 0.69 (mean 0.6777) | - | - |

Switch the app to another model: `python -m tools.models use <name>`, then reload the page.
Back up every model: `python -m tools.models backup <folder>`.
Each folder holds model.pt (weights), card.json (data and scores), rules.json (tuned smoothing),
report.md (test report) and replay.npz (examples used when teaching new hands).
