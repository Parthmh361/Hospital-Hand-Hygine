# Dataset archive check

Every archive in `data/raw` (including files moved in from Downloads to `data/raw/incoming`).
Nothing was unpacked to make this table; duplicates are found by checksum (MD5).

| Archive | GB | Dataset | Videos | Label files | Used by the model | Verdict |
|---|---|---|---|---|---|---|
| `pskus/zips/DataSet1.zip` | 0.58 | PSKUS hospital (Zenodo 4537209) | 117 | 758 | 117 of 117 | useful: labelled washing videos |
| `pskus/zips/DataSet10.zip` | 1.30 | PSKUS hospital (Zenodo 4537209) | 210 | 802 | 210 of 210 | useful: labelled washing videos |
| `pskus/zips/DataSet11.zip` | 1.13 | PSKUS hospital (Zenodo 4537209) | 349 | 698 | 349 of 349 | useful: labelled washing videos |
| `pskus/zips/DataSet2.zip` | 2.27 | PSKUS hospital (Zenodo 4537209) | 387 | 1591 | 387 of 387 | useful: labelled washing videos |
| `incoming/DataSet3.zip` | 0.47 | PSKUS hospital (Zenodo 4537209) | 240 | 700 | 240 of 240 | **FLAG: duplicate** of `pskus/zips/DataSet3.zip`, adds nothing. Safe to delete. |
| `pskus/zips/DataSet3.zip` | 0.47 | PSKUS hospital (Zenodo 4537209) | 240 | 700 | 240 of 240 | useful: labelled washing videos |
| `incoming/DataSet4.zip` | 0.11 | PSKUS hospital (Zenodo 4537209) | 41 | 160 | 41 of 41 | **FLAG: duplicate** of `pskus/zips/DataSet4.zip`, adds nothing. Safe to delete. |
| `pskus/zips/DataSet4.zip` | 0.11 | PSKUS hospital (Zenodo 4537209) | 41 | 160 | 41 of 41 | useful: labelled washing videos |
| `pskus/zips/DataSet5.zip` | 2.57 | PSKUS hospital (Zenodo 4537209) | 324 | 1472 | 322 of 324 | useful: labelled washing videos |
| `pskus/zips/DataSet6.zip` | 3.70 | PSKUS hospital (Zenodo 4537209) | 529 | 3726 | 512 of 529 | useful: labelled washing videos |
| `incoming/DataSet7.zip` | 0.67 | PSKUS hospital (Zenodo 4537209) | 208 | 892 | 208 of 208 | **FLAG: duplicate** of `pskus/zips/DataSet7.zip`, adds nothing. Safe to delete. |
| `pskus/zips/DataSet7.zip` | 0.67 | PSKUS hospital (Zenodo 4537209) | 208 | 892 | 208 of 208 | useful: labelled washing videos |
| `pskus/zips/DataSet8.zip` | 4.69 | PSKUS hospital (Zenodo 4537209) | 567 | 2152 | 450 of 567 | useful: labelled washing videos |
| `incoming/DataSet9.zip` | 0.90 | PSKUS hospital (Zenodo 4537209) | 214 | 428 | 0 of 214 | **FLAG: duplicate** of `pskus/zips/DataSet9.zip`, adds nothing. Safe to delete. |
| `pskus/zips/DataSet9.zip` | 0.90 | PSKUS hospital (Zenodo 4537209) | 214 | 428 | 0 of 214 | useful: labelled washing videos |
| `metc/zips/Interface_number_1.zip` | 0.95 | METC lab (Zenodo 5808789) | 71 | 71 | 71 of 71 | useful: labelled washing videos |
| `metc/zips/Interface_number_2.zip` | 0.72 | METC lab (Zenodo 5808789) | 70 | 70 | 70 of 70 | useful: labelled washing videos |
| `metc/zips/Interface_number_3.zip` | 0.46 | METC lab (Zenodo 5808789) | 71 | 71 | 70 of 71 | useful: labelled washing videos |
| `jurmala/zips/Location_1.zip` | 3.82 | Jurmala hospital (Zenodo 5808764) | 804 | 3196 | 0 of 804 | useful: labelled washing videos |
| `jurmala/zips/Location_2.zip` | 0.01 | Jurmala hospital (Zenodo 5808764) | 5 | 20 | 0 of 5 | useful but tiny (5 videos) |
| `jurmala/zips/Location_3.zip` | 2.48 | Jurmala hospital (Zenodo 5808764) | 0 | 0 | - | still downloading (2.5 of 9.4 GB) |
| `jurmala/zips/Location_4.zip` | 3.68 | Jurmala hospital (Zenodo 5808764) | 643 | 2554 | 0 of 643 | useful: labelled washing videos |
| `kaggle6/kaggle-dataset-6classes.tar` | 1.30 | Kaggle Hand Wash sample | 300 | 0 | 300 of 300 | useful: one step per clip, labels in folder names; only public wrist clips |

## Useful but not yet used by the model

- `pskus/zips/DataSet5.zip`: 2 videos still to process
- `pskus/zips/DataSet6.zip`: 17 videos still to process
- `pskus/zips/DataSet8.zip`: 117 videos still to process
- `pskus/zips/DataSet9.zip`: 214 videos still to process
- `metc/zips/Interface_number_3.zip`: 1 videos still to process
- `jurmala/zips/Location_1.zip`: 804 videos still to process
- `jurmala/zips/Location_2.zip`: 5 videos still to process
- `jurmala/zips/Location_4.zip`: 643 videos still to process

## Flagged

- `incoming/DataSet3.zip`: **FLAG: duplicate** of `pskus/zips/DataSet3.zip`, adds nothing. Safe to delete.
- `incoming/DataSet4.zip`: **FLAG: duplicate** of `pskus/zips/DataSet4.zip`, adds nothing. Safe to delete.
- `incoming/DataSet7.zip`: **FLAG: duplicate** of `pskus/zips/DataSet7.zip`, adds nothing. Safe to delete.
- `incoming/DataSet9.zip`: **FLAG: duplicate** of `pskus/zips/DataSet9.zip`, adds nothing. Safe to delete.

## What the useful data covers, and what is missing

- All public data is soap-and-water **washing at a sink**. None shows **alcohol hand rub**, the use case of the app.
- **Wrists** (step 7) are labelled only in the Kaggle sample (50 clips).
- Closest to a phone or webcam above the hands: **Kaggle** (top-down). PSKUS and Jurmala are ceiling CCTV; METC is a high side view.
- The missing pieces come only from recordings made with the app's Teach panel, by several people.
