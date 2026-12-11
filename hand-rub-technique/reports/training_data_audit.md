# Training data check

Every video the model trains or is scored on. Nothing was changed.

| Source | annotation length mismatch (that annotator ignored) | no features | split skip | split test | split train | split val | videos | with features |
|---|---|---|---|---|---|---|---|---|
| pskus | 1 | 0 | 18 | 316 | 2562 | 289 | 3185 | 3167 |
| metc | 0 | 1 | 0 | 42 | 123 | 46 | 211 | 210 |
| kaggle | 0 | 0 | 0 | 34 | 186 | 71 | 291 | 291 |
| jurmala | 0 | 5 | 0 | 0 | 2426 | 0 | 2426 | 2421 |

## Labelled seconds per class

| Source / split | other | palm to palm | back of hands | between fingers | backs of fingers | thumbs | fingertips | wrists | other or wrists |
|---|---|---|---|---|---|---|---|---|---|
| jurmala train | 36113 | 1420 | 619 | 467 | 350 | 316 | 373 | 0 | 17716 |
| kaggle test | 0 | 54 | 70 | 34 | 72 | 84 | 58 | 52 | 0 |
| kaggle train | 0 | 223 | 399 | 191 | 430 | 390 | 377 | 327 | 0 |
| kaggle val | 0 | 105 | 183 | 88 | 192 | 185 | 149 | 136 | 0 |
| metc test | 0 | 246 | 316 | 221 | 234 | 268 | 331 | 0 | 873 |
| metc train | 0 | 732 | 832 | 775 | 645 | 732 | 956 | 0 | 2527 |
| metc val | 0 | 259 | 253 | 258 | 207 | 234 | 256 | 0 | 871 |
| pskus test | 7823 | 468 | 466 | 210 | 119 | 133 | 134 | 0 | 6508 |
| pskus train | 42106 | 3605 | 3549 | 1961 | 2148 | 1942 | 1879 | 0 | 40148 |
| pskus val | 5012 | 507 | 647 | 402 | 287 | 315 | 328 | 0 | 6568 |

## Problems (first 10 per source)

- metc: 1
  - no features: metc_Interface_number_3_2021-08-12_08-50-43-59-3
- jurmala: 5
  - no features: jurmala_Location_1_2020-10-17_13-40-49_camera100.avi-fix
  - no features: jurmala_Location_3_2020-09-09_05-47-24_camera104.avi-fix
  - no features: jurmala_Location_3_2020-09-09_05-49-38_camera104.avi-fix
  - no features: jurmala_Location_4_2020-10-25_10-34-02_camera104.avi-fix
  - no features: jurmala_Location_4_2020-10-26_04-49-41_camera104.avi-fix
