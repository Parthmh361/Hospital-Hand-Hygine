# Results: final_20261211-0710 on held-out test data

Tuned on validation only: a step counts at 1.5 s in total, smoothing 1.1 s.

## kaggle

- Frames scored: 4244
- Frame accuracy: 76.3% (always guessing the most common class: 19.9%)
- Macro-F1: 0.764 (95% range over people: 0.74 to 0.81, 3 people or videos)

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| palm to palm | 1.00 | 0.78 | 0.87 | 54 |
| back of hands | 1.00 | 1.00 | 1.00 | 70 |
| between fingers | 1.00 | 0.85 | 0.92 | 34 |
| backs of fingers | 0.56 | 1.00 | 0.72 | 72 |
| thumbs | 1.00 | 0.10 | 0.18 | 84 |
| fingertips | 0.58 | 1.00 | 0.73 | 58 |
| wrists | 1.00 | 0.85 | 0.92 | 52 |

- Whole clips named correctly: 82.4% of 34
- Per step: {'palm to palm': '3/3', 'back of hands': '6/6', 'between fingers': '3/3', 'backs of fingers': '6/6', 'thumbs': '0/6', 'fingertips': '5/5', 'wrists': '5/5'}

## metc

- Frames scored: 16166
- Frame accuracy: 85.5% (always guessing the most common class: 20.5%)
- Macro-F1: 0.847 (95% range over people: 0.80 to 0.89, 14 people or videos)

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| palm to palm | 0.87 | 0.87 | 0.87 | 246 |
| back of hands | 0.86 | 0.87 | 0.86 | 316 |
| between fingers | 0.74 | 0.69 | 0.71 | 221 |
| backs of fingers | 0.80 | 0.93 | 0.86 | 234 |
| thumbs | 0.89 | 0.83 | 0.86 | 268 |
| fingertips | 0.94 | 0.91 | 0.93 | 331 |

- Episodes: 42; step done / not done agrees with annotators: 87.7%
- Done steps found: 95.9%; skipped steps flagged: 26.7%
- PASS/FAIL agreement: 85.7% (32 true passes, 2 false passes, 4 false fails)

## pskus

- Frames scored: 148419
- Frame accuracy: 92.2% (always guessing the most common class: 90.4%)
- Macro-F1: 0.506 (95% range over people: 0.47 to 0.55, 294 people or videos)

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| other | 0.96 | 0.97 | 0.96 | 13410 |
| palm to palm | 0.58 | 0.57 | 0.57 | 443 |
| back of hands | 0.69 | 0.75 | 0.72 | 426 |
| between fingers | 0.41 | 0.28 | 0.33 | 195 |
| backs of fingers | 0.31 | 0.38 | 0.34 | 110 |
| thumbs | 0.30 | 0.24 | 0.27 | 128 |
| fingertips | 0.40 | 0.31 | 0.35 | 130 |

- Episodes: 294; step done / not done agrees with annotators: 82.7%
- Done steps found: 57.4%; skipped steps flagged: 91.8%
- PASS/FAIL agreement: 98.3% (3 true passes, 2 false passes, 3 false fails)
