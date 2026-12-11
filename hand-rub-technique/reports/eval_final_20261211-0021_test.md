# Results: final_20261211-0021 on held-out test data

Tuned on validation only: a step counts at 0.6 s in total, smoothing 1.5 s.

## kaggle

- Frames scored: 4244
- Frame accuracy: 75.4% (always guessing the most common class: 19.9%)
- Macro-F1: 0.718 (95% range over people: 0.69 to 0.76, 3 people or videos)

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| palm to palm | 0.00 | 0.00 | 0.00 | 54 |
| back of hands | 1.00 | 1.00 | 1.00 | 70 |
| between fingers | 0.58 | 0.80 | 0.67 | 34 |
| backs of fingers | 0.92 | 1.00 | 0.96 | 72 |
| thumbs | 1.00 | 0.68 | 0.81 | 84 |
| fingertips | 0.64 | 1.00 | 0.78 | 58 |
| wrists | 1.00 | 0.69 | 0.81 | 52 |

- Whole clips named correctly: 85.3% of 34
- Per step: {'palm to palm': '0/3', 'back of hands': '6/6', 'between fingers': '3/3', 'backs of fingers': '6/6', 'thumbs': '5/6', 'fingertips': '5/5', 'wrists': '4/5'}

## metc

- Frames scored: 16166
- Frame accuracy: 82.4% (always guessing the most common class: 20.5%)
- Macro-F1: 0.820 (95% range over people: 0.76 to 0.87, 14 people or videos)

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| palm to palm | 0.89 | 0.84 | 0.86 | 246 |
| back of hands | 0.88 | 0.81 | 0.84 | 316 |
| between fingers | 0.67 | 0.73 | 0.70 | 221 |
| backs of fingers | 0.77 | 0.94 | 0.85 | 234 |
| thumbs | 0.82 | 0.79 | 0.80 | 268 |
| fingertips | 0.90 | 0.83 | 0.86 | 331 |

- Episodes: 42; step done / not done agrees with annotators: 88.1%
- Done steps found: 96.4%; skipped steps flagged: 26.7%
- PASS/FAIL agreement: 85.7% (32 true passes, 3 false passes, 3 false fails)

## pskus

- Frames scored: 148419
- Frame accuracy: 91.6% (always guessing the most common class: 90.4%)
- Macro-F1: 0.382 (95% range over people: 0.35 to 0.42, 294 people or videos)

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| other | 0.94 | 0.98 | 0.96 | 13410 |
| palm to palm | 0.63 | 0.13 | 0.22 | 443 |
| back of hands | 0.65 | 0.77 | 0.70 | 426 |
| between fingers | 0.38 | 0.14 | 0.21 | 195 |
| backs of fingers | 0.25 | 0.22 | 0.23 | 110 |
| thumbs | 0.28 | 0.15 | 0.19 | 128 |
| fingertips | 0.21 | 0.14 | 0.17 | 130 |

- Episodes: 294; step done / not done agrees with annotators: 78.4%
- Done steps found: 42.1%; skipped steps flagged: 91.6%
- PASS/FAIL agreement: 97.6% (3 true passes, 4 false passes, 3 false fails)
