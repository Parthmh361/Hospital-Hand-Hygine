# Results: final_20261210-2304 on held-out test data

Tuned on validation only: a step counts at 1.0 s in total, smoothing 0.7 s.

## kaggle

- Frames scored: 4244
- Frame accuracy: 78.4% (always guessing the most common class: 19.9%)
- Macro-F1: 0.712

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| palm to palm | 1.00 | 0.03 | 0.05 | 54 |
| back of hands | 1.00 | 1.00 | 1.00 | 70 |
| between fingers | 0.36 | 0.42 | 0.39 | 34 |
| backs of fingers | 0.89 | 1.00 | 0.94 | 72 |
| thumbs | 0.67 | 0.78 | 0.72 | 84 |
| fingertips | 0.86 | 1.00 | 0.93 | 58 |
| wrists | 0.92 | 0.99 | 0.96 | 52 |

- Whole clips named correctly: 82.4% of 34
- Per step: {'palm to palm': '0/3', 'back of hands': '6/6', 'between fingers': '1/3', 'backs of fingers': '6/6', 'thumbs': '5/6', 'fingertips': '5/5', 'wrists': '5/5'}

## metc

- Frames scored: 16166
- Frame accuracy: 79.3% (always guessing the most common class: 20.5%)
- Macro-F1: 0.788

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| palm to palm | 0.80 | 0.81 | 0.80 | 246 |
| back of hands | 0.85 | 0.81 | 0.83 | 316 |
| between fingers | 0.68 | 0.70 | 0.69 | 221 |
| backs of fingers | 0.72 | 0.89 | 0.80 | 234 |
| thumbs | 0.81 | 0.73 | 0.77 | 268 |
| fingertips | 0.87 | 0.81 | 0.84 | 331 |

- Episodes: 42; step done / not done agrees with annotators: 87.7%
- Done steps found: 97.3%; skipped steps flagged: 16.7%
- PASS/FAIL agreement: 76.2% (32 true passes, 6 false passes, 4 false fails)

## pskus

- Frames scored: 148419
- Frame accuracy: 91.8% (always guessing the most common class: 90.4%)
- Macro-F1: 0.292

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| other | 0.94 | 0.99 | 0.96 | 13410 |
| palm to palm | 0.38 | 0.15 | 0.22 | 443 |
| back of hands | 0.64 | 0.72 | 0.68 | 426 |
| between fingers | 0.20 | 0.01 | 0.02 | 195 |
| backs of fingers | 0.41 | 0.06 | 0.10 | 110 |
| thumbs | 0.02 | 0.00 | 0.00 | 128 |
| fingertips | 0.60 | 0.04 | 0.07 | 130 |

- Episodes: 294; step done / not done agrees with annotators: 79.5%
- Done steps found: 32.3%; skipped steps flagged: 96.6%
- PASS/FAIL agreement: 99.0% (3 true passes, 0 false passes, 3 false fails)
