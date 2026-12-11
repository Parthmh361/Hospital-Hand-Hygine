# Results: try_km on held-out test data

Tuned on validation only: a step counts at 3.0 s in total, smoothing 1.1 s.

## kaggle

- Frames scored: 4244
- Frame accuracy: 72.8% (always guessing the most common class: 19.9%)
- Macro-F1: 0.704

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| palm to palm | 1.00 | 0.82 | 0.90 | 54 |
| back of hands | 1.00 | 0.99 | 0.99 | 70 |
| between fingers | 0.44 | 0.25 | 0.32 | 34 |
| backs of fingers | 1.00 | 0.98 | 0.99 | 72 |
| thumbs | 1.00 | 0.15 | 0.26 | 84 |
| fingertips | 0.36 | 1.00 | 0.53 | 58 |
| wrists | 1.00 | 0.88 | 0.94 | 52 |

- Whole clips named correctly: 73.5% of 34
- Per step: {'palm to palm': '3/3', 'back of hands': '6/6', 'between fingers': '0/3', 'backs of fingers': '6/6', 'thumbs': '0/6', 'fingertips': '5/5', 'wrists': '5/5'}

## metc

- Frames scored: 13192
- Frame accuracy: 76.9% (always guessing the most common class: 21.5%)
- Macro-F1: 0.765

| Class | Precision | Recall | F1 | Seconds |
|---|---|---|---|---|
| palm to palm | 0.82 | 0.76 | 0.79 | 200 |
| back of hands | 0.93 | 0.71 | 0.80 | 240 |
| between fingers | 0.58 | 0.80 | 0.67 | 188 |
| backs of fingers | 0.73 | 0.88 | 0.80 | 188 |
| thumbs | 0.81 | 0.60 | 0.69 | 220 |
| fingertips | 0.80 | 0.86 | 0.83 | 284 |

- Episodes: 25; step done / not done agrees with annotators: 93.3%
- Done steps found: 93.3%; skipped steps flagged: none to find
- PASS/FAIL agreement: 68.0% (25 true passes, 0 false passes, 8 false fails)
