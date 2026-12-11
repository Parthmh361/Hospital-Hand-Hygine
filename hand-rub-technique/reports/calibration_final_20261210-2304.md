# When a step counts: final_20261210-2304

Target: a credited step frame is right at least 85% of the time, on validation videos. Each source counts equally. Test videos were used once, only to check.

| Step | Needs confidence | Validation: all calls | Validation: with threshold | Test: all calls | Test: with threshold |
|---|---|---|---|---|---|
| palm to palm | 0.80 | 70% precise, keeps 100% | 89% precise, keeps 84% | 73% precise, keeps 100% | 83% precise, keeps 35% |
| back of hands | 0.00 | 86% precise, keeps 100% | 86% precise, keeps 100% | 83% precise, keeps 100% | 83% precise, keeps 100% |
| between fingers | 0.70 | 76% precise, keeps 100% | 85% precise, keeps 79% | 42% precise, keeps 100% | 67% precise, keeps 53% |
| backs of fingers | 0.70 | 78% precise, keeps 100% | 87% precise, keeps 89% | 69% precise, keeps 100% | 83% precise, keeps 88% |
| thumbs | 0.80 | 74% precise, keeps 100% | 87% precise, keeps 79% | 49% precise, keeps 100% | 78% precise, keeps 55% |
| fingertips | 0.80 | 76% precise, keeps 100% | 85% precise, keeps 66% | 78% precise, keeps 100% | 84% precise, keeps 69% |
| wrists | 0.00 | 100% precise, keeps 100% | 100% precise, keeps 100% | 92% precise, keeps 100% | 92% precise, keeps 100% |

"Keeps" = share of the correctly recognised frames that still count after the threshold. The rest show as "not done properly" if they were the only evidence for a step.
