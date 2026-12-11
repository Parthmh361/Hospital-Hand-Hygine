# When a step counts: final_20261211-0251

Target: a credited step frame is right at least 85% of the time, on validation videos. Each source counts equally. Test videos were used once, only to check.

| Step | Needs confidence | Validation: all calls | Validation: with threshold | Test: all calls | Test: with threshold |
|---|---|---|---|---|---|
| palm to palm | 0.80 | 67% precise, keeps 100% | 93% precise, keeps 66% | 90% precise, keeps 100% | 94% precise, keeps 32% |
| back of hands | 0.30 | 84% precise, keeps 100% | 85% precise, keeps 100% | 85% precise, keeps 100% | 85% precise, keeps 100% |
| between fingers | 0.70 | 71% precise, keeps 100% | 85% precise, keeps 68% | 63% precise, keeps 100% | 86% precise, keeps 68% |
| backs of fingers | 0.80 | 69% precise, keeps 100% | 88% precise, keeps 80% | 53% precise, keeps 100% | 85% precise, keeps 87% |
| thumbs | 0.80 | 74% precise, keeps 100% | 88% precise, keeps 68% | 69% precise, keeps 100% | 86% precise, keeps 40% |
| fingertips | 0.95 | 67% precise, keeps 100% | 87% precise, keeps 54% | 69% precise, keeps 100% | 100% precise, keeps 61% |
| wrists | 0.00 | 100% precise, keeps 100% | 100% precise, keeps 100% | 100% precise, keeps 100% | 100% precise, keeps 100% |

"Keeps" = share of the correctly recognised frames that still count after the threshold. The rest show as "not done properly" if they were the only evidence for a step.
