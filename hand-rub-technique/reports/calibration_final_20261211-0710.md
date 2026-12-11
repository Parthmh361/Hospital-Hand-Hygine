# When a step counts: final_20261211-0710

Target: a credited step frame is right at least 85% of the time, on validation videos. Each source counts equally. Test videos were used once, only to check.

| Step | Needs confidence | Validation: all calls | Validation: with threshold | Test: all calls | Test: with threshold |
|---|---|---|---|---|---|
| palm to palm | 0.50 | 81% precise, keeps 100% | 86% precise, keeps 92% | 83% precise, keeps 100% | 87% precise, keeps 89% |
| back of hands | 0.40 | 84% precise, keeps 100% | 85% precise, keeps 100% | 85% precise, keeps 100% | 87% precise, keeps 99% |
| between fingers | 0.60 | 77% precise, keeps 100% | 87% precise, keeps 81% | 74% precise, keeps 100% | 88% precise, keeps 81% |
| backs of fingers | 0.60 | 76% precise, keeps 100% | 86% precise, keeps 92% | 56% precise, keeps 100% | 67% precise, keeps 93% |
| thumbs | 0.60 | 76% precise, keeps 100% | 86% precise, keeps 87% | 75% precise, keeps 100% | 84% precise, keeps 54% |
| fingertips | 0.80 | 66% precise, keeps 100% | 87% precise, keeps 84% | 65% precise, keeps 100% | 96% precise, keeps 80% |
| wrists | 0.00 | 98% precise, keeps 100% | 98% precise, keeps 100% | 100% precise, keeps 100% | 100% precise, keeps 100% |

"Keeps" = share of the correctly recognised frames that still count after the threshold. The rest show as "not done properly" if they were the only evidence for a step.
