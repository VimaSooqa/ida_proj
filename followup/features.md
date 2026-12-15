# Does kNN need the amplitude measurements?

Using only `t2`, `t3` and `tm` increased mean balanced accuracy from **59.43% to 59.80%** across the five partitions. The difference ranged from −0.51 to +1.00 percentage points. Fibrosis recall improved in all five partitions, by 3.42 points on average. Mean recall for normal tissue and steatosis fell by 1.07 and 1.24 points, respectively.

| Outer partition | Six features BA | Three times BA | Inner selection BA | Folds choosing three times |
|---|---:|---:|---:|---:|
| Original 42 | 58.76% | 58.80% | 58.61% | 3/5 |
| Class-balanced 137 | 59.08% | 59.93% | 59.93% | 5/5 |
| Class-balanced 2026 | 62.06% | 61.55% | 61.55% | 5/5 |
| GroupKFold 138 | 58.30% | 58.77% | 57.60% | 3/5 |
| GroupKFold 2027 | 58.93% | 59.93% | 59.88% | 4/5 |
| Mean | 59.43% | 59.80% | 59.51% | 20/25 |

| Mean recall across partitions | Six features | Three times | Inner selection |
|---|---:|---:|---:|
| Normal | 75.89% | 74.82% | 74.90% |
| Steatosis | 60.90% | 59.65% | 59.79% |
| Fibrosis | 41.49% | 44.92% | 43.85% |

Each feature set was retuned separately within each outer training set, using three prefix-grouped inner folds. The grid used standard or robust scaling, uniform or inverse-distance voting, and 1, 3, 5, 11, 21, 41 or 81 neighbours. The selection rule compared pooled inner balanced accuracy and used the selected feature set and settings for the held-out rows. Each reported score pools the five outer predictions per partition before averaging class recalls.

The five partitions reuse the same 9,834 cells and 26 filename-prefix groups. The differences describe sensitivity to partitioning. The prefix-to-animal mapping remains unverified, and the experiment uses the original acquisition series. The times-only model retains `tm`, a derived lifetime that reflects amplitude contributions.

Run `python /path/to/followup/features.py` from any working directory with the [IDA project](../README.md) beside `followup`. The script uses the project's Python dependencies and writes [summary metrics](features.csv) and [cell-level predictions](features_oof.csv) beside itself. The `row` field is the zero-based row position in the original CSV.
