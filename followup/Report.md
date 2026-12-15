# Does the apparent improvement justify a change?

The original six-feature kNN remains a useful reference. No comparison shows a statistically reliable gain in balanced accuracy (BA) after Holm adjustment at 5%. The evidence leaves room for both benefit and harm. All experiments use the same rat liver FLIM collection.

## Ten new grouped partitions

| Classifier | Mean BA | Normal recall | Steatosis recall | Fibrosis recall |
|---|---:|---:|---:|---:|
| Random forest | 58.92% | 73.79% | 66.82% | 36.14% |
| kNN with three times | 58.58% | 74.72% | 57.04% | 43.97% |
| LDA | 58.34% | 77.95% | 68.87% | 28.19% |
| Logistic regression | 58.33% | 76.96% | 68.15% | 29.87% |
| kNN with six inputs | 57.95% | 76.27% | 58.67% | 38.91% |

Random forest gained 0.96 percentage points over six-input kNN (95% interval −0.84 to +2.45, raw p = 0.389). Dropping the three explicit amplitude columns gained 0.63 points (−1.23 to +2.39, raw p = 0.546). Neither gain supports a claim of superiority. The corrected repeated CV sensitivity analysis also found no BA difference at 5%. An equivalence claim would require a justified margin.

Fibrosis recall tells a different story. Six-input kNN gained 10.73 points over LDA (adjusted p = 0.031), while losing 10.19 points of steatosis recall. Three-time kNN gained 15.79 points of fibrosis recall over LDA (adjusted p = 0.044). The direct comparison of three versus six inputs for fibrosis gained 5.06 points (raw p = 0.053, adjusted p = 1.00). The three-time input still includes tm, which carries amplitude information.

![Paired differences between models](effects.png)

The plotted intervals are pointwise. The left panel shows BA. The right panel focuses on fibrosis. The labels kNN-3 and kNN-6 indicate the number of input features.

## What changes in practice?

On the original partition, multiplying the fibrosis score by 1.25 increased fibrosis recall by 7.20 points (adjusted p = 0.015). Raising that score can only maintain or increase its recall. The model gained 238 correct fibrosis predictions and lost 191 correct steatosis and 21 correct normal predictions. The net gain was 26 of 9,834 cells and 0.38 BA points (−0.75 to +1.41). Keep the original voting rule unless a higher cost for missed fibrosis is justified.

The target mix also matters. Giving each regeneration day equal weight within each class changes BA from 58.76% to 46.61% on the original predictions. Only five normal images cover the two later days. The scenario illustrates sensitivity to cohort composition. It cannot identify a causal effect of regeneration or acquisition settings.

## Statistical scope

The p-values above use Monte Carlo sign swaps. The complete PDF also reports exact counts from paired_exact.csv. Both methods agree on all adjusted decisions. All 44 primary tests use paired out-of-fold predictions, a two-sided prefix-level swap test and Holm adjustment. We used 100,000 sign draws and 100,000 paired prefix bootstrap draws. The bootstrap recomputes class totals on each draw. Repeated predictions are averaged within cells before resampling. The 26 groups follow filenames, and animal identity is unverified. Shared training data limit independence. These exploratory tests condition on fitted predictions. The secondary analysis compares 50 refitted folds with an approximate correlation correction. Seven of the ten partitions have a fold with a single prefix for at least one class.

A new acquisition series with confirmed animal IDs and an agreed loss for each error type would support an independent decision. [Notebook](IDA_followup.ipynb) · [All contrasts](paired.csv) · [Replay instructions](README.md)
