# Choosing k for single-cell FLIM classification

Keep the original grid as the reference. On the full data it selects 41 neighbours, standard scaling and inverse-distance voting. No alternative selection rule showed a reliable BA gain after Holm adjustment. A small difference does not establish equivalence.

| Rule | Full-data k | Original nested BA | Mean BA across ten other partitions |
|---|---:|---:|---:|
| Original grid | 41 | 58.76% | 57.95% |
| All integers | 38 | 58.49% | 57.69% |
| Odd integers | 43 | 58.49% | 57.72% |
| One standard error | 201 | 58.10% | 58.33% |
| Chord elbow | 14 | 58.28% | 57.81% |
| Rounded square root | 99 | 58.72% | 58.93% |
| One neighbour | 1 | 57.77% | 57.59% |

The full-data k is for deployment after tuning. Each outer training fold selected its own setting. For example, the square-root rule used 83 to 93 neighbours across the 55 outer fits. Its mean BA advantage over the original grid in the ten additional partitions was 0.98 points (95% interval −0.27 to +2.05, raw p = 0.235). Mean steatosis recall rose from 58.67% to 63.91% while fibrosis recall fell from 38.91% to 36.87%.

![Tuning curves and paired comparisons](knn.png)

## How the rules work

The input contains a1, a2, a3, t2, t3 and tm. We tested all 201 values with standard and robust scaling and uniform and inverse-distance votes. Scaling is fitted inside each training fold. We use 5 grouped outer folds and 3 grouped inner folds. The full-data settings use 5 grouped tuning folds. BA is mean class recall pooled over held-out predictions. The original grid uses 1, 3, 5, 11, 21, 41 and 81. The dense and odd rules maximize pooled BA over the full and odd grids. Equal candidate scores follow grid order.

Lecture 7-1 slide 12 recommends odd k to reduce ties. With three classes ties remain possible. The full-data dense winner has a top-vote tie in 2.08% of validation rows. Ties use sorted class order (fibr, norma, steat). Lecture 4-3 uses the elbow for principal components. Lecture 4-2 discusses entropy for discretization. The following extensions are exploratory.

The elbow maximizes the vertical gap above a chord from k=1 to the first global maximum of the best BA at each k. Its median choice was 6 and its range was 1–107. Mean Shannon entropy uses normalized vote weights in bits. With k=1 it is always zero, even on errors. Minimizing it would reward unanimity regardless of correctness.

The one-SE rule uses unweighted mean fold BA. Its cutoff is the highest mean minus that setting's sample standard deviation across folds divided by the square root of the fold count. We choose the largest eligible k, breaking ties by mean BA. It reached 201 in 47 of 55 fits. This is a grid boundary. The fold SE is a smoothing heuristic because training sets overlap. The square-root rule rounds the square root of the outer training size. Scaling and voting are tuned for each constrained k.

## Statistical interpretation

For each of six alternatives versus the original grid, we test the original partition and the average of ten further partitions separately. We average correctness within each cell across repetitions, then group contributions by the 26 filename prefixes. We resample entire prefixes 100,000 times for pointwise percentile intervals, recalculating class counts. Two-sided sign swaps of paired prefix contributions use 100,000 draws and Holm adjustment over 12 tests. Intervals and tests use different procedures. The original dense interval barely excludes zero while the raw swap p is 0.064. No adjusted p is below 0.05.

All results reuse 9,834 cells from 104 fields. Prefixes are proxies with unverified animal identity. The tests assume exchangeability by prefix and condition on fitted predictions. Shared training sets limit inference. Independent data are needed for a claim of superiority on new animals.

## Fixed neighbourhood sizes

With standard scaling and inverse-distance voting held constant, fixed k = 14 averaged 59.00% BA against 59.21% at 41. The paired change was −0.22 points (95% interval −0.88 to +0.51, adjusted p = 1.00). None of the eight post hoc comparisons passed a separate Holm correction. See [scores](fixed_scores.csv) and [paired tests](fixed_tests.csv).

## Replay

Extract the archive and open K_selection.ipynb. The notebook runs the statistical analysis from cached predictions by default. Set refit to True to rerun nested tuning. Alternatively run python experiment.py, python fixed.py and python analysis.py with the included requirements. The figures and scores refer to tissue labels inherited from images.

[Source data](https://doi.org/10.5281/zenodo.19678567) by Shchechkin et al. (2026), CC BY 4.0.
