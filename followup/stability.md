# Stability of the FLIM model ranking

10 new outer group allocations test how model rankings change with the split.

| Model | First-place finishes | Mean BA | Median BA | Min–max BA |
|---|---:|---:|---:|---:|
| LDA | 3 | 0.5834 | 0.5766 | 0.5639–0.6108 |
| kNN | 0 | 0.5795 | 0.5808 | 0.5546–0.6040 |
| LR | 2 | 0.5833 | 0.5882 | 0.5599–0.5965 |
| RF | 5 | 0.5892 | 0.5866 | 0.5630–0.6174 |

The median first–second gap was 0.0075 BA (range 0.0002–0.0150).

Each allocation used five outer folds from 26 filename groups. A shuffled GroupKFold seed was accepted only if its allocation was new and all three tissue classes appeared in every test fold. The four families used shared outer and inner folds, the submission's six FLIM predictors and its original candidate settings. Settings were retuned by pooled balanced accuracy in three grouped inner folds. Each score pools the held-out cell predictions for one allocation. A tie counts as a first-place finish for each tied model.
In 7 of 10 allocations, at least one test fold had only one filename group for a class.

The allocations reuse one collection and overlap heavily. The ranges describe sensitivity to those allocations. Filename groups have unverified animal identities, and the experiment provides no independent acquisition series.

Run stability.py with the submission dependencies installed. The default MD5-verified CSV is ../data/raw/liver_FLIM_data.csv relative to the script. Use --data to point to another copy of the same CSV.

stability_oof.csv has one row per original cell per split. Column split is the outer allocation seed; row is the zero-based original row position. Prefix, reference label and predictions from all four models accompany those identifiers.
