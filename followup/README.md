# FLIM classification follow-up

Open [IDA_followup.ipynb](IDA_followup.ipynb) in this directory after extracting the archive. It contains executed cells and recomputes paired tests and the figure using the supplied held-out predictions. A Python 3.13 environment with Jupyter and the packages in ../requirements.txt is sufficient. The archive includes an updated study based on Zema at c1eb59c and the [source dataset](https://doi.org/10.5281/zenodo.19678567) by Shchechkin et al. (2026), CC BY 4.0.

## Experiments

- [Ranking stability](stability.md) compares four model families across ten new partitions. replication.py evaluates the three-time kNN on the same partitions.
- [Feature selection](features.md) covers the original five partitions from the review.
- [Fibrosis decisions](fibrosis.md) reports all four score multipliers.
- [Cohort composition](cohorts.md) measures the sensitivity to day weights and error concentration.

To refit all models and recreate the tables from the followup directory, run the commands below. The baseline script uses the same model functions as the repeated runs. Keep the repository structure intact.

    python -m pip install -r ../requirements.txt
    python original.py
    python features.py
    python cohorts.py
    python fibrosis.py
    python stability.py
    python replication.py
    python sensitivity.py
    python paired.py
    python exact.py

## Reading the results

In [paired.csv](paired.csv) the contrast is left minus right. Delta and interval limits are in percentage points. The last three class columns before holm are changes in correct calls averaged over splits. The adjusted p-values cover 44 tests. A small p-value alone says nothing about whether an effect justifies its cost. No equivalence margin or relative cost of mistakes was provided.

The original and weights rows use one allocation, features uses five and stability uses ten. All reuse the same 26 filename groups. The name times denotes kNN on t2, t3 and tm. Full and knn refer to kNN on six features. Selected chooses between the two inside each training fold. The w125 rule multiplies the fibrosis score by 1.25, with analogous notation for other weights.

The [fold sensitivity check](fold_check.csv) uses corrected paired t-tests on equal-weight fold scores. It has a separate Holm adjustment across ten secondary comparisons. The two analyses answer slightly different questions. Unadjusted percentile intervals can exclude zero even when a randomization test does not reject. See the notebook for assumptions and limitations.
