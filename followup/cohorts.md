# How much does cohort composition matter?

The original six-feature kNN reached **58.76% balanced accuracy (BA)**. Giving day 0, 3 and 7 equal weight within each class yields **46.61%** on the same held-out predictions. This sensitivity calculation changes the target mix without retraining. The equal-day mix is hypothetical.

| Cell recall or BA | Day 0 | Day 3 | Day 7 | Equal days | Original |
|---|---:|---:|---:|---:|---:|
| Normal | 84.55% | 18.78% | 12.62% | 38.65% | 74.59% |
| Steatosis | 51.34% | 70.10% | 70.45% | 63.96% | 64.34% |
| Fibrosis | 34.30% | 45.82% | 31.49% | 37.20% | 37.35% |
| BA | 56.73% | 44.90% | 38.19% | 46.61% | 58.76% |

## Observations

- Day 0 accounts for 2,525 of 2,952 normal cells. Days 3 and 7 contain just two fields from one prefix and three fields from two prefixes. The five later fields contribute 360 of 750 normal errors. Ranking fields separately within each class by absolute error count, the top eight account for 90.00% of normal errors (25.91% of cells), 50.35% of steatosis errors (23.10% of cells) and 44.45% of fibrosis errors (30.57% of cells).
- Two normal fields beginning with the same Rat17 sample1 name have 0/108 and 117/119 correct predictions despite sharing day, token and fold. One name appears truncated. Check field identity and provenance before interpreting these as distinct specimens.
- With literal token `17%` after `750nm`, fibrosis and steatosis recall are 65.62% and 33.77% across 15 and 9 fields. With `2%` they are 18.38% and 71.57% across 19 and 27 fields. Of 506 fibrosis cells called normal, 503 carry `2%`. All fibrosis fields at weeks 6 and 8 carry this token and no earlier fibrosis field does.
- At week 6, day 0, both pathologies share `2%`. Only 14/277 fibrosis cells were correct and 247 were called steatosis. All three fibrosis fields had recall below 10%, spanning three prefixes and three folds. Steatosis recall was 138/282 across three fields. This is a local failure across several fitted models.

## Interpretation and replay

Biological stage, sample preparation and acquisition differences could each contribute. Raw tokens have inconsistent notation and no shared value across controls and pathologies. Their physical meaning is unverified. Day denotes regeneration time and week denotes pathology development. These exploratory contrasts cannot isolate a causal effect. Prefixes are proxies for grouping, and cells within fields are correlated.

Run `python path/to/cohorts.py` from any directory with the original project dependencies and CSV in `../data/raw/` relative to this script. The script reuses the five fold-specific settings reported in the nearest-neighbours section of the main notebook, fits each on its original training split, and checks all nine confusion counts against the notebook. It writes `cohort_day_weights.csv`, `cohort_fields.csv` and `cohort_summary.csv` alongside the script. Filter the summary by one grouping at a time to avoid counting the same cells repeatedly. All field summaries describe cell predictions.
