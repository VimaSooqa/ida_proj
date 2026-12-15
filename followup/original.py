from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from features import grouped_splits, load_data
from stability import FEATURES, run_lda, run_lr, run_knn, run_forest, inner_splits

base = Path(__file__).resolve().parent
project = base.parent
df = load_data()
X = df[FEATURES].to_numpy(dtype=float)
y = df.data_type.to_numpy(dtype=str)
groups = df.name.str.extract(r"(?i)^rat([0-9]+)_", expand=False).fillna("unknown").to_numpy(dtype=str)
outer, seed = grouped_splits(y, groups, 5, 42)
inners = [inner_splits(y[tr], groups[tr], 100 + i) for i, (tr, _) in enumerate(outer)]
fold_id = np.zeros(len(y), dtype=int)
for i, (tr, te) in enumerate(outer, 1):
    if set(groups[tr]).intersection(groups[te]) or fold_id[te].any():
        raise ValueError("Overlapping folds or prefixes")
    fold_id[te] = i
if not fold_id.all():
    raise ValueError("Incomplete outer predictions")

results = pd.DataFrame(dict(row=np.arange(len(y)), prefix=groups, truth=y, fold=fold_id))
reference = pd.read_csv(project / "results/metrics/classification.csv", index_col=0)
for name, train_model in [("LDA", run_lda), ("kNN", run_knn), ("LR", run_lr), ("RF", run_forest)]:
    predictions, choices = train_model(X, y, outer, inners)
    results[name] = predictions
    score = balanced_accuracy_score(y, predictions)
    if abs(score-reference.loc[name, "BA"]) > 0.00000051:
        raise ValueError(name)
    print(name, score, flush=True)
results["times"] = run_knn(X[:, 3:], y, outer, inners)[0]
results.to_csv(base / "original_oof.csv", index=False)
