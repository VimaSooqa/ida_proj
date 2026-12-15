import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
K_VALUES = [14, 15, 38, 41, 43]
LABELS = ["norma", "steat", "fibr"]


def exact_swap(effect):
    def sums(values):
        parts = np.array([0.0])
        for v in values:
            parts = np.concatenate([parts + v, parts - v])
        return parts

    threshold = abs(effect.sum()) - 1e-12
    if threshold <= 0:
        return 1.0
    left, right = map(sums, np.array_split(effect, 2))
    hits = right.size - np.searchsorted(np.sort(right), threshold - left)
    return 2 * hits.sum() / (left.size * right.size)


def evaluate():
    source = HERE.parent / "data/raw/liver_FLIM_data.csv"
    if hashlib.md5(source.read_bytes()).hexdigest() != "888942b184b435425c3dc95ba054fb14":
        raise ValueError("Unexpected FLIM data")
    data = pd.read_csv(source)
    x = data[["a1", "a2", "a3", "t2", "t3", "tm"]].to_numpy(float)
    y = data.data_type.to_numpy(str)
    groups = data.name.str.extract(r"(?i)^rat(\d+)_", expand=False).fillna("unknown")
    splits = pd.read_csv(HERE / "predictions.csv", usecols=["split", "fold", "row", "prefix", "truth"])
    if splits.split.nunique() != 11 or 42 not in set(splits.split):
        raise ValueError("Missing or duplicated partitions")
    records = []
    for seed, rows in splits.groupby("split"):
        rows = rows.sort_values("row").reset_index(drop=True)
        np.testing.assert_array_equal(rows.row, data.index)
        np.testing.assert_array_equal(rows.truth, y)
        np.testing.assert_array_equal(rows.prefix, groups)
        if set(rows.fold) != set(range(5)) or rows.groupby("prefix").fold.nunique().max() != 1:
            raise ValueError(f"Invalid allocation for {seed}")
        for fold in range(5):
            test = rows.fold.to_numpy() == fold
            if set(y[test]) != set(LABELS):
                raise ValueError("A test fold lacks a class")
            scale = StandardScaler().fit(x[~test])
            train_x, test_x = scale.transform(x[~test]), scale.transform(x[test])
            for k in K_VALUES:
                model = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=1)
                rows.loc[test, f"k{k}"] = model.fit(train_x, y[~test]).predict(test_x)
        records.append(rows)
        print(f"Finished {seed}", flush=True)
    return pd.concat(records, ignore_index=True), groups, y


def analyse(predictions, groups, y):
    prefix = pd.get_dummies(groups, dtype=float).to_numpy().T
    labels = (y[:, None] == LABELS).astype(float)
    counts = prefix @ labels
    n = len(prefix)
    draws = np.random.default_rng(20261214).multinomial(n, np.full(n, 1 / n), size=100000)
    denom = draws @ counts
    valid = (denom > 0).all(axis=1)
    scores, tests = [], []
    for design, block in predictions.groupby(np.where(predictions.split == 42, "original", "repeat")):
        correct = block[[f"k{k}" for k in K_VALUES]].eq(block.truth, axis=0)
        rates = correct.groupby(block.row).mean().sort_index()
        for k in K_VALUES:
            recalls = rates[f"k{k}"].to_numpy() @ labels / labels.sum(axis=0)
            scores.append([design, k, recalls.mean(), *recalls])
            if k == 41:
                continue
            diff = (rates[f"k{k}"] - rates.k41).to_numpy()
            delta = prefix @ (labels * diff[:, None])
            effects = (delta / counts.sum(axis=0)).mean(axis=1)
            boots = ((draws[valid] @ delta) / denom[valid]).mean(axis=1)
            lo, hi = np.quantile(boots, [.025, .975])
            tests.append([design, k, effects.sum(), lo, hi, exact_swap(effects)])
    scores = pd.DataFrame(scores, columns=["design", "k", "BA", *LABELS])
    tests = pd.DataFrame(tests, columns=["design", "k", "delta", "low", "high", "p"])
    ordered = tests.p.sort_values()
    tests["holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    for entry in tests.itertuples():
        ba = scores.loc[scores.design.eq(entry.design)].set_index("k").BA
        np.testing.assert_allclose(ba.loc[entry.k] - ba.loc[41], entry.delta, atol=1e-12)
    return scores, tests


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        predictions, groups, y = evaluate()
        scores, tests = analyse(predictions, groups, y)
    predictions.to_csv(HERE / "fixed_oof.csv", index=False)
    scores.to_csv(HERE / "fixed_scores.csv", index=False)
    tests.to_csv(HERE / "fixed_tests.csv", index=False)
    print(scores.to_string(index=False))
    print(tests.to_string(index=False))
