import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
CLASSES = ("norma", "steat", "fibr")
FEATURE_SETS = {
    "full": ["a1", "a2", "a3", "t2", "t3", "tm"],
    "times": ["t2", "t3", "tm"],
}
SCALERS = {"standard": StandardScaler, "robust": RobustScaler}
NEIGHBORS = (1, 3, 5, 11, 21, 41, 81)
WEIGHTINGS = ("uniform", "distance")


def load_data():
    source = HERE.parent / "data" / "raw" / "liver_FLIM_data.csv"
    if source.is_file():
        payload = source.read_bytes()
    else:
        url = "https://zenodo.org/api/records/19678567/files/liver_FLIM_data.csv/content"
        with urlopen(url, timeout=30) as response:
            payload = response.read()
    if hashlib.md5(payload).hexdigest() != "888942b184b435425c3dc95ba054fb14":
        raise ValueError(f"Unexpected Zenodo dataset checksum for {source}")
    return pd.read_csv(io.BytesIO(payload))


def grouped_splits(y, groups, n_folds, first_seed, stratified=True):
    splitter = StratifiedGroupKFold if stratified else GroupKFold
    classes = set(y)
    for seed in range(first_seed, first_seed + 1000):
        cv = splitter(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(cv.split(np.zeros(len(y)), y, groups))
        if all(set(y[test]) == classes for _, test in splits):
            return splits, seed
    raise ValueError("No complete grouped partition found")


def balanced_prefix_splits(y, groups, seed):
    rng = np.random.default_rng(seed)
    prefixes = np.unique(groups)
    counts = pd.crosstab(groups, y).loc[prefixes].to_numpy()
    cuts = [6, 11, 16, 21]
    trials = np.array([rng.permutation(len(prefixes)) for _ in range(50_000)])
    ordered = counts[trials]
    cells = np.add.reduceat(ordered, [0, *cuts], axis=1)
    support = np.add.reduceat((ordered > 0).astype(int), [0, *cuts], axis=1)
    eligible = np.flatnonzero((support >= 2).all(axis=(1, 2)))
    if not len(eligible):
        raise ValueError("No eligible class-balanced partition found")
    deviations = np.sum((cells[eligible] / (counts.sum(axis=0) / 5) - 1) ** 2, axis=(1, 2))
    best = trials[eligible[deviations.argmin()]]
    splits = []
    for block in np.split(best, cuts):
        test = np.isin(groups, prefixes[block])
        splits.append((np.flatnonzero(~test), np.flatnonzero(test)))
    return splits


def validate_splits(splits, y, groups):
    test_rows = np.sort(np.concatenate([test for _, test in splits]))
    assert np.array_equal(test_rows, np.arange(len(y)))
    for train, test in splits:
        assert set(groups[train]).isdisjoint(groups[test])
        assert set(y[train]) == set(y[test]) == set(y)


def neighbor_query(x, encoded, train, test, scaler_name, k):
    scaler = SCALERS[scaler_name]()
    fit = scaler.fit_transform(x[train])
    model = NearestNeighbors(n_neighbors=k, n_jobs=1).fit(fit)
    distances, neighbors = model.kneighbors(scaler.transform(x[test]))
    return distances, encoded[train][neighbors]


def vote(distances, labels, k, weighting):
    distances, labels = distances[:, :k], labels[:, :k]
    matches = labels[..., None] == np.arange(len(CLASSES))
    if weighting == "uniform":
        return matches.sum(axis=1).argmax(axis=1)
    exact = distances == 0
    weights = np.divide(1, distances, out=np.zeros_like(distances), where=~exact)
    weights = np.where(exact.any(axis=1, keepdims=True), exact, weights)
    return (matches * weights[..., None]).sum(axis=1).argmax(axis=1)


def tune_and_predict(x, encoded, train, test, inner):
    candidates = [(scaler, k, weighting) for scaler in SCALERS
                  for k in NEIGHBORS for weighting in WEIGHTINGS]
    guesses = {candidate: np.empty(len(train), dtype=int) for candidate in candidates}
    for fit, valid in inner:
        for scaler in SCALERS:
            distances, labels = neighbor_query(
                x, encoded, train[fit], train[valid], scaler, max(NEIGHBORS)
            )
            for k in NEIGHBORS:
                for weighting in WEIGHTINGS:
                    guesses[scaler, k, weighting][valid] = vote(distances, labels, k, weighting)
    scores = {candidate: balanced_accuracy_score(encoded[train], pred)
              for candidate, pred in guesses.items()}
    best = max(candidates, key=scores.__getitem__)
    scaler, k, weighting = best
    distances, labels = neighbor_query(x, encoded, train, test, scaler, k)
    return vote(distances, labels, k, weighting), best, scores[best]


def evaluate_partition(feature_arrays, y, groups, outer):
    classes, encoded = np.unique(y, return_inverse=True)
    validate_splits(outer, y, groups)
    plans = (*FEATURE_SETS, "selected")
    predictions = {name: np.empty_like(encoded) for name in plans}
    choices = {name: [] for name in plans}
    for fold, (train, test) in enumerate(outer):
        inner, _ = grouped_splits(y[train], groups[train], 3, 100 + fold)
        validate_splits(inner, y[train], groups[train])
        fitted = {}
        for name, x in feature_arrays.items():
            pred, (scaler, k, weighting), score = tune_and_predict(x, encoded, train, test, inner)
            fitted[name] = pred, score
            predictions[name][test] = pred
            choices[name].append(f"{scaler}/k={k}/{weighting}")
        selected = max(fitted, key=lambda name: fitted[name][1])
        choices["selected"].append(selected)
        predictions["selected"][test] = fitted[selected][0]
    return {name: classes[pred] for name, pred in predictions.items()}, choices


def main():
    data = load_data()
    y = data["data_type"].to_numpy(dtype=str)
    groups = data["name"].str.extract(r"(?i)^rat(\d+)_", expand=False).fillna("unknown").to_numpy(dtype=str)
    feature_arrays = {name: data[columns].to_numpy(dtype=float)
                      for name, columns in FEATURE_SETS.items()}
    original, seed = grouped_splits(y, groups, 5, 42)
    partitions = {f"original-{seed}": original}
    for seed in (137, 2026):
        partitions[f"class-balanced-{seed}"] = balanced_prefix_splits(y, groups, seed)
    for first_seed in (137, 2026):
        outer, seed = grouped_splits(y, groups, 5, first_seed, stratified=False)
        partitions[f"groupkfold-{seed}"] = outer
    signatures = {frozenset(frozenset(groups[test]) for _, test in outer)
                  for outer in partitions.values()}
    assert len(signatures) == len(partitions)
    metrics, per_cell = [], []
    with threadpool_limits(limits=1):
        for split, outer in partitions.items():
            predictions, choices = evaluate_partition(feature_arrays, y, groups, outer)
            for name, prediction in predictions.items():
                recalls = recall_score(y, prediction, labels=CLASSES, average=None)
                metrics.append({
                    "split": split, "plan": name,
                    "balanced_accuracy": balanced_accuracy_score(y, prediction),
                    **{f"recall_{label}": recall for label, recall in zip(CLASSES, recalls, strict=True)},
                    "outer_fold_choices": " | ".join(choices[name]),
                })
            per_cell.append(pd.DataFrame({
                "split": split, "row": np.arange(len(y)), "prefix": groups,
                "truth": y, **predictions,
            }))
            print(f"Finished {split}", flush=True)
    scores = pd.DataFrame(metrics)
    scores.to_csv(HERE / "features.csv", index=False, float_format="%.8f")
    pd.concat(per_cell, ignore_index=True).to_csv(HERE / "features_oof.csv", index=False)
    print(scores.drop(columns="outer_fold_choices").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
