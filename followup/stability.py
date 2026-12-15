import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits


FEATURES = ["a1", "a2", "a3", "t2", "t3", "tm"]
METHODS = ["LDA", "kNN", "LR", "RF"]
EXPECTED_MD5 = "888942b184b435425c3dc95ba054fb14"
HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "data/raw/liver_FLIM_data.csv"


def run_lda(X, y, outer, inners):
    configs = [
        ("LDA SVD", "svd", None),
        ("LDA shrinkage 0.05", "lsqr", 0.05),
        ("LDA shrinkage 0.20", "lsqr", 0.20),
        ("LDA shrinkage 0.50", "lsqr", 0.50),
        ("LDA automatic shrinkage", "lsqr", "auto"),
    ]
    n_classes = np.unique(y).size
    uniform_priors = np.full(n_classes, 1 / n_classes)
    predictions = np.empty_like(y)
    choices = []

    def build(solver, shrinkage):
        return make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(
                solver=solver, shrinkage=shrinkage, priors=uniform_priors
            ),
        )

    with threadpool_limits(limits=1):
        for (train, test), inner in zip(outer, inners, strict=True):
            X_train, y_train = X[train], y[train]
            config_scores = []
            for name, solver, shrinkage in configs:
                inner_predictions = np.empty_like(y_train)
                for fit_rows, validation_rows in inner:
                    model = build(solver, shrinkage).fit(X_train[fit_rows], y_train[fit_rows])
                    inner_predictions[validation_rows] = model.predict(X_train[validation_rows])
                config_scores.append(balanced_accuracy_score(y_train, inner_predictions))

            winner = int(np.argmax(config_scores))
            name, solver, shrinkage = configs[winner]
            model = build(solver, shrinkage).fit(X_train, y_train)
            predictions[test] = model.predict(X[test])
            choices.append({"choice": name, "inner_ba": float(config_scores[winner])})

    return predictions, choices


def run_knn(X, y, outer, inners):
    classes, encoded = np.unique(y, return_inverse=True)
    class_codes = np.arange(len(classes))
    scalers = {"standard": StandardScaler, "robust": RobustScaler}
    candidate_k = (1, 3, 5, 11, 21, 41, 81)

    def neighbors(train, test, scaler_name, k):
        scale = scalers[scaler_name]()
        train_scaled = scale.fit_transform(X[train])
        tree = NearestNeighbors(n_neighbors=k, n_jobs=1).fit(train_scaled)
        distances, indices = tree.kneighbors(scale.transform(X[test]))
        return distances, encoded[train][indices]

    def vote(distances, labels, k, weighting):
        distances, labels = distances[:, :k], labels[:, :k]
        same_class = labels[..., None] == class_codes
        if weighting == "uniform":
            return same_class.sum(axis=1).argmax(axis=1)
        zero = distances == 0
        weights = np.divide(1, distances, out=np.zeros_like(distances), where=~zero)
        weights = np.where(zero.any(axis=1, keepdims=True), zero, weights)
        return (same_class * weights[..., None]).sum(axis=1).argmax(axis=1)

    predicted = np.zeros_like(encoded)
    choices = []
    with threadpool_limits(limits=1):
        for (train, test), inner in zip(outer, inners, strict=True):
            max_k = min(len(fit) for fit, _ in inner)
            candidates = [(scaler, k, weight) for scaler in scalers
                          for k in candidate_k if k <= max_k
                          for weight in ("uniform", "distance")]
            oof = {candidate: np.empty(len(train), dtype=int) for candidate in candidates}
            visits = np.zeros(len(train), dtype=int)
            for fit, validate in inner:
                np.add.at(visits, validate, 1)
                for scaler in scalers:
                    tuned = [candidate for candidate in candidates if candidate[0] == scaler]
                    distances, labels = neighbors(
                        train[fit], train[validate], scaler, max(c[1] for c in tuned)
                    )
                    for candidate in tuned:
                        _, k, weighting = candidate
                        oof[candidate][validate] = vote(distances, labels, k, weighting)
            assert (visits == 1).all()
            scores = {candidate: balanced_accuracy_score(encoded[train], guesses)
                      for candidate, guesses in oof.items()}
            best = max(candidates, key=scores.__getitem__)
            scaler, k, weighting = best
            if len(test):
                distances, labels = neighbors(train, test, scaler, k)
                predicted[test] = vote(distances, labels, k, weighting)
            choices.append({"choice": f"{scaler}, k={k}, {weighting}",
                            "inner_ba": float(scores[best])})
    return classes[predicted], choices


def run_lr(X, y, outer, inners):
    def model(C, weight):
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=C, class_weight=weight, max_iter=2000))
    predictions = np.empty_like(y)
    choices = []
    with threadpool_limits(limits=1):
        for (train, test), inner in zip(outer, inners, strict=True):
            scores = {}
            for C in (0.01, 0.1, 1, 10):
                for weight in (None, "balanced"):
                    inner_pred = np.empty_like(y[train])
                    for fit, valid in inner:
                        classifier = model(C, weight).fit(X[train[fit]], y[train[fit]])
                        inner_pred[valid] = classifier.predict(X[train[valid]])
                    scores[C, weight] = balanced_accuracy_score(y[train], inner_pred)
            best = max(scores, key=scores.get)
            predictions[test] = model(*best).fit(X[train], y[train]).predict(X[test])
            choices.append(dict(choice=f"C={best[0]}, weights={best[1]}", inner_ba=scores[best]))
    return predictions, choices


def run_forest(X, y, outer, inners):
    configs = {
        "shallow": {"max_depth": 4, "min_samples_leaf": 8, "max_features": "sqrt"},
        "medium": {"max_depth": 9, "min_samples_leaf": 4, "max_features": "sqrt"},
        "deep": {"min_samples_leaf": 2, "max_features": "sqrt"},
        "all features": {"min_samples_leaf": 4, "max_features": 1.0},
    }

    def forest(choice):
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                **configs[choice], n_estimators=50, n_jobs=3, random_state=42,
                class_weight="balanced_subsample",
            ),
        )

    predictions = np.empty_like(y)
    choices = []
    with threadpool_limits(limits=1):
        for (train, test), inner in zip(outer, inners, strict=True):
            X_train, y_train = X[train], y[train]
            inner_scores = {}
            for choice in configs:
                inner_predictions = np.empty_like(y_train)
                for fit, valid in inner:
                    model = forest(choice).fit(X_train[fit], y_train[fit])
                    inner_predictions[valid] = model.predict(X_train[valid])
                inner_scores[choice] = float(balanced_accuracy_score(y_train, inner_predictions))
            choice = max(inner_scores, key=inner_scores.get)
            choices.append({"choice": choice, "inner_ba": inner_scores[choice]})
            model = forest(choice).fit(X_train, y_train)
            predictions[test] = model.predict(X[test])

    return predictions, choices


def inner_splits(target, groups, seed):
    for candidate in range(seed, seed + 1000):
        cv = StratifiedGroupKFold(3, shuffle=True, random_state=candidate)
        partitions = list(cv.split(target, target, groups))
        if all(np.unique(target[test]).size == 3 for _, test in partitions):
            return partitions
    raise RuntimeError("No complete inner stratification found")


def outer_splits(target, groups, repeats):
    def fingerprint(partitions):
        return tuple(sorted(tuple(np.unique(groups[test])) for _, test in partitions))

    original = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    seen = {fingerprint(original.split(target, target, groups))}
    for seed in range(3100, 4100):
        cv = GroupKFold(5, shuffle=True, random_state=seed)
        partitions = list(cv.split(target, target, groups))
        identity = fingerprint(partitions)
        if identity in seen or any(np.unique(target[test]).size != 3 for _, test in partitions):
            continue
        seen.add(identity)
        yield seed, partitions
        if len(seen) == repeats + 1:
            return
    raise RuntimeError("Insufficient unique outer allocations")


def make_report(rows, group_count):
    wins = rows["winner"].str.get_dummies(sep="/").sum().reindex(METHODS, fill_value=0)
    thin_splits = rows["min_test_groups_per_class"].eq(1).sum()
    summary = [
        "| Model | First-place finishes | Mean BA | Median BA | Min–max BA |",
        "|---|---:|---:|---:|---:|",
    ]
    for model in METHODS:
        scores = rows[model]
        summary.append(
            f"| {model} | {wins[model]} | {scores.mean():.4f} | {scores.median():.4f} | "
            f"{scores.min():.4f}–{scores.max():.4f} |"
        )
    return "\n".join([
        "# Stability of the FLIM model ranking",
        "",
        f"{len(rows)} new outer group allocations test how model rankings change with the split.",
        "",
        *summary,
        "",
        f"The median first–second gap was {rows['winner_gap'].median():.4f} BA "
        f"(range {rows['winner_gap'].min():.4f}–{rows['winner_gap'].max():.4f}).",
        "",
        f"Each allocation used five outer folds from {group_count} filename groups. "
        "A shuffled GroupKFold seed was accepted only if its allocation was new and all "
        "three tissue classes appeared in every test fold. The four families used shared outer and "
        "inner folds, the submission's six FLIM predictors and its original candidate settings. "
        "Settings were retuned by pooled balanced accuracy in three grouped inner folds. "
        "Each score pools the held-out cell predictions for one allocation. "
        "A tie counts as a first-place finish for each tied model.",
        f"In {thin_splits} of {len(rows)} allocations, at least one test fold had only "
        "one filename group for a class.",
        "",
        "The allocations reuse one collection and overlap heavily. The ranges describe "
        "sensitivity to those allocations. Filename groups have unverified animal identities, "
        "and the experiment provides no independent acquisition series.",
        "",
        "Run stability.py with the submission dependencies installed. The default MD5-verified "
        "CSV is ../data/raw/liver_FLIM_data.csv relative to the script. "
        "Use --data to point to another copy of the same CSV.",
        "",
        "stability_oof.csv has one row per original cell per split. Column split is the "
        "outer allocation seed; row is the zero-based original row position. Prefix, reference "
        "label and predictions from all four models accompany those identifiers.",
        "",
    ])


def main():
    parser = argparse.ArgumentParser(description="Repeated nested group CV for the IDA FLIM comparison")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--repeats", type=int, default=10, choices=range(1, 13))
    args = parser.parse_args()
    if hashlib.md5(args.data.read_bytes()).hexdigest() != EXPECTED_MD5:
        raise ValueError(f"Unexpected MD5 for {args.data}")
    table = pd.read_csv(args.data)
    x = table[FEATURES].to_numpy(dtype=float)
    y = table["data_type"].to_numpy(dtype=str)
    groups = table["name"].str.extract(r"(?i)^rat(\d+)_", expand=False).fillna("unknown").to_numpy()
    runners = {"LDA": run_lda, "kNN": run_knn, "LR": run_lr, "RF": run_forest}
    records, out_of_fold = [], []
    with threadpool_limits(limits=1):
        for seed, outer in outer_splits(y, groups, args.repeats):
            started = time.monotonic()
            visits = np.zeros(len(y), dtype=int)
            for train, test in outer:
                if np.intersect1d(groups[train], groups[test]).size:
                    raise RuntimeError("A group appeared in training and testing")
                visits[test] += 1
            if not (visits == 1).all():
                raise RuntimeError("Outer folds failed to partition the rows")
            inners = [inner_splits(y[train], groups[train], 100 + fold)
                      for fold, (train, _) in enumerate(outer)]
            predictions = {model: run(x, y, outer, inners)[0] for model, run in runners.items()}
            scores = {model: balanced_accuracy_score(y, pred) for model, pred in predictions.items()}
            first, second = sorted(scores.values(), reverse=True)[:2]
            winner = "/".join(model for model, score in scores.items() if score == first)
            min_groups = min(len(np.unique(groups[test][y[test] == label]))
                             for _, test in outer for label in np.unique(y))
            records.append({
                "seed": seed, **scores, "winner": winner, "winner_gap": first - second,
                "min_test_groups_per_class": min_groups,
            })
            out_of_fold.append(pd.DataFrame({
                "split": seed, "row": np.arange(len(y)), "prefix": groups, "truth": y,
                **{model.lower(): pred for model, pred in predictions.items()},
            }))
            print(f"{seed} {winner} {scores} ({time.monotonic() - started:.1f} s)", flush=True)
    rows = pd.DataFrame(records)
    rows.to_csv(HERE / "stability.csv", index=False, float_format="%.8f")
    pd.concat(out_of_fold, ignore_index=True).to_csv(HERE / "stability_oof.csv", index=False)
    (HERE / "stability.md").write_text(make_report(rows, len(np.unique(groups))), encoding="utf-8")


if __name__ == "__main__":
    main()
