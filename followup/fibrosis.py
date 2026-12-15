import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
FEATURES = ["a1", "a2", "a3", "t2", "t3", "tm"]
CLASSES = np.array(["fibr", "norma", "steat"])
MULTIPLIERS = {"w100": 1.0, "w125": 1.25, "w150": 1.5, "w200": 2.0}
FOLD_MODELS = [
    (StandardScaler, 41, "distance"),
    (StandardScaler, 41, "distance"),
    (RobustScaler, 81, "distance"),
    (RobustScaler, 41, "distance"),
    (RobustScaler, 81, "uniform"),
]


def load_data():
    source = PROJECT / "data" / "raw" / "liver_FLIM_data.csv"
    if source.is_file():
        payload = source.read_bytes()
    else:
        url = "https://zenodo.org/api/records/19678567/files/liver_FLIM_data.csv/content"
        with urlopen(url, timeout=30) as response:
            payload = response.read()
    if hashlib.md5(payload).hexdigest() != "888942b184b435425c3dc95ba054fb14":
        raise ValueError(f"Unexpected Zenodo dataset checksum for {source}")
    return pd.read_csv(io.BytesIO(payload))


def original_splits(x, truth, prefix):
    for seed in range(42, 1042):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(cv.split(x, truth, prefix))
        if all(set(truth[test]) == set(CLASSES) for _, test in splits):
            return splits
    raise ValueError("No complete grouped partition found")


def predict_variants(x, truth, prefix):
    probabilities = np.empty((len(x), len(CLASSES)))
    folds = np.zeros(len(x), dtype=int)
    with threadpool_limits(limits=1):
        for fold, ((train, test), (scaler, k, weights)) in enumerate(
            zip(original_splits(x, truth, prefix), FOLD_MODELS, strict=True), start=1
        ):
            if np.intersect1d(prefix[train], prefix[test]).size or folds[test].any():
                raise ValueError(f"Unexpected overlap in fold {fold}")
            estimator = make_pipeline(
                scaler(), KNeighborsClassifier(n_neighbors=k, weights=weights, n_jobs=1)
            ).fit(x[train], truth[train])
            if not np.array_equal(estimator.classes_, CLASSES):
                raise ValueError(f"Unexpected class order in fold {fold}")
            probabilities[test] = estimator.predict_proba(x[test])
            folds[test] = fold
    if not folds.all() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Incomplete out-of-fold probabilities")
    predictions = {
        column: CLASSES[(probabilities * np.where(CLASSES == "fibr", weight, 1)).argmax(axis=1)]
        for column, weight in MULTIPLIERS.items()
    }
    return folds, predictions


def verify_baseline(oof, folds):
    reference = HERE / "original_oof.csv"
    if reference.is_file():
        original = pd.read_csv(reference, dtype={"prefix": str})
        baseline = oof[["row", "prefix", "truth", "w100"]].rename(columns={"w100": "kNN"})
        baseline["fold"] = folds
        if not baseline.equals(original[baseline.columns]):
            raise ValueError("Unweighted predictions or folds differ from original_oof.csv")
    else:
        reference_scores = pd.read_csv(PROJECT / "results" / "metrics" / "classification.csv")
        expected = reference_scores.loc[reference_scores["method"].eq("kNN"), "BA"].item()
        if abs(balanced_accuracy_score(oof["truth"], oof["w100"]) - expected) > 0.00000051:
            raise ValueError("Unweighted balanced accuracy differs from the original experiment")


def summarize(truth, predictions):
    rows = []
    for column, predicted in predictions.items():
        recall = dict(zip(CLASSES, recall_score(truth, predicted, labels=CLASSES, average=None), strict=True))
        rows.append({
            "fibrosis_multiplier": MULTIPLIERS[column],
            "balanced_accuracy": balanced_accuracy_score(truth, predicted),
            "accuracy": accuracy_score(truth, predicted),
            "fibrosis_precision": precision_score(truth, predicted, labels=["fibr"], average=None).item(),
            "fibrosis_recall": recall["fibr"],
            "normal_recall": recall["norma"],
            "steatosis_recall": recall["steat"],
            "fibrosis_correct": np.count_nonzero((truth == "fibr") & (predicted == "fibr")),
            "normal_correct": np.count_nonzero((truth == "norma") & (predicted == "norma")),
            "steatosis_correct": np.count_nonzero((truth == "steat") & (predicted == "steat")),
        })
    return pd.DataFrame(rows)


def main():
    data = load_data()
    x = data[FEATURES].to_numpy(dtype=float)
    truth = data["data_type"].to_numpy(dtype=str)
    prefix = data["name"].str.extract(r"(?i)^rat(\d+)_", expand=False).fillna("unknown").to_numpy(dtype=str)
    folds, predictions = predict_variants(x, truth, prefix)
    oof = pd.DataFrame({"split": "original", "row": np.arange(len(data)), "prefix": prefix,
                        "truth": truth, **predictions})
    verify_baseline(oof, folds)
    scores = summarize(truth, predictions)
    oof.to_csv(HERE / "fibrosis_oof.csv", index=False)
    scores.to_csv(HERE / "fibrosis.csv", index=False, float_format="%.8f")
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
