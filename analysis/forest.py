import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from fit import base, g, x, y
from layout import root


def predict(frame):
    frame = frame.sort_values("row").reset_index(drop=True)
    for col in base.columns:
        np.testing.assert_array_equal(frame[col], base[col])
    assert set(frame.fold) == set(range(5))
    result = frame[["seed", "fold", "row"]].copy()
    predictions = np.empty(len(y), dtype=object)
    for fold in range(5):
        test = frame.fold.to_numpy() == fold
        train = ~test
        assert set(g[train]).isdisjoint(g[test])
        assert set(y[train]) == set(y[test]) == set(y)
        forest = RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            random_state=42,
            n_jobs=3,
        )
        forest.fit(x[train], y[train])
        predictions[test] = forest.predict(x[test])
    result["Forest"] = predictions
    print(frame.design.iloc[0], frame.seed.iloc[0], flush=True)
    return result


if __name__ == "__main__":
    calls = pd.read_csv(root / "repeat.csv.gz", dtype={"prefix": str})
    groups = calls.groupby("seed", sort=False)
    assert len(groups) == 24
    results = pd.concat([predict(frame) for _, frame in groups])
    results.to_csv(root / "forest.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
