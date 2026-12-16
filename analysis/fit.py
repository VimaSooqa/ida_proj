from layout import root, project
import os

for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"
from hashlib import md5
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits


source = project / "data/raw/liver_FLIM_data.csv"
assert md5(source.read_bytes()).hexdigest() == "888942b184b435425c3dc95ba054fb14"
d = pd.read_csv(source)
x = d[["a1", "a2", "a3", "t2", "t3", "tm"]].to_numpy(float)
y = d.data_type.to_numpy(str)
g = d.name.str.extract(r"(?i)^rat(\d+)_", expand=False).fillna("unknown").to_numpy(str)
w = d.week.str.rstrip("w").astype(int).to_numpy()
day = d.day.str.rstrip("d").astype(int).to_numpy()
field = pd.factorize(d.name, sort=True)[0]
assert (len(d), len(set(g)), len(set(field))) == (9834, 26, 104)
assert np.isfinite(x).all() and not d.duplicated(["name", "cell_n"]).any()
assert d.groupby("name").data_type.nunique().max() == 1
base = pd.DataFrame(dict(row=d.index, truth=y, prefix=g, field=field, week=w, day=day))
families = ["k41", "k14", "RBF", "Linear", "Spline"]


def classify(train, test, models):
    assert set(g[train]).isdisjoint(g[test]) and set(y[train]) == set(y)
    train = np.sort(train)
    scale = StandardScaler().fit(x[train])
    a, b = scale.transform(x[train]), scale.transform(x[test])
    out = {}
    for m in models:
        if m.startswith("k"):
            out[m] = (
                KNeighborsClassifier(n_neighbors=int(m[1:]), weights="distance")
                .fit(a, y[train])
                .predict(b)
            )
            continue
        if m == "RBF":
            transform = Nystroem(gamma=0.3, n_components=96, random_state=42)
        elif m == "Spline":
            transform = SplineTransformer(
                n_knots=5, degree=3, knots="quantile", include_bias=False
            )
        else:
            assert m == "Linear"
            transform = None
        u, v = (
            (transform.fit_transform(a), transform.transform(b))
            if transform is not None
            else (a, b)
        )
        out[m] = (
            LogisticRegression(class_weight="balanced", C=1, max_iter=1000)
            .fit(u, y[train])
            .predict(v)
        )
    return pd.DataFrame(out, index=test)


def fingerprint(splits):
    return tuple(sorted(tuple(sorted(set(g[v]))) for _, v in splits))


def replay():
    known = pd.read_csv(project / "knn/fixed_oof.csv")
    seen = set()
    rows = []
    for seed, block in known.groupby("split"):
        block = block.sort_values("row").reset_index(drop=True)
        for col in ["row", "prefix", "truth"]:
            np.testing.assert_array_equal(block[col], base[col])
        splitter = StratifiedGroupKFold if seed == 42 else GroupKFold
        splits = list(splitter(5, shuffle=True, random_state=seed).split(x, y, g))
        seen.add(fingerprint(splits))
        for fold, (tr, te) in enumerate(splits):
            assert (block.loc[te, "fold"] == fold).all()
            got = classify(tr, te, ["k41", "k14", "RBF"])
            for m in ["k14", "k41"]:
                np.testing.assert_array_equal(got[m], block.loc[te, m])
            rows.append(got.assign(row=te, split=seed, fold=fold, truth=y[te]))
    assert len(seen) == 11
    replayed = pd.concat(rows).sort_values(["split", "row"])
    replayed.to_csv(root / "replay.csv.gz", index=False)
    print("Replayed", len(replayed), flush=True)
    return seen


def nested_splits(tr, seed):
    for i in range(seed, seed + 1000):
        cv = StratifiedGroupKFold(3, shuffle=True, random_state=i)
        splits = list(cv.split(x[tr], y[tr], g[tr]))
        if all(len(set(y[tr[v]])) == 3 and len(set(y[tr[a]])) == 3 for a, v in splits):
            return [(tr[a], tr[v]) for a, v in splits], i
    raise ValueError("No complete inner partition")


def balanced(seed):
    rng = np.random.default_rng(seed)
    target = pd.get_dummies(y, dtype=int).to_numpy()
    ideal = target.sum(axis=0) / 5
    _, index = np.unique(g, return_inverse=True)
    by_group = np.eye(index.max() + 1)[index].T @ target
    best = np.inf
    for _ in range(64):
        trial = np.array_split(rng.permutation(len(by_group)), 5)
        counts = np.array([by_group[b].sum(axis=0) for b in trial])
        objective = np.mean(((counts - ideal) / ideal) ** 2)
        if counts.min() > 0 and objective < best:
            best = objective
            groups = trial
    assert np.isfinite(best)
    return [
        (np.flatnonzero(~np.isin(index, b)), np.flatnonzero(np.isin(index, b))) for b in groups
    ]


def repeat(seen, design):
    rows = []
    logs = []
    for name, offset in [(design, 8700 if design == "Grouped" else 9700)]:
        runs = 0
        for seed in range(offset, offset + 1000):
            splits = (
                balanced(seed)
                if name == "Balanced"
                else list(GroupKFold(5, shuffle=True, random_state=seed).split(x, y, g))
            )
            key = fingerprint(splits)
            if key in seen or any(len(set(y[v])) != 3 for _, v in splits):
                continue
            seen.add(key)
            calls = []
            for i, (tr, te) in enumerate(splits):
                inner, inner_seed = nested_splits(tr, 100 * seed + i * 10)
                inner_pred = pd.concat([classify(a, b, families) for a, b in inner]).sort_index()
                np.testing.assert_array_equal(inner_pred.index, tr)
                scores = {m: balanced_accuracy_score(y[tr], inner_pred[m]) for m in families}
                chosen = max(scores, key=scores.get)
                logs.append(
                    dict(
                        design=name,
                        seed=seed,
                        fold=i,
                        inner_seed=inner_seed,
                        selected=chosen,
                        **scores,
                    )
                )
                part = classify(tr, te, families)
                part["Selected"] = part[chosen]
                calls.append(part.assign(fold=i))
            pred = pd.concat(calls).sort_index()
            np.testing.assert_array_equal(pred.index, d.index)
            rows.append(base.join(pred).assign(design=name, seed=seed))
            runs += 1
            print(name, seed, runs, flush=True)
            if runs == 12:
                break
        assert runs == 12
    return pd.concat(rows), pd.DataFrame(logs)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        from concurrent.futures import ProcessPoolExecutor

        seen = replay()
        with ProcessPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(repeat, [seen, seen], ["Grouped", "Balanced"]))
        calls = pd.concat([item[0] for item in results])
        identities = set()
        for _, frame in calls.groupby("seed"):
            identities.add(
                tuple(sorted(tuple(sorted(set(z.prefix))) for _, z in frame.groupby("fold")))
            )
        assert len(identities) == 24 and not identities.intersection(seen)
        calls.to_csv(root / "repeat.csv.gz", index=False)
        pd.concat([item[1] for item in results]).to_csv(root / "selection.csv", index=False)
