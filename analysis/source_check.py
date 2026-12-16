from fit import np, pd, d, y, field, base, root, threadpool_limits, classify

calls = pd.read_csv(root / "repeat.csv.gz", dtype={"prefix": str})
flag = (y == "norma") & d.name.str.contains("steat", case=False).to_numpy()
assert flag.sum() == 537 and len(set(field[flag])) == 6
assert set(base.loc[(~flag) & (y == "norma"), "day"]) == {0}
models = ["k41", "RBF"]
out = []
with threadpool_limits(limits=1):
    for seed, block in calls.groupby("seed"):
        block = block.sort_values("row").reset_index(drop=True)
        for col in base.columns:
            np.testing.assert_array_equal(block[col], base[col])
        for i in range(5):
            train = (block.fold != i).to_numpy()
            test = np.flatnonzero(~train)
            eligible = np.unique(field[train & ~flag & (y == "norma")])
            rng = np.random.default_rng(991 * seed + i)
            removal = np.concatenate(
                [rng.permutation(np.flatnonzero(field == f)) for f in rng.permutation(eligible)]
            )
            matched = train.copy()
            matched[removal[: (train & flag).sum()]] = False
            assert matched.sum() == (train & ~flag).sum()
            assert np.array_equal(matched[y != "norma"], train[y != "norma"])
            kept = classify(np.flatnonzero(train & ~flag), test, models)
            other = classify(np.flatnonzero(matched), test, models)
            z = block.loc[
                test, ["row", "prefix", "field", "day", "truth", "seed", "fold", *models]
            ].copy()
            z["flag"] = flag[test]
            for m in models:
                z[m + "_removed"] = kept[m]
                z[m + "_matched"] = other[m]
            out.append(z)
        print(seed, flush=True)
df = pd.concat(out, ignore_index=True)
assert df.groupby(["seed", "row"]).size().eq(1).all()
assert not df.isna().any().any()
df.to_csv(root / "source_calls.csv.gz", index=False)
