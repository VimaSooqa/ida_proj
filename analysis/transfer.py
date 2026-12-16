from fit import np, pd, root, base, g, y, w, day, field, classify, threadpool_limits

models = ["k41", "RBF"]
calls = []
sizes = []
rng = np.random.default_rng(76394)


def evaluate(axis, stage, group, rule, rep, tr, te):
    tag = dict(axis=axis, stage=stage, held_prefix=group, rule=rule, rep=rep)
    if rule == "Excluded":
        assert stage not in (w if axis == "Week" else day)[tr]
    sizes.append(
        dict(
            **tag,
            training=len(tr),
            testing=len(te),
            fields=len(set(field[tr])),
            prefixes=len(set(g[tr])),
            same_time=np.isin((w if axis == "Week" else day)[tr], stage).sum(),
            **{cls: (y[tr] == cls).sum() for cls in np.unique(y)}
        )
    )
    pred = classify(tr, te, models)
    calls.append(base.loc[te].join(pred).assign(**tag))


def run(axis, unit, other, keep):
    strata = pd.factorize(pd.MultiIndex.from_arrays([y, other]))[0]
    for stage in sorted(set(unit[keep])):
        target = keep & (unit == stage)
        for group in np.unique(g[target]):
            te = np.flatnonzero(target & (g == group))
            available = g != group
            tr = np.flatnonzero(available & (unit != stage))
            evaluate(axis, stage, group, "Full", 0, np.flatnonzero(available), te)
            evaluate(axis, stage, group, "Excluded", 0, tr, te)
            counts = np.bincount(strata[tr], minlength=strata.max() + 1)
            cells = [np.flatnonzero(available & (strata == i)) for i in range(len(counts))]
            for rep in range(10):
                matched = np.concatenate(
                    [rng.choice(pool, n, replace=False) for pool, n in zip(cells, counts) if n]
                )
                assert len(matched) == len(set(matched)) == len(tr)
                np.testing.assert_array_equal(
                    np.bincount(strata[matched], minlength=len(counts)), counts
                )
                evaluate(axis, stage, group, "Matched", rep, matched, te)
        print(axis, stage, flush=True)


with threadpool_limits(limits=1):
    run("Week", w, day, y != "norma")
    run("Day", day, w, np.ones(len(y), bool))
data = pd.concat(calls, ignore_index=True)
assert data.groupby(["axis", "row"]).size().eq(12).all()
assert data.groupby(["axis", "rule", "rep", "row"]).size().eq(1).all()
assert len(data) == (9834 + 6882) * 12
data.to_csv(root / "time.csv.gz", index=False)
pd.DataFrame(sizes).to_csv(root / "training.csv", index=False)
