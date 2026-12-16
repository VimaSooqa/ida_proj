from fit import np, pd, root, base, g, y, day, field, classify, threadpool_limits

rng = np.random.default_rng(76396)
rows = []
records = []
norm = y == "norma"
assert np.bincount(field[norm], minlength=104)[np.unique(field[norm])].min() >= 50


def sources(mask):
    return {p: np.unique(field[mask & (g == p)]) for p in np.unique(g[mask])}


def sample_fields(pools, template):
    keys = list(pools)
    chosen = []
    for size in template:
        eligible = [p for p in keys if len(pools[p]) >= size]
        p = rng.choice(eligible)
        keys.remove(p)
        chosen.extend(rng.choice(pools[p], size, replace=False))
    return np.concatenate(
        [rng.choice(np.flatnonzero(field == f), 50, replace=False) for f in chosen]
    )


with threadpool_limits(limits=1):
    for p in np.unique(g[day == 0]):
        te = np.flatnonzero((day == 0) & (g == p))
        pathology = np.flatnonzero(~norm & (g != p) & (day != 0))
        pools = {
            "Late": sources(norm & (g != p) & (day != 0)),
            "Day0": sources(norm & (g != p) & (day == 0)),
        }
        template = sorted([len(z) for z in pools["Late"].values()], reverse=True)
        for rep in range(5):
            for kind, pool in pools.items():
                controls = sample_fields(pool, template)
                assert norm[controls].all() and np.all((day[controls] == 0) == (kind == "Day0"))
                assert sorted(np.unique(g[controls], return_counts=True)[1], reverse=True) == [
                    50 * i for i in template
                ]
                tr = np.r_[pathology, controls]
                pred = classify(tr, te, ["k41", "RBF"])
                rows.append(base.loc[te].join(pred).assign(source=kind, rep=rep))
                records.append(
                    dict(
                        held_prefix=p,
                        source=kind,
                        rep=rep,
                        training=len(tr),
                        testing=len(te),
                        normal_fields=sum(template),
                        normal_cells=len(controls),
                        normal_prefixes=len(template),
                        fields=",".join(map(str, np.unique(field[controls]))),
                    )
                )
        print(p, flush=True)
result = pd.concat(rows)
assert result.groupby(["source", "rep"]).size().eq((day == 0).sum()).all()
assert result.groupby(["source", "rep", "row"]).size().eq(1).all()
result.to_csv(root / "swap.csv.gz", index=False)
pd.DataFrame(records).to_csv(root / "swap_design.csv", index=False)
