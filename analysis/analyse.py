from layout import root
import numpy as np
import pandas as pd


models = ["k41", "k14", "RBF", "Linear", "Spline", "Selected"]
primary = ["k41", "RBF"]
from paired import tests, contrast, hit


def scores(frame, keys, methods):
    all_scores = []
    for model in methods:
        a = frame.assign(correct=hit(frame, model))
        r = a.groupby(keys + ["truth"]).correct.mean().unstack()
        r["BA"] = r.mean(axis=1)
        for col in ["prefix", "field"]:
            if col in a:
                flat = a.groupby(keys + ["truth", col]).correct.mean()
                r[col + "_BA"] = (
                    flat.groupby(level=keys + ["truth"]).mean().groupby(level=keys).mean()
                )
        all_scores.append(r.assign(model=model).reset_index())
    return pd.concat(all_scores, ignore_index=True)


old = pd.read_csv(root / "replay.csv.gz")
replayed = scores(old, ["split"], ["k14", "k41", "RBF"])
replayed.to_csv(root / "replay_scores.csv", index=False)
new = pd.read_csv(root / "repeat.csv.gz", dtype={"prefix": str})
choices = pd.read_csv(root / "selection.csv")
assert len(new) == 24 * 9834 and new.seed.nunique() == 24
assert new.groupby(["seed", "row"]).size().eq(1).all()
assert new.groupby(["seed", "prefix"]).fold.nunique().eq(1).all()
assert len(choices) == 120
for c in choices.itertuples():
    q = new[(new.seed == c.seed) & (new.fold == c.fold)]
    assert len(q) > 0 and q.Selected.eq(q[c.selected]).all()
    assert c.selected == max(models[:-1], key=lambda m: getattr(c, m))
table = scores(new, ["design", "seed"], models)
table["winner"] = False
eligible = table[table.model != "Selected"]
table.loc[eligible.groupby("seed").BA.idxmax(), "winner"] = True
table.to_csv(root / "by_seed.csv", index=False)
summary = table.groupby("model")[
    ["BA", "norma", "steat", "fibr", "field_BA", "prefix_BA"]
].mean()
summary["min"] = table.groupby("model").BA.min()
summary["max"] = table.groupby("model").BA.max()
summary["outer_wins"] = table.groupby("model").winner.sum()
summary["inner_selections"] = choices.selected.value_counts().reindex(
    summary.index, fill_value=0
)
summary = summary.join(table.groupby(["model", "design"]).BA.mean().unstack())
summary.to_csv(root / "results.csv")
print(summary.round(5).to_string())
for m in models[1:]:
    contrast(m + " minus k41", "BA", new.assign(delta=hit(new, m) - hit(new, "k41")))
    assert np.isclose(tests[-1][4], summary.loc[m, "BA"] - summary.loc["k41", "BA"])
for m in primary:
    compare = (
        new.assign(delta=hit(new, m))
        .groupby(["row", "prefix", "truth", "design"])
        .delta.mean()
        .unstack()
    )
    contrast(
        m + " balanced minus grouped",
        "BA",
        compare.assign(delta=compare.Balanced - compare.Grouped).reset_index(),
    )

stability = []
for m in models:
    freq = pd.crosstab(new.row, new[m])
    correct = hit(new, m).groupby(new.row).sum()
    assert freq.sum(axis=1).eq(24).all()
    stability.append(
        pd.DataFrame(
            dict(
                row=freq.index,
                model=m,
                correct=correct.to_numpy(),
                modal_count=freq.max(axis=1).to_numpy(),
                distinct=(freq > 0).sum(axis=1).to_numpy(),
            )
        )
    )
stable = pd.concat(stability, ignore_index=True)
stable.to_csv(root / "stability.csv.gz", index=False)
print(
    stable.assign(
        flip=stable.distinct > 1, allwrong=stable.correct == 0, allright=stable.correct == 24
    )
    .groupby("model")[["flip", "allwrong", "allright"]]
    .sum()
)

t = pd.read_csv(root / "time.csv.gz", dtype={"prefix": str, "held_prefix": str})
universe = new[new.seed == new.seed.min()].sort_values("row")
for col in ["prefix", "field", "week", "day", "truth"]:
    np.testing.assert_array_equal(t[col], universe[col].to_numpy()[t.row])
assert (t.stage == np.where(t.axis == "Day", t.day, t.week)).all()
assert (
    t.groupby(["axis", "row", "rule"])
    .rep.nunique()
    .unstack()
    .eq({"Full": 1, "Excluded": 1, "Matched": 10})
    .all()
    .all()
)
rows = []
for axis, block in t.groupby("axis"):
    assert block.row.nunique() == (9834 if axis == "Day" else 6882)
    for m in primary:
        p = (
            block.assign(hit=hit(block, m))
            .groupby(["row", "prefix", "truth", "stage", "rule"])
            .hit.mean()
            .unstack()
        )
        contrast(
            m + " " + axis.lower() + " excluded minus matched",
            "BA" if axis == "Day" else "Mean pathology recall",
            p.assign(delta=p.Excluded - p.Matched).reset_index(),
        )
        grouped = p.groupby(level=["truth", "stage"]).mean().reset_index()
        grouped["cells"] = p.groupby(level=["truth", "stage"]).size().values
        rows.append(grouped.assign(axis=axis, model=m))
report = pd.concat(rows, ignore_index=True)
report["change"] = report.Excluded - report.Matched
report.to_csv(root / "transfer.csv", index=False)
s = report.copy()
cols = ["Full", "Matched", "Excluded", "change"]
s[cols] = s[cols].mul(s.cells, axis=0)
s = s.groupby(["axis", "model", "truth"])[["cells", *cols]].sum()
s[cols] = s[cols].div(s.cells, axis=0)
time_summary = s.groupby(level=["axis", "model"])[cols].mean()
time_summary.to_csv(root / "time_summary.csv")
print(time_summary.round(5))
swap = pd.read_csv(root / "swap.csv.gz", dtype={"prefix": str})
design = pd.read_csv(root / "swap_design.csv")
assert (
    design.groupby(["held_prefix", "rep"])[
        ["training", "normal_fields", "normal_cells", "normal_prefixes"]
    ]
    .nunique()
    .eq(1)
    .all()
    .all()
)
assert swap.groupby(["row", "source"]).size().eq(5).all()
assert set(swap.row) == set(universe.loc[universe.day == 0, "row"])
swap_scores = scores(swap, ["source", "rep"], primary)
swap_scores.to_csv(root / "swap_scores.csv", index=False)
print(swap_scores.groupby(["model", "source"]).mean().round(5).to_string())
for m in primary:
    means = (
        swap.assign(hit=hit(swap, m))
        .groupby(["row", "prefix", "truth", "source"])
        .hit.mean()
        .unstack()
    )
    contrast(
        m + " day-0 minus later controls",
        "Day-0 BA",
        means.assign(delta=means.Day0 - means.Late).reset_index(),
    )
tests = pd.DataFrame(
    tests,
    columns=[
        "contrast",
        "metric",
        "groups",
        "cells",
        "difference",
        "low",
        "high",
        "p",
        "drop_low",
        "drop_high",
        "draws",
    ],
).sort_values("p")
assert len(tests) == 13
tests["holm"] = (tests.p * np.arange(len(tests), 0, -1)).cummax().clip(upper=1)
tests.to_csv(root / "paired.csv", index=False)
print(
    tests[["contrast", "difference", "low", "high", "p", "holm"]].round(5).to_string(index=False)
)
