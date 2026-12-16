import matplotlib
import numpy as np
import pandas as pd

from layout import root, figures
from paired import contrast, hit, tests

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def holm(p):
    ordered = p.sort_values()
    return (ordered * np.arange(len(p), 0, -1)).cummax().clip(upper=1).reindex(p.index)


def plot(deltas, comparisons):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.25), sharey=True)
    colors = ["#00776C", "#4362AA"]
    for i, row in comparisons.iterrows():
        for j, design in enumerate(["Grouped", "Balanced"]):
            values = deltas[row.contrast].loc[design].sort_values().to_numpy() * 100
            axes[0].scatter(
                values, i + (j - 0.5) * 0.29 + np.linspace(-0.09, 0.09, len(values)),
                color=colors[j], s=21, label=design if i == 0 else None,
            )
        axes[1].plot(100 * np.array([row.low, row.high]), [i, i], lw=3, color="#18344B")
        axes[1].scatter(row.difference * 100, i, s=60, color="#B64F1F", zorder=3)
    axes[0].set_yticks(range(3), ["RBF − kNN", "Forest − kNN", "RBF − forest"])
    axes[0].set_ylim(2.5, -0.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False)
    for ax, title in zip(axes, ["A   Individual partitions", "B   Paired 95% intervals"]):
        ax.set_title(title, loc="left", color="#18344B", weight="bold", pad=10)
        ax.axvline(0, color="#738593", ls="--", lw=1, zorder=0)
        ax.set_xlabel("BA difference (percentage points)")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    lim = max(deltas.abs().max().max(), comparisons[["low", "high"]].abs().max().max())
    for ax in axes:
        ax.set_xlim(-np.ceil(100 * lim), np.ceil(100 * lim))
    fig.savefig(figures / "three_models.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    v = pd.read_csv(root / "repeat.csv.gz", dtype={"prefix": str})
    forest = pd.read_csv(root / "forest.csv.gz")
    v = v.merge(forest, on=["seed", "fold", "row"], validate="1:1")
    assert len(v) == len(forest) == 24 * 9834
    assert v.groupby("seed").row.nunique().eq(9834).all()
    assert v.groupby(["seed", "prefix"]).fold.nunique().eq(1).all()
    summary, scores, deltas = {}, {}, {}
    for model in ["k41", "RBF", "Forest"]:
        assert set(v[model]) == set(v.truth)
        correct = hit(v, model)
        recalls = correct.groupby([v.design, v.seed, v.truth]).mean().unstack()
        scores[model] = recalls.mean(axis=1)
        summary[model] = dict(BA=scores[model].mean(), **recalls.mean().to_dict())
    pd.DataFrame(summary).T.to_csv(root / "three_models.csv", index_label="model")
    old = pd.read_csv(root / "combined.csv").set_index("contrast")
    for a, b in [("RBF", "k41"), ("Forest", "k41"), ("RBF", "Forest")]:
        name = f"{a} minus {b}"
        deltas[name] = scores[a] - scores[b]
        if name in old.index:
            tests.append([name, *old.loc[name].iloc[:10]])
        else:
            contrast(name, "BA", v.assign(delta=hit(v, a) - hit(v, b)))
    pairs = pd.DataFrame(tests, columns=["contrast", *old.columns[:10]])
    np.testing.assert_allclose(pairs.difference, [d.mean() for d in deltas.values()])
    pairs["holm3"] = holm(pairs.p)
    new = pairs.set_index("contrast").p
    np.testing.assert_allclose(new.iloc[0], old.p.loc[new.index[0]])
    combined = pd.concat([old.p, new.iloc[1:]], verify_integrity=True)
    assert len(combined) == 21
    pairs["holm21"] = pairs.contrast.map(holm(combined))
    pairs.to_csv(root / "model_pairs.csv", index=False)
    plot(pd.DataFrame(deltas), pairs)
