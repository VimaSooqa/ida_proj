from layout import root, figures
from itertools import combinations
import numpy as np
import pandas as pd
from paired import tests, contrast, hit
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


data = pd.read_csv(root / "source_calls.csv.gz", dtype={"prefix": str})
assert len(data) == 24 * 9834
assert data.groupby("seed").flag.sum().eq(537).all()
assert data.groupby(["seed", "prefix"]).fold.nunique().eq(1).all()
kept = data[~data.flag]
flagged = data[data.flag]
assert flagged.field.nunique() == 6 and set(flagged.truth) == {"norma"}
normal = data[data.truth == "norma"]
assert normal.field.nunique() == 31
omit = np.array(list(combinations(range(31), 6)), dtype=int)
records = []
ranks = []
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
for ax, m in zip(axes, ["k41", "RBF"]):
    removed = m + "_removed"
    matched = m + "_matched"
    for label, frame, col in [
        ("Baseline", data, m),
        ("Scoring only", kept, m),
        ("Retrained", kept, removed),
        ("All after refit", data, removed),
        ("Size control", data, matched),
        ("Flagged baseline", flagged, m),
        ("Flagged refit", flagged, removed),
    ]:
        recall = hit(frame, col).groupby(frame.truth).mean()
        records.append(
            dict(
                model=m,
                scenario=label,
                cells=frame.row.nunique(),
                **recall.to_dict(),
                BA=recall.mean() if len(recall) == 3 else np.nan,
            )
        )
    for name, frame, ref in [
        ("all", data, m),
        ("retained", kept, m),
        ("vs size control", data, matched),
    ]:
        contrast(
            m + " refit " + name, "BA", frame.assign(delta=hit(frame, removed) - hit(frame, ref))
        )
    per = hit(normal, m).groupby(normal.field).agg(["sum", "size"])
    size = per["size"].to_numpy()
    right = per["sum"].to_numpy()
    gain = (
        100
        * (
            (right.sum() - right[omit].sum(axis=1)) / (size.sum() - size[omit].sum(axis=1))
            - right.sum() / size.sum()
        )
        / 3
    )
    change = 100 * (records[-6]["BA"] - records[-7]["BA"])
    rank = int((gain > change + 1e-10).sum() + 1)
    ranks.append(
        dict(
            model=m,
            rank=rank,
            total=len(omit),
            gain=change,
            median=np.median(gain),
            q025=np.quantile(gain, 0.025),
            q975=np.quantile(gain, 0.975),
        )
    )
    ax.hist(
        gain, bins=60, color="#00776C", alpha=0.85, weights=np.full(len(gain), 100 / len(gain))
    )
    ax.axvline(change, color="#B64F1F", lw=2)
    ax.text(
        change - 0.12,
        ax.get_ylim()[1] * 0.9,
        f"Six flagged fields\n{change:+.2f} pp",
        ha="right",
        va="top",
        color="#A34518",
        weight="bold",
    )
    ax.set_xlabel("Change in BA from scoring alone (percentage points)")
    ax.set_ylabel("Share of six-field subsets (%)")
    ax.set_title(
        ("kNN 41" if m == "k41" else "Fixed RBF"), loc="left", weight="bold", color="#18344B"
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.08)
fig.savefig(figures / "omit.png", dpi=165, bbox_inches="tight")

results = pd.DataFrame(records)
results.to_csv(root / "source_summary.csv", index=False)
print(results.round(5).to_string(index=False))
pd.DataFrame(ranks).to_csv(root / "ranks.csv", index=False)
print(ranks)
old = pd.read_csv(root / "paired.csv")
new = pd.DataFrame(tests, columns=old.columns[:-1]).sort_values("p")
new["holm"] = (new.p * np.arange(len(new), 0, -1)).cummax().clip(upper=1)
alltests = pd.concat(
    [old.assign(family="Replication"), new.assign(family="Source")]
).sort_values("p")
alltests["holm19"] = (alltests.p * np.arange(len(alltests), 0, -1)).cummax().clip(upper=1)
assert len(alltests) == 19
alltests.to_csv(root / "combined.csv", index=False)
print(
    alltests[["contrast", "difference", "low", "high", "p", "holm19"]]
    .head(11)
    .round(5)
    .to_string(index=False)
)
