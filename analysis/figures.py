from layout import root, figures
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


ink, teal, amber, blue = "#18344B", "#00776C", "#B64F1F", "#4362AA"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "font.size": 10,
        "text.color": ink,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": "#ABBDC6",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
    }
)


def save(name):
    plt.savefig(figures / f"{name}.png", dpi=165, bbox_inches="tight")
    plt.close()


results = pd.read_csv(root / "results.csv").set_index("model").sort_values("BA", ascending=False)
runs = pd.read_csv(root / "by_seed.csv")
names = {
    "k41": "kNN 41",
    "k14": "kNN 14",
    "RBF": "RBF",
    "Linear": "Linear",
    "Spline": "Spline",
    "Selected": "Inner choice",
}
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for j, (design, color, tag) in enumerate(
    [("Grouped", ink, "Random groups"), ("Balanced", teal, "Balanced groups")]
):
    for i, m in enumerate(results.index):
        x = runs.loc[(runs.design == design) & (runs.model == m), "BA"] * 100
        h = i + 0.15 * (2 * j - 1)
        a.scatter(x, np.full(len(x), h), s=16, color=color, alpha=0.27)
        a.scatter(x.mean(), h, color=color, s=45, label=tag if not i else None)
a.set_yticks(range(6), [names[m] for m in results.index])
a.invert_yaxis()
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
a.set(title="Twenty-four new test partitions", xlabel="Balanced accuracy (%)")
a.grid(axis="x", alpha=0.2)
mat = results[["norma", "steat", "fibr"]].values * 100
b.imshow(
    mat,
    cmap=LinearSegmentedColormap.from_list("green", ["#f2f7f8", "#8ed6c4", "#005749"]),
    vmin=25,
    vmax=80,
    aspect="auto",
)
for i, j in np.ndindex(mat.shape):
    b.text(
        j,
        i,
        f"{mat[i,j]:.1f}%",
        ha="center",
        va="center",
        weight="bold",
        color="white" if mat[i, j] > 62 else ink,
    )
b.set_yticks(range(6), [names[m] for m in results.index])
b.set_xticks(range(3), ["Normal", "Steatosis", "Fibrosis"])
b.set_title("Mean recall by source tissue")
save("models")

shift = pd.read_csv(root / "transfer.csv")
for name in ["Day", "Week"]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for j, (ax, model) in enumerate(zip(axes, ["k41", "RBF"])):
        part = shift[(shift.axis == name) & (shift.model == model)].copy()
        part["sort"] = part.truth.map({"norma": 1, "steat": 2, "fibr": 3})
        part = part.sort_values(["sort", "stage"])
        labels = []
        for i, (_, r) in enumerate(part.iterrows()):
            labels.append(
                dict(norma="Normal", steat="Steatosis", fibr="Fibrosis")[r.truth]
                + f" · {int(r.stage)}"
            )
            ax.plot([r.Matched * 100, r.Excluded * 100], [i, i], color="#a4bdc6", lw=2, zorder=1)
            for col, c, t in [
                ("Matched", teal, "Matched control"),
                ("Excluded", amber, "Time held out"),
            ]:
                ax.scatter(r[col] * 100, i, s=45, color=c, label=t if i == 0 else None, zorder=2)
            ax.text(
                103, i, f"{r.change*100:+.1f}", va="center", ha="right", color=ink, fontsize=9
            )
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set(
            xlim=(-2, 105),
            xticks=[0, 20, 40, 60, 80],
            xlabel="Recall (%)",
            title=f"{names[model]}    /    {name.lower()} held out",
        )
        ax.grid(axis="x", alpha=0.22)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=2)
    save(name.lower())

swap = pd.read_csv(root / "swap_scores.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
for ax, m in zip(axes, ["k41", "RBF"]):
    for j, (source, tag, c) in enumerate(
        [("Late", "Days 3 and 7", amber), ("Day0", "Day 0", teal)]
    ):
        mat = (
            swap[(swap.model == m) & (swap.source == source)][["norma", "steat", "fibr", "BA"]]
            * 100
        )
        bars = ax.bar(
            np.arange(4) + 0.19 * (2 * j - 1), mat.mean(), width=0.36, color=c, label=tag
        )
        ax.bar_label(bars, fmt="%.1f", padding=2)
    ax.set_xticks(range(4), ["Normal", "Steatosis", "Fibrosis", "BA"])
    ax.set(
        title=names[m] + "    /    normal training fields from",
        ylim=(0, 103),
        ylabel="Day-0 recall or BA (%)",
    )
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
save("swap")
