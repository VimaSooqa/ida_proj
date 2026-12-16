from layout import root, project, figures
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


out = figures
out.mkdir(exist_ok=True)
d = pd.read_csv(project / "data/raw/liver_FLIM_data.csv")
v = pd.read_csv(root / "repeat.csv.gz", low_memory=False)
meta = v[v.seed == v.seed.min()].sort_values("row")
truth = ["norma", "steat", "fibr"]
labels = ["Normal", "Steatosis", "Fibrosis"]
models = dict(
    k41="kNN, k = 41",
    k14="kNN, k = 14",
    RBF="RBF logistic",
    Linear="Linear logistic",
    Spline="Additive spline",
    Selected="Inner selection",
)
blue, red, green = "#214FA2", "#A62629", "#0A7565"
colors = [blue, green, red]
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.65,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.color": "#DFE4E8",
        "grid.linewidth": 0.45,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 8,
    }
)


def save(name):
    plt.savefig(out / f"{name}.png", dpi=250, bbox_inches="tight", pad_inches=0.05)
    plt.close()


fig, grid = plt.subplots(2, 3, figsize=(7.1, 3.8), layout="constrained")
for ax, m in zip(grid.flat, ["a1", "a2", "a3", "t2", "t3", "tm"]):
    low, high = d[m].quantile([0.005, 0.995])
    for tissue, color in zip(truth, colors):
        x = d.loc[d.data_type == tissue, m]
        ax.hist(
            x,
            bins=np.linspace(low, high, 39),
            weights=np.full(len(x), 100 / len(x)),
            histtype="step",
            color=color,
            lw=1.15,
        )
    ax.set_title("$" + m[0] + "_" + m[1] + "$  " + ("(%)" if m[0] == "a" else "(ps)"))
    if m in ("a1", "t2"):
        ax.set_ylabel("Cells per bin (%)")
fig.legend([Line2D([], [], color=c) for c in colors], labels, ncol=3, loc="outside lower center")
save("inputs")

fig, grid = plt.subplots(1, 3, figsize=(7.1, 2.4), layout="constrained", sharey=True)
folds = pd.read_csv(root / "design_metrics.csv")
for ax, metric, title in zip(
    grid, ["BA", "fibr", "norma"], ["Balanced accuracy", "Fibrosis recall", "Normal recall"]
):
    for model, co, mark in [("kNN41", blue, "o"), ("RBF03", red, "s")]:
        r = folds[folds.model == model].set_index("scheme").loc[["cell", "field", "prefix"]]
        ax.plot(range(3), r[metric] * 100, marker=mark, color=co, label=model, lw=1.25, ms=4.2)
    ax.set_xticks(range(3), ["Cell", "Field", "Prefix"])
    ax.set(title=title, xlim=(-0.2, 2.2), ylim=(35, 90))
grid[0].set_ylabel("Score (%)")
fig.legend(*grid[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
save("design")

curve = pd.read_csv(project / "knn/curves.csv").query("scale=='standard'")
fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), layout="constrained")
for ax, m, title in zip(
    axes, ["BA", "entropy_bits"], ["Development BA (%)", "Mean vote entropy (bits)"]
):
    for key, c in [("distance", blue), ("uniform", red)]:
        z = curve[curve.weight == key]
        ax.plot(z.k, z[m] * (100 if m == "BA" else 1), color=c, label=key.capitalize(), lw=1)
    for k in [14, 41]:
        ax.axvline(k, color="0.35", ls=":", lw=0.75)
    ax.set(
        title=title,
        xlabel="Number of neighbours",
        xlim=(0, 201),
        xticks=[14, 41, 80, 120, 160, 200],
    )
axes[0].legend(loc="upper right")
save("k")

fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.4), layout="constrained")
for ax, (m, title) in zip(axes.flat, models.items()):
    mat = pd.crosstab(v.truth, v[m], normalize="index").loc[truth, truth].values * 100
    ax.grid(False)
    ax.imshow(mat, vmin=0, vmax=80, cmap="Blues", aspect="auto")
    ax.set_xticks(range(3), ["N", "S", "F"])
    ax.set_yticks(range(3), ["N", "S", "F"])
    ax.set_title(title)
    for i, j in np.ndindex(3, 3):
        ax.text(
            j,
            i,
            f"{mat[i,j]:.1f}",
            ha="center",
            va="center",
            color="white" if mat[i, j] > 46 else "black",
        )
save("matrix")

for plot in ("freq", "fields"):
    fig, axes = plt.subplots(
        2, 3, figsize=(7.1, 4.3), sharex=True, sharey=True, layout="constrained"
    )
    for j, c in enumerate(truth):
        sub = v[v.truth == c]
        for i, m in enumerate(["k41", "RBF"]):
            ax = axes[i, j]
            ax.set_title(f"{labels[j]}  /  {('kNN','RBF')[i]}")
            if plot == "freq":
                cnt = (sub[m] == sub.truth).groupby(sub.row).sum()
                ax.bar(
                    np.arange(25),
                    cnt.value_counts().reindex(range(25), fill_value=0) / len(cnt) * 100,
                    color=colors[j],
                    width=0.85,
                )
                ax.set_xticks([0, 6, 12, 18, 24])
                if j == 0:
                    ax.set_ylabel("Cells (%)")
                if i == 1:
                    ax.set_xlabel("Correct calls out of 24")
                ax.text(
                    0.5,
                    0.91,
                    f"Never correct: {(cnt==0).mean():.1%}",
                    ha="center",
                    va="top",
                    transform=ax.transAxes,
                    fontsize=8,
                )
            else:
                q = (sub[m] == sub.truth).groupby(sub.field).mean().sort_values()
                days = meta.drop_duplicates("field").set_index("field").loc[q.index, "day"]
                ax.bar(
                    np.arange(len(q)),
                    q * 100,
                    color=[{0: blue, 3: green, 7: red}[z] for z in days],
                )
                if j == 0:
                    ax.set_ylabel("Field recall (%)")
                if i == 1:
                    ax.set_xlabel("Field rank")
                ax.set_xticks([0, 9, 19, 29], [1, 10, 20, 30])
    if plot == "fields":
        fig.legend(
            [Line2D([], [], color=c, lw=4) for c in colors],
            ["Day 0", "Day 3", "Day 7"],
            loc="outside lower center",
            ncol=3,
        )
    save(plot)

fig, axes = plt.subplots(
    2, 3, figsize=(7.1, 4.35), sharex=True, sharey=True, layout="constrained"
)
for i, typ in enumerate(["norma", "fibr"]):
    for j, time in enumerate(["0d", "3d", "7d"]):
        ax = axes[i, j]
        part = d[(d.day == time) & (d.data_type == typ)]
        for token, col in [(False, blue), (True, red)]:
            z = part[part.name.str.contains("steat", case=False) == token]
            ax.scatter(z.tm, z.t2, s=2, color=col, alpha=0.35, linewidths=0)
        ax.set_title(f"{('Normal','Fibrosis')[i]}  /  day {time[0]}")
        ax.set(xlim=(500, 1750), ylim=(0, 4500))
        if j == 0:
            ax.set_ylabel("$t_2$ (ps)")
        if i == 1:
            ax.set_xlabel("$t_m$ (ps)")
fig.legend(
    [Line2D([], [], marker="o", ms=4, ls="", color=c) for c in [blue, red]],
    ["Other filenames", "Filename contains steat"],
    ncol=2,
    loc="outside lower center",
)
save("cloud")

fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
s = pd.read_csv(root / "source_summary.csv")
for ax, m in zip(axes, ["k41", "RBF"]):
    z = s[s.model == m].set_index("scenario")
    z = (
        z.loc[["Baseline", "Scoring only", "Retrained", "All after refit", "Size control"], "BA"]
        * 100
    )
    ax.barh(range(5), z, color=[blue, red, red, blue, blue], height=0.62)
    ax.set_yticks(
        range(5),
        ["Baseline", "Scoring only", "Refit, score subset", "Refit, score all", "Size control"],
    )
    ax.invert_yaxis()
    ax.set(xlim=(0, 78), xlabel="Balanced accuracy (%)", title=models[m])
    for j, val in enumerate(z):
        ax.text(val + 1, j, f"{val:.2f}", va="center", fontsize=8)
save("removal")
