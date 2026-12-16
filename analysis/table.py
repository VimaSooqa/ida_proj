from layout import root, report
import pandas as pd


tests = pd.read_csv(root / "combined.csv").set_index("contrast")
labels = {
    "RBF minus k41": "RBF vs. 41 neighbours",
    "Linear minus k41": "Linear vs. 41 neighbours",
    "Spline minus k41": "Spline vs. 41 neighbours",
    "k14 minus k41": "14 vs. 41 neighbours",
    "Selected minus k41": "Inner choice vs. 41 neighbours",
    "k41 balanced minus grouped": "Balanced vs. random, $k$NN",
    "RBF balanced minus grouped": "Balanced vs. random, RBF",
    "k41 day excluded minus matched": "Day held out, $k$NN",
    "RBF day excluded minus matched": "Day held out, RBF",
    "k41 week excluded minus matched": "Week held out, $k$NN",
    "RBF week excluded minus matched": "Week held out, RBF",
    "k41 day-0 minus later controls": "Day 0 vs. later controls, $k$NN",
    "RBF day-0 minus later controls": "Day 0 vs. later controls, RBF",
    "k41 refit all": "Refit vs. baseline, all, $k$NN",
    "RBF refit all": "Refit vs. baseline, all, RBF",
    "k41 refit retained": "Refit vs. baseline, subset, $k$NN",
    "RBF refit retained": "Refit vs. baseline, subset, RBF",
    "k41 refit vs size control": "Refit vs. size control, $k$NN",
    "RBF refit vs size control": "Refit vs. size control, RBF",
}
assert set(labels) == set(tests.index)
with (report / "contrasts.tex").open("w", encoding="utf-8") as file:
    print(
        "\\begin{tabular}{lrrr}\\toprule\nComparison & Difference & 95\\% interval & Holm $p$\\\\\\midrule\n",
        file=file,
    )
    for i, (tag, label) in enumerate(labels.items()):
        if i in (5, 7, 13):
            print(r"\midrule", file=file)
        t = tests.loc[tag]
        print(
            "%s & $%+.2f$ & $[%+.2f,%+.2f]$ & %.4f"
            % (label, 100 * t.difference, 100 * t.low, 100 * t.high, t.holm19)
            + r"\\",
            file=file,
        )
    print("\\bottomrule\\end{tabular}", file=file)
