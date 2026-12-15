from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

base = Path(__file__).resolve().parent
raw = pd.read_csv(base / "original_oof.csv")
labels = ["norma", "steat", "fibr"]
groups, g = np.unique(raw.prefix, return_inverse=True)
n = len(groups)
rng = np.random.default_rng(20261213)
iterations = 100000
boot = rng.multinomial(n, np.full(n, 1/n), size=iterations).astype(float)
signs = rng.choice([-1., 1.], size=(iterations, n))
counts = np.column_stack([np.bincount(g, weights=raw.truth.eq(c), minlength=n) for c in labels])
den = boot @ counts
ok = (den > 0).all(axis=1)
rows = []

def compare(frame, pairs, design):
    results = []
    for split, data in frame.groupby("split"):
        data = data.sort_values("row").reset_index(drop=True)
        for key in ["truth", "row", "prefix"]:
            if not data[key].equals(raw[key]):
                raise ValueError((design, split, key))
        if not data[[v for pair in pairs for v in pair]].isin(labels).all().all():
            raise ValueError("Invalid prediction")
        results.append(np.stack([data[a].eq(data.truth).astype(int) - data[b].eq(data.truth).astype(int) for a,b in pairs]))
    avg = np.mean(results, axis=0)
    for (a,b), change in zip(pairs, avg, strict=True):
        delta = np.column_stack([np.bincount(g, weights=change * raw.truth.eq(c), minlength=n) for c in labels])
        contrib = delta / counts.sum(axis=0)
        replicate = (boot[ok] @ delta) / den[ok]
        for metric, ix in [("BA", [0,1,2]), ("fibrosis recall", [2])]:
            effects = contrib[:,ix].mean(axis=1)
            exact = effects.sum()
            null = signs @ effects
            p = (1 + (abs(null) >= abs(exact)-1e-12).sum()) / (1 + len(null))
            lo,hi = np.quantile(replicate[:,ix].mean(axis=1), [.025,.975])
            rows.append(dict(design=design, splits=len(results), metric=metric, contrast=f"{a} - {b}",
                             delta_pp=100*exact, low_pp=100*lo, high_pp=100*hi, p=p,
                             valid_draws=int(ok.sum()), **dict(zip(labels, delta.sum(axis=0), strict=True))))

with threadpool_limits(limits=1):
    compare(raw.assign(split="original"), list(combinations(["kNN","LDA","LR","RF"],2)) + [("times","kNN")], "original")
    compare(pd.read_csv(base/"features_oof.csv"), [("times","full"),("selected","full")], "features")
    repeated = pd.read_csv(base/"stability_oof.csv").merge(
        pd.read_csv(base/"replication_oof.csv"), on=["split","row"], validate="one_to_one")
    if len(repeated) != 10*len(raw) or repeated.groupby(["split","prefix"]).fold.nunique().max() != 1:
        raise ValueError("Incomplete or overlapping groups")
    pairs = list(combinations(["times","knn","lda","lr","rf"],2))
    compare(repeated, pairs, "stability")
    compare(pd.read_csv(base/"fibrosis_oof.csv"), [("w125","w100"),("w150","w100"),("w200","w100")], "weights")

out = pd.DataFrame(rows).sort_values("p")
out["holm"] = (out.p * np.arange(len(out),0,-1)).cummax().clip(upper=1)
out = out.sort_index()
out.to_csv(base/"paired.csv", index=False, float_format="%.8f")
print(out.round(4).to_string(index=False))
from scipy.stats import t
from sklearn.metrics import balanced_accuracy_score

folds = []
for (split,fold), data in repeated.groupby(["split","fold"]):
    values = {model:balanced_accuracy_score(data.truth, data[model]) for model in ["times","knn","lda","lr","rf"]}
    k = data.prefix.nunique()
    folds.append(dict(split=split,fold=fold,ratio=k/(n-k),**values))
folds = pd.DataFrame(folds)
if len(folds) != 50:
    raise ValueError("Expected 50 folds")
folds.to_csv(base/"fold_scores.csv", index=False)
checks = []
for a,b in pairs:
    differences = 100*(folds[a]-folds[b])
    se = differences.std(ddof=1)*np.sqrt(1/len(folds)+folds.ratio.mean())
    margin = t.ppf(.975,len(folds)-1)*se
    effect = differences.mean()
    checks.append(dict(contrast=f"{a} - {b}",delta_pp=effect,low_pp=effect-margin,high_pp=effect+margin,
                       p=2*t.sf(abs(effect/se),len(folds)-1)))
tests = pd.DataFrame(checks).sort_values("p")
tests["holm"] = (tests.p * np.arange(len(tests),0,-1)).cummax().clip(upper=1)
tests.to_csv(base/"fold_check.csv",index=False)
print(tests.round(4).to_string(index=False))
