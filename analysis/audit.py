from layout import root, project, reference
import hashlib
import pandas as pd
import numpy as np


source = project / "data/raw/liver_FLIM_data.csv"
assert hashlib.md5(source.read_bytes()).hexdigest() == "888942b184b435425c3dc95ba054fb14"
d = pd.read_csv(source)
replay = pd.read_csv(root / "replay.csv.gz")
prior = pd.read_csv(project / "knn/fixed_oof.csv")
original = prior.merge(
    replay, on=["split", "fold", "row", "truth"], validate="1:1", suffixes=("_old", "")
)
assert len(original) == len(prior) == len(replay) == 108174
stats = []
for m in ["k14", "k41"]:
    assert original[m].eq(original[m + "_old"]).all()
    stats.append([m, len(original), 0])
previous = reference / "group_calls.csv.gz"
assert previous.is_file()
ref = pd.read_csv(previous).query("scheme=='prefix'").rename(columns={"seed": "split"})
ref = ref.merge(replay, on=["split", "row", "truth", "fold"], validate="1:1")
assert len(ref) == 98340 and ref.RBF03.eq(ref.RBF).all()
stats.append(["RBF", len(ref), 0])
pd.DataFrame(stats, columns=["model", "calls", "mismatches"]).to_csv(
    root / "audit.csv", index=False
)
swap = pd.read_csv(root / "swap.csv.gz")
token = d.name.str.contains("steat", case=False)
normal = swap.loc[swap.truth == "norma"].copy()
normal["token"] = token.to_numpy()[normal.row]
assert token[d.data_type.eq("norma") & ~d.day.eq("0d")].all()
q = normal.groupby(["source", "token"])
res = q.agg(cells=("row", "nunique"), fields=("field", "nunique"))
for m in ["k41", "RBF"]:
    res[m] = normal[m].eq(normal.truth).groupby([normal.source, normal.token]).mean()
res.to_csv(root / "provenance.csv")
print(stats, res)
time = pd.read_csv(root / "time.csv.gz", dtype={"prefix": str, "held_prefix": str})
assn = pd.read_csv(root / "training.csv", dtype={"held_prefix": str})
assert assn[assn.rule == "Excluded"].same_time.eq(0).all()
assert (
    assn[assn.rule != "Full"]
    .groupby(["axis", "stage", "held_prefix"])[["training", "norma", "fibr", "steat"]]
    .nunique()
    .eq(1)
    .all()
    .all()
)
day = time.query("axis=='Day' and rule=='Full'").sort_values("row")
week = time.query("axis=='Week' and rule=='Full'").sort_values("row")
np.testing.assert_array_equal(
    day[day.truth != "norma"][["row", "k41", "RBF"]], week[["row", "k41", "RBF"]]
)
ref = pd.read_csv(previous).query("scheme=='LOPO'").sort_values("row")
np.testing.assert_array_equal(ref[["row", "kNN41", "RBF03"]], day[["row", "k41", "RBF"]])
print("Verified alignment, transfer controls and source labels.")
