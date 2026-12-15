import numpy as np
import pandas as pd
from stability import HERE, outer_splits, inner_splits, run_knn, balanced_accuracy_score
from features import load_data

data = load_data()
y = data.data_type.to_numpy(dtype=str)
g = data.name.str.extract(r"(?i)^rat(\d+)_", expand=False).fillna("unknown").to_numpy(dtype=str)
x = data[["t2","t3","tm"]].to_numpy(dtype=float)
records = []
for seed, outer in outer_splits(y, g, 10):
    inner = [inner_splits(y[tr], g[tr], 100+i) for i,(tr,_) in enumerate(outer)]
    pred, _ = run_knn(x, y, outer, inner)
    fold = np.empty(len(y), dtype=int)
    for i, (_, test) in enumerate(outer):
        fold[test] = i
    records.append(pd.DataFrame(dict(split=seed,row=np.arange(len(y)),fold=fold,times=pred)))
    print(seed, balanced_accuracy_score(y,pred), flush=True)
pd.concat(records).to_csv(HERE/"replication_oof.csv", index=False)
