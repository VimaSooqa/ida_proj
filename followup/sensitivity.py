from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ba
from features import load_data, grouped_splits, balanced_prefix_splits
from stability import run_knn, run_lda, run_lr, run_forest, FEATURES, inner_splits

base = Path(__file__).resolve().parent
data = load_data()
pred = pd.read_csv(base/"original_oof.csv")
X = data[FEATURES].to_numpy(float)
y = data.data_type.to_numpy(str)
g = pred.prefix.to_numpy(str)
folds = pred.fold.to_numpy()
assert np.array_equal(pred.truth,y)
def inner(outer):
    return [inner_splits(y[tr],g[tr],100+i) for i,(tr,_) in enumerate(outer)]

bad = {
    "CCl4": (data.name.str.contains("CCl4") & data.data_type.eq("steat")).to_numpy(),
    "sum": (data[FEATURES[:3]].sum(axis=1)-100).abs().gt(25).to_numpy(),
    "negative fields": data.name.isin(data.loc[data.a1<0,"name"]).to_numpy()
}
common = ~np.logical_or.reduce(list(bad.values()))
records = []
for name,mask in {"reference":np.zeros(len(y),bool),**bad}.items():
    outer = [(np.flatnonzero(~mask & (folds!=i)),np.flatnonzero(~mask & (folds==i))) for i in range(1,6)]
    if name=="reference":
        p = pred.kNN.to_numpy()
        amp = run_knn(X[:,:3],y,outer,inner(outer))[0]
        print("Amplitude BA",ba(y,amp),flush=True)
        pd.DataFrame(dict(row=pred.row,amplitudes=amp)).to_csv(base/"amplitude_oof.csv",index=False)
    else:
        p = run_knn(X,y,outer,inner(outer))[0]
    records.append([name,mask.sum(),ba(y[~mask],p[~mask]),common.sum(),ba(y[common],p[common])])
quality=pd.DataFrame(records,columns=["exclusion","removed","retained_BA","common_n","common_BA"])
print(quality,flush=True)
quality.to_csv(base/"quality.csv",index=False)
records=[]
for seed in (137,2026):
    for plan,outer in [("balanced",balanced_prefix_splits(y,g,seed)),("grouped",grouped_splits(y,g,5,seed,False)[0])]:
        nested=inner(outer)
        scores=[ba(y,func(X,y,outer,nested)[0]) for func in (run_lda,run_knn,run_lr,run_forest)]
        records.append([plan,seed if plan=="balanced" else grouped_splits(y,g,5,seed,False)[1],*scores])
        print(records[-1],flush=True)
pd.DataFrame(records,columns=["design","seed","LDA","kNN","LR","RF"]).to_csv(base/"alternative.csv",index=False)
