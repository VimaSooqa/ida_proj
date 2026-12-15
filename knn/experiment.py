from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import entr
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
import hashlib
import io
from urllib.request import urlopen
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler, StandardScaler

HERE = Path(__file__).resolve().parent
SCALERS = {"standard": StandardScaler, "robust": RobustScaler}
NEIGHBORS = (1, 3, 5, 11, 21, 41, 81)
def load_data():
    source = HERE.parent / "data/raw/liver_FLIM_data.csv"
    if source.is_file():
        payload = source.read_bytes()
    else:
        url = "https://zenodo.org/api/records/19678567/files/liver_FLIM_data.csv/content"
        with urlopen(url, timeout=30) as response:
            payload = response.read()
    if hashlib.md5(payload).hexdigest() != "888942b184b435425c3dc95ba054fb14":
        raise ValueError(f"Unexpected Zenodo dataset checksum for {source}")
    return pd.read_csv(io.BytesIO(payload))


def grouped_splits(y, groups, n_folds, first_seed, stratified=True):
    splitter = StratifiedGroupKFold if stratified else GroupKFold
    classes = set(y)
    for seed in range(first_seed, first_seed + 1000):
        cv = splitter(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(cv.split(np.zeros(len(y)), y, groups))
        if all(set(y[test]) == classes for _, test in splits):
            return splits, seed
    raise ValueError("No complete grouped partition found")


def outer_splits(target, groups, repeats):
    def fingerprint(partitions):
        return tuple(sorted(tuple(np.unique(groups[test])) for _, test in partitions))

    original = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    seen = {fingerprint(original.split(target, target, groups))}
    for seed in range(3100, 4100):
        cv = GroupKFold(5, shuffle=True, random_state=seed)
        partitions = list(cv.split(target, target, groups))
        identity = fingerprint(partitions)
        if identity in seen or any(np.unique(target[test]).size != 3 for _, test in partitions):
            continue
        seen.add(identity)
        yield seed, partitions
        if len(seen) == repeats + 1:
            return
    raise RuntimeError("Insufficient unique outer allocations")


base = Path(__file__).resolve().parent
data = load_data()
x = data[["a1","a2","a3","t2","t3","tm"]].to_numpy(float)
classes,y = np.unique(data.data_type.to_numpy(str),return_inverse=True)
g = data.name.str.extract(r"(?i)^rat(\d+)_",expand=False).fillna("unknown").to_numpy(str)
grid = pd.DataFrame([(s,k,w) for s in SCALERS for k in range(1,202) for w in ["uniform","distance"]],columns=["scale","k","weight"])

def curves(splits, diagnostic=False):
    totals, sizes, entropy, ties = [], [], [], []
    for tr,va in splits:
        assert set(g[tr]).isdisjoint(g[va])
        counts, hs, ts = [], [], []
        for scaler in SCALERS.values():
            scale = scaler().fit(x[tr])
            tree = NearestNeighbors(n_neighbors=201).fit(scale.transform(x[tr]))
            d,ix = tree.kneighbors(scale.transform(x[va]))
            z = y[tr][ix]
            zero = d == 0
            inv = np.divide(1,d,out=np.zeros_like(d),where=~zero)
            inv = np.where(zero[:,0:1],zero,inv)
            both, h, t = [], [], []
            for weights in [1,inv]:
                votes = np.array([np.cumsum((z==i)*weights,axis=1) for i in range(3)])
                best = np.maximum(votes[0],votes[1])
                pred = (votes[1]>votes[0]).astype(np.int8)
                pred[votes[2]>best] = 2
                both.append(np.stack([(pred[y[va]==i]==i).sum(axis=0) for i in range(3)],axis=1))
                if diagnostic:
                    p = votes / votes.sum(axis=0)
                    h.append(entr(p).sum(axis=(0,1))/np.log(2))
                    t.append(((votes==votes.max(axis=0)).sum(axis=0)>1).sum(axis=0))
            counts.append(np.stack(both,axis=1).reshape(-1,3))
            if diagnostic:
                hs.extend(np.stack(h,axis=1).ravel())
                ts.extend(np.stack(t,axis=1).ravel())
        totals.append(np.vstack(counts))
        sizes.append(np.bincount(y[va],minlength=3))
        entropy.append(hs)
        ties.append(ts)
    table=grid.copy()
    scores=(np.array(totals)/np.array(sizes)[:,None,:]).mean(axis=2)
    table["BA"]=(np.sum(totals,axis=0)/np.sum(sizes,axis=0)).mean(axis=1)
    table["mean"]=scores.mean(axis=0)
    table["SE"]=scores.std(axis=0,ddof=1)/np.sqrt(len(splits))
    if diagnostic:
        table["entropy_bits"]=np.sum(entropy,axis=0)/np.sum(sizes)
        table["tie_rate"]=np.sum(ties,axis=0)/np.sum(sizes)
        for i,s in enumerate(scores):
            table[f"fold{i+1}"]=s
    return table

def rules(t,n):
    def winner(mask):
        return t.loc[mask,"BA"].idxmax()
    peak=t["mean"].idxmax()
    eligible=t["mean"]>=t.loc[peak,"mean"]-t.loc[peak,"SE"]
    profile=t.groupby("k").BA.max().to_numpy()
    end=profile.argmax()
    bend=int(np.argmax(profile[:end+1]-np.linspace(profile[0],profile[end],end+1)))+1
    return dict(original=winner(t.k.isin(NEIGHBORS)),dense=t.BA.idxmax(),odd=winner(t.k%2==1),
                one_se=t.loc[eligible & (t.k==t.k[eligible].max()),"mean"].idxmax(),
                elbow=winner(t.k==bend),sqrt=winner(t.k==round(np.sqrt(n))),one=winner(t.k==1))

def study():
    original=grouped_splits(y,g,5,42)[0]
    table=curves(original,True)
    table.to_csv(base/"curves.csv",index=False)
    final=table.loc[list(rules(table,len(y)).values())].copy()
    final.index=list(rules(table,len(y)))
    final.to_csv(base/"settings.csv",index_label="rule")
    print(final.iloc[:,:8],flush=True)
    records, settings=[], []
    for seed,outer in [(42,original),*outer_splits(y,g,10)]:
        for i,(tr,va) in enumerate(outer):
            inner=grouped_splits(y[tr],g[tr],3,100+i)[0]
            t=curves([(tr[a],tr[b]) for a,b in inner])
            frame=pd.DataFrame(dict(split=seed,fold=i,row=va,prefix=g[va],truth=classes[y[va]]))
            for rule,j in rules(t,len(tr)).items():
                s,k,w=grid.loc[j]
                settings.append((seed,i,rule,s,k,w,t.loc[j,"BA"]))
                scale=SCALERS[s]().fit(x[tr])
                model=KNeighborsClassifier(n_neighbors=k,weights=w).fit(scale.transform(x[tr]),y[tr])
                frame[rule]=classes[model.predict(scale.transform(x[va]))]
            records.append(frame)
        out=pd.concat(records[-5:]).sort_values("row")
        assert np.array_equal(out.row,np.arange(len(y)))
        print(seed,balanced_accuracy_score(out.truth,out.original),flush=True)
    pd.concat(records).sort_values(["split","row"]).to_csv(base/"predictions.csv",index=False)
    pd.DataFrame(settings,columns=["split","fold","rule","scale","k","weight","inner_BA"]).to_csv(base/"choices.csv",index=False)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        study()
