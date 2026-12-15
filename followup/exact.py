import numpy as np,pandas as pd
from pathlib import Path
base=Path(__file__).resolve().parent
o=pd.read_csv(base/'original_oof.csv')
s=pd.read_csv(base/'stability_oof.csv').merge(pd.read_csv(base/'replication_oof.csv'),on=['split','row'],validate='one_to_one')
frames={'original':o.assign(split=42),'stability':s,'features':pd.read_csv(base/'features_oof.csv'),'weights':pd.read_csv(base/'fibrosis_oof.csv')}
pairs=pd.read_csv(base/'paired.csv')
def exact_sign_p(effects):
    def sums(x):
        ret=np.array([0.])
        for v in x:
            ret=np.concatenate([ret+v,ret-v])
        return ret
    left,right=np.array_split(effects,2)
    a,b=sums(left),np.sort(sums(right))
    threshold=abs(np.sum(effects))-1e-12
    if threshold<=0:
        return 1.
    return 2*(len(b)-np.searchsorted(b,threshold-a,side='left')).sum()/(len(a)*len(b))
ps=[]
for idx,row in pairs.iterrows():
    a,b=row.contrast.split(' - ')
    f=frames[row.design]
    delta=(f[a].eq(f.truth).astype(int)-f[b].eq(f.truth).astype(int)).groupby(f.row).mean()
    div=o.truth.map(o.truth.value_counts())
    score=delta/div*o.truth.eq('fibr') if row.metric=='fibrosis recall' else delta/div/3
    effects=score.groupby(o.prefix).sum()
    assert abs(effects.sum()*100-row.delta_pp)<1e-7
    ps.append(exact_sign_p(effects.to_numpy()))
pairs['exact']=ps
pairs=pairs.sort_values('exact')
pairs['exact_holm']=(pairs.exact*np.arange(44,0,-1)).cummax().clip(upper=1)
pairs.to_csv(base/'paired_exact.csv',index=False)
