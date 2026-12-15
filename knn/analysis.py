from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

base=Path(__file__).resolve().parent
df=pd.read_csv(base/"predictions.csv").sort_values(["split","row"]).reset_index(drop=True)
curves=pd.read_csv(base/"curves.csv")
choices=pd.read_csv(base/"choices.csv")
rules = ["original","dense","odd","one_se","elbow","sqrt","one"]
if df.split.nunique()!=11 or 42 not in set(df.split):
    raise ValueError("Expected the initial partition and ten repeats")
if not df[["truth",*rules]].isin(["norma","steat","fibr"]).all().all():
    raise ValueError("Unexpected tissue code")
for seed, part in df.groupby("split"):
    np.testing.assert_array_equal(part.row.to_numpy(), np.arange(9834))
    if set(part.fold)!=set(range(5)) or part.groupby("fold").truth.nunique().min()!=3:
        raise ValueError(f"Incomplete fold for {seed}")

if len(df)!=11*9834 or df.duplicated(["split","row"]).any() or df.groupby(["split","prefix"]).fold.nunique().max()!=1:
    raise ValueError("Check outer folds")
if not df.groupby("row")[["truth","prefix"]].nunique().eq(1).all().all():
    raise ValueError("Inconsistent rows")
correct=df[rules].eq(df.truth,axis=0)
recalls=correct.groupby([df.split,df.truth]).mean()
scores=recalls.groupby(level=0).mean()
scores.to_csv(base/"scores.csv")
recalls.to_csv(base/"recalls.csv")
rng=np.random.default_rng(42)
g=pd.get_dummies(df.prefix.iloc[:9834],dtype=float).to_numpy().T
labels=pd.get_dummies(df.truth.iloc[:9834],dtype=float).to_numpy()
counts=g@labels
n=len(g)
draws=rng.multinomial(n,[1/n]*n,100000)
den=draws@counts
ok=(den>0).all(axis=1)
sign=rng.choice([-1.,1.],size=(100000,n))
records=[]
with threadpool_limits(limits=1):
    for design,mask in [("primary",df.split==42),("repeat",df.split!=42)]:
        rates=correct[mask].groupby(df.row[mask]).mean()
        for rule in rules[1:]:
            delta=g@(labels*(rates[rule]-rates.original).to_numpy()[:,None])
            effects=(delta/counts.sum(axis=0)).mean(axis=1)
            diff=effects.sum()
            expected=scores.loc[scores.index.isin(df.split[mask])].mean()
            assert np.isclose(diff,expected[rule]-expected.original)
            samples=((draws[ok]@delta)/den[ok]).mean(axis=1)
            lo,hi=np.quantile(samples,[.025,.975])
            p=(1+np.sum(abs(sign@effects)>=abs(diff)-1e-12))/(1+len(sign))
            records.append([design,rule,100*diff,100*lo,100*hi,p])
tests=pd.DataFrame(records,columns=["design","rule","delta_pp","lo","hi","p"]).sort_values("p")
tests["holm"]=(tests.p*np.arange(len(tests),0,-1)).cummax().clip(upper=1)
tests=tests.sort_index()
tests.to_csv(base/"tests.csv",index=False)
print((100*pd.concat([scores.loc[42],scores.drop(42).mean(),recalls.drop(42).groupby(level=1).mean().T],axis=1)).round(3))
print(tests.round(4).to_string(index=False))
print(choices.groupby("rule").k.agg(["min","median","max"]))
print("1-SE ceiling:",choices.query("rule=='one_se'").k.eq(201).sum())
import matplotlib.pyplot as plt

fig,ax=plt.subplots(2,2,figsize=(12,7.7),layout="constrained")
colors=["#126a78","#cc5e29","#4250a3","#a23765"]
for ((scale,weight),part),color in zip(curves.groupby(["scale","weight"]),colors):
    ax[0,0].plot(part.k,100*(1-part.BA),lw=1.3,color=color,label=f"{scale} / {weight}")
    ax[0,1].plot(part.k,part.entropy_bits,color=color,lw=1.6)
ax[0,0].legend(fontsize=8,frameon=False,ncol=2)
ax[0,0].set_title("Balanced error (%)",loc="left",weight="bold")
ax[0,1].set_title("Mean vote entropy (bits)",loc="left",weight="bold")
for a in ax[0]:
    a.set_xlabel("Neighbours (k)")
    a.set_xlim(1,201)
    a.set_xticks([1,41,81,121,161,201])
best=curves.loc[curves.groupby("k").BA.idxmax()].sort_values("k")
a=ax[1,0]
a.plot(best.k,100*best.BA,color="#126a78")
a.set_xlim(0,55)
peak=best.loc[best.BA.idxmax()]
a.plot([1,peak.k],100*np.array([best.BA.iloc[0],peak.BA]),ls="--",color="#888888")
settings_table=pd.read_csv(base/"settings.csv",index_col="rule")
for key,kind in [("elbow","Elbow"),("dense","Peak")]:
    k=int(settings_table.loc[key,"k"])
    txt=f"{kind} {k}"
    v=100*best.loc[best.k==k,"BA"].item()
    a.scatter(k,v,color="#cc5e29",zorder=3)
    a.annotate(txt,(k,v),xytext=(0,10),textcoords="offset points",ha="center")
a.set_ylim(56.7,60.1)
a.set_title("Best tuning BA at each k (%)",loc="left",weight="bold")
a.set_xlabel("Neighbours (detail)")
a=ax[1,1]
v=tests[tests.design=="repeat"].iloc[::-1]
a.axvline(0,color="#858585",ls="--")
a.hlines(v.rule,v.lo,v.hi,color="#126a78",lw=2)
a.scatter(v.delta_pp,v.rule,color="#cc5e29",zorder=3)
a.set_title("Ten partitions vs original rule",loc="left",weight="bold")
a.set_xlabel("BA difference (pp), pointwise 95% intervals")
for a in ax.flat:
    a.spines[["top","right"]].set_visible(False)
    a.grid(alpha=.14)
fig.savefig(base/"knn.png",dpi=145)
