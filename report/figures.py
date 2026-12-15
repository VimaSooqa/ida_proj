import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score

out=Path(__file__).resolve().parent
base=out.parent/"followup"
df=pd.read_csv(out.parent/"data/raw/liver_FLIM_data.csv")
orig=pd.read_csv(base/"original_oof.csv")
labs=["norma","steat","fibr"]
names=["Normal","Steatosis","Fibrosis"]
colors=["#216982","#d28624","#9a4461"]
cols=["a1","a2","a3","t2","t3","tm"]
assert np.array_equal(df.data_type,orig.truth)
print(df.isna().sum(),df.duplicated(cols).sum())
print(pd.crosstab(df.week,df.data_type))
summary=df.groupby("data_type")[cols].quantile([.25,.5,.75])
print(summary.round(2))
summary.to_csv(out/"distribution.csv")
plt.rcParams.update({"axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False,"font.size":10,"axes.titleweight":"bold","text.color":"#19354a","axes.labelcolor":"#19354a"})
fig,axes=plt.subplots(2,3,figsize=(10,4.7),layout="constrained")
for feat,a in zip(cols,axes.flat):
    for i,cl in enumerate(labs):
        value=df.loc[orig.truth==cl,feat].to_numpy()
        q=np.quantile(value,[.05,.25,.5,.75,.95])
        a.hlines(2-i,q[0],q[-1],lw=1.5,color=colors[i])
        a.hlines(2-i,q[1],q[-2],lw=8,color=colors[i])
        a.scatter(q[2],2-i,s=18,c="white",zorder=4)
    a.set(yticks=[2,1,0],yticklabels=names if feat in ["a1","t2"] else [],ylim=(-.6,2.6))
    a.set_title(feat+("  (%)" if feat.startswith("a") else "  (ps)"),loc="left")
    a.tick_params(axis="y",length=0)
    a.grid(axis="x",alpha=.15)
fig.savefig(out/"distributions.pdf")
fields=pd.read_csv(base/"cohort_fields.csv")
fig,axes=plt.subplots(1,3,figsize=(10,3.35),layout="constrained",sharey=True)
for a,cl,title,col in zip(axes,labs,names,colors):
    for i,day in enumerate(["0d","3d","7d"]):
        z=fields[(fields.data_type==cl)&(fields.day==day)]
        jitter=np.linspace(-.19,.19,len(z))
        a.scatter(i+jitter,z.cell_recall*100,s=23,alpha=.72,color=col)
        a.hlines(100*z.correct.sum()/z.cells.sum(),i-.28,i+.28,color="#192e3c",lw=2)
    a.set_title(title,loc="left")
    a.set(xticks=[0,1,2],xticklabels=["Day 0","Day 3","Day 7"],ylim=(-5,105))
    a.grid(axis="y",alpha=.2)
axes[0].set_ylabel("Correct calls per field (%)")
fig.savefig(out/"days.pdf")
print(confusion_matrix(orig.truth,orig.kNN,labels=labs),f1_score(orig.truth,orig.kNN,labels=labs,average=None))
rep=pd.read_csv(base/"stability_oof.csv").merge(pd.read_csv(base/"replication_oof.csv"),on=["split","row"],validate="one_to_one")
methods=["knn","lda","lr","times","rf"]
scores=rep[methods].eq(rep.truth,axis=0).groupby([rep.split,rep.truth]).mean().groupby(level=0).mean()*100
fig,a=plt.subplots(figsize=(9,3.3),layout="constrained")
for i,m in enumerate(methods):
    a.scatter(scores[m],i+np.linspace(-.19,.19,len(scores)),s=38,color="#287787",alpha=.75)
    a.vlines(scores[m].mean(),i-.28,i+.28,color="#bf541d",lw=3)
a.set(yticks=range(5),yticklabels=["kNN-6","LDA","Logistic","kNN-3","Forest"],xlabel="Pooled balanced accuracy (%)")
a.grid(axis="x",alpha=.2)
fig.savefig(out/"ranking.pdf")
print(scores.mean(),scores.idxmax(axis=1).value_counts())
for name in ["kNN","times"]:
    for mask in [df.a1.lt(0),df.name.str.contains("CCl4")&orig.truth.eq("steat"),(df.week=="6w")&(orig.truth=="fibr"),(df.week=="6w")&(orig.truth=="steat")]:
        print(name,mask.sum(),orig[name].eq(orig.truth)[mask].sum())
print(orig.groupby("fold").apply(lambda d:pd.Series({m:balanced_accuracy_score(d.truth,d[m]) for m in ["LDA","kNN","LR","RF"]})))
print(fields.groupby(["data_type","week"]).agg({"fields":"sum","cells":"sum","correct":"sum","pred_norma":"sum","pred_steat":"sum","pred_fibr":"sum"}).to_string())
print(fields.groupby(["data_type","day"]).cell_recall.mean().mean())
w=pd.read_csv(base/"fibrosis_oof.csv")
for col in ["w100","w125","w150","w200"]:
    print(col,(w[col]!=w.w100).sum(),((w[col]=="fibr") & (w.truth!="fibr")).sum())
