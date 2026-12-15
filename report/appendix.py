import pandas as pd
from pathlib import Path
out=Path(__file__).resolve().parent
f=out.parent/"followup"
tests=pd.read_csv(f/"paired_exact.csv")
names={"kNN":"K6","knn":"K6","full":"K6","lda":"LDA","times":"K3","lr":"LR","rf":"RF","selected":"Choice","w125":"1.25","w100":"1.00","w150":"1.50","w200":"2.00"}
def label(c):
    return " $-$ ".join(names.get(v,v) for v in c.split(" - "))
def fmt(v):
    return f"{v:.4f}"
def table(data,title):
    lines=[r"\begin{table}[H]\centering\footnotesize",r"\caption{"+title+r"}",r"\begin{tabular}{llrrrrr}\toprule",r"Design & Contrast & Change & 95\% interval & MC $p$ & Exact $p$ & Holm $p$\\\midrule"]
    for i,design in enumerate(["original","features","stability","weights"]):
        if i:lines.append(r"\midrule")
        for r in data[data.design==design].sort_values("contrast").itertuples():
            lines.append(" & ".join([["Initial","Inputs","Repeat","Votes"][i],label(r.contrast),f"{r.delta_pp:+.2f}",f"[{r.low_pp:.2f}, {r.high_pp:.2f}]",fmt(r.p),fmt(r.exact),fmt(r.exact_holm)])+r"\\")
    return "\n".join(lines+[r"\bottomrule\end{tabular}\end{table}"])
a=r"""\clearpage
\appendix
\section{Complete paired comparisons}
Each row subtracts the second procedure from the first. Changes and intervals are in percentage points. MC is the simulated two-sided sign-swap test. Exact counts use the same test statistic. Holm adjusts exact probabilities over both tables together. Intervals are pointwise.
"""
a+=table(tests[tests.metric=="BA"],"Balanced accuracy. No BA contrast reached the adjusted 5\\% threshold.")
a+=r"""
\noindent Initial uses the original partition. Inputs averages the original and four alternative allocations. Repeat averages the ten later allocations. Votes changes the fibrosis multiplier on the original partition. Choice selects a feature set in each training fold. K3 uses lifetimes, K6 uses all six measurements, LR denotes logistic regression and RF denotes the forest.

\clearpage
\section{Complete fibrosis recall comparisons}
The same 22 contrasts use fibrosis recall alone. Only 13 prefixes contain that class. A score multiplier above one can only preserve or increase the number of fibrosis predictions, so its recall gain must be interpreted with the false-positive counts in Section 11.
"""
a+=table(tests[tests.metric!="BA"],"Fibrosis recall. Adjusted probabilities use the 44-test family.")
a+=r"""
\noindent To count sign swaps, split the prefix effects into two halves. Enumerate signed sums within each half, sort one list, and for each sum in the other list count combinations reaching the observed absolute difference in either tail. This counts all $2^{26}$ assignments without materializing the full matrix. Zero contributions repeat each effective sign pattern equally often.
"""
(out/"appendix.tex").write_text(a)
