# Rat liver tissue classification from single-cell FLIM

[Read the report](report/main.pdf) · [Open the executed notebook](notebooks/FLIM_study.ipynb) · [Inspect the paired comparisons](results/replication/combined.csv)

The study predicts the tissue label of a cell's source image from six fluorescence measurements. It covers 9,834 cells, 104 fields and 26 filename groups. The three classes are normal tissue, steatosis and fibrosis.

On 24 new grouped partitions, fixed RBF logistic regression averaged 61.04% balanced accuracy and 41-neighbour kNN averaged 59.23%. The paired 95% interval for their difference was −1.19 to +4.48 percentage points. The largest changes occurred when the source of the normal training fields changed. Filename groups have no verified one-to-one mapping to animals.

## Run the notebook

The [study notebook](notebooks/FLIM_study.ipynb) follows all 16 figures in the PDF. It reads the included held-out predictions, checks group separation, recalculates metrics and verifies the 19-comparison Holm correction. The default run works offline once dependencies are installed. Extract the entire project or clone it before running the notebook.

Use Python 3.13 and run these commands from the repository root.

    python -m pip install -r requirements.txt
    python -m pip install jupyterlab
    python -m jupyter lab notebooks/FLIM_study.ipynb

## Reproduce the study

| Command | What it does |
|---|---|
| `python analysis/run.py` | Recalculate the replication statistics, omission analysis, result plots and LaTeX table from the included predictions. |
| `python analysis/run.py --data` | Also verify the source export and regenerate input plots and audit tables. |
| `python analysis/run.py --refit` | Refit the new experiments, then perform the data and statistical checks. This overwrites generated results. |
| `tectonic report/main.tex` | Compile the PDF from the included LaTeX source, table and figures. The first build may download TeX packages. |

Both data modes download the CSV from Zenodo only if absent, verify its MD5 and use `data/raw/liver_FLIM_data.csv`. The raw export is ignored by Git. The notebook's optional refit switch runs the third command. Leave Python assertions enabled for the integrity checks.

## Project map

| Path | Contents |
|---|---|
| [analysis](analysis/) | Classifiers, grouped validation, transfer experiments, statistical tests and plotting scripts. |
| [report](report/) | Article, editable source and all 16 figures. |
| [results/replication](results/replication/) | Predictions, split assignments, model choices, metrics and statistical comparisons for the main study. |
| [results/reference](results/reference/) | Frozen results of earlier experiments used for cross-checks and Appendices B–D. |

The full refit covers the new experiments. Earlier comparison figures and tables are archived inputs. Numerical results in the written narrative describe the distributed run. Row numbers begin at zero. In [combined.csv](results/replication/combined.csv), use `holm19` for the article's expanded test family. The `holm` column records the original within-family adjustment. Differences and bounds are proportions.

## Earlier investigations

The [original classifier](notebooks/IDA_FLIM.ipynb), [model stability study](followup/IDA_followup.ipynb) and [neighbourhood search](knn/K_selection.ipynb) remain available for the earlier protocol. Their settings and partition sets differ from the main replication. The report distinguishes these experiments.

## Data

Derived from the [Shchechkin et al. (2026) Zenodo export](https://doi.org/10.5281/zenodo.19678567) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository includes new predictions, grouped summaries and graphics. The published tissue labels are unchanged. [Original study](https://doi.org/10.3390/ijms27188162).
