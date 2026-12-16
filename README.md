# Rat liver tissue classification from single-cell FLIM

[Read the report](report/main.pdf) · [Open the executed notebook](notebooks/FLIM_study.ipynb) · [Inspect the three paired comparisons](results/replication/model_pairs.csv)

The study predicts the tissue label of a cell's source image from six fluorescence measurements. It covers 9,834 cells, 104 fields and 26 filename groups. The three classes are normal tissue, steatosis and fibrosis.

## Three classifiers

Each method used the same 24 grouped partitions with five folds each. The table gives mean balanced accuracy (BA) and recall by tissue.

| Classifier | BA | Normal | Steatosis | Fibrosis |
|---|---:|---:|---:|---:|
| [Distance-weighted kNN, k = 41](analysis/fit.py) | 59.23% | 75.58% | 62.06% | 40.06% |
| [Logistic regression on RBF features](analysis/fit.py) | 61.04% | 75.38% | 63.49% | 44.25% |
| [Random forest](analysis/forest.py) | 58.77% | 75.12% | 59.01% | 42.18% |

RBF logistic regression had the highest mean BA. None of the three paired differences was significant at 5% after Holm adjustment. We retain kNN with 41 neighbours as the project reference. The 14-neighbour setting is a sensitivity check. The original model selection and transfer experiments preceded the addition of the forest. Filename groups have no verified one-to-one mapping to animals.

## Run the notebook

The [study notebook](notebooks/FLIM_study.ipynb) follows all 17 figures in the PDF. It reads the included held-out predictions, checks group separation, recalculates metrics and verifies all three paired sign-swap tests. The default run works offline once dependencies are installed. Extract the entire project or clone it before running the notebook.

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
| [report](report/) | Article, editable source and all 17 figures. |
| [results/replication](results/replication/) | Predictions, split assignments, model choices, metrics and statistical comparisons for the main study. |
| [results/reference](results/reference/) | Frozen results of earlier experiments used for cross-checks and Appendices B–D. |

The full refit covers the new experiments. Earlier comparison figures and tables are archived inputs. Numerical results in the written narrative describe the distributed run. Row numbers begin at zero. In [model_pairs.csv](results/replication/model_pairs.csv), `holm3` covers the three pairs and `holm21` adds the two forest contrasts to the 19 tests in [combined.csv](results/replication/combined.csv). The RBF versus kNN contrast occurs in both sets and counts once. Differences and bounds are proportions.

## Earlier investigations

The [original classifier](notebooks/IDA_FLIM.ipynb), [model stability study](followup/IDA_followup.ipynb) and [neighbourhood search](knn/K_selection.ipynb) remain available for the earlier protocol. Their settings and partition sets differ from the main replication. The report distinguishes these experiments.

## Data

Derived from the [Shchechkin et al. (2026) Zenodo export](https://doi.org/10.5281/zenodo.19678567) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository includes new predictions, grouped summaries and graphics. The published tissue labels are unchanged. [Original study](https://doi.org/10.3390/ijms27188162).
