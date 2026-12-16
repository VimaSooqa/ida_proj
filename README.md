# Rat liver tissue classification with FLIM

[Final report (PDF)](report/report.pdf) · [LaTeX source](report/main.tex) · [Study notebook](notebooks/ida_proj.ipynb) · [Model comparison](results/metrics/model_comparison.csv)

Can fluorescence measurements from a single cell predict whether its source image shows normal liver, steatosis or fibrosis? This study uses 9,834 cells from 104 rat liver microscopy fields. Each cell inherits the tissue label of its field.

## Why the validation design matters

The same kNN procedure scored **78.47%** balanced accuracy when individual cells were split at random, **60.49%** when entire fields were held out and **58.86%** when fields sharing a filename prefix stayed together. Cells from the same field can share acquisition conditions. Splitting them across training and testing makes the prediction task easier.

The notebook compares five classifiers and a majority-class baseline using nested cross-validation. Hyperparameters are selected inside each outer training set. Balanced accuracy is the mean of the three class recalls.

## Results on held-out filename groups

The table uses the [out-of-fold predictions](results/metrics/oof_predictions.csv) from the five outer folds of the prefix split. Each of the 26 filename groups belongs to one test fold. The export does not establish whether these groups correspond to distinct animals.

| Method | Balanced accuracy | Normal recall | Steatosis recall | Fibrosis recall |
|---|---:|---:|---:|---:|
| k-nearest neighbours | **58.86%** | 74.97% | 61.76% | 39.85% |
| Logistic regression with RBF features | 58.41% | 72.70% | 58.29% | **44.24%** |
| Random forest | 58.22% | 72.46% | 64.06% | 38.13% |
| Additive spline logistic regression | 58.09% | 75.17% | 65.29% | 33.81% |
| Linear logistic regression | 56.38% | 76.49% | 74.04% | 18.60% |
| Majority-class baseline | 33.33% | 0.00% | 100.00% | 0.00% |

kNN had the highest observed balanced accuracy. Its lead over RBF logistic regression was 0.45 percentage points, with a paired 95% bootstrap interval from −3.03 to +3.57 points. All ten pairwise intervals for balanced accuracy included zero. The [paired comparisons](results/metrics/paired_model_comparison.csv) resample entire prefix groups 10,000 times with predictions held fixed. The intervals are exploratory and unadjusted for multiple comparisons.

Fibrosis was the hardest class for every trained model. Even the best fibrosis recall was below 45%. The study evaluates labels assigned to source images and cannot establish a diagnosis for an individual cell.

## Reproduce the analysis

Use Python 3.13 and run the commands below from the repository root in a fresh environment. The requirements file lists the packages imported directly by the notebook. Install JupyterLab separately if you need a notebook editor.

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyter lab notebooks/ida_proj.ipynb
```

Select the same Python environment as the kernel, restart it and run all cells in order. The first run downloads the [Zenodo export](https://doi.org/10.5281/zenodo.19678567) if the CSV is missing and checks its MD5 digest. For offline use, place the original file at `data/raw/liver_FLIM_data.csv` before starting. The raw CSV and local search caches are excluded from Git.

Running the notebook refits models, caches search results and writes the configuration and metric tables under `results/`. A fresh run can take time. The PDF and committed tables can be read without training the models.

## Guide to the notebook

| Sections | Analysis |
|---|---|
| 1–12 | Data quality, amplitudes, lifetime reconstruction, acquisition groups and sampling structure |
| 13–21 | Validation schemes, model tuning, [fold scores](results/metrics/outer_fold_metrics.csv) and [error patterns](results/metrics/error_structure.csv) |
| 22–25 | [Amplitude sensitivity](results/metrics/amplitude_comparison.csv), alternative grouping, [feature ablation](results/metrics/ablation_results.csv), PCA and UMAP |
| 26–28 | [Confidence intervals](results/metrics/bootstrap_confidence_intervals.csv), [temporal transfer](results/metrics/temporal_transfer_results.csv) and limitations |

The analysis uses the automatic FLIM export by Shchechkin et al. (2026), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The repository contains derived predictions, tables and figures. The source tissue labels are preserved.
