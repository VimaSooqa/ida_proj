# Rat liver tissue classification using single-cell FLIM

The [notebook](notebooks/IDA_FLIM.ipynb) compares LDA, kNN, logistic regression and random forest on 9,834 cells from 104 images. kNN achieved 58.76% balanced accuracy under grouped five-fold cross-validation. Groups follow numeric filename prefixes, which may recur across cohorts.

[Report](report/main.pdf) · [LaTeX source](report/main.tex) · [Model scores](results/metrics/classification.csv)

## Run

Use Python 3.13 and a Jupyter environment. From the repository root, install the dependencies in the notebook kernel's environment.

    python -m pip install -r requirements.txt

Run the notebook from top to bottom. It downloads the [original CSV](https://zenodo.org/records/19678567) to `data/raw/` and checks its MD5 digest. For offline use, place `liver_FLIM_data.csv` in that directory before running the notebook.

The last two sections fit the classifier, demonstrate prediction on a synthetic cell and save the figure used in the report. To rebuild the PDF, run `tectonic main.tex` from `report/`.

Data by Shchechkin et al. (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Related study](https://doi.org/10.3390/ijms27188162).
