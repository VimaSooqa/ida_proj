# Rat liver tissue classification using single-cell FLIM

Start with the [complete report](report/main.pdf). The three notebooks use the same [Zenodo export](https://doi.org/10.5281/zenodo.19678567) by Shchechkin et al. (2026), CC BY 4.0. The local archive includes the data, held-out predictions, executable code and LaTeX source. Keep the directory structure intact. After a Git clone, run the first notebook to download the dataset into data/raw before refitting. The original study is available [here](https://doi.org/10.3390/ijms27188162).

## Notebooks

Use Python 3.13, a Jupyter environment and the pinned dependencies. Start each notebook with its own directory as the working directory. Run the cells in order in a fresh kernel.

1. [Original classification](notebooks/IDA_FLIM.ipynb) covers preprocessing, negative controls, nested selection and prediction on new cells.
2. [Model stability](followup/IDA_followup.ipynb) uses saved predictions to recalculate the paired comparisons and the corrected fold test. The notebook uses Monte Carlo sign swaps and exact sign counting via followup/exact.py.
3. [Neighbourhood size](knn/K_selection.ipynb) compares seven selection rules and five fixed neighbourhood sizes. Set refit to True to recompute the 55 outer fits per rule and the fixed-size comparisons. The default uses the packaged prediction tables.

## Full replay

From the extracted archive root, install the packages and run the first notebook. Then run the following scripts in order. The first script rebuilds the baseline predictions using the model functions in followup/stability.py. The other scripts contain the additional training and analysis code.

    python -m pip install -r requirements.txt
    python followup/original.py
    python followup/features.py
    python followup/cohorts.py
    python followup/fibrosis.py
    python followup/stability.py
    python followup/replication.py
    python followup/sensitivity.py
    python followup/paired.py
    python followup/exact.py
    python knn/experiment.py
    python knn/fixed.py
    python knn/analysis.py
    python report/figures.py
    python report/appendix.py

Run tectonic main.tex from report/ to rebuild the PDF. The first build may require access to the TeX bundle. The main narrative and summary tables are edited in main.tex. The two statistical appendices are generated from paired_exact.csv. Input row numbers in prediction files start at zero. Labels refer to the source tissue group.
