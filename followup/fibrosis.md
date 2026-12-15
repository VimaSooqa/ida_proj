# Fibrosis recall and the cost to other classes

We fixed the kNN family for this sensitivity analysis and refitted it in each of the five original outer training folds using the scaler, neighbourhood size and voting weights originally selected in that fold. On the held-out cells, we multiplied the fibrosis probability by a fixed factor before taking the class with the highest score. Normal and steatosis scores stayed unchanged. The multiplied scores serve only for the decision rule. All four factors were evaluated without choosing one for future use.

| Fibrosis multiplier | Balanced accuracy | Fibrosis recall | Normal recall | Steatosis recall | Fibrosis precision |
|---:|---:|---:|---:|---:|---:|
| 1.00 | 58.76% | 37.35% | 74.59% | 64.34% | 48.83% |
| 1.25 | 59.14% | 44.54% | 73.88% | 58.99% | 48.36% |
| 1.50 | 58.93% | 50.17% | 73.34% | 53.29% | 47.09% |
| 2.00 | 58.60% | 58.54% | 72.36% | 44.90% | 45.50% |

At 1.25, the rule recovered 238 additional fibrosis cells at the cost of 21 correct normal calls and 191 correct steatosis calls. The net increase was 26 correct predictions. At 2.00, it recovered 701 additional fibrosis cells but lost 66 correct normal calls and 695 correct steatosis calls. Most predictions newly assigned to fibrosis came from the steatosis category.

The four scores describe a trade-off on the original grouped partition. The observed 0.38 percentage-point BA gain at 1.25 remains unvalidated on other splits or an external sample. A multiplier for future use would need an explicit error-cost objective and a separate evaluation.

The script reproduces the four operating points from the pinned Zenodo CSV and original fold settings. Run `python path/to/followup/fibrosis.py` from any working directory with the original project next to `followup`. It writes [summary metrics](fibrosis.csv) and [cell-level predictions](fibrosis_oof.csv). All 9,834 predictions at 1.00 matched `original_oof.csv` exactly.
