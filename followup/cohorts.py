import hashlib
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "data/raw/liver_FLIM_data.csv"
LABELS = ["norma", "steat", "fibr"]
SETTINGS = [
    (StandardScaler, 41, "distance"),
    (StandardScaler, 41, "distance"),
    (RobustScaler, 81, "distance"),
    (RobustScaler, 41, "distance"),
    (RobustScaler, 81, "uniform"),
]


def predict():
    if hashlib.md5(SOURCE.read_bytes()).hexdigest() != "888942b184b435425c3dc95ba054fb14":
        raise ValueError("Unexpected data version")
    data = pd.read_csv(SOURCE)
    data["prefix"] = data.name.str.extract(r"(?i)^rat(\d+)_", expand=False).fillna("unknown")
    data["token"] = data.name.str.extract(r"(?i)750nm_([^_]+)_", expand=False)
    data["ex_vivo_tag"] = data.name.str.contains("ex-?vivo", case=False)
    data["fold"] = 0
    data["prediction"] = ""
    x = data[["a1", "a2", "a3", "t2", "t3", "tm"]].to_numpy(dtype=float)
    y = data.data_type.to_numpy(dtype=str)
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    with threadpool_limits(limits=1):
        for i, ((train, test), (scale, k, vote)) in enumerate(
            zip(cv.split(x, y, data.prefix), SETTINGS, strict=True), 1
        ):
            if set(data.prefix.iloc[train]) & set(data.prefix.iloc[test]):
                raise ValueError("Overlapping prefixes")
            model = make_pipeline(scale(), KNeighborsClassifier(n_neighbors=k, weights=vote, n_jobs=1))
            data.loc[test, "prediction"] = model.fit(x[train], y[train]).predict(x[test])
            data.loc[test, "fold"] = i
    matrix = confusion_matrix(y, data.prediction, labels=LABELS)
    np.testing.assert_array_equal(matrix, [[2202, 403, 347], [328, 2300, 947], [506, 1566, 1235]])
    data["correct"] = data.prediction == data.data_type
    return data


def aggregate(data, keys):
    rows = []
    for group, part in data.groupby(keys, dropna=False):
        fields = part.groupby("name").correct.mean()
        rows.append(dict(
            **dict(zip(keys, group, strict=True)),
            fields=len(fields), prefixes=part.prefix.nunique(), folds=part.fold.nunique(),
            cells=len(part), correct=part.correct.sum(), errors=(~part.correct).sum(),
            cell_recall=part.correct.mean(), mean_field_recall=fields.mean(),
            median_field_recall=fields.median(), fields_below_10pct=(fields < .1).sum(),
            **{f"pred_{label}": (part.prediction == label).sum() for label in LABELS},
        ))
    return pd.DataFrame(rows)


def run():
    data = predict()
    fields = aggregate(data, ["data_type", "week", "day", "token", "ex_vivo_tag", "prefix", "fold", "name"])
    fields = fields.sort_values(["data_type", "errors", "name"], ascending=[True, False, True])
    for column in ["errors", "cells"]:
        grouped = fields.groupby("data_type")[column]
        fields[f"cumulative_{column}_share"] = grouped.cumsum() / grouped.transform("sum")
    fields.to_csv(OUT / "cohort_fields.csv", index=False, float_format="%.8f")
    tables = []
    for dimensions in ["day", "week", "token", "ex_vivo_tag", "week day", "token day", "token week day"]:
        table = aggregate(data, ["data_type", *dimensions.split()])
        table.insert(0, "grouping", dimensions)
        tables.append(table)
    pd.concat(tables, ignore_index=True).to_csv(OUT / "cohort_summary.csv", index=False, float_format="%.8f")
    daily = tables[0].pivot(index="data_type", columns="day", values="cell_recall")
    daily["equal_day"] = daily.mean(axis=1)
    daily["original"] = data.groupby("data_type").correct.mean()
    daily.loc["balanced_accuracy"] = daily.mean()
    daily.to_csv(OUT / "cohort_day_weights.csv", float_format="%.8f")
    print(daily.to_string())
    print(fields.groupby("data_type").nth(7)[["data_type", "cumulative_errors_share", "cumulative_cells_share"]])


if __name__ == "__main__":
    run()
