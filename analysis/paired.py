import numpy as np
import pandas as pd

tests = []
rng = np.random.default_rng(76395)


def exact(v):
    def signs(seq):
        x = np.zeros(1)
        for value in seq:
            x = np.r_[x + value, x - value]
        return x

    lim = abs(v.sum()) - 1e-12
    if lim <= 0:
        return 1.0
    left, right = map(signs, np.array_split(v, 2))
    return (
        2
        * (len(right) - np.searchsorted(np.sort(right), lim - left)).sum()
        / (len(left) * len(right))
    )


def contrast(label, outcome, frame):
    tab = frame.groupby(["row", "prefix", "truth"]).delta.mean().reset_index()
    assert tab.row.is_unique
    grid = tab.groupby(["prefix", "truth"]).delta
    counts = grid.size().unstack(fill_value=0).to_numpy()
    effects = grid.sum().unstack(fill_value=0).to_numpy()
    v = (effects / counts.sum(axis=0)).mean(axis=1)
    n = len(v)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=100000)
    draws = draws[(draws @ counts > 0).all(axis=1)]
    boot = ((draws @ effects) / (draws @ counts)).mean(axis=1)
    drop = ((effects.sum(axis=0) - effects) / (counts.sum(axis=0) - counts)).mean(axis=1)
    tests.append(
        [
            label,
            outcome,
            n,
            len(tab),
            v.sum(),
            *np.quantile(boot, [0.025, 0.975]),
            exact(v),
            drop.min(),
            drop.max(),
            len(draws),
        ]
    )


def hit(frame, model):
    return (frame[model] == frame.truth).astype(float)
