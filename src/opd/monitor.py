"""Drift and retraining helpers for stage 4 (PSI, per-group MAE, promotion rule)."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def psi(expected, actual, bins=10, eps=1e-4):
    """Population Stability Index of `actual` against the reference `expected`.

    Bin edges are the deciles of the reference (train) column; the outer edges
    are opened to +/-inf so later values outside the train range are counted.
    Repeated quantiles (whole-number columns) are merged, so a column may end
    up with fewer than `bins` bins. Empty bins are clipped to `eps`.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_table(reference, current, columns, bins=10):
    return {c: psi(reference[c], current[c], bins) for c in columns}


def mae_by_group(model, df, features, target, group_col):
    out = {}
    for value, part in df.groupby(group_col):
        out[value] = float(mean_absolute_error(part[target], model.predict(part[features])))
    return out


def split_by_date(df, check_fraction=0.3):
    """Sort by date (record_id breaks ties) and cut off the last `check_fraction`."""
    d = df.sort_values(["date", "record_id"], kind="mergesort").reset_index(drop=True)
    n_fit = int(round(len(d) * (1 - check_fraction)))
    return d.iloc[:n_fit].reset_index(drop=True), d.iloc[n_fit:].reset_index(drop=True)


def should_promote(mae_v1, mae_v2, min_improvement=0.15):
    """Client rule: promote v2 only if its MAE is at least 15% lower than v1's."""
    return mae_v2 <= (1 - min_improvement) * mae_v1
