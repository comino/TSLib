"""M4Summary.evaluate scores series of unequal length (NumPy 1.24 and later)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from tslib.data_provider.m4 import M4Meta
from tslib.utils import m4_summary


def padded(rows):
    out = np.full((len(rows), max(map(len, rows))), np.nan)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out


def test_evaluate_with_the_naive_forecast_as_model(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    groups = np.repeat(M4Meta.seasonal_patterns, 2)
    train = [rng.random(50 + i) + 1 for i in range(len(groups))]
    test = [rng.random(M4Meta.horizons_map[g]) + 1 for g in groups]
    forecast = [2 * t for t in test]  # model and Naive2 alike: twice the truth

    def load(training=True, dataset_file=None):
        return SimpleNamespace(groups=groups, values=padded(train if training else test),
                               frequencies=np.array([M4Meta.frequency_map[g] for g in groups]))

    monkeypatch.setattr(m4_summary.M4Dataset, "load", staticmethod(load))
    naive = pd.DataFrame(padded(forecast))
    naive.insert(0, "id", range(len(groups)))
    naive.to_csv(tmp_path / "submission-Naive2.csv", index=False)
    for g in M4Meta.seasonal_patterns:  # written as exp_short_term_forecasting does: first column as index
        rows = pd.DataFrame([f for f, group in zip(forecast, groups) if group == g])
        rows.set_index(0).to_csv(tmp_path / f"{g}_forecast.csv")

    smape, owa, mape, _ = m4_summary.M4Summary(f"{tmp_path}/", str(tmp_path)).evaluate()
    assert set(owa.values()) == {1.0}  # as good as Naive2
    assert set(smape.values()) == {66.667} and set(mape.values()) == {100.0}  # 200 * t / 3t, 100 * t / t
