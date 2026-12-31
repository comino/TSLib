"""M4Summary.evaluate scores series of unequal length (NumPy 1.24 and later)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tslib.data_provider.m4 import M4Meta
from tslib.utils import m4_summary


def padded(rows):
    out = np.full((len(rows), max(map(len, rows))), np.nan)
    for i, row in enumerate(rows):
        out[i, :len(row)] = row
    return out


@pytest.mark.parametrize('with_ids', [True, False])  # without: files written before the ids were kept, as upstream writes them
def test_evaluate_with_the_naive_forecast_as_model(tmp_path, monkeypatch, with_ids):
    rng = np.random.default_rng(0)
    groups = np.repeat(M4Meta.seasonal_patterns, 2)
    ids = np.array([f"{g[0]}{i % 2 + 1}" for i, g in enumerate(groups)])
    train = [rng.random(50 + i) + 1 for i in range(len(groups))]
    test = [rng.random(M4Meta.horizons_map[g]) + 1 for g in groups]
    forecast = [2 * t for t in test]  # model and Naive2 alike: twice the truth

    def load(training=True, dataset_file=None):
        return SimpleNamespace(ids=ids, groups=groups, values=padded(train if training else test),
                               frequencies=np.array([M4Meta.frequency_map[g] for g in groups]))

    monkeypatch.setattr(m4_summary.M4Dataset, "load", staticmethod(load))
    naive = pd.DataFrame(padded(forecast))
    naive.insert(0, "id", ids)
    naive.to_csv(tmp_path / "submission-Naive2.csv", index=False)
    for g in M4Meta.seasonal_patterns:
        rows = pd.DataFrame([f for f, group in zip(forecast, groups) if group == g])
        rows.insert(0, "id", [f"{g[0]}1", f"{g[0]}2"])
        (rows if with_ids else rows.drop(columns="id")).to_csv(tmp_path / f"{g}_forecast.csv", index=False)

    smape, owa, mape, _ = m4_summary.M4Summary(f"{tmp_path}/", str(tmp_path)).evaluate()
    assert set(owa.values()) == {1.0}  # as good as Naive2
    assert set(smape.values()) == {66.667} and set(mape.values()) == {100.0}  # 200 * t / 3t, 100 * t / t


@pytest.fixture
def m4(tmp_path):
    """The files of M4 with two series per pattern, the second id first; a forecast of twice the truth from the model and
    from Naive2, both in the order of the ids. Returns (folder, rewrite), which changes the rows of one of the files."""
    groups = np.repeat(M4Meta.seasonal_patterns, 2)
    ids = np.array([f"{group[0]}{2 - i % 2}" for i, group in enumerate(groups)])  # Y2, Y1, Q2, Q1, ...
    test = [np.full(M4Meta.horizons_map[group], 1.0 + 9 * (i % 2)) for i, group in enumerate(groups)]
    train = [np.random.default_rng(i).random(60) * (1 + 9 * (i % 2)) for i in range(len(groups))]
    pd.DataFrame({"M4id": ids, "SP": groups, "Frequency": [M4Meta.frequency_map[g] for g in groups],
                  "Horizon": [M4Meta.horizons_map[g] for g in groups]}).to_csv(tmp_path / "M4-info.csv")
    for name, rows in (("training.npz", train), ("test.npz", test)):
        with open(tmp_path / name, "wb") as file:
            np.save(file, padded(rows))
    naive = pd.DataFrame(padded([2 * row for row in test]), columns=[f"F{i + 1}" for i in range(48)])
    naive.insert(0, "id", ids)
    naive.iloc[[i ^ 1 for i in range(len(ids))]].to_csv(tmp_path / "submission-Naive2.csv", index=False)  # Y1, Y2, Q1, Q2, ...
    for group in M4Meta.seasonal_patterns:
        rows = naive[groups == group].sort_values("id").dropna(axis=1)
        rows.to_csv(tmp_path / f"{group}_forecast.csv", index=False)

    def rewrite(name, change):
        change(pd.read_csv(tmp_path / name)).to_csv(tmp_path / name, index=False)
    return tmp_path, rewrite


def scores(folder):
    smape, owa, mape, _ = m4_summary.M4Summary(f"{folder}/", str(folder)).evaluate()
    return set(smape.values()), set(owa.values()), set(mape.values())


def test_forecasts_and_naive2_are_scored_against_the_series_of_their_ids(m4):
    # twice the truth: 200 * t / 3t and 100 * t / t; the model forecasts what Naive2 does, so its OWA is 1
    assert scores(m4[0]) == ({66.667}, {1.0}, {100.0})


def test_owa_averages_the_smape_and_the_mase_of_the_model_over_those_of_naive2(m4):
    folder, rewrite = m4
    for group in M4Meta.seasonal_patterns:  # three times the truth: twice Naive2's absolute error, sMAPE 200 * 2t / 4t = 100
        rewrite(f"{group}_forecast.csv", lambda rows: rows.set_index("id").mul(1.5).reset_index())
    assert scores(folder) == ({100.0}, {1.75}, {200.0})  # OWA = (100 / 66.667 + 2) / 2


@pytest.mark.parametrize("name", ["submission-Naive2.csv", "Weekly_forecast.csv"])
def test_a_file_in_the_order_of_the_data_is_scored_the_same(m4, name):
    folder, rewrite = m4
    rewrite(name, lambda rows: rows.iloc[[i ^ 1 for i in range(len(rows))]])
    assert scores(folder) == ({66.667}, {1.0}, {100.0})


@pytest.mark.parametrize("name", ["submission-Naive2.csv", "Weekly_forecast.csv"])
@pytest.mark.parametrize("change", [lambda rows: rows[rows.id != "W2"], lambda rows: pd.concat([rows, rows[rows.id == "W2"]]),
                                    lambda rows: rows.replace({"id": {"W1": "W2"}})], ids=["missing", "twice", "one for another"])
def test_a_file_that_lacks_a_series_or_has_one_twice_is_refused(m4, name, change):
    folder, rewrite = m4
    rewrite(name, change)
    with pytest.raises(ValueError, match=f"{name}.*id"):
        scores(folder)


def test_data_with_one_id_twice_is_refused(m4):
    folder, rewrite = m4
    rewrite("M4-info.csv", lambda rows: rows.replace({"M4id": {"W2": "W1"}}))
    with pytest.raises(ValueError, match="id"):
        scores(folder)


def test_a_forecast_or_a_row_number_is_not_taken_for_a_number_that_is_an_id(m4):
    folder, rewrite = m4
    ids = pd.read_csv(folder / "M4-info.csv").M4id
    numbers = {name: 11 - i for i, name in enumerate(ids)}  # the ids are 11, 10, ..., 0; twice the truth is 2 or 20
    rewrite("M4-info.csv", lambda rows: rows.replace({"M4id": numbers}))
    for group in M4Meta.seasonal_patterns:
        rewrite(f"{group}_forecast.csv", lambda rows: rows.iloc[::-1].drop(columns="id"))
    rewrite("submission-Naive2.csv", lambda rows: rows.set_index("id").loc[ids].reset_index(drop=True).reset_index())
    assert scores(folder) == ({66.667}, {1.0}, {100.0})


def test_files_without_ids_are_read_in_the_order_of_the_data(m4):
    folder, rewrite = m4
    for group in M4Meta.seasonal_patterns:
        rewrite(f"{group}_forecast.csv", lambda rows: rows.iloc[::-1].drop(columns="id"))
    rewrite("submission-Naive2.csv", lambda rows: rows.set_index("id").loc[pd.read_csv(folder / "M4-info.csv").M4id]
            .reset_index(drop=True).reset_index())  # row numbers in the place of the ids
    assert scores(folder) == ({66.667}, {1.0}, {100.0})


@pytest.mark.parametrize("header", ["series", "M4id", ""])
@pytest.mark.parametrize("files", [["submission-Naive2.csv"], [f"{group}_forecast.csv" for group in M4Meta.seasonal_patterns]],
                         ids=["Naive2", "forecasts"])
def test_ids_are_known_by_what_they_are_not_by_their_header(m4, files, header):  # Y1, Y2, ... where the data has Y2, Y1, ...
    folder, rewrite = m4
    for name in files:
        rewrite(name, lambda rows: rows.rename(columns={"id": header}))
    assert scores(folder) == ({66.667}, {1.0}, {100.0})


@pytest.mark.parametrize("name", ["submission-Naive2.csv", "Weekly_forecast.csv"])
@pytest.mark.parametrize("header", ["series", "id"])
def test_a_file_whose_ids_lack_a_series_is_refused_whatever_their_header(m4, name, header):
    folder, rewrite = m4
    rewrite(name, lambda rows: rows[rows.id != "W2"].rename(columns={"id": header}))
    with pytest.raises(ValueError, match=f"{name}.*id"):
        scores(folder)


@pytest.mark.parametrize("name", ["submission-Naive2.csv", "Weekly_forecast.csv"])
@pytest.mark.parametrize("header", ["series", "id"])
def test_a_file_with_the_ids_of_other_data_is_refused(m4, name, header):  # as many rows, but none of these series
    folder, rewrite = m4
    rewrite(name, lambda rows: rows.assign(id="other " + rows.id).rename(columns={"id": header}))
    with pytest.raises(ValueError, match=f"{name}.*id"):
        scores(folder)


@pytest.mark.parametrize("name, unnamed", [("submission-Naive2.csv", lambda rows: rows.drop(columns="id").reset_index()),
                                           ("Weekly_forecast.csv", lambda rows: rows.drop(columns="id"))])
@pytest.mark.parametrize("change", [lambda rows: rows.iloc[:-1], lambda rows: pd.concat([rows, rows.iloc[-1:]])], ids=["fewer", "more"])
def test_a_file_without_ids_needs_a_row_per_series(m4, name, unnamed, change):  # one row would be compared with every series
    folder, rewrite = m4
    rewrite(name, lambda rows: change(unnamed(rows)))
    with pytest.raises(ValueError, match=f"{name}.*rows"):
        scores(folder)
