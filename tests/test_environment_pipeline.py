"""Climate features and the suitability pipeline, offline: synthetic weather and records, no network."""
import gzip
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from mosquitovision.environmental import climate, filters  # noqa: E402
from mosquitovision.prediction import pipeline, suitability as S  # noqa: E402
from mosquitovision.utils.config import load_config  # noqa: E402


def power_text(days: pd.DatetimeIndex, values: pd.DataFrame) -> str:
    table = values.copy()
    table.insert(0, "DOY", days.dayofyear)
    table.insert(0, "YEAR", days.year)
    return "-BEGIN HEADER-\nsynthetic\n-END HEADER-\n" + table.to_csv(index=False)


def test_parse_power_marks_fill_values_as_missing():
    days = pd.date_range("2020-12-31", periods=2)
    frame = climate.parse_power_csv(power_text(days, pd.DataFrame({"T2M": [3.5, -999.0]})))
    assert list(frame.index) == list(days)
    assert frame.T2M.iloc[0] == pytest.approx(3.5) and np.isnan(frame.T2M.iloc[1])


def test_windows_use_only_earlier_days():
    days = pd.date_range("2020-01-01", periods=60)
    daily = pd.DataFrame({"T2M": np.arange(60, dtype="float32"), "PRECTOTCORR": np.ones(60, "float32"),
                          "RH2M": np.full(60, 50, "float32")}, index=days)
    table = climate.window_table(daily, windows=(7, 30))
    d = days[40]
    assert table.loc[d, "T2M_mean7"] == pytest.approx(np.arange(33, 40).mean())       # days 33..39, not day 40
    assert table.loc[d, "PRECTOTCORR_sum30"] == pytest.approx(30)
    assert np.isnan(table.loc[days[3], "T2M_mean7"])                                  # not enough history yet
    changed = daily.copy()
    changed.loc[d:, "T2M"] = 1000                                                     # the future changes ...
    assert climate.window_table(changed, windows=(7, 30)).loc[d].equals(table.loc[d])  # ... the features do not


def test_record_dates_and_units_count_each_cell_month_once():
    records = pd.DataFrame({
        "year": pd.array([2020, 2020, 2020, 2020], dtype="Int64"),
        "month": pd.array([6, 6, 6, None], dtype="Int64"),
        "eventDate": ["2020-06-20T10:00", "2020-06-03", "2020-06-01/2020-06-30", "2020"],
        "genus": ["Aedes", "Culex", "Aedes", "Aedes"],
        "decimalLatitude": [34.1, 34.2, 34.3, 34.1], "decimalLongitude": [-6.8, -6.7, -6.6, -6.8]})
    dated = S.record_dates(records)
    assert list(dated.date.dt.day) == [20, 3, 15] and list(dated.day_known) == [True, True, False]
    units = S.build_units(records, 0.5, 2000, 2025)
    assert len(units) == 1
    row = units.iloc[0]
    assert (row.has_Aedes, row.has_Culex, row.has_Anopheles, row.n_records) == (1, 1, 0, 3)
    assert row.date == pd.Timestamp("2020-06-03")


def test_history_counts_ignore_the_future_and_held_out_rows():
    train = pd.DataFrame({"cell": ["0.5:10:10", "0.5:10:11", "0.5:10:10"], "year": [2010, 2011, 2015],
                          "has_Aedes": [1, 1, 1]})
    query = pd.DataFrame({"cell": ["0.5:10:10", "0.5:10:10", "0.5:30:30"], "year": [2012, 2010, 2020]})
    got = S.history_counts(train, query, "Aedes")
    assert got == pytest.approx(np.log1p([2, 0, 0]))


def test_boyce_index_sign():
    rng = np.random.default_rng(0)
    background = rng.uniform(size=2000)
    assert S.boyce_index(rng.beta(4, 1, 500), background) > 0.8
    assert S.boyce_index(rng.beta(1, 4, 500), background) < -0.8


def test_study_cells_respect_holes():
    square = {"type": "Polygon", "coordinates": [[[0, 0], [3, 0], [3, 3], [0, 3], [0, 0]],
                                                 [[1, 1], [2, 1], [2, 2], [1, 2], [1, 1]]]}
    geo = {"features": [{"properties": {"ADM0_A3": "AAA"}, "geometry": square}]}
    cells = pipeline.study_cells(geo, ["AAA"], 0.5, [0, 0, 4, 4])
    assert len(cells) == 36 - 4
    with pytest.raises(ValueError):
        pipeline.study_cells(geo, ["BBB"], 0.5, [0, 0, 4, 4])


def synthetic_world(cache, cfg):
    """A 6 x 6 degree square where it is warmer in the south. Aedes is recorded mostly where and when it is warm."""
    p = cfg["prediction"]
    rng = np.random.default_rng(1)
    cells = pd.DataFrame([(la, lo) for la in np.arange(30.25, 36, 0.5) for lo in np.arange(-8.75, -3, 0.5)],
                         columns=["decimalLatitude", "decimalLongitude"])
    cells = filters.assign_cells(cells, 0.5, "cell").rename(columns={"decimalLatitude": "lat",
                                                                     "decimalLongitude": "lon"})
    days = pd.date_range(f"{p['first_year'] - 1}-10-01", f"{p['last_year']}-12-31")
    start, end = f"{p['first_year'] - 1}1001", f"{p['last_year']}1231"
    for row in cells.itertuples():
        temp = 30 - (row.lat - 30) * 2 + 8 * np.sin(2 * np.pi * (days.dayofyear - 105) / 365) + rng.normal(0, 1, len(days))
        values = pd.DataFrame({name: rng.normal(10, 2, len(days)).round(2) for name in climate.PARAMETERS})
        values["T2M"] = np.round(temp, 2)
        path = climate.cache_path(cache / "power", row.lat, row.lon, start, end)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(power_text(days, values))
    n = 2500
    pick = cells.iloc[rng.integers(0, len(cells), n)]
    year, month = rng.integers(p["first_year"], p["last_year"] + 1, n), rng.integers(1, 13, n)
    warmth = 30 - (pick.lat.to_numpy() - 30) * 2 + 8 * np.sin(2 * np.pi * (month * 30.4 - 105) / 365)
    genus = np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-(warmth - 26) / 2)), "Aedes", "Culex")
    records = pd.DataFrame({
        "gbifID": np.arange(n).astype(str), "genus": genus, "year": pd.array(year, dtype="Int64"),
        "month": pd.array(month, dtype="Int64"),
        "eventDate": [f"{y}-{m:02d}-10" for y, m in zip(year, month)],
        "decimalLatitude": pick.lat.to_numpy() + rng.uniform(-0.2, 0.2, n),
        "decimalLongitude": pick.lon.to_numpy() + rng.uniform(-0.2, 0.2, n),
        "coordinateUncertaintyInMeters": 100.0, "datasetKey": "synthetic"})
    return records, cells


def test_pipeline_learns_a_planted_climate_signal(tmp_path):
    cfg = load_config()
    cfg = json.loads(json.dumps(cfg))                               # a private copy that may be changed
    cfg["prediction"].update(first_year=2018, last_year=2022, map_years=[2021, 2022])
    cfg["grid"]["spatial_block_deg"] = 1.5
    cfg["gbif"]["gate"] = {"min_records": 100, "min_cells": 10, "min_years": 3, "min_months": 6}
    records, cells = synthetic_world(tmp_path / "cache", cfg)
    out = tmp_path / "out"
    result = pipeline.run(out, tmp_path / "cache", cfg=cfg, records=records, cells=cells, lines=[[[-9, 30], [-3, 36]]],
                          models=("random_forest",))

    assert set(result["chosen"]) == {"Aedes", "Culex"}              # Anopheles has no data: not modelled
    metrics = result["metrics"]
    spatial = metrics[(metrics.genus == "Aedes") & (metrics.background == "target_group")
                      & (metrics.validation == "spatial_blocks")].set_index("feature_set")
    assert spatial.roc_auc["climate_season"] > 0.7
    assert spatial.roc_auc["climate_season"] > spatial.roc_auc["month_only"]

    data = json.loads((out / "suitability.json").read_text())
    assert "Anopheles" in data["not_modelled"] and len(data["cells"]) == len(cells)
    july = np.array(data["genera"]["Aedes"]["months"]["7"]["score"], float)
    january = np.array(data["genera"]["Aedes"]["months"]["1"]["score"], float)
    assert np.nanmean(july) > np.nanmean(january) + 0.1             # warm month scores higher
    for name in ("REPORT.md", "model_card.json", "metrics.csv", "importance.csv", "gate.csv", "units.csv",
                 "map_scores.csv", "figures/map_Aedes.png"):
        assert (out / name).stat().st_size > 0, name
    importance = pd.read_csv(out / "importance.csv")
    assert importance[importance.genus == "Aedes"].sort_values("pr_auc_drop_mean").variable.iloc[-1] in ("T2M", "season")
