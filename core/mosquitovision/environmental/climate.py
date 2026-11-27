"""NASA POWER daily climate: download, cache, and features describing the weather BEFORE an observation.

One request = one grid cell, all variables, many years (about 0.5 MB). Every answer is cached on disk and never
requested twice (NASA POWER asks clients not to repeat requests for the same location).

Features for a date d use only the days d-w ... d-1 for windows of w = 7, 14, 30, 90 days: nothing from the
observation day or later, so a model can never learn from the future.

Temporal resolution: daily. Spatial resolution: meteorology 0.5 x 0.625 degrees, solar 1 degree. A model built on
these values cannot see anything finer than that (no ponds, gutters or city micro-climates).
"""
from __future__ import annotations

import gzip
import io
import logging
import math
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETERS = ("T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M", "WS2M", "ALLSKY_SFC_SW_DWN")
SUMMED = ("PRECTOTCORR",)          # rainfall is added up over a window; every other variable is averaged
FILL_VALUE = -999.0
USER_AGENT = "mosquitovision-research-client/0.1 (python-requests; academic, non-commercial)"
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 6


def parse_power_csv(text: str) -> pd.DataFrame:
    """NASA POWER CSV (text header, then YEAR,DOY,<variables>) -> DataFrame indexed by date; -999 becomes NaN."""
    marker = "-END HEADER-"
    if marker not in text:
        raise ValueError("not a NASA POWER CSV answer: " + text[:200])
    table = pd.read_csv(io.StringIO(text.split(marker, 1)[1].lstrip("\r\n")))
    day = pd.to_datetime(table.YEAR.astype(int).astype(str), format="%Y") + pd.to_timedelta(table.DOY - 1, unit="D")
    values = table.drop(columns=["YEAR", "DOY"]).astype("float32")
    values.index = pd.DatetimeIndex(day, name="date")
    return values.mask(values <= FILL_VALUE + 0.5)


def cache_path(cache_dir: Path, lat: float, lon: float, start: str, end: str) -> Path:
    return Path(cache_dir) / f"power_{lat:+.4f}_{lon:+.4f}_{start}_{end}.csv.gz"


def fetch_point(lat: float, lon: float, start: str, end: str, cache_dir: Path,
                parameters: Sequence[str] = PARAMETERS, session: Optional[requests.Session] = None) -> pd.DataFrame:
    """Daily series of one point from `start` to `end` (YYYYMMDD), from the cache or from NASA POWER."""
    path = cache_path(cache_dir, lat, lon, start, end)
    if path.is_file():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return parse_power_csv(f.read())
    query = {"parameters": ",".join(parameters), "community": "AG", "latitude": f"{lat:.4f}",
             "longitude": f"{lon:.4f}", "start": start, "end": end, "format": "CSV", "time-standard": "UTC"}
    http = session or requests
    problem = ""
    for attempt in range(MAX_RETRIES):
        try:
            answer = http.get(POWER_URL, params=query, headers={"User-Agent": USER_AGENT}, timeout=120)
        except (requests.ConnectionError, requests.Timeout) as exc:
            problem = str(exc)
        else:
            if answer.status_code == 200:
                frame = parse_power_csv(answer.text)        # parse BEFORE caching: never store a broken answer
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".part")
                with gzip.open(partial, "wt", encoding="utf-8") as f:
                    f.write(answer.text)
                partial.replace(path)
                return frame
            problem = f"HTTP {answer.status_code}: {answer.text[:200]}"
            if answer.status_code not in RETRY_STATUS:
                break
        if attempt + 1 < MAX_RETRIES:
            time.sleep(min(60, 2 ** (attempt + 1)))
    raise RuntimeError(f"NASA POWER request failed for ({lat}, {lon}): {problem}")


def window_table(daily: pd.DataFrame, windows: Sequence[int] = (7, 14, 30, 90),
                 min_coverage: float = 0.8) -> pd.DataFrame:
    """For every date d: statistics of the w days BEFORE d, for each window w.

    A value is NaN when fewer than `min_coverage` of the w days are present. Rainfall sums are scaled to the full
    window (mean daily rain x w) so that a missing day does not look like a dry day.
    """
    full = daily.reindex(pd.date_range(daily.index.min(), daily.index.max() + pd.Timedelta(days=1), name="date"))
    before = full.shift(1)                                   # row d now holds the value of day d-1
    parts: Dict[str, pd.Series] = {}
    for w in windows:
        roll = before.rolling(w, min_periods=math.ceil(min_coverage * w))
        means = roll.mean()
        # the rolling window needs w calendar rows before it may speak: no half-length windows at the start
        means.iloc[:w] = np.nan
        for name in daily.columns:
            if name in SUMMED:
                parts[f"{name}_sum{w}"] = means[name] * w
            else:
                parts[f"{name}_mean{w}"] = means[name]
    out = pd.DataFrame(parts, index=full.index)
    shortest, longest = min(windows), max(w for w in windows if w <= 30)
    if shortest != longest:                                  # recent change: last week compared with last month
        for name in ("T2M", "RH2M"):
            if f"{name}_mean{shortest}" in out:
                out[f"{name}_change"] = out[f"{name}_mean{shortest}"] - out[f"{name}_mean{longest}"]
    return out.astype("float32")


def season_features(dates: Sequence) -> pd.DataFrame:
    """Day of year as a point on a circle, so that 31 December and 1 January are neighbours."""
    d = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    angle = 2 * np.pi * (d.dayofyear.to_numpy() - 1) / 365.25
    return pd.DataFrame({"season_sin": np.sin(angle), "season_cos": np.cos(angle)}).astype("float32")


def climate_features_for(units: pd.DataFrame, series: Mapping[str, pd.DataFrame],
                         windows: Sequence[int] = (7, 14, 30, 90), min_coverage: float = 0.8) -> pd.DataFrame:
    """Window features for rows with columns `cell` and `date`; `series` maps cell id -> daily DataFrame.

    Returns one row per unit, in the same order. A unit whose cell or date is not covered gets NaN everywhere.
    """
    if not series:
        raise ValueError("no climate series")
    columns: List[str] = list(window_table(next(iter(series.values())).iloc[:max(windows) + 2], windows,
                                           min_coverage).columns)
    out = np.full((len(units), len(columns)), np.nan, dtype="float32")
    cells = units["cell"].to_numpy()
    dates = pd.DatetimeIndex(pd.to_datetime(units["date"]))
    for cell in pd.unique(cells):
        if cell not in series:
            continue
        table = window_table(series[cell], windows, min_coverage)
        rows = np.flatnonzero(cells == cell)
        out[rows] = table.reindex(dates[rows])[columns].to_numpy()
    return pd.DataFrame(out, columns=columns)
