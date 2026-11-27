"""Quality filters for GBIF occurrence tables (columns as produced by ``gbif.records_to_frame``).

Every filter returns ``(kept_df, n_removed)`` and logs how many rows it removed, so the audit can print a
complete "records lost at each step" table. Filters that only FLAG (add a boolean column) return n_removed = 0.

Remember: these are presence-only records. A cell or month without records is "not sampled / not reported",
never "mosquito absent".
"""
from __future__ import annotations

import logging
import math
from typing import Any, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FilterResult = Tuple[pd.DataFrame, int]
DUPLICATE_COORD_DECIMALS = 4      # ~11 m at the equator: same place at the precision GBIF usually stores
# Tiny tolerance so that a coordinate lying exactly on a cell edge (e.g. 33.5 with 0.5-deg cells) is not pushed
# into the cell below by floating-point error such as 123.49999999.
_EDGE_EPS = 1e-9


def _report(step: str, before: int, kept: pd.DataFrame) -> FilterResult:
    n_removed = before - len(kept)
    log.info("filter %-24s removed %6d, kept %6d", step, n_removed, len(kept))
    return kept.reset_index(drop=True), n_removed


def drop_missing_coords(df: pd.DataFrame) -> FilterResult:
    """Remove rows with missing latitude/longitude or with both exactly 0 (the classic 'null island' error)."""
    lat, lon = df["decimalLatitude"], df["decimalLongitude"]
    bad = lat.isna() | lon.isna() | ((lat == 0) & (lon == 0))
    return _report("missing/zero coords", len(df), df[~bad])


def filter_uncertainty(df: pd.DataFrame, max_uncertainty_m: float) -> FilterResult:
    """Remove rows whose coordinate uncertainty is KNOWN and larger than ``max_uncertainty_m``.

    Unknown uncertainty is kept (most GBIF records do not report it; dropping them would remove most data) but
    flagged in a new column ``uncertainty_unknown`` so later analyses can test sensitivity to them.
    """
    unc = df["coordinateUncertaintyInMeters"]
    kept = df[~(unc > max_uncertainty_m)].copy()     # NaN > x is False, so unknown values are kept
    kept["uncertainty_unknown"] = kept["coordinateUncertaintyInMeters"].isna()
    return _report(f"uncertainty > {max_uncertainty_m:g} m", len(df), kept)


def flag_missing_month(df: pd.DataFrame) -> FilterResult:
    """Add ``month_missing``; nothing is dropped (a record without month is still valid for annual analysis)."""
    out = df.copy()
    out["month_missing"] = out["month"].isna()
    log.info("flag   %-24s flagged %6d (not removed)", "missing month", int(out["month_missing"].sum()))
    return out.reset_index(drop=True), 0


def drop_duplicates(df: pd.DataFrame, decimals: int = DUPLICATE_COORD_DECIMALS) -> FilterResult:
    """Remove repeated records: same rounded lat/lon + eventDate + datasetKey + genus (first one kept).

    Why datasetKey is part of the key: the same observation published by two datasets is a cross-dataset
    duplicate that needs a separate, more careful check; here we remove only within-dataset repeats.
    """
    key = pd.DataFrame({"lat": df["decimalLatitude"].round(decimals), "lon": df["decimalLongitude"].round(decimals),
                        "date": df["eventDate"], "ds": df["datasetKey"], "genus": df["genus"]})
    return _report("duplicates", len(df), df[~key.duplicated(keep="first")])


def is_areal_status(df: pd.DataFrame, areal_dataset_keys: Iterable[str]) -> pd.Series:
    """Boolean mask: record comes from a region-level expert-status dataset (ECDC VectorDistributionStatus)."""
    return df["datasetKey"].isin(set(areal_dataset_keys))


def remove_areal_status(df: pd.DataFrame, areal_dataset_keys: Iterable[str]) -> FilterResult:
    """Remove areal-status records from the POINT table.

    They are polygon centroids with a publication date as eventDate, not field observations, so they must not
    be used as point presences. The caller keeps them separately (``split_areal_status``) for areal validation.
    """
    mask = is_areal_status(df, areal_dataset_keys)
    log.info("areal-status records separated (kept apart, not discarded): %d", int(mask.sum()))
    return _report("areal-status datasets", len(df), df[~mask])


def split_areal_status(df: pd.DataFrame, areal_dataset_keys: Iterable[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (point_records, areal_status_records)."""
    mask = is_areal_status(df, areal_dataset_keys)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def drop_before_year(df: pd.DataFrame, year_min: int) -> FilterResult:
    """Remove records with year < ``year_min`` or no year (the time window cannot be checked without one)."""
    keep = df["year"].notna() & (df["year"] >= year_min)
    return _report(f"year < {year_min}", len(df), df[keep.fillna(False).astype(bool)])


def apply_quality_filters(df: pd.DataFrame, gbif_cfg: Mapping[str, Any], remove_areal: bool = True
                          ) -> Tuple[pd.DataFrame, List[Tuple[str, int]]]:
    """Run all filters in a fixed order; return the filtered table and [(step, n_removed), ...].

    ``gbif_cfg`` is the ``gbif`` section of config.yaml (filters.year_min, max_coordinate_uncertainty_m,
    areal_status_datasets).
    """
    steps: List[Tuple[str, int]] = []
    if remove_areal:
        df, n = remove_areal_status(df, gbif_cfg["areal_status_datasets"])
        steps.append(("areal_status_datasets", n))
    for name, fn in (("missing_or_zero_coords", drop_missing_coords),
                     ("coordinate_uncertainty", lambda d: filter_uncertainty(d, gbif_cfg["max_coordinate_uncertainty_m"])),
                     ("year_min", lambda d: drop_before_year(d, gbif_cfg["filters"]["year_min"])),
                     ("duplicates", drop_duplicates),
                     ("missing_month_flag", flag_missing_month)):
        df, n = fn(df)
        steps.append((name, n))
    return df, steps


# --------------------------------------------------------------------------------------------------------------
# Grid cells
# --------------------------------------------------------------------------------------------------------------
def _cell_indices(lat: np.ndarray, lon: np.ndarray, cell_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    if cell_deg <= 0:
        raise ValueError("cell_deg must be > 0")
    n_rows, n_cols = math.ceil(180 / cell_deg), math.ceil(360 / cell_deg)
    # count cells from the south-west corner (-90, -180) so every index is >= 0
    row = np.floor((lat + 90.0) / cell_deg + _EDGE_EPS).astype(int)
    col = np.floor((lon + 180.0) / cell_deg + _EDGE_EPS).astype(int)
    # lat = 90 or lon = 180 lie on the outer edge: put them in the last cell rather than a non-existent one
    return np.clip(row, 0, n_rows - 1), np.clip(col, 0, n_cols - 1)


def assign_cell(lat: float, lon: float, cell_deg: float) -> str:
    """Grid-cell id of one point, e.g. ``'0.5:247:348'`` = (cell size : row from south : column from west).

    The id embeds the cell size so ids of different grids can never be confused.
    """
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"invalid coordinate ({lat}, {lon})")
    row, col = _cell_indices(np.array([lat], float), np.array([lon], float), cell_deg)
    return f"{cell_deg:g}:{int(row[0])}:{int(col[0])}"


def assign_cells(df: pd.DataFrame, cell_deg: float, column: Optional[str] = None) -> pd.DataFrame:
    """Vectorised ``assign_cell`` for a table; adds column ``cell_<deg>`` (or ``column``)."""
    row, col = _cell_indices(df["decimalLatitude"].to_numpy(float), df["decimalLongitude"].to_numpy(float), cell_deg)
    out = df.copy()
    out[column or f"cell_{cell_deg:g}"] = [f"{cell_deg:g}:{r}:{c}" for r, c in zip(row, col)]
    return out


def cell_bounds(cell_id: str) -> Tuple[float, float, float, float]:
    """(lat_min, lat_max, lon_min, lon_max) of a cell id produced by ``assign_cell``."""
    deg_s, row_s, col_s = cell_id.split(":")
    deg, row, col = float(deg_s), int(row_s), int(col_s)
    return row * deg - 90.0, (row + 1) * deg - 90.0, col * deg - 180.0, (col + 1) * deg - 180.0
