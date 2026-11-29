"""Surveillance coverage per 0.5 degree cell: what was recorded, how often and how recently.

Input: units (one row per cell, year and month with at least one mosquito record; columns cell, lat, lon, year,
month, n_records, has_Aedes, has_Anopheles, has_Culex), as written by the suitability pipeline.

Coverage categories for one genus (never "absent"):
    recent_records       the genus was recorded in the cell during the last `recent_years` years
    older_records_only   the genus was recorded, but not recently
    genus_not_recorded   other mosquitoes were recorded in the cell, this genus never: NOT evidence of absence
    no_records           no mosquito record of any kind: no surveillance information at all
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

GENERA = ("Aedes", "Anopheles", "Culex")
CATEGORIES = ("recent_records", "older_records_only", "genus_not_recorded", "no_records")


def cell_index(lat: float, lon: float, deg: float = 0.5) -> Tuple[int, int]:
    """Same rule as environmental.filters.assign_cells: row = floor((lat + 90) / deg), col = floor((lon + 180) / deg)."""
    return int(math.floor((lat + 90.0) / deg)), int(math.floor((lon + 180.0) / deg))


def cell_id(lat: float, lon: float, deg: float = 0.5) -> str:
    row, col = cell_index(lat, lon, deg)
    return f"{deg:g}:{row}:{col}"


def load_units(path: Path) -> pd.DataFrame:
    units = pd.read_csv(path)
    rc = units["cell"].str.split(":", expand=True)
    units["row"], units["col"] = rc[1].astype(int), rc[2].astype(int)
    units["source"] = "gbif"
    return units


def load_cells(suitability_json: Path) -> pd.DataFrame:
    """The study cells (lat, lon of the centre) of the suitability run, including cells without any record."""
    data = json.loads(Path(suitability_json).read_text(encoding="utf-8"))
    deg = float(data.get("cell_deg", 0.5))
    rows = []
    for k, (lat, lon, _sampled) in enumerate(data["cells"]):
        r, c = cell_index(lat, lon, deg)
        rows.append({"index": k, "cell": f"{deg:g}:{r}:{c}", "lat": lat, "lon": lon, "row": r, "col": c})
    return pd.DataFrame(rows)


def add_platform_records(units: pd.DataFrame, confirmed: Iterable[dict], deg: float = 0.5) -> pd.DataFrame:
    """Append expert-confirmed platform observations as extra presence rows (source 'platform_verified').

    Each item: {"lat", "lon", "year", "month", "genus"}. Unverified AI observations must never be passed here."""
    rows = []
    for o in confirmed:
        r, c = cell_index(o["lat"], o["lon"], deg)
        row = {"cell": f"{deg:g}:{r}:{c}", "lat": (r + 0.5) * deg - 90, "lon": (c + 0.5) * deg - 180,
               "year": int(o["year"]), "month": int(o["month"]), "n_records": 1, "row": r, "col": c,
               "source": o.get("source", "platform_verified")}
        for g in GENERA:
            row[f"has_{g}"] = int(o["genus"] == g)
        rows.append(row)
    return pd.concat([units, pd.DataFrame(rows)], ignore_index=True) if rows else units


def coverage_table(cells: pd.DataFrame, units: pd.DataFrame, genus: str, as_of_year: int,
                   recent_years: int) -> pd.DataFrame:
    """One row per study cell. Only units with year <= as_of_year are used."""
    if genus not in GENERA:
        raise ValueError(f"unknown genus {genus!r}")
    u = units[units["year"] <= as_of_year]
    effort = u.groupby("cell").agg(effort_cell_months=("year", "size"), effort_years=("year", "nunique"),
                                   last_any_year=("year", "max"))
    g = u[u[f"has_{genus}"] == 1].groupby("cell").agg(genus_cell_months=("year", "size"),
                                                       genus_first_year=("year", "min"),
                                                       genus_last_year=("year", "max"))
    verified = u[(u[f"has_{genus}"] == 1) & (u["source"] != "gbif")].groupby("cell").size()
    out = cells.set_index("cell").join(effort).join(g)
    out["verified_platform_records"] = verified.reindex(out.index).fillna(0).astype(int)
    for col in ("effort_cell_months", "effort_years", "genus_cell_months"):
        out[col] = out[col].fillna(0).astype(int)
    threshold = as_of_year - recent_years + 1
    out["coverage"] = np.select(
        [out["genus_last_year"] >= threshold, out["genus_cell_months"] > 0, out["effort_cell_months"] > 0],
        ["recent_records", "older_records_only", "genus_not_recorded"], default="no_records")
    return out.reset_index()


def describe(category: str, genus: str) -> str:
    return {
        "recent_records": f"{genus} recorded here recently.",
        "older_records_only": f"{genus} recorded here, but not recently.",
        "genus_not_recorded": f"Other mosquitoes recorded here, {genus} never. This is not evidence that {genus} is absent.",
        "no_records": "No mosquito record of any kind: no surveillance information, which is not absence.",
    }[category]


def records_of(units: pd.DataFrame, cell: str, genus: str, as_of_year: Optional[int] = None) -> List[dict]:
    """Per-year record summary of one cell (for the evidence panel)."""
    u = units[(units["cell"] == cell)]
    if as_of_year is not None:
        u = u[u["year"] <= as_of_year]
    out = []
    for year, block in u.groupby("year"):
        out.append({"year": int(year), "cell_months": int(len(block)), "genus_cell_months": int(block[f"has_{genus}"].sum()),
                    "records": int(block["n_records"].sum()),
                    "sources": sorted(block["source"].unique().tolist())})
    return out
