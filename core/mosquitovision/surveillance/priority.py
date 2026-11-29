"""Transparent surveillance priority per 0.5 degree cell and genus.

Question answered: where could additional surveillance of this genus be most informative?
NOT: where is the genus present, abundant or dangerous.

Indicators (each scaled to 0..1 over the study cells, using records up to `as_of_year` only):
    nearby_evidence  log-scaled, recency-weighted cell-months with the genus in the 8 neighbouring cells
                     (weight 0.5 ** ((as_of_year - year) / half_life_years)); the cell itself is not counted
    coverage_gap     1 - log-scaled number of cell-months with ANY mosquito record in the cell (little looking)
    suitability      percentile of the annual mean suitability among usable cells; only for genera listed in
                     `suitability_genera` (Aedes), and only where the model does not extrapolate

score = weighted mean of the indicators that are available for the cell (weights in config.yaml).

Status of a cell:
    known_recent_presence     the genus was recorded in the cell recently: monitored presence, not ranked
    insufficient_information  no nearby record of the genus and no usable suitability: nothing points here
    ranked                    high (top `high_share`), moderate (next `moderate_share`) or low; relative ranks

Unverified AI observations never enter the score; they only set `verification_needed`.
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .coverage import cell_index, coverage_table, describe

INDICATORS = ("nearby_evidence", "coverage_gap", "suitability")
NAMES = {"nearby_evidence": "Nearby evidence", "coverage_gap": "Coverage gap", "suitability": "Environmental suitability"}


def suitability_table(data: Dict[str, Any], genus: str, cells: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Annual mean score and extrapolated share per cell from a suitability.json payload, matched by cell id
    (so files with a different cell order or extra cells line up). None if the genus has no maps."""
    months = (data.get("genera", {}).get(genus) or {}).get("months")
    if not months:
        return None
    deg = float(data.get("cell_deg", 0.5))
    ids = [f"{deg:g}:{cell_index(lat, lon, deg)[0]}:{cell_index(lat, lon, deg)[1]}" for lat, lon, _ in data["cells"]]
    score = np.array([[np.nan if v is None else v for v in months[str(m)]["score"]] for m in range(1, 13)], float)
    extra = np.array([[np.nan if v is None else v for v in months[str(m)]["extrapolated"]] for m in range(1, 13)], float)
    with warnings.catch_warnings():                       # cells without any climate value stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        table = pd.DataFrame({"cell": ids, "suit_score": np.nanmean(score, 0), "suit_extrapolated": np.nanmean(extra, 0)})
    return cells[["cell"]].merge(table, on="cell", how="left")


def _neighbours(units: pd.DataFrame, genus: str, as_of_year: int, half_life: float) -> Dict[tuple, tuple]:
    """(row, col) -> (recency-weighted cell-months, latest year) for cells with the genus."""
    p = units[(units["year"] <= as_of_year) & (units[f"has_{genus}"] == 1)]
    w = 0.5 ** ((as_of_year - p["year"]) / half_life)
    agg = p.assign(w=w).groupby(["row", "col"]).agg(w=("w", "sum"), last=("year", "max"))
    return {k: (float(v["w"]), int(v["last"])) for k, v in agg.iterrows()}


def _log_scale(x: pd.Series) -> pd.Series:
    top = float(x.max())
    return np.log1p(x) / np.log1p(top) if top > 0 else x * 0.0


def inputs_hash(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, pd.DataFrame):
            h.update(pd.util.hash_pandas_object(part, index=False).values.tobytes())
        else:
            h.update(json.dumps(part, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def prioritise(cells: pd.DataFrame, units: pd.DataFrame, genus: str, as_of_year: int, settings: Dict[str, Any],
               suitability: Optional[pd.DataFrame] = None, unverified: Iterable[dict] = (),
               weights: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    """One row per study cell with indicators, contributions, score, status, category and verification flags."""
    weights = dict(weights or settings["weights"])
    used = units[units["year"] <= as_of_year]
    cov = coverage_table(cells, used, genus, as_of_year, settings["recent_years"])

    near = _neighbours(used, genus, as_of_year, settings["half_life_years"])
    nb_w, nb_cells, nb_last = [], [], []
    for r, c in zip(cov["row"], cov["col"]):
        hits = [near[(r + dr, c + dc)] for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and (r + dr, c + dc) in near]
        nb_w.append(sum(h[0] for h in hits))
        nb_cells.append(len(hits))
        nb_last.append(max((h[1] for h in hits), default=None))
    cov["nearby_weighted"], cov["nearby_cells"] = nb_w, nb_cells
    cov["nearby_last_year"] = pd.array(nb_last, dtype="Int64")
    cov["nearby_evidence"] = _log_scale(cov["nearby_weighted"])
    cov["coverage_gap"] = 1.0 - _log_scale(cov["effort_cell_months"].astype(float))

    use_suit = genus in settings["suitability_genera"] and suitability is not None
    cov["suitability"] = np.nan
    cov["suitability_note"] = ("" if use_suit else
                               f"No reliable suitability model for {genus}: records and coverage only.")
    if use_suit:
        s = cov[["cell"]].merge(suitability, on="cell", how="left")
        ok = s["suit_score"].notna() & (s["suit_extrapolated"] <= settings["extrapolation_limit"])
        pct = s.loc[ok, "suit_score"].rank(pct=True)
        cov.loc[ok.values, "suitability"] = pct.values
        cov["suit_score"], cov["suit_extrapolated"] = s["suit_score"].values, s["suit_extrapolated"].values
        cov.loc[~ok.values & s["suit_score"].notna().values, "suitability_note"] = \
            "Suitability ignored here: the model extrapolates (weather outside its training range)."
        cov.loc[s["suit_score"].isna().values, "suitability_note"] = "No suitability value (climate data missing)."

    active = {k: w for k, w in weights.items() if w > 0}
    num = sum(w * cov[k].fillna(0) for k, w in active.items())
    den = sum(w * cov[k].notna() for k, w in active.items())
    cov["score"] = (num / den.replace(0, np.nan)).fillna(0.0)
    for k in INDICATORS:
        cov[f"contrib_{k}"] = (weights.get(k, 0) * cov[k].fillna(0) / den.replace(0, np.nan)).fillna(0.0) \
            if k in active else 0.0

    recent = cov["coverage"] == "recent_records"
    suit_counts = active.get("suitability", 0) > 0
    nothing = (cov["nearby_weighted"] == 0) & (cov["suitability"].isna() | (not suit_counts))
    cov["status"] = np.select([recent, nothing], ["known_recent_presence", "insufficient_information"], "ranked")
    ranked = cov[cov["status"] == "ranked"].sort_values(["score", "cell"], ascending=[False, True])
    n = len(ranked)
    n_high, n_mod = math.ceil(settings["high_share"] * n), math.ceil(settings["moderate_share"] * n)
    cov["rank"] = pd.array([None] * len(cov), dtype="Int64")
    cov.loc[ranked.index, "rank"] = range(1, n + 1)
    cov["category"] = cov["status"].map({"known_recent_presence": "known_recent_presence",
                                         "insufficient_information": "insufficient_information"})
    cov.loc[ranked.index[:n_high], "category"] = "high"
    cov.loc[ranked.index[n_high:n_high + n_mod], "category"] = "moderate"
    cov.loc[ranked.index[n_high + n_mod:], "category"] = "low"

    flags: Dict[str, List[dict]] = {}
    for o in unverified:
        r, c = cell_index(o["lat"], o["lon"])
        flags.setdefault(f"0.5:{r}:{c}", []).append(o)
    cov["verification_needed"] = [len(flags.get(c, [])) for c in cov["cell"]]
    cov.attrs["unverified"] = flags
    cov.attrs["genus"], cov.attrs["as_of_year"], cov.attrs["weights"] = genus, as_of_year, weights
    return cov


def explain(row: pd.Series, genus: str, as_of_year: int, recent_years: int) -> Dict[str, Any]:
    """Plain reasons and warnings for one cell, built only from its numbers."""
    reasons, warnings = [], []
    if row["nearby_cells"]:
        reasons.append(f"{genus} recorded in {row['nearby_cells']} of the 8 neighbouring cells "
                       f"(most recent {row['nearby_last_year']}).")
        if row["nearby_last_year"] < as_of_year - recent_years + 1:
            warnings.append("The neighbouring records are old; they may not reflect current conditions.")
    else:
        reasons.append(f"No {genus} record in the 8 neighbouring cells.")
    if row["effort_cell_months"]:
        reasons.append(f"This cell has {row['effort_cell_months']} month(s) with any mosquito record "
                       f"(last in {row['last_any_year']:.0f}).")
    else:
        reasons.append("This cell has no mosquito record of any kind (no surveillance information).")
    if not pd.isna(row["suitability"]):
        in_score = row.get("contrib_suitability", 0) > 0
        reasons.append(f"The {genus} suitability model rates this cell above {round(100 * row['suitability'])} % of "
                       "usable cells (annual average). A model estimate, not an observation"
                       + ("." if in_score else "; shown as context, not part of the score until it is evaluated."))
    if row.get("suitability_note"):
        warnings.append(row["suitability_note"])
    if row["verification_needed"]:
        warnings.append(f"{row['verification_needed']} unverified AI observation(s) here await expert review; they "
                        "do not change the score.")
    reasons.append(describe(row["coverage"], genus))
    return {"reasons": reasons, "warnings": warnings}
