"""Surveillance priorities and coverage (Layer 2, Phase 1).

The score uses GBIF records and expert-confirmed platform observations only. Unverified AI observations appear as a
separate verification-needed count with escalation reasons; they never change the score. Priorities are relative
investigation priorities, not presence, abundance or risk.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import pandas as pd
from fastapi import APIRouter, HTTPException

from . import store

router = APIRouter(prefix="/api/surveillance", tags=["surveillance"])
Genus = Literal["Aedes", "Anopheles", "Culex"]
_cache: Dict[Tuple, Any] = {}


def _root() -> Path:
    configured = os.environ.get("MV_RESULTS_ROOT")
    if configured:
        return Path(configured)
    from mosquitovision.utils.config import repo_path

    return repo_path(".")


def settings() -> Dict[str, Any]:
    from mosquitovision.utils.config import load_config

    return load_config()["surveillance"]


def evaluation_path() -> Path:
    return _root() / "reports/surveillance_evaluation/priority_v1/evaluation.json"


def _inputs(s: Dict[str, Any]):
    from mosquitovision.surveillance import coverage as C

    units_path, cells_path = _root() / s["units_csv"], _root() / s["cells_json"]
    if not units_path.is_file() or not cells_path.is_file():
        raise HTTPException(status_code=404, detail="No occurrence data yet. Run notebook 03.")
    key = ("inputs", units_path.stat().st_mtime, cells_path.stat().st_mtime)
    if key not in _cache:
        _cache.clear()
        _cache[key] = (C.load_units(units_path), C.load_cells(cells_path),
                       json.loads(cells_path.read_text(encoding="utf-8")))
    return _cache[key]


def compute(genus: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    from mosquitovision.surveillance import coverage as C
    from mosquitovision.surveillance import evidence as E
    from mosquitovision.surveillance import priority as P

    s = settings()
    units, cells, suit_json = _inputs(s)
    from . import investigations as I

    items = store.list_predictions()
    key = ("priority", genus, len(_cache), len(items), sum(1 for i in items if i.get("decision")), I.version())
    if key in _cache:
        return _cache[key]
    confirmed, unverified = E.split_platform(items)
    field = I.confirmed_records()                       # verified field findings with mosquitoes found
    all_units = C.add_platform_records(units, confirmed + field)
    suitability = P.suitability_table(suit_json, genus, cells) if genus in s["suitability_genera"] else None
    # live ranking: up to the newest confirmed evidence (GBIF data end in as_of_year; field and expert-confirmed
    # records may be newer). The evaluation keeps its own fixed cutoff.
    as_of = max([s["as_of_year"]] + [int(r["year"]) for r in confirmed + field])
    table = P.prioritise(cells, all_units, genus, as_of, s, suitability=suitability,
                         unverified=[u for u in unverified])
    meta = {"genus": genus, "as_of_year": as_of, "weights": s["weights"],
            "suitability_used": suitability is not None,
            "inputs_hash": P.inputs_hash(all_units[["cell", "year", f"has_{genus}", "source"]], s, genus),
            "platform": {"confirmed_records": len(confirmed), "unverified_located": len(unverified),
                         "verified_field_records": len(field)}}
    _cache[key] = (table, meta)
    return table, meta


def _evaluation_summary(genus: str) -> Optional[Dict[str, Any]]:
    path = evaluation_path()
    if not path.is_file():
        return None
    r = json.loads(path.read_text(encoding="utf-8"))["genera"].get(genus)
    if not r:
        return None
    if r["status"] != "evaluated":
        return {"status": r["status"], "reason": r["reason"]}
    b = r["universes"]["all_candidates"]
    if "metrics" not in b:
        return {"status": "not_evaluated", "reason": b["note"]}
    m = b["metrics"]
    s2 = r["universes"]["surveyed_before_and_during"].get("metrics") or {"engine": {"ap": float("nan")},
                                                                          "random": {"ap": float("nan")}}
    return {"status": "evaluated", "cutoff_year": r["cutoff_year"], "label_window": r["label_window"],
            "positives": b["positives"], "cells": b["cells"], "suitability_used": r["suitability_used"],
            "pr_auc": round(m["engine"]["ap"], 3), "random_pr_auc": round(m["random"]["ap"], 3),
            "found_top10": round(m["engine"]["found_top10"], 3),
            "surveyed_pr_auc": round(s2["engine"]["ap"], 3), "surveyed_random": round(s2["random"]["ap"], 3)}


@router.get("/priorities")
def priorities(genus: Genus = "Aedes") -> Dict[str, Any]:
    table, meta = compute(genus)
    cols = ["cell", "lat", "lon", "category", "score", "rank", "coverage", "coverage_gap", "effort_cell_months",
            "genus_cell_months", "genus_last_year", "nearby_cells", "verification_needed"]
    rows = table[cols].astype(object).where(table[cols].notna(), None)
    cells = [{**r, "score": round(float(r["score"]), 4), "coverage_gap": round(float(r["coverage_gap"]), 3),
              "rank": None if r["rank"] is None else int(r["rank"]),
              "genus_last_year": None if r["genus_last_year"] is None else int(r["genus_last_year"])}
             for r in rows.to_dict("records")]
    return {**meta, "cells": cells, "counts": table["category"].value_counts().to_dict(),
            "coverage_counts": table["coverage"].value_counts().to_dict(),
            "evaluation": _evaluation_summary(genus),
            "meaning": "Relative investigation priority from records near each cell"
                       + (" and the Aedes suitability model" if meta["suitability_used"] else "")
                       + ". Not presence, abundance or risk. No record does not mean absence."}


@router.get("/cells/{cell_id}")
def cell_evidence(cell_id: str, genus: Genus = "Aedes") -> Dict[str, Any]:
    from mosquitovision.surveillance import coverage as C
    from mosquitovision.surveillance import priority as P

    table, meta = compute(genus)
    hit = table[table["cell"] == cell_id]
    if hit.empty:
        raise HTTPException(status_code=404, detail="Unknown cell.")
    row = hit.iloc[0]
    s = settings()
    units, _, _ = _inputs(s)
    contributions = {k: round(float(row[f"contrib_{k}"]), 4) for k in P.INDICATORS}
    indicators = {k: None if pd.isna(row[k]) else round(float(row[k]), 4) for k in P.INDICATORS}
    flags = table.attrs.get("unverified", {}).get(cell_id, [])
    return {"cell": cell_id, "lat": float(row["lat"]), "lon": float(row["lon"]), "genus": genus,
            "category": row["category"], "score": round(float(row["score"]), 4),
            "rank": None if pd.isna(row["rank"]) else int(row["rank"]),
            "ranked_cells": int((table["status"] == "ranked").sum()),
            "coverage": row["coverage"], "coverage_text": C.describe(row["coverage"], genus),
            "indicators": indicators, "contributions": contributions, "weights": meta["weights"],
            **P.explain(row, genus, meta["as_of_year"], s["recent_years"]),
            "history": C.records_of(units, cell_id, genus, meta["as_of_year"]),
            "verification_needed": [{"ai_genus_v1": f["ai_genus_v1"], "ai_genus_v2": f["ai_genus_v2"],
                                     "escalation": f["escalation"]} for f in flags],
            "field_visits": [{"investigation_id": i["investigation_id"], "status": i["status"], "genus": i["genus"],
                              "findings": [{"visit_date": f["visit_date"], "outcome": f["outcome"],
                                            "genus_reported": f["genus_reported"]} for f in i["findings"]]}
                             for i in _field_visits(cell_id)],
            "inputs_hash": meta["inputs_hash"], "as_of_year": meta["as_of_year"]}


def _field_visits(cell_id: str):
    from . import investigations as I

    return [i for i in I.list_all() if i["cell_id"] == cell_id]


@router.get("/evaluation")
def evaluation() -> Dict[str, Any]:
    path = evaluation_path()
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Run python -m mosquitovision.surveillance.evaluate first.")
    return json.loads(path.read_text(encoding="utf-8"))
