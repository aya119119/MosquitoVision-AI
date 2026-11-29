"""suitability_eval_2020: a SEPARATE Aedes suitability model trained only on records up to 2020.

Purpose: the surveillance-priority evaluation (labels 2021-2023) may only use a suitability model that never saw
2021+ records. suitability_v1 did, so it cannot be used there. This experiment does NOT replace or retrain
suitability_v1: it has its own outputs, weights and documentation, and pipeline.py is not changed (its functions are
only called).

    python -m mosquitovision.prediction.eval_2020 --cache <environment cache of notebook 03>

Fixed in advance: Random Forest (the model suitability_v1 chose for every genus; no model selection here),
climate_season features, target-group background, Aedes only, maps averaged over 2011-2020.
Leakage guards: units, background rows and map dates are all <= the training year (checked, raises otherwise).
The climate files cover 1999-10 to 2025-12 so that notebook 03's cache is reused; features are computed only from
days BEFORE each date, so the later days in the files are never read.

Outputs: reports/environmental_evaluation/suitability_eval_2020/ (suitability_eval.json, metrics.csv,
baseline_comparison.csv, REPORT.md, model_card.json) and models/environmental/suitability_eval_2020/.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pandas as pd

from ..environmental import filters
from ..utils.config import load_config, repo_path
from . import pipeline
from . import suitability as S
from .reliability import verdict

log = logging.getLogger(__name__)
NAME = "suitability_eval_2020"


class LeakageError(RuntimeError):
    pass


def run(out_dir: Path, cache_dir: Path, model_dir: Path, cfg: Optional[dict] = None,
        records: Optional[pd.DataFrame] = None, cells: Optional[pd.DataFrame] = None, training_last_year: int = 2020,
        map_years: Sequence[int] = (2011, 2020), genus: str = "Aedes", workers: int = 3) -> Dict[str, Any]:
    cfg = cfg or load_config()
    p, g = cfg["prediction"], cfg["gbif"]
    cell_deg, block_deg, seed = cfg["grid"]["cell_deg"], cfg["grid"]["spatial_block_deg"], cfg["project"]["seed"]
    out_dir, cache_dir, model_dir = Path(out_dir), Path(cache_dir), Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = records if records is not None else pipeline.fetch_occurrences(cfg, cache_dir / "gbif")
    quality, steps = filters.apply_quality_filters(raw, g, remove_areal=True)
    units = S.build_units(quality, cell_deg, p["first_year"], training_last_year)
    if cells is None:
        countries = pipeline.load_geojson(p["countries_geojson_url"], cache_dir / "map")
        codes = [p["natural_earth_codes"][c] for c in g["study_region"]["training_countries"]]
        cells = pipeline.study_cells(countries, codes, cell_deg, p["bbox"])
    lon_min, lat_min, lon_max, lat_max = p["bbox"]
    units = units[units.lon.between(lon_min, lon_max) & units.lat.between(lat_min, lat_max)].reset_index(drop=True)
    extra = units.loc[~units.cell.isin(cells.cell), ["cell", "lat", "lon"]].drop_duplicates()
    cells = pd.concat([cells, extra], ignore_index=True).sort_values("cell").reset_index(drop=True)
    cells["sampled"] = cells.cell.isin(units.cell).astype(int)

    gate = S.gate(units, quality[quality["year"] <= training_last_year], g["gate"])
    gate.to_csv(out_dir / "gate.csv", index=False)
    if not bool(gate.set_index("genus").loc[genus, "passes"]):
        raise RuntimeError(f"not enough {genus} data up to {training_last_year}:\n{gate}")

    start, end = f"{p['first_year'] - 1}1001", f"{p['last_year']}1231"     # same files as suitability_v1
    store = pipeline.ClimateStore(cells, start, end, cache_dir / "power")
    failed = pipeline.download_climate(store, workers)
    if len(failed) > p["max_failed_climate_share"] * len(cells):
        raise RuntimeError(f"{len(failed)} of {len(cells)} climate downloads failed - run again to retry them")

    background = S.random_background(cells.cell, units, len(units), seed)
    units = pipeline.attach_features(units, store, p)
    background = pipeline.attach_features(background, store, p)
    grid = pipeline.attach_features(pipeline.map_grid(cells, map_years), store, p)
    for name, frame in (("training units", units), ("random background", background), ("map dates", grid)):
        if int(frame["year"].max()) > training_last_year:
            raise LeakageError(f"{name} contain dates after {training_last_year}")

    sets, primary, model = S.feature_sets(units), p["primary_feature_set"], "random_forest"
    rows = []
    for name in (primary, "month_only", "location_only"):
        for row in S.evaluate(units, genus, sets[name], model, block_deg, p["spatial_folds"], p["temporal_test_share"],
                              seed):
            rows.append({"genus": genus, "background": "target_group", "feature_set": name, "model": model, **row})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    comparison = pipeline.baseline_comparison(metrics, {genus: model}, primary)
    comparison.to_csv(out_dir / "baseline_comparison.csv", index=False)

    columns = sets[primary]
    members = S.ensemble(units, genus, columns, model, block_deg, p["spatial_folds"], seed)
    maps = {genus: S.predict_map(members, grid, units, columns)}
    swapped = pd.concat([units[units[f"has_{genus}"] == 1], background], ignore_index=True)
    other = S.predict_map(S.ensemble(swapped, genus, columns, model, block_deg, p["spatial_folds"], seed), grid,
                          swapped, columns)
    sensitivity = {genus: round(float(maps[genus].score.rank().corr(other.score.rank())), 3)}
    check = verdict(comparison.to_dict("records"), sensitivity[genus])

    info = {"name": NAME, "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "training_last_year": training_last_year, "record_years": f"{p['first_year']}-{training_last_year}",
            "map_years": f"{map_years[0]}-{map_years[1]}", "genus": genus, "model": "random_forest (fixed in advance)",
            "gbif_records_returned": int(len(raw)), "cell_month_units": int(len(units)),
            "climate_cells_failed": len(failed), "replaces_suitability_v1": False}
    pipeline.export_json(out_dir / "suitability_eval.json", cells, maps, info, {genus: model}, comparison, sensitivity,
                         {}, [], cell_deg)
    model_dir.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(members, model_dir / f"ensemble_{genus.lower()}.joblib", compress=3)
    card = {"name": NAME, "purpose": "evaluation of the surveillance priority only; not shown on the dashboard",
            "info": info, "features": columns, "settings": {**p, "seed": seed, "block_deg": block_deg},
            "filter_steps": dict(steps), "reliability": check, "background_sensitivity_rank_correlation": sensitivity,
            "limitations": pipeline.CAVEATS + ["Trained on fewer years (up to 2020) than suitability_v1."],
            "weights": f"models/environmental/{NAME}/ensemble_{genus.lower()}.joblib (scikit-learn, CC BY data mix)"}
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    (model_dir / "model_card.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    lines = [f"# {NAME}: Aedes suitability trained on records up to {training_last_year}", "",
             "A separate experiment for the surveillance-priority evaluation. suitability_v1 is unchanged.", "",
             f"Reliability rule (prediction/reliability.py): **{check['label']}**. " + " ".join(check["reasons"]), "",
             pipeline.markdown_table(comparison) if len(comparison) else "No comparison.", "",
             pipeline.markdown_table(gate), "", "## Limitations", ""] + [f"- {c}" for c in card["limitations"]]
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"info": info, "comparison": comparison, "sensitivity": sensitivity, "verdict": check, "maps": maps}


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(repo_path(f"reports/environmental_evaluation/{NAME}")))
    ap.add_argument("--models", default=str(repo_path(f"models/environmental/{NAME}")))
    ap.add_argument("--cache", default=str(repo_path("data/raw/environment_cache")))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    result = run(Path(args.out), Path(args.cache), Path(args.models), workers=args.workers)
    log.info("done: %s", result["verdict"]["label"])


if __name__ == "__main__":
    main()
