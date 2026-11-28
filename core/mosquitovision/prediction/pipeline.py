"""End-to-end environmental pipeline: GBIF records -> NASA POWER climate -> RF/XGBoost -> suitability maps.

Every download is cached, so an interrupted run continues where it stopped. Run in Colab with
notebooks/03_environmental_suitability.ipynb, or from the repository root:

    pip install xgboost
    python -m mosquitovision.prediction.pipeline --out reports/environmental_evaluation/suitability_v1

Outputs (in --out): REPORT.md, suitability.json (read by the dashboard), metrics.csv, importance.csv, gate.csv,
units.csv, map_scores.csv, model_card.json, figures/.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Mapping as MappingABC
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import requests

from ..environmental import climate, filters, gbif
from ..utils.config import load_config, repo_path
from . import suitability as S
from .reliability import verdict

log = logging.getLogger(__name__)

CAVEATS = [
    "A score is relative environmental suitability: how much the weather of a place and month resembles the weather "
    "of recorded occurrences compared with the background. It is not the probability that mosquitoes are present.",
    "GBIF holds presence records only. A cell without records was not sampled or not reported; it is not an absence.",
    "Records are concentrated where people look (cities, some countries, recent years, targeted species).",
    "Climate has a resolution of about 50 km (solar radiation about 100 km): water bodies, cities and other local "
    "breeding conditions are invisible to the model.",
    "Genus-level models mix species with different ecologies.",
    "Maps average past years. They are not a weather-based forecast of the coming days.",
]


# ------------------------------------------------------------------------------------------------ study area
def _rings(geometry: dict) -> List[list]:
    polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    return [polygon for polygon in polygons]                # each polygon = [outer ring, hole, hole, ...]


def study_cells(countries_geojson: dict, codes: Sequence[str], cell_deg: float, bbox: Sequence[float]
                ) -> pd.DataFrame:
    """Grid cells inside `bbox` (lon_min, lat_min, lon_max, lat_max) whose centre lies in one of the countries
    (matched on the Natural Earth ADM0_A3 code)."""
    from matplotlib.path import Path as Polygon

    lon_min, lat_min, lon_max, lat_max = bbox
    lats = np.arange(lat_min + cell_deg / 2, lat_max, cell_deg)
    lons = np.arange(lon_min + cell_deg / 2, lon_max, cell_deg)
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    points = np.column_stack([grid_lon.ravel(), grid_lat.ravel()])
    country = np.full(len(points), "", dtype=object)
    found = set()
    for feature in countries_geojson["features"]:
        code = feature["properties"].get("ADM0_A3")
        if code not in codes:
            continue
        found.add(code)
        for polygon in _rings(feature["geometry"]):
            inside = Polygon(np.asarray(polygon[0], float)).contains_points(points)
            for hole in polygon[1:]:
                inside &= ~Polygon(np.asarray(hole, float)).contains_points(points)
            country[inside] = code
    missing = sorted(set(codes) - found)
    if missing:
        raise ValueError(f"countries not found in the map file: {missing}")
    keep = country != ""
    cells = pd.DataFrame({"decimalLatitude": points[keep, 1], "decimalLongitude": points[keep, 0],
                          "country": country[keep]})
    cells = filters.assign_cells(cells, cell_deg, "cell")
    return cells.rename(columns={"decimalLatitude": "lat", "decimalLongitude": "lon"}).reset_index(drop=True)


def coastline(land_geojson: dict, bbox: Sequence[float], decimals: int = 2) -> List[list]:
    """Land outlines clipped (point-wise) to the box, for drawing only. No political borders."""
    lon_min, lat_min, lon_max, lat_max = bbox
    lines: List[list] = []
    for feature in land_geojson["features"]:
        for polygon in _rings(feature["geometry"]):
            current: list = []
            previous = None
            for lon, lat in polygon[0]:
                if lon_min - 1 <= lon <= lon_max + 1 and lat_min - 1 <= lat <= lat_max + 1:
                    point = [round(float(lon), decimals), round(float(lat), decimals)]
                    if point != previous:
                        current.append(point)
                        previous = point
                else:
                    if len(current) > 1:
                        lines.append(current)
                    current, previous = [], None
            if len(current) > 1:
                lines.append(current)
    return lines


def load_geojson(url: str, cache_dir: Path) -> dict:
    path = Path(cache_dir) / url.rsplit("/", 1)[-1]
    if not path.is_file():
        answer = requests.get(url, headers={"User-Agent": climate.USER_AGENT}, timeout=120)
        answer.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(answer.content)
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ data
def fetch_occurrences(cfg: dict, cache_dir: Path) -> pd.DataFrame:
    """All Culicidae records of the training countries from the GBIF search API (snapshot without DOI)."""
    g = cfg["gbif"]
    checklist = g["checklist_key_col_xr"]
    key = gbif.match_taxon("Culicidae", checklist, cache_dir)["key"]
    return gbif.fetch_records(key, g["study_region"]["training_countries"], checklist, cache_dir=cache_dir,
                              year_max=cfg["prediction"]["last_year"])


class ClimateStore(MappingABC):
    """cell id -> daily climate, read from the cache only when asked (keeps memory small)."""

    def __init__(self, cells: pd.DataFrame, start: str, end: str, cache_dir: Path):
        self.start, self.end, self.cache_dir = start, end, Path(cache_dir)
        self.where = {c: (lat, lon) for c, lat, lon in cells[["cell", "lat", "lon"]].itertuples(index=False)}

    def path(self, cell: str) -> Path:
        return climate.cache_path(self.cache_dir, *self.where[cell], self.start, self.end)

    def __contains__(self, cell) -> bool:                    # without this, Mapping would read the file to answer
        return cell in self.where and self.path(cell).is_file()

    def __getitem__(self, cell: str) -> pd.DataFrame:
        if cell not in self:
            raise KeyError(cell)
        return climate.fetch_point(*self.where[cell], self.start, self.end, self.cache_dir)

    def __iter__(self):
        return (c for c in self.where if self.path(c).is_file())

    def __len__(self) -> int:
        return sum(1 for _ in iter(self))


def download_climate(store: ClimateStore, workers: int = 3) -> List[str]:
    """Download every missing cell (a few at a time, to be polite). Returns the cells that failed."""
    todo = [c for c in store.where if not store.path(c).is_file()]
    log.info("climate: %d cells wanted, %d already cached", len(store.where), len(store.where) - len(todo))
    failed: List[str] = []
    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(climate.fetch_point, *store.where[c], store.start, store.end, store.cache_dir): c
                for c in todo}
        for k, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as exc:                          # keep going; report at the end
                failed.append(jobs[job])
                log.warning("%s", exc)
            if k % 100 == 0 or k == len(todo):
                log.info("climate %d/%d (%.0f min)", k, len(todo), (time.time() - t0) / 60)
    return failed


def attach_features(frame: pd.DataFrame, store: ClimateStore, p: dict) -> pd.DataFrame:
    features = climate.climate_features_for(frame, store, p["windows_days"], p["min_window_coverage"])
    out = S.add_season(frame)
    return pd.concat([out, features], axis=1)


def map_grid(cells: pd.DataFrame, years: Sequence[int]) -> pd.DataFrame:
    """Every cell x the 15th of every month x every map year."""
    dates = pd.to_datetime([f"{y}-{m:02d}-15" for y in range(years[0], years[1] + 1) for m in range(1, 13)])
    grid = cells[["cell", "lat", "lon"]].merge(pd.DataFrame({"date": dates}), how="cross")
    grid["year"], grid["month"] = grid["date"].dt.year, grid["date"].dt.month
    return grid


# ------------------------------------------------------------------------------------------------ experiments
def run_experiments(units: pd.DataFrame, random_units: pd.DataFrame, modelled: Sequence[str], p: dict, block_deg: float,
                    seed: int, models: Sequence[str]) -> pd.DataFrame:
    """Every feature set and model with target-group background; the primary set and the location baseline again
    with random background."""
    rows = []
    sets = S.feature_sets(units)
    for genus in modelled:
        plan = [("target_group", units, name) for name in sets]
        swapped = pd.concat([units[units[f"has_{genus}"] == 1], random_units], ignore_index=True)
        plan += [("random", swapped, name) for name in (p["primary_feature_set"], "location_only")]
        for background, frame, name in plan:
            for model in models:
                for row in S.evaluate(frame, genus, sets[name], model, block_deg, p["spatial_folds"],
                                      p["temporal_test_share"], seed):
                    rows.append({"genus": genus, "background": background, "feature_set": name, "model": model, **row})
            log.info("%s | %s background | %s done", genus, background, name)
    return pd.DataFrame(rows)


def baseline_comparison(metrics: pd.DataFrame, chosen: Dict[str, str], primary: str) -> pd.DataFrame:
    """Does the climate model rank better than the two baselines? (target-group background, same model type)"""
    rows = []
    for genus, model in chosen.items():
        part = metrics[(metrics.genus == genus) & (metrics.model == model) & (metrics.background == "target_group")]
        for validation, block in part.groupby("validation"):
            auc = block.set_index("feature_set").pr_auc
            if primary in auc:
                rows.append({"genus": genus, "validation": validation, "prevalence": block.prevalence.iloc[0],
                             "climate_pr_auc": auc[primary], "month_only_pr_auc": auc.get("month_only", np.nan),
                             "location_only_pr_auc": auc.get("location_only", np.nan),
                             "beats_both_baselines": bool(auc[primary] > max(auc.get("month_only", 0),
                                                                            auc.get("location_only", 0)))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ outputs
def _round(values: pd.Series, digits: int = 3) -> list:
    return [None if pd.isna(v) else round(float(v), digits) for v in values]


def export_json(path: Path, cells: pd.DataFrame, maps: Dict[str, pd.DataFrame], info: Dict[str, Any],
                chosen: Dict[str, str], comparison: pd.DataFrame, sensitivity: Dict[str, float],
                not_modelled: Dict[str, str], lines: list, cell_deg: float) -> None:
    genera = {}
    order = cells["cell"].tolist()
    for genus, table in maps.items():
        months = {}
        for month, block in table.groupby("month"):
            block = block.set_index("cell").reindex(order)
            months[str(int(month))] = {k: _round(block[k]) for k in ("score", "spread", "extrapolated")}
        checks = comparison[comparison.genus == genus] if len(comparison) else comparison
        genera[genus] = {"model": chosen[genus], "months": months,
                         "validation": json.loads(checks.round(4).to_json(orient="records")),
                         "background_sensitivity_rank_correlation": sensitivity.get(genus)}
    payload = {"schema": 1, "info": info, "cell_deg": cell_deg,
               "cells": [[round(float(a), 3), round(float(b), 3), int(s)]
                         for a, b, s in cells[["lat", "lon", "sampled"]].itertuples(index=False)],
               "genera": genera, "not_modelled": not_modelled, "coastline": lines, "caveats": CAVEATS}
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def draw_maps(out: Path, cells: pd.DataFrame, maps: Dict[str, pd.DataFrame], lines: list, cell_deg: float) -> None:
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    for genus, table in maps.items():
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), layout="constrained")
        for ax, month, name in zip(axes, (1, 4, 7, 10), ("January", "April", "July", "October")):
            block = table[table.month == month].set_index("cell").reindex(cells["cell"])
            dots = ax.scatter(cells["lon"], cells["lat"], c=block["score"].to_numpy(), s=(cell_deg * 11) ** 2,
                              marker="s", cmap="viridis", vmin=0, vmax=max(0.05, float(table.score.quantile(0.99))))
            for line in lines:
                xy = np.asarray(line)
                ax.plot(xy[:, 0], xy[:, 1], color="#555555", linewidth=0.4)
            ax.set_xlim(cells.lon.min() - 1, cells.lon.max() + 1)
            ax.set_ylim(cells.lat.min() - 1, cells.lat.max() + 1)
            ax.set_aspect(1.25)
            ax.set_title(name)
        fig.colorbar(dots, ax=axes, shrink=0.8, label="relative suitability score")
        fig.suptitle(f"{genus}: relative environmental suitability (not presence, not abundance)")
        fig.savefig(out / f"map_{genus}.png", dpi=120)
        plt.close(fig)


def markdown_table(frame: pd.DataFrame) -> str:
    def text(v):
        return "" if v != v else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)]
    return "\n".join(lines + ["| " + " | ".join(text(v) for v in row) + " |" for row in frame.itertuples(index=False)])


def write_report(path: Path, info: Dict[str, Any], gate: pd.DataFrame, metrics: pd.DataFrame,
                 comparison: pd.DataFrame, importance: pd.DataFrame, chosen: Dict[str, str],
                 sensitivity: Dict[str, float]) -> None:
    """All numbers come from the tables of this run; nothing is typed by hand."""
    verdicts = []
    for genus in chosen:
        rows = comparison[comparison.genus == genus].to_dict("records") if len(comparison) else []
        v = verdict(rows, sensitivity.get(genus))
        verdicts.append({"genus": genus, "verdict": v["label"], "why": " ".join(v["reasons"])})
    parts = ["# Environmental suitability, first version",
             "## How far can each map be trusted?",
             "See prediction/reliability.py for the rule.", markdown_table(pd.DataFrame(verdicts)),
             "## What was used", markdown_table(pd.DataFrame({"item": list(info), "value": [str(v) for v in info.values()]})),
             "## Is there enough data per genus?", markdown_table(gate),
             "## Chosen model per genus",
             "XGBoost is chosen only if its mean PR-AUC (spatial blocks and later years) is at least the Random "
             "Forest's.", markdown_table(pd.DataFrame({"genus": list(chosen), "model": list(chosen.values())})),
             "## Does climate beat the baselines?",
             "PR-AUC of the chosen model. A model that does not beat `location_only` and `month_only` has mostly learnt "
             "where and when people record mosquitoes.",
             markdown_table(comparison) if len(comparison) else "No comparison available.",
             "## All validation results"]
    columns = ["feature_set", "background", "model", "validation", "presences", "prevalence", "roc_auc", "pr_auc",
               "brier", "brier_of_constant", "boyce"]
    for genus in chosen:
        part = metrics[metrics.genus == genus].sort_values(["background", "feature_set", "model", "validation"])
        parts += [f"### {genus}", markdown_table(part[columns])]
    parts += ["## Which variables the chosen models rely on",
              "Drop in held-out PR-AUC when one variable (all its time windows) is shuffled. Association, not cause.",
              markdown_table(importance.sort_values(["genus", "pr_auc_drop_mean"], ascending=[True, False]))
              if len(importance) else "Not computed.",
              "## Sensitivity to the background choice",
              "Rank correlation between the maps trained with target-group and with random background (1 = same "
              "ranking of places and months). Low values mean the map depends strongly on that choice.",
              markdown_table(pd.DataFrame({"genus": list(sensitivity), "rank_correlation": list(sensitivity.values())})),
              "## Limitations", "\n".join(f"- {c}" for c in CAVEATS),
              "## Data credit",
              "Occurrence records: GBIF.org search API (no DOI; make a GBIF download for anything published). Climate: "
              "NASA Langley Research Center POWER Project. Coastlines and country shapes: Natural Earth."]
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ main
def run(out_dir: Path, cache_dir: Path, cfg: Optional[dict] = None, records: Optional[pd.DataFrame] = None,
        cells: Optional[pd.DataFrame] = None, lines: Optional[list] = None, workers: int = 3,
        models: Sequence[str] = ("random_forest", "xgboost")) -> Dict[str, Any]:
    """The whole pipeline. `records`, `cells` and `lines` may be supplied (tests); otherwise they are downloaded."""
    cfg = cfg or load_config()
    p, g = cfg["prediction"], cfg["gbif"]
    cell_deg, block_deg, seed = cfg["grid"]["cell_deg"], cfg["grid"]["spatial_block_deg"], cfg["project"]["seed"]
    out_dir, cache_dir = Path(out_dir), Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = records if records is not None else fetch_occurrences(cfg, cache_dir / "gbif")
    quality, steps = filters.apply_quality_filters(raw, g, remove_areal=True)
    units = S.build_units(quality, cell_deg, p["first_year"], p["last_year"])
    if cells is None:
        countries = load_geojson(p["countries_geojson_url"], cache_dir / "map")
        codes = [p["natural_earth_codes"][c] for c in g["study_region"]["training_countries"]]
        cells = study_cells(countries, codes, cell_deg, p["bbox"])
    if lines is None:
        lines = coastline(load_geojson(p["land_geojson_url"], cache_dir / "map"), p["bbox"])
    lon_min, lat_min, lon_max, lat_max = p["bbox"]
    units = units[units.lon.between(lon_min, lon_max) & units.lat.between(lat_min, lat_max)].reset_index(drop=True)
    # coastal cells with records but with a centre at sea belong to the study area too
    extra = units.loc[~units.cell.isin(cells.cell), ["cell", "lat", "lon"]].drop_duplicates()
    cells = pd.concat([cells, extra], ignore_index=True).sort_values("cell").reset_index(drop=True)
    cells["sampled"] = cells.cell.isin(units.cell).astype(int)
    gate = S.gate(units, quality, g["gate"])
    gate.to_csv(out_dir / "gate.csv", index=False)
    modelled = gate.loc[gate.passes, "genus"].tolist()
    not_modelled = {r.genus: f"not enough data ({r.failing})" for r in gate[~gate.passes].itertuples()}
    log.info("records %d -> %d after filters; %d units in %d cells; modelled: %s", len(raw), len(quality), len(units),
             units.cell.nunique(), modelled)
    if not modelled:
        raise RuntimeError(f"no genus passes the data gate:\n{gate}")

    start = f"{p['first_year'] - 1}1001"                     # 90-day windows need the end of the previous year
    end = f"{p['last_year']}1231"
    store = ClimateStore(cells, start, end, cache_dir / "power")
    failed = download_climate(store, workers)
    if len(failed) > p["max_failed_climate_share"] * len(cells):
        raise RuntimeError(f"{len(failed)} of {len(cells)} climate downloads failed - run again to retry them")

    seeds_random = S.random_background(cells.cell, units, len(units), seed)
    units = attach_features(units, store, p)
    random_units = attach_features(seeds_random, store, p)
    units.to_csv(out_dir / "units.csv", index=False,
                 columns=["cell", "lat", "lon", "date", "year", "month", "n_records"] + [f"has_{x}" for x in S.GENERA])

    metrics = run_experiments(units, random_units, modelled, p, block_deg, seed, models)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    primary = p["primary_feature_set"]
    chosen = {genus: S.choose_model(metrics, genus, primary) if len(models) > 1 else models[0] for genus in modelled}
    comparison = baseline_comparison(metrics, chosen, primary)
    comparison.to_csv(out_dir / "baseline_comparison.csv", index=False)

    columns = S.feature_sets(units)[primary]
    importance = pd.concat([S.grouped_permutation_importance(units, genus, columns, chosen[genus], block_deg,
                                                             p["spatial_folds"], seed) for genus in modelled])
    importance.to_csv(out_dir / "importance.csv", index=False)

    grid = attach_features(map_grid(cells, p["map_years"]), store, p)
    maps: Dict[str, pd.DataFrame] = {}
    sensitivity: Dict[str, float] = {}
    for genus in modelled:
        members = S.ensemble(units, genus, columns, chosen[genus], block_deg, p["spatial_folds"], seed)
        maps[genus] = S.predict_map(members, grid, units, columns)
        swapped = pd.concat([units[units[f"has_{genus}"] == 1], random_units], ignore_index=True)
        other = S.predict_map(S.ensemble(swapped, genus, columns, chosen[genus], block_deg, p["spatial_folds"], seed),
                              grid, swapped, columns)
        sensitivity[genus] = round(float(maps[genus].score.rank().corr(other.score.rank())), 3)
        log.info("map done: %s", genus)
    pd.concat([m.assign(genus=genus) for genus, m in maps.items()]).to_csv(out_dir / "map_scores.csv", index=False)

    info = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gbif_records_returned": int(len(raw)), "records_after_quality_filters": int(len(quality)),
            "cell_month_units": int(len(units)), "cells_with_records": int(units.cell.nunique()),
            "study_cells": int(len(cells)), "climate_cells_failed": len(failed),
            "record_years": f"{p['first_year']}-{p['last_year']}",
            "map_years": f"{p['map_years'][0]}-{p['map_years'][1]}",
            "countries": ", ".join(g["study_region"]["training_countries"]),
            "grid": f"{cell_deg} degrees", "background": "target group (all Culicidae)"}
    export_json(out_dir / "suitability.json", cells, maps, info, chosen, comparison, sensitivity, not_modelled, lines,
                cell_deg)
    draw_maps(out_dir / "figures", cells, maps, lines, cell_deg)
    write_report(out_dir / "REPORT.md", info, gate, metrics, comparison, importance, chosen, sensitivity)
    card = {"name": "suitability_v1", "task": "relative environmental suitability per genus, 0.5 degree cell and month",
            "features": columns, "chosen_model": chosen, "settings": {**p, "seed": seed, "block_deg": block_deg},
            "filter_steps": dict(steps), "info": info, "not_modelled": not_modelled, "limitations": CAVEATS,
            "libraries": _versions()}
    (out_dir / "model_card.json").write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    return {"gate": gate, "metrics": metrics, "chosen": chosen, "comparison": comparison, "maps": maps,
            "sensitivity": sensitivity, "info": info}


def _versions() -> Dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in ("numpy", "pandas", "scikit-learn", "xgboost"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not installed"
    return out


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=repo_path("reports/environmental_evaluation/suitability_v1"))
    ap.add_argument("--cache", default=repo_path("data/raw/environment_cache"))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    result = run(Path(args.out), Path(args.cache), workers=args.workers)
    log.info("done. chosen models: %s", result["chosen"])


if __name__ == "__main__":
    main()
