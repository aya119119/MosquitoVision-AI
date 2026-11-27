"""Preliminary GBIF occurrence audit (Phase 1, environmental track).

Run from the repository root:   python reports/dataset_audit/gbif/run_gbif_audit.py
The first run pulls ~230 pages from the GBIF search API (cached under data/raw/gbif_occurrences/); later runs are
offline and reproduce exactly the same numbers from the cache.

Outputs (this folder): taxonomy_keys.csv, api_counts.csv, filter_steps.csv, metrics.csv, top_datasets.csv,
licence_mix.csv, country_mix.csv, gate.csv, audit_summary.json, fig_map.png, fig_records_per_year.png,
fig_records_per_month.png. The report PRELIMINARY_GBIF_AUDIT.md is written separately and cites these files.

PRELIMINARY - search API, no DOI. Presence-only data: no record != absence.
"""
from __future__ import annotations

import gzip
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")   # file output only, no window
import matplotlib.pyplot as plt
import pandas as pd

from mosquitovision.environmental import filters as F
from mosquitovision.environmental import gbif
from mosquitovision.utils.config import load_config

log = logging.getLogger("gbif_audit")
OUT = Path(__file__).resolve().parent
GENERA = ["Aedes", "Anopheles", "Culex"]
TARGET_GROUP = "Culicidae"                 # all mosquitoes: proxy for sampling effort (target-group background)
COMPARISON_CELL_DEG = 0.25                 # finer grid, reported only for comparison with config grid.cell_deg
YEAR_MAX = 2026                            # pull date 2026-11-27; fixed so the cache key does not change on 1 Jan
FACETS_FOR_FALLBACK = ["year", "month", "datasetKey", "basisOfRecord", "license", "country"]


# ------------------------------------------------------------------------------------------------ helpers
def licence_code(url: Optional[str]) -> str:
    """'http://creativecommons.org/licenses/by-nc/4.0/legalcode' -> 'CC_BY_NC_4_0' (GBIF facet style)."""
    if not url:
        return "UNSPECIFIED"
    if "publicdomain/zero" in url:
        return "CC0_1_0"
    m = re.search(r"licenses/([a-z-]+)/(\d)\.(\d)", url)
    return f"CC_{m.group(1).upper().replace('-', '_')}_{m.group(2)}_{m.group(3)}" if m else url


def metrics(df: pd.DataFrame, grid_deg: float) -> Dict[str, Any]:
    """Coverage numbers of one table (one genus x region x stage)."""
    n = len(df)
    has_xy = df["decimalLatitude"].notna() & df["decimalLongitude"].notna()
    xy = df[has_xy]
    lic = df["license"].map(licence_code)
    return {
        "records": n,
        f"cells_{grid_deg:g}deg": F.assign_cells(xy, grid_deg, "c")["c"].nunique() if len(xy) else 0,
        f"cells_{COMPARISON_CELL_DEG:g}deg": F.assign_cells(xy, COMPARISON_CELL_DEG, "c")["c"].nunique() if len(xy) else 0,
        "distinct_years": int(df["year"].nunique()),
        "distinct_months": int(df["month"].nunique()),
        "share_with_month": round(df["month"].notna().mean(), 3) if n else None,
        "share_with_uncertainty": round(df["coordinateUncertaintyInMeters"].notna().mean(), 3) if n else None,
        "n_datasets": int(df["datasetKey"].nunique()),
        "n_cc_by_nc": int(lic.str.startswith("CC_BY_NC").sum()),
        "basisOfRecord_mix": json.dumps(df["basisOfRecord"].value_counts().to_dict()),
        "licence_mix": json.dumps(lic.value_counts().to_dict()),
    }


def pull_target_group(taxon_key: str, countries: List[str], ck: str) -> pd.DataFrame:
    """All Culicidae records of the training region; on the offset cap, stop and tell the caller to use facets."""
    try:
        return gbif.fetch_records(taxon_key, countries, ck, year_max=YEAR_MAX)
    except gbif.OffsetCapError as exc:
        log.error("%s - falling back to facets for this part", exc)
        raise


def facet_fallback(params: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    """Aggregates without records, used only if a pull exceeds the offset cap."""
    return {f: gbif.facet_counts(params, f) for f in FACETS_FOR_FALLBACK}


def cache_time_range(cache_dir: Path) -> Dict[str, str]:
    """Earliest and latest live-fetch timestamps stored in the cache (= the real date/time of the pull)."""
    stamps = []
    for p in cache_dir.glob("*.json.gz"):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            stamps.append(json.load(f)["fetched_utc"])
    return {"first_fetch_utc": min(stamps), "last_fetch_utc": max(stamps), "cached_requests": len(stamps)}


# ------------------------------------------------------------------------------------------------ gate
def gate_rows(metric_df: pd.DataFrame, gate: Dict[str, int], grid_deg: float) -> pd.DataFrame:
    """One row per genus x region: value, threshold and pass flag per criterion, plus the failing list."""
    crit = {"records": "min_records", f"cells_{grid_deg:g}deg": "min_cells", "distinct_years": "min_years",
            "distinct_months": "min_months"}
    rows = []
    sub = metric_df[(metric_df.stage == "quality_filtered") & metric_df.taxon.isin(GENERA)]
    for _, r in sub.iterrows():
        row = {"taxon": r.taxon, "region": r.region}
        failing = []
        for col, key in crit.items():
            ok = r[col] >= gate[key]
            row[f"{col} (>= {gate[key]})"] = int(r[col])
            row[f"pass_{key}"] = bool(ok)
            if not ok:
                failing.append(key)
        row["passes_all"] = not failing
        row["failing_criteria"] = ",".join(failing) or "-"
        rows.append(row)
    return pd.DataFrame(rows)


def gate_decision(g: pd.DataFrame) -> str:
    """GO-Morocco if every genus passes in Morocco; else GO-regional-training if every genus passes in the
    training region; else PIVOT."""
    def all_pass(region: str) -> bool:
        part = g[g.region == region]
        return len(part) == len(GENERA) and bool(part.passes_all.all())
    if all_pass("MA"):
        return "GO-Morocco"
    if all_pass("training_region"):
        return "GO-regional-training"
    return "PIVOT"


# ------------------------------------------------------------------------------------------------ figures
GENUS_MARKER = {"Aedes": "o", "Anopheles": "s", "Culex": "D"}   # shape as a second channel besides colour


def _style(ax) -> None:
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_map(points: pd.DataFrame, areal: pd.DataFrame, colours: Dict[str, str], path: Path) -> None:
    """Scatter in lon/lat; point records as filled markers, areal-status centroids as black-edged crosses."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, region, title in ((axes[0], None, "Training region (MA, DZ, TN, ES, PT, FR, IT)"), (axes[1], "MA", "Morocco")):
        for genus in GENERA:
            p = points[points.genus == genus]
            a = areal[areal.genus == genus]
            if region:
                p, a = p[p.countryCode == region], a[a.countryCode == region]
            ax.scatter(p.decimalLongitude, p.decimalLatitude, s=6, alpha=0.5, c=colours[genus],
                       marker=GENUS_MARKER[genus], linewidths=0, label=f"{genus} point records (n={len(p)})")
            ax.scatter(a.decimalLongitude, a.decimalLatitude, s=28, c=colours[genus], marker="x", linewidths=1.2,
                       label=f"{genus} areal-status centroids (n={len(a)})")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("longitude (deg)")
        ax.set_ylabel("latitude (deg)")
        ax.set_aspect("equal", adjustable="datalim")
        _style(ax)
        ax.legend(fontsize=7, loc="lower left" if region else "upper right", frameon=False, markerscale=1.5)
    fig.suptitle("GBIF PRESENT records 1981-2026, after quality filters (PRELIMINARY, search API; no basemap)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_time(points: pd.DataFrame, field: str, colours: Dict[str, str], path: Path) -> None:
    """Records per year or per calendar month, one line per genus, Morocco and training region side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    xs = list(range(1981, YEAR_MAX + 1)) if field == "year" else list(range(1, 13))
    for ax, (region, title) in zip(axes, (("MA", "Morocco"), (None, "Training region"))):
        sub = points if region is None else points[points.countryCode == region]
        for genus in GENERA:
            counts = sub[sub.genus == genus][field].dropna().astype(int).value_counts().reindex(xs, fill_value=0)
            ax.plot(xs, counts.values, color=colours[genus], linewidth=2, marker=GENUS_MARKER[genus],
                    markersize=4 if field == "year" else 6, label=genus)
        ax.set_title(f"{title}: point records per {field}", loc="left", fontsize=11)
        ax.set_xlabel(field)
        ax.set_ylabel("records (log scale)" if region is None else "records")
        if region is None:
            ax.set_yscale("symlog", linthresh=10)
        if field == "month":
            ax.set_xticks(xs)
        _style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.005, "Point records after quality filters; areal-status records excluded (their eventDate is a "
             "publication date). Counts reflect reporting effort, not mosquito abundance. PRELIMINARY.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    g_cfg = cfg["gbif"]
    ck = g_cfg["checklist_key_col_xr"]
    grid_deg = cfg["grid"]["cell_deg"]
    countries = g_cfg["study_region"]["training_countries"]
    focus = g_cfg["study_region"]["focus_country"]
    colours = cfg["project"]["genus_colours"]
    cache_dir = gbif.default_cache_dir()
    summary: Dict[str, Any] = {"checklist_key_col_xr": ck, "grid_cell_deg": grid_deg, "training_countries": countries}

    # 1. taxonomy keys (COL XR = the keys we query with; Backbone only recorded for comparison)
    tax_rows = []
    for name in GENERA + [TARGET_GROUP]:
        for label, key in (("COL_XR", ck), ("Backbone", g_cfg["checklist_key_backbone"])):
            m = gbif.match_taxon(name, key)
            tax_rows.append({"query_name": name, "checklist": label, "checklistKey": key, **m})
    tax = pd.DataFrame(tax_rows)
    tax.to_csv(OUT / "taxonomy_keys.csv", index=False)
    keys = {r["query_name"]: r["key"] for r in tax_rows if r["checklist"] == "COL_XR"}

    # 2. server-side counts per taxon x region (also used to verify the genus split of the Culicidae pull)
    regions = {focus: [focus], "training_region": countries}
    count_rows, urls = [], {}
    for name in GENERA + [TARGET_GROUP]:
        for region, ctry in regions.items():
            params = gbif.build_occurrence_params(keys[name], ctry, ck, year_max=YEAR_MAX)
            urls[f"{name}|{region}"] = gbif.request_url("/v1/occurrence/search", {**params, "limit": 0})
            count_rows.append({"taxon": name, "region": region, "taxonKey": keys[name],
                               "api_count": gbif.count_occurrences(params), "url_limit0": urls[f"{name}|{region}"]})
    api_counts = pd.DataFrame(count_rows)

    # 3. one record pull: all Culicidae in the training region (Morocco and each genus are subsets of it)
    tg_params = gbif.build_occurrence_params(keys[TARGET_GROUP], countries, ck, year_max=YEAR_MAX)
    summary["record_pull_url"] = gbif.request_url("/v1/occurrence/search", tg_params) + "&limit=300&offset=<0,300,...>"
    try:
        raw = pull_target_group(keys[TARGET_GROUP], countries, ck)
    except gbif.OffsetCapError as exc:
        summary["offset_cap_exceeded"] = exc.count
        summary["facet_fallback"] = facet_fallback(tg_params)
        (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return
    summary["offset_cap_exceeded"] = False
    raw["is_areal_status"] = F.is_areal_status(raw, g_cfg["areal_status_datasets"])

    def subset(df: pd.DataFrame, taxon: str, region: str) -> pd.DataFrame:
        out = df if taxon == TARGET_GROUP else df[df.genus == taxon]
        return out if region == "training_region" else out[out.countryCode == region]

    api_counts["derived_from_pull"] = [len(subset(raw, r.taxon, r.region)) for r in api_counts.itertuples()]
    api_counts["difference"] = api_counts.derived_from_pull - api_counts.api_count
    api_counts.to_csv(OUT / "api_counts.csv", index=False)

    # 4. stages: as returned by the API -> areal-status removed -> quality filters
    no_areal, n_areal = F.remove_areal_status(raw, g_cfg["areal_status_datasets"])
    quality, steps = F.apply_quality_filters(raw, g_cfg, remove_areal=True)
    areal_only = raw[raw.is_areal_status]
    areal_xy, _ = F.drop_missing_coords(areal_only)
    stages = {"api_filtered": raw, "areal_removed": no_areal, "quality_filtered": quality, "areal_status_only": areal_only}

    step_rows = []
    for region in regions:
        for taxon in GENERA + [TARGET_GROUP]:
            d = subset(raw, taxon, region)
            _, st = F.apply_quality_filters(d, g_cfg, remove_areal=True)
            step_rows.append({"taxon": taxon, "region": region, "start": len(d), **dict(st),
                              "end": len(d) - sum(n for _, n in st)})
    pd.DataFrame(step_rows).to_csv(OUT / "filter_steps.csv", index=False)

    met_rows, top_rows, lic_rows, ctry_rows = [], [], [], []
    for stage, sdf in stages.items():
        for region in regions:
            for taxon in GENERA + [TARGET_GROUP]:
                d = subset(sdf, taxon, region)
                met_rows.append({"stage": stage, "taxon": taxon, "region": region, **metrics(d, grid_deg)})
                for rank, (dk, n) in enumerate(d.datasetKey.value_counts().head(10).items(), 1):
                    top_rows.append({"stage": stage, "taxon": taxon, "region": region, "rank": rank,
                                     "datasetKey": dk, "records": int(n), "share": round(n / len(d), 3),
                                     "is_areal_status": dk in g_cfg["areal_status_datasets"]})
                for code, n in d.license.map(licence_code).value_counts().items():
                    lic_rows.append({"stage": stage, "taxon": taxon, "region": region, "licence": code, "records": int(n)})
                if region == "training_region":
                    for c, n in d.countryCode.value_counts().items():
                        ctry_rows.append({"stage": stage, "taxon": taxon, "countryCode": c, "records": int(n)})
    met = pd.DataFrame(met_rows)
    met.to_csv(OUT / "metrics.csv", index=False)
    top = pd.DataFrame(top_rows)
    titles = {k: gbif.dataset_title(k) for k in sorted(top.datasetKey.unique())}
    top.insert(top.columns.get_loc("datasetKey") + 1, "datasetTitle", top.datasetKey.map(titles))
    top.to_csv(OUT / "top_datasets.csv", index=False)
    pd.DataFrame(lic_rows).to_csv(OUT / "licence_mix.csv", index=False)
    pd.DataFrame(ctry_rows).to_csv(OUT / "country_mix.csv", index=False)

    # 5. gate
    gate = gate_rows(met, g_cfg["gate"], grid_deg)
    gate.to_csv(OUT / "gate.csv", index=False)
    summary["gate_decision"] = gate_decision(gate)
    summary["gate_thresholds"] = g_cfg["gate"]

    # 6. areal-status share in the API-filtered records (checks the '~41%' statement)
    share_rows = []
    for region in regions:
        for taxon in GENERA + [TARGET_GROUP, "three_genera"]:
            d = raw[raw.genus.isin(GENERA)] if taxon == "three_genera" else raw[raw.genus == taxon] if taxon != TARGET_GROUP else raw
            d = d if region == "training_region" else d[d.countryCode == region]
            share_rows.append({"taxon": taxon, "region": region, "records": len(d),
                               "areal_status_records": int(d.is_areal_status.sum()),
                               "areal_share": round(d.is_areal_status.mean(), 3) if len(d) else None})
    pd.DataFrame(share_rows).to_csv(OUT / "areal_share.csv", index=False)

    # 7. figures
    fig_map(quality, areal_xy, colours, OUT / "fig_map.png")
    fig_time(quality, "year", colours, OUT / "fig_records_per_year.png")
    fig_time(quality, "month", colours, OUT / "fig_records_per_month.png")

    summary.update({"n_raw_records": len(raw), "n_areal_status_records": n_areal,
                    "occurrenceStatus_values_returned": raw.occurrenceStatus.value_counts().to_dict(),
                    "global_filter_steps": dict(steps), "query_urls_limit0": urls,
                    **cache_time_range(cache_dir)})
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("gate decision: %s", summary["gate_decision"])


if __name__ == "__main__":
    main()
