"""Render the computed tables of the GBIF audit as Markdown (no numbers are typed by hand).

Run after run_gbif_audit.py:   python reports/dataset_audit/gbif/build_report.py
Writes report_tables.md in this folder; PRELIMINARY_GBIF_AUDIT.md embeds those tables verbatim.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, List, Optional

import pandas as pd

log = logging.getLogger("gbif_report")
OUT = Path(__file__).resolve().parent


def md_table(df: pd.DataFrame, columns: Optional[Iterable[str]] = None) -> str:
    """Minimal Markdown table (the 'tabulate' package is not a project dependency)."""
    df = df[list(columns)] if columns is not None else df
    def fmt(v) -> str:
        if isinstance(v, float):
            return f"{v:.3f}".rstrip("0").rstrip(".") if v == v else ""
        return str(v).replace("|", "/")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def sections() -> List[str]:
    """One Markdown block per table, with a heading naming the CSV it came from."""
    s = json.loads((OUT / "audit_summary.json").read_text(encoding="utf-8"))
    grid = s["grid_cell_deg"]
    tax = pd.read_csv(OUT / "taxonomy_keys.csv")
    api = pd.read_csv(OUT / "api_counts.csv")
    steps = pd.read_csv(OUT / "filter_steps.csv")
    met = pd.read_csv(OUT / "metrics.csv")
    top = pd.read_csv(OUT / "top_datasets.csv")
    gate = pd.read_csv(OUT / "gate.csv")
    share = pd.read_csv(OUT / "areal_share.csv")
    ctry = pd.read_csv(OUT / "country_mix.csv")
    out = []
    out.append("### Taxonomy keys (taxonomy_keys.csv)\n\n" + md_table(
        tax, ["query_name", "checklist", "key", "name", "rank", "status", "matchType", "confidence"]))
    out.append("### Server-side counts vs. records derived from the Culicidae pull (api_counts.csv)\n\n" + md_table(
        api, ["taxon", "region", "taxonKey", "api_count", "derived_from_pull", "difference"]))
    out.append("### Share of areal-status (ECDC VectorDistributionStatus) records before filtering (areal_share.csv)\n\n"
               + md_table(share))
    out.append("### Records removed at each filter step (filter_steps.csv)\n\n" + md_table(steps))
    cols = ["taxon", "region", "records", f"cells_{grid:g}deg", "cells_0.25deg", "distinct_years", "distinct_months",
            "share_with_month", "share_with_uncertainty", "n_datasets", "n_cc_by_nc"]
    for stage in ["api_filtered", "areal_removed", "quality_filtered", "areal_status_only"]:
        out.append(f"### Coverage, stage `{stage}` (metrics.csv)\n\n" + md_table(met[met.stage == stage], cols))
    q = met[met.stage == "quality_filtered"]
    out.append("### basisOfRecord and licence mix, stage `quality_filtered` (metrics.csv)\n\n"
               + md_table(q, ["taxon", "region", "basisOfRecord_mix", "licence_mix"]))
    out.append("### basisOfRecord and licence mix, stage `api_filtered` (metrics.csv)\n\n"
               + md_table(met[met.stage == "api_filtered"], ["taxon", "region", "basisOfRecord_mix", "licence_mix"]))
    gate_cols = [c for c in gate.columns if not c.startswith("pass_")]
    out.append("### Gate (gate.csv; stage `quality_filtered`)\n\n" + md_table(gate, gate_cols)
               + f"\n\n**Decision computed by the script: `{s['gate_decision']}`**")
    for region in ["MA", "training_region"]:
        for stage in ["api_filtered", "quality_filtered"]:
            t = top[(top.stage == stage) & (top.region == region) & top.taxon.isin(["Aedes", "Anopheles", "Culex"])]
            out.append(f"### Top 10 datasets, {region}, stage `{stage}` (top_datasets.csv)\n\n" + md_table(
                t, ["taxon", "rank", "datasetTitle", "datasetKey", "records", "share", "is_areal_status"]))
    c = ctry[ctry.stage == "quality_filtered"].pivot_table(index="taxon", columns="countryCode", values="records",
                                                         fill_value=0).astype(int).reset_index()
    out.append("### Country mix in the training region, stage `quality_filtered` (country_mix.csv)\n\n" + md_table(c))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    (OUT / "report_tables.md").write_text("\n\n".join(sections()) + "\n", encoding="utf-8")
    log.info("wrote %s", OUT / "report_tables.md")


if __name__ == "__main__":
    main()
