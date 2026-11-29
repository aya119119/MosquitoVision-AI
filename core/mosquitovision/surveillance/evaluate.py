"""Temporal evaluation of the surveillance priority (Phase 1).

    python -m mosquitovision.surveillance.evaluate          # writes reports/surveillance_evaluation/priority_v1/

Design (chosen before looking at any result):
* Every input uses records up to `cutoff_year` only (a guard raises if a later record reaches the score).
* Label: a cell gets its FIRST record of the genus in `label_window` (2021-2023). Candidates: study cells without
  a record of the genus up to the cutoff.
* Two universes: all candidates, and "surveyed" candidates (some mosquito recorded both up to the cutoff and in the
  window). The second asks: where people kept looking, did the genus turn up where we ranked high? It reduces, but
  does not remove, the bias that records follow observers.
* Variants: the deployed engine, the engine without suitability, and single-indicator baselines; random ranking is
  the prevalence. Suitability enters only from a model trained on data up to the cutoff (suitability_eval_2020):
  suitability_v1 saw 2021-2025 records and is refused.
* Metrics: average precision (PR-AUC), share of new cells found in the top 5/10/20 %, with 95 % bootstrap
  intervals over cells; paired bootstrap of the engine minus nearby-evidence-only; per-region results; weight
  sensitivity (weights multiplied by random factors in [0.5, 1.5]).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..utils.config import load_config, repo_path
from . import coverage as C
from . import priority as P

REGIONS = {"ES": "Iberia", "PT": "Iberia", "FR": "France", "IT": "Italy", "MA": "North Africa", "DZ": "North Africa",
           "TN": "North Africa"}


class LeakageError(RuntimeError):
    pass


def labels(units: pd.DataFrame, genus: str, cutoff: int, window: List[int]) -> pd.Series:
    """Cells whose first record of the genus falls in the window (index: cell, value True)."""
    first = units[units[f"has_{genus}"] == 1].groupby("cell")["year"].min()
    return first[(first >= window[0]) & (first <= window[1])].astype(bool)


def regions(cells: pd.DataFrame, countries_json: Path) -> pd.Series:
    """Region of each cell centre from the dashboard's country outlines (cells centred at sea: 'coast/other')."""
    from matplotlib.path import Path as Polygon

    shapes = json.loads(Path(countries_json).read_text(encoding="utf-8"))
    pts = cells[["lon", "lat"]].to_numpy()
    out = np.full(len(cells), "coast/other", dtype=object)
    for c in shapes:
        inside = np.zeros(len(cells), bool)
        for ring in c["rings"]:
            inside |= Polygon(np.asarray(ring)).contains_points(pts)
        out[inside] = REGIONS[c["code"]]
    return pd.Series(out, index=cells["cell"].values)


def found_in_top(y: np.ndarray, s: np.ndarray, k: int) -> float:
    """Expected share of positives among the k best cells when tied scores are ordered at random."""
    if len(s) == 0 or y.sum() == 0:
        return float("nan")
    k = min(k, len(s))
    above = s > np.sort(s)[::-1][k - 1]
    tied = s == np.sort(s)[::-1][k - 1]
    take = k - above.sum()
    expected = y[above].sum() + (y[tied].mean() * take if tied.any() else 0.0)
    return float(expected / max(1, y.sum()))


def _metrics(y: np.ndarray, s: np.ndarray) -> Dict[str, float]:
    out = {"ap": float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else float("nan")}
    for share in (0.05, 0.10, 0.20):
        out[f"found_top{int(share * 100)}"] = found_in_top(y, s, max(1, int(round(share * len(y)))))
    return out


def _bootstrap(y: np.ndarray, scores: Dict[str, np.ndarray], n: int, seed: int) -> Dict[str, Dict[str, List[float]]]:
    rng = np.random.default_rng(seed)
    draws: Dict[str, Dict[str, list]] = {k: {"ap": [], "found_top10": []} for k in scores}
    diff: List[float] = []
    diff_s: List[float] = []
    diff_c: List[float] = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if not 0 < y[i].sum() < len(i):
            continue
        m = {k: _metrics(y[i], s[i]) for k, s in scores.items()}
        for k in scores:
            draws[k]["ap"].append(m[k]["ap"])
            draws[k]["found_top10"].append(m[k]["found_top10"])
        if "engine" in m and "nearby_only" in m:
            diff.append(m["engine"]["ap"] - m["nearby_only"]["ap"])
        if "with_coverage_gap" in m and "nearby_only" in m:
            diff_c.append(m["with_coverage_gap"]["ap"] - m["nearby_only"]["ap"])
        if "engine_with_suitability" in m:
            diff_s.append(m["engine_with_suitability"]["ap"] - m["engine"]["ap"])
    ci = {k: {m: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for m, v in d.items()} for k, d in draws.items()}
    if diff:
        ci["engine_minus_nearby_ap"] = {"mean": [float(np.mean(diff))],
                                        "ci95": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]}
    if diff_c:
        ci["coverage_gap_effect_ap"] = {"mean": [float(np.mean(diff_c))],
                                        "ci95": [float(np.quantile(diff_c, 0.025)), float(np.quantile(diff_c, 0.975))]}
    if diff_s:
        ci["suitability_gain_ap"] = {"mean": [float(np.mean(diff_s))],
                                     "ci95": [float(np.quantile(diff_s, 0.025)), float(np.quantile(diff_s, 0.975))]}
    return ci


def variant_scores(cells, past, genus, cutoff, settings, suitability) -> Dict[str, pd.DataFrame]:
    """The deployed engine (config weights) and the alternatives it is compared with."""
    w = settings["weights"]
    plans = {"engine": dict(w),
             "nearby_only": {"nearby_evidence": 1.0, "coverage_gap": 0.0, "suitability": 0.0},
             "coverage_gap_only": {"nearby_evidence": 0.0, "coverage_gap": 1.0, "suitability": 0.0},
             # the original equal-weight design, kept so the coverage-gap decision stays reproducible
             "with_coverage_gap": {"nearby_evidence": 1.0, "coverage_gap": 1.0, "suitability": 0.0}}
    if suitability is not None and genus in settings["suitability_genera"]:
        plans["engine_with_suitability"] = {**w, "suitability": 1.0}
        plans["suitability_only"] = {"nearby_evidence": 0.0, "coverage_gap": 0.0, "suitability": 1.0}
    out = {}
    for name, weights in plans.items():
        t = P.prioritise(cells, past, genus, cutoff, settings, suitability=suitability, weights=weights)
        if (past["year"] > cutoff).any() or t.attrs["as_of_year"] != cutoff:
            raise LeakageError("a record after the cutoff reached the score")
        out[name] = t.set_index("cell")
    return out


def _deployed(t: pd.DataFrame) -> pd.Series:
    """The engine as shown to users: cells it calls 'insufficient information' are not ranked (placed last)."""
    return t["score"].where(t["status"] == "ranked", -1.0)


def evaluate_genus(cells, units, genus, settings, suitability=None, regions_of=None, cutoff=None,
                   window=None) -> Dict[str, Any]:
    ev = settings["evaluation"]
    cutoff = ev["cutoff_year"] if cutoff is None else cutoff
    window = ev["label_window"] if window is None else window
    past = units[units["year"] <= cutoff]
    known = set(past.loc[past[f"has_{genus}"] == 1, "cell"])
    candidates = cells[~cells["cell"].isin(known)]["cell"]
    new = labels(units, genus, cutoff, window)
    sampled_before = set(past["cell"])
    sampled_window = set(units[units["year"].between(window[0], window[1])]["cell"])
    universes = {"all_candidates": candidates,
                 "surveyed_before_and_during": candidates[candidates.isin(sampled_before & sampled_window)]}
    result: Dict[str, Any] = {"genus": genus, "cutoff_year": cutoff, "label_window": window,
                              "positives_all": int(candidates.isin(new.index).sum())}
    if result["positives_all"] < ev["min_positives"]:
        result.update(status="not_evaluated", reason=f"only {result['positives_all']} cells had a first {genus} record "
                      f"in {window[0]}-{window[1]} (minimum {ev['min_positives']}); the ranking is shown but untested")
        return result

    variants = variant_scores(cells, past, genus, cutoff, settings, suitability)
    result["status"], result["variants"] = "evaluated", list(variants)
    result["suitability_used"] = settings["weights"].get("suitability", 0) > 0 and "suitability_only" in variants
    result["suitability_tested"] = "suitability_only" in variants
    result["universes"] = {}
    for uname, uni in universes.items():
        y = uni.isin(new.index).to_numpy().astype(int)
        if len(y) == 0 or not 0 < y.sum() < len(y):
            result["universes"][uname] = {"cells": int(len(y)), "positives": int(y.sum()),
                                          "note": "no positives or no negatives: not evaluated"}
            continue
        scores = {"engine": _deployed(variants["engine"]).reindex(uni).to_numpy()}
        scores.update({k: variants[k]["score"].reindex(uni).to_numpy() for k in variants if k != "engine"})
        rows = {k: _metrics(y, s) for k, s in scores.items()}
        rows["random"] = {"ap": float(y.mean()), "found_top5": 0.05, "found_top10": 0.10, "found_top20": 0.20}
        block = {"cells": int(len(y)), "positives": int(y.sum()), "prevalence": float(y.mean()), "metrics": rows,
                 "ci95": _bootstrap(y, scores, ev["bootstrap"], ev["seed"])}
        if regions_of is not None:
            reg = {}
            for name, ids in regions_of.reindex(uni).groupby(regions_of.reindex(uni).values).groups.items():
                mask = uni.isin(ids).to_numpy()
                if y[mask].sum() >= 10 and y[mask].sum() < mask.sum():
                    reg[name] = {"cells": int(mask.sum()), "positives": int(y[mask].sum()),
                                 **{k: _metrics(y[mask], s[mask])["ap"] for k, s in scores.items()},
                                 "random": float(y[mask].mean())}
                else:
                    reg[name] = {"cells": int(mask.sum()), "positives": int(y[mask].sum()), "note": "too few to evaluate"}
            block["regions_ap"] = reg
        result["universes"][uname] = block

    # weight sensitivity of the deployed engine (all candidates)
    rng = np.random.default_rng(ev["seed"])
    base = _deployed(variants["engine"]).reindex(candidates)
    y = candidates.isin(new.index).to_numpy().astype(int)
    k = max(1, int(round(0.1 * len(base))))
    top = set(base.sort_values(ascending=False).index[:k])
    corr, overlap, aps = [], [], []
    for _ in range(ev["sensitivity_draws"]):
        w = {n: v * rng.uniform(0.5, 1.5) for n, v in settings["weights"].items()}
        if settings["weights"].get("suitability", 0) == 0:
            w["suitability"] = 0.0
        t = _deployed(P.prioritise(cells, past, genus, cutoff, settings, suitability=suitability, weights=w)
                      .set_index("cell")).reindex(candidates)
        corr.append(float(base.rank().corr(t.rank())))
        overlap.append(len(top & set(t.sort_values(ascending=False).index[:k])) / k)
        aps.append(float(average_precision_score(y, t.to_numpy())))
    q = lambda v: [float(np.min(v)), float(np.median(v)), float(np.max(v))]
    result["weight_sensitivity"] = {"draws": len(corr), "rank_correlation_min_median_max": q(corr),
                                    "top10_overlap_min_median_max": q(overlap), "ap_min_median_max": q(aps)}
    return result


def report(results: Dict[str, Any], path: Path) -> None:
    names = {"engine": "Engine (as deployed)", "engine_with_suitability": "Engine + suitability (candidate)",
             "nearby_only": "Nearby evidence only", "coverage_gap_only": "Coverage gap only",
             "with_coverage_gap": "Nearby + coverage gap (original design)",
             "suitability_only": "Suitability only", "random": "Random ranking"}
    lines = ["# Surveillance priority: temporal evaluation (Phase 1)", "",
             "Inputs use records up to the cutoff year only; the label is a cell's first record of the genus in the "
             "label window. Records follow observers, so these numbers measure how well the ranking anticipated where "
             "the genus was REPORTED next, not where it truly appeared. Generated by "
             "`python -m mosquitovision.surveillance.evaluate`; nothing here is typed by hand.", ""]
    for genus, r in results["genera"].items():
        lines.append(f"## {genus}")
        if r["status"] != "evaluated":
            lines += [f"Not evaluated: {r['reason']}.", ""]
            continue
        lines.append(f"Cutoff {r['cutoff_year']}, label window {r['label_window'][0]}-{r['label_window'][1]}. "
                     f"Suitability in the deployed score: {'yes' if r['suitability_used'] else 'no'}; tested as a "
                     f"candidate: {'yes (suitability_eval_2020)' if r['suitability_tested'] else 'not yet (needs notebook 06)'}.")
        for uname, b in r["universes"].items():
            if "metrics" not in b:
                lines += ["", f"### {uname.replace('_', ' ')}: {b['cells']} cells - {b['note']}"]
                continue
            lines += ["", f"### {uname.replace('_', ' ')}: {b['cells']} cells, {b['positives']} new ({b['prevalence']:.1%})", "",
                      "| Ranking | PR-AUC (95 % CI) | Found in top 5 % | top 10 % (95 % CI) | top 20 % |", "|---|---|---|---|---|"]
            for k, m in b["metrics"].items():
                ci = b["ci95"].get(k, {})
                ap_ci = f" ({ci['ap'][0]:.3f}-{ci['ap'][1]:.3f})" if "ap" in ci else ""
                t10 = f" ({ci['found_top10'][0]:.0%}-{ci['found_top10'][1]:.0%})" if "found_top10" in ci else ""
                lines.append(f"| {names.get(k, k)} | {m['ap']:.3f}{ap_ci} | {m['found_top5']:.0%} | {m['found_top10']:.0%}{t10} | {m['found_top20']:.0%} |")
            s_gain = b["ci95"].get("suitability_gain_ap")
            if s_gain:
                lines.append(f"\nAdding suitability_eval_2020 to the engine, PR-AUC: {s_gain['mean'][0]:+.3f} (95 % CI "
                             f"{s_gain['ci95'][0]:+.3f} to {s_gain['ci95'][1]:+.3f}). Rule: enters the score only if "
                             "the whole interval is above 0.")
            d = b["ci95"].get("engine_minus_nearby_ap")
            if d:
                lines.append(f"\nEngine minus nearby-evidence-only, PR-AUC: {d['mean'][0]:+.3f} (95 % CI {d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}).")
            if "regions_ap" in b:
                lines += ["", "| Region | cells | new | engine PR-AUC | nearby only | random |", "|---|---|---|---|---|---|"]
                for reg, v in b["regions_ap"].items():
                    lines.append(f"| {reg} | {v['cells']} | {v['positives']} | " + (f"{v['engine']:.3f} | {v['nearby_only']:.3f} | {v['random']:.3f} |"
                                 if "engine" in v else f"{v.get('note')} | | |"))
        s = r["weight_sensitivity"]
        lines += ["", f"Weight sensitivity ({s['draws']} draws, weights x 0.5-1.5): rank correlation with the default "
                  f"min/median/max {s['rank_correlation_min_median_max'][0]:.2f}/{s['rank_correlation_min_median_max'][1]:.2f}/"
                  f"{s['rank_correlation_min_median_max'][2]:.2f}; top-10 % overlap {s['top10_overlap_min_median_max'][0]:.0%}/"
                  f"{s['top10_overlap_min_median_max'][1]:.0%}/{s['top10_overlap_min_median_max'][2]:.0%}; PR-AUC "
                  f"{s['ap_min_median_max'][0]:.3f}/{s['ap_min_median_max'][1]:.3f}/{s['ap_min_median_max'][2]:.3f}.", ""]
    if results.get("development"):
        lines += ["## Development period (used for design decisions)", ""]
        for genus, r in results["development"].items():
            if r["status"] != "evaluated":
                lines += [f"- {genus}: not evaluated ({r['reason']}).", ""]
                continue
            b = r["universes"]["all_candidates"]
            if "metrics" not in b:
                lines += [f"- {genus}: {b['note']}.", ""]
                continue
            m = b["metrics"]
            d = b["ci95"].get("coverage_gap_effect_ap", {})
            lines.append(f"- {genus}, cutoff {r['cutoff_year']}, labels {r['label_window'][0]}-{r['label_window'][1]}: "
                         f"{b['positives']} new of {b['cells']}. PR-AUC engine {m['engine']['ap']:.3f}, nearby only "
                         f"{m['nearby_only']['ap']:.3f}, coverage gap only {m['coverage_gap_only']['ap']:.3f}, random "
                         f"{m['random']['ap']:.3f}" + (f"; adding coverage gap {d['mean'][0]:+.3f} (95 % CI "
                         f"{d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})." if d else "."))
        lines.append("")
    lines += ["## Limitations", "",
              "- Records follow observers (citizen-science growth after 2020): the label is new REPORTING of the genus.",
              "- 0.5 degree cells (about 50 km): priorities are regional, not trap locations.",
              "- Weights are untested defaults; the sensitivity analysis shows how much they matter.",
              "- No platform observation has been expert-verified yet, so none is part of this evaluation.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(out_dir: Path, suitability_eval: Optional[Path] = None) -> Dict[str, Any]:
    cfg = load_config()
    settings = cfg["surveillance"]
    units = C.load_units(repo_path(settings["units_csv"]))
    cells = C.load_cells(repo_path(settings["cells_json"]))
    suit = None
    if suitability_eval is not None and Path(suitability_eval).is_file():
        payload = json.loads(Path(suitability_eval).read_text(encoding="utf-8"))
        trained_to = int(payload["info"]["training_last_year"])
        if trained_to > settings["evaluation"]["cutoff_year"]:
            raise LeakageError(f"suitability model trained up to {trained_to}, after the cutoff")
        suit = P.suitability_table(payload, "Aedes", cells)
    reg = regions(cells, repo_path("frontend/public/geo/countries.json"))
    results = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "settings": settings, "inputs_hash": P.inputs_hash(units[["cell", "year", "has_Aedes", "has_Anopheles", "has_Culex"]], settings),
               "suitability_eval": str(suitability_eval) if suit is not None else None,
               "genera": {g: evaluate_genus(cells, units, g, settings, suit if g == "Aedes" else None, reg)
                          for g in C.GENERA}}
    dev = settings["evaluation"].get("development")
    if dev:                                   # earlier period used to make design decisions (no suitability: none
        results["development"] = {g: evaluate_genus(cells, units, g, settings, None, reg, dev["cutoff_year"],
                                                    dev["label_window"]) for g in C.GENERA}   # trained up to 2017)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    report(results, out_dir / "REPORT.md")
    return results


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(repo_path("reports/surveillance_evaluation/priority_v1")))
    ap.add_argument("--suitability-eval", default=str(repo_path(
        "reports/environmental_evaluation/suitability_eval_2020/suitability_eval.json")))
    args = ap.parse_args(argv)
    run(Path(args.out), Path(args.suitability_eval))
    print((Path(args.out) / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
