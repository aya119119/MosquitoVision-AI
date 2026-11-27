"""Relative environmental suitability from presence-only records (Random Forest and XGBoost).

The question the models answer
------------------------------
GBIF tells us where and when somebody RECORDED a mosquito. It never tells us where there was none. So we compare:

* presence   - a grid cell and month with at least one record of the genus;
* background - a cell and month where somebody recorded SOME mosquito (any Culicidae) but not this genus
               ("target-group background": both classes share the same observers' habits), or, as a sensitivity
               check, random places and dates ("random background").

A score near 1 therefore means "the conditions resemble those of records of this genus more than those of the
background". It is NOT the probability that the mosquito is present, and it says nothing about abundance or disease.

Validation never uses random splits: neighbouring cells and consecutive months look alike, so a random split would
reward memorising places. We hold out whole spatial blocks, and separately the most recent years.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from ..environmental.climate import season_features
from ..environmental.filters import assign_cells, cell_bounds

log = logging.getLogger(__name__)

GENERA = ("Aedes", "Anopheles", "Culex")
HISTORY_COLUMN = "past_records_nearby"
NOT_CLIMATE = {"cell", "date", "year", "month", "n_records", "lat", "lon", "season_sin", "season_cos", "block",
               "background_type", HISTORY_COLUMN} | {f"has_{g}" for g in GENERA}


# ------------------------------------------------------------------------------------------------ units
def record_dates(records: pd.DataFrame) -> pd.DataFrame:
    """Add `date` (day precision when GBIF gives it, otherwise the 15th) and `day_known`; drop records without
    year or month."""
    r = records[records["year"].notna() & records["month"].notna()].copy()
    day = pd.to_numeric(r["eventDate"].astype(str).str.extract(r"^\d{4}-\d{2}-(\d{2})(?!.*/)")[0], errors="coerce")
    r["day_known"] = day.notna()
    r["date"] = pd.to_datetime(pd.DataFrame({"year": r["year"].astype(int), "month": r["month"].astype(int),
                                             "day": day.fillna(15).astype(int)}), errors="coerce")
    return r[r["date"].notna()].reset_index(drop=True)


def cell_centres(cells: Sequence[str]) -> pd.DataFrame:
    bounds = [cell_bounds(c) for c in cells]
    return pd.DataFrame({"cell": list(cells), "lat": [(b[0] + b[1]) / 2 for b in bounds],
                         "lon": [(b[2] + b[3]) / 2 for b in bounds]})


def build_units(records: pd.DataFrame, cell_deg: float, first_year: int, last_year: int) -> pd.DataFrame:
    """One row per (cell, year, month) with any mosquito record: the unit of analysis.

    Many records of one cell and month count once, so a single enthusiastic observer cannot dominate. The unit's
    date is the earliest record of ANY mosquito in it - the same rule for presence and background rows.
    """
    r = record_dates(records)
    r = r[(r["year"] >= first_year) & (r["year"] <= last_year)]
    r = assign_cells(r, cell_deg, "cell")
    keys = ["cell", "year", "month"]
    units = r.groupby(keys).agg(date=("date", "min"), n_records=("date", "size")).reset_index()
    for genus in GENERA:
        present = r[r["genus"] == genus][keys].drop_duplicates().assign(**{f"has_{genus}": 1})
        units = units.merge(present, on=keys, how="left")
        units[f"has_{genus}"] = units[f"has_{genus}"].fillna(0).astype("int8")
    units = units.merge(cell_centres(units["cell"].unique()), on="cell", how="left")
    units["background_type"] = "target_group"
    units[["year", "month"]] = units[["year", "month"]].astype(int)
    return units.reset_index(drop=True)


def random_background(cells: Sequence[str], units: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """`n` random (cell, date) rows: cells drawn uniformly from the study area, years drawn like the records'
    years, days drawn uniformly within the year."""
    rng = np.random.default_rng(seed)
    years = rng.choice(units["year"].to_numpy(), size=n)
    day = rng.integers(0, 365, size=n)
    date = pd.to_datetime(years.astype(str), format="%Y") + pd.to_timedelta(day, unit="D")
    out = pd.DataFrame({"cell": rng.choice(np.asarray(list(cells), dtype=object), size=n), "date": date})
    out["year"], out["month"] = out["date"].dt.year, out["date"].dt.month
    out["n_records"] = 0
    for genus in GENERA:
        out[f"has_{genus}"] = np.int8(0)
    out = out.merge(cell_centres(out["cell"].unique()), on="cell", how="left")
    out["background_type"] = "random"
    return out


def add_season(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([frame.reset_index(drop=True), season_features(frame["date"])], axis=1)


# ------------------------------------------------------------------------------------------------ features
def climate_columns(frame: pd.DataFrame) -> List[str]:
    return [c for c in frame.columns if c not in NOT_CLIMATE]


def feature_sets(frame: pd.DataFrame) -> Dict[str, List[str]]:
    """The comparisons of the research plan. `month_only` and `location_only` are baselines: if climate does not
    beat them, the model has learnt when and where people look, not what mosquitoes need."""
    climate, season = climate_columns(frame), ["season_sin", "season_cos"]
    return {"month_only": season,
            "location_only": ["lat", "lon"],
            "climate": climate,
            "climate_season": climate + season,
            "climate_season_location": climate + season + ["lat", "lon"],
            "climate_season_history": climate + season + [HISTORY_COLUMN]}


def history_counts(train: pd.DataFrame, query: pd.DataFrame, genus: str) -> np.ndarray:
    """log(1 + number of TRAINING presences in the 3x3 neighbouring cells in years before the query row's year).

    Only training rows are counted, so a held-out block or year never describes itself.
    """
    seen: Dict[Tuple[int, int], List[int]] = {}
    for cell, year in train.loc[train[f"has_{genus}"] == 1, ["cell", "year"]].itertuples(index=False):
        _, row, col = cell.split(":")
        seen.setdefault((int(row), int(col)), []).append(int(year))
    years = {k: np.sort(v) for k, v in seen.items()}
    out = np.zeros(len(query), dtype="float32")
    for i, (cell, year) in enumerate(query[["cell", "year"]].itertuples(index=False)):
        _, row, col = cell.split(":")
        total = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                v = years.get((int(row) + dr, int(col) + dc))
                if v is not None:
                    total += int(np.searchsorted(v, year, side="left"))
        out[i] = np.log1p(total)
    return out


def spatial_blocks(frame: pd.DataFrame, block_deg: float) -> np.ndarray:
    row = np.floor(frame["lat"].to_numpy() / block_deg).astype(int)
    col = np.floor(frame["lon"].to_numpy() / block_deg).astype(int)
    return np.array([f"{r}:{c}" for r, c in zip(row, col)])


# ------------------------------------------------------------------------------------------------ models and metrics
def make_model(name: str, seed: int):
    """Fixed, moderately regularised settings. They are not tuned on the test folds."""
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt", n_jobs=-1,
                                      random_state=seed)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8,
                             colsample_bytree=0.8, reg_lambda=1.0, eval_metric="logloss", n_jobs=-1,
                             random_state=seed)
    raise ValueError(f"unknown model {name!r}")


def boyce_index(presence: np.ndarray, background: np.ndarray, windows: int = 101, width: float = 0.1) -> float:
    """Continuous Boyce index: do higher scores contain relatively more presences? 1 = yes, 0 = random, <0 = worse.

    It needs no absences, which suits presence-background data.
    """
    lo, hi = float(min(presence.min(), background.min())), float(max(presence.max(), background.max()))
    if hi - lo < 1e-9:
        return float("nan")
    size = width * (hi - lo)
    mids, ratios = [], []
    for start in np.linspace(lo, hi - size, windows):
        in_b = np.mean((background >= start) & (background <= start + size))
        if in_b > 0:
            mids.append(start)
            ratios.append(np.mean((presence >= start) & (presence <= start + size)) / in_b)
    if len(set(ratios)) < 2:
        return float("nan")
    return float(pd.Series(mids).rank().corr(pd.Series(ratios).rank()))


def score_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    both = 0 < y.sum() < len(y)
    return {"n": int(len(y)), "presences": int(y.sum()), "prevalence": float(y.mean()),
            "roc_auc": float(roc_auc_score(y, p)) if both else np.nan,
            "pr_auc": float(average_precision_score(y, p)) if both else np.nan,
            "brier": float(brier_score_loss(y, p)),
            "brier_of_constant": float(y.mean() * (1 - y.mean())),
            "boyce": boyce_index(p[y == 1], p[y == 0]) if both else np.nan}


def spatial_folds(frame: pd.DataFrame, block_deg: float, folds: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    blocks = spatial_blocks(frame, block_deg)
    n = min(folds, len(np.unique(blocks)))
    if n < 2:
        raise ValueError("not enough spatial blocks for cross-validation")
    return list(GroupKFold(n_splits=n).split(frame, groups=blocks))


def temporal_fold(frame: pd.DataFrame, y: np.ndarray, test_share: float
                  ) -> Tuple[Optional[int], np.ndarray, np.ndarray]:
    """Train on years <= cut, test on later years; cut is chosen so about `test_share` of presences are later."""
    if y.sum() == 0:
        return None, np.array([], int), np.array([], int)
    years = frame["year"].to_numpy()
    cut = int(np.quantile(years[y == 1], 1 - test_share, method="lower"))
    if cut >= years[y == 1].max():                 # the latest year holds more than test_share: test that year
        cut = int(years[y == 1].max()) - 1
    return cut, np.flatnonzero(years <= cut), np.flatnonzero(years > cut)


def _matrix(train: pd.DataFrame, query: pd.DataFrame, columns: Sequence[str], genus: str
            ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Feature matrices; the history feature is computed from the training rows of this fold only."""
    a, b = train.copy(), query.copy()
    if HISTORY_COLUMN in columns:
        a[HISTORY_COLUMN] = history_counts(train, train, genus)
        b[HISTORY_COLUMN] = history_counts(train, query, genus)
    return a[list(columns)], b[list(columns)]


def evaluate(frame: pd.DataFrame, genus: str, columns: Sequence[str], model: str, block_deg: float, folds: int,
             test_share: float, seed: int) -> List[Dict[str, float]]:
    """Metrics of one (genus, feature set, model) under spatial-block CV and under a temporal holdout."""
    y = frame[f"has_{genus}"].to_numpy().astype(int)
    rows = []
    oof = np.full(len(frame), np.nan)
    fold_auc, fold_ap = [], []
    for train_idx, test_idx in spatial_folds(frame, block_deg, folds):
        if y[train_idx].sum() == 0 or y[train_idx].sum() == len(train_idx):
            continue
        xa, xb = _matrix(frame.iloc[train_idx], frame.iloc[test_idx], columns, genus)
        fitted = make_model(model, seed).fit(xa, y[train_idx])
        oof[test_idx] = fitted.predict_proba(xb)[:, 1]
        m = score_metrics(y[test_idx], oof[test_idx])
        fold_auc.append(m["roc_auc"])
        fold_ap.append(m["pr_auc"])
    done = ~np.isnan(oof)
    if done.any():
        rows.append({"validation": "spatial_blocks", **score_metrics(y[done], oof[done]),
                     "roc_auc_fold_min": float(np.nanmin(fold_auc)), "roc_auc_fold_max": float(np.nanmax(fold_auc)),
                     "pr_auc_fold_mean": float(np.nanmean(fold_ap))})
    cut, train_idx, test_idx = temporal_fold(frame, y, test_share)
    if cut is not None and len(test_idx) and 0 < y[train_idx].sum() < len(train_idx):
        xa, xb = _matrix(frame.iloc[train_idx], frame.iloc[test_idx], columns, genus)
        fitted = make_model(model, seed).fit(xa, y[train_idx])
        rows.append({"validation": f"years_after_{cut}",
                     **score_metrics(y[test_idx], fitted.predict_proba(xb)[:, 1])})
    return rows


def choose_model(metrics: pd.DataFrame, genus: str, feature_set: str = "climate_season",
                 background: str = "target_group") -> str:
    """XGBoost is used only if its mean PR-AUC over the spatial and temporal validations is at least that of the
    Random Forest; otherwise the Random Forest is used."""
    part = metrics[(metrics.genus == genus) & (metrics.feature_set == feature_set) & (metrics.background == background)]
    mean = part.groupby("model").pr_auc.mean()
    if "xgboost" in mean and ("random_forest" not in mean or mean["xgboost"] >= mean["random_forest"]):
        return "xgboost"
    return "random_forest"


def group_of(column: str) -> str:
    """'T2M_mean30' -> 'T2M'; 'season_sin' -> 'season'."""
    if column.startswith("season_"):
        return "season"
    for suffix in ("_mean", "_sum", "_change"):
        if suffix in column:
            return column.rsplit(suffix, 1)[0]
    return column


def grouped_permutation_importance(frame: pd.DataFrame, genus: str, columns: Sequence[str], model: str,
                                   block_deg: float, folds: int, seed: int, repeats: int = 5) -> pd.DataFrame:
    """Drop in held-out PR-AUC when all columns of one variable are shuffled together (spatial folds).

    Shows what the model relies on. It is not evidence that the variable causes mosquito occurrence.
    """
    rng = np.random.default_rng(seed)
    y = frame[f"has_{genus}"].to_numpy().astype(int)
    drops: Dict[str, List[float]] = {}
    for train_idx, test_idx in spatial_folds(frame, block_deg, folds):
        if not (0 < y[train_idx].sum() < len(train_idx) and 0 < y[test_idx].sum() < len(test_idx)):
            continue
        xa, xb = _matrix(frame.iloc[train_idx], frame.iloc[test_idx], columns, genus)
        fitted = make_model(model, seed).fit(xa, y[train_idx])
        base = average_precision_score(y[test_idx], fitted.predict_proba(xb)[:, 1])
        for group in sorted({group_of(c) for c in columns}):
            cols = [c for c in columns if group_of(c) == group]
            for _ in range(repeats):
                shuffled = xb.copy()
                shuffled[cols] = shuffled[cols].to_numpy()[rng.permutation(len(shuffled))]
                drops.setdefault(group, []).append(
                    base - average_precision_score(y[test_idx], fitted.predict_proba(shuffled)[:, 1]))
    return pd.DataFrame([{"genus": genus, "variable": g, "pr_auc_drop_mean": float(np.mean(v)),
                          "pr_auc_drop_std": float(np.std(v))} for g, v in drops.items()],
                        columns=["genus", "variable", "pr_auc_drop_mean", "pr_auc_drop_std"])


def ensemble(frame: pd.DataFrame, genus: str, columns: Sequence[str], model: str, block_deg: float, folds: int,
             seed: int) -> list:
    """One model per spatial fold (each leaves a different region out). Their disagreement is the map's spread."""
    y = frame[f"has_{genus}"].to_numpy().astype(int)
    members = []
    for train_idx, _ in spatial_folds(frame, block_deg, folds):
        if 0 < y[train_idx].sum() < len(train_idx):
            members.append(make_model(model, seed).fit(frame.iloc[train_idx][list(columns)], y[train_idx]))
    return members


def predict_map(members: list, grid: pd.DataFrame, train: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Score every (cell, month) row of `grid` (several years per cell and month are averaged).

    Returns cell, month, score (mean over members and years), spread (standard deviation between members) and
    extrapolated (share of climate values outside the range seen in training).
    """
    x = grid[list(columns)]
    each = np.stack([m.predict_proba(x)[:, 1] for m in members])          # (members, rows)
    climate = [c for c in columns if group_of(c) != "season"]
    low, high = train[climate].min(), train[climate].max()
    outside = ((grid[climate] < low) | (grid[climate] > high)).mean(axis=1)
    out = grid[["cell", "month"]].copy()
    for k in range(len(members)):
        out[f"m{k}"] = each[k]
    out["extrapolated"] = outside.to_numpy()
    # cells whose climate is entirely missing get no score at all, rather than a made-up one
    out.loc[grid[climate].isna().all(axis=1).to_numpy(), [f"m{k}" for k in range(len(members))]] = np.nan
    mean = out.groupby(["cell", "month"], sort=True).mean()
    scores = mean[[f"m{k}" for k in range(len(members))]]
    return pd.DataFrame({"score": scores.mean(axis=1), "spread": scores.std(axis=1, ddof=0),
                         "extrapolated": mean["extrapolated"]}).reset_index()


def gate(units: pd.DataFrame, records: pd.DataFrame, thresholds: Mapping[str, int]) -> pd.DataFrame:
    """Is there enough data to model each genus at all? Thresholds come from config.yaml (heuristics)."""
    rows = []
    for genus in GENERA:
        u = units[units[f"has_{genus}"] == 1]
        values = {"min_records": int((records["genus"] == genus).sum()), "min_cells": int(u["cell"].nunique()),
                  "min_years": int(u["year"].nunique()), "min_months": int(u["month"].nunique())}
        failing = [k for k, v in values.items() if v < thresholds[k]]
        rows.append({"genus": genus, **{k.replace("min_", ""): v for k, v in values.items()},
                     "presence_units": int(len(u)), "passes": not failing, "failing": ",".join(failing) or "-"})
    return pd.DataFrame(rows)
