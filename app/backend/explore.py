"""Data for the Explore page: historical GBIF records per map cell, model drivers, and live NASA POWER weather.

Every value is labelled with what it is:
  * "historical record"   - GBIF occurrence records (presence only; no record is not absence)
  * "weather data"        - NASA POWER daily values: modelled/satellite estimates for a ~50 km cell, NOT a station
  * "climate normal"      - NASA POWER monthly climatology over the period it states
  * "general knowledge"   - textbook mosquito ecology, worded as general context, never as a measurement
No weather forecast is connected; the answer says so instead of guessing.
"""
from __future__ import annotations

import calendar
import csv
import json
import math
import os
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from fastapi import APIRouter, HTTPException, Query

router = APIRouter(prefix="/api/explore", tags=["explore"])
POWER = "https://power.larc.nasa.gov/api/temporal"
USER_AGENT = "mosquitovision-research-client/0.1 (python-requests; academic, non-commercial)"
DAILY = ("T2M", "T2M_MIN", "T2M_MAX", "PRECTOTCORR", "RH2M", "WS2M")
NORMAL = ("T2M", "PRECTOTCORR", "RH2M", "WS2M")
NAMES = {"T2M": "Mean temperature", "T2M_MIN": "Night-time (minimum) temperature",
         "T2M_MAX": "Daytime (maximum) temperature", "PRECTOTCORR": "Rainfall", "RH2M": "Relative humidity",
         "WS2M": "Wind speed", "ALLSKY_SFC_SW_DWN": "Sunlight (solar radiation)", "season": "Time of year"}
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def _root() -> Path:
    configured = os.environ.get("MV_RESULTS_ROOT")
    if configured:
        return Path(configured)
    from mosquitovision.utils.config import repo_path

    return repo_path(".")


def _suitability_dir() -> Path:
    return _root() / "reports/environmental_evaluation/suitability_v1"


def _cache_dir() -> Path:
    return Path(os.environ.get("MV_WEATHER_CACHE", str(_root() / "data/raw/environment_cache/live")))


# ------------------------------------------------------------------------------------------------ records, drivers
@router.get("/context")
def context() -> Dict[str, Any]:
    """GBIF records per 0.5 degree cell (from the run's units.csv) and what each genus model relies on."""
    units = _suitability_dir() / "units.csv"
    if not units.is_file():
        raise HTTPException(status_code=404, detail="No suitability results yet. Run notebook 03.")
    cells: Dict[str, Dict[str, Any]] = {}
    with units.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c = cells.setdefault(r["cell"], {"lat": float(r["lat"]), "lon": float(r["lon"]), "cell_months": 0,
                                             "records": 0, "Aedes": 0, "Anopheles": 0, "Culex": 0,
                                             "first_year": 9999, "last_year": 0})
            c["cell_months"] += 1
            c["records"] += int(r["n_records"])
            for genus in ("Aedes", "Anopheles", "Culex"):
                c[genus] += int(r[f"has_{genus}"])
            c["first_year"] = min(c["first_year"], int(r["year"]))
            c["last_year"] = max(c["last_year"], int(r["year"]))
    drivers: Dict[str, List[Dict[str, Any]]] = {}
    importance = _suitability_dir() / "importance.csv"
    if importance.is_file():
        with importance.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                drivers.setdefault(r["genus"], []).append({"variable": r["variable"],
                                                           "name": NAMES.get(r["variable"], r["variable"]),
                                                           "pr_auc_drop": round(float(r["pr_auc_drop_mean"]), 4)})
        for rows in drivers.values():
            rows.sort(key=lambda x: -x["pr_auc_drop"])
    return {"records": list(cells.values()), "drivers": drivers,
            "records_note": "GBIF occurrence records 2000-2025 after quality filters, counted as cell-months "
                            "(several records of one cell and month count once). No record does not mean absent."}


# ------------------------------------------------------------------------------------------------ weather
def _get(url: str, params: Dict[str, str], cache: Path) -> Dict[str, Any]:
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    for attempt in range(3):
        try:
            answer = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=45)
            if answer.status_code == 200:
                data = answer.json()
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(data), encoding="utf-8")
                return data
            if answer.status_code not in (429, 500, 502, 503, 504):
                break
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    raise HTTPException(status_code=502, detail="NASA POWER did not answer. Try again in a minute.")


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 1) if values else None


def summarise_daily(parameter: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Last 7 and 30 days with data (NASA POWER lags a few days; missing days are -999 and are skipped)."""
    days = sorted(d for d, v in parameter["T2M"].items() if v > -998)
    if not days:
        return {"last_date": None, "windows": {}}
    last = days[-1]
    windows = {}
    for n in (7, 30):
        chosen = days[-n:]
        row: Dict[str, Any] = {"days": len(chosen), "from": chosen[0], "to": last}
        for p in DAILY:
            values = [parameter[p][d] for d in chosen if parameter[p].get(d, -999) > -998]
            row[p] = round(sum(values), 1) if p == "PRECTOTCORR" else _mean(values)
        row["rain_days"] = sum(1 for d in chosen if parameter["PRECTOTCORR"].get(d, -999) >= 1.0)
        windows[str(n)] = row
    return {"last_date": last, "windows": windows}


def explain(weather: Dict[str, Any], normal: Dict[str, Any]) -> List[Dict[str, str]]:
    """Plain-language reading of the weather numbers. Comparisons use this cell's own normal for the month; the
    ecological sentences are general background, not measurements, and carry no invented thresholds."""
    w = weather["windows"].get("30")
    if not w or not normal:
        return []
    month = normal["month_name"]
    out = []
    t, t0 = w["T2M"], normal["T2M"]
    if t is not None and t0 is not None:
        d = round(t - t0, 1)
        trend = "warmer than" if d > 0.5 else "cooler than" if d < -0.5 else "close to"
        out.append({"factor": "Temperature", "basis": "weather data + general knowledge",
                    "text": f"The last 30 days averaged {t} °C, {trend} the usual {t0} °C for {month}"
                            f"{f' ({d:+} °C)' if trend != 'close to' else ''}. Mosquitoes cannot control their body "
                            "temperature: warmth generally speeds up larval development and biting, cold slows both, "
                            "and extreme heat shortens adult life."})
    r, r0 = w["PRECTOTCORR"], normal["PRECTOTCORR_month"]
    if r is not None and r0 is not None:
        ratio = r / r0 if r0 > 0 else math.inf
        trend = "wetter than" if ratio > 1.25 else "drier than" if ratio < 0.75 else "close to"
        out.append({"factor": "Recent rainfall", "basis": "weather data + general knowledge",
                    "text": f"{r} mm fell in the last 30 days ({w['rain_days']} days with at least 1 mm), {trend} "
                            f"a usual {month} total of about {r0} mm. Rain can fill puddles, containers and ditches "
                            "where larvae develop; very heavy rain can also flush breeding sites away, and some "
                            "species breed mainly in water stored by people, independent of rain."})
    h, h0 = w["RH2M"], normal["RH2M"]
    if h is not None and h0 is not None:
        trend = "more humid than" if h - h0 > 5 else "drier air than" if h - h0 < -5 else "close to"
        out.append({"factor": "Humidity", "basis": "weather data + general knowledge",
                    "text": f"Relative humidity averaged {h} % ({trend} the usual {h0} %). Humid air generally "
                            "helps adult mosquitoes survive longer; dry air shortens their life."})
    v = w["WS2M"]
    if v is not None:
        out.append({"factor": "Wind", "basis": "weather data + general knowledge",
                    "text": f"Wind at 2 m averaged {v} m/s. Mosquitoes are weak fliers and are generally less "
                            "active in strong wind."})
    return out


@router.get("/weather")
def weather(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)) -> Dict[str, Any]:
    """Recent daily weather and the climate normal for one point (cached per day and location)."""
    lat, lon = round(lat, 2), round(lon, 2)
    today = date.today()
    start, end = (today - timedelta(days=60)).strftime("%Y%m%d"), (today - timedelta(days=1)).strftime("%Y%m%d")
    common = {"community": "AG", "latitude": f"{lat}", "longitude": f"{lon}", "format": "JSON"}
    daily = _get(f"{POWER}/daily/point", {**common, "parameters": ",".join(DAILY), "start": start, "end": end},
                 _cache_dir() / f"daily_{lat:+.2f}_{lon:+.2f}_{end}.json")
    clim = _get(f"{POWER}/climatology/point", {**common, "parameters": ",".join(NORMAL)},
                _cache_dir() / f"normal_{lat:+.2f}_{lon:+.2f}.json")
    observed = summarise_daily(daily["properties"]["parameter"])
    normal: Dict[str, Any] = {}
    if observed["last_date"]:
        month = int(observed["last_date"][4:6])
        values = clim["properties"]["parameter"]
        key = MONTHS[month - 1]
        days_in_month = calendar.monthrange(int(observed["last_date"][:4]), month)[1]
        normal = {"month": month, "month_name": calendar.month_name[month],
                  "period": clim.get("header", {}).get("range", "NASA POWER climatology"),
                  "T2M": round(values["T2M"][key], 1), "RH2M": round(values["RH2M"][key], 1),
                  "WS2M": round(values["WS2M"][key], 1),
                  "PRECTOTCORR_month": round(values["PRECTOTCORR"][key] * days_in_month, 1)}
    return {"location": {"lat": lat, "lon": lon},
            "observed": {**observed, "type": "weather data",
                         "source": "NASA POWER daily (MERRA-2 based estimates for a cell of about 50 km; not a "
                                   "weather station). The latest days appear with a delay of a few days."},
            "normal": {**normal, "type": "climate normal"},
            "explanations": explain(observed, normal),
            "forecast": None,
            "forecast_note": "No weather forecast is connected to MosquitoVision, so nothing here predicts the "
                             "coming days."}
