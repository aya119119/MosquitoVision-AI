"""Small, polite GBIF API client for occurrence records (presence-only data).

What it does
------------
* ``match_taxon``      - name -> taxon key in a pinned checklist (GBIF v2 species match; v1 is deprecated).
* ``search_occurrences`` - generator over occurrence records, 300 per page, every page cached on disk.
* ``facet_counts``     - counts per value of one field (no records transferred: ``limit=0``).
* ``fetch_records``    - one taxon x list of countries -> tidy pandas DataFrame.

Why a disk cache: the same query is re-run while the audit is developed; caching keeps us polite to a free
public service and makes the numbers reproducible offline. The cache key is the endpoint plus the sorted
request parameters, so a different filter can never be served a stale answer of another query.

The search API gives a snapshot WITHOUT a DOI. Anything published must come from a GBIF download.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd
import requests

from mosquitovision.utils.config import load_config, repo_path

log = logging.getLogger(__name__)

# --- API limits (GBIF documentation, verified 2026-11-27) and politeness settings ----------------------------
PAGE_LIMIT = 300                 # max records per occurrence/search page
OFFSET_CAP = 100_000             # the search API refuses offsets beyond this: larger pulls need a download
MIN_REQUEST_INTERVAL_S = 0.5     # not in config.yaml: wait at least this long between two live requests
MAX_RETRIES = 5                  # not in config.yaml: attempts for 429 / 5xx / network errors
BACKOFF_BASE_S = 1.0             # waits 1, 2, 4, 8 s ... between retries
REQUEST_TIMEOUT_S = 60
# A generic client name: GBIF asks automated clients to identify themselves, but no personal data is sent.
USER_AGENT = "mosquitovision-research-client/0.1 (python-requests; academic, non-commercial)"
RETRY_STATUS = {429, 500, 502, 503, 504}
PARTITION_MAX_RECORDS = 3000     # not in config.yaml: keep every sub-query's offsets shallow (see partition_params)
DEFAULT_CACHE_SUBDIR = "gbif_occurrences"   # under config paths.raw (git-ignored)

ParamValue = Union[str, int, float, bool]
Params = Union[Mapping[str, Union[ParamValue, Sequence[ParamValue]]], Sequence[Tuple[str, ParamValue]]]

_last_request_time = 0.0         # module-level clock for the rate limit (one process = one client)


class OffsetCapError(RuntimeError):
    """Raised when a query matches more records than the search API can page through."""

    def __init__(self, count: int):
        super().__init__(f"query matches {count} records > offset cap {OFFSET_CAP}; use facets or a GBIF download")
        self.count = count


# --------------------------------------------------------------------------------------------------------------
# Parameters, cache, HTTP
# --------------------------------------------------------------------------------------------------------------
def _to_str(value: ParamValue) -> str:
    """GBIF expects lowercase 'true'/'false'; Python's str(True) would send 'True'."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def normalise_params(params: Params) -> List[Tuple[str, str]]:
    """Turn a dict (list values = repeated keys, e.g. several countries) or a list of pairs into sorted pairs.

    Sorting makes the cache key independent of the order in which the caller wrote the parameters.
    """
    items = params.items() if isinstance(params, Mapping) else params
    pairs: List[Tuple[str, str]] = []
    for key, value in items:
        if isinstance(value, (list, tuple, set)):
            pairs.extend((key, _to_str(v)) for v in value)
        elif value is not None:
            pairs.append((key, _to_str(value)))
    return sorted(pairs)


def cache_key(url: str, params: Params) -> str:
    """Stable file name for one request: sha256 of the URL and the normalised parameters."""
    payload = json.dumps([url, normalise_params(params)], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def default_cache_dir() -> Path:
    """<repo>/<paths.raw>/gbif_occurrences, the git-ignored cache folder."""
    return repo_path(load_config()["paths"]["raw"]) / DEFAULT_CACHE_SUBDIR


def _rate_limit() -> None:
    """Sleep so that two live requests are at least MIN_REQUEST_INTERVAL_S apart."""
    global _last_request_time
    wait = MIN_REQUEST_INTERVAL_S - (time.monotonic() - _last_request_time)
    if wait > 0:
        time.sleep(wait)
    _last_request_time = time.monotonic()


def _http_get(url: str, params: List[Tuple[str, str]]) -> Dict[str, Any]:
    """GET with rate limit and exponential backoff on 429, 5xx and network errors."""
    for attempt in range(MAX_RETRIES):
        _rate_limit()
        try:
            resp = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_S)
        except (requests.ConnectionError, requests.Timeout) as exc:
            log.warning("network error %s (attempt %d/%d)", exc, attempt + 1, MAX_RETRIES)
        else:
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code not in RETRY_STATUS:
                resp.raise_for_status()   # 4xx other than 429 = our mistake; retrying will not help
            log.warning("HTTP %d from %s (attempt %d/%d)", resp.status_code, url, attempt + 1, MAX_RETRIES)
        if attempt + 1 < MAX_RETRIES:
            time.sleep(BACKOFF_BASE_S * 2 ** attempt)
    raise RuntimeError(f"GBIF request failed after {MAX_RETRIES} attempts: {url} {params}")


def get_json(url: str, params: Params, cache_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Return the JSON answer of ``url?params``, from the gzip cache when present, otherwise live (then cached)."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    pairs = normalise_params(params)
    path = cache_dir / f"{cache_key(url, pairs)}.json.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)["response"]
    data = _http_get(url, pairs)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # the request is stored next to the response so every cached file can be traced back to its query
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump({"url": url, "params": pairs, "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "response": data}, f)
    return data


def _api() -> str:
    return load_config()["gbif"]["api"].rstrip("/")


def request_url(endpoint: str, params: Params) -> str:
    """Human-readable full URL of a request, for the report (same encoding as ``requests``)."""
    return requests.Request("GET", f"{_api()}{endpoint}", params=normalise_params(params)).prepare().url


# --------------------------------------------------------------------------------------------------------------
# Taxonomy
# --------------------------------------------------------------------------------------------------------------
def match_taxon(name: str, checklist_key: str, cache_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Match a scientific name in one checklist with the v2 species API.

    Returns a flat dict {key, name, rank, status, matchType, confidence}. The v2 answer nests the result under
    ``usage`` and ``diagnostics``; keys in Catalogue of Life XR are short strings (e.g. 'BXWKF'), not integers.
    Raises LookupError when nothing was matched, so a typo can never silently select all records.
    """
    data = get_json(f"{_api()}/v2/species/match", {"scientificName": name, "checklistKey": checklist_key}, cache_dir)
    usage = data.get("usage") or {}
    diag = data.get("diagnostics") or {}
    if not usage.get("key") or diag.get("matchType") in (None, "NONE"):
        raise LookupError(f"no match for {name!r} in checklist {checklist_key}: {diag}")
    return {"key": str(usage["key"]), "name": usage.get("name"), "rank": usage.get("rank"),
            "status": usage.get("status"), "matchType": diag.get("matchType"), "confidence": diag.get("confidence")}


# --------------------------------------------------------------------------------------------------------------
# Occurrence search
# --------------------------------------------------------------------------------------------------------------
def build_occurrence_params(taxon_key: str, countries: Sequence[str], checklist_key: Optional[str] = None,
                            filters: Optional[Mapping[str, Any]] = None, year_max: Optional[int] = None
                            ) -> Dict[str, Any]:
    """Occurrence-search parameters from config ``gbif.filters`` (hasCoordinate, hasGeospatialIssue,
    occurrenceStatus, year_min). ``year_max`` defaults to the current year."""
    filters = dict(load_config()["gbif"]["filters"] if filters is None else filters)
    year_max = year_max or time.gmtime().tm_year
    params: Dict[str, Any] = {"taxonKey": taxon_key, "country": list(countries),
                              "hasCoordinate": filters["hasCoordinate"],
                              "hasGeospatialIssue": filters["hasGeospatialIssue"],
                              "occurrenceStatus": filters["occurrenceStatus"],
                              "year": f"{filters['year_min']},{year_max}"}
    if checklist_key:
        params["checklistKey"] = checklist_key    # interpret taxonKey in this checklist (COL XR keys are strings)
    return params


def count_occurrences(params: Params, cache_dir: Optional[Path] = None) -> int:
    """Number of records matching ``params`` (one request, no records)."""
    pairs = [p for p in normalise_params(params) if p[0] not in ("limit", "offset")] + [("limit", "0")]
    return int(get_json(f"{_api()}/v1/occurrence/search", pairs, cache_dir)["count"])


def search_occurrences(params: Params, cache_dir: Optional[Path] = None, page_limit: int = PAGE_LIMIT
                       ) -> Iterator[Dict[str, Any]]:
    """Yield every record matching ``params``, paging ``page_limit`` at a time (each page cached).

    Raises OffsetCapError BEFORE paging if the query is larger than the offset cap, because a truncated pull
    would look complete but be biased towards whatever GBIF happens to sort first.
    """
    base = [p for p in normalise_params(params) if p[0] not in ("limit", "offset")]
    url = f"{_api()}/v1/occurrence/search"
    offset = 0
    while True:
        page = get_json(url, base + [("limit", str(page_limit)), ("offset", str(offset))], cache_dir)
        if offset == 0 and page.get("count", 0) > OFFSET_CAP:
            raise OffsetCapError(page["count"])
        results = page.get("results") or []
        yield from results
        offset += len(results)
        if page.get("endOfRecords", True) or not results or offset >= OFFSET_CAP:
            break


def facet_counts(params: Params, facet: str, cache_dir: Optional[Path] = None, facet_limit: int = 1000
                 ) -> Dict[str, int]:
    """Counts per value of ``facet`` (e.g. 'year', 'month', 'datasetKey') for records matching ``params``."""
    pairs = [p for p in normalise_params(params) if p[0] not in ("limit", "offset", "facet", "facetLimit")]
    pairs += [("limit", "0"), ("facet", facet), ("facetLimit", str(facet_limit))]
    data = get_json(f"{_api()}/v1/occurrence/search", pairs, cache_dir)
    out: Dict[str, int] = {}
    for block in data.get("facets") or []:
        out.update({str(c["name"]): int(c["count"]) for c in block.get("counts", [])})
    return out


def _as_param_dict(params: Params) -> Dict[str, Any]:
    """Pairs -> dict; a repeated key becomes a list (the inverse of normalise_params)."""
    out: Dict[str, Any] = {}
    for key, value in normalise_params(params):
        if key in out:
            out[key] = (out[key] if isinstance(out[key], list) else [out[key]]) + [value]
        else:
            out[key] = value
    return out


def _year_bounds(params: Dict[str, Any]) -> Tuple[int, int]:
    lo, _, hi = str(params["year"]).partition(",")
    return int(lo), int(hi or lo)


def _greedy_year_ranges(counts: Dict[int, int], lo: int, hi: int, max_records: int) -> List[Tuple[int, int]]:
    """Cut [lo, hi] into contiguous year ranges of <= max_records each (a single bigger year stays alone).

    Ranges are contiguous and cover every year, also years with zero records, so nothing can fall in a gap.
    """
    ranges: List[Tuple[int, int]] = []
    start, total = lo, 0
    for year in range(lo, hi + 1):
        n = counts.get(year, 0)
        if total and total + n > max_records:
            ranges.append((start, year - 1))
            start, total = year, 0
        total += n
    ranges.append((start, hi))
    return ranges


def partition_params(params: Params, max_records: int = PARTITION_MAX_RECORDS, cache_dir: Optional[Path] = None
                     ) -> List[Dict[str, Any]]:
    """Split one query into sub-queries of <= ``max_records`` (where possible) that together return the same records.

    Why: the search API answers deep offsets very slowly (measured 2026-11-27: ~5 s at offset 0, ~64 s at offset
    12,000 for a 300-record page), and refuses offsets beyond 100,000. Splitting order: one query per country,
    then contiguous year ranges, then (for one year that is still too big) one query per datasetKey.
    A split is used only if its facet counts add up to the parent count, so no record can be silently lost.
    """
    p = _as_param_dict(params)
    total = count_occurrences(p, cache_dir)
    if total <= max_records:
        return [p] if total else []
    countries = p.get("country")
    if isinstance(countries, list) and len(countries) > 1:
        return [q for c in countries for q in partition_params({**p, "country": c}, max_records, cache_dir)]
    if "year" in p and "datasetKey" not in p:
        lo, hi = _year_bounds(p)
        if lo < hi:
            counts = {int(k): v for k, v in facet_counts(p, "year", cache_dir).items()}
            if sum(counts.values()) == total:
                return [q for a, b in _greedy_year_ranges(counts, lo, hi, max_records)
                        for q in partition_params({**p, "year": f"{a},{b}"}, max_records, cache_dir)]
        else:
            by_ds = facet_counts(p, "datasetKey", cache_dir, facet_limit=10_000)
            if sum(by_ds.values()) == total:
                return [{**p, "datasetKey": k} for k in sorted(by_ds)]
    log.info("partition of %d records cannot be split further: %s", total, p)
    return [p]


def search_partitioned(params: Params, max_records: int = PARTITION_MAX_RECORDS, cache_dir: Optional[Path] = None
                       ) -> Iterator[Dict[str, Any]]:
    """Like ``search_occurrences`` but over the sub-queries of ``partition_params`` (shallow offsets only)."""
    parts = partition_params(params, max_records, cache_dir)
    log.info("query split into %d partitions", len(parts))
    for part in parts:
        yield from search_occurrences(part, cache_dir)


def dataset_title(dataset_key: str, cache_dir: Optional[Path] = None) -> Optional[str]:
    """Title of a GBIF dataset (search results carry only the datasetKey)."""
    return get_json(f"{_api()}/v1/dataset/{dataset_key}", {}, cache_dir).get("title")


# --------------------------------------------------------------------------------------------------------------
# Records -> DataFrame
# --------------------------------------------------------------------------------------------------------------
RECORD_COLUMNS = ["gbifID", "scientificName", "genus", "species", "decimalLatitude", "decimalLongitude",
                  "coordinateUncertaintyInMeters", "eventDate", "year", "month", "basisOfRecord", "datasetKey",
                  "datasetName", "license", "occurrenceStatus", "issues", "countryCode"]


def _rank_name(classification: Sequence[Mapping[str, Any]], rank: str) -> Optional[str]:
    for node in classification:
        if node.get("rank") == rank:
            return node.get("name")
    return None


def record_to_row(rec: Mapping[str, Any], checklist_key: Optional[str] = None) -> Dict[str, Any]:
    """Flatten one occurrence record.

    Taxonomy: when the record carries a classification in ``checklist_key`` (COL XR), genus/species/name come
    from it so they agree with the taxon keys we queried; otherwise the top-level (GBIF Backbone) fields are used.
    """
    cls = ((rec.get("classifications") or {}).get(checklist_key) or {}) if checklist_key else {}
    chain = cls.get("classification") or []
    usage = cls.get("usage") or {}
    return {
        "gbifID": str(rec.get("gbifID", rec.get("key"))),
        "scientificName": usage.get("name") or rec.get("scientificName"),
        "genus": _rank_name(chain, "GENUS") or rec.get("genus"),
        "species": _rank_name(chain, "SPECIES") or rec.get("species"),
        "decimalLatitude": rec.get("decimalLatitude"),
        "decimalLongitude": rec.get("decimalLongitude"),
        "coordinateUncertaintyInMeters": rec.get("coordinateUncertaintyInMeters"),
        "eventDate": rec.get("eventDate"),
        "year": rec.get("year"),
        "month": rec.get("month"),
        "basisOfRecord": rec.get("basisOfRecord"),
        "datasetKey": rec.get("datasetKey"),
        "datasetName": rec.get("datasetName"),
        "license": rec.get("license"),
        "occurrenceStatus": rec.get("occurrenceStatus"),
        "issues": ";".join(rec.get("issues") or []),
        "countryCode": rec.get("countryCode"),
    }


def records_to_frame(records: Sequence[Mapping[str, Any]], checklist_key: Optional[str] = None) -> pd.DataFrame:
    """DataFrame with RECORD_COLUMNS; numeric columns get nullable dtypes so missing stays missing (not 0)."""
    df = pd.DataFrame([record_to_row(r, checklist_key) for r in records], columns=RECORD_COLUMNS)
    for col in ("decimalLatitude", "decimalLongitude", "coordinateUncertaintyInMeters"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("year", "month"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def fetch_records(taxon_key: str, countries: Sequence[str], checklist_key: Optional[str] = None,
                  cache_dir: Optional[Path] = None, filters: Optional[Mapping[str, Any]] = None,
                  year_max: Optional[int] = None) -> pd.DataFrame:
    """All records of one taxon in ``countries`` with the config filters, as a DataFrame (see RECORD_COLUMNS).

    The query is split into small partitions (``partition_params``); the returned table is the union.
    """
    params = build_occurrence_params(taxon_key, countries, checklist_key, filters, year_max)
    records = list(search_partitioned(params, cache_dir=cache_dir))
    df = records_to_frame(records, checklist_key)
    n_dup = int(df["gbifID"].duplicated().sum())
    if n_dup:
        # offset paging over a live index can repeat a record if the index changes mid-pull
        log.warning("%d gbifIDs returned twice while paging; keeping first", n_dup)
        df = df.drop_duplicates("gbifID").reset_index(drop=True)
    log.info("taxon %s in %s: %d records", taxon_key, ",".join(countries), len(df))
    return df
