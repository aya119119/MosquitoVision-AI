"""Field investigations: plan a visit to a prioritised place, record what was found, have an expert verify it.

Three NEW tables (existing tables are not changed):
    investigations         the place (0.5 degree cell), genus, reason, and the priority it had when planned
    investigation_events   append-only status history: the current status is the latest event; nothing is overwritten
    investigation_findings what a field visit found, optionally linked to a photo analysed by the existing pipeline

Status flow (EXPERT_ONLY statuses can only be set with an expert token):
    planned -> in_progress -> completed -> awaiting_verification -> verified | rejected | insufficient_evidence
    insufficient_evidence -> in_progress (go back to the field);  planned / in_progress -> cancelled

What it changes elsewhere: a VERIFIED finding with mosquitoes found counts as a confirmed record of that genus in the
surveillance priorities. A verified "none found" is shown as surveillance done, never as absence. An AI prediction
alone can never complete or verify an investigation.

Writing needs a token: MV_COORDINATOR_TOKENS (field coordinators) or MV_EXPERT_TOKENS (experts), both
{"id": "long-random-token"} JSON in the API environment.
"""
from __future__ import annotations

import hmac
import json
import os
from datetime import date
from typing import Any, Dict, List, Literal, Optional, Tuple
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import store

router = APIRouter(prefix="/api/investigations", tags=["field investigations"])
Status = Literal["planned", "in_progress", "completed", "awaiting_verification", "verified", "rejected",
                 "insufficient_evidence", "cancelled"]
Genus = Literal["Aedes", "Anopheles", "Culex"]
NEXT: Dict[str, Tuple[str, ...]] = {
    "planned": ("in_progress", "cancelled"),
    "in_progress": ("completed", "cancelled"),
    "completed": ("awaiting_verification",),
    "awaiting_verification": ("verified", "rejected", "insufficient_evidence"),
    "insufficient_evidence": ("in_progress",),
    "verified": (), "rejected": (), "cancelled": (),
}
EXPERT_ONLY = {"verified", "rejected", "insufficient_evidence"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS investigations (
    investigation_id TEXT PRIMARY KEY,
    cell_id TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    genus TEXT NOT NULL CHECK (genus IN ('Aedes', 'Anopheles', 'Culex')),
    reason TEXT NOT NULL,
    priority_category TEXT,
    priority_rank INTEGER,
    priority_inputs_hash TEXT,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS investigation_events (
    event_id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL REFERENCES investigations(investigation_id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    actor TEXT NOT NULL,
    actor_role TEXT NOT NULL CHECK (actor_role IN ('coordinator', 'expert')),
    note TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS investigation_findings (
    finding_id TEXT PRIMARY KEY,
    investigation_id TEXT NOT NULL REFERENCES investigations(investigation_id) ON DELETE CASCADE,
    visit_date TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('mosquitoes_found', 'none_found', 'not_inspected')),
    genus_reported TEXT CHECK (genus_reported IS NULL OR genus_reported IN ('Aedes', 'Anopheles', 'Culex', 'unknown')),
    sites_inspected INTEGER NOT NULL CHECK (sites_inspected >= 0),
    method TEXT,
    notes TEXT,
    observation_id TEXT REFERENCES observations(observation_id),
    recorded_by TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inv_events ON investigation_events(investigation_id, created_at);
CREATE INDEX IF NOT EXISTS idx_inv_findings ON investigation_findings(investigation_id, created_at);
"""


def initialize() -> None:
    with store._connect() as c:                      # noqa: SLF001 - same database, new tables only
        c.executescript(SCHEMA)


# ------------------------------------------------------------------------------------------------ access
def _tokens(variable: str) -> Dict[str, str]:
    try:
        value = json.loads(os.environ.get(variable, "{}") or "{}")
    except json.JSONDecodeError:
        return {}
    return {str(k): str(v) for k, v in value.items() if len(str(v)) >= 16} if isinstance(value, dict) else {}


def who(authorization: Optional[str]) -> Tuple[str, str]:
    """(actor id, role). Experts may do everything a coordinator may do."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="A coordinator or expert token is required.",
                            headers={"WWW-Authenticate": "Bearer"})
    supplied = authorization.removeprefix("Bearer ")
    for role, variable in (("expert", "MV_EXPERT_TOKENS"), ("coordinator", "MV_COORDINATOR_TOKENS")):
        for actor, token in _tokens(variable).items():
            if hmac.compare_digest(supplied, token):
                return actor, role
    raise HTTPException(status_code=401, detail="Invalid token.")


# ------------------------------------------------------------------------------------------------ reading
def _status(c, investigation_id: str) -> str:
    row = c.execute("SELECT status FROM investigation_events WHERE investigation_id = ? ORDER BY created_at DESC, "
                    "rowid DESC LIMIT 1", (investigation_id,)).fetchone()
    return row["status"] if row else "planned"


def _detail(c, row) -> Dict[str, Any]:
    out = dict(row)
    out["status"] = _status(c, row["investigation_id"])
    out["next_statuses"] = list(NEXT[out["status"]])
    out["events"] = [dict(e) for e in c.execute(
        "SELECT status, actor, actor_role, note, created_at FROM investigation_events WHERE investigation_id = ? "
        "ORDER BY created_at, rowid", (row["investigation_id"],))]
    out["findings"] = [dict(f) for f in c.execute(
        "SELECT * FROM investigation_findings WHERE investigation_id = ? ORDER BY created_at, rowid",
        (row["investigation_id"],))]
    return out


def list_all() -> List[Dict[str, Any]]:
    initialize()
    with store._connect() as c:                      # noqa: SLF001
        return [_detail(c, r) for r in c.execute("SELECT * FROM investigations ORDER BY created_at DESC")]


def confirmed_records() -> List[Dict[str, Any]]:
    """Verified findings with mosquitoes of a named genus: presence records for the surveillance priorities."""
    out = []
    for inv in list_all():
        if inv["status"] != "verified":
            continue
        for f in inv["findings"]:
            if f["outcome"] == "mosquitoes_found" and f["genus_reported"] in ("Aedes", "Anopheles", "Culex"):
                d = date.fromisoformat(f["visit_date"])
                out.append({"lat": inv["lat"], "lon": inv["lon"], "year": d.year, "month": d.month,
                            "genus": f["genus_reported"], "source": "field_investigation"})
    return out


def version() -> Tuple[int, int]:
    """Changes whenever an event or finding is added (used to refresh cached priorities)."""
    initialize()
    with store._connect() as c:                      # noqa: SLF001
        return (c.execute("SELECT COUNT(*) FROM investigation_events").fetchone()[0],
                c.execute("SELECT COUNT(*) FROM investigation_findings").fetchone()[0])


# ------------------------------------------------------------------------------------------------ API
class NewInvestigation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cell_id: str = Field(pattern=r"^0\.5:\d{1,3}:\d{1,3}$")
    genus: Genus
    reason: str = Field(default="", max_length=1000)
    note: str = Field(default="", max_length=2000)


class NewEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Status
    note: str = Field(default="", max_length=2000)


class NewFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    visit_date: date
    outcome: Literal["mosquitoes_found", "none_found", "not_inspected"]
    genus_reported: Optional[Literal["Aedes", "Anopheles", "Culex", "unknown"]] = None
    sites_inspected: int = Field(ge=0, le=10000)
    method: str = Field(default="", max_length=200)
    notes: str = Field(default="", max_length=2000)
    observation_id: Optional[str] = Field(default=None, max_length=64)


def _get(c, investigation_id: str):
    row = c.execute("SELECT * FROM investigations WHERE investigation_id = ?", (investigation_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Investigation not found.")
    return row


@router.get("")
def investigations() -> Dict[str, Any]:
    return {"items": list_all(), "statuses": list(NEXT)}


@router.get("/summary")
def summary() -> Dict[str, Any]:
    """What happened: how many visits are at each step, what they found, and how many high priorities were visited."""
    items = list_all()
    by_status: Dict[str, int] = {s: 0 for s in NEXT}
    for i in items:
        by_status[i["status"]] += 1
    findings = [f for i in items for f in i["findings"]]
    verified = [i for i in items if i["status"] == "verified"]
    return {"investigations": len(items), "by_status": by_status, "findings": len(findings),
            "verified_found": sum(any(f["outcome"] == "mosquitoes_found" for f in i["findings"]) for i in verified),
            "verified_none_found": sum(all(f["outcome"] != "mosquitoes_found" for f in i["findings"]) for i in verified),
            "planned_from_high_priority": sum(i["priority_category"] == "high" for i in items),
            "places": len({(i["cell_id"], i["genus"]) for i in items})}


@router.get("/{investigation_id}")
def investigation(investigation_id: str) -> Dict[str, Any]:
    initialize()
    with store._connect() as c:                      # noqa: SLF001
        return _detail(c, _get(c, investigation_id))


@router.post("", status_code=201)
def create(body: NewInvestigation, authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    actor, role = who(authorization)
    from .surveillance import compute

    table, meta = compute(body.genus)
    hit = table[table["cell"] == body.cell_id]
    if hit.empty:
        raise HTTPException(status_code=404, detail="This place is not in the study area.")
    row = hit.iloc[0]
    rank = None if row["rank"] is None or str(row["rank"]) == "<NA>" else int(row["rank"])
    reason = body.reason.strip() or f"Surveillance priority: {row['category'].replace('_', ' ')}" + \
        (f", rank {rank}" if rank else "") + "."
    investigation_id, now = str(uuid4()), store.utc_now()
    initialize()
    with store._connect() as c:                      # noqa: SLF001
        c.execute("INSERT INTO investigations VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (investigation_id, body.cell_id, float(row["lat"]), float(row["lon"]), body.genus, reason,
                   row["category"], rank, meta["inputs_hash"], actor, now))
        c.execute("INSERT INTO investigation_events VALUES (?,?,?,?,?,?,?)",
                  (str(uuid4()), investigation_id, "planned", actor, role, body.note.strip() or None, now))
        return _detail(c, _get(c, investigation_id))


@router.post("/{investigation_id}/events", status_code=201)
def add_event(investigation_id: str, body: NewEvent, authorization: Optional[str] = Header(default=None)
              ) -> Dict[str, Any]:
    actor, role = who(authorization)
    initialize()
    with store._connect() as c:                      # noqa: SLF001
        _get(c, investigation_id)
        current = _status(c, investigation_id)
        if body.status not in NEXT[current]:
            raise HTTPException(status_code=409, detail=f"Cannot go from '{current}' to '{body.status}'. "
                                                        f"Allowed: {', '.join(NEXT[current]) or 'none (closed)'}.")
        if body.status in EXPERT_ONLY and role != "expert":
            raise HTTPException(status_code=403, detail="Only an expert can verify, reject or ask for more evidence.")
        if body.status in EXPERT_ONLY and not body.note.strip():
            raise HTTPException(status_code=400, detail="Experts must explain their decision in the note.")
        if body.status == "completed":
            n = c.execute("SELECT COUNT(*) FROM investigation_findings WHERE investigation_id = ?",
                          (investigation_id,)).fetchone()[0]
            if not n:
                raise HTTPException(status_code=400, detail="Record at least one field finding before completing.")
        c.execute("INSERT INTO investigation_events VALUES (?,?,?,?,?,?,?)",
                  (str(uuid4()), investigation_id, body.status, actor, role, body.note.strip() or None,
                   store.utc_now()))
        return _detail(c, _get(c, investigation_id))


@router.post("/{investigation_id}/findings", status_code=201)
def add_finding(investigation_id: str, body: NewFinding, authorization: Optional[str] = Header(default=None)
                ) -> Dict[str, Any]:
    actor, _ = who(authorization)
    if body.visit_date > date.today():
        raise HTTPException(status_code=400, detail="The visit date cannot be in the future.")
    if body.outcome == "mosquitoes_found" and body.genus_reported is None:
        raise HTTPException(status_code=400, detail="Say which genus was seen (or 'unknown').")
    if body.outcome != "mosquitoes_found" and body.genus_reported not in (None, "unknown"):
        raise HTTPException(status_code=400, detail="A genus can only be given when mosquitoes were found.")
    initialize()
    with store._connect() as c:                      # noqa: SLF001
        _get(c, investigation_id)
        current = _status(c, investigation_id)
        if current not in ("in_progress", "completed"):
            raise HTTPException(status_code=409, detail=f"Findings can be added while in progress or completed, not "
                                                        f"while '{current}'.")
        if body.observation_id and not c.execute("SELECT 1 FROM observations WHERE observation_id = ?",
                                                 (body.observation_id,)).fetchone():
            raise HTTPException(status_code=400, detail="Unknown photo observation.")
        c.execute("INSERT INTO investigation_findings VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (str(uuid4()), investigation_id, body.visit_date.isoformat(), body.outcome, body.genus_reported,
                   body.sites_inspected, body.method.strip() or None, body.notes.strip() or None, body.observation_id,
                   actor, store.utc_now()))
        return _detail(c, _get(c, investigation_id))
