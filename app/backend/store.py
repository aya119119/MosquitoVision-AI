"""SQLite persistence for user observations and separate expert verification records."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]


def _configured_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def database_path() -> Path:
    """Return the configured SQLite database path, defaulting to ignored local data."""
    return _configured_path("MV_DATABASE_PATH", REPO_ROOT / "data" / "mosquitovision.sqlite3")


def upload_directory() -> Path:
    """Return the configured directory for UUID-named, local user image uploads."""
    return _configured_path("MV_UPLOAD_DIR", REPO_ROOT / "data" / "uploads")


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize() -> None:
    """Create the local schema without changing or deleting existing records."""
    upload_directory().mkdir(parents=True, exist_ok=True)
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS observations (
                observation_id TEXT PRIMARY KEY,
                image_path TEXT NOT NULL,
                image_sha256 TEXT NOT NULL,
                location_consent INTEGER NOT NULL CHECK (location_consent IN (0, 1)),
                latitude REAL,
                longitude REAL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ai_predictions (
                prediction_id TEXT PRIMARY KEY,
                observation_id TEXT NOT NULL UNIQUE
                    REFERENCES observations(observation_id) ON DELETE CASCADE,
                model_version TEXT NOT NULL,
                predicted_label TEXT NOT NULL
                    CHECK (predicted_label IN ('Aedes', 'Anopheles', 'Culex')),
                confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
                probabilities_json TEXT NOT NULL,
                model_output_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS expert_verifications (
                verification_id TEXT PRIMARY KEY,
                prediction_id TEXT NOT NULL
                    REFERENCES ai_predictions(prediction_id) ON DELETE CASCADE,
                expert_id TEXT NOT NULL,
                decision TEXT NOT NULL CHECK (decision IN ('approved', 'corrected', 'rejected')),
                verified_label TEXT
                    CHECK (verified_label IS NULL OR verified_label IN ('Aedes', 'Anopheles', 'Culex')),
                comment TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_predictions_created
                ON ai_predictions(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_verifications_prediction
                ON expert_verifications(prediction_id, created_at DESC);
            """
        )


def create_observation(
    *,
    observation_id: str,
    prediction_id: str,
    image_path: Path,
    image_sha256: str,
    location_consent: bool,
    latitude: Optional[float],
    longitude: Optional[float],
    model_version: str,
    prediction: Dict[str, Any],
) -> None:
    """Persist an AI-generated prediction without treating it as expert-verified."""
    now = utc_now()
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO observations
                (observation_id, image_path, image_sha256, location_consent, latitude, longitude, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                observation_id,
                str(image_path),
                image_sha256,
                int(location_consent),
                latitude,
                longitude,
                now,
            ),
        )
        connection.execute(
            """
            INSERT INTO ai_predictions
                (prediction_id, observation_id, model_version, predicted_label, confidence,
                 probabilities_json, model_output_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_id,
                observation_id,
                model_version,
                prediction["label"],
                float(prediction["confidence"]),
                json.dumps(prediction["probabilities"]),
                json.dumps(prediction),
                now,
            ),
        )


def _prediction_dict(row: sqlite3.Row) -> Dict[str, Any]:
    result = dict(row)
    result["probabilities"] = json.loads(result.pop("probabilities_json"))
    result["model_output"] = json.loads(result.pop("model_output_json"))
    result["location_consent"] = bool(result["location_consent"])
    result["image_url"] = f"/api/observations/{result['observation_id']}/image"
    return result


def list_predictions(*, include_reviewed: bool = True) -> list[Dict[str, Any]]:
    """Return predictions and their latest expert decision, if one exists."""
    where = "" if include_reviewed else "WHERE latest.decision IS NULL"
    with _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT o.observation_id, o.location_consent, o.latitude, o.longitude,
                   p.prediction_id, p.model_version, p.predicted_label, p.confidence,
                   p.probabilities_json, p.model_output_json, p.created_at,
                   latest.decision, latest.verified_label, latest.comment,
                   latest.expert_id, latest.created_at AS verified_at
            FROM ai_predictions AS p
            JOIN observations AS o ON o.observation_id = p.observation_id
            LEFT JOIN expert_verifications AS latest
                ON latest.verification_id = (
                    SELECT v.verification_id
                    FROM expert_verifications AS v
                    WHERE v.prediction_id = p.prediction_id
                    ORDER BY v.created_at DESC, v.verification_id DESC
                    LIMIT 1
                )
            {where}
            ORDER BY p.created_at DESC, p.prediction_id
            """
        ).fetchall()
    return [_prediction_dict(row) for row in rows]


def get_prediction(prediction_id: str) -> Optional[Dict[str, Any]]:
    """Return one AI prediction and its observation metadata."""
    for prediction in list_predictions():
        if prediction["prediction_id"] == prediction_id:
            return prediction
    return None


def get_image_path(observation_id: str) -> Optional[Path]:
    """Return the stored image path for an observation, if it exists in the database."""
    with _connect() as connection:
        row = connection.execute(
            "SELECT image_path FROM observations WHERE observation_id = ?",
            (observation_id,),
        ).fetchone()
    return Path(row["image_path"]) if row else None


def create_verification(
    *,
    verification_id: str,
    prediction_id: str,
    expert_id: str,
    decision: str,
    verified_label: Optional[str],
    comment: Optional[str],
) -> Dict[str, Any]:
    """Append an expert decision; the original AI prediction is never overwritten."""
    created_at = utc_now()
    with _connect() as connection:
        connection.execute(
            """
            INSERT INTO expert_verifications
                (verification_id, prediction_id, expert_id, decision, verified_label, comment, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (verification_id, prediction_id, expert_id, decision, verified_label, comment, created_at),
        )
    return {
        "verification_id": verification_id,
        "prediction_id": prediction_id,
        "expert_id": expert_id,
        "decision": decision,
        "verified_label": verified_label,
        "comment": comment,
        "created_at": created_at,
    }


def list_verifications(prediction_id: str) -> list[Dict[str, Any]]:
    """Return the append-only expert decision history for one prediction."""
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT verification_id, prediction_id, expert_id, decision, verified_label, comment, created_at
            FROM expert_verifications
            WHERE prediction_id = ?
            ORDER BY created_at, verification_id
            """,
            (prediction_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def summary() -> Dict[str, int]:
    """Return counts from persisted local records, not generated/demo data."""
    with _connect() as connection:
        observations = connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        predictions = connection.execute("SELECT COUNT(*) FROM ai_predictions").fetchone()[0]
        verifications = connection.execute("SELECT COUNT(*) FROM expert_verifications").fetchone()[0]
        pending = connection.execute(
            """
            SELECT COUNT(*)
            FROM ai_predictions AS p
            WHERE NOT EXISTS (
                SELECT 1 FROM expert_verifications AS v
                WHERE v.prediction_id = p.prediction_id
            )
            """
        ).fetchone()[0]
    return {
        "observations": int(observations),
        "ai_predictions": int(predictions),
        "expert_verifications": int(verifications),
        "pending_expert_review": int(pending),
    }
