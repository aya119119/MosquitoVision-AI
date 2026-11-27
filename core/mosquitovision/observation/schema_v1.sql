PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS observations (
    observation_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path            TEXT,                         -- NULL for simulated demo rows
    observed_at           TEXT NOT NULL,                -- ISO 8601 UTC
    latitude              REAL,                         -- rounded to 2 decimals, NULL if no consent
    longitude             REAL,
    location_approximate  INTEGER NOT NULL DEFAULT 1,
    consent_location      INTEGER NOT NULL DEFAULT 0,
    source                TEXT NOT NULL DEFAULT 'user' CHECK (source IN ('user','simulated_demo')),
    status                TEXT NOT NULL DEFAULT 'pending_verification'
                          CHECK (status IN ('retake_requested','needs_review','pending_verification','verified','corrected','unidentifiable')),
    created_at            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);

CREATE TABLE IF NOT EXISTS ai_predictions (
    prediction_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    observation_id   INTEGER NOT NULL REFERENCES observations(observation_id) ON DELETE CASCADE,
    model_version    TEXT NOT NULL,
    predicted_label  TEXT NOT NULL CHECK (predicted_label IN ('Aedes','Anopheles','Culex')),
    confidence       REAL NOT NULL,
    entropy          REAL NOT NULL,
    probabilities    TEXT NOT NULL,                     -- JSON {"Aedes":0.7,...}
    certain          INTEGER NOT NULL,                  -- 1 if confidence >= threshold
    threshold_used   REAL NOT NULL,
    quality_ok       INTEGER NOT NULL,
    quality_details  TEXT,                              -- JSON {blur, brightness, width, height, reasons[]}
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);

CREATE TABLE IF NOT EXISTS expert_reviews (
    review_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    observation_id  INTEGER NOT NULL REFERENCES observations(observation_id) ON DELETE CASCADE,
    expert_label    TEXT CHECK (expert_label IN ('Aedes','Anopheles','Culex')),   -- NULL if unidentifiable
    decision        TEXT NOT NULL CHECK (decision IN ('verified','corrected','unidentifiable')),
    notes           TEXT,
    reviewed_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now'))
);

CREATE INDEX IF NOT EXISTS idx_obs_status ON observations(status);
CREATE INDEX IF NOT EXISTS idx_obs_date   ON observations(observed_at);
CREATE INDEX IF NOT EXISTS idx_pred_obs   ON ai_predictions(observation_id);
CREATE INDEX IF NOT EXISTS idx_rev_obs    ON expert_reviews(observation_id);
