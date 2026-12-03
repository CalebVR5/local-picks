-- LocalPicks schema, version 2. JSON columns hold JSON text.
BEGIN;

CREATE TABLE tracks (
    track_id         INTEGER PRIMARY KEY,
    file_path        TEXT NOT NULL UNIQUE,
    file_hash        TEXT NOT NULL,
    title            TEXT,
    composer         TEXT,
    soundtrack       TEXT,
    source_label     TEXT,            -- Smash folder or source game
    year             INTEGER,
    duration_seconds REAL,
    title_group      TEXT
);
CREATE INDEX idx_tracks_file_hash ON tracks(file_hash);
CREATE INDEX idx_tracks_title_group ON tracks(title_group);

CREATE TABLE audio_features (
    track_id                  INTEGER PRIMARY KEY
                              REFERENCES tracks(track_id) ON DELETE CASCADE,
    clap_index_row            INTEGER UNIQUE,
    mert_index_row            INTEGER UNIQUE,
    mfcc_vector               BLOB,
    bpm                       REAL,
    musical_key               TEXT,
    mode                      TEXT CHECK (mode IN ('major', 'minor')),
    loudness                  REAL,
    spectral_centroid         REAL,
    onset_density             REAL,
    harmonic_percussive_ratio REAL
);

CREATE TABLE clusters (
    track_id     INTEGER PRIMARY KEY
                 REFERENCES tracks(track_id) ON DELETE CASCADE,
    cluster_id   INTEGER NOT NULL,    -- -1 marks HDBSCAN noise
    cluster_name TEXT,
    umap_x       REAL,
    umap_y       REAL
);
CREATE INDEX idx_clusters_cluster_id ON clusters(cluster_id);

-- Keyed by model and prompt version so runs can be compared side by side.
CREATE TABLE enrichment (
    track_id        INTEGER NOT NULL
                    REFERENCES tracks(track_id) ON DELETE CASCADE,
    model           TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    moods           TEXT,             -- JSON
    energy          TEXT,
    style           TEXT,
    instrumentation TEXT,             -- JSON
    description     TEXT,
    evidence_ids    TEXT,             -- JSON, per field
    confidence      TEXT,             -- JSON, per field
    seconds_taken   REAL,
    PRIMARY KEY (track_id, model, prompt_version)
);

CREATE TABLE evidence (
    evidence_id INTEGER PRIMARY KEY,
    track_id    INTEGER NOT NULL
                REFERENCES tracks(track_id) ON DELETE CASCADE,
    type        TEXT NOT NULL
                CHECK (type IN ('file_tag', 'audio_feature', 'zero_shot_tag', 'neighbour')),
    value       TEXT NOT NULL,
    score       REAL
);
CREATE INDEX idx_evidence_track_id ON evidence(track_id);

CREATE TABLE rec_log (
    request_id       INTEGER PRIMARY KEY,
    seed_track_id    INTEGER REFERENCES tracks(track_id) ON DELETE SET NULL,
    query            TEXT,
    ranked_track_ids TEXT NOT NULL,   -- JSON
    component_scores TEXT NOT NULL,   -- JSON
    latency_ms       REAL,
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE ratings (
    rating_id     INTEGER PRIMARY KEY,
    track_id      INTEGER NOT NULL
                  REFERENCES tracks(track_id) ON DELETE CASCADE,
    request_id    INTEGER REFERENCES rec_log(request_id) ON DELETE SET NULL,
    seed_track_id INTEGER REFERENCES tracks(track_id) ON DELETE SET NULL,
    query         TEXT,
    stars         INTEGER NOT NULL CHECK (stars BETWEEN 1 AND 5),
    rated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX idx_ratings_track_id ON ratings(track_id);

-- One row per clip played. Weak feedback: kept apart from star ratings.
CREATE TABLE listens (
    listen_id      INTEGER PRIMARY KEY,
    track_id       INTEGER NOT NULL
                   REFERENCES tracks(track_id) ON DELETE CASCADE,
    request_id     INTEGER REFERENCES rec_log(request_id) ON DELETE SET NULL,
    seed_track_id  INTEGER REFERENCES tracks(track_id) ON DELETE SET NULL,
    source         TEXT NOT NULL,     -- 'listen' (Listen page) or 'recommend' (inline preview)
    seconds_heard  REAL NOT NULL CHECK (seconds_heard >= 0),
    clip_seconds   REAL NOT NULL CHECK (clip_seconds > 0),
    skipped        INTEGER NOT NULL CHECK (skipped IN (0, 1)),
    listened_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX idx_listens_track_id ON listens(track_id);

PRAGMA user_version = 2;

COMMIT;
