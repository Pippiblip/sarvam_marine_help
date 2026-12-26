-- Pan-India Marine Fisheries Adapter (v1)
-- Forecast Store Schema: PostGIS Wet-Cell Spatial Registry + Atomic Snapshots + Upstream Health

CREATE EXTENSION IF NOT EXISTS postgis;

-- 1. Wet ocean grid node registry across all ingested marine models
CREATE TABLE IF NOT EXISTS forecast_grid_cells (
    cell_id               BIGSERIAL PRIMARY KEY,
    cell_key              TEXT NOT NULL UNIQUE,       -- e.g. 'INCOIS_WW3:9.9300:76.2200'
    provider              TEXT NOT NULL,              -- INCOIS_ADCIRC_SWAN | INCOIS_ROMS | INCOIS_WW3 | ISRO_MOSDAC | OPEN_METEO_MARINE
    sector_id             TEXT NOT NULL,              -- 13 INCOIS sectors or OPEN_OCEAN
    zone_type             TEXT NOT NULL,              -- NEARSHORE | COASTAL | OFFSHORE
    spatial_resolution_km DOUBLE PRECISION NOT NULL,
    distance_to_coast_km  DOUBLE PRECISION NOT NULL,
    is_wet                BOOLEAN NOT NULL DEFAULT TRUE,
    has_valid_wave        BOOLEAN NOT NULL DEFAULT TRUE,
    geom                  GEOMETRY(Point, 4326) NOT NULL,
    updated_at_utc        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Partial GiST index: land-masked or invalid cells are physically excluded from shoreline KNN lookups
CREATE INDEX IF NOT EXISTS idx_forecast_cells_wet_geom
    ON forecast_grid_cells
    USING GIST (geom)
    WHERE is_wet = TRUE AND has_valid_wave = TRUE;

CREATE INDEX IF NOT EXISTS idx_forecast_cells_sector
    ON forecast_grid_cells (sector_id, spatial_resolution_km)
    WHERE is_wet = TRUE AND has_valid_wave = TRUE;

-- 2. Atomic, pre-validated v1 marine forecast snapshots
CREATE TABLE IF NOT EXISTS forecast_snapshots (
    cell_id         BIGINT PRIMARY KEY REFERENCES forecast_grid_cells(cell_id) ON DELETE CASCADE,
    snapshot_id     TEXT NOT NULL,
    change_hash     TEXT NOT NULL,
    issued_at_utc   TIMESTAMPTZ NOT NULL,
    valid_until_utc TIMESTAMPTZ NOT NULL,
    payload         JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_forecast_snapshots_valid_until
    ON forecast_snapshots (valid_until_utc);

-- 3. Upstream source freshness & fallback state (read by GET /v1/health with zero external calls)
CREATE TABLE IF NOT EXISTS upstream_source_status (
    provider                    TEXT PRIMARY KEY,
    last_model_cycle_utc        TIMESTAMPTZ,
    last_successful_sync_utc    TIMESTAMPTZ,
    last_attempt_utc            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    status                      TEXT NOT NULL DEFAULT 'UNKNOWN',  -- OK | DEGRADED | STALE | FAILED
    cloud_cover_fallback_active BOOLEAN NOT NULL DEFAULT FALSE,
    last_error                  TEXT
);
