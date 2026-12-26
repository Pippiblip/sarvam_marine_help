from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

from app.models.marine_forecast import (
    CoastalSector,
    MarineForecastResponseV1,
    Provider,
    ZoneType,
)

# Priority order for nearshore model fidelity when multiple wet cells sit within 5 km
INCOIS_HIGH_RES_PROVIDERS = (
    Provider.INCOIS_ADCIRC_SWAN.value,
    Provider.INCOIS_ROMS.value,
    Provider.INCOIS_WW3.value,
)


@dataclass(frozen=True)
class GridCellRecord:
    cell_key: str
    provider: Provider
    sector_id: CoastalSector
    zone_type: ZoneType
    grid_lat: float
    grid_lon: float
    spatial_resolution_km: float
    distance_to_coast_km: float
    is_wet: bool = True
    has_valid_wave: bool = True


@dataclass(frozen=True)
class UpstreamHealthRecord:
    provider: Provider
    last_model_cycle_utc: datetime | None
    last_successful_sync_utc: datetime | None
    last_attempt_utc: datetime
    status: str  # OK | DEGRADED | STALE | FAILED
    cloud_cover_fallback_active: bool = False
    last_error: str | None = None


class ForecastStoreProtocol(Protocol):
    async def upsert_snapshot(
        self,
        cell: GridCellRecord,
        snapshot: MarineForecastResponseV1,
    ) -> None: ...

    async def find_nearest_wet_snapshot(
        self,
        lat: float,
        lon: float,
        max_radius_km: float = 15.0,
    ) -> tuple[MarineForecastResponseV1, float] | None: ...

    async def find_sector_snapshot(
        self,
        sector: CoastalSector,
    ) -> MarineForecastResponseV1 | None: ...

    async def get_latest_cycle(self, provider: Provider) -> datetime | None: ...

    async def record_upstream_status(self, record: UpstreamHealthRecord) -> None: ...

    async def get_all_upstream_statuses(self) -> list[UpstreamHealthRecord]: ...


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


class InMemoryForecastStore:
    """Zero-dependency in-memory store mirroring the PostGIS wet-cell lookup & ranking rules."""

    def __init__(self) -> None:
        self._cells: dict[str, GridCellRecord] = {}
        self._snapshots: dict[str, MarineForecastResponseV1] = {}
        self._upstream: dict[Provider, UpstreamHealthRecord] = {}

    async def upsert_snapshot(
        self,
        cell: GridCellRecord,
        snapshot: MarineForecastResponseV1,
    ) -> None:
        self._cells[cell.cell_key] = cell
        self._snapshots[cell.cell_key] = snapshot

    async def find_nearest_wet_snapshot(
        self,
        lat: float,
        lon: float,
        max_radius_km: float = 15.0,
    ) -> tuple[MarineForecastResponseV1, float] | None:
        candidates: list[tuple[int, float, float, MarineForecastResponseV1]] = []
        for key, cell in self._cells.items():
            if not (cell.is_wet and cell.has_valid_wave):
                continue
            snap = self._snapshots.get(key)
            if snap is None:
                continue
            dist_km = haversine_km(lat, lon, cell.grid_lat, cell.grid_lon)
            if dist_km > max_radius_km:
                continue

            if dist_km <= 5.0 and cell.provider.value in INCOIS_HIGH_RES_PROVIDERS:
                tier = 0
            elif dist_km <= 5.0:
                tier = 1
            else:
                tier = 2

            candidates.append((tier, cell.spatial_resolution_km, dist_km, snap))

        if not candidates:
            return None

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        _, _, best_dist_km, best_snap = candidates[0]
        return best_snap, best_dist_km

    async def find_sector_snapshot(
        self,
        sector: CoastalSector,
    ) -> MarineForecastResponseV1 | None:
        matches: list[tuple[float, datetime, MarineForecastResponseV1]] = []
        for key, cell in self._cells.items():
            if cell.sector_id == sector and cell.is_wet and cell.has_valid_wave:
                snap = self._snapshots.get(key)
                if snap is not None:
                    matches.append((cell.spatial_resolution_km, snap.meta.issued_at_utc, snap))
        if not matches:
            return None
        matches.sort(key=lambda item: (item[0], -item[1].timestamp()))
        return matches[0][2]

    async def get_latest_cycle(self, provider: Provider) -> datetime | None:
        rec = self._upstream.get(provider)
        return rec.last_model_cycle_utc if rec else None

    async def record_upstream_status(self, record: UpstreamHealthRecord) -> None:
        self._upstream[record.provider] = record

    async def get_all_upstream_statuses(self) -> list[UpstreamHealthRecord]:
        return list(self._upstream.values())


class PostGISForecastStore:
    """
    Production Forecast Store backed by PostgreSQL/PostGIS + optional Redis read-through cache.
    Implements the partial wet-cell GiST KNN lookup so shoreline coordinates never snap onto land.
    """

    NEAREST_WET_CELL_SQL = """
    WITH req AS (
        SELECT ST_SetSRID(ST_MakePoint($1::double precision, $2::double precision), 4326) AS pt
    ),
    candidates AS (
        SELECT
            c.cell_id,
            c.provider,
            c.spatial_resolution_km,
            ST_Distance(c.geom::geography, req.pt::geography) / 1000.0 AS snap_distance_km,
            s.payload
        FROM forecast_grid_cells c
        JOIN forecast_snapshots s ON s.cell_id = c.cell_id
        CROSS JOIN req
        WHERE c.is_wet = TRUE
          AND c.has_valid_wave = TRUE
          AND ST_DWithin(c.geom::geography, req.pt::geography, $3::double precision)
        ORDER BY c.geom <-> req.pt
        LIMIT 12
    )
    SELECT payload, snap_distance_km
    FROM candidates
    ORDER BY
        CASE
            WHEN snap_distance_km <= 5.0 AND provider IN ('INCOIS_ADCIRC_SWAN', 'INCOIS_ROMS', 'INCOIS_WW3') THEN 0
            WHEN snap_distance_km <= 5.0 THEN 1
            ELSE 2
        END ASC,
        spatial_resolution_km ASC,
        snap_distance_km ASC
    LIMIT 1;
    """

    UPSERT_CELL_AND_SNAPSHOT_SQL = """
    WITH upserted_cell AS (
        INSERT INTO forecast_grid_cells (
            cell_key, provider, sector_id, zone_type,
            spatial_resolution_km, distance_to_coast_km,
            is_wet, has_valid_wave, geom, updated_at_utc
        )
        VALUES (
            $1, $2, $3, $4, $5, $6, $7, $8,
            ST_SetSRID(ST_MakePoint($9::double precision, $10::double precision), 4326),
            NOW()
        )
        ON CONFLICT (cell_key) DO UPDATE SET
            provider = EXCLUDED.provider,
            sector_id = EXCLUDED.sector_id,
            zone_type = EXCLUDED.zone_type,
            spatial_resolution_km = EXCLUDED.spatial_resolution_km,
            distance_to_coast_km = EXCLUDED.distance_to_coast_km,
            is_wet = EXCLUDED.is_wet,
            has_valid_wave = EXCLUDED.has_valid_wave,
            geom = EXCLUDED.geom,
            updated_at_utc = NOW()
        RETURNING cell_id
    )
    INSERT INTO forecast_snapshots (
        cell_id, snapshot_id, change_hash, issued_at_utc, valid_until_utc, payload
    )
    SELECT cell_id, $11, $12, $13, $14, $15::jsonb
    FROM upserted_cell
    ON CONFLICT (cell_id) DO UPDATE SET
        snapshot_id = EXCLUDED.snapshot_id,
        change_hash = EXCLUDED.change_hash,
        issued_at_utc = EXCLUDED.issued_at_utc,
        valid_until_utc = EXCLUDED.valid_until_utc,
        payload = EXCLUDED.payload;
    """

    def __init__(
        self,
        pool: Any,
        redis_client: Any | None = None,
        cache_ttl_seconds: int = 1800,
    ) -> None:
        self._pool = pool
        self._redis = redis_client
        self._cache_ttl = cache_ttl_seconds

    async def upsert_snapshot(
        self,
        cell: GridCellRecord,
        snapshot: MarineForecastResponseV1,
    ) -> None:
        payload_json = snapshot.model_dump_json()
        async with self._pool.acquire() as conn:
            await conn.execute(
                self.UPSERT_CELL_AND_SNAPSHOT_SQL,
                cell.cell_key,
                cell.provider.value,
                cell.sector_id.value,
                cell.zone_type.value,
                cell.spatial_resolution_km,
                cell.distance_to_coast_km,
                cell.is_wet,
                cell.has_valid_wave,
                cell.grid_lon,
                cell.grid_lat,
                snapshot.meta.snapshot_id,
                snapshot.meta.change_hash,
                snapshot.meta.issued_at_utc,
                snapshot.meta.valid_until_utc,
                payload_json,
            )
        if self._redis is not None:
            await self._redis.delete(f"forecast:sector:{cell.sector_id.value}")

    async def find_nearest_wet_snapshot(
        self,
        lat: float,
        lon: float,
        max_radius_km: float = 15.0,
    ) -> tuple[MarineForecastResponseV1, float] | None:
        cache_key = f"forecast:pt:{round(lat, 2)}:{round(lon, 2)}:{int(max_radius_km)}"
        if self._redis is not None:
            cached = await self._redis.get(cache_key)
            if cached:
                parsed = json.loads(cached)
                return (
                    MarineForecastResponseV1.model_validate(parsed["payload"]),
                    float(parsed["snap_distance_km"]),
                )

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                self.NEAREST_WET_CELL_SQL,
                lon,
                lat,
                max_radius_km * 1000.0,
            )

        if row is None:
            return None

        payload_raw = row["payload"]
        payload_dict = json.loads(payload_raw) if isinstance(payload_raw, str) else payload_raw
        snap = MarineForecastResponseV1.model_validate(payload_dict)
        dist_km = float(row["snap_distance_km"])

        if self._redis is not None:
            await self._redis.setex(
                cache_key,
                self._cache_ttl,
                json.dumps({"payload": payload_dict, "snap_distance_km": dist_km}),
            )

        return snap, dist_km

    async def find_sector_snapshot(
        self,
        sector: CoastalSector,
    ) -> MarineForecastResponseV1 | None:
        cache_key = f"forecast:sector:{sector.value}"
        if self._redis is not None:
            cached = await self._redis.get(cache_key)
            if cached:
                return MarineForecastResponseV1.model_validate_json(cached)

        sql = """
        SELECT s.payload
        FROM forecast_grid_cells c
        JOIN forecast_snapshots s ON s.cell_id = c.cell_id
        WHERE c.sector_id = $1
          AND c.is_wet = TRUE
          AND c.has_valid_wave = TRUE
        ORDER BY c.spatial_resolution_km ASC, s.issued_at_utc DESC
        LIMIT 1;
        """
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(sql, sector.value)
        if row is None:
            return None

        payload_raw = row["payload"]
        snap = (
            MarineForecastResponseV1.model_validate_json(payload_raw)
            if isinstance(payload_raw, str)
            else MarineForecastResponseV1.model_validate(payload_raw)
        )
        if self._redis is not None:
            await self._redis.setex(cache_key, self._cache_ttl, snap.model_dump_json())
        return snap

    async def get_latest_cycle(self, provider: Provider) -> datetime | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT last_model_cycle_utc FROM upstream_source_status WHERE provider = $1;",
                provider.value,
            )
        return row["last_model_cycle_utc"] if row else None

    async def record_upstream_status(self, record: UpstreamHealthRecord) -> None:
        sql = """
        INSERT INTO upstream_source_status (
            provider, last_model_cycle_utc, last_successful_sync_utc,
            last_attempt_utc, status, cloud_cover_fallback_active, last_error
        )
        VALUES ($1, $2, $3, $4, $5, $6, $7)
        ON CONFLICT (provider) DO UPDATE SET
            last_model_cycle_utc = COALESCE(EXCLUDED.last_model_cycle_utc, upstream_source_status.last_model_cycle_utc),
            last_successful_sync_utc = COALESCE(EXCLUDED.last_successful_sync_utc, upstream_source_status.last_successful_sync_utc),
            last_attempt_utc = EXCLUDED.last_attempt_utc,
            status = EXCLUDED.status,
            cloud_cover_fallback_active = EXCLUDED.cloud_cover_fallback_active,
            last_error = EXCLUDED.last_error;
        """
        async with self._pool.acquire() as conn:
            await conn.execute(
                sql,
                record.provider.value,
                record.last_model_cycle_utc,
                record.last_successful_sync_utc,
                record.last_attempt_utc,
                record.status,
                record.cloud_cover_fallback_active,
                record.last_error,
            )

    async def get_all_upstream_statuses(self) -> list[UpstreamHealthRecord]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT * FROM upstream_source_status ORDER BY provider;")
        return [
            UpstreamHealthRecord(
                provider=Provider(row["provider"]),
                last_model_cycle_utc=row["last_model_cycle_utc"],
                last_successful_sync_utc=row["last_successful_sync_utc"],
                last_attempt_utc=row["last_attempt_utc"],
                status=row["status"],
                cloud_cover_fallback_active=bool(row["cloud_cover_fallback_active"]),
                last_error=row["last_error"],
            )
            for row in rows
        ]
