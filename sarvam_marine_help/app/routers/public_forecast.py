from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Literal, Union

from fastapi import APIRouter, HTTPException, Query, Request, status

from app.config import NORTHERN_INDIAN_OCEAN_BBOX, get_settings
from app.models.marine_forecast import (
    CoastalSector,
    ForecastLocation,
    ForecastMeta,
    MarineForecastResponseV1,
)
from app.models.odisha_demo import CompactMarineForecastVoiceV1
from app.services.forecast_store import ForecastStoreProtocol
from app.services.odisha_store import OdishaDemoRepository
from app.services.osf_ingestor import OsfIngestionService

router = APIRouter(prefix="/v1", tags=["Public Marine Adapter API"])

_OFFSHORE_MISS_TIMESTAMPS: deque[float] = deque()


def _check_offshore_rate_limit(max_per_min: int) -> None:
    now = time.monotonic()
    while _OFFSHORE_MISS_TIMESTAMPS and (now - _OFFSHORE_MISS_TIMESTAMPS[0]) > 60.0:
        _OFFSHORE_MISS_TIMESTAMPS.popleft()
    if len(_OFFSHORE_MISS_TIMESTAMPS) >= max_per_min:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Offshore cache-miss lookup rate limit exceeded. Retry shortly or pass a coastal sector.",
        )
    _OFFSHORE_MISS_TIMESTAMPS.append(now)


def _slice_response(
    snapshot: MarineForecastResponseV1,
    horizon_days: int,
    granularity: Literal["3h", "6h"],
    include_daily_outlook: bool,
    requested_lat: float | None,
    requested_lon: float | None,
) -> MarineForecastResponseV1:
    start_ts = snapshot.intervals[0].timestamp_utc
    cutoff_ts = start_ts + timedelta(days=horizon_days)
    filtered = [iv for iv in snapshot.intervals if iv.timestamp_utc <= cutoff_ts]

    if granularity == "6h" and snapshot.meta.granularity_hours == 3:
        filtered = [iv for iv in filtered if iv.timestamp_utc.hour % 6 == 0] or filtered[::2]

    if not filtered:
        filtered = snapshot.intervals[:1]

    outlook = None
    if include_daily_outlook and snapshot.daily_trader_outlook is not None:
        outlook = snapshot.daily_trader_outlook[:horizon_days]

    updated_location = ForecastLocation(
        requested_lat=requested_lat,
        requested_lon=requested_lon,
        grid_lat=snapshot.location.grid_lat,
        grid_lon=snapshot.location.grid_lon,
        sector_id=snapshot.location.sector_id,
        zone_type=snapshot.location.zone_type,
        distance_to_coast_km=snapshot.location.distance_to_coast_km,
        spatial_resolution_km=snapshot.location.spatial_resolution_km,
    )
    updated_meta = ForecastMeta(
        snapshot_id=snapshot.meta.snapshot_id,
        change_hash=MarineForecastResponseV1.compute_change_hash(filtered),
        issued_at_utc=snapshot.meta.issued_at_utc,
        valid_until_utc=snapshot.meta.valid_until_utc,
        granularity_hours=6 if granularity == "6h" else snapshot.meta.granularity_hours,
        horizon_days=horizon_days,
        sources_used=snapshot.meta.sources_used,
        fallback_flags=snapshot.meta.fallback_flags,
    )

    return MarineForecastResponseV1(
        schema_version=snapshot.schema_version,
        meta=updated_meta,
        location=updated_location,
        safety_summary=snapshot.safety_summary,
        daily_trader_outlook=outlook,
        intervals=filtered,
    )


@router.get("/health")
async def get_adapter_health(request: Request) -> dict:
    store: ForecastStoreProtocol = request.app.state.forecast_store
    odisha_repo: OdishaDemoRepository | None = getattr(request.app.state, "odisha_repo", None)
    statuses = await store.get_all_upstream_statuses()
    cloud_active = any(s.cloud_cover_fallback_active for s in statuses)
    return {
        "status": "ok",
        "server_time_utc": datetime.now(timezone.utc).isoformat(),
        "demo_user_location": odisha_repo.demo_user.model_dump() if odisha_repo else None,
        "cloud_cover_fallback_active": cloud_active,
        "upstream_sources": [
            {
                "provider": s.provider.value,
                "status": s.status,
                "last_model_cycle_utc": s.last_model_cycle_utc.isoformat() if s.last_model_cycle_utc else None,
                "last_successful_sync_utc": s.last_successful_sync_utc.isoformat() if s.last_successful_sync_utc else None,
                "last_attempt_utc": s.last_attempt_utc.isoformat(),
                "cloud_cover_fallback_active": s.cloud_cover_fallback_active,
                "last_error": s.last_error,
            }
            for s in statuses
        ],
    }


@router.get(
    "/forecast/marine",
    response_model=Union[CompactMarineForecastVoiceV1, MarineForecastResponseV1],
)
async def get_marine_forecast(
    request: Request,
    lat: float | None = Query(default=None, ge=0.0, le=26.0),
    lon: float | None = Query(default=None, ge=64.0, le=98.0),
    sector: CoastalSector | None = Query(default=None),
    harbour: str | None = Query(
        default=None,
        description="Odisha harbour name or Odia alias (e.g. Paradip, Puri, Gopalpur, Dhamra, Balasore).",
    ),
    horizon_days: int = Query(default=5, ge=1, le=10),
    granularity: Literal["3h", "6h"] = Query(default="3h"),
    include_daily_outlook: bool = Query(default=True),
    compact: bool = Query(
        default=False,
        description="When true, returns a ~350-byte spoken-ready summary for Sarvam Voice Agent.",
    ),
) -> Union[CompactMarineForecastVoiceV1, MarineForecastResponseV1]:
    store: ForecastStoreProtocol = request.app.state.forecast_store
    odisha_repo: OdishaDemoRepository | None = getattr(request.app.state, "odisha_repo", None)
    settings = get_settings()

    # Resolve harbour alias or default coastal demo address when no explicit coords/sector given
    resolved_harbour_info = None
    if harbour and odisha_repo is not None:
        resolved_harbour_info = odisha_repo.resolve_harbour(harbour=harbour)
        lat = resolved_harbour_info["harbour_lat"]
        lon = resolved_harbour_info["harbour_lon"]
    elif sector is None and (lat is None or lon is None):
        if odisha_repo is not None:
            lat = odisha_repo.demo_user.lat
            lon = odisha_repo.demo_user.lon
            resolved_harbour_info = odisha_repo.resolve_harbour(lat=lat, lon=lon)
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Provide either (lat, lon), a `harbour` name, or a coastal `sector` code.",
            )

    def _finalize(
        snap: MarineForecastResponseV1,
        req_lat: float | None,
        req_lon: float | None,
    ) -> Union[CompactMarineForecastVoiceV1, MarineForecastResponseV1]:
        sliced = _slice_response(
            snap, horizon_days, granularity, include_daily_outlook, req_lat, req_lon
        )
        if compact and odisha_repo is not None:
            h_info = resolved_harbour_info or odisha_repo.resolve_harbour(
                lat=req_lat, lon=req_lon
            )
            return odisha_repo.build_compact_voice_forecast(
                snapshot=sliced,
                harbour_info=h_info,
                requested_lat=req_lat if req_lat is not None else odisha_repo.demo_user.lat,
                requested_lon=req_lon if req_lon is not None else odisha_repo.demo_user.lon,
            )
        return sliced

    # Sector-keyed lookup
    if sector is not None and (lat is None or lon is None):
        snap = await store.find_sector_snapshot(sector)
        if snap is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"No ingested forecast snapshot available yet for sector {sector.value}.",
            )
        return _finalize(snap, None, None)

    assert lat is not None and lon is not None

    # Tier 1: 0–15 km resolution-aware wet-cell lookup (snaps coastal address to wet water cell)
    hit = await store.find_nearest_wet_snapshot(lat=lat, lon=lon, max_radius_km=15.0)
    if hit is not None:
        return _finalize(hit[0], lat, lon)

    # Tier 2a: Coastal-inland tolerance (15–35 km)
    coastal_retry = await store.find_nearest_wet_snapshot(lat=lat, lon=lon, max_radius_km=35.0)
    if coastal_retry is not None:
        return _finalize(coastal_retry[0], lat, lon)

    # Tier 2b: Out-of-grid offshore coordinate -> rate-limited live point fallback
    in_ocean_bbox = (
        NORTHERN_INDIAN_OCEAN_BBOX.lat_min <= lat <= NORTHERN_INDIAN_OCEAN_BBOX.lat_max
        and NORTHERN_INDIAN_OCEAN_BBOX.lon_min <= lon <= NORTHERN_INDIAN_OCEAN_BBOX.lon_max
    )
    if in_ocean_bbox:
        _check_offshore_rate_limit(settings.offshore_miss_rate_limit_per_min)
        ingestor: OsfIngestionService = request.app.state.osf_ingestor
        try:
            snap = await ingestor.ingest_offshore_point(
                lat=lat,
                lon=lon,
                horizon_days=horizon_days,
                granularity_hours=6 if granularity == "6h" else 3,
            )
            return _finalize(snap, lat, lon)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Coordinate outside pre-cached grid and offshore fallback failed: {exc}",
            )

    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail="Coordinate is inland or outside Northern Indian Ocean coverage. Query using a `sector` or `harbour` instead.",
    )
