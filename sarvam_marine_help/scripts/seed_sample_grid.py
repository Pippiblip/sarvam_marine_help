"""
Seed a local PostGIS Forecast Store with one realistic wet coastal cell per INCOIS sector
(13 coastal sectors) using synthetic data—ideal for immediately testing GET /v1/forecast/marine.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import asyncpg

from app.config import get_settings
from app.models.marine_forecast import (
    CoastalSector,
    FallbackFlags,
    ForecastLocation,
    ForecastMeta,
    MarineForecastResponseV1,
    Provider,
    SourceRecord,
    ZoneType,
)
from app.services.forecast_store import GridCellRecord, PostGISForecastStore, UpstreamHealthRecord
from app.services.marine_engine import RawMarineSample, build_forecast_intervals_and_summaries

SAMPLE_COASTAL_POINTS: list[tuple[CoastalSector, float, float, float, float]] = [
    # (sector, lat, lon, base_wave_m, base_swell_period_s)
    (CoastalSector.GUJARAT, 20.90, 70.35, 1.4, 9.5),
    (CoastalSector.MAHARASHTRA, 18.92, 72.75, 1.8, 10.5),
    (CoastalSector.GOA, 15.42, 73.72, 1.6, 11.0),
    (CoastalSector.KARNATAKA, 12.88, 74.75, 1.9, 11.5),
    (CoastalSector.KERALA, 9.93, 76.18, 2.2, 16.0),  # Triggers Kallakkadal swell surge alert!
    (CoastalSector.SOUTH_TAMIL_NADU, 8.08, 77.55, 2.1, 15.5),
    (CoastalSector.NORTH_TAMIL_NADU, 13.08, 80.32, 1.5, 10.0),
    (CoastalSector.SOUTH_ANDHRA_PRADESH, 15.80, 80.95, 1.7, 9.8),
    (CoastalSector.NORTH_ANDHRA_PRADESH, 17.68, 83.35, 1.9, 10.2),
    (CoastalSector.ODISHA, 19.80, 85.90, 2.4, 11.0),
    (CoastalSector.WEST_BENGAL, 21.55, 88.15, 1.6, 9.0),
    (CoastalSector.ANDAMAN_NICOBAR, 11.62, 92.78, 1.7, 11.2),
    (CoastalSector.LAKSHADWEEP, 10.56, 72.62, 2.0, 12.0),
]


async def main() -> None:
    settings = get_settings()
    pool = await asyncpg.create_pool(dsn=settings.database_url)
    store = PostGISForecastStore(pool=pool)

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    snapshot_id = f"seed-{now.strftime('%Y%m%dT%H%M%SZ')}"

    for sector, lat, lon, base_wave, swell_period in SAMPLE_COASTAL_POINTS:
        samples = [
            RawMarineSample(
                timestamp_utc=now + timedelta(hours=3 * step),
                wind_speed_ms=6.5 + (step % 4) * 0.8,
                wind_dir_from_deg=(245 + step * 5) % 360,
                sig_wave_height_m=base_wave + (0.2 if step % 3 == 0 else 0.0),
                mean_wave_period_s=8.5,
                wind_wave_height_m=max(0.4, base_wave - 0.6),
                primary_swell_height_m=1.1,
                primary_swell_period_s=swell_period,
                primary_swell_dir_from_deg=210.0,
                current_speed_ms=0.35,
                current_dir_to_deg=155.0,
                sst_c=29.2,
                mld_m=32.0,
                sea_level_height_m=0.42,
                wave_source=Provider.INCOIS_WW3,
                physics_source=Provider.INCOIS_ROMS,
            )
            for step in range(40)  # 5 days at 3-hour steps
        ]

        cell = GridCellRecord(
            cell_key=f"INCOIS_WW3:{lat:.4f}:{lon:.4f}",
            provider=Provider.INCOIS_WW3,
            sector_id=sector,
            zone_type=ZoneType.NEARSHORE,
            grid_lat=lat,
            grid_lon=lon,
            spatial_resolution_km=4.0,
            distance_to_coast_km=3.5,
        )
        intervals, summary, outlook, degraded = build_forecast_intervals_and_summaries(
            samples=samples, zone_type=cell.zone_type, granularity_hours=3
        )
        snap = MarineForecastResponseV1(
            meta=ForecastMeta(
                snapshot_id=snapshot_id,
                change_hash=MarineForecastResponseV1.compute_change_hash(intervals),
                issued_at_utc=now,
                valid_until_utc=now + timedelta(hours=6),
                granularity_hours=3,
                horizon_days=5,
                sources_used=[
                    SourceRecord(
                        provider=Provider.INCOIS_WW3,
                        model_cycle_utc=now,
                        ingested_at_utc=now,
                    )
                ],
                fallback_flags=FallbackFlags(coastal_precision_degraded=degraded),
            ),
            location=ForecastLocation(
                grid_lat=lat,
                grid_lon=lon,
                sector_id=sector,
                zone_type=cell.zone_type,
                distance_to_coast_km=cell.distance_to_coast_km,
                spatial_resolution_km=cell.spatial_resolution_km,
            ),
            safety_summary=summary,
            daily_trader_outlook=outlook,
            intervals=intervals,
        )
        await store.upsert_snapshot(cell, snap)

    await store.record_upstream_status(
        UpstreamHealthRecord(
            provider=Provider.INCOIS_WW3,
            last_model_cycle_utc=now,
            last_successful_sync_utc=now,
            last_attempt_utc=now,
            status="OK",
        )
    )
    await pool.close()
    print(f"Seeded {len(SAMPLE_COASTAL_POINTS)} wet coastal grid cells across all 13 INCOIS sectors.")


if __name__ == "__main__":
    asyncio.run(main())
