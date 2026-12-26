"""
Generates a ready-to-run data/odisha_snapshot.json for all 5 Odisha harbours without
requiring live network calls—useful for immediate local boot and CI tests.
Overwrite anytime with live Bay of Bengal data using: python -m scripts.fetch_odisha_live
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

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
from app.services.marine_engine import RawMarineSample, build_forecast_intervals_and_summaries

HARBOUR_SEED_PROFILES = {
    # (base_wave_m, wind_ms, swell_h_m, swell_p_s, sst_c)
    "PARADIP": (2.1, 7.8, 1.0, 11.5, 26.8),     # CAUTION (High Wave Watch >= 2.0m) + active Olive Ridley ban
    "PURI": (1.6, 6.4, 0.9, 10.8, 27.1),        # SAFE
    "GOPALPUR": (1.9, 7.2, 1.1, 15.6, 27.3),    # NO_VENTURE (Kallakkadal Swell Surge >= 15s & >= 1.0m)
    "DHAMRA": (1.5, 6.0, 0.7, 9.8, 26.4),       # SAFE
    "BALASORE": (1.3, 5.5, 0.6, 9.2, 26.1),     # SAFE
}


def generate_seed_snapshot(
    registry_path: Path = Path("data/odisha_registry.json"),
    snapshot_path: Path = Path("data/odisha_snapshot.json"),
    now_utc: datetime | None = None,
) -> Path:
    now = (now_utc or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    snapshot_id = f"odisha-seed-{now.strftime('%Y%m%dT%H%M%SZ')}"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    forecasts_out = []
    for h in registry["harbours"]:
        hid = h["harbour_id"]
        base_wave, base_wind, swell_h, swell_p, sst = HARBOUR_SEED_PROFILES[hid]
        lat = float(h["wet_anchor_lat"])
        lon = float(h["wet_anchor_lon"])

        samples = [
            RawMarineSample(
                timestamp_utc=now + timedelta(hours=3 * step),
                wind_speed_ms=base_wind + (1.2 if step in (24, 25, 26) else 0.0),
                wind_gust_ms=base_wind + 2.8,
                wind_dir_from_deg=(45 + step * 3) % 360,
                sig_wave_height_m=base_wave + (0.8 if step in (24, 25, 26) else 0.0),
                mean_wave_period_s=8.8,
                wind_wave_height_m=max(0.4, base_wave - 0.7),
                primary_swell_height_m=swell_h,
                primary_swell_period_s=swell_p,
                primary_swell_dir_from_deg=175.0,
                current_speed_ms=0.38,
                current_dir_to_deg=210.0,
                sst_c=sst,
                mld_m=34.0,
                sea_level_height_m=0.35,
                wave_source=Provider.INCOIS_WW3,
                physics_source=Provider.INCOIS_ROMS,
            )
            for step in range(40)  # 5 days x 3h
        ]

        intervals, summary, outlook, degraded = build_forecast_intervals_and_summaries(
            samples=samples,
            zone_type=ZoneType.NEARSHORE,
            granularity_hours=3,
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
                sector_id=CoastalSector.ODISHA,
                zone_type=ZoneType.NEARSHORE,
                distance_to_coast_km=float(h["distance_to_coast_km"]),
                spatial_resolution_km=4.0,
            ),
            safety_summary=summary,
            daily_trader_outlook=outlook,
            intervals=intervals,
        )
        forecasts_out.append(
            {
                "harbour_id": hid,
                "cell": {
                    "cell_key": f"INCOIS_WW3:{lat:.4f}:{lon:.4f}",
                    "provider": Provider.INCOIS_WW3.value,
                    "sector_id": CoastalSector.ODISHA.value,
                    "zone_type": ZoneType.NEARSHORE.value,
                    "grid_lat": lat,
                    "grid_lon": lon,
                    "spatial_resolution_km": 4.0,
                    "distance_to_coast_km": float(h["distance_to_coast_km"]),
                },
                "snapshot": snap.model_dump(mode="json"),
            }
        )

    payload = {
        "generated_at_utc": now.isoformat(),
        "snapshot_id": snapshot_id,
        "forecasts": forecasts_out,
        "pfz_by_harbour": {},
        "hazards": [],
        "upstream_statuses": [
            {
                "provider": Provider.INCOIS_WW3.value,
                "last_model_cycle_utc": now.isoformat(),
                "last_successful_sync_utc": now.isoformat(),
                "last_attempt_utc": now.isoformat(),
                "status": "OK",
                "cloud_cover_fallback_active": False,
                "last_error": None,
            }
        ],
    }
    snapshot_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return snapshot_path


if __name__ == "__main__":
    out = generate_seed_snapshot()
    print(f"Seeded Odisha demo snapshot at {out}")
