from datetime import datetime, timedelta, timezone

from app.models.marine_forecast import (
    FleetOutlook,
    IntervalFlag,
    Provider,
    RuleId,
    SafetyStatus,
    ZoneType,
)
from app.services.marine_engine import (
    RawMarineSample,
    build_forecast_intervals_and_summaries,
    circular_mean_deg,
    uv_to_met_wind,
    uv_to_ocean_current,
)


def test_circular_mean_and_uv_conventions():
    assert circular_mean_deg([355.0, 5.0]) == 0
    assert circular_mean_deg([350.0, 10.0], weights=[1.0, 1.0]) == 0

    # Current flowing due east (u=1, v=0) -> direction_to = 90°
    cur_spd, cur_dir = uv_to_ocean_current(1.0, 0.0)
    assert round(cur_spd, 2) == 1.0 and cur_dir == 90

    # Wind blowing toward east (u=10, v=0) comes FROM west -> direction_from = 270°
    wnd_spd, wnd_dir = uv_to_met_wind(10.0, 0.0)
    assert round(wnd_spd, 1) == 10.0 and wnd_dir == 270


def test_kallakkadal_nearshore_guardrail_and_ist_trader_outlook():
    t0 = datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)
    samples = [
        RawMarineSample(
            timestamp_utc=t0 + timedelta(hours=h),
            wind_speed_ms=7.0,
            wind_dir_from_deg=260.0,
            sig_wave_height_m=1.6,
            primary_swell_height_m=1.1,
            primary_swell_period_s=16.2,  # >= 15s & >= 1.0m nearshore -> Kallakkadal NO_VENTURE
            primary_swell_dir_from_deg=210.0,
            sea_level_height_m=0.85,      # Must be stripped nearshore for Open-Meteo!
            wave_source=Provider.OPEN_METEO_MARINE,
            physics_source=Provider.OPEN_METEO_MARINE,
        )
        for h in (0, 1, 2)
    ]

    intervals, summary, outlook, degraded = build_forecast_intervals_and_summaries(
        samples=samples,
        zone_type=ZoneType.NEARSHORE,
        granularity_hours=3,
    )
    assert len(intervals) == 1
    assert degraded is True
    assert intervals[0].ocean_physics.sea_level_height_m is None
    assert summary.overall_status == SafetyStatus.NO_VENTURE
    assert any(r.rule_id == RuleId.SWELL_SURGE_KALLAKKADAL for r in summary.triggered_rules)
    assert IntervalFlag.SWELL_SURGE_RISK in intervals[0].interval_safety.flags
    assert outlook[0].fleet_departure_outlook == FleetOutlook.SUSPENDED
