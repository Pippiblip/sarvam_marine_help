from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Sequence
from zoneinfo import ZoneInfo

from app.models.marine_forecast import (
    CurrentReading,
    DailyTraderOutlook,
    FleetOutlook,
    ForecastInterval,
    IntervalFlag,
    IntervalProvenance,
    IntervalSafety,
    OceanPhysicsReading,
    Provider,
    RiskWindow,
    RuleId,
    SafetyStatus,
    SafetySummary,
    SeverityColor,
    SwellComponent,
    TriggeredRule,
    WaveReading,
    WindReading,
    ZoneType,
)

IST = ZoneInfo("Asia/Kolkata")

STATUS_RANK: dict[SafetyStatus, int] = {
    SafetyStatus.SAFE: 0,
    SafetyStatus.CAUTION: 1,
    SafetyStatus.UNSAFE_SMALL_VESSELS: 2,
    SafetyStatus.NO_VENTURE: 3,
}

STATUS_COLOR: dict[SafetyStatus, SeverityColor] = {
    SafetyStatus.SAFE: SeverityColor.GREEN,
    SafetyStatus.CAUTION: SeverityColor.YELLOW,
    SafetyStatus.UNSAFE_SMALL_VESSELS: SeverityColor.ORANGE,
    SafetyStatus.NO_VENTURE: SeverityColor.RED,
}

STATUS_TO_FLEET_OUTLOOK: dict[SafetyStatus, FleetOutlook] = {
    SafetyStatus.SAFE: FleetOutlook.NORMAL,
    SafetyStatus.CAUTION: FleetOutlook.NORMAL,
    SafetyStatus.UNSAFE_SMALL_VESSELS: FleetOutlook.RESTRICTED_SMALL_BOATS,
    SafetyStatus.NO_VENTURE: FleetOutlook.SUSPENDED,
}


def uv_to_ocean_current(u_ms: float, v_ms: float) -> tuple[float, int]:
    """Convert eastward (u) and northward (v) current components to (speed, direction_to_deg)."""
    speed = math.hypot(u_ms, v_ms)
    direction_to = round(math.degrees(math.atan2(u_ms, v_ms))) % 360
    return speed, direction_to


def uv_to_met_wind(u_ms: float, v_ms: float) -> tuple[float, int]:
    """Convert wind components to meteorological (speed, direction_from_deg)."""
    speed = math.hypot(u_ms, v_ms)
    direction_from = round(math.degrees(math.atan2(-u_ms, -v_ms))) % 360
    return speed, direction_from


def circular_mean_deg(
    angles_deg: Sequence[float | None],
    weights: Sequence[float | None] | None = None,
) -> int | None:
    """
    Magnitude-weighted circular mean in [0, 359].
    Falls back to the angle of the highest-weight sample if opposing vectors cancel out.
    """
    pairs: list[tuple[float, float]] = []
    for idx, angle in enumerate(angles_deg):
        if angle is None or math.isnan(angle):
            continue
        w = 1.0
        if weights is not None and idx < len(weights):
            raw_w = weights[idx]
            if raw_w is not None and not math.isnan(raw_w) and raw_w > 0:
                w = raw_w
        pairs.append((angle, w))

    if not pairs:
        return None

    sin_sum = sum(w * math.sin(math.radians(a)) for a, w in pairs)
    cos_sum = sum(w * math.cos(math.radians(a)) for a, w in pairs)

    if math.hypot(sin_sum, cos_sum) < 1e-9:
        dominant_angle = max(pairs, key=lambda pair: pair[1])[0]
        return round(dominant_angle) % 360

    return round(math.degrees(math.atan2(sin_sum, cos_sum))) % 360


@dataclass(frozen=True)
class RawMarineSample:
    timestamp_utc: datetime
    wind_speed_ms: float
    wind_dir_from_deg: float
    sig_wave_height_m: float
    wave_source: Provider
    physics_source: Provider
    is_interpolated: bool = False
    wind_gust_ms: float | None = None
    mean_wave_period_s: float | None = None
    wind_wave_height_m: float | None = None
    wind_wave_period_s: float | None = None
    wind_wave_dir_from_deg: float | None = None
    primary_swell_height_m: float | None = None
    primary_swell_period_s: float | None = None
    primary_swell_dir_from_deg: float | None = None
    secondary_swell_height_m: float | None = None
    secondary_swell_period_s: float | None = None
    secondary_swell_dir_from_deg: float | None = None
    current_speed_ms: float | None = None
    current_dir_to_deg: float | None = None
    sst_c: float | None = None
    mld_m: float | None = None
    d20_m: float | None = None
    sea_level_height_m: float | None = None


def _max_opt(values: Iterable[float | None]) -> float | None:
    valid = [v for v in values if v is not None and not math.isnan(v)]
    return max(valid) if valid else None


def _mean_opt(values: Iterable[float | None]) -> float | None:
    valid = [v for v in values if v is not None and not math.isnan(v)]
    return (sum(valid) / len(valid)) if valid else None


def _floor_utc_bucket(dt: datetime, granularity_hours: int) -> datetime:
    utc = dt.astimezone(timezone.utc)
    floored_hour = (utc.hour // granularity_hours) * granularity_hours
    return utc.replace(hour=floored_hour, minute=0, second=0, microsecond=0)


@dataclass(frozen=True)
class SafetyThresholds:
    # INCOIS High Wave operational bands (significant wave height in meters)
    wave_watch_m: float = 2.0
    wave_alert_m: float = 2.8
    wave_warning_m: float = 3.5

    # INCOIS Kallakkadal (Swell Surge) coastal/nearshore triggers
    kallakkadal_min_period_s: float = 15.0
    kallakkadal_alert_height_m: float = 0.5
    kallakkadal_warning_height_m: float = 1.0
    swell_watch_period_s: float = 12.0
    swell_watch_height_m: float = 2.0

    # IMD Fishermen Squally Wind thresholds (~35 km/h caution, ~45 km/h no venture, ~55 km/h gust)
    wind_caution_ms: float = 9.7
    wind_warning_ms: float = 12.5
    wind_gust_warning_ms: float = 15.3

    # INCOIS Surface Ocean Current Watch / Alert bands
    current_watch_ms: float = 0.6
    current_alert_ms: float = 1.0


def evaluate_interval_safety(
    wind: WindReading,
    waves: WaveReading,
    currents: CurrentReading,
    zone_type: ZoneType,
    thresholds: SafetyThresholds = SafetyThresholds(),
) -> tuple[IntervalSafety, list[TriggeredRule]]:
    status = SafetyStatus.SAFE
    flags: list[IntervalFlag] = []
    rules: list[TriggeredRule] = []

    def _escalate(candidate: SafetyStatus) -> None:
        nonlocal status
        if STATUS_RANK[candidate] > STATUS_RANK[status]:
            status = candidate

    # 1. Significant Wave Height (INCOIS HWA/HWW)
    hs = waves.significant_height_m
    if hs >= thresholds.wave_warning_m:
        _escalate(SafetyStatus.NO_VENTURE)
        flags.append(IntervalFlag.HIGH_WAVE)
        rules.append(
            TriggeredRule(
                rule_id=RuleId.HIGH_WAVE_WARNING,
                parameter="waves.significant_height_m",
                observed_max=hs,
                threshold=thresholds.wave_warning_m,
                unit="m",
            )
        )
    elif hs >= thresholds.wave_alert_m:
        _escalate(SafetyStatus.UNSAFE_SMALL_VESSELS)
        flags.append(IntervalFlag.HIGH_WAVE)
        rules.append(
            TriggeredRule(
                rule_id=RuleId.HIGH_WAVE_ALERT,
                parameter="waves.significant_height_m",
                observed_max=hs,
                threshold=thresholds.wave_alert_m,
                unit="m",
            )
        )
    elif hs >= thresholds.wave_watch_m:
        _escalate(SafetyStatus.CAUTION)
        flags.append(IntervalFlag.HIGH_WAVE)
        rules.append(
            TriggeredRule(
                rule_id=RuleId.HIGH_WAVE_WATCH,
                parameter="waves.significant_height_m",
                observed_max=hs,
                threshold=thresholds.wave_watch_m,
                unit="m",
            )
        )

    # 2. Swell Surge / Kallakkadal (Coastal & Nearshore shoaling hazard)
    swell = waves.primary_swell
    if (
        zone_type in (ZoneType.NEARSHORE, ZoneType.COASTAL)
        and swell.period_s is not None
        and swell.height_m is not None
    ):
        if (
            swell.period_s >= thresholds.kallakkadal_min_period_s
            and swell.height_m >= thresholds.kallakkadal_warning_height_m
        ):
            _escalate(SafetyStatus.NO_VENTURE)
            flags.append(IntervalFlag.SWELL_SURGE_RISK)
            rules.append(
                TriggeredRule(
                    rule_id=RuleId.SWELL_SURGE_KALLAKKADAL,
                    parameter="waves.primary_swell.period_s",
                    observed_max=swell.period_s,
                    threshold=thresholds.kallakkadal_min_period_s,
                    unit="s",
                )
            )
        elif (
            swell.period_s >= thresholds.kallakkadal_min_period_s
            and swell.height_m >= thresholds.kallakkadal_alert_height_m
        ) or (
            swell.period_s >= thresholds.swell_watch_period_s
            and swell.height_m >= thresholds.swell_watch_height_m
        ):
            _escalate(SafetyStatus.UNSAFE_SMALL_VESSELS)
            flags.append(IntervalFlag.SWELL_SURGE_RISK)
            rules.append(
                TriggeredRule(
                    rule_id=RuleId.SWELL_SURGE_KALLAKKADAL,
                    parameter="waves.primary_swell.period_s",
                    observed_max=swell.period_s,
                    threshold=thresholds.kallakkadal_min_period_s,
                    unit="s",
                )
            )

    # 3. Squally Winds (IMD Fishermen Warning)
    gust_breach = wind.gust_ms is not None and wind.gust_ms >= thresholds.wind_gust_warning_ms
    if wind.speed_ms >= thresholds.wind_warning_ms or gust_breach:
        _escalate(SafetyStatus.NO_VENTURE)
        flags.append(IntervalFlag.SQUALLY_WIND)
        use_gust = gust_breach and wind.speed_ms < thresholds.wind_warning_ms
        rules.append(
            TriggeredRule(
                rule_id=RuleId.SQUALLY_WIND_WARNING,
                parameter="wind.gust_ms" if use_gust else "wind.speed_ms",
                observed_max=wind.gust_ms if use_gust else wind.speed_ms,
                threshold=thresholds.wind_gust_warning_ms if use_gust else thresholds.wind_warning_ms,
                unit="m/s",
            )
        )
    elif wind.speed_ms >= thresholds.wind_caution_ms:
        _escalate(SafetyStatus.UNSAFE_SMALL_VESSELS)
        flags.append(IntervalFlag.SQUALLY_WIND)

    # 4. Strong Surface Ocean Currents
    if currents.speed_ms is not None:
        if currents.speed_ms >= thresholds.current_alert_ms:
            _escalate(SafetyStatus.UNSAFE_SMALL_VESSELS)
            flags.append(IntervalFlag.STRONG_CURRENT)
            rules.append(
                TriggeredRule(
                    rule_id=RuleId.STRONG_SURFACE_CURRENT,
                    parameter="currents.speed_ms",
                    observed_max=currents.speed_ms,
                    threshold=thresholds.current_alert_ms,
                    unit="m/s",
                )
            )
        elif currents.speed_ms >= thresholds.current_watch_ms:
            _escalate(SafetyStatus.CAUTION)
            flags.append(IntervalFlag.STRONG_CURRENT)

    return IntervalSafety(status=status, flags=flags), rules


def build_forecast_intervals_and_summaries(
    samples: Sequence[RawMarineSample],
    zone_type: ZoneType,
    granularity_hours: int = 3,
    thresholds: SafetyThresholds = SafetyThresholds(),
) -> tuple[list[ForecastInterval], SafetySummary, list[DailyTraderOutlook], bool]:
    """
    Aggregates raw samples into canonical 3h/6h UTC intervals, applies the coastal
    Open-Meteo precision guardrail, computes deterministic safety verdicts, and
    emits both SafetySummary and IST DailyTraderOutlook.
    """
    if not samples:
        raise ValueError("Cannot build marine forecast from empty sample sequence.")

    buckets: dict[datetime, list[RawMarineSample]] = defaultdict(list)
    for sample in samples:
        buckets[_floor_utc_bucket(sample.timestamp_utc, granularity_hours)].append(sample)

    intervals: list[ForecastInterval] = []
    all_triggered_rules: list[TriggeredRule] = []
    coastal_precision_degraded = False

    for bucket_ts in sorted(buckets.keys()):
        group = buckets[bucket_ts]

        wind_dir = circular_mean_deg(
            [s.wind_dir_from_deg for s in group],
            weights=[s.wind_speed_ms for s in group],
        )
        wind = WindReading(
            speed_ms=max(s.wind_speed_ms for s in group),
            gust_ms=_max_opt(s.wind_gust_ms for s in group),
            direction_from_deg=wind_dir if wind_dir is not None else 0,
        )

        primary_swell = SwellComponent(
            height_m=_max_opt(s.primary_swell_height_m for s in group),
            period_s=_max_opt(s.primary_swell_period_s for s in group),
            direction_from_deg=circular_mean_deg(
                [s.primary_swell_dir_from_deg for s in group],
                weights=[s.primary_swell_height_m for s in group],
            ),
        )

        sec_height = _max_opt(s.secondary_swell_height_m for s in group)
        secondary_swell = (
            SwellComponent(
                height_m=sec_height,
                period_s=_max_opt(s.secondary_swell_period_s for s in group),
                direction_from_deg=circular_mean_deg(
                    [s.secondary_swell_dir_from_deg for s in group],
                    weights=[s.secondary_swell_height_m for s in group],
                ),
            )
            if sec_height is not None
            else None
        )

        waves = WaveReading(
            significant_height_m=max(s.sig_wave_height_m for s in group),
            mean_period_s=_max_opt(s.mean_wave_period_s for s in group),
            wind_wave_height_m=_max_opt(s.wind_wave_height_m for s in group),
            wind_wave_period_s=_max_opt(s.wind_wave_period_s for s in group),
            wind_wave_direction_from_deg=circular_mean_deg(
                [s.wind_wave_dir_from_deg for s in group],
                weights=[s.wind_wave_height_m for s in group],
            ),
            primary_swell=primary_swell,
            secondary_swell=secondary_swell,
        )

        currents = CurrentReading(
            speed_ms=_max_opt(s.current_speed_ms for s in group),
            direction_to_deg=circular_mean_deg(
                [s.current_dir_to_deg for s in group],
                weights=[s.current_speed_ms for s in group],
            ),
        )

        physics_source = group[0].physics_source
        wave_source = group[0].wave_source
        sea_level = _mean_opt(s.sea_level_height_m for s in group)
        if zone_type == ZoneType.NEARSHORE and physics_source == Provider.OPEN_METEO_MARINE:
            sea_level = None
            coastal_precision_degraded = True

        ocean_physics = OceanPhysicsReading(
            sst_c=_mean_opt(s.sst_c for s in group),
            mixed_layer_depth_m=_mean_opt(s.mld_m for s in group),
            d20_isotherm_m=_mean_opt(s.d20_m for s in group),
            sea_level_height_m=sea_level,
        )

        interval_safety, interval_rules = evaluate_interval_safety(
            wind=wind,
            waves=waves,
            currents=currents,
            zone_type=zone_type,
            thresholds=thresholds,
        )
        all_triggered_rules.extend(interval_rules)

        intervals.append(
            ForecastInterval(
                timestamp_utc=bucket_ts,
                wind=wind,
                waves=waves,
                currents=currents,
                ocean_physics=ocean_physics,
                interval_safety=interval_safety,
                provenance=IntervalProvenance(
                    wave_source=wave_source,
                    physics_source=physics_source,
                    is_interpolated=any(s.is_interpolated for s in group),
                ),
            )
        )

    safety_summary = _build_safety_summary(intervals, all_triggered_rules, granularity_hours)
    trader_outlook = _build_daily_trader_outlook(intervals)
    return intervals, safety_summary, trader_outlook, coastal_precision_degraded


def _build_safety_summary(
    intervals: Sequence[ForecastInterval],
    all_rules: Sequence[TriggeredRule],
    granularity_hours: int,
) -> SafetySummary:
    worst_status = max(
        (iv.interval_safety.status for iv in intervals),
        key=lambda s: STATUS_RANK[s],
    )

    peak_rules: dict[RuleId, TriggeredRule] = {}
    for rule in all_rules:
        existing = peak_rules.get(rule.rule_id)
        if existing is None or rule.observed_max > existing.observed_max:
            peak_rules[rule.rule_id] = rule

    risk_window: RiskWindow | None = None
    if worst_status != SafetyStatus.SAFE:
        step = timedelta(hours=granularity_hours)
        peak_times = [
            iv.timestamp_utc
            for iv in intervals
            if iv.interval_safety.status == worst_status
        ]
        start = peak_times[0]
        end = start + step
        for ts in peak_times[1:]:
            if ts == end:
                end = ts + step
            else:
                break
        risk_window = RiskWindow(start=start, end=end)

    return SafetySummary(
        overall_status=worst_status,
        severity_color=STATUS_COLOR[worst_status],
        highest_risk_window_utc=risk_window,
        triggered_rules=list(peak_rules.values()),
    )


def _build_daily_trader_outlook(
    intervals: Sequence[ForecastInterval],
) -> list[DailyTraderOutlook]:
    by_ist_day: dict = defaultdict(list)
    for iv in intervals:
        by_ist_day[iv.timestamp_utc.astimezone(IST).date()].append(iv)

    outlooks: list[DailyTraderOutlook] = []
    for day_ist in sorted(by_ist_day.keys()):
        day_ivs = by_ist_day[day_ist]
        worst_status = max(
            (iv.interval_safety.status for iv in day_ivs),
            key=lambda s: STATUS_RANK[s],
        )

        flag_counts: dict[IntervalFlag, int] = defaultdict(int)
        for iv in day_ivs:
            for fl in iv.interval_safety.flags:
                flag_counts[fl] += 1
        dominant = (
            max(flag_counts.items(), key=lambda kv: kv[1])[0].value
            if flag_counts
            else None
        )

        outlooks.append(
            DailyTraderOutlook(
                date_ist=day_ist,
                fleet_departure_outlook=STATUS_TO_FLEET_OUTLOOK[worst_status],
                max_significant_wave_m=max(iv.waves.significant_height_m for iv in day_ivs),
                max_wind_speed_ms=max(iv.wind.speed_ms for iv in day_ivs),
                dominant_hazard=dominant,
            )
        )
    return outlooks
