from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from enum import Enum

try:
    from enum import StrEnum
except ImportError:  # Python 3.10 compatibility
    class StrEnum(str, Enum):
        pass
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


def _quantize(step: float):
    """Snap floats to exact v2 quantization increments to prevent binary drift."""
    def _validator(v: float | None) -> float | None:
        if v is None:
            return None
        decimals = 2 if step == 0.01 else 1
        return round(round(v / step) * step, decimals)

    return _validator


def _ensure_utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_ensure_utc)]
Q01 = Annotated[float, AfterValidator(_quantize(0.1))]
Q01Opt = Annotated[float | None, AfterValidator(_quantize(0.1))]
Q001Opt = Annotated[float | None, AfterValidator(_quantize(0.01))]
Q05Opt = Annotated[float | None, AfterValidator(_quantize(0.5))]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Provider(StrEnum):
    INCOIS_WW3 = "INCOIS_WW3"
    INCOIS_ROMS = "INCOIS_ROMS"
    INCOIS_ADCIRC_SWAN = "INCOIS_ADCIRC_SWAN"
    ISRO_MOSDAC = "ISRO_MOSDAC"
    OPEN_METEO_MARINE = "OPEN_METEO_MARINE"
    CMEMS_L4 = "CMEMS_L4"
    NOAA_COASTWATCH_SST = "NOAA_COASTWATCH_SST"


class CoastalSector(StrEnum):
    GUJARAT = "GUJARAT"
    MAHARASHTRA = "MAHARASHTRA"
    GOA = "GOA"
    KARNATAKA = "KARNATAKA"
    KERALA = "KERALA"
    SOUTH_TAMIL_NADU = "SOUTH_TAMIL_NADU"
    NORTH_TAMIL_NADU = "NORTH_TAMIL_NADU"
    SOUTH_ANDHRA_PRADESH = "SOUTH_ANDHRA_PRADESH"
    NORTH_ANDHRA_PRADESH = "NORTH_ANDHRA_PRADESH"
    ODISHA = "ODISHA"
    WEST_BENGAL = "WEST_BENGAL"
    ANDAMAN_NICOBAR = "ANDAMAN_NICOBAR"
    LAKSHADWEEP = "LAKSHADWEEP"
    OPEN_OCEAN = "OPEN_OCEAN"


class ZoneType(StrEnum):
    NEARSHORE = "NEARSHORE"
    COASTAL = "COASTAL"
    OFFSHORE = "OFFSHORE"


class SafetyStatus(StrEnum):
    SAFE = "SAFE"
    CAUTION = "CAUTION"
    UNSAFE_SMALL_VESSELS = "UNSAFE_SMALL_VESSELS"
    NO_VENTURE = "NO_VENTURE"


class SeverityColor(StrEnum):
    GREEN = "GREEN"
    YELLOW = "YELLOW"
    ORANGE = "ORANGE"
    RED = "RED"


class RuleId(StrEnum):
    HIGH_WAVE_WATCH = "HIGH_WAVE_WATCH"
    HIGH_WAVE_ALERT = "HIGH_WAVE_ALERT"
    HIGH_WAVE_WARNING = "HIGH_WAVE_WARNING"
    SWELL_SURGE_KALLAKKADAL = "SWELL_SURGE_KALLAKKADAL"
    SQUALLY_WIND_WARNING = "SQUALLY_WIND_WARNING"
    STRONG_SURFACE_CURRENT = "STRONG_SURFACE_CURRENT"


class IntervalFlag(StrEnum):
    HIGH_WAVE = "HIGH_WAVE"
    SWELL_SURGE_RISK = "SWELL_SURGE_RISK"
    SQUALLY_WIND = "SQUALLY_WIND"
    STRONG_CURRENT = "STRONG_CURRENT"


class FleetOutlook(StrEnum):
    NORMAL = "NORMAL"
    RESTRICTED_SMALL_BOATS = "RESTRICTED_SMALL_BOATS"
    SUSPENDED = "SUSPENDED"


class SourceRecord(StrictModel):
    provider: Provider
    model_cycle_utc: UtcDatetime
    ingested_at_utc: UtcDatetime


class FallbackFlags(StrictModel):
    cloud_cover_fallback_active: bool = False
    open_meteo_backup_active: bool = False
    coastal_precision_degraded: bool = False
    stale_upstream_cycle: bool = False


class ForecastMeta(StrictModel):
    snapshot_id: str
    change_hash: str = Field(pattern=r"^[a-f0-9]{16,64}$")
    issued_at_utc: UtcDatetime
    valid_until_utc: UtcDatetime
    granularity_hours: Literal[3, 6]
    horizon_days: int = Field(ge=1, le=10)
    sources_used: list[SourceRecord] = Field(min_length=1)
    fallback_flags: FallbackFlags


class ForecastLocation(StrictModel):
    requested_lat: float | None = Field(default=None, ge=-10, le=30)
    requested_lon: float | None = Field(default=None, ge=50, le=105)
    grid_lat: float = Field(ge=-10, le=30)
    grid_lon: float = Field(ge=50, le=105)
    sector_id: CoastalSector
    zone_type: ZoneType
    distance_to_coast_km: float | None = Field(default=None, ge=0)
    spatial_resolution_km: float = Field(gt=0)


class RiskWindow(StrictModel):
    start: UtcDatetime
    end: UtcDatetime

    @model_validator(mode="after")
    def _validate_order(self) -> RiskWindow:
        if self.end < self.start:
            raise ValueError("RiskWindow.end must be >= RiskWindow.start")
        return self


class TriggeredRule(StrictModel):
    rule_id: RuleId
    parameter: str
    observed_max: float
    threshold: float
    unit: str


class SafetySummary(StrictModel):
    overall_status: SafetyStatus
    severity_color: SeverityColor
    highest_risk_window_utc: RiskWindow | None = None
    triggered_rules: list[TriggeredRule] = Field(default_factory=list)


class DailyTraderOutlook(StrictModel):
    date_ist: date
    fleet_departure_outlook: FleetOutlook
    max_significant_wave_m: Q01 = Field(ge=0)
    max_wind_speed_ms: Q01 = Field(ge=0)
    dominant_hazard: str | None = None


class WindReading(StrictModel):
    speed_ms: Q01 = Field(ge=0, le=100)
    gust_ms: Q01Opt = Field(default=None, ge=0, le=120)
    direction_from_deg: int = Field(ge=0, le=359)


class SwellComponent(StrictModel):
    height_m: Q01Opt = Field(default=None, ge=0, le=20)
    period_s: Q01Opt = Field(default=None, ge=0, le=35)
    direction_from_deg: int | None = Field(default=None, ge=0, le=359)


class WaveReading(StrictModel):
    significant_height_m: Q01 = Field(ge=0, le=25)
    mean_period_s: Q01Opt = Field(default=None, ge=0, le=35)
    wind_wave_height_m: Q01Opt = Field(default=None, ge=0, le=25)
    wind_wave_period_s: Q01Opt = Field(default=None, ge=0, le=25)
    wind_wave_direction_from_deg: int | None = Field(default=None, ge=0, le=359)
    primary_swell: SwellComponent
    secondary_swell: SwellComponent | None = None


class CurrentReading(StrictModel):
    speed_ms: Q001Opt = Field(default=None, ge=0, le=5)
    direction_to_deg: int | None = Field(default=None, ge=0, le=359)


class OceanPhysicsReading(StrictModel):
    sst_c: Q01Opt = Field(default=None, ge=-2, le=40)
    mixed_layer_depth_m: Q05Opt = Field(default=None, ge=0, le=500)
    d20_isotherm_m: Q05Opt = Field(default=None, ge=0, le=500)
    sea_level_height_m: Q001Opt = Field(default=None, ge=-10, le=15)


class IntervalSafety(StrictModel):
    status: SafetyStatus
    flags: list[IntervalFlag] = Field(default_factory=list)


class IntervalProvenance(StrictModel):
    wave_source: Provider
    physics_source: Provider
    is_interpolated: bool = False


class ForecastInterval(StrictModel):
    timestamp_utc: UtcDatetime
    wind: WindReading
    waves: WaveReading
    currents: CurrentReading
    ocean_physics: OceanPhysicsReading
    interval_safety: IntervalSafety
    provenance: IntervalProvenance


class MarineForecastResponseV1(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    meta: ForecastMeta
    location: ForecastLocation
    safety_summary: SafetySummary
    daily_trader_outlook: list[DailyTraderOutlook] | None = None
    intervals: list[ForecastInterval] = Field(min_length=1)

    @staticmethod
    def compute_change_hash(intervals: list[ForecastInterval]) -> str:
        """Deterministic SHA-256 hash over quantized intervals for v2 delta sync."""
        canonical = json.dumps(
            [iv.model_dump(mode="json") for iv in intervals],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()[:32]


# --- Internal Ingestion Request/Response Contracts ---

class OsfIngestRequest(StrictModel):
    mode: Literal["sector_batch", "point_fallback"] = "sector_batch"
    sectors: list[CoastalSector] | None = None
    lat: float | None = Field(default=None, ge=0.0, le=26.0)
    lon: float | None = Field(default=None, ge=64.0, le=98.0)
    horizon_days: int = Field(default=7, ge=1, le=10)
    granularity_hours: Literal[3, 6] = 3
    force_open_meteo_backup: bool = False
    skip_if_unchanged: bool = True


class OsfIngestReport(StrictModel):
    snapshot_id: str
    mode: str
    cells_upserted: int
    cells_skipped_unchanged: int
    quarantined_value_count: int
    interpolated_point_count: int
    cloud_cover_fallback_triggered: bool
    open_meteo_backup_used: bool
    mosdac_cycle_fresh: bool | None
    errors: list[str] = Field(default_factory=list)
