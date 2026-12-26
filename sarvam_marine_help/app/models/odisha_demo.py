from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models.marine_forecast import CoastalSector, SafetyStatus, SeverityColor

try:
    from enum import StrEnum
except ImportError:  # Python 3.10 compatibility
    class StrEnum(str, Enum):
        pass


class DemoModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmergencyCategory(StrEnum):
    ENGINE_FAILURE = "ENGINE_FAILURE"
    BOAT_SINKING = "BOAT_SINKING"
    FIRE = "FIRE"
    MEDICAL = "MEDICAL"
    LOST_AT_SEA = "LOST_AT_SEA"
    WEATHER_STRANDED = "WEATHER_STRANDED"


class DemoUserLocation(DemoModel):
    user_id: str
    name: str
    role: str
    preferred_language: str
    address: str
    lat: float
    lon: float
    default_harbour: str
    sector_id: CoastalSector


class CompactMarineForecastVoiceV1(DemoModel):
    """Low-latency, ~350-byte spoken-ready projection for Sarvam Marine_bot tool calls."""

    schema_version: Literal["1.0.0-voice"] = "1.0.0-voice"
    user_address: str
    harbour_name: str
    harbour_id: str
    snapped_offshore_km: float
    safety_status: SafetyStatus
    severity_color: SeverityColor
    wave_height_m: float
    next_24h_peak_wave_m: float
    wind_speed_kmh: int
    wind_direction_compass: str
    swell_period_s: float | None = None
    kallakkadal_risk: bool
    sst_c: float | None = None
    triggered_alerts: list[str] = Field(default_factory=list)
    active_ban_notice: str | None = None
    trader_5day_outlook: str
    data_freshness_ist: str
    sources: list[str]


class PfzZoneEntry(DemoModel):
    harbour_id: str
    harbour_name: str
    district: str
    direction_from_harbour: str
    bearing_deg: int
    distance_km_range: str
    depth_m_range: str
    wind_shift_guidance: str
    likely_species: list[str]
    valid_until_ist: str
    source_status: Literal["LIVE_INCOIS", "CACHED_FALLBACK"]


class PfzAdvisoryResponseV1(DemoModel):
    sector_id: CoastalSector = CoastalSector.ODISHA
    language: str = "od-IN"
    user_address: str
    resolved_harbour: str
    ban_active: bool
    ban_notice: str | None = None
    advisory_suspended: bool = False
    zones: list[PfzZoneEntry]
    issued_at_ist: str


class HazardAlertItem(DemoModel):
    hazard_id: str
    hazard_type: Literal[
        "HIGH_WAVE",
        "SWELL_SURGE_KALLAKKADAL",
        "SQUALLY_WIND",
        "ALGAL_BLOOM_ABIS",
        "FISHING_BAN",
        "CYCLONE_WATCH",
    ]
    severity: Literal["INFO", "WATCH", "ALERT", "WARNING"]
    affected_area: str
    headline: str
    action_advice: str
    source: str
    valid_until_ist: str


class HazardAlertsResponseV1(DemoModel):
    sector_id: CoastalSector = CoastalSector.ODISHA
    user_address: str
    resolved_harbour: str
    overall_status: SafetyStatus
    active_count: int
    alerts: list[HazardAlertItem]
    checked_at_ist: str


class SosDistressRequestV1(DemoModel):
    vessel_or_caller_id: str = Field(default="demo-odisha-001")
    emergency_type: EmergencyCategory = EmergencyCategory.ENGINE_FAILURE
    lat: float | None = Field(default=None, ge=0.0, le=26.0)
    lon: float | None = Field(default=None, ge=64.0, le=98.0)
    harbour: str | None = None
    people_on_board: int = Field(default=4, ge=1, le=50)
    battery_percent: int | None = Field(default=None, ge=0, le=100)
    caller_notes: str | None = None
    transport_channel: Literal["VOICE_AGENT", "HTTP", "SMS", "DAT_SG", "LORA"] = "VOICE_AGENT"


class SosDistressResponseV1(DemoModel):
    ticket_id: str
    status: Literal["DISPATCHED_TO_MRCC", "LOGGED_PENDING_ACK"]
    recorded_at_ist: str
    reported_address_or_coords: str
    lat: float
    lon: float
    emergency_type: EmergencyCategory
    assigned_mrcc: str
    coast_guard_helpline: str
    vhf_channel: str
    nearest_safe_harbour: str
    nearest_cyclone_shelter: str
    return_distance_km: float
    return_bearing_deg: int
    return_bearing_compass: str
    spoken_confirmation_hint: str
