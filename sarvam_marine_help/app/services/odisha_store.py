from __future__ import annotations

import json
import math
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from app.models.marine_forecast import (
    CoastalSector,
    MarineForecastResponseV1,
    Provider,
    RuleId,
    SafetyStatus,
    ZoneType,
)
from app.models.odisha_demo import (
    CompactMarineForecastVoiceV1,
    DemoUserLocation,
    HazardAlertItem,
    HazardAlertsResponseV1,
    PfzAdvisoryResponseV1,
    PfzZoneEntry,
    SosDistressRequestV1,
    SosDistressResponseV1,
)
from app.services.forecast_store import (
    ForecastStoreProtocol,
    GridCellRecord,
    UpstreamHealthRecord,
    haversine_km,
)

IST = ZoneInfo("Asia/Kolkata")

COMPASS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def deg_to_compass(deg: float | None) -> str:
    if deg is None:
        return "variable"
    idx = int(((deg % 360.0) + 22.5) // 45.0) % 8
    return COMPASS_8[idx]


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> int:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return round(math.degrees(math.atan2(y, x))) % 360


def is_date_in_seasonal_window(
    check_date: date,
    start_month: int,
    start_day: int,
    end_month: int,
    end_day: int,
) -> bool:
    """Handles both same-year windows (Apr 15–Jun 14) and year-wrapping windows (Nov 1–May 31)."""
    cur = (check_date.month, check_date.day)
    start = (start_month, start_day)
    end = (end_month, end_day)
    if start <= end:
        return start <= cur <= end
    return cur >= start or cur <= end


class OdishaDemoRepository:
    """
    Loads the curated Odisha coastal registry (default demo user near Paradip coast,
    5 Odisha harbours, MRSC Paradip, active bans) plus the pre-fetched Odisha snapshot.
    """

    def __init__(
        self,
        registry_path: str | Path = "data/odisha_registry.json",
        snapshot_path: str | Path = "data/odisha_snapshot.json",
        demo_user_override: dict[str, Any] | None = None,
    ) -> None:
        self._registry_path = Path(registry_path)
        self._snapshot_path = Path(snapshot_path)

        raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
        user_data = dict(raw["demo_user"])
        if demo_user_override:
            user_data.update({k: v for k, v in demo_user_override.items() if v is not None})

        self.demo_user = DemoUserLocation(
            user_id=user_data["user_id"],
            name=user_data["name"],
            role=user_data["role"],
            preferred_language=user_data["preferred_language"],
            address=user_data["address"],
            lat=float(user_data["lat"]),
            lon=float(user_data["lon"]),
            default_harbour=user_data["default_harbour"],
            sector_id=CoastalSector(user_data["sector_id"]),
        )
        self.mrcc: dict[str, Any] = raw["mrcc_jurisdiction"]
        self.seasonal_bans: list[dict[str, Any]] = raw["seasonal_bans"]
        self.harbours: dict[str, dict[str, Any]] = {
            h["harbour_id"]: h for h in raw["harbours"]
        }
        self._alias_to_id: dict[str, str] = {}
        for hid, h in self.harbours.items():
            self._alias_to_id[hid.lower()] = hid
            for alias in h.get("aliases", []):
                self._alias_to_id[alias.strip().lower()] = hid

        self.live_pfz_by_harbour: dict[str, dict[str, Any]] = {}
        self.live_hazards: list[dict[str, Any]] = []
        self.sos_incidents: list[SosDistressResponseV1] = []

    def resolve_harbour(
        self,
        harbour: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> dict[str, Any]:
        """Resolve an explicit harbour name/alias, nearest coordinate, or default coastal demo user."""
        if harbour:
            key = harbour.strip().lower()
            if key in self._alias_to_id:
                return self.harbours[self._alias_to_id[key]]
            for alias, hid in self._alias_to_id.items():
                if alias in key or key in alias:
                    return self.harbours[hid]

        ref_lat = lat if lat is not None else self.demo_user.lat
        ref_lon = lon if lon is not None else self.demo_user.lon
        return min(
            self.harbours.values(),
            key=lambda h: haversine_km(ref_lat, ref_lon, h["harbour_lat"], h["harbour_lon"]),
        )

    def get_active_bans(self, harbour_id: str, now_ist: datetime | None = None) -> list[dict[str, Any]]:
        today = (now_ist or datetime.now(IST)).date()
        active: list[dict[str, Any]] = []
        for ban in self.seasonal_bans:
            if harbour_id not in ban["affected_harbours"]:
                continue
            if is_date_in_seasonal_window(
                today,
                ban["start_month"],
                ban["start_day"],
                ban["end_month"],
                ban["end_day"],
            ):
                active.append(ban)
        return active

    async def hydrate_forecast_store(self, store: ForecastStoreProtocol) -> int:
        """Load pre-fetched Odisha snapshots from disk into the Forecast Store at startup."""
        if not self._snapshot_path.exists():
            return 0
        blob = json.loads(self._snapshot_path.read_text(encoding="utf-8"))
        count = 0
        for item in blob.get("forecasts", []):
            snap = MarineForecastResponseV1.model_validate(item["snapshot"])
            cell_dict = item["cell"]
            cell = GridCellRecord(
                cell_key=cell_dict["cell_key"],
                provider=Provider(cell_dict["provider"]),
                sector_id=CoastalSector(cell_dict["sector_id"]),
                zone_type=ZoneType(cell_dict["zone_type"]),
                grid_lat=float(cell_dict["grid_lat"]),
                grid_lon=float(cell_dict["grid_lon"]),
                spatial_resolution_km=float(cell_dict["spatial_resolution_km"]),
                distance_to_coast_km=float(cell_dict["distance_to_coast_km"]),
                is_wet=True,
                has_valid_wave=True,
            )
            await store.upsert_snapshot(cell, snap)
            count += 1

        self.live_pfz_by_harbour = blob.get("pfz_by_harbour", {})
        self.live_hazards = blob.get("hazards", [])

        for st in blob.get("upstream_statuses", []):
            await store.record_upstream_status(
                UpstreamHealthRecord(
                    provider=Provider(st["provider"]),
                    last_model_cycle_utc=(
                        datetime.fromisoformat(st["last_model_cycle_utc"])
                        if st.get("last_model_cycle_utc")
                        else None
                    ),
                    last_successful_sync_utc=(
                        datetime.fromisoformat(st["last_successful_sync_utc"])
                        if st.get("last_successful_sync_utc")
                        else None
                    ),
                    last_attempt_utc=datetime.fromisoformat(st["last_attempt_utc"]),
                    status=st["status"],
                    cloud_cover_fallback_active=bool(st.get("cloud_cover_fallback_active", False)),
                    last_error=st.get("last_error"),
                )
            )
        return count

    def build_compact_voice_forecast(
        self,
        snapshot: MarineForecastResponseV1,
        harbour_info: dict[str, Any],
        requested_lat: float,
        requested_lon: float,
    ) -> CompactMarineForecastVoiceV1:
        now_ist = datetime.now(IST)
        first = snapshot.intervals[0]
        next_24h = snapshot.intervals[:8]  # 8 x 3h = 24h
        peak_wave_24h = max(iv.waves.significant_height_m for iv in next_24h)
        wind_kmh = round(first.wind.speed_ms * 3.6)

        kallakkadal = any(
            r.rule_id == RuleId.SWELL_SURGE_KALLAKKADAL
            for r in snapshot.safety_summary.triggered_rules
        )
        bans = self.get_active_bans(harbour_info["harbour_id"], now_ist)
        ban_notice = bans[0]["summary"] if bans else None

        # Compact 5-day fishmonger / trader fleet outlook string
        trader_parts: list[str] = []
        for day in (snapshot.daily_trader_outlook or [])[:5]:
            day_label = day.date_ist.strftime("%b %d")
            trader_parts.append(f"{day_label}: {day.fleet_departure_outlook.value} (max {day.max_significant_wave_m}m)")
        trader_summary = "; ".join(trader_parts) if trader_parts else "NORMAL next 5 days"

        snap_dist = round(
            haversine_km(
                requested_lat,
                requested_lon,
                snapshot.location.grid_lat,
                snapshot.location.grid_lon,
            ),
            1,
        )

        return CompactMarineForecastVoiceV1(
            user_address=self.demo_user.address,
            harbour_name=harbour_info["name"],
            harbour_id=harbour_info["harbour_id"],
            snapped_offshore_km=snap_dist,
            safety_status=snapshot.safety_summary.overall_status,
            severity_color=snapshot.safety_summary.severity_color,
            wave_height_m=first.waves.significant_height_m,
            next_24h_peak_wave_m=peak_wave_24h,
            wind_speed_kmh=wind_kmh,
            wind_direction_compass=deg_to_compass(first.wind.direction_from_deg),
            swell_period_s=first.waves.primary_swell.period_s,
            kallakkadal_risk=kallakkadal,
            sst_c=first.ocean_physics.sst_c,
            triggered_alerts=[r.rule_id.value for r in snapshot.safety_summary.triggered_rules],
            active_ban_notice=ban_notice,
            trader_5day_outlook=trader_summary,
            data_freshness_ist=snapshot.meta.issued_at_utc.astimezone(IST).strftime("%Y-%m-%d %H:%M IST"),
            sources=[s.provider.value for s in snapshot.meta.sources_used],
        )

    def get_pfz_advisory(
        self,
        harbour: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        lang: str = "od-IN",
    ) -> PfzAdvisoryResponseV1:
        now_ist = datetime.now(IST)
        h_info = self.resolve_harbour(harbour=harbour, lat=lat, lon=lon)
        hid = h_info["harbour_id"]
        bans = self.get_active_bans(hid, now_ist)

        live_row = self.live_pfz_by_harbour.get(hid)
        src = live_row if live_row else h_info["fallback_pfz"]
        source_status = "LIVE_INCOIS" if live_row else "CACHED_FALLBACK"
        valid_until = (now_ist + timedelta(hours=24)).strftime("%Y-%m-%d 18:00 IST")

        entry = PfzZoneEntry(
            harbour_id=hid,
            harbour_name=h_info["name"],
            district=h_info["district"],
            direction_from_harbour=src["direction_from_harbour"],
            bearing_deg=int(src["bearing_deg"]),
            distance_km_range=f"{src['distance_min_km']}–{src['distance_max_km']} km",
            depth_m_range=f"{src['depth_min_m']}–{src['depth_max_m']} m",
            wind_shift_guidance=src["wind_shift_guidance"],
            likely_species=list(src["likely_species"]),
            valid_until_ist=valid_until,
            source_status=source_status,  # type: ignore[arg-type]
        )
        return PfzAdvisoryResponseV1(
            sector_id=CoastalSector.ODISHA,
            language=lang,
            user_address=self.demo_user.address,
            resolved_harbour=h_info["name"],
            ban_active=bool(bans),
            ban_notice=bans[0]["summary"] if bans else None,
            advisory_suspended=False,
            zones=[entry],
            issued_at_ist=now_ist.strftime("%Y-%m-%d %H:%M IST"),
        )

    def get_hazard_alerts(
        self,
        snapshot: MarineForecastResponseV1 | None,
        harbour: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
    ) -> HazardAlertsResponseV1:
        now_ist = datetime.now(IST)
        h_info = self.resolve_harbour(harbour=harbour, lat=lat, lon=lon)
        hid = h_info["harbour_id"]
        valid_until = (now_ist + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M IST")

        alerts: list[HazardAlertItem] = []
        overall = snapshot.safety_summary.overall_status if snapshot else SafetyStatus.SAFE

        # 1. Deterministic threshold hazards from latest ingested snapshot
        if snapshot:
            for rule in snapshot.safety_summary.triggered_rules:
                if rule.rule_id == RuleId.SWELL_SURGE_KALLAKKADAL:
                    alerts.append(
                        HazardAlertItem(
                            hazard_id=f"KALLAKKADAL-{hid}",
                            hazard_type="SWELL_SURGE_KALLAKKADAL",
                            severity="WARNING" if overall == SafetyStatus.NO_VENTURE else "ALERT",
                            affected_area=f"{h_info['name']} Coast",
                            headline=f"Long-period swell surge ({rule.observed_max}s) along {h_info['district']} coast",
                            action_advice="Avoid anchoring small boats near surf zone; pull country craft ashore.",
                            source="INCOIS_DETERMINISTIC_RULES",
                            valid_until_ist=valid_until,
                        )
                    )
                elif rule.rule_id in (RuleId.HIGH_WAVE_WATCH, RuleId.HIGH_WAVE_ALERT, RuleId.HIGH_WAVE_WARNING):
                    sev = "WARNING" if rule.rule_id == RuleId.HIGH_WAVE_WARNING else (
                        "ALERT" if rule.rule_id == RuleId.HIGH_WAVE_ALERT else "WATCH"
                    )
                    alerts.append(
                        HazardAlertItem(
                            hazard_id=f"HWA-{hid}",
                            hazard_type="HIGH_WAVE",
                            severity=sev,  # type: ignore[arg-type]
                            affected_area=f"{h_info['name']} Offshore",
                            headline=f"High waves up to {rule.observed_max} m forecast off {h_info['district']}",
                            action_advice="Small and traditional fishing boats should stay cautious or defer venturing out.",
                            source="INCOIS_DETERMINISTIC_RULES",
                            valid_until_ist=valid_until,
                        )
                    )
                elif rule.rule_id == RuleId.SQUALLY_WIND_WARNING:
                    alerts.append(
                        HazardAlertItem(
                            hazard_id=f"WIND-{hid}",
                            hazard_type="SQUALLY_WIND",
                            severity="WARNING",
                            affected_area=f"{h_info['name']} Coast",
                            headline=f"Squally winds up to {round(rule.observed_max * 3.6)} km/h",
                            action_advice="Fishermen are advised not to venture into the sea.",
                            source="IMD_DETERMINISTIC_RULES",
                            valid_until_ist=valid_until,
                        )
                    )

        # 2. Active seasonal Odisha fishing ban alerts
        for ban in self.get_active_bans(hid, now_ist):
            alerts.append(
                HazardAlertItem(
                    hazard_id=ban["ban_id"],
                    hazard_type="FISHING_BAN",
                    severity="INFO",
                    affected_area=", ".join(ban["restricted_zones"]),
                    headline=ban["title"],
                    action_advice=ban["summary"],
                    source="ODISHA_FISHERIES_REGISTRY",
                    valid_until_ist=f"{now_ist.year + (1 if now_ist.month >= 11 else 0)}-{ban['end_month']:02d}-{ban['end_day']:02d}",
                )
            )

        # 3. Any live scraped INCOIS HWA / ABIS alerts from snapshot
        for raw_alert in self.live_hazards:
            alerts.append(HazardAlertItem.model_validate(raw_alert))

        return HazardAlertsResponseV1(
            sector_id=CoastalSector.ODISHA,
            user_address=self.demo_user.address,
            resolved_harbour=h_info["name"],
            overall_status=overall,
            active_count=len(alerts),
            alerts=alerts,
            checked_at_ist=now_ist.strftime("%Y-%m-%d %H:%M IST"),
        )

    def log_sos_distress(self, payload: SosDistressRequestV1) -> SosDistressResponseV1:
        now_ist = datetime.now(IST)
        if payload.lat is not None and payload.lon is not None:
            lat, lon = payload.lat, payload.lon
            loc_label = f"{lat:.4f}N, {lon:.4f}E"
        elif payload.harbour:
            h = self.resolve_harbour(harbour=payload.harbour)
            lat, lon = h["wet_anchor_lat"], h["wet_anchor_lon"]
            loc_label = f"Off {h['name']} ({lat:.4f}N, {lon:.4f}E)"
        else:
            # Default to the demo user's coastal location near Nehru Bangla, Paradip
            lat, lon = self.demo_user.lat, self.demo_user.lon
            loc_label = f"{self.demo_user.address} ({lat:.4f}N, {lon:.4f}E)"

        nearest_harbour = self.resolve_harbour(lat=lat, lon=lon)
        dist_km = round(
            haversine_km(lat, lon, nearest_harbour["harbour_lat"], nearest_harbour["harbour_lon"]),
            1,
        )
        bearing = initial_bearing_deg(
            lat, lon, nearest_harbour["harbour_lat"], nearest_harbour["harbour_lon"]
        )
        compass = deg_to_compass(bearing)
        ticket_id = f"SOS-OD-{now_ist.strftime('%H%M')}-{uuid.uuid4().hex[:4].upper()}"

        response = SosDistressResponseV1(
            ticket_id=ticket_id,
            status="DISPATCHED_TO_MRCC",
            recorded_at_ist=now_ist.strftime("%Y-%m-%d %H:%M IST"),
            reported_address_or_coords=loc_label,
            lat=lat,
            lon=lon,
            emergency_type=payload.emergency_type,
            assigned_mrcc=self.mrcc["name"],
            coast_guard_helpline=self.mrcc["toll_free_helpline"],
            vhf_channel=self.mrcc["vhf_channel"],
            nearest_safe_harbour=nearest_harbour["name"],
            nearest_cyclone_shelter=nearest_harbour["cyclone_shelter"],
            return_distance_km=dist_km,
            return_bearing_deg=bearing,
            return_bearing_compass=compass,
            spoken_confirmation_hint=(
                f"SOS {ticket_id} logged with {self.mrcc['name']} (1554) for {payload.emergency_type.value}. "
                f"Nearest safe harbour is {nearest_harbour['name']}, {dist_km} km {compass} ({bearing} degrees)."
            ),
        )
        self.sos_incidents.append(response)
        return response
