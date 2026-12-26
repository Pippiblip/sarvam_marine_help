"""
Single-command live data fetcher for the Odisha MVP Demo.
1. Fetches real Bay of Bengal marine waves/swell/currents/SST + 10m wind from Open-Meteo
   for all 5 Odisha offshore anchor points (Paradip, Puri, Gopalpur, Dhamra, Balasore).
2. Attempts to fetch & parse live INCOIS Odisha PFZ advisories and INCOIS High Wave /
   Swell Surge Alerts (HWA) using stdlib html.parser (zero extra dependencies).
3. Gracefully falls back to curated Odisha registry data if INCOIS portals time out,
   block scraping, or suspend optical PFZ due to cloud cover.
4. Evaluates deterministic safety verdicts and saves data/odisha_snapshot.json.

Usage:
    python -m scripts.fetch_odisha_live
"""
from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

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
from app.services.marine_engine import build_forecast_intervals_and_summaries
from app.services.osf_ingestor import OpenMeteoMarineClient

IST = ZoneInfo("Asia/Kolkata")

COMPASS_TO_DEG: dict[str, int] = {
    "N": 0,
    "NNE": 22,
    "NE": 45,
    "ENE": 67,
    "E": 90,
    "ESE": 112,
    "SE": 135,
    "SSE": 157,
    "S": 180,
    "SSW": 202,
    "SW": 225,
    "WSW": 247,
    "W": 270,
    "WNW": 292,
    "NW": 315,
    "NNW": 337,
}


class _SimpleHtmlTableParser(HTMLParser):
    """Lightweight stdlib HTML table extractor (avoids requiring BeautifulSoup)."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._in_cell = False
        self._current_row: list[str] = []
        self._current_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._current_row = []
        elif t in ("td", "th"):
            self._in_cell = True
            self._current_cell = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("td", "th") and self._in_cell:
            cell_text = " ".join("".join(self._current_cell).split())
            self._current_row.append(cell_text)
            self._in_cell = False
        elif t == "tr" and self._current_row:
            self.rows.append(self._current_row)
            self._current_row = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell.append(data)


def _extract_range_ints(text: str, default_lo: int, default_hi: int) -> tuple[int, int]:
    nums = [int(float(m)) for m in re.findall(r"\d+(?:\.\d+)?", text)]
    if len(nums) >= 2:
        return min(nums[0], nums[1]), max(nums[0], nums[1])
    if len(nums) == 1:
        return max(1, nums[0] - 3), nums[0] + 3
    return default_lo, default_hi


def parse_incois_pfz_html(
    html_text: str,
    harbours: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Parse INCOIS TextData Odisha PFZ HTML tables into `pfz_by_harbour` entries.
    Matches rows against known Odisha harbour aliases; returns empty dict if no
    matching rows are present (triggering clean fallback to odisha_registry.json).
    """
    parser = _SimpleHtmlTableParser()
    parser.feed(html_text)

    alias_map: dict[str, dict[str, Any]] = {}
    for h in harbours:
        alias_map[h["harbour_id"].lower()] = h
        for a in h.get("aliases", []):
            alias_map[a.strip().lower()] = h

    parsed: dict[str, dict[str, Any]] = {}
    for row in parser.rows:
        if len(row) < 4:
            continue
        joined = " ".join(row).lower()
        matched_harbour = None
        for alias, h in alias_map.items():
            if len(alias) >= 4 and alias in joined:
                matched_harbour = h
                break
        if matched_harbour is None:
            continue

        hid = matched_harbour["harbour_id"]
        fallback = matched_harbour["fallback_pfz"]

        # Extract compass direction (e.g. SE, SSE, ESE)
        dir_match = re.search(r"\b(NNE|NNW|SSE|SSW|ENE|ESE|WNW|WSW|NE|NW|SE|SW|N|S|E|W)\b", " ".join(row).upper())
        direction = dir_match.group(1) if dir_match else fallback["direction_from_harbour"]
        bearing = COMPASS_TO_DEG.get(direction, int(fallback["bearing_deg"]))

        # Heuristic: look for distance (km) and depth (m) in numeric columns
        dist_lo, dist_hi = fallback["distance_min_km"], fallback["distance_max_km"]
        depth_lo, depth_hi = fallback["depth_min_m"], fallback["depth_max_m"]
        numeric_cells = [c for c in row[1:] if re.search(r"\d", c)]
        if len(numeric_cells) >= 1:
            dist_lo, dist_hi = _extract_range_ints(numeric_cells[0], dist_lo, dist_hi)
        if len(numeric_cells) >= 2:
            depth_lo, depth_hi = _extract_range_ints(numeric_cells[1], depth_lo, depth_hi)

        parsed[hid] = {
            "direction_from_harbour": direction,
            "bearing_deg": bearing,
            "distance_min_km": dist_lo,
            "distance_max_km": dist_hi,
            "depth_min_m": depth_lo,
            "depth_max_m": depth_hi,
            "wind_shift_guidance": f"Live INCOIS PFZ advisory parsed for {matched_harbour['name']}",
            "likely_species": list(fallback["likely_species"]),
        }

    return parsed


def parse_incois_hwa_html(
    html_text: str,
    now_ist: datetime,
) -> list[dict[str, Any]]:
    """
    Parse INCOIS High Wave / Swell Surge Alert (HWA) HTML tables for active Odisha rows.
    Returns HazardAlertItem-compatible dicts.
    """
    parser = _SimpleHtmlTableParser()
    parser.feed(html_text)
    valid_until = (now_ist + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M IST")

    alerts: list[dict[str, Any]] = []
    for idx, row in enumerate(parser.rows):
        joined = " ".join(row)
        low = joined.lower()
        if "odisha" not in low and "orissa" not in low:
            continue
        if "no warning" in low or "no alert" in low or "nil" in low:
            continue

        is_swell = "swell" in low or "kallakkadal" in low
        hazard_type = "SWELL_SURGE_KALLAKKADAL" if is_swell else "HIGH_WAVE"
        severity = "WARNING" if "warning" in low or "red" in low else (
            "ALERT" if "alert" in low or "orange" in low else "WATCH"
        )
        alerts.append(
            {
                "hazard_id": f"INCOIS-HWA-OD-{idx + 1}",
                "hazard_type": hazard_type,
                "severity": severity,
                "affected_area": "Odisha Coast",
                "headline": joined[:140],
                "action_advice": "Follow INCOIS coastal warning; small fishing vessels should exercise caution or stay ashore.",
                "source": "INCOIS_HWA_LIVE",
                "valid_until_ist": valid_until,
            }
        )
    return alerts


async def fetch_incois_pfz_and_hwa(
    client: httpx.AsyncClient,
    settings: Any,
    harbours: list[dict[str, Any]],
    now_ist: datetime,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Best-effort live fetch of INCOIS Odisha PFZ + HWA with automatic fallback."""
    pfz_url = getattr(settings, "incois_pfz_odisha_url", "https://incois.gov.in/MarineFisheries/TextDataHome")
    hwa_url = getattr(settings, "incois_hwa_url", "https://incois.gov.in/site/services/hwa.jsp")

    pfz_by_harbour: dict[str, dict[str, Any]] = {}
    hazards: list[dict[str, Any]] = []

    try:
        print(f"Checking live INCOIS PFZ portal ({pfz_url})...")
        resp = await client.get(pfz_url, timeout=12.0)
        resp.raise_for_status()
        pfz_by_harbour = parse_incois_pfz_html(resp.text, harbours)
        if pfz_by_harbour:
            print(f"  -> Parsed live INCOIS PFZ rows for {len(pfz_by_harbour)} Odisha harbours.")
        else:
            print("  -> No Odisha PFZ table rows found (cloud cover / JS portal); using odisha_registry.json fallback.")
    except Exception as exc:
        print(f"  -> INCOIS PFZ unreachable ({exc}); using odisha_registry.json fallback.")

    try:
        print(f"Checking live INCOIS HWA portal ({hwa_url})...")
        resp = await client.get(hwa_url, timeout=12.0)
        resp.raise_for_status()
        hazards = parse_incois_hwa_html(resp.text, now_ist)
        if hazards:
            print(f"  -> Parsed {len(hazards)} live INCOIS HWA alert(s) for Odisha.")
        else:
            print("  -> No active INCOIS HWA warnings for Odisha (deterministic rules remain active).")
    except Exception as exc:
        print(f"  -> INCOIS HWA unreachable ({exc}); deterministic rules remain active.")

    return pfz_by_harbour, hazards


async def fetch_all_odisha_live() -> None:
    settings = get_settings()
    registry_path = Path(getattr(settings, "odisha_registry_path", "data/odisha_registry.json"))
    snapshot_path = Path(getattr(settings, "odisha_snapshot_path", "data/odisha_snapshot.json"))
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    now_utc = datetime.now(timezone.utc)
    now_ist = now_utc.astimezone(IST)
    snapshot_id = f"odisha-live-{now_utc.strftime('%Y%m%dT%H%M%SZ')}"

    forecasts_out = []
    async with httpx.AsyncClient(timeout=25.0, follow_redirects=True) as client:
        om_client = OpenMeteoMarineClient(client, settings)

        for h in registry["harbours"]:
            lat = float(h["wet_anchor_lat"])
            lon = float(h["wet_anchor_lon"])
            print(f"Fetching live Bay of Bengal OSF for {h['name']} ({lat}, {lon})...")
            samples = await om_client.fetch_point_samples(lat=lat, lon=lon, forecast_days=5)
            if not samples:
                print(f"  [WARN] No wet samples returned for {h['harbour_id']}")
                continue

            intervals, summary, outlook, degraded = build_forecast_intervals_and_summaries(
                samples=samples,
                zone_type=ZoneType.NEARSHORE,
                granularity_hours=3,
            )
            snap = MarineForecastResponseV1(
                meta=ForecastMeta(
                    snapshot_id=snapshot_id,
                    change_hash=MarineForecastResponseV1.compute_change_hash(intervals),
                    issued_at_utc=now_utc,
                    valid_until_utc=now_utc + timedelta(hours=settings.forecast_validity_hours),
                    granularity_hours=3,
                    horizon_days=5,
                    sources_used=[
                        SourceRecord(
                            provider=Provider.OPEN_METEO_MARINE,
                            model_cycle_utc=now_utc,
                            ingested_at_utc=now_utc,
                        )
                    ],
                    fallback_flags=FallbackFlags(
                        open_meteo_backup_active=True,
                        coastal_precision_degraded=degraded,
                    ),
                ),
                location=ForecastLocation(
                    grid_lat=lat,
                    grid_lon=lon,
                    sector_id=CoastalSector.ODISHA,
                    zone_type=ZoneType.NEARSHORE,
                    distance_to_coast_km=float(h["distance_to_coast_km"]),
                    spatial_resolution_km=8.0,
                ),
                safety_summary=summary,
                daily_trader_outlook=outlook,
                intervals=intervals,
            )
            forecasts_out.append(
                {
                    "harbour_id": h["harbour_id"],
                    "cell": {
                        "cell_key": f"OPEN_METEO_MARINE:{lat:.4f}:{lon:.4f}",
                        "provider": Provider.OPEN_METEO_MARINE.value,
                        "sector_id": CoastalSector.ODISHA.value,
                        "zone_type": ZoneType.NEARSHORE.value,
                        "grid_lat": lat,
                        "grid_lon": lon,
                        "spatial_resolution_km": 8.0,
                        "distance_to_coast_km": float(h["distance_to_coast_km"]),
                    },
                    "snapshot": snap.model_dump(mode="json"),
                }
            )
            first = intervals[0]
            print(
                f"  -> {h['harbour_id']:<9} | Status: {summary.overall_status.value:<20} | "
                f"Wave: {first.waves.significant_height_m}m | Wind: {round(first.wind.speed_ms * 3.6)} km/h | "
                f"SST: {first.ocean_physics.sst_c}°C"
            )

        pfz_by_harbour, hazards = await fetch_incois_pfz_and_hwa(
            client=client,
            settings=settings,
            harbours=registry["harbours"],
            now_ist=now_ist,
        )

    payload = {
        "generated_at_utc": now_utc.isoformat(),
        "snapshot_id": snapshot_id,
        "forecasts": forecasts_out,
        "pfz_by_harbour": pfz_by_harbour,
        "hazards": hazards,
        "upstream_statuses": [
            {
                "provider": Provider.OPEN_METEO_MARINE.value,
                "last_model_cycle_utc": now_utc.isoformat(),
                "last_successful_sync_utc": now_utc.isoformat(),
                "last_attempt_utc": now_utc.isoformat(),
                "status": "OK",
                "cloud_cover_fallback_active": False,
                "last_error": None,
            }
        ],
    }
    snapshot_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved live Odisha snapshot ({len(forecasts_out)} harbours, {len(pfz_by_harbour)} live PFZ, {len(hazards)} live HWA) to {snapshot_path}")


if __name__ == "__main__":
    asyncio.run(fetch_all_odisha_live())
