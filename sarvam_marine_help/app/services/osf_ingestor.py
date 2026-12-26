from __future__ import annotations

import asyncio
import io
import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence
from urllib.parse import quote

import httpx
import numpy as np
import xarray as xr

from app.config import BoundingBox, NORTHERN_INDIAN_OCEAN_BBOX, SECTOR_BBOXES, Settings
from app.models.marine_forecast import (
    CoastalSector,
    FallbackFlags,
    ForecastLocation,
    ForecastMeta,
    MarineForecastResponseV1,
    OsfIngestReport,
    OsfIngestRequest,
    Provider,
    SourceRecord,
    ZoneType,
)
from app.services.forecast_store import (
    ForecastStoreProtocol,
    GridCellRecord,
    UpstreamHealthRecord,
)
from app.services.marine_engine import (
    RawMarineSample,
    build_forecast_intervals_and_summaries,
    uv_to_met_wind,
    uv_to_ocean_current,
)
from app.services.netcdf_cleaner import (
    CleaningReport,
    compute_null_ratio,
    interpolate_temporal_series,
    scrub_xarray_dataarray,
)

logger = logging.getLogger(__name__)

# Canonical variable aliases observed across INCOIS WW3 / ROMS / ERDDAP NetCDF datasets
ERDDAP_VAR_ALIASES: dict[str, tuple[str, ...]] = {
    "sig_wave_height_m": ("hs", "swh", "vhm0", "sig_wave_height", "wave_height"),
    "mean_wave_period_s": ("tm", "mwp", "t02", "wave_period"),
    "wind_wave_height_m": ("hs_wind", "shww", "wind_wave_height"),
    "wind_wave_period_s": ("tm_wind", "mpww"),
    "wind_wave_dir_from_deg": ("dir_wind", "mdww"),
    "primary_swell_height_m": ("hs_swell", "shts", "swell_height"),
    "primary_swell_period_s": ("tp_swell", "mpts", "swell_period"),
    "primary_swell_dir_from_deg": ("dir_swell", "mdts", "swell_dir"),
    "wind_u_ms": ("uwnd", "u10", "u_wind"),
    "wind_v_ms": ("vwnd", "v10", "v_wind"),
    "wind_speed_ms": ("wspd", "wind_speed"),
    "wind_dir_from_deg": ("wdir", "wind_dir"),
    "current_u_ms": ("u", "uo", "u_curr", "ucur"),
    "current_v_ms": ("v", "vo", "v_curr", "vcur"),
    "sst_c": ("sst", "temp", "thetao", "analysed_sst"),
    "mld_m": ("mld", "mlotst"),
    "d20_m": ("d20",),
    "sea_level_height_m": ("ssh", "zos", "zeta", "sea_level"),
}


@dataclass(frozen=True)
class FreshnessResult:
    is_fresh: bool
    model_cycle_utc: datetime | None
    reason: str


@dataclass(frozen=True)
class CellExtractionResult:
    cell: GridCellRecord
    samples: list[RawMarineSample]
    cleaning_report: CleaningReport
    sst_null_ratio: float


def _find_var(ds: xr.Dataset, canonical_name: str) -> str | None:
    lower_map = {name.lower(): name for name in ds.data_vars}
    for alias in ERDDAP_VAR_ALIASES.get(canonical_name, ()):
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def _to_utc_datetimes(time_coord: np.ndarray) -> list[datetime]:
    """Convert numpy datetime64 or ISO string time coordinates into timezone-aware UTC datetimes."""
    out: list[datetime] = []
    for raw in time_coord:
        if isinstance(raw, datetime):
            dt = raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
            out.append(dt.astimezone(timezone.utc))
        elif isinstance(raw, np.datetime64):
            ts_sec = (raw - np.datetime64("1970-01-01T00:00:00")) / np.timedelta64(1, "s")
            out.append(datetime.fromtimestamp(float(ts_sec), tz=timezone.utc))
        else:
            parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            out.append(parsed.astimezone(timezone.utc))
    return out


def classify_sector_and_zone(lat: float, lon: float) -> tuple[CoastalSector, ZoneType, float]:
    """Map a coordinate to an INCOIS sector and approximate zone classification."""
    for sector_name, bbox in SECTOR_BBOXES.items():
        if bbox.lat_min <= lat <= bbox.lat_max and bbox.lon_min <= lon <= bbox.lon_max:
            # Approximate coastal vs nearshore heuristic until fine bathymetry/coastline mask is loaded
            return CoastalSector(sector_name), ZoneType.COASTAL, 8.0
    return CoastalSector.OPEN_OCEAN, ZoneType.OFFSHORE, 120.0


class MosdacFreshnessClient:
    """Checks ISRO MOSDAC THREDDS dataset.xml validity before relying on MOSDAC cycles."""

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    async def check_freshness(self, now_utc: datetime | None = None) -> FreshnessResult:
        now = now_utc or datetime.now(timezone.utc)
        try:
            resp = await self._client.get(self._settings.isro_mosdac_dataset_xml_url)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            return FreshnessResult(
                is_fresh=False,
                model_cycle_utc=None,
                reason=f"MOSDAC dataset.xml unreachable: {exc}",
            )

        return self.parse_dataset_xml(resp.text, now, self._settings.mosdac_max_age_hours)

    @staticmethod
    def parse_dataset_xml(
        xml_text: str,
        now_utc: datetime,
        max_age_hours: float,
    ) -> FreshnessResult:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            return FreshnessResult(False, None, f"Invalid XML in MOSDAC dataset.xml: {exc}")

        candidate_timestamps: list[datetime] = []
        for elem in root.iter():
            tag = elem.tag.split("}")[-1].lower()
            if tag in ("end", "date") and elem.text:
                text = elem.text.strip().replace("Z", "+00:00")
                try:
                    dt = datetime.fromisoformat(text)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    candidate_timestamps.append(dt.astimezone(timezone.utc))
                except ValueError:
                    continue

        if not candidate_timestamps:
            return FreshnessResult(False, None, "No valid coverage/modified timestamps in dataset.xml")

        latest = max(candidate_timestamps)
        age_hours = (now_utc - latest).total_seconds() / 3600.0
        if age_hours > max_age_hours:
            return FreshnessResult(
                is_fresh=False,
                model_cycle_utc=latest,
                reason=f"MOSDAC cycle expired ({age_hours:.1f}h > {max_age_hours:.1f}h limit)",
            )
        return FreshnessResult(True, latest, "OK")


class IncoisErddapClient:
    """
    Hyperslabs INCOIS ERDDAP griddap datasets directly as NetCDF over HTTP using httpx + xarray.
    Checks metadata timestamps first so unchanged forecast cycles never trigger redundant downloads.
    """

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    def build_griddap_netcdf_url(
        self,
        dataset_id: str,
        variables: Sequence[str],
        bbox: BoundingBox,
        start_utc: datetime,
        end_utc: datetime,
        stride: int = 1,
    ) -> str:
        t0 = start_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        t1 = end_utc.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        constraint_parts = [
            f"{var}[({t0}):{stride}:({t1})][({bbox.lat_min}):{stride}:({bbox.lat_max})][({bbox.lon_min}):{stride}:({bbox.lon_max})]"
            for var in variables
        ]
        query = quote(",".join(constraint_parts), safe="[]():,")
        return f"{self._settings.incois_erddap_base_url.rstrip('/')}/griddap/{dataset_id}.nc?{query}"

    async def fetch_latest_cycle_utc(self, dataset_id: str) -> datetime | None:
        """Query lightweight ERDDAP info JSON to detect the latest available forecast cycle."""
        url = f"{self._settings.incois_erddap_base_url.rstrip('/')}/info/{dataset_id}/index.json"
        resp = await self._client.get(url)
        resp.raise_for_status()
        data = resp.json()
        rows = data.get("table", {}).get("rows", [])
        for row in rows:
            # ERDDAP info table columns: [Row Type, Variable Name, Attribute Name, Data Type, Value]
            if len(row) >= 5 and row[1] == "NC_GLOBAL" and row[2] in (
                "time_coverage_start",
                "date_created",
                "time_coverage_end",
            ):
                try:
                    dt = datetime.fromisoformat(str(row[4]).replace("Z", "+00:00"))
                    return dt.astimezone(timezone.utc)
                except ValueError:
                    continue
        return None

    async def fetch_hyperslab_dataset(
        self,
        dataset_id: str,
        variables: Sequence[str],
        bbox: BoundingBox,
        start_utc: datetime,
        end_utc: datetime,
        stride: int = 1,
    ) -> xr.Dataset:
        url = self.build_griddap_netcdf_url(
            dataset_id=dataset_id,
            variables=variables,
            bbox=bbox,
            start_utc=start_utc,
            end_utc=end_utc,
            stride=stride,
        )
        resp = await self._client.get(url)
        resp.raise_for_status()
        return self.open_netcdf_bytes(resp.content)

    @staticmethod
    def open_netcdf_bytes(payload: bytes) -> xr.Dataset:
        """Decode NetCDF3/NetCDF4 bytes cleanly into an in-memory xarray.Dataset."""
        bio = io.BytesIO(payload)
        for engine in ("h5netcdf", "scipy", "netcdf4"):
            bio.seek(0)
            try:
                with xr.open_dataset(bio, engine=engine, mask_and_scale=True) as ds:
                    return ds.load()
            except Exception:
                continue
        raise RuntimeError("Failed to decode NetCDF bytes with h5netcdf, scipy, or netcdf4.")

    def extract_wet_cell_samples(
        self,
        ds: xr.Dataset,
        provider: Provider,
        spatial_resolution_km: float,
        sector_override: CoastalSector | None = None,
        zone_override: ZoneType | None = None,
    ) -> list[CellExtractionResult]:
        """
        Scrub _FillValue/sentinels, validate physical bounds, interpolate small temporal gaps,
        and convert wet grid cells of an xarray.Dataset into RawMarineSample sequences.
        """
        time_name = next((c for c in ("time", "Time", "t") if c in ds.coords), None)
        lat_name = next((c for c in ("latitude", "lat", "y") if c in ds.coords), None)
        lon_name = next((c for c in ("longitude", "lon", "x") if c in ds.coords), None)
        if not (time_name and lat_name and lon_name):
            raise ValueError(f"Dataset missing required time/lat/lon coordinates: {list(ds.coords)}")

        timestamps = _to_utc_datetimes(ds.coords[time_name].values)
        lats = np.asarray(ds.coords[lat_name].values, dtype=np.float64)
        lons = np.asarray(ds.coords[lon_name].values, dtype=np.float64)

        # Scrub each available variable across the whole 3D hyperslab once
        scrubbed: dict[str, np.ndarray] = {}
        global_report = CleaningReport()
        unit_targets = {
            "sig_wave_height_m": "m",
            "wind_wave_height_m": "m",
            "primary_swell_height_m": "m",
            "wind_u_ms": "m/s",
            "wind_v_ms": "m/s",
            "wind_speed_ms": "m/s",
            "current_u_ms": "m/s",
            "current_v_ms": "m/s",
            "sst_c": "c",
            "mld_m": "m",
            "d20_m": "m",
            "sea_level_height_m": "m",
        }
        bounds_key_map = {
            "mean_wave_period_s": "wave_period_s",
            "wind_wave_period_s": "wave_period_s",
            "primary_swell_period_s": "wave_period_s",
            "wind_dir_from_deg": "angle_deg",
            "wind_wave_dir_from_deg": "angle_deg",
            "primary_swell_dir_from_deg": "angle_deg",
        }

        for canonical_name in ERDDAP_VAR_ALIASES:
            ds_var = _find_var(ds, canonical_name)
            if ds_var is None:
                continue
            arr, rep = scrub_xarray_dataarray(
                ds[ds_var],
                variable_key=bounds_key_map.get(canonical_name, canonical_name),
                target_unit=unit_targets.get(canonical_name),
            )
            scrubbed[canonical_name] = arr
            global_report.merge(rep)

        if "sig_wave_height_m" not in scrubbed:
            raise ValueError("INCOIS ERDDAP dataset lacks significant wave height variable.")

        sst_null_ratio = (
            compute_null_ratio(scrubbed["sst_c"]) if "sst_c" in scrubbed else 0.0
        )

        results: list[CellExtractionResult] = []
        wave_gap = float(self._settings.max_wave_interp_gap_hours)
        phys_gap = float(self._settings.max_physics_interp_gap_hours)

        for i_lat, lat in enumerate(lats):
            for i_lon, lon in enumerate(lons):
                hs_series = scrubbed["sig_wave_height_m"][:, i_lat, i_lon]
                # Land-masked cell check: skip cells with zero valid wave observations
                if not np.any(np.isfinite(hs_series)):
                    continue

                cell_report = CleaningReport(
                    sentinels_masked=global_report.sentinels_masked if not results else 0,
                    quarantined_out_of_bounds=global_report.quarantined_out_of_bounds if not results else 0,
                )

                # Temporal gap interpolation per variable (tracks exact interpolated timestamps)
                hs_filled, hs_interp = interpolate_temporal_series(timestamps, hs_series, max_gap_hours=wave_gap)
                interp_any = hs_interp.copy()

                def _series(name: str, max_gap: float, is_angle: bool = False) -> np.ndarray | None:
                    if name not in scrubbed:
                        return None
                    raw_1d = scrubbed[name][:, i_lat, i_lon]
                    filled, mask = interpolate_temporal_series(
                        timestamps, raw_1d, max_gap_hours=max_gap, is_angle_deg=is_angle
                    )
                    interp_any[:] |= mask
                    return filled

                uwnd = _series("wind_u_ms", wave_gap)
                vwnd = _series("wind_v_ms", wave_gap)
                wspd = _series("wind_speed_ms", wave_gap)
                wdir = _series("wind_dir_from_deg", wave_gap, is_angle=True)
                mwp = _series("mean_wave_period_s", wave_gap)
                wwh = _series("wind_wave_height_m", wave_gap)
                wwp = _series("wind_wave_period_s", wave_gap)
                wwd = _series("wind_wave_dir_from_deg", wave_gap, is_angle=True)
                swh = _series("primary_swell_height_m", wave_gap)
                swp = _series("primary_swell_period_s", wave_gap)
                swd = _series("primary_swell_dir_from_deg", wave_gap, is_angle=True)
                cu = _series("current_u_ms", phys_gap)
                cv = _series("current_v_ms", phys_gap)
                sst = _series("sst_c", phys_gap)
                mld = _series("mld_m", phys_gap)
                d20 = _series("d20_m", phys_gap)
                ssh = _series("sea_level_height_m", phys_gap)

                cell_report.interpolated_points = int(np.sum(interp_any))

                samples: list[RawMarineSample] = []
                for t_idx, ts in enumerate(timestamps):
                    hs_val = hs_filled[t_idx]
                    if not np.isfinite(hs_val):
                        continue

                    # Wind speed & direction: prefer (u, v) vector conversion if present
                    if uwnd is not None and vwnd is not None and np.isfinite(uwnd[t_idx]) and np.isfinite(vwnd[t_idx]):
                        ws_val, wd_val = uv_to_met_wind(float(uwnd[t_idx]), float(vwnd[t_idx]))
                    elif wspd is not None and np.isfinite(wspd[t_idx]):
                        ws_val = float(wspd[t_idx])
                        wd_val = float(wdir[t_idx]) if (wdir is not None and np.isfinite(wdir[t_idx])) else 0.0
                    else:
                        ws_val, wd_val = 0.0, 0.0

                    # Ocean currents (oceanographic going-to convention)
                    cur_spd: float | None = None
                    cur_dir: int | None = None
                    if cu is not None and cv is not None and np.isfinite(cu[t_idx]) and np.isfinite(cv[t_idx]):
                        cur_spd, cur_dir = uv_to_ocean_current(float(cu[t_idx]), float(cv[t_idx]))

                    def _opt(arr: np.ndarray | None) -> float | None:
                        if arr is None:
                            return None
                        val = arr[t_idx]
                        return float(val) if np.isfinite(val) else None

                    samples.append(
                        RawMarineSample(
                            timestamp_utc=ts,
                            wind_speed_ms=ws_val,
                            wind_dir_from_deg=wd_val,
                            sig_wave_height_m=float(hs_val),
                            wave_source=provider,
                            physics_source=provider,
                            is_interpolated=bool(interp_any[t_idx]),
                            mean_wave_period_s=_opt(mwp),
                            wind_wave_height_m=_opt(wwh),
                            wind_wave_period_s=_opt(wwp),
                            wind_wave_dir_from_deg=_opt(wwd),
                            primary_swell_height_m=_opt(swh),
                            primary_swell_period_s=_opt(swp),
                            primary_swell_dir_from_deg=_opt(swd),
                            current_speed_ms=cur_spd,
                            current_dir_to_deg=cur_dir,
                            sst_c=_opt(sst),
                            mld_m=_opt(mld),
                            d20_m=_opt(d20),
                            sea_level_height_m=_opt(ssh),
                        )
                    )

                if not samples:
                    continue

                inferred_sector, inferred_zone, dist_coast = classify_sector_and_zone(float(lat), float(lon))
                sector = sector_override or inferred_sector
                zone = zone_override or inferred_zone
                cell = GridCellRecord(
                    cell_key=f"{provider.value}:{lat:.4f}:{lon:.4f}",
                    provider=provider,
                    sector_id=sector,
                    zone_type=zone,
                    grid_lat=float(lat),
                    grid_lon=float(lon),
                    spatial_resolution_km=spatial_resolution_km,
                    distance_to_coast_km=dist_coast,
                    is_wet=True,
                    has_valid_wave=True,
                )
                results.append(
                    CellExtractionResult(
                        cell=cell,
                        samples=samples,
                        cleaning_report=cell_report,
                        sst_null_ratio=sst_null_ratio,
                    )
                )

        return results


class OpenMeteoMarineClient:
    """
    Fast point backup & offshore cache-miss client using Open-Meteo Marine + Weather APIs.
    Coastal Precision Guardrail is enforced downstream in marine_engine.py.
    """

    MARINE_HOURLY_FIELDS = ",".join([
        "wave_height",
        "wave_period",
        "wind_wave_height",
        "wind_wave_period",
        "wind_wave_direction",
        "swell_wave_height",
        "swell_wave_period",
        "swell_wave_direction",
        "secondary_swell_wave_height",
        "secondary_swell_wave_period",
        "secondary_swell_wave_direction",
        "ocean_current_velocity",
        "ocean_current_direction",
        "sea_surface_temperature",
        "sea_level_height_msl",
    ])

    WEATHER_HOURLY_FIELDS = "wind_speed_10m,wind_gusts_10m,wind_direction_10m"

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    async def fetch_point_samples(
        self,
        lat: float,
        lon: float,
        forecast_days: int = 7,
    ) -> list[RawMarineSample]:
        marine_params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": self.MARINE_HOURLY_FIELDS,
            "forecast_days": min(max(forecast_days, 1), 10),
            "timezone": "UTC",
            "cell_selection": "sea",
        }
        weather_params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": self.WEATHER_HOURLY_FIELDS,
            "wind_speed_unit": "ms",
            "forecast_days": min(max(forecast_days, 1), 10),
            "timezone": "UTC",
        }

        marine_resp, weather_resp = await asyncio.gather(
            self._client.get(self._settings.open_meteo_marine_url, params=marine_params),
            self._client.get(self._settings.open_meteo_weather_url, params=weather_params),
        )
        marine_resp.raise_for_status()
        weather_resp.raise_for_status()

        marine = marine_resp.json().get("hourly", {})
        weather = weather_resp.json().get("hourly", {})

        # Index hourly wind readings by ISO timestamp
        wind_by_time: dict[str, tuple[float | None, float | None, float | None]] = {}
        w_times = weather.get("time", [])
        w_spd = weather.get("wind_speed_10m", [])
        w_gust = weather.get("wind_gusts_10m", [])
        w_dir = weather.get("wind_direction_10m", [])
        for idx, t_str in enumerate(w_times):
            wind_by_time[t_str] = (
                w_spd[idx] if idx < len(w_spd) else None,
                w_gust[idx] if idx < len(w_gust) else None,
                w_dir[idx] if idx < len(w_dir) else None,
            )

        m_times = marine.get("time", [])
        samples: list[RawMarineSample] = []

        def _at(key: str, idx: int) -> float | None:
            arr = marine.get(key)
            if not arr or idx >= len(arr) or arr[idx] is None:
                return None
            return float(arr[idx])

        for idx, t_str in enumerate(m_times):
            hs = _at("wave_height", idx)
            if hs is None:
                continue

            ts = datetime.fromisoformat(t_str).replace(tzinfo=timezone.utc)
            ws, wg, wd = wind_by_time.get(t_str, (0.0, None, 0.0))

            # Open-Meteo returns ocean_current_velocity in km/h by default; convert to m/s
            cur_kmh = _at("ocean_current_velocity", idx)
            cur_ms = (cur_kmh / 3.6) if cur_kmh is not None else None

            samples.append(
                RawMarineSample(
                    timestamp_utc=ts,
                    wind_speed_ms=float(ws) if ws is not None else 0.0,
                    wind_gust_ms=float(wg) if wg is not None else None,
                    wind_dir_from_deg=float(wd) if wd is not None else 0.0,
                    sig_wave_height_m=hs,
                    wave_source=Provider.OPEN_METEO_MARINE,
                    physics_source=Provider.OPEN_METEO_MARINE,
                    mean_wave_period_s=_at("wave_period", idx),
                    wind_wave_height_m=_at("wind_wave_height", idx),
                    wind_wave_period_s=_at("wind_wave_period", idx),
                    wind_wave_dir_from_deg=_at("wind_wave_direction", idx),
                    primary_swell_height_m=_at("swell_wave_height", idx),
                    primary_swell_period_s=_at("swell_wave_period", idx),
                    primary_swell_dir_from_deg=_at("swell_wave_direction", idx),
                    secondary_swell_height_m=_at("secondary_swell_wave_height", idx),
                    secondary_swell_period_s=_at("secondary_swell_wave_period", idx),
                    secondary_swell_dir_from_deg=_at("secondary_swell_wave_direction", idx),
                    current_speed_ms=cur_ms,
                    current_dir_to_deg=_at("ocean_current_direction", idx),
                    sst_c=_at("sea_surface_temperature", idx),
                    sea_level_height_m=_at("sea_level_height_msl", idx),
                )
            )

        return samples


class OsfIngestionService:
    """
    Orchestrates POST /internal/ingest/osf:
    1. Freshness checks (ERDDAP metadata + MOSDAC dataset.xml)
    2. Primary INCOIS ERDDAP hyperslab ingestion + Open-Meteo fallback
    3. Deterministic safety rules, coastal precision guardrail, quantization & change_hash
    4. Atomic publication into the Forecast Store + optional cloud-cover fallback webhook
    """

    def __init__(
        self,
        store: ForecastStoreProtocol,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._store = store
        self._settings = settings
        self._injected_client = http_client

    async def run_ingest(self, request: OsfIngestRequest) -> OsfIngestReport:
        now_utc = datetime.now(timezone.utc)
        snapshot_id = f"osf-{now_utc.strftime('%Y%m%dT%H%M%SZ')}"

        if self._injected_client is not None:
            return await self._execute(self._injected_client, request, now_utc, snapshot_id)

        timeout = httpx.Timeout(self._settings.upstream_http_timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            return await self._execute(client, request, now_utc, snapshot_id)

    async def _execute(
        self,
        client: httpx.AsyncClient,
        request: OsfIngestRequest,
        now_utc: datetime,
        snapshot_id: str,
    ) -> OsfIngestReport:
        erddap = IncoisErddapClient(client, self._settings)
        mosdac = MosdacFreshnessClient(client, self._settings)
        open_meteo = OpenMeteoMarineClient(client, self._settings)

        if request.mode == "point_fallback":
            if request.lat is None or request.lon is None:
                raise ValueError("point_fallback mode requires both lat and lon.")
            return await self._ingest_single_point_open_meteo(
                open_meteo=open_meteo,
                lat=request.lat,
                lon=request.lon,
                horizon_days=request.horizon_days,
                granularity_hours=request.granularity_hours,
                now_utc=now_utc,
                snapshot_id=snapshot_id,
            )

        # Scheduled sector batch mode
        mosdac_fresh = await mosdac.check_freshness(now_utc)
        await self._store.record_upstream_status(
            UpstreamHealthRecord(
                provider=Provider.ISRO_MOSDAC,
                last_model_cycle_utc=mosdac_fresh.model_cycle_utc,
                last_successful_sync_utc=now_utc if mosdac_fresh.is_fresh else None,
                last_attempt_utc=now_utc,
                status="OK" if mosdac_fresh.is_fresh else "STALE",
                last_error=None if mosdac_fresh.is_fresh else mosdac_fresh.reason,
            )
        )

        target_sectors = request.sectors or [
            CoastalSector(name) for name in SECTOR_BBOXES.keys()
        ]
        cells_upserted = 0
        cells_skipped = 0
        quarantined_total = 0
        interpolated_total = 0
        cloud_fallback_triggered = False
        open_meteo_used = False
        errors: list[str] = []

        # 1. Check ERDDAP latest cycle to skip redundant NetCDF downloads
        latest_ww3_cycle: datetime | None = None
        if not request.force_open_meteo_backup:
            try:
                latest_ww3_cycle = await erddap.fetch_latest_cycle_utc(
                    self._settings.incois_ww3_dataset_id
                )
                prev_cycle = await self._store.get_latest_cycle(Provider.INCOIS_WW3)
                if (
                    request.skip_if_unchanged
                    and latest_ww3_cycle is not None
                    and prev_cycle is not None
                    and latest_ww3_cycle <= prev_cycle
                ):
                    return OsfIngestReport(
                        snapshot_id=snapshot_id,
                        mode=request.mode,
                        cells_upserted=0,
                        cells_skipped_unchanged=len(target_sectors),
                        quarantined_value_count=0,
                        interpolated_point_count=0,
                        cloud_cover_fallback_triggered=False,
                        open_meteo_backup_used=False,
                        mosdac_cycle_fresh=mosdac_fresh.is_fresh,
                    )
            except Exception as exc:
                errors.append(f"INCOIS WW3 cycle check failed: {exc}")

        end_utc = now_utc + timedelta(days=request.horizon_days)
        ww3_vars = ["hs", "tm", "hs_swell", "tp_swell", "dir_swell", "uwnd", "vwnd", "sst"]

        for sector in target_sectors:
            bbox = SECTOR_BBOXES.get(sector.value, NORTHERN_INDIAN_OCEAN_BBOX)
            extracted: list[CellExtractionResult] = []
            used_backup_for_sector = False

            if not request.force_open_meteo_backup:
                try:
                    ds = await erddap.fetch_hyperslab_dataset(
                        dataset_id=self._settings.incois_ww3_dataset_id,
                        variables=ww3_vars,
                        bbox=bbox,
                        start_utc=now_utc,
                        end_utc=end_utc,
                    )
                    extracted = erddap.extract_wet_cell_samples(
                        ds=ds,
                        provider=Provider.INCOIS_WW3,
                        spatial_resolution_km=4.0,
                        sector_override=sector,
                    )
                except Exception as exc:
                    errors.append(f"ERDDAP failed for {sector.value}: {exc}")

            # Automatic failover to Open-Meteo Marine at sector centroid if ERDDAP failed
            if not extracted:
                used_backup_for_sector = True
                open_meteo_used = True
                mid_lat = round((bbox.lat_min + bbox.lat_max) / 2.0, 4)
                mid_lon = round((bbox.lon_min + bbox.lon_max) / 2.0, 4)
                try:
                    om_samples = await open_meteo.fetch_point_samples(
                        lat=mid_lat,
                        lon=mid_lon,
                        forecast_days=request.horizon_days,
                    )
                    if om_samples:
                        cell = GridCellRecord(
                            cell_key=f"{Provider.OPEN_METEO_MARINE.value}:{mid_lat:.4f}:{mid_lon:.4f}",
                            provider=Provider.OPEN_METEO_MARINE,
                            sector_id=sector,
                            zone_type=ZoneType.NEARSHORE,
                            grid_lat=mid_lat,
                            grid_lon=mid_lon,
                            spatial_resolution_km=8.0,
                            distance_to_coast_km=5.0,
                        )
                        extracted = [
                            CellExtractionResult(
                                cell=cell,
                                samples=om_samples,
                                cleaning_report=CleaningReport(),
                                sst_null_ratio=0.0,
                            )
                        ]
                except Exception as exc:
                    errors.append(f"Open-Meteo backup failed for {sector.value}: {exc}")
                    continue

            for item in extracted:
                quarantined_total += item.cleaning_report.quarantined_out_of_bounds
                interpolated_total += item.cleaning_report.interpolated_points

                sector_cloud_gap = (
                    item.sst_null_ratio >= self._settings.cloud_cover_null_ratio_threshold
                    or not mosdac_fresh.is_fresh
                )
                if sector_cloud_gap:
                    cloud_fallback_triggered = True

                snapshot = self._assemble_snapshot(
                    cell=item.cell,
                    samples=item.samples,
                    snapshot_id=snapshot_id,
                    now_utc=now_utc,
                    model_cycle_utc=latest_ww3_cycle or now_utc,
                    granularity_hours=request.granularity_hours,
                    horizon_days=request.horizon_days,
                    open_meteo_backup_active=used_backup_for_sector,
                    cloud_cover_fallback_active=sector_cloud_gap,
                    stale_upstream_cycle=not mosdac_fresh.is_fresh,
                )
                await self._store.upsert_snapshot(item.cell, snapshot)
                cells_upserted += 1

        # Record upstream health status for GET /v1/health
        await self._store.record_upstream_status(
            UpstreamHealthRecord(
                provider=Provider.INCOIS_WW3,
                last_model_cycle_utc=latest_ww3_cycle,
                last_successful_sync_utc=now_utc if (cells_upserted > 0 and not open_meteo_used) else None,
                last_attempt_utc=now_utc,
                status="OK" if (cells_upserted > 0 and not open_meteo_used) else "DEGRADED",
                cloud_cover_fallback_active=cloud_fallback_triggered,
                last_error="; ".join(errors[:3]) if errors else None,
            )
        )

        if cloud_fallback_triggered and self._settings.cloud_fallback_webhook_url:
            await self._notify_cloud_fallback(client, snapshot_id, target_sectors)

        return OsfIngestReport(
            snapshot_id=snapshot_id,
            mode=request.mode,
            cells_upserted=cells_upserted,
            cells_skipped_unchanged=cells_skipped,
            quarantined_value_count=quarantined_total,
            interpolated_point_count=interpolated_total,
            cloud_cover_fallback_triggered=cloud_fallback_triggered,
            open_meteo_backup_used=open_meteo_used,
            mosdac_cycle_fresh=mosdac_fresh.is_fresh,
            errors=errors,
        )

    async def ingest_offshore_point(
        self,
        lat: float,
        lon: float,
        horizon_days: int = 5,
        granularity_hours: int = 3,
    ) -> MarineForecastResponseV1:
        """Rate-limited live point lookup for out-of-grid offshore coordinates."""
        now_utc = datetime.now(timezone.utc)
        snapshot_id = f"osf-pt-{now_utc.strftime('%Y%m%dT%H%M%SZ')}"

        async def _run(c: httpx.AsyncClient) -> MarineForecastResponseV1:
            om = OpenMeteoMarineClient(c, self._settings)
            samples = await om.fetch_point_samples(lat=lat, lon=lon, forecast_days=horizon_days)
            if not samples:
                raise ValueError("No valid marine forecast returned by Open-Meteo for coordinate.")
            sector, zone, dist_km = classify_sector_and_zone(lat, lon)
            cell = GridCellRecord(
                cell_key=f"{Provider.OPEN_METEO_MARINE.value}:{lat:.4f}:{lon:.4f}",
                provider=Provider.OPEN_METEO_MARINE,
                sector_id=sector,
                zone_type=zone,
                grid_lat=lat,
                grid_lon=lon,
                spatial_resolution_km=8.0,
                distance_to_coast_km=dist_km,
            )
            snapshot = self._assemble_snapshot(
                cell=cell,
                samples=samples,
                snapshot_id=snapshot_id,
                now_utc=now_utc,
                model_cycle_utc=now_utc,
                granularity_hours=granularity_hours,
                horizon_days=horizon_days,
                open_meteo_backup_active=True,
                cloud_cover_fallback_active=False,
                stale_upstream_cycle=False,
                requested_lat=lat,
                requested_lon=lon,
            )
            await self._store.upsert_snapshot(cell, snapshot)
            return snapshot

        if self._injected_client is not None:
            return await _run(self._injected_client)

        timeout = httpx.Timeout(self._settings.upstream_http_timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            return await _run(client)

    async def _ingest_single_point_open_meteo(
        self,
        open_meteo: OpenMeteoMarineClient,
        lat: float,
        lon: float,
        horizon_days: int,
        granularity_hours: int,
        now_utc: datetime,
        snapshot_id: str,
    ) -> OsfIngestReport:
        samples = await open_meteo.fetch_point_samples(lat=lat, lon=lon, forecast_days=horizon_days)
        if not samples:
            return OsfIngestReport(
                snapshot_id=snapshot_id,
                mode="point_fallback",
                cells_upserted=0,
                cells_skipped_unchanged=0,
                quarantined_value_count=0,
                interpolated_point_count=0,
                cloud_cover_fallback_triggered=False,
                open_meteo_backup_used=True,
                mosdac_cycle_fresh=None,
                errors=["Open-Meteo returned no wet wave values for point."],
            )
        sector, zone, dist_km = classify_sector_and_zone(lat, lon)
        cell = GridCellRecord(
            cell_key=f"{Provider.OPEN_METEO_MARINE.value}:{lat:.4f}:{lon:.4f}",
            provider=Provider.OPEN_METEO_MARINE,
            sector_id=sector,
            zone_type=zone,
            grid_lat=lat,
            grid_lon=lon,
            spatial_resolution_km=8.0,
            distance_to_coast_km=dist_km,
        )
        snapshot = self._assemble_snapshot(
            cell=cell,
            samples=samples,
            snapshot_id=snapshot_id,
            now_utc=now_utc,
            model_cycle_utc=now_utc,
            granularity_hours=granularity_hours,
            horizon_days=horizon_days,
            open_meteo_backup_active=True,
            cloud_cover_fallback_active=False,
            stale_upstream_cycle=False,
            requested_lat=lat,
            requested_lon=lon,
        )
        await self._store.upsert_snapshot(cell, snapshot)
        return OsfIngestReport(
            snapshot_id=snapshot_id,
            mode="point_fallback",
            cells_upserted=1,
            cells_skipped_unchanged=0,
            quarantined_value_count=0,
            interpolated_point_count=0,
            cloud_cover_fallback_triggered=False,
            open_meteo_backup_used=True,
            mosdac_cycle_fresh=None,
        )

    def _assemble_snapshot(
        self,
        cell: GridCellRecord,
        samples: Sequence[RawMarineSample],
        snapshot_id: str,
        now_utc: datetime,
        model_cycle_utc: datetime,
        granularity_hours: int,
        horizon_days: int,
        open_meteo_backup_active: bool,
        cloud_cover_fallback_active: bool,
        stale_upstream_cycle: bool,
        requested_lat: float | None = None,
        requested_lon: float | None = None,
    ) -> MarineForecastResponseV1:
        intervals, safety_summary, trader_outlook, coastal_degraded = (
            build_forecast_intervals_and_summaries(
                samples=samples,
                zone_type=cell.zone_type,
                granularity_hours=granularity_hours,
            )
        )
        change_hash = MarineForecastResponseV1.compute_change_hash(intervals)
        valid_until = now_utc + timedelta(hours=self._settings.forecast_validity_hours)

        return MarineForecastResponseV1(
            meta=ForecastMeta(
                snapshot_id=snapshot_id,
                change_hash=change_hash,
                issued_at_utc=now_utc,
                valid_until_utc=valid_until,
                granularity_hours=granularity_hours,  # type: ignore[arg-type]
                horizon_days=horizon_days,
                sources_used=[
                    SourceRecord(
                        provider=cell.provider,
                        model_cycle_utc=model_cycle_utc,
                        ingested_at_utc=now_utc,
                    )
                ],
                fallback_flags=FallbackFlags(
                    cloud_cover_fallback_active=cloud_cover_fallback_active,
                    open_meteo_backup_active=open_meteo_backup_active,
                    coastal_precision_degraded=coastal_degraded,
                    stale_upstream_cycle=stale_upstream_cycle,
                ),
            ),
            location=ForecastLocation(
                requested_lat=requested_lat,
                requested_lon=requested_lon,
                grid_lat=cell.grid_lat,
                grid_lon=cell.grid_lon,
                sector_id=cell.sector_id,
                zone_type=cell.zone_type,
                distance_to_coast_km=cell.distance_to_coast_km,
                spatial_resolution_km=cell.spatial_resolution_km,
            ),
            safety_summary=safety_summary,
            daily_trader_outlook=trader_outlook,
            intervals=intervals,
        )

    async def _notify_cloud_fallback(
        self,
        client: httpx.AsyncClient,
        snapshot_id: str,
        sectors: Sequence[CoastalSector],
    ) -> None:
        try:
            await client.post(
                self._settings.cloud_fallback_webhook_url,  # type: ignore[arg-type]
                headers={"X-Internal-Token": self._settings.internal_api_token},
                json={
                    "triggered_by_snapshot": snapshot_id,
                    "sectors": [s.value for s in sectors],
                },
            )
        except Exception as exc:
            logger.warning("Failed to trigger /internal/ingest/cloud-fallback: %s", exc)
