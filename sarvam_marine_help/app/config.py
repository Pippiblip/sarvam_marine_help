from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class BoundingBox:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float


NORTHERN_INDIAN_OCEAN_BBOX = BoundingBox(
    lat_min=0.0,
    lat_max=26.0,
    lon_min=64.0,
    lon_max=98.0,
)

SECTOR_BBOXES: dict[str, BoundingBox] = {
    "GUJARAT": BoundingBox(20.0, 23.8, 67.5, 73.0),
    "MAHARASHTRA": BoundingBox(15.6, 20.1, 71.5, 73.8),
    "GOA": BoundingBox(14.8, 15.8, 73.0, 74.2),
    "KARNATAKA": BoundingBox(12.7, 14.9, 73.5, 75.0),
    "KERALA": BoundingBox(8.0, 12.8, 74.5, 77.6),
    "SOUTH_TAMIL_NADU": BoundingBox(7.8, 10.5, 77.0, 80.5),
    "NORTH_TAMIL_NADU": BoundingBox(10.5, 13.6, 79.5, 81.5),
    "SOUTH_ANDHRA_PRADESH": BoundingBox(13.5, 16.5, 79.8, 82.8),
    "NORTH_ANDHRA_PRADESH": BoundingBox(16.5, 19.2, 81.8, 85.2),
    "ODISHA": BoundingBox(19.0, 21.8, 84.5, 87.8),
    "WEST_BENGAL": BoundingBox(20.8, 22.6, 87.4, 89.5),
    "ANDAMAN_NICOBAR": BoundingBox(6.5, 14.2, 91.8, 94.5),
    "LAKSHADWEEP": BoundingBox(8.0, 12.6, 71.4, 74.2),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = "development"
    log_level: str = "INFO"

    internal_api_token: str = Field(
        default="dev-internal-token",
        description="Shared secret required on /internal/* endpoints.",
    )

    store_backend: Literal["memory", "postgis"] = "memory"
    database_url: str = "postgresql://marine:marine_pass@localhost:5432/marine_adapter"
    redis_url: str = "redis://localhost:6379/0"
    redis_cache_ttl_seconds: int = 1800

    # Odisha Demo User Coastal Location Defaults (Nehru Bangla Fish Landing Centre, Paradip)
    demo_user_name: str = "Bikram Behera"
    demo_user_address: str = (
        "Nehru Bangla Fish Landing Centre, Atharbanki, Paradip, Jagatsinghpur, Odisha 754142"
    )
    demo_user_lat: float = 20.2896
    demo_user_lon: float = 86.7042
    demo_user_harbour: str = "PARADIP"
    odisha_registry_path: str = "data/odisha_registry.json"
    odisha_snapshot_path: str = "data/odisha_snapshot.json"

    # Upstream scientific portals & backups
    incois_erddap_base_url: str = "https://erddap.incois.gov.in/erddap"
    incois_ww3_dataset_id: str = "incois_ww3_indian_ocean"
    incois_roms_dataset_id: str = "incois_roms_coastal"
    incois_pfz_odisha_url: str = "https://incois.gov.in/MarineFisheries/TextDataHome"
    incois_hwa_url: str = "https://incois.gov.in/site/services/hwa.jsp"
    isro_mosdac_dataset_xml_url: str = "https://www.mosdac.gov.in/live_data/dataset.xml"
    open_meteo_marine_url: str = "https://marine-api.open-meteo.com/v1/marine"
    open_meteo_weather_url: str = "https://api.open-meteo.com/v1/forecast"

    cloud_fallback_webhook_url: str | None = None

    # Pipeline controls
    upstream_http_timeout_seconds: float = 25.0
    mosdac_max_age_hours: float = 18.0
    cloud_cover_null_ratio_threshold: float = 0.40
    max_wave_interp_gap_hours: int = 6
    max_physics_interp_gap_hours: int = 24
    forecast_validity_hours: int = 6
    offshore_miss_rate_limit_per_min: int = 20


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
