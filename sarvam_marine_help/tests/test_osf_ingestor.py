from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pytest
import respx
import xarray as xr
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.marine_forecast import CoastalSector, OsfIngestRequest, Provider
from app.services.forecast_store import InMemoryForecastStore
from app.services.osf_ingestor import MosdacFreshnessClient, OsfIngestionService


def _make_synthetic_incois_netcdf_bytes(start_utc: datetime) -> bytes:
    """Build a real NetCDF3 payload via xarray + scipy with 1 wet cell and 1 land-masked cell."""
    times = np.array(
        [np.datetime64((start_utc + timedelta(hours=3 * i)).replace(tzinfo=None)) for i in range(4)]
    )
    lats = np.array([9.90, 9.94], dtype=np.float64)
    lons = np.array([76.18], dtype=np.float64)

    # Cell (0,0) is wet with a 3h gap at t=1; Cell (1,0) is land-masked (-9999)
    hs = np.array([[[1.6], [-9999.0]], [[np.nan], [-9999.0]], [[2.0], [-9999.0]], [[2.2], [-9999.0]]])
    uwnd = np.full((4, 2, 1), 6.0)
    vwnd = np.full((4, 2, 1), 3.0)
    sst_k = np.full((4, 2, 1), 302.15)  # 29.0 °C in Kelvin
    sst_k[:, 1, :] = -9999.0

    ds = xr.Dataset(
        data_vars={
            "hs": (("time", "latitude", "longitude"), hs, {"_FillValue": -9999.0, "units": "m"}),
            "uwnd": (("time", "latitude", "longitude"), uwnd, {"units": "m/s"}),
            "vwnd": (("time", "latitude", "longitude"), vwnd, {"units": "m/s"}),
            "sst": (("time", "latitude", "longitude"), sst_k, {"_FillValue": -9999.0, "units": "K"}),
        },
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    return bytes(ds.to_netcdf(engine="scipy"))


def test_mosdac_dataset_xml_freshness_gate():
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)
    fresh_xml = """<dataset><timeCoverage><end>2026-12-18T06:00:00Z</end></timeCoverage></dataset>"""
    stale_xml = """<dataset><timeCoverage><end>2026-12-16T00:00:00Z</end></timeCoverage></dataset>"""

    assert MosdacFreshnessClient.parse_dataset_xml(fresh_xml, now, max_age_hours=18.0).is_fresh is True
    assert MosdacFreshnessClient.parse_dataset_xml(stale_xml, now, max_age_hours=18.0).is_fresh is False


@pytest.mark.asyncio
async def test_erddap_hyperslab_ingest_and_public_endpoint_isolation():
    start_utc = datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)
    nc_bytes = _make_synthetic_incois_netcdf_bytes(start_utc)

    settings = Settings(
        store_backend="memory",
        internal_api_token="test-secret-token",
    )
    store = InMemoryForecastStore()

    with respx.mock(assert_all_called=False) as router:
        router.get(settings.isro_mosdac_dataset_xml_url).mock(
            return_value=httpx.Response(
                200,
                text=f"<dataset><timeCoverage><end>{datetime.now(timezone.utc).isoformat()}</end></timeCoverage></dataset>",
            )
        )
        router.get(f"{settings.incois_erddap_base_url}/info/{settings.incois_ww3_dataset_id}/index.json").mock(
            return_value=httpx.Response(
                200,
                json={"table": {"rows": [["attribute", "NC_GLOBAL", "time_coverage_start", "String", "2026-12-18T00:00:00Z"]]}},
            )
        )
        router.get(url__regex=r".*/griddap/incois_ww3_indian_ocean\.nc\?.*").mock(
            return_value=httpx.Response(200, content=nc_bytes)
        )

        async with httpx.AsyncClient() as client:
            ingestor = OsfIngestionService(store=store, settings=settings, http_client=client)
            report = await ingestor.run_ingest(
                OsfIngestRequest(mode="sector_batch", sectors=[CoastalSector.KERALA], horizon_days=3)
            )

    assert report.cells_upserted == 1  # Land-masked cell skipped; wet cell upserted
    assert report.interpolated_point_count == 1  # 3h gap at t=1 was interpolated
    assert report.open_meteo_backup_used is False

    # Verify public GET /v1/forecast/marine serves pre-validated snapshot + internal auth isolation
    app = create_app(store_override=store, settings_override=settings)
    with TestClient(app) as tc:
        # Unauthenticated call to /internal/ingest/osf MUST be rejected
        forbidden = tc.post("/internal/ingest/osf", json={"mode": "sector_batch"})
        assert forbidden.status_code == 403

        # Shoreline coordinate right next to land-masked cell (9.94, 76.18) snaps to wet cell (9.90, 76.18)
        resp = tc.get("/v1/forecast/marine", params={"lat": 9.94, "lon": 76.18, "horizon_days": 3})
        assert resp.status_code == 200
        body = resp.json()
        assert body["location"]["grid_lat"] == 9.90
        assert body["intervals"][1]["provenance"]["is_interpolated"] is True
        assert body["intervals"][1]["waves"]["significant_height_m"] == 1.8
        assert body["intervals"][0]["ocean_physics"]["sst_c"] == 29.0

        # Health endpoint reports upstream metadata with zero external calls
        health = tc.get("/v1/health")
        assert health.status_code == 200
        providers = {s["provider"] for s in health.json()["upstream_sources"]}
        assert Provider.INCOIS_WW3.value in providers
