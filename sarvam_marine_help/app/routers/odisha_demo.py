from __future__ import annotations

from fastapi import APIRouter, Query, Request

from app.models.odisha_demo import (
    DemoUserLocation,
    HazardAlertsResponseV1,
    PfzAdvisoryResponseV1,
    SosDistressRequestV1,
    SosDistressResponseV1,
)
from app.services.forecast_store import ForecastStoreProtocol
from app.services.odisha_store import OdishaDemoRepository

router = APIRouter(prefix="/v1", tags=["Odisha MVP Demo Endpoints"])


@router.get("/demo/profile", response_model=DemoUserLocation)
async def get_demo_user_profile(request: Request) -> DemoUserLocation:
    """Returns the demo user's fixed coastal Odisha address used as default when no coords are passed."""
    repo: OdishaDemoRepository = request.app.state.odisha_repo
    return repo.demo_user


@router.get("/advisories/pfz", response_model=PfzAdvisoryResponseV1)
async def get_odisha_pfz(
    request: Request,
    harbour: str | None = Query(
        default=None,
        description="Odisha harbour (Paradip, Puri, Gopalpur, Dhamra, Balasore). Defaults to demo user's coastal location.",
    ),
    lat: float | None = Query(default=None, ge=0.0, le=26.0),
    lon: float | None = Query(default=None, ge=64.0, le=98.0),
    lang: str = Query(default="od-IN"),
) -> PfzAdvisoryResponseV1:
    repo: OdishaDemoRepository = request.app.state.odisha_repo
    return repo.get_pfz_advisory(harbour=harbour, lat=lat, lon=lon, lang=lang)


@router.get("/alerts/hazards", response_model=HazardAlertsResponseV1)
async def get_odisha_hazards(
    request: Request,
    harbour: str | None = Query(
        default=None,
        description="Odisha harbour. Defaults to demo user's coastal location.",
    ),
    lat: float | None = Query(default=None, ge=0.0, le=26.0),
    lon: float | None = Query(default=None, ge=64.0, le=98.0),
) -> HazardAlertsResponseV1:
    repo: OdishaDemoRepository = request.app.state.odisha_repo
    store: ForecastStoreProtocol = request.app.state.forecast_store

    h_info = repo.resolve_harbour(harbour=harbour, lat=lat, lon=lon)
    hit = await store.find_nearest_wet_snapshot(
        lat=h_info["harbour_lat"],
        lon=h_info["harbour_lon"],
        max_radius_km=25.0,
    )
    snap = hit[0] if hit else None
    return repo.get_hazard_alerts(snapshot=snap, harbour=harbour, lat=lat, lon=lon)


@router.post("/sos/distress", response_model=SosDistressResponseV1)
async def trigger_sos_distress(
    payload: SosDistressRequestV1,
    request: Request,
) -> SosDistressResponseV1:
    """
    Logs a maritime distress call, assigns ICG MRSC Paradip (1554), and computes
    Haversine bearing & distance to the nearest safe Odisha landing centre.
    """
    repo: OdishaDemoRepository = request.app.state.odisha_repo
    return repo.log_sos_distress(payload)
