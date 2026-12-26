from __future__ import annotations

import hmac
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status

from app.config import Settings, get_settings
from app.models.marine_forecast import OsfIngestReport, OsfIngestRequest
from app.services.osf_ingestor import OsfIngestionService

router = APIRouter(prefix="/internal/ingest", tags=["Internal Ingestion Workers"])


def require_internal_auth(
    x_internal_token: str | None = Header(default=None, alias="X-Internal-Token"),
    settings: Settings = Depends(get_settings),
) -> None:
    """Enforce strict isolation so public clients can never invoke /internal/* endpoints."""
    if not x_internal_token or not hmac.compare_digest(
        x_internal_token, settings.internal_api_token
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: internal worker authentication required.",
        )


@router.post(
    "/osf",
    response_model=OsfIngestReport,
    dependencies=[Depends(require_internal_auth)],
)
async def ingest_ocean_state_forecast(
    payload: OsfIngestRequest,
    request: Request,
) -> OsfIngestReport:
    """
    Scheduled every 3–6h by cron/Celery/Cloud Scheduler.
    Pulls INCOIS ERDDAP NetCDF hyperslabs, checks ISRO MOSDAC freshness,
    falls back to Open-Meteo Marine if needed, runs deterministic safety thresholds,
    and atomically updates the Internal Forecast Store.
    """
    service: OsfIngestionService = request.app.state.osf_ingestor
    try:
        return await service.run_ingest(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
