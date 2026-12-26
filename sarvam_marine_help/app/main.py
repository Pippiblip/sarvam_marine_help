from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import Settings, get_settings
from app.routers.internal_ingest import router as internal_ingest_router
from app.routers.odisha_demo import router as odisha_demo_router
from app.routers.public_forecast import router as public_forecast_router
from sarvam_integrations.router import router as sarvam_router
from app.services.forecast_store import (
    ForecastStoreProtocol,
    InMemoryForecastStore,
    PostGISForecastStore,
)
from app.services.odisha_store import OdishaDemoRepository
from app.services.osf_ingestor import OsfIngestionService

logger = logging.getLogger(__name__)


def create_app(
    store_override: ForecastStoreProtocol | None = None,
    settings_override: Settings | None = None,
) -> FastAPI:
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pg_pool = None
        redis_client = None

        if store_override is not None:
            store: ForecastStoreProtocol = store_override
        elif settings.store_backend == "postgis":
            import asyncpg
            import redis.asyncio as aioredis

            pg_pool = await asyncpg.create_pool(dsn=settings.database_url, min_size=2, max_size=10)
            try:
                redis_client = aioredis.from_url(settings.redis_url, decode_responses=True)
                await redis_client.ping()
            except Exception as exc:
                logger.warning("Redis unavailable; proceeding with PostGIS only: %s", exc)
                redis_client = None

            store = PostGISForecastStore(
                pool=pg_pool,
                redis_client=redis_client,
                cache_ttl_seconds=settings.redis_cache_ttl_seconds,
            )
        else:
            store = InMemoryForecastStore()

        odisha_repo = OdishaDemoRepository(
            registry_path=settings.odisha_registry_path,
            snapshot_path=settings.odisha_snapshot_path,
            demo_user_override={
                "name": settings.demo_user_name,
                "address": settings.demo_user_address,
                "lat": settings.demo_user_lat,
                "lon": settings.demo_user_lon,
                "default_harbour": settings.demo_user_harbour,
            },
        )
        loaded = await odisha_repo.hydrate_forecast_store(store)
        logger.info("Hydrated %d Odisha wet coastal snapshots on startup.", loaded)

        app.state.forecast_store = store
        app.state.odisha_repo = odisha_repo
        app.state.osf_ingestor = OsfIngestionService(store=store, settings=settings)

        yield

        if redis_client is not None:
            await redis_client.aclose()
        if pg_pool is not None:
            await pg_pool.close()

    app = FastAPI(
        title="sarvam_marine_help — Pan-India Marine Fisheries Adapter (Odisha MVP)",
        version="1.0.0",
        description=(
            "Authoritative middleware normalizing INCOIS, ISRO MOSDAC, and Open-Meteo marine "
            "observations into compact, threshold-evaluated REST endpoints and Sarvam Voice Agent tools."
        ),
        lifespan=lifespan,
    )

    app.include_router(public_forecast_router)
    app.include_router(odisha_demo_router)
    app.include_router(internal_ingest_router)
    app.include_router(sarvam_router)
    return app


app = create_app()
