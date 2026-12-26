from datetime import datetime, timezone
from pathlib import Path

from app.models.marine_forecast import CoastalSector, SafetyStatus
from app.models.odisha_demo import EmergencyCategory, SosDistressRequestV1
from app.services.forecast_store import InMemoryForecastStore
from app.services.odisha_store import OdishaDemoRepository
from scripts.seed_odisha_demo_snapshot import generate_seed_snapshot


async def test_odisha_demo_default_coastal_address_and_endpoints(tmp_path: Path):
    snap_file = tmp_path / "odisha_snapshot.json"
    generate_seed_snapshot(
        registry_path=Path("data/odisha_registry.json"),
        snapshot_path=snap_file,
        now_utc=datetime(2026, 12, 26, 6, 0, tzinfo=timezone.utc),
    )

    store = InMemoryForecastStore()
    repo = OdishaDemoRepository(
        registry_path=Path("data/odisha_registry.json"),
        snapshot_path=snap_file,
    )
    loaded = await repo.hydrate_forecast_store(store)
    assert loaded == 5

    # Default demo user is onshore at Nehru Bangla Fish Landing Centre, Paradip (20.2896, 86.7042)
    assert repo.demo_user.default_harbour == "PARADIP"
    hit = await store.find_nearest_wet_snapshot(
        lat=repo.demo_user.lat,
        lon=repo.demo_user.lon,
        max_radius_km=15.0,
    )
    assert hit is not None
    snap, dist_km = hit
    assert snap.location.sector_id == CoastalSector.ODISHA
    assert dist_km < 6.0  # Snapped safely from coastal landing address to wet Bay of Bengal cell

    # Compact spoken-ready voice projection
    h_info = repo.resolve_harbour(lat=repo.demo_user.lat, lon=repo.demo_user.lon)
    compact = repo.build_compact_voice_forecast(snap, h_info, repo.demo_user.lat, repo.demo_user.lon)
    assert compact.harbour_id == "PARADIP"
    assert compact.safety_status in (
        SafetyStatus.CAUTION,
        SafetyStatus.UNSAFE_SMALL_VESSELS,
        SafetyStatus.NO_VENTURE,
    )
    assert compact.active_ban_notice is not None  # Nov 1 - May 31 Olive Ridley ban active on Dec 26

    # PFZ & Hazards default cleanly to Paradip
    pfz = repo.get_pfz_advisory()
    assert pfz.zones[0].harbour_id == "PARADIP"
    assert pfz.ban_active is True

    hazards = repo.get_hazard_alerts(snapshot=snap)
    assert hazards.active_count >= 2  # High wave + Olive Ridley fishing ban

    # SOS distress uses default coastal location & routes to ICG MRSC Paradip (1554)
    sos = repo.log_sos_distress(
        SosDistressRequestV1(emergency_type=EmergencyCategory.ENGINE_FAILURE)
    )
    assert sos.assigned_mrcc == "Indian Coast Guard MRSC Paradip"
    assert sos.coast_guard_helpline == "1554"
    assert sos.ticket_id.startswith("SOS-OD-")
