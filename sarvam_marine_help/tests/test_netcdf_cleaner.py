from datetime import datetime, timedelta, timezone

import numpy as np

from app.services.netcdf_cleaner import (
    compute_null_ratio,
    interpolate_temporal_series,
    scrub_array,
)


def test_scrub_fill_values_units_and_bounds_quarantine():
    # Kelvin temps with NetCDF sentinels + one physically impossible 900 K spike
    raw_k = np.array([301.15, -9999.0, 9.96921e36, 900.0, 302.65])
    cleaned, report = scrub_array(
        raw_values=raw_k,
        variable_key="sst_c",
        fill_values=[-9999.0],
        source_unit="K",
        target_unit="c",
    )
    assert np.isclose(cleaned[0], 28.0)
    assert np.isnan(cleaned[1])
    assert np.isnan(cleaned[2])
    assert np.isnan(cleaned[3])  # Quarantined out of [-2, 40] °C
    assert np.isclose(cleaned[4], 29.5)
    assert report.sentinels_masked == 2
    assert report.quarantined_out_of_bounds == 1
    assert compute_null_ratio(cleaned) == 0.6


def test_temporal_interpolation_respects_max_gap_and_circular_wrap():
    t0 = datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)
    ts = [t0 + timedelta(hours=3 * i) for i in range(6)]

    # 3h gap at index 1 (interpolated), 9h gap at indices 3 & 4 (exceeds max_gap=6h -> stays NaN)
    waves = np.array([1.2, np.nan, 1.8, np.nan, np.nan, 2.4])
    filled, mask = interpolate_temporal_series(ts, waves, max_gap_hours=6.0)
    assert np.isclose(filled[1], 1.5)
    assert mask[1] is np.True_
    assert np.isnan(filled[3]) and np.isnan(filled[4])
    assert not mask[3] and not mask[4]

    # Angular wrap-around: 350° -> NaN -> 10° MUST interpolate through 0°, NOT 180°
    angles = np.array([350.0, np.nan, 10.0])
    ang_filled, ang_mask = interpolate_temporal_series(ts[:3], angles, max_gap_hours=6.0, is_angle_deg=True)
    assert ang_mask[1] is np.True_
    assert min(ang_filled[1], 360.0 - ang_filled[1]) < 1e-6
