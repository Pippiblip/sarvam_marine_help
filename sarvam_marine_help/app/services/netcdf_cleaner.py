from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np

# Common NetCDF / HDF5 land-mask and missing-value sentinels seen in INCOIS / MOSDAC / NOAA grids
DEFAULT_SENTINELS: tuple[float, ...] = (
    -9999.0,
    -999.0,
    -32768.0,
    9999.0,
    1e20,
    9.969209968386869e36,  # NC_FILL_FLOAT
    9.96921e36,
)

# Physical plausibility bounds for oceanographic parameters (quarantined to NaN if violated)
PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "sig_wave_height_m": (0.0, 25.0),
    "wind_wave_height_m": (0.0, 25.0),
    "primary_swell_height_m": (0.0, 20.0),
    "secondary_swell_height_m": (0.0, 20.0),
    "wave_period_s": (0.0, 35.0),
    "wind_speed_ms": (0.0, 100.0),
    "wind_gust_ms": (0.0, 120.0),
    "wind_u_ms": (-100.0, 100.0),
    "wind_v_ms": (-100.0, 100.0),
    "current_speed_ms": (0.0, 5.0),
    "current_u_ms": (-5.0, 5.0),
    "current_v_ms": (-5.0, 5.0),
    "sst_c": (-2.0, 40.0),
    "mld_m": (0.0, 500.0),
    "d20_m": (0.0, 500.0),
    "sea_level_height_m": (-10.0, 15.0),
    "angle_deg": (0.0, 360.0),
}


@dataclass
class CleaningReport:
    sentinels_masked: int = 0
    quarantined_out_of_bounds: int = 0
    interpolated_points: int = 0
    quarantined_by_variable: dict[str, int] = field(default_factory=dict)

    def merge(self, other: CleaningReport) -> None:
        self.sentinels_masked += other.sentinels_masked
        self.quarantined_out_of_bounds += other.quarantined_out_of_bounds
        self.interpolated_points += other.interpolated_points
        for k, v in other.quarantined_by_variable.items():
            self.quarantined_by_variable[k] = self.quarantined_by_variable.get(k, 0) + v


def normalize_units(values: np.ndarray, source_unit: str | None, target_unit: str) -> np.ndarray:
    """Convert raw scientific units into canonical SI units."""
    arr = np.asarray(values, dtype=np.float64)
    if not source_unit:
        return arr

    src = source_unit.strip().lower()
    tgt = target_unit.strip().lower()
    if src == tgt:
        return arr

    # Temperature
    if tgt == "c" and src in ("k", "kelvin", "degk"):
        return arr - 273.15

    # Speed
    if tgt == "m/s":
        if src in ("cm/s", "cm s-1"):
            return arr / 100.0
        if src in ("km/h", "kmh", "kph"):
            return arr / 3.6
        if src in ("kt", "kts", "knot", "knots"):
            return arr * 0.514444

    # Length
    if tgt == "m" and src in ("cm",):
        return arr / 100.0

    return arr


def scrub_array(
    raw_values: np.ndarray,
    variable_key: str,
    fill_values: Sequence[float] | None = None,
    source_unit: str | None = None,
    target_unit: str | None = None,
) -> tuple[np.ndarray, CleaningReport]:
    """
    Scrub NetCDF _FillValue / missing_value sentinels, normalize units,
    and quarantine physically impossible values to NaN (never silently clamp).
    """
    report = CleaningReport()
    arr = np.asarray(raw_values, dtype=np.float64).copy()

    # 1. Replace non-finite values (+/- inf) with NaN
    inf_mask = np.isinf(arr)
    if np.any(inf_mask):
        report.sentinels_masked += int(np.sum(inf_mask))
        arr[inf_mask] = np.nan

    # 2. Mask explicit NetCDF _FillValue / missing_value + known scientific sentinels
    all_sentinels: list[float] = list(DEFAULT_SENTINELS)
    if fill_values:
        for fv in fill_values:
            if fv is not None and np.isfinite(fv):
                all_sentinels.append(float(fv))

    for sentinel in all_sentinels:
        # Use relative tolerance for large float32 sentinels like 9.96921e36
        rtol = 1e-5 if abs(sentinel) > 1e6 else 0.0
        atol = 1e-6 if abs(sentinel) <= 1e6 else 0.0
        mask = np.isfinite(arr) & np.isclose(arr, sentinel, rtol=rtol, atol=atol)
        if np.any(mask):
            report.sentinels_masked += int(np.sum(mask))
            arr[mask] = np.nan

    # 3. Unit normalization (performed AFTER sentinel masking so -9999 K doesn't shift)
    if source_unit and target_unit:
        arr = normalize_units(arr, source_unit, target_unit)

    # 4. Physical bounds quarantine
    bounds = PHYSICAL_BOUNDS.get(variable_key)
    if bounds is not None:
        lo, hi = bounds
        oob_mask = np.isfinite(arr) & ((arr < lo) | (arr > hi))
        if np.any(oob_mask):
            count = int(np.sum(oob_mask))
            report.quarantined_out_of_bounds += count
            report.quarantined_by_variable[variable_key] = count
            arr[oob_mask] = np.nan

    return arr, report


def scrub_xarray_dataarray(
    da: Any,
    variable_key: str,
    target_unit: str | None = None,
) -> tuple[np.ndarray, CleaningReport]:
    """
    Helper for xarray.DataArray objects: extracts _FillValue, missing_value, and units
    from both .attrs and .encoding before delegating to scrub_array().
    """
    attrs = getattr(da, "attrs", {}) or {}
    encoding = getattr(da, "encoding", {}) or {}

    fill_candidates: list[float] = []
    for source in (attrs, encoding):
        for key in ("_FillValue", "missing_value"):
            val = source.get(key)
            if val is None:
                continue
            if isinstance(val, (list, tuple, np.ndarray)):
                fill_candidates.extend(float(x) for x in val if np.isfinite(x))
            elif np.isfinite(val):
                fill_candidates.append(float(val))

    source_unit = attrs.get("units") or encoding.get("units")
    return scrub_array(
        raw_values=np.asarray(da.values, dtype=np.float64),
        variable_key=variable_key,
        fill_values=fill_candidates,
        source_unit=source_unit,
        target_unit=target_unit,
    )


def compute_null_ratio(values: np.ndarray) -> float:
    """Return fraction of NaN cells in an array (used for monsoon cloud-cover detection)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    return float(np.sum(~np.isfinite(arr)) / arr.size)


def interpolate_temporal_series(
    timestamps_utc: Sequence[datetime],
    values: np.ndarray,
    max_gap_hours: float = 6.0,
    is_angle_deg: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fill interior temporal NaN gaps up to `max_gap_hours` without extrapolating beyond
    first/last valid timestamps.

    For directional angles (`is_angle_deg=True`), interpolates on the unit circle
    (sin, cos) so wrapping across 350° -> 10° passes through 0°, never 180°.

    Returns:
        (filled_values, was_interpolated_mask)
    """
    arr = np.asarray(values, dtype=np.float64).copy()
    n = arr.shape[0]
    interp_mask = np.zeros(n, dtype=bool)
    if n < 3:
        return arr, interp_mask

    times_h = np.array(
        [ts.astimezone(timezone.utc).timestamp() / 3600.0 for ts in timestamps_utc],
        dtype=np.float64,
    )
    valid_idx = np.flatnonzero(np.isfinite(arr))
    if valid_idx.size < 2:
        return arr, interp_mask

    for pos in range(valid_idx.size - 1):
        left = int(valid_idx[pos])
        right = int(valid_idx[pos + 1])
        if right - left <= 1:
            continue

        gap_hours = times_h[right] - times_h[left]
        if gap_hours > max_gap_hours or gap_hours <= 0:
            continue

        gap_slice = np.arange(left + 1, right)
        frac = (times_h[gap_slice] - times_h[left]) / gap_hours

        if is_angle_deg:
            rad_l = np.deg2rad(arr[left])
            rad_r = np.deg2rad(arr[right])
            sin_interp = (1.0 - frac) * np.sin(rad_l) + frac * np.sin(rad_r)
            cos_interp = (1.0 - frac) * np.cos(rad_l) + frac * np.cos(rad_r)
            # Guard exact 180° opposite vector cancellation
            mag = np.hypot(sin_interp, cos_interp)
            deg_interp = np.where(
                mag < 1e-9,
                arr[left] % 360.0,
                np.rad2deg(np.arctan2(sin_interp, cos_interp)) % 360.0,
            )
            arr[gap_slice] = deg_interp
        else:
            arr[gap_slice] = (1.0 - frac) * arr[left] + frac * arr[right]

        interp_mask[gap_slice] = True

    return arr, interp_mask
