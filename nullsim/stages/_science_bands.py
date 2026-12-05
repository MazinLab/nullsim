"""Shared science-band photon-budget helpers for simultaneous modes."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from nullsim.physics.photometry import (
    BAND_EFFECTIVE_WAVELENGTH_UM,
    photon_rate_per_m2_per_bin,
)

logger = logging.getLogger(__name__)

# Johnson V and Cousins R widths are the Bessell (1990) FWHMs.
BANDPASS_UM: dict[str, tuple[float, float]] = {
    "V": (0.545, 0.088),
    "R": (0.641, 0.138),
    "I": (0.806, 0.15),
    "Y": (1.02, 0.12),
    "J": (1.25, 0.16),
    "H": (1.65, 0.30),
    "K": (2.20, 0.40),
}


class ScienceBandSpec(BaseModel):
    """A science band outside ``BANDPASS_UM``: rectangular passband plus the
    Vega zero-point band whose magnitude and zero point price its photons.

    ``transmission`` is relative, with the same meaning as the entries of
    ``simultaneous_science_band_transmissions``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    center_um: float = Field(gt=0.0)
    width_um: float = Field(gt=0.0)
    zero_point_band: Literal["V", "R", "I", "Y", "J", "H", "K"]
    transmission: float = Field(default=1.0, gt=0.0)

    @property
    def label(self) -> str:
        return f"{self.zero_point_band}@{self.center_um:g}um"

    @property
    def edges_um(self) -> tuple[float, float]:
        half = 0.5 * self.width_um
        return self.center_um - half, self.center_um + half

    def contains(self, wavelength_um: float) -> bool:
        lo, hi = self.edges_um
        return lo - _EDGE_TOLERANCE_UM <= wavelength_um <= hi + _EDGE_TOLERANCE_UM


def band_magnitude(
    magnitude: float,
    band: str,
    band_magnitudes: Mapping[str, float] | None,
) -> float:
    """The scene's resolved magnitude in ``band``, else the legacy ``magnitude``."""

    if band_magnitudes is None:
        return float(magnitude)
    return float(band_magnitudes.get(band, magnitude))


def infer_band_from_wavelength_um(
    wavelength_um: float, bands: Sequence[str] | None = None
) -> str:
    """Return the band of ``bands`` (default all of ``BANDPASS_UM``) whose
    center is nearest the wavelength. Stages that support only some bands
    pass them, so a grid between two bands resolves to one they can use."""

    wavelength = float(wavelength_um)
    if not math.isfinite(wavelength) or wavelength <= 0.0:
        raise ValueError(f"wavelength_um must be finite and positive, got {wavelength!r}.")
    return min(
        BANDPASS_UM if bands is None else bands,
        key=lambda band: abs(BANDPASS_UM[band][0] - wavelength),
    )


def active_zero_point_band(
    wavelength_grid_um: Sequence[float],
    custom_bands: Sequence[ScienceBandSpec] = (),
) -> str:
    """Zero-point band of this run's own photons: that of the custom band
    containing the grid's middle wavelength, else the nearest letter. The
    rule ``simultaneous_band_rate_scale`` uses for the active band."""

    middle_um = _grid_middle_um(wavelength_grid_um, "active_zero_point_band")
    current = next((b for b in custom_bands if b.contains(middle_um)), None)
    if current is not None:
        return current.zero_point_band
    return infer_band_from_wavelength_um(middle_um)


def warn_if_band_mismatch(
    band: str,
    wavelength_grid_um: Sequence[float],
    stage_name: str,
) -> None:
    """Log a warning when a stage's photometric band is far from its grid.

    Detector and characterization stages default to ``band = "J"`` rather
    than inferring it, so a 0.76 um grid that forgets ``band = "I"`` would
    price its photons with the J zero point. The test is distance, not the
    nearest letter: a band whose effective wavelength lies within 20% of the
    grid center is a deliberate choice (I for a 0.70 um custom band whose
    nearest letter is R), and a forgotten default is much farther (J at
    0.76 um is 62% off).
    """

    middle_um = _grid_middle_um(wavelength_grid_um, stage_name)
    effective_um = BAND_EFFECTIVE_WAVELENGTH_UM.get(str(band).upper())
    if effective_um is None or abs(effective_um - middle_um) > 0.2 * middle_um:
        logger.warning(
            "%s: photometric band %r is far from the wavelength grid center "
            "%.4g um (nearest band %r); photons are priced with the %r zero point.",
            stage_name,
            band,
            middle_um,
            infer_band_from_wavelength_um(middle_um),
            band,
        )


def simultaneous_band_rate_scale(
    *,
    magnitude: float,
    current_wavelength_grid_um: Sequence[float],
    science_bands: Sequence[str],
    band_transmissions: Sequence[float],
    stage_name: str,
    reference_wavelength_um: float | None = None,
    custom_bands: Sequence[ScienceBandSpec] = (),
    band_magnitudes: Mapping[str, float] | None = None,
) -> tuple[float, tuple[str, ...], str]:
    """Scale a single-band photon budget to a simultaneous-band budget.

    The current run carries one wavelength grid, but instruments such as
    NAYRA can feed a servo with photons from several science bands at once.
    This helper returns the multiplicative rate scale:

        sum(rate_per_m2(band) * transmission_band)
        / (current_grid_rate_per_m2 * current_band_transmission)

    The current-grid denominator uses the inferred photometric band for
    its zero point and the explicit bin widths from the resolved grid.
    When no transmissions are supplied, all transmissions are treated as
    unity. ``science_bands`` name ``BANDPASS_UM`` letters;
    ``custom_bands`` add arbitrary passbands, each priced with its own
    zero-point band. No two pooled bands may overlap (the same photons
    would count twice).

    The run's own band, shared with ``pooled_band_photon_ratios`` and so
    with the fringe observability CRLB: the custom band containing the
    grid's middle wavelength, else the listed letter nearest it. Its zero
    point and transmission price the denominator, and its passband photons
    enter the numerator like any other band's, so the scale counts the
    passband rather than the grid (the same when the grid spans the band).
    The pooled bands must include it.

    Each band's photons use the star's magnitude in that band's zero-point
    band from ``band_magnitudes`` (the scene's resolved per-band
    magnitudes) when it holds one, else the legacy ``magnitude``, and the
    denominator does the same for the inferred band. Without
    ``band_magnitudes`` every band reuses ``magnitude``, the legacy rule.

    With ``reference_wavelength_um`` set, each band's photons count as
    information-equivalent photons at the reference wavelength,
    ``N_b (lambda_ref / lambda_b)^2``: a phase estimate from N photons has
    variance ~1/N, and the OPD is ``lambda phase / 2 pi``, so the OPD Fisher
    information per photon scales as ``1/lambda^2``. Use it for piston (OPD)
    estimation, not for intensity budgets. The current-grid denominator is
    left unweighted because the caller treats those photons as being at the
    reference wavelength.
    """

    pooled = _pool_bands(
        magnitude=magnitude,
        current_wavelength_grid_um=current_wavelength_grid_um,
        science_bands=science_bands,
        band_transmissions=band_transmissions,
        stage_name=stage_name,
        custom_bands=custom_bands,
        band_magnitudes=band_magnitudes,
    )
    if pooled.bands == ():
        return 1.0, (), pooled.current_band

    total_rate = 0.0
    for band, rate in zip(pooled.bands, pooled.rates, strict=True):
        information_weight = (
            1.0
            if reference_wavelength_um is None
            else (float(reference_wavelength_um) / band.center_um) ** 2
        )
        total_rate += rate * information_weight
    return float(total_rate / pooled.current_rate), pooled.labels, pooled.current_band


def pooled_band_photon_ratios(
    *,
    magnitude: float,
    current_wavelength_grid_um: Sequence[float],
    stage_name: str,
    custom_bands: Sequence[ScienceBandSpec] = (),
    band_magnitudes: Mapping[str, float] | None = None,
    science_bands: Sequence[str] = (),
    band_transmissions: Sequence[float] = (),
) -> tuple[tuple[str, float, float, bool], ...]:
    """Per pooled band: ``(label, center_um, photon ratio, is_current)``.

    The photon ratio is the band's rate times transmission over the current
    grid's rate times the current band's transmission, the terms that
    ``simultaneous_band_rate_scale`` sums. ``is_current`` marks the run's
    own band (see ``simultaneous_band_rate_scale``); its ratio is the
    passband's photons over the grid's, one when the grid spans the band.
    """

    pooled = _pool_bands(
        magnitude=magnitude,
        current_wavelength_grid_um=current_wavelength_grid_um,
        science_bands=science_bands,
        band_transmissions=band_transmissions,
        stage_name=stage_name,
        custom_bands=custom_bands,
        band_magnitudes=band_magnitudes,
    )
    return tuple(
        (label, band.center_um, rate / pooled.current_rate, i == pooled.current_index)
        for i, (label, band, rate) in enumerate(
            zip(pooled.labels, pooled.bands, pooled.rates, strict=True)
        )
    )


@dataclass(frozen=True)
class _PooledBands:
    bands: tuple[ScienceBandSpec, ...]
    labels: tuple[str, ...]
    rates: tuple[float, ...]  # photon rate per m2 times transmission
    current_rate: float
    current_band: str
    current_index: int | None


def _pool_bands(
    *,
    magnitude: float,
    current_wavelength_grid_um: Sequence[float],
    science_bands: Sequence[str],
    band_transmissions: Sequence[float],
    stage_name: str,
    custom_bands: Sequence[ScienceBandSpec],
    band_magnitudes: Mapping[str, float] | None,
) -> _PooledBands:
    normalized_bands = _normalize_bands(science_bands, stage_name)
    current_band = _current_band(current_wavelength_grid_um, stage_name)
    if not normalized_bands and not custom_bands:
        return _PooledBands((), (), (), 1.0, current_band, None)

    transmissions = _normalize_transmissions(
        normalized_bands,
        band_transmissions,
        stage_name,
    )
    middle_um = _grid_middle_um(current_wavelength_grid_um, stage_name)
    _reject_overlap(normalized_bands, custom_bands, stage_name)
    bands = [
        ScienceBandSpec(
            center_um=BANDPASS_UM[band][0],
            width_um=BANDPASS_UM[band][1],
            zero_point_band=band,
            transmission=transmission,
        )
        for band, transmission in zip(normalized_bands, transmissions, strict=True)
    ]
    current_index = next(
        (len(bands) + i for i, b in enumerate(custom_bands) if b.contains(middle_um)),
        None,
    )
    if current_index is not None:
        current_band = custom_bands[current_index - len(bands)].zero_point_band
    else:
        current_index = next(
            (i for i, b in enumerate(bands) if b.zero_point_band == current_band), None
        )
    if current_index is None:
        raise ValueError(
            f"{stage_name}: the pooled science bands must include this run's "
            f"own band (the grid center, {middle_um:g} um, lies in none of "
            "them); its photons are the ones the scale multiplies."
        )
    bands.extend(custom_bands)
    current_transmission = bands[current_index].transmission
    current_rate = grid_photon_rate_per_m2(
        magnitude=band_magnitude(magnitude, current_band, band_magnitudes),
        wavelength_grid_um=current_wavelength_grid_um,
        band=current_band,
        stage_name=stage_name,
    ) * current_transmission
    if current_rate <= 0.0:
        raise ValueError(
            f"{stage_name}: current-grid photon rate is {current_rate}; "
            "cannot scale to simultaneous science bands."
        )
    rates = tuple(
        photon_rate_per_m2_per_bin(
            band_magnitude(magnitude, band.zero_point_band, band_magnitudes),
            band.center_um,
            band.width_um,
            band=band.zero_point_band,
        )
        * band.transmission
        for band in bands
    )
    labels = normalized_bands + tuple(b.label for b in custom_bands)
    return _PooledBands(
        tuple(bands), labels, rates, current_rate, current_band, current_index
    )


def _reject_overlap(
    letters: tuple[str, ...],
    custom_bands: Sequence[ScienceBandSpec],
    stage_name: str,
) -> None:
    """Raise when two pooled bands, letter or custom, overlap.

    Bands that share an edge do not overlap; the 1e-9 um tolerance absorbs
    the rounding in ``center -+ width / 2``.
    """

    spans: list[tuple[str, float, float]] = []
    named = [
        (f"letter band {b}", BANDPASS_UM[b][0] - 0.5 * BANDPASS_UM[b][1],
         BANDPASS_UM[b][0] + 0.5 * BANDPASS_UM[b][1])
        for b in letters
    ] + [(f"band {b.label}", *b.edges_um) for b in custom_bands]
    for name, lo, hi in named:
        for other, other_lo, other_hi in spans:
            if min(hi, other_hi) - max(lo, other_lo) > _EDGE_TOLERANCE_UM:
                raise ValueError(
                    f"{stage_name}: simultaneous science {name} ({lo:g}-{hi:g} "
                    f"um) overlaps {other} ({other_lo:g}-{other_hi:g} um); its "
                    "photons would be counted twice."
                )
        spans.append((name, lo, hi))


_EDGE_TOLERANCE_UM = 1.0e-9


def _grid_middle_um(wavelength_grid_um: Sequence[float], stage_name: str) -> float:
    values = tuple(float(value) for value in wavelength_grid_um)
    if not values:
        raise ValueError(f"{stage_name}: wavelength grid is empty.")
    return values[len(values) // 2]


def grid_photon_rate_per_m2(
    *,
    magnitude: float,
    wavelength_grid_um: Sequence[float],
    band: str,
    stage_name: str,
) -> float:
    """Return rectangular-bin photon rate per m2 for an existing grid."""

    wl = np.asarray(tuple(float(value) for value in wavelength_grid_um), dtype=np.float64)
    if wl.size == 0:
        raise ValueError(f"{stage_name}: wavelength grid is empty.")
    if not np.all(np.isfinite(wl)) or np.any(wl <= 0.0):
        raise ValueError(f"{stage_name}: wavelength grid must be finite and positive.")
    if wl.size == 1:
        bandwidth_um = np.array([wl[0]], dtype=np.float64)
    else:
        edges = np.empty(wl.size + 1, dtype=np.float64)
        edges[1:-1] = 0.5 * (wl[:-1] + wl[1:])
        edges[0] = wl[0] - 0.5 * (wl[1] - wl[0])
        edges[-1] = wl[-1] + 0.5 * (wl[-1] - wl[-2])
        bandwidth_um = np.diff(edges)
    return float(
        np.sum(
            [
                photon_rate_per_m2_per_bin(
                    magnitude,
                    float(wavelength),
                    float(width),
                    band=band,
                )
                for wavelength, width in zip(wl, bandwidth_um, strict=True)
            ]
        )
    )


def _current_band(wavelength_grid_um: Sequence[float], stage_name: str) -> str:
    return infer_band_from_wavelength_um(_grid_middle_um(wavelength_grid_um, stage_name))


def _normalize_bands(science_bands: Sequence[Any], stage_name: str) -> tuple[str, ...]:
    normalized: list[str] = []
    for value in science_bands:
        band = str(value).upper()
        if band not in BANDPASS_UM:
            supported = ", ".join(sorted(BANDPASS_UM))
            raise ValueError(
                f"{stage_name}: unsupported simultaneous science band {value!r}; "
                f"supported bands are {supported}."
            )
        normalized.append(band)
    return tuple(normalized)


def _normalize_transmissions(
    science_bands: tuple[str, ...],
    band_transmissions: Sequence[float],
    stage_name: str,
) -> tuple[float, ...]:
    if len(band_transmissions) == 0:
        return tuple(1.0 for _ in science_bands)
    if len(band_transmissions) != len(science_bands):
        raise ValueError(
            f"{stage_name}: simultaneous_science_band_transmissions length "
            f"({len(band_transmissions)}) must match simultaneous_science_bands "
            f"length ({len(science_bands)})."
        )
    out = tuple(float(value) for value in band_transmissions)
    if any((not math.isfinite(value)) or value <= 0.0 for value in out):
        raise ValueError(
            f"{stage_name}: simultaneous science-band transmissions must be "
            "finite and positive."
        )
    return out


__all__ = [
    "BANDPASS_UM",
    "ScienceBandSpec",
    "active_zero_point_band",
    "band_magnitude",
    "pooled_band_photon_ratios",
    "grid_photon_rate_per_m2",
    "infer_band_from_wavelength_um",
    "simultaneous_band_rate_scale",
    "warn_if_band_mismatch",
]
