"""Photometric zero-point primitives for photon-rate calculations.

SPEC §15.2 calls for pure physics modules guided by KILO/NAYRA behavior while
pinning their assumptions in tests. This module starts that framework with
2MASS near-IR Vega zero points from Cohen, Wheaton & Megeath 2003, AJ 126,
1090; the optical V, R, and I zero points come from Bessell, Castelli & Plez
1998, A&A 333, 231.

The public API uses SI flux-density units. Cohen+ list the 2MASS J value as
3.129e-13 W cm^-2 um^-1, which is 3.129e-9 W m^-2 um^-1 after unit conversion.

NaN handling: Non-finite magnitude inputs (NaN, ±inf) propagate through the
computation rather than raising. ``magnitude = NaN`` returns NaN;
``magnitude = +inf`` (infinitely faint) returns 0; ``magnitude = -inf``
(infinitely bright) returns +inf. This lets catalog rows with missing or
unobserved photometry (e.g. astropy/SIMBAD results with NaN bands) flow
through the photon-rate calculation unchanged. **Callers are responsible
for filtering catalog rows with missing photometry before interpreting
results.** Non-magnitude inputs (wavelength, bandwidth, zero-point) still
require finite positive values and raise ``ValueError`` otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import NDArray

_VJ_COLOR: dict[str, float] = {
    "O": 0.0,
    "B": 0.0,
    "A": 0.1,
    "F": 0.7,
    "G": 1.1,
    "K": 1.8,
    "M": 3.5,
}

_RJ_COLOR: dict[str, float] = {
    "O": 0.1,
    "B": 0.0,
    "A": 0.05,
    "F": 0.4,
    "G": 0.65,
    "K": 1.15,
    "M": 2.0,
}

_YJ_COLOR: dict[str, float] = {
    "O": 0.0,
    "B": 0.0,
    "A": 0.05,
    "F": 0.15,
    "G": 0.25,
    "K": 0.35,
    "M": 0.5,
}

_IJ_COLOR: dict[str, float] = {
    "O": -0.05,
    "B": -0.05,
    "A": 0.0,
    "F": 0.25,
    "G": 0.45,
    "K": 0.75,
    "M": 1.4,
}

_JH_COLOR: dict[str, float] = {
    "O": -0.1,
    "B": -0.05,
    "A": 0.0,
    "F": 0.15,
    "G": 0.3,
    "K": 0.5,
    "M": 0.6,
}

_JK_COLOR: dict[str, float] = {
    "O": -0.2,
    "B": -0.1,
    "A": 0.0,
    "F": 0.2,
    "G": 0.4,
    "K": 0.7,
    "M": 0.85,
}


def j_band_zero_point_flux_density() -> float:
    """Return the 2MASS J-band Vega zero-point flux density.

    The value is from Cohen, Wheaton & Megeath 2003, AJ 126, 1090, Table 2 /
    the 2MASS Explanatory Supplement: 3.129e-13 W cm^-2 um^-1 at
    lambda = 1.235 um. This function returns the SI-converted value in
    W m^-2 um^-1.

    Returns:
        Vega zero-point spectral flux density in W m^-2 um^-1.
    """
    return 3.129e-9


def h_band_zero_point_flux_density() -> float:
    """Return the 2MASS H-band Vega zero-point flux density.

    From Cohen, Wheaton & Megeath 2003, AJ 126, 1090, Table 2 (the
    2MASS Explanatory Supplement value): 1.133e-13 W cm^-2 um^-1 at
    lambda = 1.662 um, returned here in SI W m^-2 um^-1.
    """
    return 1.133e-9


def k_band_zero_point_flux_density() -> float:
    """Return the 2MASS Ks-band Vega zero-point flux density.

    From Cohen, Wheaton & Megeath 2003, AJ 126, 1090, Table 2: 4.283e-14
    W cm^-2 um^-1 at lambda = 2.159 um, returned in SI W m^-2 um^-1.
    """
    return 4.283e-10


def y_band_zero_point_flux_density() -> float:
    """Return the UKIDSS / MKO Y-band Vega zero-point flux density.

    Hewett+ 2006, MNRAS 367, 454, Table 7: 5.71e-13 W cm^-2 um^-1
    (2026 Jy) at the effective wavelength lambda = 1.0305 um, returned in
    SI W m^-2 um^-1. KILO's ``VEGA_ZEROPOINTS_JY`` Y entry is the same
    2026 Jy.
    """
    return 5.71e-9


def i_band_zero_point_flux_density() -> float:
    """Return the Cousins I-band Vega zero-point flux density.

    Bessell, Castelli & Plez 1998, A&A 333, 231 list a Cousins I effective
    wavelength near 0.806 um and a Vega zero point of about 2416 Jy. Converting
    F_nu to F_lambda gives 1.12e-8 W m^-2 um^-1. This optical band is the
    closest broad-band proxy for HWO's 0.8 um first-pass grid.
    """
    return 1.12e-8


def v_band_zero_point_flux_density() -> float:
    """Return the Johnson V-band Vega zero-point flux density.

    Bessell, Castelli & Plez 1998, A&A 333, 231, Table A2: 363.1e-11
    erg cm^-2 s^-1 A^-1 at lambda_eff = 0.545 um, which is 3.631e-8
    W m^-2 um^-1.
    """
    return 3.631e-8


def r_band_zero_point_flux_density() -> float:
    """Return the Cousins R-band Vega zero-point flux density.

    Bessell, Castelli & Plez 1998, A&A 333, 231, Table A2: 217.7e-11
    erg cm^-2 s^-1 A^-1 at lambda_eff = 0.641 um, which is 2.177e-8
    W m^-2 um^-1.
    """
    return 2.177e-8


# Private dispatch table: normalized band name → zero-point callable.
# Adding a new band is a one-line change here; no signature change required.
_ZERO_POINT_FN: dict[str, Callable[[], float]] = {
    "V": v_band_zero_point_flux_density,
    "R": r_band_zero_point_flux_density,
    "I": i_band_zero_point_flux_density,
    "Y": y_band_zero_point_flux_density,
    "J": j_band_zero_point_flux_density,
    "H": h_band_zero_point_flux_density,
    "K": k_band_zero_point_flux_density,
}


def magnitude_to_flux_density(
    magnitude: float,
    zero_point_flux_density: float,
) -> float:
    """Convert a Vega-system magnitude into spectral flux density.

    Non-finite magnitude inputs (NaN, ±inf) propagate as NaN / 0 / +inf
    through the Pogson formula rather than raising; callers with catalog
    data containing missing photometry should filter rows before
    interpreting the result. See the module docstring for the policy.

    Args:
        magnitude: Vega-system apparent magnitude. Negative finite magnitudes
            are valid and represent sources brighter than Vega. NaN, +inf,
            and -inf are accepted and propagate naturally
            (NaN -> NaN, +inf -> 0, -inf -> +inf).
        zero_point_flux_density: Zero-magnitude flux density in W m^-2 um^-1.
            Must be finite and positive.

    Returns:
        Spectral flux density in W m^-2 um^-1.

    Raises:
        ValueError: If the zero point is not finite and positive.
    """
    magnitude_value = float(magnitude)
    zero_point_value = _require_positive_finite_float(
        zero_point_flux_density,
        "zero_point_flux_density",
    )
    return zero_point_value * 10.0 ** (-0.4 * magnitude_value)


def photon_rate_per_m2_per_bin(
    magnitude: float,
    wavelength_um: float,
    bandwidth_um: float,
    band: str = "J",
) -> float:
    """Convert a Vega magnitude into photons s^-1 m^-2 in one wavelength bin.

    This is a rectangular-bin approximation: the zero-point spectral flux
    density is treated as constant across ``bandwidth_um`` and divided by the
    photon energy at ``wavelength_um``.

    Args:
        magnitude: Vega-system apparent magnitude. Negative finite magnitudes
            are valid and represent sources brighter than Vega.
        wavelength_um: Photon wavelength in micrometers.
        bandwidth_um: Spectral-bin width in micrometers.
        band: Photometric band for the Vega zero point.

    Returns:
        Photon rate in photons s^-1 m^-2 for one rectangular spectral bin.
        Non-finite magnitude inputs propagate (NaN -> NaN, +inf -> 0,
        -inf -> +inf); see module docstring.

    Raises:
        ValueError: If band is unsupported, or wavelength/bandwidth are not
            finite and positive.
    """
    normalized_band = _normalize_band(band)
    if normalized_band not in _ZERO_POINT_FN:
        supported = ", ".join(sorted(_ZERO_POINT_FN))
        raise ValueError(
            f"Unsupported photometric band '{band}'. Supported bands: {supported}."
        )

    wavelength_value_um = _require_positive_finite_float(
        wavelength_um,
        "wavelength_um",
    )
    bandwidth_value_um = _require_positive_finite_float(
        bandwidth_um,
        "bandwidth_um",
    )
    flux_density_w_m2_um = magnitude_to_flux_density(
        magnitude,
        _ZERO_POINT_FN[normalized_band](),
    )
    photon_energy_j = _photon_energy_joule(wavelength_value_um)
    return flux_density_w_m2_um * bandwidth_value_um / photon_energy_j


def jmag_to_band_mag(
    jmag: float,
    band: str,
    spectral_type: str | None = None,
    *,
    default_spectral_type: str = "F",
) -> float:
    """Estimate a broad-band magnitude from J magnitude and stellar type.

    The color table follows the compact KILO/NAYRA convention derived from
    Pecaut & Mamajek dwarf colors. Only the spectral class letter is used
    (``"G2V"`` -> ``"G"``). Unknown or missing spectral types fall back to
    ``default_spectral_type``.
    """

    magnitude = float(jmag)
    normalized_band = _normalize_band(band)
    key = _spectral_key(spectral_type, default_spectral_type)
    if normalized_band == "J":
        return magnitude
    if normalized_band == "V":
        return magnitude + _VJ_COLOR[key]
    if normalized_band == "R":
        return magnitude + _RJ_COLOR[key]
    if normalized_band == "I":
        return magnitude + _IJ_COLOR[key]
    if normalized_band == "Y":
        return magnitude + _YJ_COLOR[key]
    if normalized_band == "H":
        return magnitude - _JH_COLOR[key]
    if normalized_band == "K":
        return magnitude - _JK_COLOR[key]
    raise ValueError("band must be one of V, R, I, Y, J, H, or K.")


def stellar_band_magnitude_from_jmag(
    jmag: float,
    band: str,
    spectral_type: str | None = None,
    *,
    derive_from_jmag: bool = False,
    default_spectral_type: str = "F",
    band_magnitudes: Mapping[str, float] | None = None,
) -> float:
    """Return the magnitude to use with a band-specific Vega zero point.

    Precedence: the scene's resolved per-band magnitudes
    (``band_magnitudes``, from ``resolve_star_band_magnitudes``) when they
    hold ``band``; otherwise the compact color conversion from scene J
    magnitude and spectral class when ``derive_from_jmag``; otherwise the
    legacy KILO/NAYRA behavior of passing the J magnitude straight to the
    band's zero point. Legacy remains the default.
    """

    if band_magnitudes is not None:
        magnitude = band_magnitudes.get(_normalize_band(band))
        if magnitude is not None:
            return float(magnitude)
    if derive_from_jmag:
        return jmag_to_band_mag(
            jmag,
            band,
            spectral_type,
            default_spectral_type=default_spectral_type,
        )
    return float(jmag)


def resolve_star_band_magnitudes(
    jmag: float,
    catalog_magnitudes: Mapping[str, float] | None = None,
    spectral_type: str | None = None,
    *,
    derive_colors: bool = False,
    default_spectral_type: str = "F",
) -> dict[str, float] | None:
    """Resolve the star's per-band Vega magnitudes at the scene J magnitude.

    ``catalog_magnitudes`` are the star's catalog magnitudes keyed by band
    (V, R, I, Y, J, H, K; ``Rc``, ``Ic``, and ``Ks`` alias R, I, and K) and
    must include J. They enter as colors relative to that J, so
    ``m_b = jmag + (m_b,cat - J_cat)``: they reproduce the catalog values
    when ``jmag`` equals the catalog J and follow a sweep over ``jmag``
    otherwise. ``derive_colors`` fills every band the catalog lacks from the
    spectral-class color table (``jmag_to_band_mag``). Returns None when
    neither is requested, which keeps every consumer on its legacy path.
    """

    if catalog_magnitudes is None and not derive_colors:
        return None
    jmag_value = float(jmag)
    resolved: dict[str, float] = {"J": jmag_value}
    if derive_colors:
        for band in _COLOR_BANDS:
            resolved[band] = jmag_to_band_mag(
                jmag_value,
                band,
                spectral_type,
                default_spectral_type=default_spectral_type,
            )
    if catalog_magnitudes is not None:
        catalog = normalize_band_magnitudes(catalog_magnitudes)
        if "J" not in catalog:
            raise ValueError(
                "catalog band magnitudes must include J: they enter as colors "
                "relative to the catalog J magnitude."
            )
        j_catalog = catalog["J"]
        for band, magnitude in catalog.items():
            resolved[band] = jmag_value + magnitude - j_catalog
    return resolved


def normalize_band_magnitudes(magnitudes: Mapping[str, float]) -> dict[str, float]:
    """Return ``magnitudes`` keyed by canonical band letter, validated.

    Raises:
        ValueError: on an unknown band, a duplicate after aliasing, or a
            non-finite magnitude.
    """

    out: dict[str, float] = {}
    for name, value in magnitudes.items():
        key = _normalize_band(name)
        band = _BAND_ALIASES.get(key, key)
        if band not in _ZERO_POINT_FN:
            supported = ", ".join(sorted(_ZERO_POINT_FN))
            raise ValueError(
                f"Unsupported catalog band {name!r}. Supported bands: {supported} "
                "(aliases Rc, Ic, Ks)."
            )
        if band in out:
            raise ValueError(f"Catalog band {name!r} duplicates band {band}.")
        out[band] = _require_finite_float(value, f"magnitude for band {name!r}")
    return out


def sed_photon_rate_per_m2_per_bin(
    band_magnitudes: Mapping[str, float],
    wavelength_um: NDArray[np.float64],
    bandwidth_um: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Photon rate per m2 in each bin from a broad-band stellar SED.

    The SED is built from the star's band magnitudes: each band gives a flux
    density ``F_b = ZP_b 10^(-0.4 m_b)`` at its effective wavelength
    (``BAND_EFFECTIVE_WAVELENGTH_UM``), interpolated linearly in
    ``(lambda, log F)`` between bands and held flat beyond the outermost
    ones. Use it for photon budgets over spans that cross several
    photometric bands (a wavefront sensor's 0.55 to 1.15 um light), where a
    single band's zero point would misplace the star's color.

    Args:
        band_magnitudes: Vega magnitudes keyed by canonical band letter.
        wavelength_um: Bin centers in micrometers.
        bandwidth_um: Bin widths in micrometers, same shape.

    Returns:
        Photons s^-1 m^-2 per bin.
    """

    bands = sorted(
        (band for band in band_magnitudes if band in BAND_EFFECTIVE_WAVELENGTH_UM),
        key=BAND_EFFECTIVE_WAVELENGTH_UM.__getitem__,
    )
    if not bands:
        raise ValueError("band_magnitudes holds no band with a known zero point.")
    wl = np.asarray(wavelength_um, dtype=np.float64)
    dl = np.asarray(bandwidth_um, dtype=np.float64)
    if wl.shape != dl.shape:
        raise ValueError("wavelength_um and bandwidth_um must have the same shape.")
    if not (np.all(np.isfinite(wl)) and np.all(wl > 0.0)):
        raise ValueError("wavelength_um must be finite and positive.")
    if not (np.all(np.isfinite(dl)) and np.all(dl > 0.0)):
        raise ValueError("bandwidth_um must be finite and positive.")
    node_um = np.array([BAND_EFFECTIVE_WAVELENGTH_UM[b] for b in bands])
    node_log_flux = np.array(
        [
            math.log(
                magnitude_to_flux_density(band_magnitudes[b], _ZERO_POINT_FN[b]())
            )
            for b in bands
        ]
    )
    flux_w_m2_um = np.exp(np.interp(wl, node_um, node_log_flux))
    photon_energy_j = (
        _planck_constant_j_s() * _speed_of_light_m_per_s() / (wl * 1.0e-6)
    )
    return flux_w_m2_um * dl / photon_energy_j


def estimate_r_mag_from_j(
    jmag: float,
    spectral_type: str | None = None,
    *,
    default_spectral_type: str = "F",
) -> float:
    """Estimate Cousins R magnitude from J magnitude and stellar type."""

    return jmag_to_band_mag(
        jmag,
        "R",
        spectral_type,
        default_spectral_type=default_spectral_type,
    )


# Effective wavelengths matching the zero points above (Bessell+ 1998 for
# V and R, the module's I/Y/J/H/K references otherwise). The SED
# interpolation in ``sed_photon_rate_per_m2_per_bin`` places each band here.
BAND_EFFECTIVE_WAVELENGTH_UM: dict[str, float] = {
    "V": 0.545,
    "R": 0.641,
    "I": 0.806,
    "Y": 1.0305,
    "J": 1.235,
    "H": 1.662,
    "K": 2.159,
}

_COLOR_BANDS = ("V", "R", "I", "Y", "H", "K")
_BAND_ALIASES = {"RC": "R", "IC": "I", "KS": "K"}


def _normalize_band(band: str) -> str:
    try:
        normalized_band = band.upper()
    except AttributeError as exc:
        raise ValueError("band must be a string photometric band name.") from exc
    return normalized_band


def _spectral_key(spectral_type: str | None, default_spectral_type: str) -> str:
    candidate = spectral_type or default_spectral_type
    if not candidate:
        candidate = "F"
    key = str(candidate).strip()[:1].upper()
    if key in _VJ_COLOR:
        return key
    fallback = str(default_spectral_type or "F").strip()[:1].upper()
    if fallback in _VJ_COLOR:
        return fallback
    return "F"


def _require_finite_float(value: float, name: str) -> float:
    value_float = float(value)
    if not math.isfinite(value_float):
        raise ValueError(f"{name} must be finite.")
    return value_float


def _require_positive_finite_float(value: float, name: str) -> float:
    value_float = _require_finite_float(value, name)
    if value_float <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return value_float


def _photon_energy_joule(wavelength_um: float) -> float:
    wavelength_m = wavelength_um * 1.0e-6
    return _planck_constant_j_s() * _speed_of_light_m_per_s() / wavelength_m


def _planck_constant_j_s() -> float:
    return 6.62607015e-34


def _speed_of_light_m_per_s() -> float:
    return 299_792_458.0


__all__ = [
    "BAND_EFFECTIVE_WAVELENGTH_UM",
    "h_band_zero_point_flux_density",
    "i_band_zero_point_flux_density",
    "j_band_zero_point_flux_density",
    "k_band_zero_point_flux_density",
    "y_band_zero_point_flux_density",
    "jmag_to_band_mag",
    "magnitude_to_flux_density",
    "normalize_band_magnitudes",
    "photon_rate_per_m2_per_bin",
    "r_band_zero_point_flux_density",
    "resolve_star_band_magnitudes",
    "sed_photon_rate_per_m2_per_bin",
    "stellar_band_magnitude_from_jmag",
    "v_band_zero_point_flux_density",
]
