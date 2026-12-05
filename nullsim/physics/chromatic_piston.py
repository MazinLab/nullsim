"""Refractivity of air and the chromatic part of atmospheric piston.

A fringe tracker measures the atmospheric path at its own wavelengths and
corrects it achromatically. Dry air's refractivity ``N(lambda) = n - 1`` has
the same wavelength dependence at every density, so the piston at a science
wavelength differs from the tracked piston by the fixed fraction
``(N(lambda_b) - N_t) / N_t`` of the raw atmospheric piston. Derivation, the
wavelength pairs to use, and the water vapor estimate:
``tests/physics/notes/offset_pointing.md``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import j0, j1

from nullsim.physics.fringe_tracking import _VON_KARMAN_PSD_COEFFICIENT

_R_GAS = 8.314510  # J / (mol K), the value Ciddor (1996) uses
_M_WATER = 0.018015  # kg / mol


def _ciddor_compressibility(
    pressure_pa: float, temperature_k: float, water_mole_fraction: float
) -> float:
    """CIPM-81/91 compressibility of moist air (Ciddor 1996, Eq. 12)."""

    p, tk, xw = pressure_pa, temperature_k, water_mole_fraction
    t = tk - 273.15
    return (
        1.0
        - (p / tk)
        * (
            1.58123e-6 - 2.9331e-8 * t + 1.1043e-10 * t * t
            + (5.707e-6 - 2.051e-8 * t) * xw
            + (1.9898e-4 - 2.376e-6 * t) * xw * xw
        )
        + (p / tk) ** 2 * (1.83e-11 - 0.765e-8 * xw * xw)
    )


def ciddor_refractivity(
    wavelength_m: ArrayLike,
    *,
    pressure_pa: float = 101325.0,
    temperature_k: float = 288.15,
    water_vapor_pressure_pa: float = 0.0,
    co2_ppm: float = 450.0,
) -> NDArray[np.float64]:
    """Phase refractivity ``n - 1`` of moist air, Ciddor (1996, Appl. Opt. 35, 1566).

    The dry-air dispersion is Peck & Reeder (1972) rescaled to 450 ppm CO2,
    the water term Ciddor's Eq. 3, each weighted by its density relative to
    its reference state through the CIPM-81/91 equation of state. Valid
    0.3 to 1.7 um (vacuum wavelengths), -40 to 100 C, 80 to 120 kPa; it
    extrapolates smoothly to the 70 kPa of a 3 km site. The water vapor
    partial pressure is an input (``x_w = p_w / p``), so relative humidity
    and the enhancement factor are the caller's.
    """

    sigma2 = (1.0e-6 / np.asarray(wavelength_m, dtype=np.float64)) ** 2  # um^-2
    dry_std = 1.0e-8 * (5792105.0 / (238.0185 - sigma2) + 167917.0 / (57.362 - sigma2))
    dry_std = dry_std * (1.0 + 0.534e-6 * (co2_ppm - 450.0))
    water_std = 1.022e-8 * (
        295.235 + 2.6422 * sigma2 - 0.032380 * sigma2**2 + 0.004028 * sigma2**3
    )
    m_air = 1.0e-3 * (28.9635 + 12.011e-6 * (co2_ppm - 400.0))
    rho_dry_std = 101325.0 * m_air / (_ciddor_compressibility(101325.0, 288.15, 0.0) * _R_GAS * 288.15)
    rho_water_std = 1333.0 * _M_WATER / (
        _ciddor_compressibility(1333.0, 293.15, 1.0) * _R_GAS * 293.15
    )
    xw = water_vapor_pressure_pa / pressure_pa
    z = _ciddor_compressibility(pressure_pa, temperature_k, xw)
    rho_dry = pressure_pa * m_air * (1.0 - xw) / (z * _R_GAS * temperature_k)
    rho_water = pressure_pa * _M_WATER * xw / (z * _R_GAS * temperature_k)
    return rho_dry / rho_dry_std * dry_std + rho_water / rho_water_std * water_std


def dry_air_chromatic_fraction(
    science_wavelength_m: ArrayLike,
    tracking_wavelength_m: ArrayLike,
    tracking_weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """``(N(lambda_b) - N_t) / N_t`` for dry air, independent of pressure and temperature.

    ``N_t`` is the refractivity the tracker's estimate refers to: with several
    tracking wavelengths, their refractivities averaged with
    ``tracking_weights`` (Fisher information per bin, photons over
    ``lambda^2`` for phase sensing). Multiply by the raw atmospheric piston,
    in path at the tracking wavelengths, to get the science band's remainder
    after an achromatic correction.
    """

    track = np.atleast_1d(ciddor_refractivity(tracking_wavelength_m))
    weights = np.ones_like(track) if tracking_weights is None else np.asarray(
        tracking_weights, dtype=np.float64
    )
    n_t = float(np.sum(weights * track) / np.sum(weights))
    return (ciddor_refractivity(science_wavelength_m) - n_t) / n_t


def water_vapor_chromatic_fraction(
    science_wavelength_m: ArrayLike,
    tracking_wavelength_m: ArrayLike,
    tracking_weights: ArrayLike | None = None,
    *,
    pressure_pa: float = 71000.0,
    temperature_k: float = 280.0,
    water_vapor_pressure_pa: float = 300.0,
) -> NDArray[np.float64]:
    """:func:`dry_air_chromatic_fraction` for humidity fluctuations.

    Humidity changes at fixed pressure and temperature displace dry air, so
    the refractivity per unit water vapor is the derivative of
    :func:`ciddor_refractivity` in ``water_vapor_pressure_pa``, whose spectral
    shape differs from dry air's. Defaults are a 3 km site at night; the
    fraction depends on them only weakly.
    """

    def slope(wl: ArrayLike) -> NDArray[np.float64]:
        kw = dict(pressure_pa=pressure_pa, temperature_k=temperature_k)
        return ciddor_refractivity(
            wl, water_vapor_pressure_pa=water_vapor_pressure_pa + 1.0, **kw
        ) - ciddor_refractivity(wl, water_vapor_pressure_pa=water_vapor_pressure_pa, **kw)

    track = np.atleast_1d(slope(tracking_wavelength_m))
    weights = np.ones_like(track) if tracking_weights is None else np.asarray(
        tracking_weights, dtype=np.float64
    )
    n_t = float(np.sum(weights * track) / np.sum(weights))
    return (slope(science_wavelength_m) - n_t) / n_t


def chromatic_piston_fractions(
    science_wavelength_m: ArrayLike,
    design_wavelength_m: float,
    tracking_wavelength_m: ArrayLike,
    tracking_weights: ArrayLike | None = None,
    *,
    water_fraction: float,
    feed_forward: bool,
    feed_forward_error: float = 0.0,
) -> tuple[float, NDArray[np.float64], float]:
    """Chromatic piston left on a science chip, as fractions of the raw piston.

    After an achromatic correction referred to the tracking wavelengths, bin
    ``lambda`` keeps ``f(lambda) X`` of the raw atmospheric piston ``X``, with
    ``f = (1 - f_w) D_dry + f_w D_water`` (``f_w`` the humidity share of the
    refractivity fluctuation). Feed-forward applies one scalar trim at the
    design bin, ``D_dry(lambda_d) X_hat``, with ``X_hat = X (1 + e)`` the raw
    piston reconstructed from the deformable mirror commands and residuals,
    ``e`` its fractional calibration error of RMS ``feed_forward_error``.

    Returns ``(a, g, b)``: ``a`` the RMS fraction at the design bin (the part
    the chip's own tracker follows), ``g(lambda) = f(lambda) - f(lambda_d)``
    the dispersion slope no scalar trim removes, and ``b = epsilon
    D_dry(lambda_d)`` the feed-forward error's share of ``a``, combined in
    quadrature because the sign of ``e`` is unknown. Without feed-forward
    ``a = f(lambda_d)`` and ``b = 0``.
    """

    centers = np.atleast_1d(np.asarray(tracking_wavelength_m, dtype=np.float64))
    wl = np.atleast_1d(np.asarray(science_wavelength_m, dtype=np.float64))
    f_w = float(water_fraction)

    def remainder(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (1.0 - f_w) * dry_air_chromatic_fraction(
            x, centers, tracking_weights
        ) + f_w * water_vapor_chromatic_fraction(x, centers, tracking_weights)

    design = np.array([float(design_wavelength_m)])
    f_design = float(remainder(design)[0])
    slope = remainder(wl) - f_design
    if not feed_forward:
        return abs(f_design), slope, 0.0
    dry = float(dry_air_chromatic_fraction(design, centers, tracking_weights)[0])
    b = float(feed_forward_error) * abs(dry)
    return math.hypot(f_design - dry, b), slope, b


def differential_piston_psd_m2_per_hz(
    frequency_hz: ArrayLike,
    *,
    r0_500nm_m: float,
    outer_scale_m: float,
    wind_speed_m_s: float,
    aperture_diameter_m: float,
    baseline_m: float = math.inf,
) -> NDArray[np.float64]:
    """One-sided temporal PSD of the raw differential piston of two apertures.

    The aperture-filtered von Karman spectrum of Conan, Rousset & Madec (1995,
    JOSA A 12, 1559), as in
    ``physics.fringe_tracking.von_karman_differential_piston_rms_m``:

        Phi(k) = 0.023 r0^(-5/3) (k^2 + L0^(-2))^(-11/6) [2 J1(pi d k) / (pi d k)]^2
                 * 2 [1 - J0(2 pi k B)],

    ``k`` in cycles per meter, carried past both apertures by one frozen
    layer at speed ``v``, ``S(f) = (4 / v) int_0^inf Phi(sqrt((f/v)^2 + u^2)) du``.
    The ``1 - J0`` factor averages the wind direction over the baseline
    direction. ``baseline_m = inf`` gives twice the single-aperture piston.
    Converted to path at 500 nm (``lambda / 2 pi``); the path is achromatic
    apart from air's dispersion. ``int_0^inf S df`` is the square of
    ``von_karman_differential_piston_rms_m``.
    """

    f = np.atleast_1d(np.asarray(frequency_hz, dtype=np.float64))
    d, b, v = float(aperture_diameter_m), float(baseline_m), float(wind_speed_m_s)
    if d <= 0.0 or v <= 0.0:
        raise ValueError("aperture_diameter_m and wind_speed_m_s must be positive.")
    scale = d if not math.isfinite(b) else max(b, d)
    k_max = 40.0 / d  # the filtered spectrum falls as k^(-20/3) beyond
    u = np.unique(np.concatenate([
        np.geomspace(1.0e-4 / outer_scale_m, 1.0 / scale, 200),
        np.arange(1.0 / scale, k_max, 1.0 / (40.0 * scale)),
    ]))
    u = np.concatenate([[0.0], u])
    k = np.hypot(f[:, np.newaxis] / v, u[np.newaxis, :])
    x = np.pi * d * np.maximum(k, 1.0e-300)
    phi = (k * k + outer_scale_m**-2) ** (-11.0 / 6.0) * (2.0 * j1(x) / x) ** 2
    phi = phi * (2.0 if not math.isfinite(b) else 2.0 * (1.0 - j0(2.0 * np.pi * k * b)))
    psd_rad2 = (4.0 / v) * _VON_KARMAN_PSD_COEFFICIENT * r0_500nm_m ** (-5.0 / 3.0) * np.trapezoid(
        phi, u, axis=1
    )
    return psd_rad2 * (500.0e-9 / (2.0 * np.pi)) ** 2


def mean_referenced_piston_psd_m2_per_hz(
    frequency_hz: ArrayLike,
    positions_m: ArrayLike,
    **kwargs: float,
) -> NDArray[np.float64]:
    """PSD of one sub-aperture's piston relative to the mean of all, averaged over them.

    ``sum_k |p_k - mean(p)|^2 = (1 / 2N) sum_ij |p_i - p_j|^2``, so the
    average over ``k`` of the PSD of ``p_k - mean(p)`` is
    ``(1 / 2N^2) sum_ij S_ij(f)`` with ``S_ij`` the pair PSD of
    :func:`differential_piston_psd_m2_per_hz` at baseline ``|r_i - r_j|``.
    The common piston, invisible to a nuller, drops out. ``kwargs`` go to
    that function (all but ``baseline_m``).
    """

    pos = np.asarray(positions_m, dtype=np.float64)
    n = pos.shape[0]
    baselines = np.linalg.norm(pos[:, np.newaxis] - pos[np.newaxis], axis=-1)
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            total = total + differential_piston_psd_m2_per_hz(
                frequency_hz, baseline_m=float(baselines[i, j]), **kwargs
            )
    return 2.0 * total / (2.0 * n * n)


__all__ = [
    "chromatic_piston_fractions",
    "ciddor_refractivity",
    "differential_piston_psd_m2_per_hz",
    "dry_air_chromatic_fraction",
    "mean_referenced_piston_psd_m2_per_hz",
    "water_vapor_chromatic_fraction",
]
