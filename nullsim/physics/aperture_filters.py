"""Zernike tilt filter of a circular aperture for radial phase PSDs.

Noll (1976, JOSA 66, 207) writes the variance of Zernike coefficient ``a_j``
over an aperture of diameter ``d`` as ``int Phi(k) |Q_j(k)|^2 d^2k`` with

    |Q_j|^2 = (n + 1) [2 J_{n+1}(pi k d) / (pi k d)]^2 * 2 cos^2(m phi),

``k`` in cycles per meter. For one tilt axis (``n = m = 1``) the azimuthal
average of ``2 cos^2`` is one, so the radial filter is
``8 J2(x)^2 / x^2`` with ``x = pi k d``. The piston filter ``(2 J1(x)/x)^2``
in ``ao.pyramid_wfs`` is the ``n = 0`` member of the same family.

``a`` is the RMS phase of the Noll mode ``2 rho cos(theta)``, so the tilt
angle is ``alpha = 2 lambda a / (pi d)`` (``2 a / pi`` in ``lambda / d``) and
the edge-to-edge OPD is ``alpha d = 2 lambda a / pi``.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, special


def zernike_tilt_filter(x: ArrayLike) -> NDArray[np.float64]:
    """Single-axis tilt filter ``8 J2(x)^2 / x^2``, ``x = pi k d`` (0 at 0)."""

    x = np.asarray(x, dtype=np.float64)
    safe = np.where(x > 0.0, x, 1.0)
    return np.where(x > 0.0, 8.0 * special.jv(2, safe) ** 2 / safe**2, 0.0)


@lru_cache(maxsize=256)
def tilt_filter_fraction(
    diameter_m: float,
    *,
    psd_exponent: float,
    k_low_m_inv: float,
    k_high_m_inv: float,
) -> float:
    """Share of a power-law phase variance carried by one tilt axis.

    The PSD is ``k^p`` on ``[k_low, k_high]`` (cycles per meter), integrated
    with the radial measure ``k dk``, the convention of
    ``ao.pyramid_wfs._piston_filter_fraction``. Returns
    ``int k^(p+1) F(pi k d) dk / int k^(p+1) dk``.
    """

    if k_high_m_inv <= k_low_m_inv or k_low_m_inv < 0.0:
        return 0.0
    p = psd_exponent
    # Break at every zero of J2 below k_high so each quad piece is one lobe.
    n_zeros = min(int(math.pi * k_high_m_inv * diameter_m / math.pi) + 2, 20_000)
    breaks = special.jn_zeros(2, n_zeros) / (math.pi * diameter_m)
    edges = np.concatenate(
        [[k_low_m_inv], breaks[(breaks > k_low_m_inv) & (breaks < k_high_m_inv)], [k_high_m_inv]]
    )
    numerator = sum(
        integrate.quad(
            lambda k: k ** (p + 1.0) * float(zernike_tilt_filter(math.pi * k * diameter_m)),
            a, b, limit=200,
        )[0]
        for a, b in zip(edges[:-1], edges[1:])
    )
    if p + 2.0 <= 0.0 and k_low_m_inv == 0.0:
        raise ValueError(
            f"a k^{p} PSD has infinite variance on [0, k_high]; give k_low > 0."
        )
    denominator = (
        math.log(k_high_m_inv / k_low_m_inv)
        if p == -2.0
        else (k_high_m_inv ** (p + 2.0) - k_low_m_inv ** (p + 2.0)) / (p + 2.0)
    )
    return float(numerator / denominator)


def piston_filter(x: ArrayLike) -> NDArray[np.float64]:
    """Aperture-average piston filter ``(2 J1(x) / x)^2``, ``x = pi k d`` (1 at 0)."""

    x = np.asarray(x, dtype=np.float64)
    safe = np.where(x > 0.0, x, 1.0)
    return np.where(x > 0.0, (2.0 * special.j1(safe) / safe) ** 2, 1.0)


def frozen_flow_piston_psd(
    frequency_hz: ArrayLike,
    *,
    diameter_m: float,
    wind_speed_m_s: float,
    psd_exponent: float,
    k_low_m_inv: float,
    k_high_m_inv: float,
) -> NDArray[np.float64]:
    """One-sided temporal PSD (1/Hz) of a sub-aperture's piston under frozen flow.

    The phase has the isotropic 2D spatial PSD ``Phi(k) = A k^p`` on the
    annulus ``k_low <= |k| <= k_high`` (cycles per meter), normalized to unit
    variance, ``A = 1 / (2 pi int k^(p+1) dk)``: the convention of
    ``ao.pyramid_wfs._piston_filter_fraction``. The aperture average
    multiplies it by ``piston_filter(pi |k| d)``. A layer moving at ``V``
    along x maps ``k_x`` to ``f = k_x V``, so the one-sided spectrum is

        S(f) = (4 / V) int_0^inf Phi(k) F(pi k d) du,  k = sqrt((f/V)^2 + u^2),

    and ``int_0^inf S df`` is the piston fraction of a unit-variance
    term. Multiply by the term's (unfiltered) variance.
    """

    f = np.atleast_1d(np.asarray(frequency_hz, dtype=np.float64))
    if k_high_m_inv <= k_low_m_inv or k_low_m_inv < 0.0:
        return np.zeros_like(f)
    p = float(psd_exponent)
    power = p + 2.0
    if power <= 0.0 and k_low_m_inv == 0.0:
        raise ValueError(f"a k^{p} PSD has infinite variance on [0, k_high].")
    radial = (
        math.log(k_high_m_inv / k_low_m_inv)
        if power == 0.0
        else (k_high_m_inv**power - k_low_m_inv**power) / power
    )
    amplitude = 1.0 / (2.0 * math.pi * radial)
    d = float(diameter_m)
    # Exact filter through 40 lobes; beyond, its lobe average 4 / (pi x^3).
    k_exact = 40.0 / d
    u = np.unique(
        np.concatenate(
            [
                [0.0],
                np.geomspace(1.0e-12, 1.0 / (30.0 * d), 400),
                np.linspace(1.0 / (30.0 * d), k_exact, 1200),
                np.geomspace(k_exact, max(k_high_m_inv, 1.001 * k_exact), 400),
            ]
        )
    )
    kx = f[:, np.newaxis] / float(wind_speed_m_s)
    k = np.sqrt(kx**2 + u[np.newaxis, :] ** 2)
    x = math.pi * k * d
    filt = np.where(k <= k_exact, piston_filter(x), 4.0 / (math.pi * np.maximum(x, 1.0) ** 3))
    inside = (k >= k_low_m_inv) & (k <= k_high_m_inv) & (k > 0.0)
    integrand = np.where(inside, amplitude * np.where(k > 0.0, k, 1.0) ** p * filt, 0.0)
    return 4.0 / float(wind_speed_m_s) * integrate.trapezoid(integrand, u, axis=1)


def tilt_lambda_over_d(tilt_coefficient_rad: ArrayLike) -> NDArray[np.float64]:
    """Tilt angle in ``lambda / d`` from the Noll tilt coefficient (rad RMS)."""

    return 2.0 * np.asarray(tilt_coefficient_rad, dtype=np.float64) / math.pi


def tilt_edge_opd_m(
    tilt_coefficient_rad: ArrayLike, wavelength_m: ArrayLike
) -> NDArray[np.float64]:
    """Edge-to-edge OPD of the tilt across the aperture, in meters."""

    return (
        2.0
        * np.asarray(tilt_coefficient_rad, dtype=np.float64)
        * np.asarray(wavelength_m, dtype=np.float64)
        / math.pi
    )


__all__ = [
    "frozen_flow_piston_psd",
    "piston_filter",
    "tilt_edge_opd_m",
    "tilt_filter_fraction",
    "tilt_lambda_over_d",
    "zernike_tilt_filter",
]
