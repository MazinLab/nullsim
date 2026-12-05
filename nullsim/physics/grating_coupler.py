"""Surface grating coupler fed by a free-space lenslet: passband and alignment terms.

The coupler is modeled as the 1D overlap, along the grating's dispersion axis
``x`` (the guided propagation direction), of the incident Gaussian beam with a
Gaussian grating mode of the same field radius ``w`` (an apodized grating).
With the beam's tangential wavenumber ``k_x = 2 pi sin(theta) / lambda`` and the
grating's ``k_g = 2 pi (n_eff(lambda) / lambda - 1 / pitch)``, the mismatch

    dk(lambda) = k_x - k_g = 2 pi (n_g - sin theta) (lambda - lambda_c) / (lambda lambda_c)

(exact when ``n_eff`` is linear in wavelength, i.e. constant group index
``n_g``) enters every term through one dimensionless number ``u = dk w / 2``:

    u(lambda) = (lambda_c / lambda) [(lambda - lambda_c) / L + tau],
    L = lambda_c^2 / (pi w (n_g - sin theta)),

where ``tau`` is the beam tilt in the dispersion plane in units of the beam
divergence ``lambda_c / (pi w cos theta)``. A decenter ``x0`` of the spot
along the grating enters as ``xi = x0 / w``. The coupled field relative to a
perfect lossless coupler is

    f = sqrt(eta_peak) exp(-(u^2 + xi^2) / 2 + i u xi),

so the power passband is ``eta_peak exp(-u^2)`` (Xiao et al. 2012, Opt. Lett.
37, 530, Eq. 5 form) and the 1 dB full width is ``2 sqrt(0.1 ln 10) L`` to
first order in ``L / lambda_c``.
Because only ``L`` sets the chromatic terms, a measured 1 dB bandwidth can
replace ``(w, n_g, theta)``. Derivation and checks:
``tests/physics/notes/grating_coupler.md``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from nullsim.physics.ruilier_cassaing import OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO

ONE_DB_MISMATCH = math.sqrt(0.1 * math.log(10.0))
"""``|u|`` at the 1 dB point of the power passband ``exp(-u^2)``: 0.4799."""


def passband_length_um(
    center_wavelength_um: float,
    mode_field_radius_um: float,
    group_index: float,
    incidence_angle_rad: float,
) -> float:
    """Passband length ``L = lambda_c^2 / (pi w (n_g - sin theta))`` in um.

    ``mode_field_radius_um`` is the 1/e field radius of the grating mode along
    the grating surface, ``group_index`` the group index of the grating
    region, and ``incidence_angle_rad`` the angle in air from the normal.
    """

    slowness = group_index - math.sin(incidence_angle_rad)
    if mode_field_radius_um <= 0.0 or slowness <= 0.0:
        raise ValueError("need mode_field_radius_um > 0 and group_index > sin(theta).")
    return center_wavelength_um**2 / (math.pi * mode_field_radius_um * slowness)


def one_db_bandwidth_um(passband_length: float, center_wavelength_um: float) -> float:
    """Full 1 dB width of the power passband ``exp(-u^2)``.

    The edges sit at ``lambda = lambda_c / (1 -+ a)``, ``a = 0.4799 L /
    lambda_c``, so the width is ``2 a lambda_c / (1 - a^2)``, which is
    ``0.9597 L`` to first order.
    """

    a = ONE_DB_MISMATCH * passband_length / center_wavelength_um
    if a >= 1.0:
        raise ValueError(
            "passband too wide for this model: u never reaches the red 1 dB "
            f"point (L = {passband_length} um >= lambda_c / {ONE_DB_MISMATCH:.4f})."
        )
    return 2.0 * a * center_wavelength_um / (1.0 - a * a)


def passband_length_from_bandwidth_um(
    one_db_bandwidth: float, center_wavelength_um: float
) -> float:
    """Passband length ``L`` whose full 1 dB width is ``one_db_bandwidth``.

    Inverts :func:`one_db_bandwidth_um`: ``a`` is the positive root of
    ``B a^2 + 2 lambda_c a - B = 0``.
    """

    b, c = one_db_bandwidth, center_wavelength_um
    a = b / (c + math.sqrt(c * c + b * b))
    return a * c / ONE_DB_MISMATCH


def passband_shift_per_tilt_um_per_rad(
    center_wavelength_um: float,
    group_index: float,
    incidence_angle_rad: float,
) -> float:
    """Magnitude of the passband center shift per radian of beam tilt.

    ``|d lambda_c / d theta| = lambda_c cos theta / (n_g - sin theta)``, toward
    the blue for a larger incidence angle. Per unit of beam divergence the
    shift is ``L`` itself.
    """

    return (
        center_wavelength_um
        * math.cos(incidence_angle_rad)
        / (group_index - math.sin(incidence_angle_rad))
    )


def mismatch(
    wavelength_um: ArrayLike,
    center_wavelength_um: ArrayLike,
    passband_length: float,
    tilt: ArrayLike = 0.0,
) -> NDArray[np.float64]:
    """Dimensionless phase mismatch ``u = dk w / 2``, broadcast over inputs.

    ``tilt`` is the beam tilt in units of the beam divergence at
    ``center_wavelength_um``. A fixed angle is a fixed ``dk`` contribution
    ``(2 pi / lambda) cos theta d theta``, so it scales as
    ``lambda_c / lambda``. A positive tilt (larger incidence angle) moves the
    passband to the blue by ``L tilt``. Group index dispersion (curvature of
    ``n_eff``) is neglected.
    """

    wl = np.asarray(wavelength_um, dtype=np.float64)
    center = np.asarray(center_wavelength_um, dtype=np.float64)
    return (center / wl) * ((wl - center) / passband_length + np.asarray(tilt, dtype=np.float64))


def coupler_field_factor(
    wavelength_um: ArrayLike,
    *,
    center_wavelength_um: ArrayLike,
    passband_length: float,
    peak_efficiency: float = 1.0,
    tilt: ArrayLike = 0.0,
    decenter: ArrayLike = 0.0,
) -> NDArray[np.complex128]:
    """Complex coupled-field factor ``sqrt(eta_peak) exp(-(u^2 + xi^2)/2 + i u xi)``.

    ``decenter`` is ``xi = x0 / w``, the spot offset along the grating in units
    of the mode field radius. The phase ``u xi`` vanishes at the matched
    wavelength and grows linearly away from it; the amplitude terms are second
    order in tilt and decenter at the matched wavelength.
    """

    u = mismatch(wavelength_um, center_wavelength_um, passband_length, tilt)
    xi = np.asarray(decenter, dtype=np.float64)
    return math.sqrt(peak_efficiency) * np.exp(-(u * u + xi * xi) / 2.0 + 1j * u * xi)


def band_averaged_passband(
    band_min_um: float,
    band_max_um: float,
    center_wavelength_um: float,
    passband_length: float,
) -> float:
    """Mean of ``exp(-u^2)`` over a flat band, by 64-node Gauss-Legendre."""

    x, w = np.polynomial.legendre.leggauss(64)
    wl = band_min_um + 0.5 * (band_max_um - band_min_um) * (x + 1.0)
    u = mismatch(wl, center_wavelength_um, passband_length)
    return float(0.5 * np.sum(w * np.exp(-u * u)))


def sky_tilt_to_decenter(sky_tilt_lambda_over_d: ArrayLike) -> NDArray[np.float64]:
    """Spot decenter ``x0 / w`` from a sub-aperture sky tilt in ``lambda_c / d_sub``.

    The lenslet maps a tilt ``alpha`` to a spot shift ``f alpha``. The mode
    is matched at the Ruilier-Cassaing optimum, pupil radius ``R = rho W`` with
    ``W`` the pupil-plane mode radius, so ``x0 / w = pi alpha W / lambda_c =
    (pi / (2 rho)) alpha d_sub / lambda_c``. ``x0 / w`` is achromatic.
    """

    rho = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
    return np.asarray(sky_tilt_lambda_over_d, dtype=np.float64) * (math.pi / (2.0 * rho))


def pupil_shear_to_tilt(shear_fraction_of_d_sub: ArrayLike) -> NDArray[np.float64]:
    """Beam tilt at the grating, in divergence units, from a pupil shear.

    A shear ``s`` of the beam on the lenslet tilts the focused beam by
    ``s / f``. The divergence maps back to the pupil-plane mode radius
    ``W = R / rho``, so ``tau = s / W = 2 rho s / d_sub``.
    """

    rho = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
    return np.asarray(shear_fraction_of_d_sub, dtype=np.float64) * (2.0 * rho)


def decenter_log_derivative(
    u: ArrayLike,
    decenter: ArrayLike,
) -> NDArray[np.complex128]:
    """``d ln f / d xi = -xi + i u``: field response to a unit decenter."""

    return -np.asarray(decenter, dtype=np.float64) + 1j * np.asarray(u, dtype=np.float64)


def tilt_log_derivative(
    wavelength_um: ArrayLike,
    center_wavelength_um: ArrayLike,
    u: ArrayLike,
    decenter: ArrayLike,
) -> NDArray[np.complex128]:
    """``d ln f / d tau = (lambda_c / lambda)(-u + i xi)``: response to a unit tilt."""

    scale = np.asarray(center_wavelength_um, dtype=np.float64) / np.asarray(
        wavelength_um, dtype=np.float64
    )
    return scale * (
        -np.asarray(u, dtype=np.float64) + 1j * np.asarray(decenter, dtype=np.float64)
    )


def diffuse_acceptance_ratio(u: ArrayLike, iris_fraction: float = 1.0) -> NDArray[np.float64]:
    """Diffuse-light acceptance at mismatch ``u`` relative to ``u = 0``.

    Off the matched wavelength the grating still radiates ``eta_peak`` into a
    Gaussian, tilted by ``u`` beam divergences; its pupil image is shifted by
    ``u W``. Diffuse light fills every angle, so only the part of that shifted
    Gaussian outside the stop is lost (antenna theorem; see
    ``DIFFUSE_SINGLE_MODE_ACCEPTANCE``). The stopped fraction of an intensity
    ``exp(-2|r - s|^2 / W^2)`` inside radius ``x R`` (``x`` the
    ``iris_fraction``, 1 for the sub-aperture's own stop) is a noncentral
    chi-square CDF; the reference is the same stop at ``u = 0``. Decenter
    tilts the pupil image without moving it and does not enter.
    """

    rho = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
    u_arr = np.asarray(u, dtype=np.float64)
    stop = rho * float(iris_fraction)
    inside = stats.ncx2.cdf(4.0 * stop * stop, 2, 4.0 * u_arr * u_arr)
    return np.asarray(inside / (1.0 - math.exp(-2.0 * stop**2)), dtype=np.float64)


__all__ = [
    "ONE_DB_MISMATCH",
    "band_averaged_passband",
    "coupler_field_factor",
    "decenter_log_derivative",
    "diffuse_acceptance_ratio",
    "mismatch",
    "one_db_bandwidth_um",
    "passband_length_from_bandwidth_um",
    "passband_length_um",
    "passband_shift_per_tilt_um_per_rad",
    "pupil_shear_to_tilt",
    "sky_tilt_to_decenter",
    "tilt_log_derivative",
]
