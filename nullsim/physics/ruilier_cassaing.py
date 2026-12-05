"""Ruilier-Cassaing single-mode fiber coupling primitives.

This module implements the pure math port called out in SPEC §15.2:
physics primitives stay independent of pipeline state, stages, config, and
transport losses. The coupling model follows the Gaussian-mode overlap used
by Ruilier (1999, SPIE 3350) and Ruilier & Cassaing (2001), with the same
Strehl scaling convention used by Coudé du Foresto et al. (2000).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import iv, j0, j1


OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO = 1.120906422778534
"""Unobstructed optimum for aperture radius divided by Gaussian mode radius."""

UNOBSTRUCTED_GEOMETRIC_COUPLING_LIMIT = 0.8145287551781475
"""Maximum circular-aperture coupling into a matched Gaussian mode."""


FRESNEL_REFLECTION_LOSS = 0.035
"""Optical Fresnel-reflection loss per uncoated fiber tip (KILO convention).

KILO ``kilo/injection.py:25`` applies ``FRESNEL_LOSS = 0.035`` as the
uncoated SMF-input-tip reflection budget; nullsim's ``coupling_efficiency``
applies it when ``apply_fresnel_loss=True``. Anti-reflection-coated tips
land closer to 0.5-1%; the 3.5% value is the conservative paper-baseline.
"""


DIFFUSE_SINGLE_MODE_ACCEPTANCE = 1.0 - math.exp(
    -2.0 * OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO**2
)
"""Diffuse-light acceptance of a single-mode input behind a circular aperture.

By the antenna theorem (Siegman 1966, Proc. IEEE 54, 1350) a single guided
mode accepts the etendue A.Omega = lambda^2 of a uniform incoherent source of
total-intensity surface brightness B, over both polarizations. A circular
aperture of radius R in front of the input passes only the fraction
``1 - exp(-2 rho^2)`` of the back-propagated Gaussian mode of field radius w,
with ``rho = R / w``. At the Ruilier-Cassaing optimum rho = 1.1209 this is
0.919, so the input collects ``B lambda^2 * 0.919`` per spectral bin. The
point-source coupling eta = 0.8145 does not apply to diffuse light.
Reciprocity ties the two: ``A eta(0) int a(theta)^2 dOmega = eta_d lambda^2``
with ``a`` from :func:`angular_coupling_amplitude`.
"""

_OFF_AXIS_MIN_NODES = 96
"""Gauss-Legendre nodes for ``theta D / lambda`` up to 48. Resolving
``J0(pi s u)`` on ``[0, 1]`` takes about ``s`` nodes plus a margin, so larger
``s`` raises the count (see ``_off_axis_node_count``)."""

_OFF_AXIS_WORK = 8192 * _OFF_AXIS_MIN_NODES
"""Bound on the (separations, nodes) work array per block."""


def coupling_efficiency(
    strehl: float | ArrayLike,
    central_obscuration_ratio: float | ArrayLike = 0.0,
    *,
    apply_fresnel_loss: bool = False,
) -> float | NDArray[np.float64]:
    """Return on-axis single-mode fiber coupling efficiency.

    Parameters:
        strehl: Strehl ratio after AO/wavefront residuals. Values must be
            finite and within the closed interval [0, 1]. Array inputs are
            preserved and converted to float64.
        central_obscuration_ratio: Linear central-obscuration ratio epsilon.
            Values must be finite and in the half-open interval [0, 1).
        apply_fresnel_loss: When True, multiply by
            ``(1 - FRESNEL_REFLECTION_LOSS)`` to apply the uncoated-tip
            Fresnel reflection loss. Default False preserves the
            geometric-overlap-only convention. KILO ``injection.py:72``
            applies this loss to every coupled field; set this flag to
            True when that physical loss should be included.

    Returns:
        Coupling efficiency
        ``strehl * geometric_coupling_limit [* (1 - FRESNEL_REFLECTION_LOSS)]``.
        Scalar inputs return a Python float; array inputs return a float64
        ndarray with the broadcast shape of the inputs.

    Raises:
        ValueError: If Strehl or central obscuration values are non-finite or
            outside their valid intervals.
    """
    strehl_array = _as_float64_array(strehl, "strehl")
    _validate_closed_unit_interval(strehl_array, "strehl")

    geometric_limit = geometric_coupling_limit(central_obscuration_ratio)
    coupling = strehl_array * geometric_limit
    if apply_fresnel_loss:
        coupling = coupling * (1.0 - FRESNEL_REFLECTION_LOSS)
    return _as_scalar_if_zero_dim(np.asarray(coupling, dtype=np.float64))


def geometric_coupling_limit(
    central_obscuration_ratio: float | ArrayLike = 0.0,
    *,
    pupil_radius_to_mode_field_radius_ratio: float = (
        OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
    ),
) -> float | NDArray[np.float64]:
    """Return the geometric Gaussian-mode coupling limit.

    The overlap integral assumes a uniformly illuminated circular or annular
    aperture and a Gaussian fiber mode written in pupil-plane coordinates:

    `eta = 2 * (exp(-(rho epsilon)^2) - exp(-rho^2))^2
    / (rho^2 * (1 - epsilon^2))`

    where `rho` is the aperture-radius / Gaussian-mode-radius ratio and
    `epsilon` is the linear central-obscuration ratio.

    Parameters:
        central_obscuration_ratio: Linear central-obscuration ratio epsilon.
            Values must be finite and in the half-open interval [0, 1).
        pupil_radius_to_mode_field_radius_ratio: Dimensionless aperture-radius
            / mode-field-radius ratio in the pupil-plane overlap expression.
            The default is the unobstructed Ruilier optimum.

    Returns:
        Geometric coupling limit. Scalar inputs return a Python float; array
        inputs return a float64 ndarray preserving the obscuration shape.

    Raises:
        ValueError: If the central obscuration or mode-radius ratio is invalid.
    """
    obscuration = _as_float64_array(
        central_obscuration_ratio,
        "central_obscuration_ratio",
    )
    _validate_half_open_unit_interval(obscuration, "central_obscuration_ratio")
    rho = _validate_positive_scalar(
        pupil_radius_to_mode_field_radius_ratio,
        "pupil_radius_to_mode_field_radius_ratio",
    )

    outer_overlap = np.exp(-(rho**2))
    inner_overlap = np.exp(-((rho * obscuration) ** 2))
    numerator = 2.0 * (inner_overlap - outer_overlap) ** 2
    denominator = (rho**2) * (1.0 - obscuration**2)
    coupling_limit = numerator / denominator
    return _as_scalar_if_zero_dim(np.asarray(coupling_limit, dtype=np.float64))


def angular_coupling_amplitude(
    separation_rad: float | ArrayLike,
    sub_diameter_m: float | ArrayLike,
    wavelength_m: float | ArrayLike,
    central_obscuration_ratio: float = 0.0,
) -> float | NDArray[np.float64]:
    """Off-axis SMF coupling field amplitude relative to on-axis (signed).

    The coupled field is the overlap of a tilted plane wave on the clear
    (annular) sub-aperture with the fiber mode written in the pupil plane,
    the same Gaussian ``exp(-(rho r / R)^2)`` used for on-axis coupling.
    Azimuthal integration of the tilt phase gives J0, so with ``u = r / R``
    and ``s = theta D_sub / lambda``

        a(s) = int_eps^1 u exp(-rho^2 u^2) J0(pi s u) du
               / int_eps^1 u exp(-rho^2 u^2) du

    (the pupil-plane overlap of Ruilier & Cassaing 2001, JOSA A 18, 143,
    evaluated for a tilted input field; Shaklan & Roddier 1988, Appl. Opt.
    27, 2334). ``rho`` is ``OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO``.
    The amplitude changes sign past its first zero at ``s = 1.4948``
    (unobstructed); the sign matters when modes of different diameter
    combine coherently.

    Args:
        separation_rad: Angular offset from on-axis in radians.
        sub_diameter_m: Sub-aperture diameter in meters.
        wavelength_m: Wavelength in meters.
        central_obscuration_ratio: Linear obstruction ratio of the receiving
            sub-aperture, in [0, 1). Packed sub-apertures are clear: 0.

    Returns:
        Amplitude ratio in ``[-1, 1]``, shaped by numpy broadcasting of the
        first three inputs.
    """

    s = np.abs(
        np.asarray(separation_rad, dtype=np.float64)
        * np.asarray(sub_diameter_m, dtype=np.float64)
        / np.asarray(wavelength_m, dtype=np.float64)
    )
    flat = s.ravel()
    n_nodes = _off_axis_node_count(float(flat.max(initial=0.0)))
    nodes, weights = _off_axis_quadrature(float(central_obscuration_ratio), n_nodes)
    chunk = max(1, _OFF_AXIS_WORK // n_nodes)
    out = np.empty_like(flat)
    for start in range(0, flat.size, chunk):
        block = flat[start : start + chunk]
        out[start : start + block.size] = j0(np.pi * np.outer(block, nodes)) @ weights
    return _as_scalar_if_zero_dim(out.reshape(s.shape))


def angular_coupling_factor(
    separation_rad: float | ArrayLike,
    sub_diameter_m: float | ArrayLike,
    wavelength_m: float | ArrayLike,
    central_obscuration_ratio: float = 0.0,
) -> float | NDArray[np.float64]:
    """Off-axis SMF coupling power relative to on-axis, ``eta(theta)/eta(0)``.

    The square of :func:`angular_coupling_amplitude`, the exact overlap of a
    tilted plane wave with the fiber mode. At ``D_sub = 3.14 m`` and
    ``lambda = 1.25 um`` it is 0.971, 0.766, 0.323, 0.0205, and 0.0030 at
    10, 30, 60, 100, and 150 mas. This replaces KILO's Gaussian envelope
    ``exp(-(pi w theta / lambda)^2)``, which overstates coupling beyond about
    0.5 lambda/D_sub (see ``tests/physics/notes/ruilier_cassaing.md``).

    Returns:
        Power factor in ``[0, 1]``, shaped by numpy broadcasting.
    """

    amplitude = np.asarray(
        angular_coupling_amplitude(
            separation_rad, sub_diameter_m, wavelength_m, central_obscuration_ratio
        ),
        dtype=np.float64,
    )
    return _as_scalar_if_zero_dim(amplitude * amplitude)


def pupil_mode_overlap(
    offset_lambda_over_d: ArrayLike,
    *,
    iris_fraction: ArrayLike = 1.0,
    pupil_to_mode_ratio: ArrayLike = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO,
    grating_mismatch: ArrayLike = 0.0,
) -> NDArray[np.complex128]:
    """Coupled field of a tilted plane wave into a Gaussian mode behind an iris.

    The source sits at sky offset ``s`` (a 2D vector, ``(..., 2)``, in
    ``lambda / d`` of the full sub-aperture, x along the grating's dispersion
    axis). The mode written in the pupil plane is ``exp(-rho^2 |v - w x|^2)``
    with ``v = r / R``, ``rho = pupil_to_mode_ratio``, and ``w = u / rho`` the
    pupil image's walk-off at grating mismatch ``u``
    (``physics.grating_coupler.mismatch``). An iris of radius ``x R``
    truncates the pupil. Azimuthal integration gives ``2 pi I0(Z)`` with
    ``Z^2 = (2 rho u v + i pi v s_x)^2 - (pi v s_y)^2``, so

        c = (sqrt(2) rho / pi) int_0^x v exp(-rho^2 v^2 - u^2) 2 pi I0(Z) dv.

    ``|c|^2`` is the coupled power over the power incident on the full
    sub-aperture: 0.8145 at ``s = 0``, ``x = 1``, ``u = 0``, and
    ``geometric_coupling_limit(pupil_radius_to_mode_field_radius_ratio=rho)``
    for any ``rho``. With ``u = 0`` it is real and equals
    ``sqrt(0.8145) * angular_coupling_amplitude`` at ``x = 1``. With ``u != 0``
    it carries the grating passband, so divide by its ``s = 0`` value to get
    the angular factor alone. Derivation: ``tests/physics/notes/offset_pointing.md``.
    """

    return _pupil_mode_overlap_terms(
        offset_lambda_over_d, iris_fraction, pupil_to_mode_ratio, grating_mismatch, order=0
    )[0]


def pupil_mode_overlap_derivatives(
    offset_lambda_over_d: ArrayLike,
    *,
    iris_fraction: ArrayLike = 1.0,
    pupil_to_mode_ratio: ArrayLike = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO,
    grating_mismatch: ArrayLike = 0.0,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    """:func:`pupil_mode_overlap` with its gradient and Hessian in ``s``.

    Each derivative in ``s`` brings down ``i pi v`` and a cosine or sine of the
    azimuth, which the azimuthal integral turns into ``I1(Z) / Z`` and
    ``I2(Z) / Z^2``. Returns ``(c, grad, hess)`` of shapes ``S``, ``S + (2,)``,
    and ``S + (2, 2)``, with ``S`` the broadcast shape of the inputs (the
    offset's last axis dropped).
    """

    return _pupil_mode_overlap_terms(
        offset_lambda_over_d, iris_fraction, pupil_to_mode_ratio, grating_mismatch, order=2
    )


def _pupil_mode_overlap_terms(
    offset_lambda_over_d: ArrayLike,
    iris_fraction: ArrayLike,
    pupil_to_mode_ratio: ArrayLike,
    grating_mismatch: ArrayLike,
    *,
    order: int,
) -> tuple[NDArray[np.complex128], ...]:
    offset = np.asarray(offset_lambda_over_d, dtype=np.float64)
    if offset.shape[-1:] != (2,):
        raise ValueError(f"offset_lambda_over_d must have shape (..., 2); got {offset.shape}.")
    iris = np.asarray(iris_fraction, dtype=np.float64)
    if np.any((iris <= 0.0) | (iris > 1.0)):
        raise ValueError("iris_fraction must be in (0, 1].")
    shape = np.broadcast_shapes(
        offset.shape[:-1], iris.shape, np.shape(pupil_to_mode_ratio), np.shape(grating_mismatch)
    )
    sx, sy, x, rho, u = (
        np.broadcast_to(np.asarray(a, dtype=np.float64), shape).ravel()
        for a in (offset[..., 0], offset[..., 1], iris, pupil_to_mode_ratio, grating_mismatch)
    )
    s_max = float(np.max(np.hypot(sx, sy) * x, initial=0.0))
    n_nodes = _off_axis_node_count(s_max + 4.0 * float(np.max(np.abs(rho * u), initial=0.0)))
    t, wt = np.polynomial.legendre.leggauss(n_nodes)
    t, wt = 0.5 * (t + 1.0), 0.5 * wt

    value = np.empty(sx.size, dtype=np.complex128)
    grad = np.empty((sx.size, 2), dtype=np.complex128)
    hess = np.empty((sx.size, 2, 2), dtype=np.complex128)
    chunk = max(1, _OFF_AXIS_WORK // n_nodes)
    for start in range(0, sx.size, chunk):
        sl = slice(start, start + chunk)
        v = x[sl, None] * t  # (c, n)
        # (sqrt(2) rho / pi) 2 pi * radial measure v dv, dv = x dt
        weight = (
            2.0 * math.sqrt(2.0) * rho[sl, None] * x[sl, None] * wt * v
            * np.exp(-((rho[sl, None] * v) ** 2) - u[sl, None] ** 2)
        )
        a = np.stack(
            [2.0 * rho[sl, None] * u[sl, None] * v + 1j * np.pi * v * sx[sl, None],
             1j * np.pi * v * sy[sl, None]],
            axis=-1,
        )  # (c, n, 2)
        terms = _azimuthal_bessel_terms(
            a[..., 0] ** 2 + a[..., 1] ** 2, real=not np.any(u[sl]), order=order
        )
        value[sl] = np.sum(weight * terms[0], axis=1)
        if order == 0:
            continue
        _, g, h = terms
        ipv = 1j * np.pi * v
        grad[sl] = np.einsum("cn,cnj->cj", weight * ipv * g, a)
        hess[sl] = np.einsum("cn,cni,cnj->cij", weight * ipv**2 * h, a, a)
        hess[sl, 0, 0] += np.sum(weight * ipv**2 * g, axis=1)
        hess[sl, 1, 1] += np.sum(weight * ipv**2 * g, axis=1)
    value = value.reshape(shape)
    if order == 0:
        return (value,)
    return value, grad.reshape(*shape, 2), hess.reshape(*shape, 2, 2)


def iris_coupling_ratios(iris_fraction: float) -> tuple[float, float]:
    """Point-source and diffuse coupling behind an iris of radius ``x R``,
    relative to the open sub-aperture, for the mode matched to the full one.

    Point source on axis: ``|c(0; x)|^2 / 0.8145`` (:func:`pupil_mode_overlap`).
    Diffuse light: ``(1 - exp(-2 rho^2 x^2)) / (1 - exp(-2 rho^2))``, the
    stopped share of the back-propagated mode (see
    ``DIFFUSE_SINGLE_MODE_ACCEPTANCE``).
    """

    x = float(iris_fraction)
    rho = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
    point = abs(complex(pupil_mode_overlap([0.0, 0.0], iris_fraction=x))) ** 2
    return (
        point / UNOBSTRUCTED_GEOMETRIC_COUPLING_LIMIT,
        (1.0 - math.exp(-2.0 * rho * rho * x * x)) / DIFFUSE_SINGLE_MODE_ACCEPTANCE,
    )


def _azimuthal_bessel_terms(
    z2: NDArray[np.complex128], *, real: bool, order: int
) -> tuple[NDArray[np.complex128], ...]:
    """``I0(Z)`` and, for ``order > 0``, ``I1(Z) / Z`` and ``I2(Z) / Z^2``.

    All are even in ``Z``, so the branch of ``sqrt(Z^2)`` does not matter.
    ``I2`` comes from the recurrence ``I2 = I0 - 2 I1 / Z``, with the series
    below ``|Z| = 0.05``. Without walk-off ``Z = i y`` and ``I_n(i y) = i^n
    J_n(y)``, so the real Bessel functions give the same terms much faster.
    """

    if real:
        y2 = np.maximum(-z2.real, 0.0)
        y = np.sqrt(y2)
        i0 = j0(y)
        if order == 0:
            return (i0,)
        small = y < 0.05
        safe = np.where(small, 1.0, y)
        g = np.where(small, 0.5 - y2 / 16.0 + y2**2 / 384.0, j1(safe) / safe)
        h = np.where(small, 0.125 - y2 / 96.0 + y2**2 / 3072.0, (2.0 * g - i0) / safe**2)
        return i0, g, h
    z = np.sqrt(z2)
    i0 = iv(0, z)
    if order == 0:
        return (i0,)
    small = np.abs(z) < 0.05
    safe = np.where(small, 1.0, z)
    g = np.where(small, 0.5 + z2 / 16.0 + z2**2 / 384.0, iv(1, safe) / safe)
    h = np.where(small, 0.125 + z2 / 96.0 + z2**2 / 3072.0, (i0 - 2.0 * g) / safe**2)
    return i0, g, h


def _off_axis_node_count(s_max: float) -> int:
    """Node count resolving ``J0(pi s u)`` for ``s <= s_max``, a multiple of 32."""

    return max(_OFF_AXIS_MIN_NODES, 32 * math.ceil((s_max + 48.0) / 32.0))


@lru_cache(maxsize=32)
def _off_axis_quadrature(
    central_obscuration_ratio: float,
    n_nodes: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Gauss-Legendre nodes on ``[eps, 1]`` with weights that fold in the mode
    profile ``u exp(-rho^2 u^2)`` and are normalized to sum to one."""

    eps = central_obscuration_ratio
    _validate_half_open_unit_interval(np.asarray(eps), "central_obscuration_ratio")
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    u = eps + 0.5 * (1.0 - eps) * (x + 1.0)
    rho = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
    weights = w * u * np.exp(-((rho * u) ** 2))
    return u, weights / weights.sum()


def _as_float64_array(value: float | ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric and convertible to float64.") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _validate_closed_unit_interval(array: NDArray[np.float64], name: str) -> None:
    if np.any((array < 0.0) | (array > 1.0)):
        raise ValueError(f"{name} must be in the interval [0, 1].")


def _validate_half_open_unit_interval(array: NDArray[np.float64], name: str) -> None:
    if np.any((array < 0.0) | (array >= 1.0)):
        raise ValueError(f"{name} must be in the interval [0, 1).")


def _validate_positive_scalar(value: float, name: str) -> float:
    array = _as_float64_array(value, name)
    if array.ndim != 0:
        raise ValueError(f"{name} must be a scalar.")
    scalar = float(array)
    if scalar <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return scalar


def _as_scalar_if_zero_dim(array: NDArray[np.float64]) -> float | NDArray[np.float64]:
    if array.ndim == 0:
        return float(array)
    return array


__all__ = [
    "OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO",
    "UNOBSTRUCTED_GEOMETRIC_COUPLING_LIMIT",
    "angular_coupling_amplitude",
    "angular_coupling_factor",
    "coupling_efficiency",
    "geometric_coupling_limit",
    "iris_coupling_ratios",
    "pupil_mode_overlap",
    "pupil_mode_overlap_derivatives",
]
