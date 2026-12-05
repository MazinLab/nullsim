"""Single-mode coupling with the mode's acceptance pointed away from the star.

A lenslet and its single-mode coupler accept a field of about ``lambda / d``
around the sky position ``p`` they are pointed at. A source at ``q`` couples
with the signed amplitude ``c((q - p) d / lambda)`` of
:func:`nullsim.physics.ruilier_cassaing.pupil_mode_overlap`. Pointing at a
planet makes the star an off-axis source: its amplitude ``c(-p d / lambda)``
is common to all sub-apertures, varies across the band, and responds at first
order to each sub-aperture's differential sky tilt. Derivation, validity, and
how the tilt draw combines with the grating coupler jitter:
``tests/physics/notes/offset_pointing.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from nullsim.physics.ruilier_cassaing import (
    OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO,
    pupil_mode_overlap,
    pupil_mode_overlap_derivatives,
)


@dataclass(frozen=True)
class StaticStarField:
    """A static field added to the star's coupled field in every mode.

    ``values[k][m]`` is mode ``m``'s added field at ``wavelengths_m[k]``, in
    the units of :meth:`ModeAcceptance.relative_amplitude` (the on-axis
    coupled field of the mode is 1). It is the star's own light (a static
    speckle), so it rides with every point of the stellar disk and never with
    the planet. Between table wavelengths it is interpolated linearly in its
    real and imaginary parts. Hashable, so an acceptance carrying it can key
    cached disk integrals.
    """

    wavelengths_m: tuple[float, ...]
    values: tuple[tuple[complex, ...], ...]

    def at(self, wavelength_m: float) -> NDArray[np.complex128]:
        wl = np.asarray(self.wavelengths_m, dtype=np.float64)
        table = np.asarray(self.values, dtype=np.complex128)
        k = np.searchsorted(wl, float(wavelength_m))
        if k < wl.size and wl[k] == float(wavelength_m):
            return table[k]
        return np.array(
            [np.interp(wavelength_m, wl, c.real) + 1j * np.interp(wavelength_m, wl, c.imag)
             for c in table.T],
            dtype=np.complex128,
        )


@dataclass(frozen=True)
class ModeAcceptance:
    """Where a sub-aperture's single mode points on the sky, and its stop.

    ``pointing_rad`` is the acceptance center ``p = (alpha, beta)`` relative to
    the star in the sky convention of ``physics.planet_throughput``
    (``alpha = r sin PA``, ``beta = r cos PA``). ``mode_matched_wavelength_m``
    makes the pupil-to-mode ratio scale as ``1 / lambda`` (a fixed grating
    mode); ``None`` holds it at the Ruilier optimum. The grating's walk-off
    enters through the nominal coupler (``grating_center_wavelength_m``,
    ``grating_passband_length_m``) along the dispersion axis at sky position
    angle ``dispersion_axis_pa_rad``; it is common to all couplers here, so
    coupler-to-coupler center scatter does not change the star's offset
    coupling. ``star_static_field`` adds a static field to the star's light
    (:meth:`star_amplitude`). Hashable, so it can key cached disk integrals.
    """

    pointing_rad: tuple[float, float] = (0.0, 0.0)
    iris_fraction: float = 1.0
    mode_matched_wavelength_m: float | None = None
    dispersion_axis_pa_rad: float = 0.0
    grating_center_wavelength_m: float | None = None
    grating_passband_length_m: float | None = None
    star_static_field: StaticStarField | None = None

    def pupil_to_mode_ratio(self, wavelength_m: float) -> float:
        rho = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
        if self.mode_matched_wavelength_m is None:
            return rho
        return rho * float(self.mode_matched_wavelength_m) / float(wavelength_m)

    def grating_mismatch(self, wavelength_m: float) -> float:
        if self.grating_center_wavelength_m is None or self.grating_passband_length_m is None:
            return 0.0
        center, wl = float(self.grating_center_wavelength_m), float(wavelength_m)
        return (center / wl) * (wl - center) / float(self.grating_passband_length_m)

    def overlap(
        self,
        alpha_rad: ArrayLike,
        beta_rad: ArrayLike,
        sub_diameter_m: float,
        wavelength_m: float,
    ) -> NDArray[np.complex128]:
        """``c(q - p)`` for sources at ``q = (alpha, beta)``; ``|c|^2`` is coupled
        power over power incident on the full sub-aperture."""

        da = np.asarray(alpha_rad, dtype=np.float64) - self.pointing_rad[0]
        db = np.asarray(beta_rad, dtype=np.float64) - self.pointing_rad[1]
        sin_d, cos_d = math.sin(self.dispersion_axis_pa_rad), math.cos(self.dispersion_axis_pa_rad)
        scale = float(sub_diameter_m) / float(wavelength_m)
        offset = np.stack(
            [(da * sin_d + db * cos_d) * scale, (da * cos_d - db * sin_d) * scale], axis=-1
        )
        return pupil_mode_overlap(
            offset,
            iris_fraction=self.iris_fraction,
            pupil_to_mode_ratio=self.pupil_to_mode_ratio(wavelength_m),
            grating_mismatch=self.grating_mismatch(wavelength_m),
        )

    def star_power_ratio(self, sub_diameter_m: float, wavelength_m: float) -> float:
        """``|c(-p)|^2 / |c(0)|^2``: the star's coupled power against a mode on it."""

        star = self.overlap(0.0, 0.0, sub_diameter_m, wavelength_m)
        on_axis = self.overlap(*self.pointing_rad, sub_diameter_m, wavelength_m)
        return float(abs(star) ** 2 / abs(on_axis) ** 2)

    def relative_amplitude(
        self,
        alpha_rad: ArrayLike,
        beta_rad: ArrayLike,
        sub_diameters_m: ArrayLike,
        wavelength_m: float,
    ) -> NDArray[np.complex128]:
        """``c(q - p) / c(0)`` per mode: a source's coupled field relative to a
        source on the mode's own axis, shape ``broadcast(alpha, beta) + (M,)``.

        ``c(0)`` is the mode's peak coupling, which a star-centered mode gives
        the star, so this is the field relative to the star-centered coupled
        star. It never divides by the star's offset overlap ``c(-p)`` and
        stays finite where that vanishes. The generalization of
        ``angular_coupling_amplitude`` (which is this with ``p = 0``, an open
        iris, and fixed ``rho``).
        """

        diameters = np.atleast_1d(np.asarray(sub_diameters_m, dtype=np.float64))
        shape = np.broadcast_shapes(np.shape(alpha_rad), np.shape(beta_rad))
        out = np.empty((*shape, diameters.size), dtype=np.complex128)
        for d in np.unique(diameters):
            on_axis = complex(self.overlap(*self.pointing_rad, float(d), wavelength_m))
            out[..., diameters == d] = (
                np.broadcast_to(self.overlap(alpha_rad, beta_rad, float(d), wavelength_m), shape)
                / on_axis
            )[..., np.newaxis]
        return out

    def star_amplitude(
        self,
        alpha_rad: ArrayLike,
        beta_rad: ArrayLike,
        sub_diameters_m: ArrayLike,
        wavelength_m: float,
    ) -> NDArray[np.complex128]:
        """:meth:`relative_amplitude` plus ``star_static_field``: the coupled
        field of the star's light from disk point ``q``. The static field is
        evaluated once (at the disk center) and added to every point."""

        out = self.relative_amplitude(alpha_rad, beta_rad, sub_diameters_m, wavelength_m)
        if self.star_static_field is None:
            return out
        return out + self.star_static_field.at(wavelength_m)


def _offsets_and_ratio(
    source_position_rad: ArrayLike,
    pointing_rad: ArrayLike,
    wavelength_m: ArrayLike,
    sub_diameter_m: float,
    mode_matched_wavelength_m: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Offsets ``(..., n_wl, 2)`` in ``lambda / d``, the mode ratio per bin, and
    ``d / lambda`` per bin."""

    wl = np.atleast_1d(np.asarray(wavelength_m, dtype=np.float64))
    if wl.ndim != 1:
        raise ValueError("wavelength_m must be 1-D.")
    rel = np.asarray(source_position_rad, dtype=np.float64) - np.asarray(
        pointing_rad, dtype=np.float64
    )
    if rel.shape[-1:] != (2,):
        raise ValueError("source and pointing positions must have shape (..., 2).")
    d_over_wl = float(sub_diameter_m) / wl
    offsets = rel[..., np.newaxis, :] * d_over_wl[:, np.newaxis]
    rho = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO * (
        np.ones_like(wl) if mode_matched_wavelength_m is None
        else float(mode_matched_wavelength_m) / wl
    )
    return offsets, rho, d_over_wl


def pointed_coupling_amplitude(
    source_position_rad: ArrayLike,
    pointing_rad: ArrayLike,
    wavelength_m: ArrayLike,
    *,
    sub_diameter_m: float,
    iris_fraction: float = 1.0,
    mode_matched_wavelength_m: float | None = None,
    grating_mismatch: ArrayLike = 0.0,
) -> NDArray[np.complex128]:
    """Coupled field of sources at ``q`` into a mode pointed at ``p``.

    Positions are sky vectors in radians relative to the star, x along the
    grating's dispersion axis, shape ``(..., 2)``; ``source_position_rad`` and
    ``pointing_rad`` broadcast against each other. A differential sky tilt
    ``delta`` of one sub-aperture is a pointing error: pass ``p + delta`` with
    ``delta`` shaped ``(n_draws, n_modes, 2)`` for an exact Monte Carlo.

    ``wavelength_m`` is 1-D. With ``mode_matched_wavelength_m`` set, the
    pupil-to-mode ratio is the Ruilier optimum at that wavelength and scales as
    ``1 / lambda`` (a fixed focal-plane mode); ``None`` holds it at the
    optimum. ``grating_mismatch`` (``physics.grating_coupler.mismatch``)
    broadcasts against the output and adds the coupler's walk-off.

    Returns ``c`` of shape ``broadcast(q, p)[:-1] + (n_wl,)``, normalized so
    ``|c|^2`` is coupled power over power incident on the full sub-aperture.
    """

    offsets, rho, _ = _offsets_and_ratio(
        source_position_rad, pointing_rad, wavelength_m, sub_diameter_m,
        mode_matched_wavelength_m,
    )
    return pupil_mode_overlap(
        offsets,
        iris_fraction=iris_fraction,
        pupil_to_mode_ratio=rho,
        grating_mismatch=grating_mismatch,
    )


@dataclass(frozen=True)
class TiltMoments:
    """Field statistics of one sub-aperture under isotropic Gaussian tilt.

    ``amplitude`` is the untilted field ``c``; ``mean_field`` is
    ``c + (sigma^2 / 2) lap c`` and ``variance`` is
    ``sigma^2 |grad c|^2 + (sigma^4 / 2) sum |H_ij|^2``, with ``sigma`` the
    single-axis tilt RMS in ``lambda / d`` at each bin and derivatives in the
    offset ``s``. ``gradient`` and ``hessian`` are those derivatives.
    """

    amplitude: NDArray[np.complex128]
    mean_field: NDArray[np.complex128]
    variance: NDArray[np.float64]
    gradient: NDArray[np.complex128]
    hessian: NDArray[np.complex128]
    tilt_rms_lambda_over_d: NDArray[np.float64]

    @property
    def relative_rms(self) -> NDArray[np.float64]:
        """``sqrt(variance) / |mean_field|``; infinite where the mean vanishes."""

        mean = np.abs(self.mean_field)
        with np.errstate(divide="ignore"):
            return np.where(mean > 0.0, np.sqrt(self.variance) / mean, np.inf)


def tilt_moments(
    pointing_rad: ArrayLike,
    wavelength_m: ArrayLike,
    *,
    tilt_rms_rad: float,
    sub_diameter_m: float,
    source_position_rad: ArrayLike = (0.0, 0.0),
    iris_fraction: float = 1.0,
    mode_matched_wavelength_m: float | None = None,
    grating_mismatch: ArrayLike = 0.0,
) -> TiltMoments:
    """Mean field and variance of a source's coupled field under sky tilt.

    Each sub-aperture's tilt is ``delta ~ N(0, sigma^2 I_2)`` per axis,
    independent between sub-apertures; ``tilt_rms_rad`` is the single-axis
    RMS angle (``ao.pyramid_wfs``'s ``subaperture_tilt_rms_lambda_over_d``
    times its reference ``lambda / d``). Taylor expansion of
    ``c(s + delta d / lambda)`` gives the mean to second order and the
    variance to second order plus the Hessian's fourth-order term, which is
    the leading term where the gradient vanishes (on axis). Both hold for
    ``sigma`` well below the scale on which ``c`` changes, about
    ``0.3 lambda / d``. They are moments of the field itself, so they stay
    finite at a zero of ``c`` where a log-field expansion fails.
    """

    offsets, rho, d_over_wl = _offsets_and_ratio(
        source_position_rad, pointing_rad, wavelength_m, sub_diameter_m,
        mode_matched_wavelength_m,
    )
    c, grad, hess = pupil_mode_overlap_derivatives(
        offsets,
        iris_fraction=iris_fraction,
        pupil_to_mode_ratio=rho,
        grating_mismatch=grating_mismatch,
    )
    sigma = float(tilt_rms_rad) * d_over_wl
    sigma = np.broadcast_to(sigma, c.shape)
    laplacian = hess[..., 0, 0] + hess[..., 1, 1]
    variance = sigma**2 * np.sum(np.abs(grad) ** 2, axis=-1) + 0.5 * sigma**4 * np.sum(
        np.abs(hess) ** 2, axis=(-2, -1)
    )
    return TiltMoments(
        amplitude=c,
        mean_field=c + 0.5 * sigma**2 * laplacian,
        variance=variance,
        gradient=grad,
        hessian=hess,
        tilt_rms_lambda_over_d=np.asarray(sigma, dtype=np.float64),
    )


def power_law_phase_psd(
    variance_rad2: float, psd_exponent: float, k_low_m_inv: float, k_high_m_inv: float
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Isotropic 2D phase PSD ``A k^p`` on ``[k_low, k_high]`` (cycles per meter).

    Normalized so ``int Phi d^2k = variance_rad2``, the convention of the
    residual terms in ``ao.pyramid_wfs`` (``_residual_spatial_spectra``).
    """

    p = psd_exponent + 2.0
    radial = (
        math.log(k_high_m_inv / k_low_m_inv) if p == 0.0
        else (k_high_m_inv**p - k_low_m_inv**p) / p
    )
    amplitude = variance_rad2 / (2.0 * math.pi * radial)

    def psd(k: NDArray[np.float64]) -> NDArray[np.float64]:
        inside = (k >= k_low_m_inv) & (k <= k_high_m_inv) & (k > 0.0)
        return np.where(inside, amplitude * np.where(k > 0.0, k, 1.0) ** psd_exponent, 0.0)

    return psd


def phase_screen_coupling_variance(
    offset_lambda_over_d: float,
    phase_psd: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    sub_diameter_m: float,
    k_max_m_inv: float,
    iris_fraction: float = 1.0,
    pupil_to_mode_ratio: float = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO,
    remove_mode_piston: bool = True,
    n_k: int = 400,
    n_angle: int = 256,
) -> float:
    """First-order variance of a source's coupled field under a residual phase screen.

    A phase ``phi(r)`` over the sub-aperture changes the coupled field by
    ``dc = i int M(v) exp(i pi s.v) phi d^2v`` (normalized as
    :func:`pupil_mode_overlap`). For a stationary isotropic screen of 2D PSD
    ``Phi(k)`` (rad^2 per (cycles/m)^2) the Fourier kernel of that overlap is
    the coupling pattern itself shifted by ``d k``, so

        E|dc|^2 = int Phi(k) |c(s + d k) - c(s) c(d k) / c(0)|^2 d^2k.

    The second term removes the piston an on-axis mode measures,
    ``c(s) int M phi / int M``, which a fringe tracker on star-centered chips
    corrects; without it the bracket is ``c(s + d k)``. On axis the bracket
    vanishes to first order, so the leak there is second order (Strehl). Off
    axis it is the residual halo at the mode's pointing, collected by the
    mode: every aberration, not only tilt, couples at first order. The
    small-``k`` part is the tilt term of :func:`tilt_moments`. For a white
    PSD and no piston removal it is ``Phi eta_d / A``
    (``DIFFUSE_SINGLE_MODE_ACCEPTANCE``), whatever ``s``.

    ``offset_lambda_over_d`` is ``|s|``; there is no walk-off, so ``c`` is
    radial. ``k`` runs on a log grid from ``1e-4 / d`` to ``k_max_m_inv``.
    """

    d = float(sub_diameter_m)
    kernel = _screen_kernel(
        offset_lambda_over_d, d, k_max_m_inv, iris_fraction, pupil_to_mode_ratio,
        remove_mode_piston,
    )
    k = np.geomspace(1.0e-4 / d, k_max_m_inv, n_k)
    theta = 2.0 * np.pi * np.arange(n_angle) / n_angle
    ring = 2.0 * np.pi * np.mean(
        kernel(k[:, None] * np.cos(theta), k[:, None] * np.sin(theta)), axis=1
    )  # int over angle
    return float(np.trapezoid(k * k * phase_psd(k) * ring, np.log(k)))


def _screen_kernel(
    offset_lambda_over_d: float,
    d: float,
    k_max_m_inv: float,
    iris_fraction: float,
    pupil_to_mode_ratio: float,
    remove_mode_piston: bool,
) -> Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]:
    """``|c(s + d k) - c(s) c(d k) / c(0)|^2`` at spatial frequency ``(kx, ky)``
    (cycles per meter, ``|k|`` up to ``k_max_m_inv``), ``s`` along x; the
    bracket without the second term when ``remove_mode_piston`` is false. No
    walk-off, so ``c`` is radial."""

    s = abs(float(offset_lambda_over_d))
    r_max = s + d * k_max_m_inv
    r_table = np.linspace(0.0, r_max, max(2001, int(r_max / 0.005) + 1))
    c_table = pupil_mode_overlap(
        np.stack([r_table, np.zeros_like(r_table)], axis=-1),
        iris_fraction=iris_fraction,
        pupil_to_mode_ratio=pupil_to_mode_ratio,
    ).real
    c_s, c_0 = np.interp(s, r_table, c_table), c_table[0]

    def kernel(kx: NDArray[np.float64], ky: NDArray[np.float64]) -> NDArray[np.float64]:
        bracket = np.interp(np.hypot(s + d * kx, d * ky), r_table, c_table)
        if remove_mode_piston:
            bracket = bracket - c_s * np.interp(d * np.hypot(kx, ky), r_table, c_table) / c_0
        return bracket * bracket

    return kernel


def halo_intensity_correlation_time_s(
    offset_lambda_over_d: float,
    phase_psd: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    sub_diameter_m: float,
    k_max_m_inv: float,
    wind_speed_m_s: float,
    iris_fraction: float = 1.0,
    pupil_to_mode_ratio: float = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO,
    remove_mode_piston: bool = True,
    n_k: int = 241,
    n_wind: int = 12,
) -> float:
    """Integral time of the intensity a mode collects from a frozen-flow halo.

    Under frozen flow at velocity ``V`` the screen's component at spatial
    frequency ``k`` rotates in phase at ``k . V``, so the coupled field of
    :func:`phase_screen_coupling_variance` has autocovariance
    ``R(tau) = int P(k) exp(2 pi i k . V tau) d^2k`` with ``P = Phi |bracket|^2``.
    The field is circular Gaussian (independent screens add), so the leaked
    intensity has autocovariance ``|R(tau)|^2`` and its time average over
    ``T`` has variance ``Var(I) tau_I / T`` with

        tau_I = int |R(tau)|^2 dtau / R(0)^2 = int G(kappa)^2 dkappa / (V (int G dkappa)^2),

    by Parseval, ``G`` the marginal of ``P`` along the wind. Returned averaged
    over ``n_wind`` wind directions relative to the offset. In the
    ``sigma^2 / (2 f T)`` convention of ``physics.systematic_bandwidth`` the
    leak's bandwidth is ``1 / (2 tau_I)``. Intensity beating with a static
    field in the same port decorrelates on ``int R dtau`` instead; it is not
    included.
    """

    d = float(sub_diameter_m)
    kernel = _screen_kernel(
        offset_lambda_over_d, d, math.sqrt(2.0) * k_max_m_inv, iris_fraction,
        pupil_to_mode_ratio, remove_mode_piston,
    )
    half = np.geomspace(1.0e-4 / d, k_max_m_inv, n_k)
    axis = np.concatenate([-half[::-1], [0.0], half])
    kappa, eta = np.meshgrid(axis, axis, indexing="ij")
    times = []
    for psi in np.pi * (np.arange(n_wind) + 0.5) / n_wind:  # V(-psi) gives the same tau
        kx = kappa * math.cos(psi) - eta * math.sin(psi)
        ky = kappa * math.sin(psi) + eta * math.cos(psi)
        g = np.trapezoid(phase_psd(np.hypot(kx, ky)) * kernel(kx, ky), axis, axis=1)
        times.append(np.trapezoid(g * g, axis) / np.trapezoid(g, axis) ** 2)
    return float(np.mean(times)) / float(wind_speed_m_s)


def power_law_phase_screen(
    phase_psd: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    extent_m: float,
    n_grid: int,
    seed: int,
) -> NDArray[np.float64]:
    """One periodic phase screen (rad) with 2D PSD ``phase_psd`` on an
    ``n_grid`` square of side ``extent_m``, centered on the origin.

    Fourier synthesis: complex circular coefficients of variance
    ``Phi(k) dk^2`` on the FFT grid, whose real part times ``sqrt(2)`` has
    variance ``sum Phi dk^2``. Frequencies below ``1 / extent_m`` are absent,
    so the extent should be several times the largest scale in the PSD.
    """

    dk = 1.0 / float(extent_m)
    f = np.fft.fftfreq(int(n_grid), d=float(extent_m) / int(n_grid))
    k = np.hypot(f[:, np.newaxis], f[np.newaxis, :])
    amplitude = np.sqrt(np.asarray(phase_psd(k), dtype=np.float64)) * dk
    rng = np.random.default_rng(int(seed))
    coeff = amplitude * (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape))
    return np.real(np.fft.ifft2(coeff)) * k.size


def screen_coupled_field(
    phase_rad: NDArray[np.float64],
    extent_m: float,
    positions_m: ArrayLike,
    *,
    sub_diameter_m: float,
    offset_lambda_over_d: ArrayLike,
    iris_fraction: float = 1.0,
    pupil_to_mode_ratio: float = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO,
    n_samples: int = 48,
) -> NDArray[np.complex128]:
    """First-order coupled field each sub-aperture's screen adds, by direct overlap.

    ``dc_k = i (sqrt(2) rho / pi) int M(v) exp(i pi s.v) (phi_k(v) - phibar_k) d^2v``
    over the stopped pupil, ``phibar_k`` the mode-weighted mean phase (the
    piston an on-axis mode measures). The screen (from
    :func:`power_law_phase_screen`, its grid centered on the origin) is
    sampled bilinearly at each sub-aperture center ``positions_m`` plus
    ``R v``. ``offset_lambda_over_d`` is the source's offset from the mode
    axis, x along the screen's first axis. Normalized as
    :func:`pupil_mode_overlap`; the ensemble variance is
    :func:`phase_screen_coupling_variance`.
    """

    from scipy.ndimage import map_coordinates

    n = phase_rad.shape[0]
    pixel = float(extent_m) / n
    radius = 0.5 * float(sub_diameter_m)
    t = (np.arange(n_samples) + 0.5) / n_samples * 2.0 - 1.0
    vx, vy = np.meshgrid(t, t, indexing="ij")
    inside = np.hypot(vx, vy) <= float(iris_fraction)
    vx, vy = vx[inside], vy[inside]
    dv2 = (2.0 / n_samples) ** 2
    rho = float(pupil_to_mode_ratio)
    s = np.asarray(offset_lambda_over_d, dtype=np.float64)
    mode = np.exp(-(rho * rho) * (vx * vx + vy * vy))
    kernel = mode * np.exp(1j * np.pi * (s[0] * vx + s[1] * vy))
    out = []
    for cx, cy in np.asarray(positions_m, dtype=np.float64)[:, :2]:
        # Pixel index i sits at (i - n/2) * pixel from the origin (fftfreq layout
        # is not needed: the screen is periodic and only its samples matter).
        ix = (cx + radius * vx) / pixel + n / 2
        iy = (cy + radius * vy) / pixel + n / 2
        phi = map_coordinates(phase_rad, [ix, iy], order=1, mode="wrap")
        phi = phi - np.sum(mode * phi) / np.sum(mode)
        out.append(1j * np.sum(kernel * phi) * dv2)
    return np.sqrt(2.0) * rho / np.pi * np.asarray(out, dtype=np.complex128)


__all__ = [
    "ModeAcceptance",
    "StaticStarField",
    "TiltMoments",
    "halo_intensity_correlation_time_s",
    "phase_screen_coupling_variance",
    "pointed_coupling_amplitude",
    "power_law_phase_psd",
    "power_law_phase_screen",
    "screen_coupled_field",
    "tilt_moments",
]
