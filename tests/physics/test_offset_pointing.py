from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.special import jn_zeros

from nullsim.physics.offset_pointing import (
    ModeAcceptance,
    phase_screen_coupling_variance,
    power_law_phase_psd,
    power_law_phase_screen,
    screen_coupled_field,
    pointed_coupling_amplitude,
    tilt_moments,
)
from nullsim.physics.ruilier_cassaing import (
    OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO as RHO,
    DIFFUSE_SINGLE_MODE_ACCEPTANCE,
    UNOBSTRUCTED_GEOMETRIC_COUPLING_LIMIT,
    angular_coupling_amplitude,
    geometric_coupling_limit,
    pupil_mode_overlap,
    pupil_mode_overlap_derivatives,
)

MAS = math.pi / 180.0 / 3.6e6
PROXIMA_S = 37.3 * MAS * 7.13 / 0.7625e-6  # 1.691 lambda/d


def _brute_force_overlap(s, iris, rho, u, n_r=400, n_phi=256):
    """Direct polar quadrature of the shifted-mode overlap, no Bessel reduction."""
    v, wv = np.polynomial.legendre.leggauss(n_r)
    v, wv = 0.5 * iris * (v + 1.0), 0.5 * iris * wv
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    vx, vy = v[:, None] * np.cos(phi), v[:, None] * np.sin(phi)
    shift = u / rho
    mode = np.exp(-(rho**2) * ((vx - shift) ** 2 + vy**2))
    wave = np.exp(1j * np.pi * (s[0] * vx + s[1] * vy))
    integral = np.sum(wv[:, None] * v[:, None] * mode * wave) * 2.0 * np.pi / n_phi
    return math.sqrt(2.0) * rho / math.pi * integral


def test_open_iris_overlap_reproduces_the_pinned_angular_amplitude() -> None:
    s = np.linspace(0.0, 40.0, 81)
    c = pupil_mode_overlap(np.stack([s, np.zeros_like(s)], axis=-1))
    expected = math.sqrt(UNOBSTRUCTED_GEOMETRIC_COUPLING_LIMIT) * angular_coupling_amplitude(
        s, 1.0, 1.0
    )
    np.testing.assert_allclose(c.real, expected, atol=1e-13)
    np.testing.assert_allclose(c.imag, 0.0, atol=1e-15)


@pytest.mark.parametrize("rho", [0.7, RHO, 1.6])
def test_on_axis_power_is_the_geometric_limit_for_any_mode_ratio(rho: float) -> None:
    power = abs(pupil_mode_overlap([0.0, 0.0], pupil_to_mode_ratio=rho)) ** 2
    assert power == pytest.approx(
        geometric_coupling_limit(pupil_radius_to_mode_field_radius_ratio=rho), rel=1e-12
    )


def test_overlap_with_iris_and_walk_off_matches_a_direct_2d_integral() -> None:
    s = np.array([1.2, -0.7])
    c = pupil_mode_overlap(s, iris_fraction=0.6, pupil_to_mode_ratio=1.3, grating_mismatch=0.35)
    assert c == pytest.approx(_brute_force_overlap(s, 0.6, 1.3, 0.35), rel=1e-10)


def test_walk_off_reproduces_the_grating_note_passband_and_decenter_phase() -> None:
    # Top-hat passband 0.33% below exp(-u^2) at the 1 dB point (grating_coupler.md).
    u = 0.4799
    ratio = abs(pupil_mode_overlap([0.0, 0.0], grating_mismatch=u)) ** 2 / (
        UNOBSTRUCTED_GEOMETRIC_COUPLING_LIMIT * math.exp(-u * u)
    )
    assert ratio == pytest.approx(0.9967, abs=1e-4)
    # First order in u and s: phase u xi with xi = (pi / 2 rho) s.
    s, u = 0.01, 0.05
    phase = np.angle(pupil_mode_overlap([s, 0.0], grating_mismatch=u))
    assert phase == pytest.approx(u * math.pi / (2.0 * RHO) * s, rel=2e-3)


def test_amplitude_changes_sign_at_its_first_zero() -> None:
    def c(s):
        return pupil_mode_overlap([s, 0.0]).real

    zero = brentq(c, 1.2, 1.8, xtol=1e-12)
    assert zero == pytest.approx(1.4948, abs=1e-4)
    assert c(zero - 0.01) > 0.0 > c(zero + 0.01)


def test_planet_iris_optimum_sits_at_the_first_zero_of_j0() -> None:
    # d|c|/dx is proportional to J0(pi s x): the best iris clips the pupil
    # where the planet's tilt phase first makes the mode-weighted sum turn back.
    best = minimize_scalar(
        lambda x: -abs(pupil_mode_overlap([PROXIMA_S, 0.0], iris_fraction=x)) ** 2,
        bounds=(0.2, 1.0),
        method="bounded",
        options={"xatol": 1e-8},
    )
    x_star = jn_zeros(0, 1)[0] / (math.pi * PROXIMA_S)
    assert best.x == pytest.approx(x_star, rel=1e-5)
    assert x_star * 7.13 == pytest.approx(3.228, abs=1e-3)
    assert abs(pupil_mode_overlap([PROXIMA_S, 0.0], iris_fraction=x_star)) ** 2 == (
        pytest.approx(0.01684, abs=1e-5)
    )
    assert abs(pupil_mode_overlap([PROXIMA_S, 0.0])) ** 2 == pytest.approx(0.001720, abs=1e-6)


def test_derivatives_match_finite_differences_with_walk_off() -> None:
    p, kw, h = np.array([1.3, 0.4]), dict(grating_mismatch=0.2, iris_fraction=0.7), 1e-4
    _, grad, hess = pupil_mode_overlap_derivatives(p, **kw)
    eye = np.eye(2)
    fd_grad = [(pupil_mode_overlap(p + h * e, **kw) - pupil_mode_overlap(p - h * e, **kw)) / (2 * h)
               for e in eye]
    fd_hess = [[(pupil_mode_overlap(p + h * (e + f), **kw) - pupil_mode_overlap(p + h * (e - f), **kw)
                 - pupil_mode_overlap(p - h * (e - f), **kw) + pupil_mode_overlap(p - h * (e + f), **kw))
                / (4 * h * h) for f in eye] for e in eye]
    np.testing.assert_allclose(grad, fd_grad, atol=1e-8)
    np.testing.assert_allclose(hess, fd_hess, atol=1e-6)


def test_planet_centered_star_couples_as_the_star_centered_planet() -> None:
    wl = np.array([0.745e-6, 0.7625e-6, 0.78e-6])
    planet = np.array([37.3 * MAS, 0.0])
    kw = dict(sub_diameter_m=7.13, mode_matched_wavelength_m=0.7625e-6)
    star_off = pointed_coupling_amplitude(np.zeros(2), planet, wl, **kw)
    planet_off = pointed_coupling_amplitude(planet, np.zeros(2), wl, **kw)
    np.testing.assert_allclose(star_off, planet_off, rtol=1e-13)
    assert abs(star_off[1]) ** 2 == pytest.approx(0.001720, abs=1e-6)


@pytest.mark.parametrize("offset", [0.0, PROXIMA_S, 1.494751435532616])
def test_tilt_moments_match_brute_force_draws(offset: float) -> None:
    # 0.03 lambda/d, four times the NAYRA O2 residual, so the mean shift is
    # resolved; at the zero of c the mean field is all second order.
    wl, d = np.array([1.0e-6]), 10.0
    sigma = 0.03
    pointing = np.array([offset, 0.0]) * wl[0] / d
    mom = tilt_moments(pointing, wl, tilt_rms_rad=sigma * wl[0] / d, sub_diameter_m=d)
    rng = np.random.default_rng(7)
    n = 200_000
    delta = rng.normal(0.0, sigma * wl[0] / d, size=(n, 2))
    delta = np.concatenate([delta, -delta])  # antithetic: odd orders cancel in the mean
    c = pointed_coupling_amplitude(np.zeros(2), pointing + delta, wl, sub_diameter_m=d)[:, 0]
    assert c.var() == pytest.approx(mom.variance[0], rel=0.01)
    sem = c.std() / math.sqrt(n)
    assert abs(c.mean() - mom.mean_field[0]) < 4.0 * sem + 1e-3 * abs(mom.mean_field[0])
    assert abs(c.mean() - mom.amplitude[0]) > 4.0 * sem  # the second-order shift is resolved


def test_white_phase_screen_couples_the_diffuse_acceptance_at_any_offset() -> None:
    # Reciprocity: a white halo has uniform surface brightness, and a single
    # mode collects B lambda^2 eta_d of it wherever it points.
    d, level = 7.13, 1e-3
    for s in (0.0, PROXIMA_S):
        var = phase_screen_coupling_variance(
            s, lambda k: np.full_like(k, level), sub_diameter_m=d, k_max_m_inv=10.0,
            remove_mode_piston=False,
        )
        assert var == pytest.approx(level * DIFFUSE_SINGLE_MODE_ACCEPTANCE / (math.pi * d * d / 4), rel=2e-3)


@pytest.mark.parametrize("offset", [PROXIMA_S, 1.494751435532616])
def test_large_scale_phase_screen_reduces_to_the_tilt_moments(offset: float) -> None:
    # A screen with structure only at k << 1/d is a piston (removed) plus a
    # random tilt with per-axis RMS sigma kappa d in lambda/d.
    d, sigma, kappa = 7.13, 0.1, 0.01 / 7.13
    psd = lambda k: sigma**2 / (2 * math.pi * kappa**2) * np.exp(-(k**2) / (2 * kappa**2))  # noqa: E731
    var = phase_screen_coupling_variance(offset, psd, sub_diameter_m=d, k_max_m_inv=20 * kappa)
    wl = 1e-6
    mom = tilt_moments(
        np.array([offset, 0.0]) * wl / d, [wl], tilt_rms_rad=sigma * kappa * wl, sub_diameter_m=d
    )
    assert var == pytest.approx(mom.variance[0], rel=1e-2)


def test_mode_acceptance_on_the_star_is_the_pinned_angular_amplitude() -> None:
    sep = np.array([10.0, 30.0, 60.0, 150.0]) * MAS
    pa = 0.7
    rel = ModeAcceptance().relative_amplitude(sep * np.sin(pa), sep * np.cos(pa), [3.14], 1.25e-6)
    np.testing.assert_allclose(rel[:, 0], angular_coupling_amplitude(sep, 3.14, 1.25e-6), atol=1e-12)


def test_planet_centered_acceptance_refers_sources_to_the_star_centered_coupling() -> None:
    p = 37.3 * MAS
    acc = ModeAcceptance(pointing_rad=(0.0, p))
    assert acc.star_power_ratio(7.13, 0.7625e-6) == pytest.approx(0.001720 / 0.8145, rel=2e-3)
    # The planet sits on the mode's axis: it couples as the star does into a
    # star-centered mode.
    assert acc.relative_amplitude(0.0, p, [7.13], 0.7625e-6)[0] == pytest.approx(1.0, abs=1e-14)
    star = acc.relative_amplitude(0.0, 0.0, [7.13], 0.7625e-6)[0]
    assert abs(star) ** 2 == pytest.approx(acc.star_power_ratio(7.13, 0.7625e-6), rel=1e-12)


def test_star_field_stays_finite_and_continuous_through_the_coupling_zero() -> None:
    # The star's field relative to the star-centered coupling passes through
    # zero linearly at the first zero of the overlap instead of dividing by it.
    wl, d = 0.7625e-6, 7.13
    zero = 1.494751435532616 * wl / d
    beta = zero * (1.0 + np.array([-1e-3, -1e-6, 0.0, 1e-6, 1e-3]))
    star = np.array([
        ModeAcceptance(pointing_rad=(0.0, b)).relative_amplitude(0.0, 0.0, [d], wl)[0]
        for b in beta
    ])
    assert abs(star[2]) < 1e-9
    assert star[0].real * star[-1].real < 0.0
    np.testing.assert_allclose(star[[1, 3]].real, -star[[3, 1]].real, rtol=1e-3)


def test_star_amplitude_adds_the_static_field_to_the_star_only() -> None:
    from nullsim.physics.offset_pointing import StaticStarField

    static = StaticStarField(
        wavelengths_m=(0.75e-6, 0.77e-6),
        values=((0.1 + 0.2j, -0.3j), (0.3 + 0.2j, 0.1 - 0.3j)),
    )
    acc = ModeAcceptance(pointing_rad=(0.0, 37.3 * MAS), star_static_field=static)
    plain = replace(acc, star_static_field=None)
    q = (0.0, 0.0)
    np.testing.assert_allclose(
        acc.star_amplitude(*q, [7.13, 7.13], 0.76e-6)
        - plain.relative_amplitude(*q, [7.13, 7.13], 0.76e-6),
        [0.2 + 0.2j, 0.05 - 0.3j],
        atol=1e-15,
    )
    # The planet's field never carries the star's speckle.
    np.testing.assert_array_equal(
        acc.relative_amplitude(0.0, 1e-8, [7.13], 0.77e-6),
        plain.relative_amplitude(0.0, 1e-8, [7.13], 0.77e-6),
    )


def test_halo_intensity_correlation_time_matches_the_time_domain_integral() -> None:
    # Parseval route against a direct sum of the frozen-flow field
    # autocovariance over a Cartesian k grid, integrated in time.
    from nullsim.physics.offset_pointing import _screen_kernel, halo_intensity_correlation_time_s

    d, s, v = 7.133, PROXIMA_S, 9.0
    psd = power_law_phase_psd(0.0058, -5.0 / 3.0, 0.0, 2.55)
    tau = halo_intensity_correlation_time_s(
        s, psd, sub_diameter_m=d, k_max_m_inv=60.0 / d, wind_speed_m_s=v, n_wind=2
    )
    kernel = _screen_kernel(s, d, 4.0, 1.0, RHO, True)
    axis = np.linspace(-2.8, 2.8, 1121)
    dk = axis[1] - axis[0]
    along, across = np.meshgrid(axis, axis, indexing="ij")  # grid aligned with the wind
    times = []
    for psi in (0.25 * math.pi, 0.75 * math.pi):
        kx = along * math.cos(psi) - across * math.sin(psi)
        ky = along * math.sin(psi) + across * math.cos(psi)
        weights = np.sum(psd(np.hypot(kx, ky)) * kernel(kx, ky), axis=1) * dk * dk
        lag = np.linspace(0.0, 0.45 / (dk * v), 1500)  # inside half the grid's period
        r = np.exp(2j * np.pi * np.outer(lag, axis * v)) @ weights
        times.append(2.0 * np.trapezoid(np.abs(r) ** 2, lag) / abs(r[0]) ** 2)
    assert tau == pytest.approx(np.mean(times), rel=0.02)
    # About 0.6 of the sub-aperture crossing time here.
    assert 0.4 * d / v < tau < 0.8 * d / v


def test_drawn_screen_coupled_field_has_the_analytic_ensemble_variance() -> None:
    # The NAYRA O2 static allowance shape: k^-2 from 1/D_telescope to the DM
    # cutoff, the star 1.69 lambda/d off the mode axis.
    psd = power_law_phase_psd(0.0846, -2.0, 1.0 / 39.1, 2.555)
    extent = 4.0 * 39.1
    positions = np.array([[x, y] for x in (-30, -10, 10, 30) for y in (-30, -10, 10, 30)], float)
    fields = np.array([
        screen_coupled_field(
            power_law_phase_screen(psd, extent_m=extent, n_grid=1024, seed=seed),
            extent, positions, sub_diameter_m=7.13, offset_lambda_over_d=(PROXIMA_S, 0.0),
        )
        for seed in range(40)
    ])
    analytic = phase_screen_coupling_variance(PROXIMA_S, psd, sub_diameter_m=7.13, k_max_m_inv=2.555)
    assert np.mean(np.abs(fields) ** 2) == pytest.approx(analytic, rel=0.1)


def test_iris_coupling_ratios_open_and_at_the_proxima_optimum() -> None:
    from nullsim.physics.ruilier_cassaing import iris_coupling_ratios

    assert iris_coupling_ratios(1.0) == pytest.approx((1.0, 1.0), rel=1e-12)
    point, diffuse = iris_coupling_ratios(0.4527)
    assert point * UNOBSTRUCTED_GEOMETRIC_COUPLING_LIMIT == pytest.approx(0.08205, abs=2e-5)
    # Diffuse light: the stopped share of the back-propagated mode.
    assert diffuse * DIFFUSE_SINGLE_MODE_ACCEPTANCE == pytest.approx(
        1.0 - math.exp(-2.0 * (RHO * 0.4527) ** 2), rel=1e-12
    )
