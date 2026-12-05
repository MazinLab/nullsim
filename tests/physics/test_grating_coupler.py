"""Grating coupler passband, alignment terms, and feed mapping.

Derivation: ``tests/physics/notes/grating_coupler.md``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, optimize

from nullsim.physics import grating_coupler as gc
from nullsim.physics.ruilier_cassaing import OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO

# SiN-like grating at J: w along the grating, n_eff and n_g at lambda_c.
LAMBDA_C = 1.26
W = 4.0
N_EFF = 1.70
N_G = 1.85
THETA = math.radians(10.0)


def _direct_overlap(wl_um: float, d_theta: float = 0.0, x0: float = 0.0) -> complex:
    """Guided amplitude: int conj(G) E dx over the grating, on a fine grid.

    E is the incident Gaussian spot (offset x0, tilt d_theta), G the
    apodized grating mode with linear n_eff(lambda) and the pitch that
    phase-matches lambda_c at theta.
    """

    n_eff = N_EFF + (N_EFF - N_G) * (wl_um - LAMBDA_C) / LAMBDA_C
    inv_pitch = (N_EFF - math.sin(THETA)) / LAMBDA_C
    k_x = 2.0 * math.pi * math.sin(THETA + d_theta) / wl_um
    k_g = 2.0 * math.pi * (n_eff / wl_um - inv_pitch)
    x = np.linspace(-10.0 * W, 10.0 * W, 20001)
    beam = np.exp(-((x - x0) ** 2) / W**2 + 1j * k_x * x)
    mode = np.exp(-(x**2) / W**2 + 1j * k_g * x)
    norm = np.trapezoid(np.exp(-2.0 * x**2 / W**2), x)
    return complex(np.trapezoid(np.conj(mode) * beam, x) / norm)


def _length() -> float:
    return gc.passband_length_um(LAMBDA_C, W, N_G, THETA)


@pytest.mark.parametrize("d_theta_deg", [0.0, 0.3, -0.2])
@pytest.mark.parametrize("x0_over_w", [0.0, 0.4, -0.25])
def test_coupler_field_factor_matches_direct_overlap_integral(
    d_theta_deg: float, x0_over_w: float
) -> None:
    """Amplitude, phase sign, tilt, and decenter against the raw overlap."""

    d_theta = math.radians(d_theta_deg)
    tilt = math.pi * W * math.cos(THETA) * d_theta / LAMBDA_C
    for wl in np.linspace(1.18, 1.34, 9):
        expected = _direct_overlap(wl, d_theta, x0_over_w * W)
        model = gc.coupler_field_factor(
            wl,
            center_wavelength_um=LAMBDA_C,
            passband_length=_length(),
            tilt=tilt,
            decenter=x0_over_w,
        )
        # Residual: sin(theta + d_theta) curvature, d_theta^2 ~ 3e-5.
        assert abs(model - expected) < 2.0e-4


def test_one_db_bandwidth_matches_overlap_edges() -> None:
    def excess_loss(wl: float) -> float:
        return abs(_direct_overlap(wl)) ** 2 - 10.0 ** (-0.1)

    blue = optimize.brentq(excess_loss, 1.0, LAMBDA_C)
    red = optimize.brentq(excess_loss, LAMBDA_C, 1.6)
    width = gc.one_db_bandwidth_um(_length(), LAMBDA_C)
    assert red - blue == pytest.approx(width, rel=1.0e-6)
    # First-order form quoted in the literature: 0.3055 lambda^2 / (w (n_g - sin)).
    assert width == pytest.approx(
        0.3055 * LAMBDA_C**2 / (W * (N_G - math.sin(THETA))), rel=5.0e-3
    )
    assert gc.passband_length_from_bandwidth_um(width, LAMBDA_C) == pytest.approx(
        _length(), rel=1.0e-12
    )


def test_one_db_bandwidth_literature_anchors() -> None:
    """Fiber-mode spot (w = 5.2 um) at 1550 nm and 10 degrees."""

    soi = gc.one_db_bandwidth_um(gc.passband_length_um(1.55, 5.2, 3.9, THETA), 1.55)
    sin_ = gc.one_db_bandwidth_um(gc.passband_length_um(1.55, 5.2, 1.85, THETA), 1.55)
    assert soi == pytest.approx(0.0379, abs=5.0e-4)
    assert sin_ == pytest.approx(0.0843, abs=5.0e-4)


def test_tilt_shifts_passband_blue_by_l_per_divergence() -> None:
    d_theta = math.radians(0.5)
    peak = optimize.minimize_scalar(
        lambda wl: -abs(_direct_overlap(wl, d_theta)), bounds=(1.2, 1.3), method="bounded",
        options={"xatol": 1.0e-9},
    ).x
    expected_shift = -gc.passband_shift_per_tilt_um_per_rad(LAMBDA_C, N_G, THETA) * d_theta
    assert peak - LAMBDA_C == pytest.approx(expected_shift, rel=2.0e-2)
    # Per divergence unit the shift is L.
    tilt = math.pi * W * math.cos(THETA) * d_theta / LAMBDA_C
    assert -_length() * tilt == pytest.approx(expected_shift, rel=1.0e-12)


def test_decenter_phase_vanishes_at_matched_wavelength_and_is_linear_off_it() -> None:
    factor = gc.coupler_field_factor(
        np.array([LAMBDA_C, LAMBDA_C + 0.01, LAMBDA_C + 0.02]),
        center_wavelength_um=LAMBDA_C,
        passband_length=_length(),
        decenter=0.1,
    )
    phase = np.angle(factor)
    assert phase[0] == 0.0
    assert phase[2] == pytest.approx(2.0 * phase[1], rel=2.0e-2)
    # Second-order achromatic amplitude at lambda_c.
    assert abs(factor[0]) == pytest.approx(math.exp(-0.005), rel=1.0e-12)


def _pupil_overlap(tilt_phase_per_r: float, shift_over_w: float) -> complex:
    """Top-hat sub-aperture (R = 1) on the pupil image of the grating mode.

    A sky tilt is a phase ramp across the pupil; the grating's walk-off
    ``u`` shifts its Gaussian pupil image by ``u W``.
    """

    big_w = 1.0 / OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO

    def part(fn):
        return integrate.dblquad(
            lambda ph, r: fn(
                r
                * np.exp(
                    -((r * np.cos(ph) - shift_over_w * big_w) ** 2 + (r * np.sin(ph)) ** 2)
                    / big_w**2
                    + 1j * tilt_phase_per_r * r * np.cos(ph)
                )
            ),
            0.0, 1.0, 0.0, 2.0 * math.pi, epsabs=1.0e-13, epsrel=1.0e-12,
        )[0]

    return part(np.real) + 1j * part(np.imag)


def test_sky_tilt_maps_to_decenter_through_the_ruilier_optimum() -> None:
    """The chromatic phase per unit sky tilt is exact to first order for a top hat.

    At the Ruilier optimum <x^2> over the truncated Gaussian is W^2 / 4, the
    untruncated value, so the top-hat pupil and the Gaussian model agree.
    """

    s = 0.02  # sky tilt in lambda / d_sub
    xi = float(gc.sky_tilt_to_decenter(s))
    tilt_phase_per_r = 2.0 * math.pi * s / 2.0  # 2 pi alpha R / lambda, d_sub = 2

    def phase(u: float) -> float:
        return float(np.angle(_pupil_overlap(tilt_phase_per_r, u) / _pupil_overlap(0.0, u)))

    assert phase(0.05) == pytest.approx(0.05 * xi, rel=1.0e-3)
    # Third order in u: 1.1% low at u = 0.3, inside the 1 dB passband.
    assert phase(0.3) == pytest.approx(0.3 * xi, rel=1.5e-2)
    # The top-hat passband agrees with exp(-u^2) to 0.05% at u = 0.3.
    power = abs(_pupil_overlap(0.0, 0.3) / _pupil_overlap(0.0, 0.0)) ** 2
    assert power == pytest.approx(math.exp(-0.09), rel=1.0e-3)


def test_pupil_shear_maps_to_tilt() -> None:
    assert float(gc.pupil_shear_to_tilt(0.01)) == pytest.approx(
        0.02 * OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
    )


def test_log_derivatives_match_finite_differences() -> None:
    wl = np.linspace(1.2, 1.32, 7)
    args = dict(center_wavelength_um=LAMBDA_C, passband_length=0.15)
    tilt, dec, h = 0.2, -0.15, 1.0e-6
    u = gc.mismatch(wl, LAMBDA_C, 0.15, tilt)

    def log_f(t: float, d: float) -> np.ndarray:
        return np.log(gc.coupler_field_factor(wl, tilt=t, decenter=d, **args))

    d_dec = (log_f(tilt, dec + h) - log_f(tilt, dec - h)) / (2.0 * h)
    d_tilt = (log_f(tilt + h, dec) - log_f(tilt - h, dec)) / (2.0 * h)
    np.testing.assert_allclose(d_dec, gc.decenter_log_derivative(u, dec), atol=1.0e-8)
    np.testing.assert_allclose(
        d_tilt, gc.tilt_log_derivative(wl, LAMBDA_C, u, dec), atol=1.0e-8
    )


def test_diffuse_acceptance_ratio_is_the_stopped_shifted_gaussian() -> None:
    rho = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
    big_w = 1.0 / rho
    u = 0.48

    def inside(shift: float) -> float:
        return integrate.dblquad(
            lambda ph, r: r
            * np.exp(
                -2.0 * ((r * np.cos(ph) - shift) ** 2 + (r * np.sin(ph)) ** 2) / big_w**2
            ),
            0.0, 1.0, 0.0, 2.0 * math.pi, epsabs=1.0e-13,
        )[0]

    assert float(gc.diffuse_acceptance_ratio(u)) == pytest.approx(
        inside(u * big_w) / inside(0.0), rel=1.0e-8
    )
    assert float(gc.diffuse_acceptance_ratio(0.0)) == pytest.approx(1.0, rel=1.0e-12)


def test_band_averaged_passband_matches_dense_mean() -> None:
    length = gc.passband_length_from_bandwidth_um(0.150, 1.26)
    wl = np.linspace(1.20, 1.32, 200001)
    dense = np.mean(np.exp(-gc.mismatch(wl, 1.26, length) ** 2))
    assert gc.band_averaged_passband(1.20, 1.32, 1.26, length) == pytest.approx(
        dense, rel=1.0e-6
    )


def test_one_db_bandwidth_rejects_a_passband_without_a_red_edge() -> None:
    with pytest.raises(ValueError, match="red 1 dB"):
        gc.one_db_bandwidth_um(3.0, 1.26)


def test_diffuse_acceptance_ratio_behind_an_iris_is_the_same_stopped_gaussian() -> None:
    rho = OPTIMAL_PUPIL_RADIUS_TO_MODE_FIELD_RADIUS_RATIO
    big_w, u, x = 1.0 / rho, 0.48, 0.4525

    def inside(shift: float) -> float:
        return integrate.dblquad(
            lambda ph, r: r
            * np.exp(
                -2.0 * ((r * np.cos(ph) - shift) ** 2 + (r * np.sin(ph)) ** 2) / big_w**2
            ),
            0.0, x, 0.0, 2.0 * math.pi, epsabs=1.0e-13,
        )[0]

    assert float(gc.diffuse_acceptance_ratio(u, iris_fraction=x)) == pytest.approx(
        inside(u * big_w) / inside(0.0), rel=1.0e-8
    )
