"""Tests for nullsim.physics.fringe_tracking primitives.

Mirrors KILO's ``optimal_piston_servo_bandwidth`` derivation (see
``kilo/fringe_tracking.py`` L286-333).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from nullsim.physics.fringe_tracking import (
    fiber_drift_tracking_residual,
    fusion_effective_broadband_rms_m,
    optimal_piston_servo_bandwidth,
    ornstein_uhlenbeck_structure_function_m2,
    photon_kalman_residual_budget,
    photon_limited_setpoint_trim,
    piston_psd_knee_hz,
    piston_structure_function_m2,
    servo_residual_variance_flat_knee,
    temporal_kalman_piston_covariance,
    vibration_residual_rms_nm,
    von_karman_differential_piston_rms_m,
)


def test_optimal_bandwidth_disabled_when_starved() -> None:
    """Zero photon rate or zero visibility disables the servo."""

    assert optimal_piston_servo_bandwidth(
        sigma2_temporal_rad2=0.25,
        f_char_hz=0.7,
        rate_per_sub_hz=0.0,
        visibility=0.9,
    ) == 0.0
    assert optimal_piston_servo_bandwidth(
        sigma2_temporal_rad2=0.25,
        f_char_hz=0.7,
        rate_per_sub_hz=1e6,
        visibility=0.0,
    ) == 0.0


def test_optimal_bandwidth_disabled_for_invalid_pred() -> None:
    assert optimal_piston_servo_bandwidth(
        sigma2_temporal_rad2=0.25,
        f_char_hz=0.7,
        rate_per_sub_hz=1e6,
        visibility=0.9,
        predictive_lag_reduction=0.0,
    ) == 0.0


def test_optimal_bandwidth_matches_closed_form() -> None:
    """``f_opt = [(5/(3 pi)) * sigma2 * f_char^{5/3} * R * V^2 * pred]^{3/8}``."""

    sigma2 = 0.25
    f_char = 0.7
    rate = 1e7
    visibility = 0.9
    pred = 0.5

    coeff = (5.0 / (3.0 * math.pi)) * sigma2 * f_char ** (5.0 / 3.0)
    inner = coeff * rate * visibility ** 2 * pred
    expected = inner ** (3.0 / 8.0)

    f_opt = optimal_piston_servo_bandwidth(
        sigma2_temporal_rad2=sigma2,
        f_char_hz=f_char,
        rate_per_sub_hz=rate,
        visibility=visibility,
        predictive_lag_reduction=pred,
    )
    assert f_opt == pytest.approx(expected, rel=1e-12)


def test_optimal_bandwidth_scales_with_predictive_gain() -> None:
    """KILO docstring: predictor shifts f_opt down by pred^{3/8}."""

    reference = optimal_piston_servo_bandwidth(
        sigma2_temporal_rad2=0.25,
        f_char_hz=0.7,
        rate_per_sub_hz=1e7,
        visibility=0.9,
        predictive_lag_reduction=1.0,
    )
    predicted = optimal_piston_servo_bandwidth(
        sigma2_temporal_rad2=0.25,
        f_char_hz=0.7,
        rate_per_sub_hz=1e7,
        visibility=0.9,
        predictive_lag_reduction=0.0625,
    )
    assert predicted / reference == pytest.approx(0.0625 ** (3.0 / 8.0), rel=1e-12)


def test_optimal_bandwidth_in_kilo_keck_regime() -> None:
    """J=4 Keck-ish inputs put f_opt in the ~30-3000 Hz range."""

    f_opt = optimal_piston_servo_bandwidth(
        sigma2_temporal_rad2=0.25,
        f_char_hz=0.694,
        rate_per_sub_hz=1e7,
        visibility=0.9,
    )
    assert 30.0 < f_opt < 3000.0


def _opd_m_to_rad2_at_500nm(sigma_m: float) -> float:
    return (2.0 * math.pi * sigma_m / 500.0e-9) ** 2


def test_von_karman_differential_piston_point_saturation_limit() -> None:
    """B -> inf, D -> 0: 2 x 2 pi 0.023 r0^-5/3 int f (f^2+L0^-2)^-11/6 df.

    The radial integral is (3/5) L0^(5/3), so sigma^2 = (12 pi/5) 0.023
    (L0/r0)^(5/3) = 0.1734 (L0/r0)^(5/3) rad^2 (Conan et al. 1995). The old
    code returned the Kolmogorov structure function at B = L0,
    6.88 (L0/r0)^(5/3), 39.6x too much variance.
    """

    for r0_m, outer_scale_m in ((0.15, 25.0), (0.1, 60.0)):
        sigma2_rad2 = _opd_m_to_rad2_at_500nm(
            von_karman_differential_piston_rms_m(
                r0_500nm_m=r0_m, outer_scale_m=outer_scale_m
            )
        )
        assert sigma2_rad2 == pytest.approx(
            0.1734 * (outer_scale_m / r0_m) ** (5.0 / 3.0), rel=2e-4
        )
    # A finite baseline far beyond L0 has decorrelated to the same limit.
    far = von_karman_differential_piston_rms_m(
        r0_500nm_m=0.15, outer_scale_m=25.0, baseline_m=2000.0
    )
    assert far == pytest.approx(
        von_karman_differential_piston_rms_m(r0_500nm_m=0.15, outer_scale_m=25.0),
        rel=1e-5,
    )


def test_von_karman_differential_piston_kolmogorov_limit() -> None:
    """B << L0, D -> 0 recovers D_phi(B) = 6.88 (B/r0)^(5/3).

    The outer-scale correction is about -1.5 (B/L0)^(1/3), 0.15% at
    B/L0 = 1e-9; the 0.023 PSD prefactor is 0.44% above the 0.02290 that
    6.88 implies, so the expected ratio is about 1.003.
    """

    for baseline_m in (1.0, 3.0):
        sigma2_rad2 = _opd_m_to_rad2_at_500nm(
            von_karman_differential_piston_rms_m(
                r0_500nm_m=0.15, outer_scale_m=1.0e9, baseline_m=baseline_m
            )
        )
        assert sigma2_rad2 / (6.88 * (baseline_m / 0.15) ** (5.0 / 3.0)) == (
            pytest.approx(1.003, abs=2e-3)
        )


@pytest.mark.parametrize(
    "aperture_diameter_m, expected_um",
    [(0.0, 2.354), (10.0, 1.688), (1.4, 2.292)],
)
def test_von_karman_differential_piston_aperture_filtered_kilo_values(
    aperture_diameter_m: float, expected_um: float
) -> None:
    """r0 = 0.15 m, L0 = 25 m, Keck-Keck B = 85 m: saturated OPD RMS.

    Expected values are from an independent adaptive-quadrature integration
    of the Conan et al. (1995) aperture-filtered spectrum (review
    2026-11-07, Issue 3): points, 10 m primaries, 1.4 m subapertures.
    """

    sigma_m = von_karman_differential_piston_rms_m(
        r0_500nm_m=0.15,
        outer_scale_m=25.0,
        baseline_m=85.0,
        aperture_diameter_m=aperture_diameter_m,
    )
    assert sigma_m * 1.0e6 == pytest.approx(expected_um, abs=1.5e-3)


def test_effective_mode_baseline_matches_structure_function_variance() -> None:
    """B_eff^(5/3) sum c^2 = -sum_{i!=j} c_i c_j r_ij^(5/3) for zero-sum c.

    A pure pair difference returns its separation; an aperture with zero
    coefficient adds nothing (the old (c_i - c_j)^2 weights counted it).
    The three-aperture mode (1, 1, -2) at x = 0, 4, 86 m is a hand
    calculation: -2 [4^(5/3) - 2 * 86^(5/3) - 2 * 82^(5/3)] / 6.
    """

    from nullsim.physics.fringe_tracking import _effective_mode_baseline_m

    positions = np.array([[0.0, 0.0], [4.0, 0.0], [86.0, 0.0]])
    pair = np.array([1.0, 0.0, -1.0]) / math.sqrt(2.0)
    assert _effective_mode_baseline_m(pair, positions) == pytest.approx(86.0)
    tripod = np.array([1.0, 1.0, -2.0])
    expected = (
        -2.0 * (4.0 ** (5 / 3) - 2.0 * 86.0 ** (5 / 3) - 2.0 * 82.0 ** (5 / 3)) / 6.0
    ) ** 0.6
    assert _effective_mode_baseline_m(tripod, positions) == pytest.approx(expected)
    assert _effective_mode_baseline_m(np.ones(3) / math.sqrt(3.0), positions) == 0.0


def test_piston_psd_knee_is_max_of_outer_scale_and_aperture_cutoffs() -> None:
    """Outer-scale and aperture averaging set the flat-PSD knee."""

    assert piston_psd_knee_hz(
        wind_speed_m_s=16.643,
        outer_scale_m=25.0,
        aperture_diameter_m=10.0,
    ) == pytest.approx(16.643 / 25.0, rel=1.0e-6)


def test_servo_residual_flat_knee_17_3_coefficient() -> None:
    """Flat-to-knee / f^(-17/3) PSD integrates to the 7/12 coefficient."""

    var = servo_residual_variance_flat_knee(
        sigma2=1.0,
        f_knee_hz=0.6656,
        f_3db_hz=50.0,
        predictive_gain_variance=1.0,
    )

    assert var == pytest.approx((7.0 / 12.0) * (0.6656 / 50.0) ** 2, rel=1.0e-6)


def test_inter_telescope_residual_end_to_end_number() -> None:
    """1.688 um Keck-Keck open-loop piston at 0.6656 Hz leaves 17.16 nm at 50 Hz.

    sqrt(7/12) * 1688.1 nm * (0.6656 / 50) = 17.163 nm.
    """

    rms_nm = 1.0e9 * math.sqrt(
        servo_residual_variance_flat_knee(
            sigma2=(1.6881e-6) ** 2,
            f_knee_hz=0.6656,
            f_3db_hz=50.0,
            predictive_gain_variance=1.0,
        )
    )

    assert rms_nm == pytest.approx(17.163, rel=2.0e-4)


def test_vibration_residual_lines_only() -> None:
    """Residual line power applies min(1, (f/f_c)^2) per line."""

    rms_nm = vibration_residual_rms_nm(
        line_frequencies_hz=[12, 29, 58, 88, 150, 200],
        line_rms_nm=[30, 40, 25, 20, 10, 10],
        broadband_rms_nm=0.0,
        broadband_max_hz=500.0,
        f_3db_hz=100.0,
    )

    assert rms_nm == pytest.approx(29.454, rel=1.0e-3)


def test_vibration_residual_with_broadband_floor() -> None:
    """Flat broadband vibration floor uses the analytic 0..f_max integral."""

    rms_nm = vibration_residual_rms_nm(
        line_frequencies_hz=[12, 29, 58, 88, 150, 200],
        line_rms_nm=[30, 40, 25, 20, 10, 10],
        broadband_rms_nm=30.0,
        broadband_max_hz=500.0,
        f_3db_hz=100.0,
    )

    assert rms_nm == pytest.approx(40.59, rel=1.0e-3)


def test_vibration_residual_broadband_floor_above_modeled_cutoff() -> None:
    """When f_3db exceeds f_max, the full flat floor scales as f_max^2 / f_c^2."""

    rms_nm = vibration_residual_rms_nm(
        line_frequencies_hz=[],
        line_rms_nm=[],
        broadband_rms_nm=30.0,
        broadband_max_hz=500.0,
        f_3db_hz=1000.0,
    )

    expected_fraction = 500.0**2 / (3.0 * 1000.0**2)
    assert rms_nm == pytest.approx(30.0 * math.sqrt(expected_fraction), rel=1.0e-12)


def test_fusion_effective_broadband_floor() -> None:
    """Accelerometer fusion suppresses only the coherent broadband floor."""

    assert fusion_effective_broadband_rms_m(
        broadband_rms_m=30.0e-9,
        coherent_fraction=0.7,
        suppression=2.5,
    ) == pytest.approx(19.25e-9, rel=1.0e-3)


def test_structure_function_small_tau_matches_analytic() -> None:
    """Flat-to-knee / f^(-17/3) PSD has the pinned small-tau limit."""

    value = piston_structure_function_m2(
        tau_s=1.0e-4,
        atm_sigma2_m2=1.0,
        atm_f_knee_hz=0.6656,
        broadband_sigma2_m2=0.0,
        broadband_max_hz=500.0,
    )

    assert value == pytest.approx(1.020e-7, rel=2.0e-2)


def test_structure_function_saturates_at_twice_variance() -> None:
    """For long lags, the structure function tends to twice the variance."""

    value = piston_structure_function_m2(
        tau_s=1.0e3,
        atm_sigma2_m2=1.0,
        atm_f_knee_hz=0.6656,
        broadband_sigma2_m2=0.0,
        broadband_max_hz=500.0,
    )

    assert value == pytest.approx(2.0, rel=5.0e-2)


def test_photon_kalman_zero_noise_limit_is_latency_floor() -> None:
    """With negligible measurement noise, the residual is the lag floor."""

    result = photon_kalman_residual_budget(
        atm_sigma2_m2=(14.81e-6) ** 2,
        atm_f_knee_hz=0.6656,
        broadband_sigma2_m2=0.0,
        broadband_max_hz=500.0,
        tracked_line_count=0,
        line_tracking_floor_m=0.0,
        crlb_m_sqrt_s=1.0e-18,
        latency_s=5.0e-5,
    )
    expected = (
        piston_structure_function_m2(
            tau_s=5.0e-5,
            atm_sigma2_m2=(14.81e-6) ** 2,
            atm_f_knee_hz=0.6656,
            broadband_sigma2_m2=0.0,
            broadband_max_hz=500.0,
        )
        / 2.0
    )

    assert result.total_m2 == pytest.approx(expected, rel=1.0e-2)


def test_photon_kalman_j4_defaults_land_in_band() -> None:
    """J=4-like defaults land near the analytic Phase B residual estimate."""

    result = photon_kalman_residual_budget(
        atm_sigma2_m2=(14.81e-6) ** 2,
        atm_f_knee_hz=0.6656,
        broadband_sigma2_m2=(19.25e-9) ** 2,
        broadband_max_hz=500.0,
        tracked_line_count=6,
        line_tracking_floor_m=2.0e-9,
        crlb_m_sqrt_s=1.29e-10,
        latency_s=5.0e-5,
    )

    assert 10.0e-9 < math.sqrt(result.total_m2) < 16.0e-9
    assert 5.0e-5 < result.window_s < 5.0e-4
    assert result.f_3db_equiv_hz == pytest.approx(
        1.0 / (2.0 * (result.window_s + 5.0e-5)),
        rel=1.0e-9,
    )


def test_ornstein_uhlenbeck_structure_function_limits() -> None:
    """D(T) = 2 sigma^2 (1 - exp(-T/tau)): linear at short lag, 2 sigma^2 at long."""

    sigma2 = (50.0e-9) ** 2

    def d(tau_s: float) -> float:
        return ornstein_uhlenbeck_structure_function_m2(
            tau_s=tau_s, sigma2_m2=sigma2, correlation_time_s=1.0
        )

    assert d(0.0) == 0.0
    assert d(1.0e-6) == pytest.approx(2.0 * sigma2 * 1.0e-6, rel=1.0e-6)
    assert d(1.0) == pytest.approx(2.0 * sigma2 * (1.0 - math.exp(-1.0)), rel=1.0e-12)
    assert d(1.0e3) == pytest.approx(2.0 * sigma2, rel=1.0e-12)


def test_piston_structure_function_adds_ornstein_uhlenbeck_term() -> None:
    """The fiber OU term adds to D(tau); zero variance leaves it untouched."""

    base = dict(
        tau_s=3.0e-3,
        atm_sigma2_m2=(1.688e-6) ** 2,
        atm_f_knee_hz=0.6656,
        broadband_sigma2_m2=(19.25e-9) ** 2,
        broadband_max_hz=500.0,
    )
    without = piston_structure_function_m2(**base)

    assert piston_structure_function_m2(**base, ou_sigma2_m2=0.0) == without
    assert piston_structure_function_m2(
        **base, ou_sigma2_m2=(50.0e-9) ** 2, ou_correlation_time_s=0.01
    ) == pytest.approx(
        without
        + ornstein_uhlenbeck_structure_function_m2(
            tau_s=3.0e-3, sigma2_m2=(50.0e-9) ** 2, correlation_time_s=0.01
        ),
        rel=1.0e-12,
    )


def test_photon_kalman_budget_unchanged_when_fiber_term_off() -> None:
    """Default-off OU arguments reproduce the existing budget exactly."""

    args = dict(
        atm_sigma2_m2=(14.81e-6) ** 2,
        atm_f_knee_hz=0.6656,
        broadband_sigma2_m2=(19.25e-9) ** 2,
        broadband_max_hz=500.0,
        tracked_line_count=6,
        line_tracking_floor_m=2.0e-9,
        crlb_m_sqrt_s=1.29e-10,
        latency_s=5.0e-5,
    )

    assert photon_kalman_residual_budget(**args) == photon_kalman_residual_budget(
        **args, ou_sigma2_m2=0.0, ou_correlation_time_s=0.01
    )


def test_fiber_drift_residual_slow_drift_limit() -> None:
    """tau_c >> T: optimum T = c sqrt(tau_c) / sigma.

    The residual there is 2 c sigma / sqrt(tau_c) + sigma^2 L / tau_c.
    """

    crlb, sigma, tau_c, latency = 1.29e-10, 50.0e-9, 1.0, 5.0e-5
    result = fiber_drift_tracking_residual(
        sigma2_m2=sigma**2,
        correlation_time_s=tau_c,
        crlb_m_sqrt_s=crlb,
        latency_s=latency,
    )

    assert result.window_s == pytest.approx(crlb * math.sqrt(tau_c) / sigma, rel=5.0e-2)
    assert result.total_m2 == pytest.approx(
        2.0 * crlb * sigma / math.sqrt(tau_c) + sigma**2 * latency / tau_c,
        rel=5.0e-3,
    )
    assert result.estimation_m2 == pytest.approx(result.prediction_m2, rel=0.1)


def test_fiber_drift_residual_fast_drift_is_open_loop() -> None:
    """tau_c shorter than the latency: the drift is white and stays uncorrected."""

    sigma2 = (50.0e-9) ** 2
    result = fiber_drift_tracking_residual(
        sigma2_m2=sigma2,
        correlation_time_s=1.0e-6,
        crlb_m_sqrt_s=1.29e-10,
        latency_s=5.0e-5,
    )

    assert result.total_m2 == sigma2
    assert result.estimation_m2 == 0.0
    assert result.f_3db_equiv_hz == 0.0


def test_fiber_drift_residual_zero_when_off() -> None:
    """No fiber drift leaves no residual and spends no estimation noise."""

    result = fiber_drift_tracking_residual(
        sigma2_m2=0.0,
        correlation_time_s=1.0,
        crlb_m_sqrt_s=1.29e-10,
        latency_s=5.0e-5,
    )

    assert result.total_m2 == 0.0
    assert result.estimation_m2 == 0.0


@pytest.mark.parametrize("bad", [-1.0e-15, math.nan, math.inf])
def test_ornstein_uhlenbeck_variance_is_validated_not_treated_as_off(bad: float) -> None:
    """A negative or non-finite OU variance raises instead of disabling the term."""

    with pytest.raises(ValueError, match="Ornstein-Uhlenbeck variance"):
        piston_structure_function_m2(
            tau_s=0.0,
            atm_sigma2_m2=0.0,
            atm_f_knee_hz=0.0,
            broadband_sigma2_m2=0.0,
            broadband_max_hz=0.0,
            ou_sigma2_m2=bad,
        )
    with pytest.raises(ValueError, match="Ornstein-Uhlenbeck variance"):
        fiber_drift_tracking_residual(
            sigma2_m2=bad,
            correlation_time_s=1.0,
            crlb_m_sqrt_s=1.29e-10,
            latency_s=5.0e-5,
        )
    with pytest.raises(ValueError, match="correlation time"):
        fiber_drift_tracking_residual(
            sigma2_m2=1.0e-15,
            correlation_time_s=bad,
            crlb_m_sqrt_s=1.29e-10,
            latency_s=5.0e-5,
        )


def test_temporal_kalman_covariance_uses_slow_long_baseline_modes() -> None:
    """Long-baseline modes decorrelate more slowly than intra-pupil modes."""

    measurement_nm2 = np.diag([0.0, 1.0, 1.0])
    measurement = measurement_nm2 * 1.0e-18
    # Mode 1 compares the close pair. Mode 2 compares the pair to the far
    # aperture, so the effective Conan/Di Folco baseline should be larger and
    # the AR(1) correlation coefficient should be closer to one.
    positions = np.array(
        [
            [0.0, 0.0],
            [4.0, 0.0],
            [86.0, 0.0],
        ],
        dtype=np.float64,
    )

    result = temporal_kalman_piston_covariance(
        measurement_covariance_m2=measurement,
        positions_m=positions,
        prior_rms_m=10.0e-9,
        sample_time_s=0.04,
        wind_speed_m_s=10.0,
        subaperture_diameter_m=4.0,
        residual_kind="posterior",
    )

    assert result.selected_covariance_m2.shape == (3, 3)
    assert result.mode_baseline_m[2] > result.mode_baseline_m[1]
    assert result.mode_ar1_rho[2] > result.mode_ar1_rho[1]
    posterior_std_nm = np.sqrt(result.mode_posterior_variance_m2) * 1.0e9
    assert posterior_std_nm[1] < 1.0
    assert posterior_std_nm[2] < 1.0


def test_temporal_kalman_one_step_prediction_is_not_overconfident() -> None:
    """One-step prediction includes process evolution after the measurement."""

    measurement = np.diag([0.0, 1.0, 1.0]) * 1.0e-18
    positions = np.array([[0.0, 0.0], [4.0, 0.0], [86.0, 0.0]], dtype=np.float64)

    posterior = temporal_kalman_piston_covariance(
        measurement_covariance_m2=measurement,
        positions_m=positions,
        prior_rms_m=10.0e-9,
        sample_time_s=0.04,
        wind_speed_m_s=10.0,
        subaperture_diameter_m=4.0,
        residual_kind="posterior",
    )
    prediction = temporal_kalman_piston_covariance(
        measurement_covariance_m2=measurement,
        positions_m=positions,
        prior_rms_m=10.0e-9,
        sample_time_s=0.04,
        wind_speed_m_s=10.0,
        subaperture_diameter_m=4.0,
        residual_kind="one_step_prediction",
    )

    assert np.trace(prediction.selected_covariance_m2) > np.trace(
        posterior.selected_covariance_m2
    )


def test_temporal_kalman_unobserved_mode_carries_full_process_variance() -> None:
    """An unobserved (zero-eigenvalue) mode with a real baseline must carry the
    full one-step process variance in its prediction, not zero.

    Regression for the guard that skipped ``evals[index] <= 0`` modes: a mode
    the bright ports cannot sense is uncorrected, so its predicted residual is
    the full process variance ``prior_variance * (1 - rho^2)``. Only the common
    piston (zero baseline) is legitimately excluded.
    """

    # Mode 0 (the zero-eigenvalue eigenvector e0) is unsensed but is a real
    # differential mode with a nonzero aperture baseline.
    measurement = np.diag([0.0, 1.0, 1.0]) * 1.0e-18
    positions = np.array([[0.0, 0.0], [4.0, 0.0], [86.0, 0.0]], dtype=np.float64)
    prior_rms_m = 10.0e-9

    result = temporal_kalman_piston_covariance(
        measurement_covariance_m2=measurement,
        positions_m=positions,
        prior_rms_m=prior_rms_m,
        sample_time_s=0.04,
        wind_speed_m_s=10.0,
        subaperture_diameter_m=4.0,
        residual_kind="one_step_prediction",
    )

    assert result.mode_measurement_variance_m2[0] == 0.0
    assert result.mode_baseline_m[0] > 0.0
    rho0 = result.mode_ar1_rho[0]
    expected_q = (prior_rms_m**2) * (1.0 - rho0**2)
    assert result.mode_prediction_variance_m2[0] == pytest.approx(expected_q, rel=1.0e-9)
    assert result.mode_prediction_variance_m2[0] > 0.0
    # The measurement update is vacuous for an unobserved mode.
    assert result.mode_posterior_variance_m2[0] == 0.0


def test_setpoint_trim_optimum_matches_j4_hand_derivation():
    """Pin against the 2026-06-10 hand derivation at the kilo_keck_6 J=4 point.

    S=5.15e8 cps, N_f=1.83e-5, f_trim=1 Hz, n=12, lambda=1.25 um:
    dwell = 1/24 s, k = sqrt(N_f/(S*dwell))/(sqrt2*G) = 2.612e-6,
    A_opt = (2n k^2)^(1/4) = 3.577e-3 rad (0.712 nm amplitude, 0.503 nm RMS),
    delta = k/A = 0.1453 nm per mode, total leakage G A^2 = 3.20e-6 with
    equal dither/bias partition.
    """
    out = photon_limited_setpoint_trim(
        stellar_rate_hz=5.15e8,
        dark_floor_null=1.83e-5,
        trim_loop_bandwidth_hz=1.0,
        n_trim_modes=12,
        wavelength_m=1.25e-6,
    )
    assert out.dither_amplitude_rad == pytest.approx(3.577e-3, rel=2e-3)
    assert out.dither_rms_nm == pytest.approx(0.503, rel=2e-3)
    assert out.setpoint_residual_nm_per_mode == pytest.approx(0.1453, rel=2e-3)
    assert out.total_leakage == pytest.approx(3.20e-6, rel=2e-3)
    assert out.dither_leakage == pytest.approx(out.bias_leakage, rel=1e-9)


def test_setpoint_trim_scales_with_flux_and_trim_bandwidth():
    """L_min = G sqrt(2n) k with k ~ sqrt(f_trim/S): total ~ 1/sqrt(S), ~ sqrt(f)."""
    kwargs = dict(
        stellar_rate_hz=5.15e8,
        dark_floor_null=1.83e-5,
        trim_loop_bandwidth_hz=1.0,
        n_trim_modes=12,
        wavelength_m=1.25e-6,
    )
    base = photon_limited_setpoint_trim(**kwargs)
    faint = photon_limited_setpoint_trim(**{**kwargs, "stellar_rate_hz": 5.15e8 / 40.0})
    assert faint.total_leakage == pytest.approx(
        base.total_leakage * math.sqrt(40.0), rel=1e-9
    )
    slow = photon_limited_setpoint_trim(
        **{**kwargs, "trim_loop_bandwidth_hz": 0.1}
    )
    assert slow.total_leakage == pytest.approx(
        base.total_leakage * math.sqrt(0.1), rel=1e-9
    )


def test_setpoint_trim_zero_floor_returns_zero_budget():
    out = photon_limited_setpoint_trim(
        stellar_rate_hz=5.15e8,
        dark_floor_null=0.0,
        trim_loop_bandwidth_hz=1.0,
        n_trim_modes=12,
        wavelength_m=1.25e-6,
    )
    assert out.total_leakage == 0.0
    assert out.dither_amplitude_rad == 0.0


def test_fiber_drift_kalman_bucy_riccati_and_delay_pins() -> None:
    """Exact delayed continuous-time OU Kalman-Bucy residual beats boxcar
    and pins steady-state Riccati P_0 and delayed P(Delta)."""

    from nullsim.physics.fringe_tracking import (
        fiber_drift_kalman_bucy_residual,
        fiber_drift_tracking_residual,
    )

    # KILO J=4 nominal fiber scale: sigma_f=50 nm, tau_f=1 s, s_1s=0.1414 nm*sqrt(s)
    sigma_f = 50.0e-9
    tau_f = 1.0
    s_1s = 0.1414e-9
    delay = 5.0e-5

    kb_zero = fiber_drift_kalman_bucy_residual(
        sigma2_m2=sigma_f**2,
        correlation_time_s=tau_f,
        crlb_m_sqrt_s=s_1s,
        latency_s=0.0,
    )
    kb_del = fiber_drift_kalman_bucy_residual(
        sigma2_m2=sigma_f**2,
        correlation_time_s=tau_f,
        crlb_m_sqrt_s=s_1s,
        latency_s=delay,
    )
    box = fiber_drift_tracking_residual(
        sigma2_m2=sigma_f**2,
        correlation_time_s=tau_f,
        crlb_m_sqrt_s=s_1s,
        latency_s=delay,
    )

    # Analytic Riccati: P0 = R/tau * (sqrt(1 + 2*sigma_f^2*tau / R) - 1)
    r_meas = s_1s**2
    p0_exact = (r_meas / tau_f) * (math.sqrt(1.0 + 2.0 * sigma_f**2 * tau_f / r_meas) - 1.0)
    assert kb_zero.total_m2 == pytest.approx(p0_exact, rel=1.0e-12, abs=0.0)
    assert kb_del.estimation_m2 == pytest.approx(
        math.exp(-2.0 * delay / tau_f) * p0_exact, rel=1.0e-12, abs=0.0
    )
    assert kb_del.prediction_m2 == pytest.approx(
        sigma_f**2 * (1.0 - math.exp(-2.0 * delay / tau_f)), rel=1.0e-12, abs=0.0
    )
    assert kb_del.total_m2 > kb_zero.total_m2
    assert kb_del.total_m2 < box.total_m2
    # Exact delayed OU autocovariance integral gives f_eff -> (a/4) coth(a d / 2)
    # as measurement noise vanishes, and a_cl / 4 at zero delay.
    kb_tiny = fiber_drift_kalman_bucy_residual(
        sigma2_m2=sigma_f**2,
        correlation_time_s=tau_f,
        crlb_m_sqrt_s=1.0e-18,
        latency_s=delay,
    )
    kb_zero_c = fiber_drift_kalman_bucy_residual(
        sigma2_m2=sigma_f**2,
        correlation_time_s=tau_f,
        crlb_m_sqrt_s=0.0,
        latency_s=delay,
    )
    exact_zero_c_hz = (1.0 / (4.0 * tau_f)) / math.tanh(delay / (2.0 * tau_f))
    assert kb_tiny.f_3db_equiv_hz <= kb_zero_c.f_3db_equiv_hz == pytest.approx(
        exact_zero_c_hz, rel=1.0e-12, abs=0.0
    )
    # Zero-delay exponential error autocorrelation gives f_eff = a_cl / 4.
    a_cl = math.sqrt(1.0 + 2.0 * sigma_f**2 * tau_f / r_meas) / tau_f
    assert kb_zero.f_3db_equiv_hz == pytest.approx(a_cl / 4.0, rel=1.0e-12, abs=0.0)
    # Delayed OU benchmark (100 nm RMS, 1 s tau_c, 1 ms delay, 0.1 nm sqrt(s)) -> 250.0001 Hz.
    kb_ref = fiber_drift_kalman_bucy_residual(
        sigma2_m2=(100.0e-9) ** 2,
        correlation_time_s=1.0,
        crlb_m_sqrt_s=0.1e-9,
        latency_s=1.0e-3,
    )
    assert kb_ref.f_3db_equiv_hz == pytest.approx(250.000104, rel=1.0e-5, abs=0.0)


def test_projected_within_telescope_covariance_has_zero_telescope_mean() -> None:
    """Projected within-telescope covariance is rank (N-1) per telescope
    with zero common-mode variance and trace sigma^2 * (N-1)/N * N."""

    from nullsim.physics.fringe_tracking import projected_within_telescope_covariance_m2

    sigma = 2.0e-9
    cov = projected_within_telescope_covariance_m2(
        mode_variance_m2=sigma**2,
        telescope_indices=[0] * 6 + [1] * 6,
    )
    assert cov.shape == (12, 12)
    # Telescope mean vectors lie in the exact null space.
    v0 = np.array([1.0] * 6 + [0.0] * 6)
    v1 = np.array([0.0] * 6 + [1.0] * 6)
    assert float(v0 @ cov @ v0) == pytest.approx(0.0, abs=1.0e-30)
    assert float(v1 @ cov @ v1) == pytest.approx(0.0, abs=1.0e-30)
    # Cross-telescope blocks are identically zero.
    np.testing.assert_allclose(cov[:6, 6:], 0.0, atol=1.0e-30)
    # Diagonal entries are sigma^2 * (5/6).
    np.testing.assert_allclose(np.diag(cov), sigma**2 * (5.0 / 6.0), rtol=1.0e-12)


def test_delayed_ou_quadratic_bandwidth_matches_triangle_and_exponential_limits() -> None:
    """Quadratic bandwidth gives 3/(4d) in the latency-dominated triangle limit
    and f_j + f_k in the zero-delay exponential limit (#45)."""

    from nullsim.physics.fringe_tracking import (
        delayed_ou_quadratic_bandwidth_matrix_hz,
    )

    # Bright latency-dominated limit (d = 1 ms): linear = 500 Hz, quadratic = 750 Hz.
    bw_lat = delayed_ou_quadratic_bandwidth_matrix_hz(
        sigma2_m2=np.array([(100.0e-9) ** 2]),
        p0_m2=np.array([0.0]),
        a_s_inv=np.array([1.0]),
        a_cl_s_inv=np.array([math.inf]),
        latency_s=np.array([1.0e-3]),
    )
    assert bw_lat[0, 0] == pytest.approx(750.0, rel=1.0e-4)

    # Zero-delay exponential limit: f_jk = (a_cl_j + a_cl_k) / 4 = f_j + f_k.
    bw_exp = delayed_ou_quadratic_bandwidth_matrix_hz(
        sigma2_m2=np.array([1.0, 1.0]),
        p0_m2=np.array([0.5, 0.25]),
        a_s_inv=np.array([1.0, 1.0]),
        a_cl_s_inv=np.array([40.0, 120.0]),
        latency_s=np.array([0.0, 0.0]),
    )
    np.testing.assert_allclose(
        bw_exp, np.array([[20.0, 40.0], [40.0, 60.0]]), rtol=1.0e-12,
    )


def test_fiber_drift_kalman_bucy_metrology_residual_limits() -> None:
    """A 3 nm metrology residual at a 10 Hz averaging bandwidth, modeled as an
    OU with tau = 1/(4 f): the tracked variance rises monotonically with the
    CRLB, never exceeds sigma^2, follows sqrt(2 a) sigma c + 2 a sigma^2 d when
    bright, and returns sigma^2 at f = 10 Hz when the tracker is blind."""

    from nullsim.physics.fringe_tracking import fiber_drift_kalman_bucy_residual

    sigma2 = (3.0e-9) ** 2
    bandwidth_hz = 10.0
    tau = 1.0 / (4.0 * bandwidth_hz)
    latency = 5.0e-5
    crlbs = np.logspace(-14, -7, 29)
    totals = np.array(
        [
            fiber_drift_kalman_bucy_residual(
                sigma2_m2=sigma2, correlation_time_s=tau, crlb_m_sqrt_s=c, latency_s=latency
            ).total_m2
            for c in crlbs
        ]
    )
    assert np.all(np.diff(totals) >= 0.0)
    assert np.all(totals <= sigma2)

    a = 1.0 / tau
    c = 1.0e-13
    bright = fiber_drift_kalman_bucy_residual(
        sigma2_m2=sigma2, correlation_time_s=tau, crlb_m_sqrt_s=c, latency_s=latency
    )
    # Photon term linear in the CRLB plus the drift over the latency,
    # sigma^2 (1 - exp(-2 a d)); the linearized 2 a sigma^2 d is 0.2% high here.
    asymptote = math.sqrt(2.0 * a * sigma2) * c - sigma2 * math.expm1(-2.0 * a * latency)
    assert bright.total_m2 == pytest.approx(asymptote, rel=1.0e-3, abs=0.0)

    blind = fiber_drift_kalman_bucy_residual(
        sigma2_m2=sigma2, correlation_time_s=tau, crlb_m_sqrt_s=1.0e-3, latency_s=latency
    )
    assert blind.total_m2 == pytest.approx(sigma2, rel=1.0e-9, abs=0.0)
    assert blind.f_3db_equiv_hz == pytest.approx(bandwidth_hz, rel=1.0e-6)


def _ou_psd(f: np.ndarray, sigma2: float, tau: float) -> np.ndarray:
    return 4.0 * sigma2 * tau / (1.0 + (2.0 * math.pi * f * tau) ** 2)


@pytest.mark.parametrize("noise_density", [1.0e-6, 1.0e-2, 1.0])
def test_causal_wiener_mmse_matches_kalman_bucy_for_ou(noise_density: float) -> None:
    """Yovits-Jackson with one-sided densities reproduces the exact Kalman-Bucy
    steady state of an OU process: q = 2 sigma^2 / tau, two-sided R = N / 2,
    P = (R / tau) (sqrt(1 + q tau^2 / R) - 1), which tends to
    sqrt(sigma^2 N / tau) at high SNR."""

    from nullsim.physics.fringe_tracking import causal_wiener_mmse

    sigma2, tau = 17.8, 0.52
    f = np.geomspace(1.0e-7, 1.0e8, 40_000)
    r = noise_density / 2.0
    exact = (r / tau) * (math.sqrt(1.0 + (2.0 * sigma2 / tau) * tau**2 / r) - 1.0)
    assert causal_wiener_mmse(f, _ou_psd(f, sigma2, tau), noise_density) == pytest.approx(
        exact, rel=2e-3
    )
    if noise_density == 1.0e-6:
        assert exact == pytest.approx(math.sqrt(sigma2 * noise_density / tau), rel=1e-3)


def test_causal_wiener_mmse_tends_to_the_prior_without_information() -> None:
    from nullsim.physics.fringe_tracking import causal_wiener_mmse

    f = np.geomspace(1.0e-7, 1.0e8, 40_000)
    psd = _ou_psd(f, 17.8, 0.52)
    assert causal_wiener_mmse(f, psd, 1.0e12) == pytest.approx(17.8, rel=1e-3)


def test_causal_wiener_covariance_decouples_noise_eigenmodes_and_drops_common_piston() -> None:
    """Independent identical pistons: each differential noise eigenmode gets
    the scalar MMSE at its density; the common piston never enters."""

    from nullsim.physics.fringe_observability import differential_piston_basis
    from nullsim.physics.fringe_tracking import (
        causal_wiener_mmse,
        causal_wiener_piston_covariance,
    )

    rng = np.random.default_rng(3)
    n = 5
    basis = differential_piston_basis(n)
    a = rng.normal(size=(n - 1, n - 1))
    coordinate_noise = a @ a.T * 1.0e-3
    noise = basis @ coordinate_noise @ basis.T  # common piston unobserved
    f = np.geomspace(1.0e-7, 1.0e8, 20_000)
    psd = _ou_psd(f, 17.8, 0.52)

    result = causal_wiener_piston_covariance(
        noise_density_m2_per_hz=noise,
        differential_basis=basis,
        frequency_hz=f,
        psd_m2_per_hz=psd,
    )
    ones = np.ones(n) / math.sqrt(n)
    assert ones @ result.covariance_m2 @ ones == pytest.approx(0.0, abs=1e-12)
    evals, evecs = np.linalg.eigh(coordinate_noise)
    for value, vector in zip(evals, evecs.T, strict=True):
        mode = basis @ vector
        assert mode @ result.covariance_m2 @ mode == pytest.approx(
            causal_wiener_mmse(f, psd, value), rel=1e-9
        )


def test_causal_wiener_bandwidth_matches_the_delayed_ou_kalman_bucy_limit() -> None:
    """Review case: unit variance, tau = 1 s, N = 0.01 one-sided. The causal
    error is OU at a_cl = sqrt(401) /s, bandwidth a_cl / 4 = 5.00625 Hz; the
    non-causal smoother's DC density would give 9.536 Hz."""

    from nullsim.physics.fringe_tracking import (
        causal_wiener_dc_error_density,
        causal_wiener_mmse,
        fiber_drift_kalman_bucy_residual,
    )

    sigma2, tau, n = 1.0, 1.0, 0.01
    f = np.geomspace(1.0e-8, 1.0e9, 60_000)
    psd = _ou_psd(f, sigma2, tau)
    bandwidth = causal_wiener_mmse(f, psd, n) / causal_wiener_dc_error_density(
        4.0 * sigma2 * tau, n
    )
    reference = fiber_drift_kalman_bucy_residual(
        sigma2_m2=sigma2, correlation_time_s=tau, crlb_m_sqrt_s=math.sqrt(n / 2.0), latency_s=0.0
    ).f_3db_equiv_hz
    assert reference == pytest.approx(math.sqrt(401.0) / 4.0, rel=1e-9)
    assert bandwidth == pytest.approx(reference, rel=2e-3)
