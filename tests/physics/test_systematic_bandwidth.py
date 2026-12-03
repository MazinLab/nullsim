"""Tests for ``physics.systematic_bandwidth``.

The bandwidth blend weights each process by its share of the band leakage
variance (review 2026-11-07 row 27), not by its input variance. The drift
primitives follow ``tests/physics/notes/leakage_drift.md``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from nullsim.physics.realized_null import realized_null_depth_mc
from scipy.integrate import dblquad

from nullsim.physics.systematic_bandwidth import (
    effective_systematic_bandwidth_hz,
    integration_time_for_snr_with_drift,
    leakage_drift_variance,
    ou_mean_variance_factor,
)


def test_collapses_to_f_piston_when_piston_dominates() -> None:
    f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=1e-12,
        amplitude_leakage_variance=0.0,
        f_piston_hz=100.0,
        f_amp_hz=5000.0,
    )
    assert f_eff == pytest.approx(100.0, rel=1.0e-12)


def test_collapses_to_f_amp_when_scintillation_dominates() -> None:
    f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=0.0,
        amplitude_leakage_variance=1e-12,
        f_piston_hz=100.0,
        f_amp_hz=5000.0,
    )
    assert f_eff == pytest.approx(5000.0, rel=1.0e-12)


def test_blend_formula_matches_harmonic_weighting() -> None:
    """1/f_eff = w_phi/f_piston + w_I/f_amp with leakage-variance weights."""

    v_phi, v_I = 3.0e-13, 1.0e-13
    f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=v_phi,
        amplitude_leakage_variance=v_I,
        f_piston_hz=100.0,
        f_amp_hz=5000.0,
    )
    assert f_eff == pytest.approx(1.0 / (0.75 / 100.0 + 0.25 / 5000.0), rel=1e-12)


def test_fiber_leg_enters_harmonic_blend_at_its_own_bandwidth() -> None:
    """The per-mode fiber residual is a third leg: 1/f_eff = sum_i w_i / f_i.

    Bandwidths are the reviewer's kilo_keck_6 case: common loop 2313 Hz,
    fiber loop 174 Hz. A zero fiber variance reproduces the two-leg blend.
    """

    two_leg = dict(
        piston_leakage_variance=1.0e-13,
        amplitude_leakage_variance=1.0e-13,
        f_piston_hz=2313.0,
        f_amp_hz=5000.0,
    )
    f_eff = effective_systematic_bandwidth_hz(
        **two_leg, fiber_leakage_variance=2.0e-13, f_fiber_hz=174.0
    )

    assert f_eff == pytest.approx(
        1.0 / ((1.0 / 2313.0 + 1.0 / 5000.0 + 2.0 / 174.0) / 4.0), rel=1e-12
    )
    assert effective_systematic_bandwidth_hz(
        **two_leg, fiber_leakage_variance=0.0
    ) == effective_systematic_bandwidth_hz(**two_leg)
    with pytest.raises(ValueError, match="f_fiber_hz"):
        effective_systematic_bandwidth_hz(**two_leg, fiber_leakage_variance=1e-13)


def test_fiber_only_leakage_returns_fiber_bandwidth() -> None:
    """Review repro: with only the fiber leg active the blend is f_fiber, not
    the max-bandwidth fallback (it returned 5000 Hz)."""

    f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=0.0,
        amplitude_leakage_variance=0.0,
        f_piston_hz=2313.0,
        f_amp_hz=5000.0,
        fiber_leakage_variance=2.0e-13,
        f_fiber_hz=174.0,
    )
    assert f_eff == pytest.approx(174.0, rel=1e-12)


def test_zero_variance_falls_back_to_max_bandwidth() -> None:
    f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=0.0,
        amplitude_leakage_variance=0.0,
        f_piston_hz=100.0,
        f_amp_hz=5000.0,
    )
    assert f_eff == pytest.approx(5000.0, rel=1.0e-12)


def test_negative_variance_raises() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        effective_systematic_bandwidth_hz(
            piston_leakage_variance=-1.0,
            amplitude_leakage_variance=0.0,
            f_piston_hz=100.0,
            f_amp_hz=5000.0,
        )


def test_equal_input_variances_give_unequal_leakage_weights() -> None:
    """Row 27 regression on a Bracewell pair in the quadratic regime.

    With equal input RMS sigma for piston phase and fractional intensity,
    the leakage is Delta phi^2 / 4 for piston (Delta phi ~ N(0, 2 sigma^2))
    and Delta a^2 / 4 for amplitude (Delta a ~ N(0, sigma^2 / 2)), so the
    leakage variances are 2 (sigma^2/2)^2 and 2 (sigma^2/8)^2: piston
    carries 16/17 of the variance, not the 1/2 input weighting gives.
    """

    combiner = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    wavelength_m = 1.25e-6
    sigma = 1.0e-3
    common = dict(
        u_stack=combiner[:, :, np.newaxis],
        stellar_field=np.ones(2, dtype=np.complex128),
        dark_indices=np.array([1]),
        wavelengths_m=np.array([wavelength_m]),
        n_realizations_per_azimuth=40_000,
        seed=3,
    )
    piston = realized_null_depth_mc(
        ao_piston_opd_rms_per_sub_m=sigma * wavelength_m / (2.0 * math.pi), **common,
    )
    amplitude = realized_null_depth_mc(
        ao_piston_opd_rms_per_sub_m=0.0, scintillation_index_per_sub=sigma, **common,
    )
    v_phi = piston.null_fluctuation_rms**2
    v_I = amplitude.null_fluctuation_rms**2
    assert v_phi == pytest.approx(2.0 * (sigma**2 / 2.0) ** 2, rel=0.05)
    assert v_I == pytest.approx(2.0 * (sigma**2 / 8.0) ** 2, rel=0.05)

    f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=v_phi,
        amplitude_leakage_variance=v_I,
        f_piston_hz=100.0,
        f_amp_hz=5000.0,
    )
    leakage_weighted = 1.0 / ((16.0 / 17.0) / 100.0 + (1.0 / 17.0) / 5000.0)
    input_weighted = 1.0 / (0.5 / 100.0 + 0.5 / 5000.0)
    assert f_eff == pytest.approx(leakage_weighted, rel=0.01)
    assert f_eff < 0.6 * input_weighted


def test_ou_mean_variance_factor_is_coherent_for_short_integrations() -> None:
    tau = 600.0
    for t in (0.0, 1.0e-3, 0.6, 6.0):
        x = t / tau
        assert ou_mean_variance_factor(t, tau) == pytest.approx(
            1.0 - x / 3.0 + x * x / 12.0 - x**3 / 60.0, rel=1.0e-9
        )


def test_ou_mean_variance_factor_averages_down_for_long_integrations() -> None:
    tau = 60.0
    t = 1.0e6
    assert ou_mean_variance_factor(t, tau) == pytest.approx(
        2.0 * tau / t * (1.0 - tau / t), rel=1.0e-12
    )


def test_ou_mean_variance_factor_is_continuous_across_series_switch() -> None:
    below = ou_mean_variance_factor(1.0e-3 * (1.0 - 1.0e-9), 1.0)
    above = ou_mean_variance_factor(1.0e-3 * (1.0 + 1.0e-9), 1.0)
    assert above == pytest.approx(below, rel=1.0e-13)


def test_ou_mean_variance_factor_decreases_monotonically() -> None:
    g = ou_mean_variance_factor(np.logspace(-6, 6, 2001), 1.0)
    assert np.all(np.diff(g) < 0.0)
    assert g[0] <= 1.0


def test_ou_mean_variance_factor_matches_double_integral_of_autocovariance() -> None:
    tau = 300.0
    for t in (3.0, 300.0, 9000.0):
        # The kernel has a kink on the diagonal; integrate the smooth triangle
        # s2 < s1 and double it.
        half, _ = dblquad(
            lambda s2, s1: math.exp(-(s1 - s2) / tau),
            0.0, t, 0.0, lambda s1: s1,
            epsabs=0.0, epsrel=1.0e-11,
        )
        assert ou_mean_variance_factor(t, tau) == pytest.approx(
            2.0 * half / t**2, rel=1.0e-9
        )


def test_ou_mean_variance_factor_infinite_tau_is_frozen() -> None:
    assert ou_mean_variance_factor(3600.0, math.inf) == 1.0


def test_leakage_drift_variance_scales_as_amplitude_squared_times_g() -> None:
    v = leakage_drift_variance(
        drift_fraction=0.02,
        leakage_rate_hz=500.0,
        integration_time_s=1800.0,
        correlation_time_s=600.0,
    )
    assert v == pytest.approx(
        (0.02 * 500.0 * 1800.0) ** 2 * ou_mean_variance_factor(1800.0, 600.0),
        rel=1.0e-14,
    )
    assert leakage_drift_variance(
        drift_fraction=0.0,
        leakage_rate_hz=500.0,
        integration_time_s=1800.0,
        correlation_time_s=600.0,
    ) == 0.0


def _snr(t: float, *, s: float, w: float, a: float, d: float, tau: float) -> float:
    return s * t / math.sqrt(
        w * t + (a * t) ** 2 + (d * t) ** 2 * ou_mean_variance_factor(t, tau)
    )


@pytest.mark.parametrize("tau", [10.0, 600.0, 3600.0])
@pytest.mark.parametrize("a", [0.0, 0.01])
def test_drift_time_solve_reproduces_target_snr(tau: float, a: float) -> None:
    kw = dict(s=0.5, w=40.0, a=a, d=0.05)
    t = integration_time_for_snr_with_drift(
        target_snr=5.0,
        signal_rate_hz=kw["s"],
        white_variance_rate_hz=kw["w"],
        static_amplitude_hz=kw["a"],
        drift_amplitude_hz=kw["d"],
        correlation_time_s=tau,
    )
    assert _snr(t, tau=tau, **kw) == pytest.approx(5.0, rel=1.0e-10)
    drift_free = 40.0 / ((0.5 / 5.0) ** 2 - a * a)
    assert t > drift_free


def test_drift_time_solve_without_drift_is_closed_form() -> None:
    t = integration_time_for_snr_with_drift(
        target_snr=5.0,
        signal_rate_hz=0.5,
        white_variance_rate_hz=40.0,
        static_amplitude_hz=0.01,
        drift_amplitude_hz=0.0,
        correlation_time_s=600.0,
    )
    assert t == pytest.approx(40.0 / (0.01 - 1.0e-4), rel=1.0e-14)


def test_drift_time_solve_approaches_frozen_limit() -> None:
    common = dict(
        target_snr=5.0,
        signal_rate_hz=0.5,
        white_variance_rate_hz=40.0,
        static_amplitude_hz=0.0,
        drift_amplitude_hz=0.05,
    )
    frozen = integration_time_for_snr_with_drift(**common, correlation_time_s=math.inf)
    assert frozen == pytest.approx(40.0 / (0.01 - 0.0025), rel=1.0e-14)
    slow = integration_time_for_snr_with_drift(**common, correlation_time_s=1.0e9)
    assert slow == pytest.approx(frozen, rel=1.0e-5)


def test_drift_time_solve_survives_rounding_at_negligible_drift() -> None:
    # Review of dc20fd1: both bracket ends had the same residual sign after
    # rounding and brentq raised.
    t = integration_time_for_snr_with_drift(
        target_snr=5.0,
        signal_rate_hz=0.01,
        white_variance_rate_hz=1.0,
        static_amplitude_hz=0.0,
        drift_amplitude_hz=9.9e-10,
        correlation_time_s=600.0,
    )
    assert t == pytest.approx(250000.0, rel=1.0e-9)


def test_drift_time_solve_returns_inf_at_static_ceiling() -> None:
    t = integration_time_for_snr_with_drift(
        target_snr=5.0,
        signal_rate_hz=0.5,
        white_variance_rate_hz=40.0,
        static_amplitude_hz=0.1,
        drift_amplitude_hz=0.05,
        correlation_time_s=600.0,
    )
    assert t == math.inf


def test_effective_bandwidth_ignores_inactive_legs_with_fiber_active() -> None:
    """An inactive leg (v=0) must not drop active f_fiber_hz."""

    f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=0.0,
        amplitude_leakage_variance=0.0,
        f_piston_hz=0.0,
        f_amp_hz=0.0,
        fiber_leakage_variance=1.0e-10,
        f_fiber_hz=25.0,
    )
    assert f_eff == pytest.approx(25.0, rel=1.0e-12)


def test_effective_bandwidth_returns_zero_when_active_leg_is_zero() -> None:
    """An active quasi-static (0 Hz) leg must return 0 Hz, never max(f) (#84)."""

    f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=1.0,
        amplitude_leakage_variance=0.0,
        f_piston_hz=0.0,
        f_amp_hz=100.0,
    )
    assert f_eff == 0.0
    assert (
        effective_systematic_bandwidth_hz(
            piston_leakage_variance=0.0,
            amplitude_leakage_variance=0.0,
            f_piston_hz=100.0,
            f_amp_hz=100.0,
            fiber_leakage_variance=1.0,
            f_fiber_hz=0.0,
        )
        == 0.0
    )
    assert (
        effective_systematic_bandwidth_hz(
            piston_leakage_variance=0.0,
            amplitude_leakage_variance=0.0,
            f_piston_hz=100.0,
            f_amp_hz=100.0,
            cross_leakage_variance=1.0,
            f_cross_hz=0.0,
        )
        == 0.0
    )


def test_drift_time_solve_handles_zero_white_noise() -> None:
    """Zero white variance rate solves cleanly against OU drift alone."""

    t = integration_time_for_snr_with_drift(
        target_snr=5.0,
        signal_rate_hz=1.0,
        white_variance_rate_hz=0.0,
        static_amplitude_hz=0.0,
        drift_amplitude_hz=0.5,
        correlation_time_s=60.0,
    )
    assert math.isfinite(t) and t > 0.0
    # Verify exact SNR = 5 at the returned t.
    from nullsim.physics.systematic_bandwidth import leakage_drift_variance

    var = leakage_drift_variance(
        drift_fraction=0.5,
        leakage_rate_hz=1.0,
        integration_time_s=t,
        correlation_time_s=60.0,
    )
    assert (1.0 * t) / math.sqrt(var) == pytest.approx(5.0, rel=1.0e-6)


def test_split_systematic_bandwidth_keeps_fast_leg_averaging_beside_static_leg() -> None:
    """A quasi-static (0 Hz) leg must not freeze an independent fast leg."""

    from nullsim.physics.systematic_bandwidth import split_systematic_bandwidth_hz
    from nullsim.stages.performance.standard import (
        _integration_time_for_snr,
        _systematic_variance,
    )

    v = 1.0e-10
    split = split_systematic_bandwidth_hz(
        piston_leakage_variance=v,
        amplitude_leakage_variance=v,
        f_piston_hz=0.0,
        f_amp_hz=500.0,
    )
    assert split.effective_bandwidth_hz == 0.0
    assert split.static_variance_fraction == pytest.approx(0.5, rel=1e-12)
    assert split.fast_bandwidth_hz == pytest.approx(500.0, rel=1e-12)

    L = 1.0e6
    T = 100.0
    eps = math.sqrt(2.0 * v)
    var = _systematic_variance(
        leakage_rate_hz=L,
        integration_time_s=T,
        eps=eps,
        with_fringe_tracking=True,
        servo_bw_hz=split.effective_bandwidth_hz,
        static_variance_fraction=split.static_variance_fraction,
        fast_servo_bw_hz=split.fast_bandwidth_hz,
    )
    assert var == pytest.approx(
        (v * L * L) * T * T + (v * L * L) * T / (2.0 * 500.0), rel=1e-12
    )
    # Exposure-time solver keeps the static ceiling from V_static only (not 2 V).
    t_solve = _integration_time_for_snr(
        target_snr=5.0,
        planet_rate_hz=6.0 * math.sqrt(v) * L,
        leakage_rate_hz=L,
        dark_rate_hz_per_port=0.0,
        sky_rate_hz_per_port=0.0,
        n_dark_ports=1,
        eps=eps,
        with_fringe_tracking=True,
        servo_bw_hz=split.effective_bandwidth_hz,
        static_variance_fraction=split.static_variance_fraction,
        fast_servo_bw_hz=split.fast_bandwidth_hz,
    )
    assert math.isfinite(t_solve) and t_solve > 0.0
