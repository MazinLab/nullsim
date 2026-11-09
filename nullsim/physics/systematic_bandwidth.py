"""Leakage-variance-weighted effective bandwidth for the null-instability term.

The chip-null leakage fluctuates through two physically independent
processes with different correlation times:

- residual piston (AO plus fringe tracking; coherence time ~ 1 / f_piston),
- residual scintillation after the amplitude servo (~ 1 / f_amp).

The performance stage uses a single-bandwidth systematic-noise term

    sigma_sys^2 = sigma_L^2 * t / (2 * f_eff)

This module provides :func:`effective_systematic_bandwidth_hz`, the blend
that lets the single-bandwidth formula match the two-process integral. It
follows KILO ``_effective_systematic_bandwidth_hz``
(kilo/studies/natural_design.py:180) in form, but weights each process by
its share of the band LEAKAGE variance rather than by its input variance
(review 2026-11-07 row 27). The input variances are the wrong weights: a
static offset makes leakage linear in the perturbation, a deep null makes
it quadratic, and the chip couples piston and amplitude with different
strengths, so equal input variance does not mean equal leakage variance.

The white-noise term above decorrelates at the servo bandwidth, so it averages
down as ``1 / sqrt(2 f t)``. On-sky nullers are instead limited by slow drifts.
:func:`ou_mean_variance_factor` and :func:`leakage_drift_variance` charge a
fraction of the leak as a stationary Ornstein-Uhlenbeck process with a
correlation time of minutes to hours, which stays coherent over an
integration shorter than its correlation time and only then starts to average
down. :func:`integration_time_for_snr_with_drift` inverts an SNR budget that
carries it. Derivation: ``tests/physics/notes/leakage_drift.md``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

__all__ = [
    "effective_systematic_bandwidth_hz",
    "integration_time_for_snr_with_drift",
    "leakage_drift_variance",
    "ou_mean_variance_factor",
]

# Below this t/tau the closed form loses digits to cancellation; the series
# 1 - x/3 + x^2/12 - x^3/60 is good to ~x^4/360 < 3e-15 there.
_SERIES_MAX_X = 1.0e-3


def effective_systematic_bandwidth_hz(
    *,
    piston_leakage_variance: float,
    amplitude_leakage_variance: float,
    f_piston_hz: float,
    f_amp_hz: float,
    fiber_leakage_variance: float = 0.0,
    f_fiber_hz: float = 0.0,
) -> float:
    """Harmonic blend of the servo bandwidths, weighted by leakage variance.

    Each process averages independently over an integration of length
    ``t`` with ``N_i = 2 f_i t`` independent samples. Setting the summed
    averaged variance ``V_phi / (2 f_piston t) + V_I / (2 f_amp t)`` equal
    to ``(V_phi + V_I) / (2 f_eff t)`` gives

        1 / f_eff = w_phi / f_piston + w_I / f_amp,
        w_i = V_i / (V_phi + V_I).

    The result collapses to ``f_piston`` when piston dominates the leakage
    variance and to ``f_amp`` when scintillation does. An optional third
    process, the per-mode fiber OPD drift residual tracked at its own
    bandwidth ``f_fiber``, enters the same way:
    ``1 / f_eff = sum_i w_i / f_i`` over all three.

    Parameters
    ----------
    piston_leakage_variance
        Variance of the band leakage with piston as the only perturbation
        (realized-null MC run with amplitude off), null-depth units squared.
    amplitude_leakage_variance
        Variance of the band leakage with amplitude as the only
        perturbation (MC run with piston off), same units.
    f_piston_hz
        Piston servo bandwidth.
    f_amp_hz
        Amplitude servo bandwidth (or the scintillation correlation
        bandwidth for an open-loop amplitude term).
    fiber_leakage_variance
        Variance of the band leakage with only the per-mode fiber drift
        residual as the perturbation, same units (0 disables the leg).
    f_fiber_hz
        Bandwidth of the per-mode fiber residual; must be positive when
        ``fiber_leakage_variance`` is.

    Returns
    -------
    float
        Effective bandwidth in Hz. When all variances or either bandwidth
        is non-positive, falls back to ``max(f_piston_hz, f_amp_hz, 1.0)``,
        the widest bandwidth, which does not zero the systematic term.
    """

    v_phi = float(piston_leakage_variance)
    v_I = float(amplitude_leakage_variance)
    v_f = float(fiber_leakage_variance)
    if not (v_phi >= 0.0 and v_I >= 0.0 and v_f >= 0.0):
        raise ValueError(
            "leakage variances must be non-negative, got "
            f"{v_phi} (piston), {v_I} (amplitude), and {v_f} (fiber)."
        )
    if v_f > 0.0 and not (math.isfinite(f_fiber_hz) and f_fiber_hz > 0.0):
        raise ValueError(f"f_fiber_hz must be positive with a fiber leg, got {f_fiber_hz}.")
    v_total = v_phi + v_I
    if v_total + v_f <= 0.0 or f_piston_hz <= 0.0 or f_amp_hz <= 0.0:
        return float(max(f_piston_hz, f_amp_hz, 1.0))
    if v_f == 0.0:
        inv_f_eff = (v_phi / f_piston_hz + v_I / f_amp_hz) / v_total
        return float(1.0 / inv_f_eff)
    inv_f_eff = (v_phi / f_piston_hz + v_I / f_amp_hz + v_f / f_fiber_hz) / (
        v_total + v_f
    )
    return float(1.0 / inv_f_eff)


def ou_mean_variance_factor(
    integration_time_s: ArrayLike, correlation_time_s: float
) -> NDArray[np.float64] | float:
    """Variance of the time average of a stationary OU process, over its variance.

    For a process with autocovariance ``sigma^2 exp(-|s|/tau)``, the mean over
    ``[0, t]`` has variance ``sigma^2 g(t/tau)`` with

        g(x) = (2/x) [1 - (1 - exp(-x)) / x] = 2 (x - 1 + exp(-x)) / x^2.

    ``g`` falls monotonically from 1 at ``x = 0`` (the drift is frozen over
    the integration) to ``2/x`` for ``x >> 1`` (``t / 2 tau`` independent
    samples). ``correlation_time_s = inf`` is the frozen limit, ``g = 1``.
    """

    tau = float(correlation_time_s)
    if not tau > 0.0:
        raise ValueError(f"correlation_time_s must be positive, got {tau!r}")
    t = np.asarray(integration_time_s, dtype=np.float64)
    if np.any(t < 0.0) or not np.all(np.isfinite(t)):
        raise ValueError("integration_time_s must be finite and non-negative")
    x = t / tau
    small = x < _SERIES_MAX_X
    x_big = np.where(small, 1.0, x)
    g = np.where(
        small,
        1.0 - x / 3.0 + x * x / 12.0 - x * x * x / 60.0,
        2.0 * (x_big + np.expm1(-x_big)) / (x_big * x_big),
    )
    return float(g) if g.ndim == 0 else g


def leakage_drift_variance(
    *,
    drift_fraction: float,
    leakage_rate_hz: float,
    integration_time_s: float,
    correlation_time_s: float,
) -> float:
    """Variance in counts^2 that a drifting leak adds to an integration of ``t``.

    A fraction ``drift_fraction`` of the leak rate ``L`` drifts as an OU
    process, so the drifting part of the counts has RMS
    ``drift_fraction * L * t`` before time averaging and variance

        (drift_fraction * L * t)^2 * g(t / tau).

    Grows like ``t^2`` for ``t << tau`` and like ``2 tau t`` beyond it.
    """

    if drift_fraction < 0.0:
        raise ValueError(f"drift_fraction must be non-negative, got {drift_fraction!r}")
    if drift_fraction == 0.0:
        return 0.0
    amplitude = drift_fraction * leakage_rate_hz * integration_time_s
    return float(
        amplitude
        * amplitude
        * ou_mean_variance_factor(integration_time_s, correlation_time_s)
    )


def integration_time_for_snr_with_drift(
    *,
    target_snr: float,
    signal_rate_hz: float,
    white_variance_rate_hz: float,
    static_amplitude_hz: float,
    drift_amplitude_hz: float,
    correlation_time_s: float,
) -> float:
    """Time ``t`` at which ``S t / sqrt(V(t)) = target_snr``, with a drift term.

    The budget is

        V(t) = W t + (A t)^2 + (D t)^2 g(t / tau),

    with ``W`` the white (Poisson plus servo-averaged) variance rate, ``A`` a
    frozen systematic amplitude in Hz, and ``D`` the drift amplitude in Hz.
    ``V(t)/t^2`` falls monotonically to ``A^2`` because ``g`` does, so the SNR
    rises monotonically toward the ceiling ``S / A`` and the root is unique.
    The drift itself sets no ceiling: past ``tau`` it averages down like white
    noise of rate ``2 tau D^2``.

    Returns ``inf`` when the target lies at or above the ceiling or ``S <= 0``.
    The root is bracketed in closed form: the drift-free time below (``g >= 0``)
    and the time with ``g`` replaced by its bound ``2 tau / t`` above.
    """

    if signal_rate_hz <= 0.0:
        return math.inf
    headroom = (signal_rate_hz / target_snr) ** 2 - static_amplitude_hz**2
    if headroom <= 0.0:
        return math.inf
    drift_sq = drift_amplitude_hz**2

    if drift_sq == 0.0:
        return white_variance_rate_hz / headroom
    if math.isinf(correlation_time_s):
        # Frozen drift, g = 1: it joins the static ceiling.
        headroom -= drift_sq
        return math.inf if headroom <= 0.0 else white_variance_rate_hz / headroom

    def excess(t: float) -> float:
        g = ou_mean_variance_factor(t, correlation_time_s)
        return white_variance_rate_hz / t + drift_sq * g - headroom

    t_low = white_variance_rate_hz / headroom
    t_high = (white_variance_rate_hz + 2.0 * correlation_time_s * drift_sq) / headroom
    # Analytically excess(t_low) >= 0 >= excess(t_high). Rounding can flip a
    # sign only when the root lies within rounding of that end (a negligible
    # drift), so that end is the answer.
    if excess(t_low) <= 0.0:
        return t_low
    if excess(t_high) >= 0.0:
        return t_high
    return float(brentq(excess, t_low, t_high, xtol=1.0e-15 * t_low, rtol=1.0e-13))
