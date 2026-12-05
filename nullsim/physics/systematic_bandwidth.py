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

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

__all__ = [
    "SystematicBandwidthSplit",
    "effective_systematic_bandwidth_hz",
    "equivalent_bandwidth_at_exposure_hz",
    "integration_time_for_snr_with_drift",
    "leakage_drift_variance",
    "ou_mean_variance_factor",
    "split_systematic_bandwidth_hz",
]


@dataclass(frozen=True)
class SystematicBandwidthSplit:
    """Partition of leakage-variance legs into quasi-static and fast-averaging parts.

    When both a quasi-static (0 Hz) leg and one or more fast (f > 0 Hz) legs
    carry leakage variance, the combined exposure-time variance is

        sigma_sys^2(T) = static_variance_fraction * (eps * L * T)^2
                       + (1 - static_variance_fraction) * (eps * L)^2 * T / (2 * fast_bandwidth_hz).

    ``effective_bandwidth_hz`` retains the harmonic-mean limit (0.0 whenever
    ``static_variance_fraction > 0``, else ``fast_bandwidth_hz``).
    """

    effective_bandwidth_hz: float
    fast_bandwidth_hz: float
    static_variance_fraction: float

# Below this t/tau the closed form loses digits to cancellation; the series
# 1 - x/3 + x^2/12 - x^3/60 is good to ~x^4/360 < 3e-15 there.
_SERIES_MAX_X = 1.0e-3


def split_systematic_bandwidth_hz(
    *,
    piston_leakage_variance: float,
    amplitude_leakage_variance: float,
    f_piston_hz: float,
    f_amp_hz: float,
    fiber_leakage_variance: float = 0.0,
    f_fiber_hz: float | None = None,
    cross_leakage_variance: float = 0.0,
    f_cross_hz: float | None = None,
    piston_static_variance_fraction: float = 0.0,
    piston_fast_bandwidth_hz: float | None = None,
    extra_legs: Sequence[tuple[float, float]] = (),
) -> SystematicBandwidthSplit:
    """Partition active leakage-variance legs into static (0 Hz) and fast (f > 0) parts.

    ``extra_legs`` are further ``(leakage variance, bandwidth Hz)`` pairs, such
    as the AO halo an off-axis mode collects.
    """

    v_phi = float(piston_leakage_variance)
    v_I = float(amplitude_leakage_variance)
    v_f = float(fiber_leakage_variance)
    v_c = float(cross_leakage_variance)
    if not (v_phi >= 0.0 and v_I >= 0.0 and v_f >= 0.0 and v_c >= 0.0):
        raise ValueError(
            "leakage variances must be non-negative, got "
            f"{v_phi} (piston), {v_I} (amplitude), {v_f} (fiber), and {v_c} (cross)."
        )
    if v_f > 0.0 and f_fiber_hz is None:
        raise ValueError("f_fiber_hz must be provided with a fiber leg.")
    if v_c > 0.0 and f_cross_hz is None:
        raise ValueError("f_cross_hz must be provided with a cross leg.")
    s_phi = min(max(float(piston_static_variance_fraction), 0.0), 1.0)
    f_phi_fast = (
        float(piston_fast_bandwidth_hz)
        if (
            piston_fast_bandwidth_hz is not None
            and math.isfinite(float(piston_fast_bandwidth_hz))
        )
        else float(f_piston_hz)
    )
    raw_legs: list[tuple[float, float]] = []
    if v_phi > 0.0:
        if 0.0 <= s_phi < 1.0 and f_phi_fast > 0.0:
            if s_phi > 0.0:
                raw_legs.append((v_phi * s_phi, 0.0))
            raw_legs.append((v_phi * (1.0 - s_phi), f_phi_fast))
        else:
            raw_legs.append((v_phi, float(f_piston_hz)))
    raw_legs.extend(
        (
            (v_I, float(f_amp_hz)),
            (v_f, 0.0 if f_fiber_hz is None else float(f_fiber_hz)),
            (v_c, 0.0 if f_cross_hz is None else float(f_cross_hz)),
            *((float(v), float(f)) for v, f in extra_legs),
        )
    )
    active_legs = [(v, f) for v, f in raw_legs if v > 0.0]
    if not active_legs:
        candidates = [
            float(f)
            for f in (f_piston_hz, piston_fast_bandwidth_hz, f_amp_hz, f_fiber_hz, f_cross_hz)
            if f is not None and math.isfinite(float(f))
        ]
        fallback = float(max((*candidates, 1.0)))
        return SystematicBandwidthSplit(
            effective_bandwidth_hz=fallback,
            fast_bandwidth_hz=fallback,
            static_variance_fraction=0.0,
        )
    v_total = sum(v for v, _ in active_legs)
    static_legs = [(v, f) for v, f in active_legs if not math.isfinite(f) or f <= 0.0]
    fast_legs = [(v, f) for v, f in active_legs if math.isfinite(f) and f > 0.0]
    v_static = sum(v for v, _ in static_legs)
    v_fast = sum(v for v, _ in fast_legs)
    static_frac = float(v_static / v_total) if v_total > 0.0 else 0.0
    if v_fast > 0.0:
        inv_f_fast = sum(v / f for v, f in fast_legs) / v_fast
        fast_bw = float(1.0 / inv_f_fast)
    else:
        fast_bw = 0.0
    eff_bw = 0.0 if v_static > 0.0 else fast_bw
    return SystematicBandwidthSplit(
        effective_bandwidth_hz=eff_bw,
        fast_bandwidth_hz=fast_bw,
        static_variance_fraction=static_frac,
    )


def equivalent_bandwidth_at_exposure_hz(
    *,
    servo_bw_hz: float,
    static_variance_fraction: float,
    fast_bandwidth_hz: float | None,
    integration_time_s: float,
    with_fringe_tracking: bool = True,
) -> float:
    """Single-bandwidth equivalent matching exact mixed systematic variance at ``integration_time_s``.

    Equates ``T / (2 * f_eq)`` to ``s * T^2 + (1 - s) * T / (2 * f_fast)`` so
    fixed-exposure consumers (spectral bin SNR, max resolving power, CCF SNR,
    and per-step imaging draws) match ``_systematic_variance`` identically.
    """

    if not with_fringe_tracking:
        return 0.0
    s_frac = min(max(float(static_variance_fraction), 0.0), 1.0)
    f_fast = float(servo_bw_hz if fast_bandwidth_hz is None else fast_bandwidth_hz)
    if 0.0 < s_frac < 1.0 and f_fast > 0.0 and integration_time_s > 0.0:
        return float(
            1.0 / (2.0 * s_frac * float(integration_time_s) + (1.0 - s_frac) / f_fast)
        )
    if s_frac <= 0.0 and f_fast > 0.0:
        return f_fast
    return 0.0


def effective_systematic_bandwidth_hz(
    *,
    piston_leakage_variance: float,
    amplitude_leakage_variance: float,
    f_piston_hz: float,
    f_amp_hz: float,
    fiber_leakage_variance: float = 0.0,
    f_fiber_hz: float | None = None,
    cross_leakage_variance: float = 0.0,
    f_cross_hz: float | None = None,
) -> float:
    """Harmonic blend of the servo bandwidths, weighted by leakage variance.

    Each process averages independently over an integration of length
    ``t`` with ``N_i = 2 f_i t`` independent samples. Setting the summed
    averaged variance ``V_phi / (2 f_piston t) + V_I / (2 f_amp t)`` equal
    to ``(V_phi + V_I) / (2 f_eff t)`` gives

        1 / f_eff = w_phi / f_piston + w_I / f_amp,
        w_i = V_i / (V_phi + V_I).

    The result collapses to ``f_piston`` when piston dominates the leakage
    variance and to ``f_amp`` when scintillation does. Optional third and
    fourth legs handle the per-mode fiber OPD drift residual (at ``f_fiber``)
    and its quadratic cross-coupling with shared atmospheric piston (at
    ``f_cross = f_piston + f_fiber``): ``1 / f_eff = sum_i w_i / f_i``.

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
        Bandwidth of the per-mode fiber residual; must be provided when
        ``fiber_leakage_variance > 0`` (passing ``0.0`` selects the
        quasi-static limit).
    cross_leakage_variance
        Excess variance of the joint piston+fiber perturbation above the
        sum of isolated piston and fiber legs (0 disables the leg).
    f_cross_hz
        Averaging bandwidth of the piston-fiber cross term (typically
        ``f_piston_hz + f_fiber_hz``); must be provided when
        ``cross_leakage_variance > 0`` (passing ``0.0`` selects the
        quasi-static limit).

    Returns
    -------
    float
        Effective bandwidth in Hz. When all variances are zero, falls back to
        ``max(finite bandwidths, 1.0)``. When any active leg has non-positive
        or non-finite bandwidth, returns ``0.0`` (the quasi-static harmonic
        limit).
    """

    return split_systematic_bandwidth_hz(
        piston_leakage_variance=piston_leakage_variance,
        amplitude_leakage_variance=amplitude_leakage_variance,
        f_piston_hz=f_piston_hz,
        f_amp_hz=f_amp_hz,
        fiber_leakage_variance=fiber_leakage_variance,
        f_fiber_hz=f_fiber_hz,
        cross_leakage_variance=cross_leakage_variance,
        f_cross_hz=f_cross_hz,
    ).effective_bandwidth_hz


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
        white_term = 0.0 if white_variance_rate_hz == 0.0 else white_variance_rate_hz / t
        return white_term + drift_sq * g - headroom

    t_low = white_variance_rate_hz / headroom
    t_high = (white_variance_rate_hz + 2.0 * correlation_time_s * drift_sq) / headroom
    # Analytically excess(t_low) >= 0 >= excess(t_high). Rounding can flip a
    # sign only when the root lies within rounding of that end (a negligible
    # drift), so that end is the answer.
    if excess(t_low) <= 0.0:
        return t_low
    if excess(t_high) >= 0.0:
        return t_high
    xtol = max(1.0e-15 * t_low, 1.0e-15 * t_high)
    return float(brentq(excess, t_low, t_high, xtol=xtol, rtol=1.0e-13))
