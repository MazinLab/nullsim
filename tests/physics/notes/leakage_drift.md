# Slow Leakage Drift Notes

This note covers `ou_mean_variance_factor`, `leakage_drift_variance`, and
`integration_time_for_snr_with_drift` in `physics/systematic_bandwidth.py`,
and how the stages charge them.

## Why a second systematic term

The existing systematic term treats the null fluctuation as white noise that
decorrelates at the servo bandwidth `f`, so its variance in counts is
`eps^2 L^2 t / (2 f)` and it averages down like Poisson noise. On-sky nullers
are limited instead by slow drifts of the leak (thermal, alignment, slow
polarization and chromatic changes) with correlation times of minutes to
hours. Over an integration shorter than that, such a drift does not average
down at all.

## Variance of the time average

Model the drifting part of the leak rate as a stationary Ornstein-Uhlenbeck
process `x(s)` with variance `sigma^2` and autocovariance
`C(u) = sigma^2 exp(-|u|/tau)`. Its mean over `[0, t]` has variance

```text
Var[xbar] = (1/t^2) int_0^t int_0^t C(s1 - s2) ds1 ds2
          = (2/t^2) int_0^t (t - u) C(u) du
          = (2 sigma^2 / t^2) [tau t - tau^2 (1 - exp(-t/tau))]
          = sigma^2 (2 tau / t) [1 - (tau / t)(1 - exp(-t/tau))]
          = sigma^2 g(t/tau),

g(x) = 2 (x - 1 + exp(-x)) / x^2.
```

Limits: `g = 1 - x/3 + x^2/12 - x^3/60 + ...` for `x << 1` (coherent: the
drift is a frozen offset), and `g -> 2/x` for `x >> 1` (`t / 2 tau`
independent samples). `g` is monotonically decreasing, because
`x^2 g'(x)/2 = -(x - 2 + (x + 2) exp(-x))`, which is negative for `x > 0`.

Numerics: the closed form subtracts nearly equal numbers for small `x`. The
code uses `expm1` and switches to the cubic series below `x = 1e-3`, where the
truncation error is about `x^4 / 360 < 3e-15`.

## In counts

A fraction `eps_d` of the systematic leak rate `L_sys` drifts. The drifting
counts are `t xbar` with `sigma = eps_d L_sys`, so

```text
V_drift(t) = (eps_d L_sys t)^2 g(t/tau)      [counts^2]
```

growing like `t^2` for `t << tau` and like `2 tau (eps_d L_sys)^2 t` beyond.

The drift adds to the existing systematic variance. The null self-calibration
gain `nsc_systematic_reduction` does not reduce it: that gain models the
statistical separation of fast fluctuations from the photon stream, not
knowledge of a slowly wandering mean.

## Inverting for the integration time

With a white variance rate `W` (Poisson plus the servo-averaged term), a
frozen amplitude `A` (the `with_fringe_tracking = false` branch), drift
amplitude `D = eps_d L_sys`, and planet rate `S`,

```text
SNR(t)^2 = S^2 / (W/t + A^2 + D^2 g(t/tau)).
```

Every term in the denominator is non-increasing in `t`, so the SNR rises
monotonically to the ceiling `S / A`. The drift alone sets no ceiling, but
for `t << tau` it acts like one at `S / D`. The root of
`W/t + A^2 + D^2 g = S^2/n^2` is bracketed in closed form:

- below by `t_low = W / H`, `H = S^2/n^2 - A^2` (drop the drift, `g >= 0`);
- above by `t_high = (W + 2 tau D^2) / H` (use `g <= 2/x`).

`brentq` solves on that bracket. `H <= 0` returns `inf`, as the existing
no-fringe-tracking path does. `tau = inf` is the frozen limit, where the
drift joins `A^2`.

## Tests

`tests/physics/test_systematic_bandwidth.py` pins both limits, continuity
across the series switch, monotonicity, and agreement with a direct
`dblquad` of the OU autocovariance over the triangle `s2 < s1` (doubled).
The solver tests check that the returned time reproduces the target SNR, that
it reduces to the closed form without drift, that it approaches the frozen
limit as `tau` grows, and that it returns `inf` at the static ceiling.
