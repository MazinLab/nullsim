---
date: 2026-11-09
---
### Added: fiber OPD drift in the fringe-tracking budget

- `fringe_tracking.closed_loop` takes `fiber_opd_rms_nm` (default 0, off) and
  `fiber_correlation_time_s` (default 1 s): per-fiber thermomechanical OPD as
  a stationary Ornstein-Uhlenbeck process, D(T) = 2 sigma^2 (1 - exp(-T/tau)),
  independent between fibers. Supported for `control_model = "photon_kalman"`
  only; the classical loop rejects a nonzero value.
- With N fibers per telescope (`n_subapertures_per_aperture`), the
  intra-telescope part, variance sigma^2 (1 - 1/N), is tracked per mode with
  its own photon-limited window and adds to the per-mode IID residual. The
  difference of the telescope means, variance 2 sigma^2 / N, joins the
  inter-telescope structure function in the existing window optimization.
- When enabled, the results component publishes the configured values, the
  split disturbances, the per-mode residual with its estimation/prediction
  parts, and the fiber share of the inter-telescope prediction residual.
- New physics primitives `ornstein_uhlenbeck_structure_function_m2` and
  `fiber_drift_tracking_residual`; `piston_structure_function_m2` and
  `photon_kalman_residual_budget` accept an optional OU term. Derivation in
  `tests/physics/notes/fringe_disturbances.md`.
- Existing configs are unchanged.
