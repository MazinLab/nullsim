---
date: 2026-11-09
---
### Added: a slow leakage drift systematic

The existing systematic term treats null fluctuations as white noise that
averages down at the servo bandwidth. Two new params charge a slow drift on
top of it: `leakage_drift_fraction` (eps_d, default 0) and
`leakage_drift_correlation_time_s` (tau, default 600 s).

- **Model.** A fraction eps_d of the systematic leak rate L_sys follows a
  stationary Ornstein-Uhlenbeck process with correlation time tau. Its
  variance in counts is `(eps_d L_sys t)^2 g(t/tau)` with
  `g(x) = 2 (x - 1 + exp(-x)) / x^2`. That is coherent for t << tau and
  `2 tau / t` beyond it. The variance adds to `systematic_var`, and
  `nsc_systematic_reduction` does not reduce it.
- **Physics.** `ou_mean_variance_factor`, `leakage_drift_variance`, and
  `integration_time_for_snr_with_drift` are in `physics/systematic_bandwidth.py`.
  The derivation is in `tests/physics/notes/leakage_drift.md`. The time
  solve has no closed form with the drift, so it is a root find on a
  closed-form bracket. The ceiling stays `S / (eps L)` without fringe
  tracking, because the drift averages down once t passes tau.
- **Stages.** `performance.standard`, `characterization.spectro`, and
  `characterization.detection_curve` take both params. They charge the drift
  in SNR, the integration time solve, the contrast curve, and the per-bin
  spectrograph SNR and max R. `performance.standard` publishes the params and
  `leakage_drift_var` beside the unchanged `systematic_var`.
- **HDC.** `performance.hdc` and `characterization.hdc_ccf` inherit the drift
  from their upstream payloads, as they do eps. The drift is wavelength
  common, so it enters the CCF through the filtered leak projection B_w as
  `(eps_d B_w t)^2 g(t/tau)`. The continuum filter rejects it in the same
  ratio as eps. New keys: `drift_var_counts` on `CcfBudget` and
  `CcfContrastSolution`, `leakage_drift_var_counts_per_anchor`, and
  `ccf_leakage_drift_var_counts`. The RV localization residual becomes
  `hypot(eps, eps_d) L`.
- **Outputs.** The paper bundle recomputes characterization SNR and max R
  with the drift. The debug report states the drift term when it is on.
- With eps_d = 0, results are bit identical to before.
