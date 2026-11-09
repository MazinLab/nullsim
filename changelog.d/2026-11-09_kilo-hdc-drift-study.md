---
date: 2026-11-09
---
### Added: KILO characterization mode HDC versus leakage drift study

`scripts/kilo_hdc_drift.py` runs the four headline KILO characterization
targets (HD 219134 b and c, GJ 338 B b, Wolf 1061 c) through
`examples/test/kilo_keck_6_hdc_targets.toml`: kilo_keck_6 with no J sweep, the
AWG at R = 1e4, no characterization curve, and `characterization.hdc_ccf`
over 4 h.

- **Targets.** Separation and contrast come from the packaged catalog through
  `load_planets`, so they match the paper survey table. Periods,
  inclinations, and stellar diameters are literature constants in the script.
  The planet sits at quadrature, with RV = 2 pi a / P x sin i (sin i = pi/4
  when unknown).
- **Output.** `kilo_hdc_drift.json` and `kilo_hdc_drift.pdf`: the broadband
  spectro SNR with and without drift and the cross correlation SNR (Earth and
  gray albedo) for eps_d in {0, 1e-4, 1e-3, 1e-2, 1e-1} at tau = 600 s and
  3600 s, plus the cross correlation versus planet RV, the drift rejection
  ratio, and the share of the filtered leak projection set by the smooth
  chromatic leak shape.
- The drift enters only the final accounting, so it is applied to the finished
  state through the stages' own `leakage_drift_variance` instead of a sweep,
  which would reseed every upstream stage.
- `--quick` runs the detection chip and the spectro retune with one restart
  each, for a first pass on a loaded machine; the default keeps the paper
  config's five and three.
- No library code changed. The gray albedo is a CSV the script writes.
