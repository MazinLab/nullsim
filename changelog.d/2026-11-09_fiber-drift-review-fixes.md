---
date: 2026-11-09
---
### Fixed: fiber OPD drift review findings

- The fiber count per telescope now comes from the AO
  `n_subapertures_per_aperture`, the mode splitter's `n_input_modes`, or the
  per-mode pupil positions. With drift enabled and none published, the stage
  raises; it no longer assumes one fiber and silently moves the drift into
  the inter-telescope term (or drops it for a single telescope).
- The per-mode fiber residual averages at its own bandwidth in the systematic
  noise term. `fringe_tracking.closed_loop` publishes
  `fiber_per_mode_bandwidth_hz` (the fiber loop's f_3dB, or 1/(4 tau_f) when
  the drift is left open loop). `sensitivity.detection_curve` splits that
  residual off the piston covariance into its own realized-null MC leg, and
  `effective_systematic_bandwidth_hz` takes it as a third leg of the
  harmonic blend.
- Negative or non-finite Ornstein-Uhlenbeck variances and correlation times
  now raise instead of being treated as "off".
- In dual-polarization pipelines the fiber term uses one arm's bright-port
  photons (each arm has its own fiber); the common loop keeps the pooled
  budget. Published as `fiber_crlb_m_sqrt_s` and `fiber_photon_budget`.
