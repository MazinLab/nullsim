---
date: 2026-12-03
---
### Changed: characterization stages publish disk leak against stellar diameter and follow sensitivity's MC streams

- **Disk leak against diameter.** `characterization.spectro` publishes
  `disk_leak_diameters_mas` (0, the scene diameter, and 24 log-spaced
  diameters from 0.1 to 50 mas; `disk_leak_vs_diameter_n`, `_min_mas`, and
  `_max_mas` set the grid) and `spectro_disk_leak_per_wl_vs_diameter`,
  `(n_diameters, n_wavelengths)`. It also publishes
  `spectro_disk_leak_wavelength_indices` and
  `spectro_static_leak_wavelength_weights`, from which the scene row gives
  back `spectro_band_disk_leak`, `spectro_disk_leak`, and
  `spectro_static_leak_fraction`.
  `characterization.detection_curve` publishes `disk_leak_diameters_mas` and
  `anchor_disk_leak_per_wl_vs_diameter`, `(n_anchors, n_diameters,
  n_wavelengths)`. Each row comes from the chip retuned for the scene star;
  the chip is not retuned for each diameter. Row 0 is the on-axis null, the
  stage's point-source static leak. Off the scene diameter the quadrature
  is refined. Angles are raised until `disk_pa_aliasing_bound` is met.
  Radius and angle are then raised until `disk_quadrature_for_tolerance`
  converges at every wavelength. The grid used is published as
  `disk_leak_vs_diameter_n_radial` and `disk_leak_vs_diameter_n_pa`. On a
  KILO-like geometry this is 21 x 16 up to 2 mas, rising to 21 x 93 at
  50 mas. It costs about 5 s per stage for circular subapertures and
  30 s for sectors.
- **Monte Carlo streams.** Both stages read `mc_seed_resolved`,
  `mc_arm_local_seeds`, `mc_joint_seed`, and `arm_local_fibers_common` from
  the sensitivity payload, and fall back to the old `mc_seed` arithmetic
  for older payloads. On a shared chip the polarization arms now take one
  fiber draw, as in sensitivity. Before, they averaged independent draws,
  which halved the fiber leak variance. `per_pol_arm` chips (KILO) are
  unchanged.
- **Static systematic fraction.** `systematic_static_variance_fraction` from
  the retuned spectro port is now the static share of the whole retuned
  fluctuation variance on both bandwidth paths, matching sensitivity. The
  manual-amplitude path used to return the piston leg's own static share.
  When fast fiber noise adds variance alongside a partly static piston,
  that overstated the long-exposure noise. In the test fixture the
  fraction falls from 1/4 to 1/16.
- **Null verdict at another diameter.** `characterization.spectro` publishes
  `spectro_candidate_valid`, which means the selected candidate is
  acceptable on everything except the null margin. It also publishes
  `spectro_null_feasibility_tolerance` (`0.01 * null_floor`) and the disk
  response at the optimizer's own wavelengths:
  `spectro_optimizer_wavelengths_m`, `spectro_optimizer_null_weights`,
  `spectro_optimizer_disk_leak_vs_diameter` `(n_diameters, n_optimizer)`,
  and `spectro_design_static_leak_vs_diameter` `(n_diameters,)`.
  `characterization.detection_curve` publishes the per-anchor equivalents:
  `spectro_candidate_valid_per_anchor`, `null_feasibility_tolerance`,
  `optimizer_wavelengths_m`, `optimizer_null_weights`, and
  `anchor_optimizer_disk_leak_vs_diameter`
  `(n_anchors, n_diameters, n_optimizer)`. At the scene diameter, `null_floor`
  minus the weighted row reproduces the optimizer's null margin. That margin
  and the candidate flag reproduce `optimization_success`.
- **Off-grid design wavelength.** When a single design wavelength falls
  between detector bins, `spectro_disk_leak`, the design on-axis null, and
  `spectro_design_static_leak_fraction` are now evaluated on the chip at
  that wavelength, the one the optimizer constrained. Before, they used the
  nearest bin's chip. Rates and SNR are unchanged.
- **Manual amplitude servo.** The retuned port computes its own static share
  whenever the MC ran and the static common-piston share is known, from
  sensitivity or the fringe tracker. It no longer copies the detection
  chip's fraction when the sensitivity bandwidth is positive. The fast
  bandwidth is resolved separately: sensitivity's fast leg first, then its
  effective bandwidth, then the tracker's.
- **Configured null constraint against diameter.**
  `spectro_null_constraint_leak_vs_diameter` `(n_diameters, n_optimizer)` and
  the curve's `anchor_null_constraint_leak_vs_diameter` hold what the
  optimizer's null constraint measures for a star of each diameter. That is
  the physical disk leak when the constraint is the physical disk. When disk
  rows are off it is the on-axis row, which does not change with diameter.
  Under `disk_weighting = "equalized"` it is the proxy rows with their own
  reference power. The physical arrays still feed the rates and the
  full-band audit. Also new: `spectro_optimizer_design_position` and
  `optimizer_design_position`, the optimizer-bin quadrature counts, the
  curve's `anchor_design_static_leak_vs_diameter`, and
  `disk_leak_vs_diameter_n_knots`.
- **Manual-amplitude path, continued.** An explicit sensitivity bandwidth
  override is now honored as given. A piston Monte Carlo driven by a scalar
  per-subaperture RMS uses that IID model for its static share. An older
  tracker's squared share, `effective_common_static_variance_fraction`, is
  converted to an OPD share before use.
