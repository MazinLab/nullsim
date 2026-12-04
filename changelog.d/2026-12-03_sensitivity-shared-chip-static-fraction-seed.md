---
date: 2026-12-03
---
### Fixed: `sensitivity.detection_curve` shared-chip dual polarization, static systematic fraction, and `mc_seed = None`

- **Shared-chip dual polarization.** A dual-polarization field on a chip with
  `deployment_mode = "shared"` (one chip for every polarization) was modeled as
  two independent chips: two half-rate trim lock-ins and independent arm-local
  fiber draws. `trim_shared_arms` now defaults to `None`, which follows the
  chip deployment (`shared` pools the trim photons, `per_pol_arm` keeps one trim
  per arm). An explicit `true` or `false` still wins. Under shared deployment
  the arm-local fiber and fiber-phase draws now come from one stream, so both
  polarizations see the same fiber OPD. The fiber averaging bandwidth then sums
  arm leakage coherently. For two arms of a shared chip, trim leakage drops by
  about sqrt(2) to the single-polarization value: 2.000e-4 to 1.414e-4 on the
  test fixture.
- **Static systematic fraction.** `systematic_static_variance_fraction` is now
  the never-averaging share of the whole null-instability variance
  (`null_fluctuation_rms**2`) on every path. That is the variance
  `performance.standard` applies it to, and `performance.hdc`, imaging, and
  `outputs/paper.py` read the same value through performance. Previously, with
  `auto_amplitude_servo_residual = false`, the stage published the piston-only
  static share. Performance then charged amplitude and fiber variance as never
  averaging: the regression fixture published 0.236 where the share of the
  total is 0.020. With the leg split on, the share is now relative to the
  total variance rather than to the leg sum. The diagnostics key
  `piston_static_variance_fraction` keeps its piston-leg meaning, and
  `static_variance_fraction_of_total` is added beside it.
- **`mc_seed = None`.** Each arm used to draw from fresh entropy, so atmospheric
  piston and scintillation were independent between polarization arms. The
  stage now draws one seed per call, passes it to every arm, and publishes it as
  `mc_seed_resolved`.
- **Unchanged.** KILO configs (`per_pol_arm` deployment, `mc_seed` set,
  `auto_amplitude_servo_residual = true`, no static piston leg) take the same
  code path. On per-pol-arm fixtures with a fiber leg, auto trim, and the
  amplitude split on and off, all numeric payload keys are bit identical to the
  previous module.

### Added: `sensitivity.detection_curve` disk floor against stellar diameter, and follow-ups to the fixes above

- **Disk floor vs diameter.** The stage publishes
  `disk_floor_diameters_mas` (0, the scene diameter, and a log grid set by
  `disk_floor_diameter_min_mas`, `disk_floor_diameter_max_mas`, and
  `n_disk_floor_diameters`, default 0.1 to 50 mas in 24 points) and
  `disk_null_floor_vs_diameter`, the stage's `disk_null_floor` on the deployed
  chip for a star of each diameter. The chip is the one tuned for the scene
  star and is not retuned per diameter. The scene entry equals
  `disk_null_floor`. The 0 entry is the point-source convention: zero, or the
  jitter leak with pointing jitter. Without jitter all diameters share one
  throughput evaluation; about 0.5 s per arm at KILO size.
- **Radial disk quadrature.** 16 Gauss-Legendre nodes stay until the disk
  spans several fringe periods of the longest baseline. Beyond that the stage
  uses about three nodes per radial period (`max(16, ceil(1.5 x/pi) + 4)` with
  `x = pi B_max d / lambda_min`). On a KILO-like geometry, 16 nodes err by
  2e-3 relative at 50 mas and the rule by about 1e-11. The rule keeps 16 nodes
  below about 23 mas there, so KILO scene floors are unchanged.
  Position-angle sampling was already Nyquist-adaptive and converged to 1e-10
  at 20 and 50 mas.
- **Shared trim in the helpers.** The static-fraction and fiber-bandwidth
  helpers now add the arms' bias responses before the covariance contraction
  for one shared trim actuator. One arm and two identical half-power arms
  previously gave static fractions 0.269 and 0.254; both now give 0.269.
- **Shared-chip fiber models.** A shared chip with per-arm fiber covariances
  from the tracker (joint, unequal per arm, or a common-to-local cross term) is
  now rejected at stage entry. No single shared-fiber model follows from those
  payloads.
- **`mc_seed = None`.** The seed is drawn from the stage-local `context.rng`,
  and the stage declares `uses_rng`, so the RNG identity enters its cache
  key.
- **Diagnostics.** `effective_systematic_bandwidth_diagnostics` now always
  carries `static_variance_fraction_of_total`, `static_leakage_variance`,
  `isolated_piston_leakage_variance`, and
  `piston_static_variance_fraction_of_piston_leg`.
- **Draw identity for downstream stages.** `mc_seed_resolved`,
  `mc_arm_local_seeds` (per arm; shared-chip arms share one),
  `mc_joint_seed`, `arm_local_fibers_common`, `trim_shared_arms`, and
  `chip_deployment_mode`.
