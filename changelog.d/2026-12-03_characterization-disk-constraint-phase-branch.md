---
date: 2026-12-03
---
### Fixed: characterization disk constraint is exact; scipy search stays on the deployed phase branch

- **Exact disk constraint.** `disk_weighting = "physical"` (the default for
  `disk_kernel_order <= 1` in `characterization.spectro` and
  `characterization.detection_curve`) no longer samples the stellar disk on
  `disk_n_rings x disk_n_azimuths` points. With four azimuths the samples sit at
  0, 90, 180, and 270 deg, where the x*y quadrupole leak of a second-order
  null vanishes, so the optimizer could accept chips whose true disk leak was
  several times `null_floor` (5.7e-6 against a 1e-6 floor for a 1 mas star on
  two six-subaperture Keck pupils). The optimizer rows are now an eigenvector
  factor of the disk coherence matrix that `spectro_disk_leak` integrates on the
  `disk_integral_n_radial x disk_integral_n_pa` grid (new
  `physics.characterization.disk_coherence_rows`, at most `n_modes` rows per
  wavelength). The scipy and torch optimizers both use these rows, so the
  constraint equals the reported disk leak by construction. Under "physical",
  `disk_n_rings` and `disk_n_azimuths` only switch the finite disk on or off
  (either = 0 keeps the on-axis row only). `disk_weighting = "equalized"` is
  unchanged and reproduces the 80e529a proxy.
- **Phase branch in the scipy search.** Off design every phase is rescaled, so
  moving a phase by 2 pi changes the broadband chip. The scipy SLSQP search was
  unbounded while deployment wraps to `[0, 2 pi)` after DAC quantization. A
  two-mode case optimized to a 4e-15 broadband leak deployed at 1.8e-2 with
  `dac_bits = 16`. The search is now bounded to `[0, 2 pi - one DAC step]` and
  starts are wrapped into that interval, so the optimized point is the deployed
  point. The torch path keeps its unwrapped native parameters and is unchanged.
- **Effect on small configs** (the default "physical" weighting, before and
  after, `--no-cache`). The design-bin disk leak that the old samples
  accepted at `null_floor = 1e-8` was 1.0029e-8 (`mkid_native_spectro`) and
  1.0051e-8 (`hdc_ccf_smoke`); both now sit at 1.0000000e-8. Band-averaged
  results move by optimizer path, not by a systematic shift: `snr` +0.06%
  (`mkid_native_spectro`), `hdc_ccf_snr` 245.1 to 258.5 (`hdc_ccf_smoke`).
- **Quadrature limits, checked.** The physical constraint is exact on the
  `disk_integral_n_radial x disk_integral_n_pa` grid, and that grid can itself
  be too coarse: four angles report zero leak for the quadrupole null above,
  and a two-node radial trapezoid reads a quadratic leak at the disk edge. The
  disk integral now refines each axis once (`2 n_radial - 1` nodes, `2 n_pa`
  angles) and warns when that moves any port's leak by more than 5% of the
  leak plus 1e-10 (`disk_quadrature_excess`). The check measures the
  integrand, so it covers sector coupling harmonics, which the fringe-only
  bound `disk_pa_aliasing_bound` misses (six co-located sectors: bound 0,
  8 angles needed). One refinement from an already aliased grid can pass
  falsely (a 38 mas disk on a 90 m pair: 16 and 32 angles differ by 4.8% while
  16 angles are 10% low), so the disk integral also warns whenever the
  fringe bound fails; set angles from the bound first, then refine, at every
  wavelength. `disk_quadrature_for_tolerance` refines a grid until it
  passes. The stage defaults (21 x 16) pass for KILO, circle or sector, up to
  about 5 mas stellar diameter; 20 mas needs 32 angles and 50 mas needs
  41 x 64. At 21 radial nodes one refinement moves the worst-case port by about
  1.5%.
- **Coherent copies keep their nullspace.** Disk coherence eigenmodes at or
  below 1e-13 of the stellar power are no longer factored into optimizer rows.
  A square root had turned roundoff into 2e-8 field rows, so two inputs split
  1:2 looked like three or four independent modes. Any port's leak moves by at
  most 1e-13.
- **Sector disk integral batched.** The sector coupling is evaluated in one
  vectorized call over radius, angle, and unique sector orientation per
  wavelength instead of once per radius and angle. For the upgraded KILO
  geometry (24 modes, 20 wavelengths, the 25-diameter grid) the coherence work
  drops from 133 s to 10.7 s (13.8 s with the convergence check).
- **Bright-row-preserving retune.** The scipy `preserve_bright_rows` path
  re-decomposes the rotated design-bin unitary, so its deployed phases and
  off-design response differ from the rotated starting stack it searched. Its
  proxy now starts from the deployed (decomposed, `[0, 2 pi)`, quantized)
  starting chip, and every candidate is scored and selected as the chip it
  deploys. A three-mode case whose start had `phi` one branch up went from a
  deployed leak of 7.7e-4 (infeasible) to 8.2e-10.
- **Tracker field.** Rows of a physical disk stack are coherence eigenmodes
  in order of decreasing power, not the on-axis star (even a one-row stack can
  be an off-axis disk mode), so `optimize_characterization` now requires
  `tracker_field` whenever tracker observability is on. Both
  characterization stages already pass it. An all-zero base field returns a
  single zero row instead of dividing by zero.
- **Scipy warm starts and `candidate_valid`.** A warm start now enters the
  bounded scipy search as the chip it deploys (through the DAC quantizer), so a
  phase just below 2 pi starts at code 0 rather than the top code. Results
  carry `candidate_valid`: everything `optimization_success` checks except the
  null margin, so a caller can re-judge the null for another stellar diameter.
