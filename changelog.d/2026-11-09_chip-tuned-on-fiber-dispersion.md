### Fixed

- The chip optimizers (`chip_optimization.torch`, `.scipy`, and
  `.ideal_kernel`'s reported loss) now see the upstream
  `static_field_factor` components (transport GVD phase, PM-fiber J00),
  each relative to its design-bin value. The deployed chip is tuned
  against the static fiber dispersion of the as-built instrument, and the
  optimizer's reported null is the null of the physical field.
  Previously the optimizer stripped field phases and reported a null its
  chip never reached. Physics review 2026-11-07, F5.
- `characterization.spectro` and `characterization.detection_curve`
  retune and evaluate the spectro chip on the same physical field:
  sensitivity publishes the factors it applied as `static_field_factors`,
  and the characterization stages optimize on one set of stellar and
  planet rows per polarization arm and evaluate every reported leak (disk
  leaks, band metrics, the realized-floor Monte Carlo) per arm on
  `U(l) diag(f_a(l))`, weighting the per-arm results. Each arm's factors
  are power-normalized per bin, so the fiber transmission the detected
  rates already carry is not applied twice. Averaging the arm fields
  instead would let separate chips interfere: arms [1, 0.8] and [0.8, 1]
  average to a field a difference port nulls, while each arm leaks.
- `null_transmission_map` and `imaging_reconstruction` fold the factors
  into the effective chip stack, in sensitivity's phase frame.
- The optimizer's finite-disk rows split each sample into the even and
  odd parts of the off-axis phase applied to the on-axis field, instead
  of the real and imaginary parts of the sample. The two agree for a real
  on-axis field; for a complex one (static factors, or delay-state
  replay) only the new split is the average of a mirror-symmetric pair of
  disk points. Configs with `delay_state_n_azimuths > 0` and active disk
  rows (`kilo_keck.toml`) change through this even without static
  factors.
- The static-factor product helper moved from
  `sensitivity.detection_curve` to `nullsim/stages/_static_field.py`.
