# Planet-pointed characterization setpoint trim and NAYRA characterization updates

`characterization.spectro` now supports `spectro_setpoint_trim = true` with
`pointing = "planet"` and `chromatic_piston = true` (`tracking_mesh =
"characterization"` remains star-centered without `chromatic_piston`).

- Under `pointing = "planet"`, the coherent star plus static speckle enter the
  sensed window at each arm's window-weighted, transported
  `coupled_star_fraction` of the star-centered star, and all leak fractions
  are referred to the star-centered star. In `photon_limited_setpoint_trim`
  that factor cancels identically between the scaled stellar rate, the scaled
  floor and background, and converting the trim leakage back to the
  star-centered reference; `spectro_trim` solves directly on the star-centered
  quantities for any positive coupled starlight, returns zero trim leakage
  when `coupled_star_fraction <= 0`, and checks feasibility at the exact
  analytic fixed point, raising a `ValueError` if the small-angle dither
  amplitude reaches 1 rad or the trim leakage exceeds the sensed window's
  transported `coupled_star_fraction`.
- The lock-in floor per arm now includes any planet-pointing calibration
  noise (allocated per arm as `calibration_noise_leak / (n_arms * w_a)`),
  static speckle drift, and chromatic-piston dispersion slope outside the
  realized-null MC, while removing the detection trim's `1/n_dark` share. When
  `awg_window_um` is set, every wavelength-resolved lock-in quantity (static
  leak, realized MC dynamic floor, static speckle drift, chromatic slope, and
  coupled star fraction) is weighted over the detector bins inside the window
  while full-band science weights and pre-trim leakage remain unchanged.
- `_lockin_throughput` now uses `_per_bin_optical_throughput` on
  `characterization.spectro`, so native MKID readout (`spectrograph = "mkid"`,
  `broadband_through_awg = false`) no longer charges a dormant
  `awg_throughput`.

NAYRA baseline config updates:

- `examples/nayra_eelt.toml` (inherited by the O2, H, Proxima, and HZ O2
  configs) turns on `spectro_setpoint_trim = true` with
  `spectro_n_trim_modes = 2` (two real degrees of freedom, Re and Im at band
  center, for the single spectrograph port) on `characterization` and
  `characterization_curve`, replacing the star-centered detection trim's
  `1/17` share. `examples/nayra_eelt_o2.toml` sets `awg_throughput = 0.7` on
  `characterization_curve` to match its AWG spectrograph. `nayra_eelt.toml`
  also records Amendment 3 (24 RV minimum masses) under `[catalog.exoplanets]`.
- `examples/nayra_eelt_proxima.toml` and `examples/nayra_eelt_h_proxima.toml`
  turn on `broadband_through_awg = true` so their broadband characterization
  SNRs charge the 0.7 throughput of their full-band R = 30000 AWG.
