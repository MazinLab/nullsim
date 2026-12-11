# Characterization retune: the detection optimizer's tracker term

The characterization retune protected fringe tracking with a tracker
observability term evaluated for a point source at the design bin, in its
own field units. The detection optimizer evaluates the same term on the
resolved star in four grouped spectral channels, which is what the tracker
reads. By its own metric the characterization chip looked better than the
detection chip; on the tracker's metric it was worse (KILO targets: 0.42 to
1.0 times the detection chip's weakest mode).

New:

- `characterization.spectro` and `characterization.detection_curve` take
  `observability_source = "on_axis" | "disk"`,
  `tracker_observability_n_spectral_channels` (default 1), and
  `tracker_observability_grouped_channels` (default false), named as on
  `chip_optimization.torch`. Any non-default value evaluates the tracker
  hinge, CRLB, and CRLB constraint exactly as the detection optimizer does:
  on its star fields (or their disk-coherence rows on its quadrature grid),
  in its channel grouping on the detector grid, with the chip's chromatic
  unitary at each wavelength, on the worst delay state. A floor in nm^-1
  then means the same in both optimizers. Torch backend only; the scipy
  backend and `pointing = "planet"` refuse the options.
- `chip_optimization.torch` publishes `optimization_star_input_fields`
  (`(S, M, W, P)`, the on-axis star's chip-input field per delay state on the
  detector grid) and `optimization_star_input_wavelengths_um`. The chip
  stage has replaced `state.field` by the time characterization runs, so
  these are what the characterization stages build the term from.
- `physics.characterization.TrackerSource`, and
  `characterization_torch.tracker_singular_values_per_state` for the
  per-state singular values of any deployed chip on a source.
- Payload keys: the three settings, `tracker_observability_field_source`, and
  `tracker_observability_singular_values_per_nm_per_state` on the spectro
  stage; the settings and `tracker_min_singular_per_nm_per_anchor` on the
  curve.

Barnard d (`kilo_keck_6_upgraded_hdc_targets.toml`), retuned with
`observability_source = "disk"`, four grouped channels, and the detection
floor 5e-3 nm^-1 (weights unchanged): the weakest tracker mode on the disk
in four channels goes from 2.47e-3 to 5.43e-3 nm^-1 (detection chip
4.61e-3), the worst-state CRLB proxy from 175 to 99.5 nm, and the planet
throughput to the spectrograph port from 0.2570 to 0.2579. The retune takes
484 s instead of 114 s.

Defaults leave every config's results unchanged: Barnard d's
characterization payload under `kilo_keck_6_upgraded_hdc_targets.toml` is
bit-identical to the payload from e69e0f7.
