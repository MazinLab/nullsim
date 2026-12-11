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
  `chip_optimization.torch`. With a tracker weight or bound set and any of
  these off its default, the retune's tracker hinge, CRLB penalty, and hard
  CRLB bound are the detection optimizer's: on its star fields (or their
  disk-coherence rows on its quadrature grid), in its channels (grouped over
  the detector grid, or representative bins of its optimizer grid), with the
  chip's chromatic unitary at each wavelength, on the worst delay state. A
  floor in nm^-1 then means the same in both optimizers. Such a term needs
  the torch backend (explicit scipy is refused at parameter time), a bright
  port, and star-centered pointing.
- Both stages now need at least one bright port for any tracker term, and
  `optimization_source = "auto"` takes the warm start and the star fields
  from the one `chip_optimization*` component, refusing two as the
  deployment stage does.
- With a disk source and a hard CRLB bound the candidate verdict depends on
  the star's diameter, also for a point-source scene. Both stages flag it,
  and the paper survey counts a host of any other diameter as infeasible,
  with a note, instead of carrying the scene's verdict over, whether or not
  it can move the host's disk leak.
- `physics.characterization.TrackerSource`, and
  `characterization_torch.tracker_singular_values_per_state` for the
  per-state singular values of any deployed chip on a source.

Payload keys. Pre-existing keys keep their values on default settings
(Barnard d's characterization payload under
`kilo_keck_6_upgraded_hdc_targets.toml` matches e69e0f7 key for key, every
value bit for bit). New keys:

- `chip_optimization.torch`: `optimization_star_input_fields` (the on-axis
  star's chip-input field per delay state on the detector grid, `(S, M, W,
  P)`, about 100 kB for KILO), `optimization_star_input_wavelengths_um`,
  `optimization_broadband_refine`. The characterization stages build the
  term from them, since the chip stage has replaced `state.field`.
- `characterization.spectro`: `observability_source`,
  `tracker_observability_n_spectral_channels`,
  `tracker_observability_grouped_channels`,
  `tracker_observability_field_source` (`None` with no tracker term),
  `tracker_observability_singular_values_per_nm_per_state`, and
  `tracker_validity_depends_on_diameter`.
- `characterization.detection_curve`: the three settings,
  `tracker_min_singular_per_nm_per_anchor` (weakest mode over every state),
  and `tracker_validity_depends_on_diameter`.

The spectro stage's `tracker_observability_crlb_loss` is the objective's
regularized penalty `(CRLB / target)^2`: 0 when its weight is 0 on the torch
path, computed whenever any tracker term is active on the legacy scipy
path. It is not the detection optimizer's
`tracker_observability_crlb_loss_final`, which is always computed and
unregularized. The worst-state RMS CRLB (`tracker_observability_crlb_rms_nm`,
and the curve's `tracker_crlb_rms_nm_per_anchor`) is the comparable
quantity.

Barnard d, retuned with `observability_source = "disk"`, four grouped
channels, and the detection floor 5e-3 nm^-1 (weights unchanged): the
weakest tracker mode on the disk in four channels goes from 2.47e-3 to
5.38e-3 nm^-1 (detection chip 4.61e-3), the worst-state CRLB proxy from 175
to 99.6 nm, and the planet throughput to the spectrograph port from
0.2570 to 0.2581. The retune takes 118 s, against 72 s for the
legacy term.
