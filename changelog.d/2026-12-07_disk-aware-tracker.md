# Piston observability on the resolved star

The chip optimizer's tracker and joint observability regularizers and the
fringe tracker's deployed-chip Fisher bound treated the star as an on-axis
point. A nearly nulled bright output keeps finite piston information for a
point, `(dn)^2 / n`, so the optimizer was rewarded for leaving bright outputs
dark. A resolved star fills them and the information goes: on the upgraded
KILO chip at J = 4 and 1 mas, four bright channels per chip got 0.3 to 1.6
counts per frame on axis and 16.7 to 18.0 from the disk, and the piston
bound was 2.69 nm for the point against 4.21 nm for the disk.

New:

- `physics.fringe_observability.partially_coherent_channel_count_response`:
  bright-output channel counts and their piston and fractional-intensity
  Jacobians for a source given as incoherent field rows (the disk-coherence
  factor). Derivation in `tests/physics/notes/partially_coherent_tracking.md`.
- `chip_optimization.torch` `observability_source = "on_axis" | "disk"`
  (default `"on_axis"`): `"disk"` evaluates the tracker, amplitude, and joint
  observability terms, the rank-priority selection, and their published
  singular values on the scene star's disk-coherence rows, on the same
  quadrature grid as `kernel_basis = "disk_coherence"`. The payload then
  carries `observability_source` and `observability_disk_n_rows`.
- `fringe_tracking.closed_loop` `fiber_crlb_source = "on_axis" | "disk"`
  (default `"on_axis"`, needs `fiber_crlb_model = "chip_fisher"`): the chip
  Fisher bound counts the disk in each bright output at the detector's
  counts per unit power (one factor per wavelength and arm, from all outputs'
  unclipped rates) and the on-axis total stellar power, then applies the
  per-output, per-AWG-group cap to those counts. It reads `scene` and
  `throughput`, now declared consumes when the option is on. The payload
  carries the source beside each CRLB (`crlb_source` for the common loop,
  `fiber_crlb_source` for the fiber loop), and `tracker_rate_source =
  "on_axis"` beside the usable rate and clipping flag, which stay on-axis.

`examples/kilo_keck_6_upgraded.toml` turns both on; the survey and per-target
configs inherit them. Defaults leave every other config unchanged.
