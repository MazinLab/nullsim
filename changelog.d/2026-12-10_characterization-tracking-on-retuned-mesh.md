# Characterization: fringe tracking and the setpoint trim on the retuned mesh

The characterization stages priced their leak with the fringe tracker's
residuals from the detection chip. The retune deploys another mesh, which
shares the starlight differently among the tracker's bright outputs and
changes the chip-Fisher bounds on the resolved star. The spectrograph port
was also charged the detection trim's per-port share in place of a trim of
its own.

New, on `characterization.spectro` and `characterization.detection_curve`
(each anchor of the curve tracks on its own mesh):

- `tracking_mesh = "detection" | "characterization"` (default
  `"detection"`). `"characterization"` runs the upstream
  `fringe_tracking.closed_loop` itself, from the params it now publishes, on
  the state with the retuned mesh deployed, and rebuilds sensitivity's piston
  covariances and the common-piston bandwidths from that payload with
  sensitivity's own code; every tracker bandwidth the blend uses (common
  piston, fiber fallback, piston-only fast leg) is the rerun tracker's.
  Requires a tracker that counts the detector's true-wavelength rates
  (`photon_kalman` or `tracker_qe`), `ao_piston_residual_source =
  "opd_budget"`, the realized-null MC, a square chip, the detection chip's
  port partition, and star-centered pointing without `chromatic_piston`. It
  replays the field the characterization stage sees as the chip's outputs,
  so it assumes no stage after the chip, up to this characterization stage, changes the field port by port.
- `spectro_setpoint_trim` (default false), `spectro_n_trim_modes` and
  `spectro_trim_loop_bandwidth_hz` (default sensitivity's `n_trim_modes` and
  `trim_loop_bandwidth_hz`). The spectrograph port's own 1f trim and dither,
  solved with sensitivity's fixed point on each arm's leak, share of the
  stage detector's stellar counts, and sky, replace the detection trim's
  share in the mean and in the bias cross variance. The lock-in counts at
  the spectrograph's detector, independent of `broadband_through_awg`: the
  port's stellar and sky photons behind `awg_throughput` and, on
  `characterization.spectro`, the AWG's dispersed fraction (`awg_window_um`,
  `awg_free_spectral_range_fraction`), plus the dark counts of every pixel
  its readout reads (every read pixel in every AWG bin, or the MKID
  readout's `n_spectro_pixels`). The curve has no window settings: it counts
  the whole band behind `awg_throughput` with the broadband readout's dark
  rate, so the two stages agree for a full-band AWG (and the upgraded KILO
  configuration) but count different photons behind a windowed one. Under
  `background.space_zodi`, which publishes one spectro background averaged
  over arms and outputs, the independent arm trims get equal backgrounds, an
  approximation.
  The trim is a static offset: no dither waveform, no time variation of the
  held setpoint, no planet shot noise in its budget. It is refused without
  the realized-null MC, under `trim_shared_arms`, with planet pointing, and
  with the chromatic piston.
- Payload keys: `tracking_mesh`, `tracker_detection_mesh` and
  `tracker_characterization_mesh` (residuals, CRLBs, bandwidths, bright-port
  rate, `tracker_rate_clipped`, piston RMS per mode), `tracker_rate_clipped`,
  `spectro_setpoint_trim` and its resolved settings and throughput,
  `spectro_trim_leakage_per_arm`, `spectro_trim_leakage`,
  `spectro_detection_trim_share`, `realized_spectro_floor_without_trim`,
  `spectro_leak_fraction_without_trim`; on the curve, `anchor_` arrays of the
  tracker summary, the clipped flag, the trim (combined and per arm), and the
  leak without it.
  `characterization.hdc_ccf` picks up the corrected leak unchanged.
- Published for it: `fringe_tracking.closed_loop` publishes `tracker_params`;
  `detector.mkid` and `detector.snspd` publish their count model,
  `port_rate_hz_per_unit_power`; `sensitivity.detection_curve` publishes
  `effective_null_with_disk_without_setpoint_trim`, its floor without the
  trim under its residual-starlight rule (which can hide or replace the
  trim). Sensitivity's piston covariance assembly is
  factored (`_opd_budget_piston_residual`, `_assemble_piston_covariances`,
  `_piston_covariance_payload`) and called by both modes.

Defaults leave results unchanged: Barnard d under
`kilo_keck_6_upgraded_hdc_targets.toml` reproduces every published
characterization and `characterization.hdc_ccf` key exactly; the tracker and
detector payloads gain the two keys above.
