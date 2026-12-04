---
date: 2026-12-03
---
### Added: starlight tracking of the laser-metrology fiber residual

`fringe_tracking.closed_loop` gains `fiber_metrology_starlight_tracking`
(default `false`, which leaves every existing payload unchanged). With
`fiber_metrology_residual_nm` set, metrology removes the raw `fiber_opd_rms_nm`
drift. The starlight fiber tracker then follows the metrology residual, modeled
as an Ornstein-Uhlenbeck process per fiber per PBS arm with RMS
`fiber_metrology_residual_nm` and correlation time
`1 / (4 fiber_metrology_bandwidth_hz)`. The option is modeled for two
telescopes with `fiber_covariance_model = "projected"`,
`fiber_crlb_model = "chip_fisher"`, and matching detector and chip PBS arm
counts. It is rejected otherwise.

Each arm's fiber modes have their own Kalman-Bucy filters:
- the intra-telescope modes, using the joint chip Fisher CRLBs;
- the telescope-mean differential, using that arm's own CRLB;
- the global piston, left at its prior.

The common loop is the asserted path's, with no fiber share in it. The
published arm-local covariance, joint eigenmodes, OU parameters, and bandwidths
describe the post-tracker residual. They never exceed `sigma_m^2 I`. When the
tracker is blind they return to it exactly, averaging at the asserted bandwidth
(twice it for quadratic leakage). A dark PBS arm stays at the asserted residual
while the lit arm tracks.

Before this option, the starlight tracker ignored the metrology residual. As a
result, 3 nm metrology scored worse than no metrology at J = 4, because the
Kalman-Bucy starlight tracker alone holds the raw drift below 3 nm there.
Derivation in `tests/physics/notes/fringe_disturbances.md` ("Tracking a
Laser-Metrology Residual"). Comparison configs:
`results/_configs/kilo_keck_6_upgraded_metrology_{1,3}nm_tracked.toml`.

Known open (not specific to this option): sensitivity's bandwidth blend omits
the published common-to-local estimation cross-covariance (option on or off),
and exactly zero usable bright-port counts raise before the fiber branches run
(option on or off).
- **The option requires the Kalman-Bucy estimator.**
  `fiber_metrology_starlight_tracking = true` now also needs
  `fiber_estimator_model = "kalman_bucy"`; the boxcar path gave a different
  residual (1.23 against 1.02 nm in one test case) under the same option.
