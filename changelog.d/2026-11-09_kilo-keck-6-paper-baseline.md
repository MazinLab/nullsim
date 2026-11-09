---
date: 2026-11-09
---
### Changed: `examples/kilo_keck_6.toml` is the revised paper baseline

The canonical KILO config now turns on the physics added for the paper
revision. Every result from this config moves.

- Chip: `chip_chromaticity_model = "physical_mzi"` with
  `coupler_kappa_slope_rad_per_frac = 0.3` on the optimizer, the deployed
  chip, and both characterization stages.
- Fringe tracking: fiber phase noise of 50 nm RMS per fiber with a 1 s
  correlation time.
- AO: 1.5 kHz loop, `static_wfe_nm_rms = 103` (121 nm total, J Strehl 0.70),
  and the conservative fill fraction and WFS flux conventions of
  `kilo_keck_6_honest.toml`.
- At J = 4 against the config at 1a74b32, three optimizer seeds each: tuning
  the chip on the fiber dispersion took the realized null from 1.55e-5 to
  about 7e-6, and the physical chromatic model returned it to about 1.5e-5.
  The fiber noise and AO terms lower the detection SNR further; the paper's
  attribution table gives each step.
