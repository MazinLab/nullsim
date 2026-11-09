---
date: 2026-11-09
---
### Added: static wavefront error in the AO budget

- `ao.pyramid_wfs` takes `static_wfe_nm_rms` (default 0): quasi-static
  wavefront error the AO does not correct (segment figure and phasing,
  non-common-path aberrations, aliasing). It adds
  `(2 pi static_wfe / lambda)^2` to the residual phase variance at each
  wavelength, so it lowers the Marechal Strehl and the single-mode coupling
  (full-pupil and subaperture Strehl alike).
- It does not enter the piston budget: a static aberration gives a fixed
  coupling loss and a fixed phase that chip calibration absorbs, so the
  fringe-tracker inputs and the realized-null piston are unchanged. The value
  should be the piston-removed static error over the coupled subaperture.
- The `ao_residual` wavefront component publishes `static_wfe_nm_rms` and a
  `static` entry in `residual_phase_variance_rad2` beside fitting, temporal,
  and WFS noise.
- Existing configs are unchanged.
