---
date: 2026-12-04
---
### Added: predictive control in `ao.pyramid_wfs`

`servo_lag_variance_reduction` (default 1.0, the plain integrator) divides the servo-lag phase variance by a factor, standing in for the predictive control that ELT planet-finder designs assume. The reduced term feeds every place the stage uses it: Strehl, the sub-aperture piston and tilt residuals, the `ao_temporal` OPD component, and the `piston_temporal_model` that `sensitivity.detection_curve` turns into a piston spectrum. Only the variance changes; the residual keeps the integrator's spatial and temporal spectral shape. Fitting and WFS noise are untouched, and the default leaves results unchanged.
