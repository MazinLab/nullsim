---
date: 2026-12-04
---
### Added: per-band stellar magnitudes, custom simultaneous bands, segmented WFS, I-band sky

`[scene.star]` accepts `magnitudes`, a table of catalog Vega magnitudes by band (V, R, I, Y, J, H, K; Rc, Ic, and Ks alias R, I, and K) that must include J, and `derive_band_magnitudes`, which fills the bands the table lacks from the spectral-class color table. The catalog values enter as colors relative to their J, so they reproduce the catalog when `jmag` equals the catalog J and follow a sweep over `jmag`. The resolved magnitudes ride on the scene as the `star_band_magnitudes` component and take precedence over every color conversion in both detectors, the chip-input and simultaneous-band rates of sensitivity and fringe tracking, both characterization stages, space exozodi, and the pyramid WFS guide star. Configs that set neither see no change.

`sensitivity.detection_curve` and `fringe_tracking.closed_loop` accept `simultaneous_science_band_specs`: passbands outside the Y/J/H/K letter table, each with a center, width, zero-point band, and relative transmission, priced with the star's magnitude in that zero-point band.

Pooled bands follow one rule in all three consumers. The run's own band is the custom band containing the grid center, else the listed letter nearest it; its zero point prices the run's photons, including the amplitude servo's chip-input rate, and the pooled list must include it. No two pooled bands may overlap (repeated letters included); bands that share an edge do not. `fringe_tracking.closed_loop` clips each band's photons on that band's own detector set, and `diagnostics.fringe_observability` accepts the same pooling parameters and stacks one Fisher block per band, each band's counts clipped on its own detectors and weighted (lambda_ref / lambda_b)^2 as OPD information, so the bright-port piston CRLB that sensitivity consumes includes the sibling chips. It assumes the sibling chips share this chip's tracker response shape and that the piston is one OPD in all bands. Background stages that omit `band` infer the nearest band they support, so a 0.70 um grid still resolves to I now that V and R are in the shared band table.

`ao.pyramid_wfs` accepts `wfs_segments_um`, a list of `[start, stop]` spans. The WFS budget then integrates the scene star's SED (log-linear between band effective wavelengths) over the spans and scales its noise from the photon-weighted harmonic mean wavelength, which is exact for a detector that pools all its photons.

V and R Vega zero points (Bessell et al. 1998) join I, Y, J, H, and K. Both ground sky stages accept band I, with 19.52 mag/arcsec² at Cerro Armazones and Maunakea: the packaged SkyCalc radiance averaged over the Cousins I span, 0.72 to 0.88 um (about 700 ph/s/m²/um/arcsec², mostly OH lines). A narrow grid inside I should set `sky_mag_arcsec2`; the NAYRA O2 A band (0.745 to 0.780 um) averages 444 ph/s/m²/um/arcsec², 19.96 mag/arcsec², which `examples/nayra_eelt_o2.toml` sets.

Detector and characterization stages log a warning when their `band` is not the band nearest the wavelength grid center.
