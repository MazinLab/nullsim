---
date: 2026-12-04
---
### Changed: NAYRA configs use the grating coupler front end, one config per band

`examples/nayra_eelt.toml` is now the J sub-band run (1.20 to 1.32 um) of a NAYRA with no fiber: each sub-aperture passes a dichroic tree, the HWP, and the PBS, and a lenslet focuses it onto a surface grating coupler (`transport.dichroic_tree`, `injection.grating_coupler`). `nayra_eelt_o2.toml` (O2 A band, 0.745 to 0.780 um) and `nayra_eelt_h.toml` (1.55 to 1.71 um) extend it. All three sweep an F star over J = 3 to 12 with the AO loop rate zipped to the magnitude (4 kHz to J = 7, 2 kHz at J = 9, 1 kHz at J = 12, each the rate that maximizes O2-band Strehl).

Against the fiber config: a 200-across pyramid WFS at 4 kHz on 0.55 to 0.74 and 0.79 to 1.15 um with a 35 nm static wavefront allowance; SkyCalc zenith transmissions per band (0.891, 0.954, 0.979); projected grating couplers (peaks 0.83, 0.85, 0.87); a 10% photometric tap; the physical MZI chip model; chip insertion loss -1.7 dB (O2 -2.2 dB, assumed); tracker, amplitude servo, and tracker piston CRLB pooling the three bands through `simultaneous_science_band_specs`, each band weighted by its full chain to the chip input; physical disk weighting in characterization; a PDI stage; and the corrected exoplanet catalog.

`nayra_eelt{,_o2,_h}_proxima.toml` run one cell on a Proxima-like M5.5V host with catalog magnitudes and add high dispersion cross correlation at R = 30000. Under `examples/test/`, new configs cover today's measured grating couplers and three AO systems. The PM fiber config moved to `examples/test/nayra_eelt_fiber.toml`, and the tuning configs that extend it follow.
