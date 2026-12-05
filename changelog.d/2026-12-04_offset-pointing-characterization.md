---
date: 2026-12-04
---
### Added: planet-centered characterization, AO halo and static speckle lines, chromatic piston

`characterization.spectro` accepts `pointing = "planet"`. The retuned chip's modes then point their single-mode acceptance at the known planet. The planet couples as an on-axis source would. The star couples at c(-p) of its on-axis value, common to all sub-apertures and chromatic. Every field, including each point of the stellar disk, and every published leak fraction is referred to the star-centered coupled star (`leak_fraction_reference`), so nothing divides by c(-p) and a planet that puts the star on a zero of the coupling (1.495 λ/d: 33 mas at 0.76 µm, 54 mas at J, 70 mas at H) runs like any other. `null_floor` is held against the band-mean coupled star (`null_floor_reference_ratio`). Detection mode stays star-centered.

Two stellar terms enter:

- **AO halo:** off axis, every residual aberration couples into the mode at first order, not only tilt. It is independent between sub-apertures and cannot be nulled. It is computed from the AO stage's spatial PSDs, enters the Monte Carlo as an additive field, and is published per AO term (`spectro_halo_leak_fraction*`). The analytic lines keep the interference of the duplicated copies of one physical input, as the Monte Carlo does. Its leak averages down with the frozen-flow intensity correlation time (`halo_correlation_time_s`, 0.48 s for Proxima b at O2, bandwidth 1.04 Hz).
- **Static speckle:** the static wavefront allowance is drawn as one fixed screen (k^-2 spectrum by default, `static_speckle_psd_exponent`, fixed `static_speckle_seed`) and coupled into each off-axis mode by direct overlap. It is part of the star's static input field, which the retuned chip nulls together with the coherent star (`spectro_nulled_static_leak_fraction`). Its wavelength dependence is nearly common to all sub-apertures: across the NAYRA O2 band only 3e-6 of the field lies outside a two-dimensional subspace. `spectro_static_speckle_leak_fraction_unnulled` keeps what a chip ignorant of it would leak.

What the chip cannot null is booked as static leak: the error of its estimate of the star's field (`spectro_calibration_noise_leak_fraction`, one photon per spectral coefficient per physical input per `calibration_time_s`, `calibration_n_spectral_coefficients` = 2 by default) and a drifting share (`static_speckle_drift_fraction`, default 0), which also adds a slow variance with the calibration time as its correlation time (`static_speckle_drift_var`).

The chip's share of the pooled tracker information drops to its star coupling ratio. Its piston covariance is re-solved through the causal Wiener estimator, which needs the band shares `diagnostics.fringe_observability` now publishes (`pooled_band_*`). The payload carries a `stage_type` marker, so it is found under any instance ID (the old ID-prefix lookup remains for older payloads), and planet pointing or the chromatic piston without an observability stage raises instead of assuming this band tracks alone. The information scale is evaluated as `1 / ((1 - s) + s r)` and raises when no tracker information is left. Sensitivity's piston RMS floor (`fringe_observability_piston_floor_nm`) bounds the on-star and re-solved covariances each on its own before they are differenced. The piston leg's averaging bandwidth follows the re-solved residual. On that chip, the grating's sky-tilt decenter jitter is superseded by the halo. The coupler walk-off enters along a dispersion axis held at `grating_dispersion_axis_offset_deg` (default 90 degrees) from the star-planet line.

`chromatic_piston = true` adds the piston between this band and the other pooled tracker bands from air's dispersion (Ciddor 1996). The dry term is fed forward from the J and H estimate by default, as one trim at the design bin with a fractional calibration error (`chromatic_piston_feed_forward_error`, default 0.05). The design-bin remainder is tracked on the chip's own starlight with an ideal per-input phase sensor and the tracker latency; the dispersion slope across the band is left (`spectro_chromatic_piston_slope_leak_fraction`). Both survive a scalar-only upstream piston and a Monte Carlo run.

`awg_window_um` is checked against the detector grid's edges and refused for the MKID spectrograph; its rates are flat-density estimates (`awg_rate_model`). The window's share of the band uses the same detector edges as the check, a single-bin grid is centered on its detector wavelength, and a window spanning the whole grid no longer fails the AWG check by roundoff. Planet pointing and the chromatic piston declare their `wavefront` read.

`characterization.hdc_ccf` documents `species_detection_snr` as the achieved significance of the cross correlation weighted `H dP / v`, not the optimal generalized-least-squares filter, so it is conservative. Two featureless albedos 1% apart, in the Proxima O2 setup, give 0.4% of the real O2 significance through the stellar and telluric lines that modulate their difference. `injection.grating_coupler` folds `geometry` into its cache key for the optional iris.

`examples/nayra_eelt_o2_proxima.toml` characterizes planet-centered with the chromatic piston on. `examples/test/nayra_eelt_o2_proxima_star_centered.toml` is the star-centered comparison. Configs without `pointing` or `chromatic_piston` are unchanged.

### Added: sub-aperture iris

`ao.pyramid_wfs` `iris_fraction` stops every photonic sub-aperture in the pupil, with the mode still matched to the full sub-aperture. The setting works in detection and in characterization.

- **AO filters:** the piston, tilt, and Strehl filters act over the stopped pupil.
- **Star's coupling:** `injection.ideal` scales the star's point-source and diffuse coupling (`ruilier_cassaing.iris_coupling_ratios`). The sky stages see the diffuse share through `diffuse_transmission_fraction`.
- **Off-axis coupling:** sensitivity, the chip optimizers, `planet_throughput`, and both characterization stages use `c(r; x) / c(0; x)`.
- **Fiber injection:** `injection.single_mode_fiber` refuses an iris.
- **Grating couplers:** behind an iris the coupler factor, its jitter derivatives, and its diffuse share come from the stopped pupil's overlap with the walked-off grating mode.
- **Ideal injection:** with `chromatic_coupling_rolloff` the iris factors follow the mode ratio bin by bin; an iris with `apply_strehl_coupling = false` is refused.
- **Null transmission map:** uses the iris coupling. The disk-eigenmode basis of the chip optimizers refuses an iris.
- **Chromatic piston:** averages over the stopped aperture.

The default, open, leaves every result unchanged.

New comparison configs:
- `examples/test/nayra_eelt_o2_proxima_iris.toml`: a 3.228 m iris, `2.405 lambda / (pi theta)` for Proxima b at 0.7625 um.
- `examples/test/nayra_eelt_iris_owa.toml`: the J config at J = 5 with the iris at 100, 70, and 50% of the sub-aperture.

