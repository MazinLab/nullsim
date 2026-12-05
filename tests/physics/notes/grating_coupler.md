# Grating Coupler Notes

This note covers `physics/grating_coupler.py`: the passband of a surface
grating coupler fed by a free-space lenslet, its response to beam tilt and
spot decenter, and the mapping from sub-aperture sky tilt and pupil shear to
those two terms. `injection.grating_coupler` wraps it.

## Model and conventions

`x` is the coordinate along the grating in the guided propagation direction.
The incident beam has tangential wavenumber `k_x = 2 pi sin(theta) / lambda`
(`theta` in air from the normal). The grating mode has
`k_g = 2 pi (n_eff(lambda)/lambda - 1/pitch)`, with the pitch chosen so that
`k_x = k_g` at `lambda_c`. Both the spot and the grating mode are Gaussians of
field radius `w` along `x`, the grating being apodized to match. The guided
amplitude is the normalized overlap `int conj(G) E dx`.

With a spot offset `x0` and mismatch `dk = k_x - k_g`,

```text
int exp(-(x - x0)^2/w^2 - x^2/w^2 + i dk x) dx / int exp(-2 x^2/w^2) dx
  = exp(-x0^2 / (2 w^2)) exp(i dk x0 / 2) exp(-dk^2 w^2 / 8)
```

by completing the square. Define `u = dk w / 2` and `xi = x0 / w`:

```text
f = sqrt(eta_peak) exp(-(u^2 + xi^2)/2 + i u xi).
```

The power passband is `eta_peak exp(-u^2)`. Decenter costs `exp(-xi^2)` in
power, achromatic and second order, and adds the phase `u xi`, which is zero
at the matched wavelength and first order away from it.

## Dispersion

For `n_eff` linear in wavelength (constant group index
`n_g = n_eff - lambda dn_eff/dlambda`), using `1/pitch = (n_c - sin theta)/lambda_c`,

```text
k_x - k_g = 2 pi (n_g - sin theta)(lambda - lambda_c) / (lambda lambda_c)
```

exactly. Adding a beam tilt `d theta` adds `(2 pi / lambda) cos theta d theta`.
So

```text
u = (lambda_c / lambda) [(lambda - lambda_c)/L + tau],
L = lambda_c^2 / (pi w (n_g - sin theta)),
tau = d theta / theta_0,   theta_0 = lambda_c / (pi w cos theta),
```

with `theta_0` the beam's divergence (transverse waist `w cos theta`). Every
chromatic term depends on the grating only through `L`, so a measured 1 dB
bandwidth fixes them all and `(w, n_g, theta)` are needed only to quote a
shift per degree. A smaller spot, a steeper angle, or a pre-disperser that
matches the grating's angular dispersion all enter through `L`.

The 1 dB points are `u = -+a_1` with `a_1 = sqrt(0.1 ln 10) = 0.4799`, at
`lambda = lambda_c / (1 -+ a)`, `a = a_1 L / lambda_c`. The full width is
`2 a lambda_c / (1 - a^2)`, which is `0.9597 L = 0.3055 lambda_c^2 / (w (n_g -
sin theta))` to first order, the form of Xiao et al. 2012 (Opt. Lett. 37,
530) Eq. 5. Dropping the `lambda_c / lambda` factor, as the first-order form
does, misstates `u` by 4.8% at the J band edges.

Anchors at 1550 nm and 10 degrees with a fiber-mode spot (`w = 5.2 um`): SOI
(`n_g = 3.9`) gives 37.9 nm against 40 to 50 nm measured. SiN (`n_g = 1.85`)
gives 84 nm against 67 to 80 nm measured. The 78 nm sometimes quoted for SiN
corresponds to `n_g` near 2.0 at 10 degrees, or to normal incidence.

## Tilt

A tilt `tau` moves the passband center by `-L tau`, toward the blue for a
larger incidence angle. In angle, `|d lambda_c / d theta| = lambda_c cos theta /
(n_g - sin theta)`: 12.8 nm per degree for SiN (`n_g = 1.85`, 10 degrees) at
1.25 um. At band center the loss is second order in tilt; elsewhere it is
first order, `d ln|f| / d tau = -(lambda_c/lambda) u`, a chromatic amplitude
slope that differs between couplers.

## Feed mapping

The lenslet images the sub-aperture's sky field onto the grating, matched at
the Ruilier-Cassaing optimum: sub-aperture radius `R = rho W` with `W` the
pupil-plane image of the grating mode and `rho = 1.1209`.

- Sky tilt `alpha` moves the spot by `f alpha`. The spot's own divergence maps
  to `W`, so `xi = pi alpha W / lambda_c = (pi / (2 rho)) s = 1.401 s` with
  `s = alpha d_sub / lambda_c`. A tilt perpendicular to the dispersion axis is
  achromatic and second order.
- Pupil shear `s_p` on the lenslet tilts the focused beam by `s_p / f`, and
  `theta_0 f = W`, so `tau = s_p / W = 2 rho s_p / d_sub`.

The real pupil is a top hat, not a Gaussian. In the pupil plane the grating's
walk-off shifts the mode image by `u W`, and the coupled phase from a sky tilt
is `(2 pi alpha / lambda) <x>`, weighted by `exp(-|r - u W|^2 / W^2)` over the
disk. To first order in `u`, `<x> = 2 u <x^2>_0 / W`. Over the disk,
with `T = rho^2`,

```text
<r^2>_0 / W^2 = [1 - (1 + T) e^-T] / (1 - e^-T),
```

and the Ruilier optimum condition `2 T e^-T = 1 - e^-T` makes this exactly
1/2: `<x^2>_0 = W^2/4`, the untruncated Gaussian value. So the Gaussian model
gets the decenter phase exactly to first order. The third-order term makes the
top-hat phase 1.1% smaller at `u = 0.3`, and the top-hat passband is 0.33%
below `exp(-u^2)` at the 1 dB point and 1.4% below at `u = 0.7`.

`W` scales with wavelength, so `rho` drifts off its optimum across the band
and `<x^2>_0` with it. Across J (`lambda_c = 1.26`, plus or minus 4.8%) the
decenter phase coefficient changes by +7.6% at the blue edge and -7.0% at the
red edge. This is neglected; it skews the phase slightly toward the blue.

## Jitter

`ln f` is exactly quadratic in `(xi, tau)`:

```text
d ln f / d xi  = -xi + i u
d ln f / d tau = (lambda_c / lambda)(-u + i xi)
Hessian = [[-1, i c], [i c, -c^2]],   c = lambda_c / lambda.
```

With unit-normal draws `z` scaled by the jitter RMS, `f(xi_s + sigma z_1,
tau_s + sigma' z_2) = f_s exp(z . B + z . H . z / 2)` exactly, where `B` and
`H` are the derivatives above times the RMS. The stage publishes `B` and `H`
per coupler (mode and arm) and wavelength; `c` uses each coupler's fabricated
center. With aligned couplers at their center wavelength `B` vanishes but `H`
does not: a two-input nuller leaks about `sigma_xi^4 / 4` (6.03e-6 at 0.05
`lambda/d_sub`), so the jitter is carried whenever either is nonzero. With no static error the sky
tilt term is pure phase, `B = i sigma_xi u`. For a flat J band at
`lambda_c = 1.26` and a 150 nm 1 dB bandwidth, `u` has RMS 0.223 over the band,
so a sky tilt jitter of 0.05 `lambda/d_sub` gives `|B|` RMS 15.6 mrad. Its
second-order term, `-sigma_xi^2 z^2 / 2`, is an achromatic amplitude
fluctuation with RMS `sigma_xi^2 / sqrt(2) = 3.5e-3` at the same jitter.

### In the noise budget

`sensitivity.detection_curve` draws `z` per (term, physical mode) in its
realized-null MC on a stream of its own (`mc_seed + 3_000_017`), shared by
both PBS arms and by duplicated chip inputs of one physical mode, and
publishes the basis, Hessian, and seed so the characterization stages replay
the same draws. No part is removed by the fringe tracker: the decenter phase
vanishes at each chip's own coupler center, and NAYRA pools tracker photons
over three bands with separate couplers. The variance is booked in the
amplitude leg of the systematic bandwidth blend, beside scintillation and the
AO wavefront amplitude jitter, so it averages at the amplitude servo's
bandwidth. That is a modeling choice, not physics: an intensity tap cannot
sense the phase term, and changing the amplitude servo settings changes the
assumed correlation time of the grating jitter. The piston-grating beat is in
the total variance but has no bandwidth of its own in the blend.

For independent modes the added mean leak on port `p` is, to first order,
`sum_t sum_g |sum_{m in g} U_pm E_m B_tm|^2` over the total output power
(`physics.realized_null.field_jitter_first_order_leak`). With pure phase
jitter, equal amplitudes, and unit rows, that is `sigma_xi^2 <u^2>` times
`n_dark / N` summed over dark ports. The second-order amplitude term in `H`
adds `sigma_xi^4 / 2` per mode, 3.5% of the leak at 0.05 `lambda/d_sub`.

### Size from the AO model

`ao.pyramid_wfs` publishes the single-axis tilt residual over one photonic
sub-aperture: its temporal, fitting, and WFS-noise phase variances times the
Noll tilt filter `8 J2(x)^2 / x^2` (`physics/aperture_filters.py`, pinned to
`0.448 (d/r0)^(5/3)` for uncorrected Kolmogorov), on the same power-law PSDs
as the piston filter, over the physical packed sub-aperture diameter. Static
WFE is left out. Sub-apertures are drawn independently from that marginal
variance: the tilt common to all of them is not removed, and the spatial
covariance the same PSD implies between sub-aperture tilts (pair correlations
of about -0.18 to +0.07 on the NAYRA J pupil) is dropped. Depending on the
chip row this can raise or lower the leak; it is not a bound. Telescope
vibration and windshake are not in the AO model, so this is a floor on the
real jitter.

## Diffuse light

Off the matched wavelength the grating still radiates `eta_peak` into a
Gaussian, tilted by `u` divergences, so its pupil image shifts by `u W`. By
the antenna theorem a single-mode receiver collects `B lambda^2` times the
fraction of its back-propagated mode that leaves through the stop. The stopped
fraction of `exp(-2|r - s|^2 / W^2)` inside radius `R` is a noncentral
chi-square CDF with 2 degrees of freedom, argument `4 rho^2`, and
noncentrality `4 u^2`; at `u = 0` it is the 0.919 of
`DIFFUSE_SINGLE_MODE_ACCEPTANCE`. At the 1 dB point the diffuse acceptance
falls to 0.893 of its peak, where a point source falls to 0.794. Decenter
tilts the pupil image without moving it and does not enter.

## Assumptions

- Gaussian grating mode matched to the spot. A uniform grating radiates an
  exponential profile, whose best overlap with a Gaussian is about 0.8 and
  whose passband is not Gaussian. `eta_peak` absorbs any such mismatch at the
  peak; the passband shape does not.
- `n_eff` linear in wavelength (constant group index). Group velocity
  dispersion of the grating region is neglected.
- 1D overlap along the dispersion axis. The transverse axis contributes only
  achromatic second-order terms.
- Peak efficiency independent of wavelength (directionality and the bottom
  reflector's phase vary slowly compared with the angular walk-off).

## Literature anchors

Measured peak coupling efficiencies, cited as anchors and not as inputs (not
checked against the full papers): -0.55 dB for SiN at 1550 nm with a back
mirror (Lomonte et al. 2024, Sci. Rep. 14, 4256); -0.50 dB on SOI (Hoppe et al.
2020, IEEE JSTQE 26); -0.58 dB on SOI (Ding et al. 2014, Opt. Lett. 39, 5348);
-1.3 dB with an 80 nm 1 dB bandwidth for SiN-on-SOI (Sacher et al. 2014, Opt.
Express 22, 10938); about -2.2 dB for near-visible SiN with a bottom reflector
(Nambiar et al. 2022, Opt. Express 30, 4327).

## Tests

`tests/physics/test_grating_coupler.py` checks the factor against a direct
quadrature of the overlap with physical `k_x`, `k_g`, tilt, and decenter
(sign included), the 1 dB width against the overlap's own -1 dB points, the
blue shift per tilt, the top-hat pupil overlap for the sky tilt mapping and
the passband, the log derivatives against finite differences, the diffuse
acceptance against a direct 2D integral, and the band average against a dense
mean.
