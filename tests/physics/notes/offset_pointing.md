# Offset Pointing, Iris, and Chromatic Piston Notes

This note covers `physics/offset_pointing.py`, the iris and walk-off
generalization of the Ruilier overlap in `physics/ruilier_cassaing.py`
(`pupil_mode_overlap`, `pupil_mode_overlap_derivatives`), and
`physics/chromatic_piston.py`. The use case is NAYRA's O2 chip pointed at
Proxima b (37.3 mas, 1.69 lambda/d at 0.7625 um for d = 7.13 m) while the J
and H chips stay on the star and carry the fringe tracking.

## Overlap with an iris and grating walk-off

Write the pupil in units of the full sub-aperture radius, `v = r / R`. The
source is a plane wave from sky offset `s` (a 2D vector in `lambda / d`), so
its phase is `pi s . v`. The mode written in the pupil plane is the Gaussian
`exp(-rho^2 |v - w x|^2)`, with `rho = R / W` and `w = u / rho` the walk-off
of the grating mode's pupil image at mismatch `u` (see `grating_coupler.md`,
section Feed mapping). An iris of radius `x R` stops the pupil. The coupled
power over the power incident on the full sub-aperture is

```text
|c|^2 = |int_disk(x) M E d^2r|^2 / (int |M|^2 d^2r * pi R^2),
```

which gives `c = (sqrt(2) rho / pi) int_0^x v dv int dphi M exp(i pi s.v)`.
The azimuthal integral of `exp(A cos phi + B sin phi)` is `2 pi I0(Z)` with
`Z^2 = A^2 + B^2` for complex `A`, `B`. Here `A = 2 rho u v + i pi v s_x`
and `B = i pi v s_y`, so one radial quadrature remains. Each derivative in
`s` brings down `i pi v (cos phi, sin phi)`, which turns into
`A_j I1(Z) / Z` and `delta_ij I1(Z)/Z + A_i A_j I2(Z)/Z^2`. The Laplacian
kernel is `-pi^2 v^2 I0(Z)` by the recurrence `2 I1/Z + I2 = I0`.

Checks, all in `tests/physics/test_offset_pointing.py`:

- With `x = 1`, `u = 0` it equals `sqrt(0.8145) * angular_coupling_amplitude`
  to 1e-13 (Bessel `I0(i y) = J0(y)`), so the pinned KILO function is the
  open-iris limit.
- `|c(0)|^2 = geometric_coupling_limit(rho)` for any `rho`.
- A direct 2D polar quadrature of the shifted-mode overlap agrees to 1e-10
  with iris, walk-off, and a general `s`.
- At `s = 0` the walk-off gives the top-hat passband, 0.33% below
  `exp(-u^2)` at the 1 dB point, and at small `s` the phase `u xi` with
  `xi = (pi / 2 rho) s`: both are the grating note's numbers.

### Iris optimum

`d c / d x` is proportional to `x exp(-rho^2 x^2) J0(pi s x)`. The planet's
coupled power therefore peaks where the iris edge reaches the first zero of
`J0(pi s u)`:

```text
x* = j_01 / (pi s),   D_iris = j_01 lambda / (pi theta) = 0.7655 lambda / theta.
```

For Proxima b at 0.7625 um that is 3.228 m. There the planet couples 0.01684
and the star 0.0820. The optimum is flat: 3.21 m gives 0.01684 and 0.0805.
Open, the planet couples 0.001720, which is 0.211% of the on-axis 0.8145.

## Pointing offset

With the mode's acceptance centered at sky position `p`, a source at `q`
couples with `c((q - p) d / lambda)` (`pointed_coupling_amplitude`). The
star's amplitude `c(-p d / lambda)` is common to all sub-apertures and
signed. It varies across the band because `s` scales as `1 / lambda`.

Every field is referred to the mode's on-axis coupling `c(0)`, the
star-centered coupled star: a source at `q` has relative field
`c(q - p) / c(0)` (`ModeAcceptance.relative_amplitude`), and every leak
fraction is a fraction of the star-centered star. Nothing divides by the
star's own `c(-p)`, so a planet that puts the star on a zero of the coupling
(1.495 `lambda / d`: 33 mas at 0.76 um, 54 mas at J, 70 mas at H for NAYRA)
runs like any other. A config's `null_floor` stays relative to the
band-mean coupled star (the optimizer's reference power scales by that
ratio, published as `null_floor_reference_ratio`).

A grating mode has a fixed size on the chip, so its pupil image scales as
`lambda` and `rho = rho_opt lambda_c / lambda`. `mode_matched_wavelength_m`
switches this on. The pinned `angular_coupling_amplitude` holds `rho` fixed,
which is a good approximation for star-centered planet coupling. For the
star at the zero it is not: the band-averaged star coupling is 1.1e-5 with
the chromatic `rho` and 4.1e-5 with it fixed.

Each point of the stellar disk has its own `c(q - p)`. At the zero
`c(q - p) ~ grad c . q`, so a uniform disk of radius `R_*` couples
`|grad c|^2 R_*^2 / 4`. For Proxima (1.02 mas) that is 1.3e-5 at band
center, as large as the point star's band average. The disk must be
evaluated per point, not by the on-axis factor.

## Tilt

A differential sky tilt `delta` of one sub-aperture moves its acceptance to
`p + delta`. For `delta ~ N(0, sigma^2 I_2)` per axis (`sigma` in
`lambda / d` at each bin), Taylor expansion of `c` gives

```text
E[c]   = c + (sigma^2 / 2) lap c                         + O(sigma^4)
Var[c] = sigma^2 |grad c|^2 + (sigma^4 / 2) sum |H_ij|^2  (+ omitted sigma^4 grad c . third derivative)
```

(`tilt_moments`). On axis the gradient vanishes and the Hessian term is the
leading one. Off axis the variance is first order. At the zero of `c` the
mean field is pure second order and the variance is `sigma^2 |c'|^2`. A
log-field expansion `c (1 + ...)` divides by zero there, so the Monte Carlo
must carry the field itself: `E_m = A_m c(p + delta_m)`, exactly
(`pointed_coupling_amplitude` with pointing `p + delta`), or to `O(sigma^3)`
as `c + g . delta + delta H delta / 2`. The expansion holds for `sigma`
below about 0.3 `lambda / d`, the scale on which `c` changes. The NAYRA O2
residual is 0.008 to 0.009 `lambda / d`. Brute-force draws at 0.03
`lambda / d` match the variance to 1% and resolve the second-order mean
shift on axis, at 1.69, and at the zero.

### Null from independent per-sub-aperture fluctuations

Let the stellar field be `E_m = c_m`, with fluctuations `dc_m` independent
between sub-apertures, variance `V`, and mean field `cbar` common to all.
Dark rows are orthogonal to the uniform vector, so the mean field nulls at
every wavelength, whatever `cbar(lambda)` does. The mean leak in dark port
`p` is

```text
<P_p> = sum_m |U_pm|^2 V = ||U_p||^2 V,
```

in units of one sub-aperture's incident starlight. With duplicated chip
inputs (NAYRA's 18 physical inputs on 36 chip inputs) the copies of one
physical input carry the same fluctuation, so they interfere:
`<P_p> = sum_g |sum_{m in g} U_pm b_m|^2 V / b^2`. A row antisymmetric in a
pair cancels it, a symmetric one doubles the per-input sum. A spectro row
that collects the planet is symmetric in each pair (the planet's copies are
equal), so it sees about `1 / N_phys` per unit-norm port, not `1 / (2 N_phys)`.
`characterization.spectro` groups the analytic lines this way, as the Monte
Carlo groups its draws. Relative to the coupled
star, `N |cbar|^2`, the null per port is `||U_p||^2 V / (N |cbar|^2)`. For
unit rows and `N = 2` this is `V/2`, the usual "difference variance over 4".
Summed over a complete set of `N - 1` dark rows it is `(N - 1)/N` of
`V / |cbar|^2`. The figure of merit used below is `V / (N eta_p)`: leak per
unit-norm dark port, relative to the whole star, per unit planet coupling.
That is a contrast up to the planet's own dark-port throughput factor.

### All aberrations, not only tilt

Off axis, every residual aberration couples at first order, not just tilt.
The field change is `dc = i int M exp(i pi s.v) phi d^2v`. The Fourier
kernel of that overlap is the coupling pattern shifted by `d k`, so for a
stationary isotropic screen

```text
E|dc|^2 = int Phi(k) |c(s + d k) - c(s) c(d k) / c(0)|^2 d^2k
```

(`phase_screen_coupling_variance`). The second term removes the piston an
on-axis mode measures. On axis the bracket vanishes, so the first-order term
is pure piston, as it should be. Off axis this is the AO halo at the mode's
pointing, collected by the mode. Two limits pin it. A white `Phi` with no
piston removal gives `Phi eta_d / A` (antenna theorem,
`DIFFUSE_SINGLE_MODE_ACCEPTANCE`) at any `s`. A screen with structure only
at `k << 1/d` gives the tilt variance above.

The halo is taken independent between sub-apertures. For the servo-lag
spectrum at 1.69 `lambda / d`, the translated aperture kernels of nearest
neighbours (7.24 m apart) correlate at 0.3% along the offset and 3% across
it, and one aperture's pseudo-covariance is about -5% of its variance; only
the independent part is necessarily beyond coherent retuning.

With the `ao.pyramid_wfs` residual PSDs for Proxima at O2 (servo lag
0.0058 rad^2 as `k^(-5/3)` to `k_dm = 2.55` per meter, WFS noise 0.0087 rad^2
flat, fitting 0.25 rad^2 beyond `k_dm`), the planet-centered star gets
`E|dc|^2 = 7.4e-5`. Servo lag supplies 6.4e-5 of that, WFS noise 1.0e-5,
and fitting 1e-7. The tilt alone gives 8.1e-7, about 90 times less. The
servo-lag PSD rises toward low `k`, and the star at 1.69 `lambda / d` samples
it at `k = 0.24` per meter. The static WFE allowance (35 nm, 0.085 rad^2)
would add about 9.5e-5 if spread flat to `k_dm`. That is a static,
chromatic (phase scales as `1 / lambda`) error per sub-aperture, and its
spectrum is an assumption.

With the `k^-2` spectrum of polishing and non-common-path errors, from
`1 / D_telescope` to `k_dm`, the same allowance gives 1.45e-3. That is more
than the coherent star's own coupled power there (`S |c(-p)|^2 = 1.2e-3`).
Of it, 1.2e-3 comes from scales below a sub-aperture, so it is speckle, not
static tilt that alignment would remove. Left un-nulled, it would leak 1.4e-4 of the
star-centered star per unit-norm port, twenty times the dynamic halo.

### Halo correlation time

Under frozen flow at velocity `V`, the screen's component at `k` rotates in
phase at `k . V`, so the coupled field has autocovariance
`R(tau) = int P(k) exp(2 pi i k . V tau) d^2k` with
`P = Phi |c(s + d k) - c(s) c(d k) / c(0)|^2`. The field is circular
Gaussian, so the leaked intensity has autocovariance `|R(tau)|^2`. Its time
average over `T` has variance `Var(I) tau_I / T`, with

```text
tau_I = int |R|^2 dtau / R(0)^2 = int G(kappa)^2 dkappa / (V (int G dkappa)^2),
```

by Parseval, `G` the marginal of `P` along the wind
(`halo_intensity_correlation_time_s`, averaged over wind direction). In the
`sigma^2 / (2 f T)` convention the halo leg's bandwidth is `1 / (2 tau_I)`.
For Proxima b at O2 (all three AO terms, V = 9.0 m/s) `tau_I` is 0.48 s,
0.60 of the crossing time `d / V`, so the bandwidth is 1.04 Hz. The earlier
choice, the carrier frequency `|p| V / lambda` = 2.1 Hz of one Fourier
component, is the rate at which that component's phase turns, not at which
the intensity decorrelates. A time-domain sum of `R(tau)` on a Cartesian `k`
grid gives the same `tau_I` to 2%. The WFS noise term decorrelates faster
than frozen flow, so the value is conservative for it, and intensity beating
with a static field in the same port, which decorrelates on `int R dtau`, is
not included.

### The static speckle is nulled with the star

A static aberration adds a fixed complex term `s_k(lambda)` to sub-aperture
`k`'s coupled star, so the star's input to the chip is the fixed vector
`c_k = a(-p) + s_k`. A chip that knows that vector nulls it like any static
field. What survives depends on three things:

- **Chromatic part:** the part of `c_k(lambda)` whose spectral dependence
  differs between sub-apertures.
- **Calibration noise:** the error in knowing `c_k`.
- **Drift:** change within one calibration.

`power_law_phase_screen` and `screen_coupled_field` draw one screen over the
whole pupil and couple it by direct overlap. Their ensemble variance matches
`phase_screen_coupling_variance` to 3% (40 screens, 16 sub-apertures).

For the 18 NAYRA sub-apertures, 5 screens, and the coherent star included,
here is how much of the field power lies outside the best fixed subspace:

| Span | Outside 1-D | Outside 2-D |
|---|---|---|
| 0.745-0.780 um | 5.9e-4 | 2.9e-6 |
| R = 120000 window (0.7590-0.7716 um) | 7.6e-5 | 4.8e-8 |

The variation is nearly common. Here the speckle carries 1.5 times the
coherent star's power. `characterization.spectro` therefore puts the drawn
speckle into the star's field that the optimizer nulls and the leak
evaluation uses (`StaticStarField` on the acceptance, added by
`star_amplitude`).

Two approximations. The screen is evaluated at the stellar disk's center and
its field added to every disk point; each point would couple the screen
through its own overlap, which matters where the coherent coupling has a
zero inside the disk. And the halo and the speckle are computed without the
grating walk-off, which holds to first order with the dispersion axis
perpendicular to the offset (`grating_dispersion_axis_offset_deg = 90`).

A drifting share of the speckle (`static_speckle_drift_fraction`) is left
un-nulled. Its leak is a circular Gaussian field's intensity, so it
fluctuates by its own mean; each calibration resets it, so it adds a slow
term with the calibration time as its correlation time
(`static_speckle_drift_var`) besides its mean leak.

### Calibration noise

The chip nulls an estimate. What it is assumed to know: its own unitary at
every wavelength exactly, and a basis of `K` spectral shapes, fixed in
advance, that spans each physical input's field across the band (the table
above needs `K = 2` to reach the quoted floor). What it estimates: the
complex coefficient of every shape at every physical input, from its own
photons over the calibration time `T`, with independent errors of
`E|da|^2 = 1` photon per coefficient (the heterodyne limit; a measurement of
only the needed quadratures halves it), and no photons spent on probing
beyond that exposure. Nulling the estimate leaves `K ||r||^2` photons in a
port with row `r`, whatever the star's brightness. Relative to the `N`
star-centered stellar photons on that chip in `T`, the leak is
`K ||r||^2 / N` per port (`calibration_n_spectral_coefficients`, default 2).
Duplicated inputs share their physical input's error.

For Proxima b planet-centered at O2, the coupled star (with the speckle's
light) gives about 7.8e5 photons per arm per second, and the star-centered
star 2.8e8 for both arms. With `K = 2` the leak is 1.4e-8 of the
star-centered star per unit-norm port: negligible.

## Combining with the grating coupler jitter

`injection.grating_coupler` draws one `z` per sub-aperture for
`sky_tilt_decenter` (`xi = 1.401 s` along the dispersion axis) and one for
`pupil_shear_tilt`. The decenter term is the same physics as this overlap,
in the 1D Gaussian approximation of the grating mode. Its amplitude factor
`exp(-xi^2/2) = 1 - 0.981 s^2` is the small-`s` limit of the Ruilier overlap,
`1 - 0.982 s^2`. Its phase `u xi` is the first-order walk-off cross term
reproduced above. So, for one draw:

- On a star-centered chip the existing grating model already carries the
  sky tilt consistently to second order. Do not add `tilt_moments` there.
- Behind an iris the 1D Gaussian product no longer describes the coupler:
  the stopped pupil's spot is not the Gaussian it assumes.
  `injection.grating_coupler` then takes the factor from the joint overlap
  `c(s; x, u) / c(0; x, 0)` (decenter as a sky offset along the dispersion
  axis), the jitter basis and Hessian from its log derivatives (in `u` by
  central differences), and the diffuse share from the noncentral chi-square
  with the stop at `x R`. At `x = 1` the open-pupil Gaussian model is kept;
  the overlap differs from it by 0.3% at the 1 dB point.
- On an offset chip, drop the `sky_tilt_decenter` term from that chip's
  jitter basis and Hessian. Evaluate the star's field as
  `c(-(p + delta) d / lambda, u_m(lambda))` with the walk-off of each
  coupler. Share the draw: `delta_x = sigma z_xi` along the dispersion axis,
  plus an independent `delta_y`. Keep `pupil_shear_tilt` unchanged, since
  pupil shear is not a sky offset.
- The higher-order aberration term above (the AO halo) is not in the grating
  jitter draw. `characterization.spectro` draws it separately, as an
  additive circular Gaussian field per physical input in the realized-null
  Monte Carlo, with its own averaging leg at `1 / (2 tau_I)` (section Halo
  correlation time) rather than the slow systematic budget.

## Walk-off and orientation

Off axis, the grating's walk-off couples to the offset at first order in
`u`. For the O2 coupler (1 dB width 45 nm, `L = 46.8` nm, `u = -0.38` to
`+0.37` across the band) these are band-averaged star couplings relative to
the on-axis passband:

| Case | Along dispersion | Across dispersion | No walk-off |
|---|---|---|---|
| planet-centered | 0.0036 | 0.0019 | 0.0021 |
| star on the zero | 0.0031 | 3.0e-5 | 1.4e-5 |

The zero survives only for a star-planet line across the dispersion axis.
Field rotation turns that line over a track unless the chip is derotated.

The 1 nm RMS coupler center scatter (`nayra_eelt.toml`) makes the star's
off-axis field differ between couplers. In leak per port per unit planet
coupling, that is 3e-7 along and 2e-8 across the dispersion axis for
planet-centered pointing. A per-coupler complex gain removes little of the
along-axis part, because the error is not a constant across the band.

## Chromatic piston

### Refractivity

`ciddor_refractivity` implements Ciddor (1996, Appl. Opt. 35, 1566): Peck &
Reeder dry-air dispersion at 450 ppm CO2, Ciddor's water term, and the
CIPM-81/91 compressibility. It matches all 14 Ciddor check values of the
NIST Engineering Metrology Toolbox (300 to 1700 nm, -40 to 50 C, 60 to
120 kPa, 0 to 100% RH) to under 5e-10. The water partial pressure is the
input; the test applies Ciddor's enhancement factor to the NIST page's
IAPWS saturation pressures.

Dry air's refractivity is a fixed spectral shape times density, so
`(N(lambda_b) - N_t) / N_t` is independent of pressure and temperature
(`dry_air_chromatic_fraction`). At 0.7625 um it is 0.00623 against
1.26 um, 0.00768 against 1.63 um, and 0.00278 against 0.90 um.

### Which wavelength pair

An achromatic actuator (delay line, deformable mirror) corrects the path it
was told, referenced to the wavelengths its sensor measured. The residual on
chip `b` is `X (N(lambda_b) - N_ref)`, with `X` the raw atmospheric column.
The AO deformable mirror references the pyramid WFS
(`wfs_sensing_wavelength_um = 0.95` for Proxima), and the fringe tracker then
measures and removes what is left at its own wavelengths. Wherever the
fringe tracker's command applies to the O2 chip, the WFS term cancels and the
pair is `(lambda_b, N_t)`. `N_t` is the information-weighted refractivity of
the tracking bins, with weights photons over `lambda^2`.

The chromatic term has the raw piston's spectrum, half its variance below
0.2 Hz, far inside both loops. Only if the tracker's correction were withheld
from the O2 chip would the pair become `(lambda_b, lambda_WFS)`, a fraction
of 0.0035 at 0.95 um, and then only at frequencies the AO loop rejects.

Because the dry fraction is a constant, the J and H estimate scaled by
`N(lambda_b) / N_t` and applied to the O2 chip's own phase shifters removes
the dry term in feed-forward. This works to the extent that the tracked
piston is atmospheric. Vibration and fiber or chip paths are achromatic or
have glass dispersion, and they would be mis-scaled by 0.7%.

Two things limit it (`chromatic_piston_fractions`). The J and H bright
ports see the residual after the AO command, so the raw column `X` the
feed-forward needs is reconstructed from the deformable mirror commands plus
the residuals; a fractional calibration error `e` of that reconstruction
leaves `e D_dry X` (`chromatic_piston_feed_forward_error`, default 5%,
added in quadrature since its sign is unknown). And the trim is one scalar
at the design bin, while `D_dry` changes across the band: 0.006888 at
0.7590 um, 0.006728 at the design bin, 0.006563 at 0.7716 um (Proxima's
61/39 J/H weights), so `g(lambda) = f(lambda) - f(lambda_d)` is left at
every other bin with or without feed-forward. For Proxima that is 0.17 nm
at the R = 120000 window edges and 0.55/-0.37 nm at the 0.745/0.780 um band
edges, 0.29 nm RMS over the band, for the 1.19 um raw piston.

### Tracking the remainder

The O2 chip tracks the design-bin remainder `a X` on its own starlight. Its
sensor is taken as ideal: each physical input's phase is measured with
variance one over the photons that input delivers, `R / n` with `R` the
coupled stellar rate of both arms, so every unit differential direction has
one-sided noise density `2 (lambda / 2 pi)^2 n / R`. The prior is the
mean-referenced raw piston PSD rescaled to a unit differential direction
(`n / (n - 1)`; the per-aperture mean-referenced value is `(n - 1) / n` of
it), through the iris when one is set. The error is the causal Wiener MMSE
plus the tracker loop latency's structure function. It enters the Monte
Carlo as the piston covariance `e^2 (I - J/n)` (or, without a covariance,
added to the scalar piston RMS, which the Monte Carlo uses only then), and
the analytic line projects it the same way,
`e^2 (sum_g |r_g|^2 - |sum_g r_g|^2 / n)`. The slope `g(lambda)` is never
tracked and is not in the Monte Carlo; it is an analytic line.

For Proxima b at O2 with 5% feed-forward error, `a = 8.4e-4` (7.7e-4 with a
perfect trim), 1.0 nm before tracking; the tracked residual is 0.61 nm per
aperture against 8.7e4 photons per input per second.

### The tracker's information scale

With the chip pointed off the star its tracker photons drop to the star
coupling ratio `r`, and the pooled CRLB is scaled by
`kappa = 1 / ((1 - s) + s r)`, `s` this band's photon-weighted share of the
pooled Fisher information (evaluated in that form, which does not round to
zero for `s = 1` and tiny `r`; with no information left, `s = 1` and
`r = 0`, the stage raises). That is exact only when this band's Fisher matrix
is a multiple of the pooled one. The general update is
`F' = F - F_b + r F_b` before the temporal estimator, and a retuned chip or
the speckle can move this band's information between differential
directions, so a direction mostly measured by O2 loses more than `kappa`
says. The covariance is re-solved through the causal Wiener estimator at
`kappa` times the CRLB, sensitivity's piston RMS floor
(`fringe_observability_piston_floor_nm`) bounds the on-star and re-solved
covariances each on its own before they are differenced, and the piston
leg's averaging bandwidth follows the
re-solved residual (combined harmonically with the chromatic residual's).

### Raw piston spectrum

`differential_piston_psd_m2_per_hz` is the Conan et al. (1995) aperture-
filtered von Karman differential piston of
`von_karman_differential_piston_rms_m`, carried by one frozen layer and
averaged over wind direction relative to the baseline. Its integral equals
that function's variance to 2e-4. `mean_referenced_piston_psd_m2_per_hz`
averages, over sub-apertures, the PSD of each piston relative to the pupil
mean, `(1 / 2N^2) sum_ij S_ij`. The common piston drops out.
`frozen_flow_piston_psd` in `aperture_filters.py` is for the AO residual
power laws, not von Karman, and has no baseline term, so it was not reused.
`causal_wiener_mmse` and `half_variance_frequency_hz` from
`fringe_tracking.py` are reused.

For the 18 packed NAYRA sub-apertures (d = 7.133 m, r0 = 0.157 m, L0 = 22 m,
9 m/s), the mean-referenced raw piston is 1.03 um at zenith and 1.22 um at
airmass 1.4. Half its variance lies below 0.20 Hz. The chromatic remainder
against the information-weighted J and H tracker (Proxima: 61% J, 39% H) is
6.9 nm at zenith and 8.1 nm at airmass 1.4.

### Water vapor

At fixed pressure and temperature, humidity displaces dry air. The net
specific refractivity is `-5.0e-5 m^3/kg` in the near-IR, so 1 um of
precipitable water fluctuation is 50 nm of path. Its relative dispersion,
0.7625 um against J, is -1.36%. Humidity and temperature are passive scalars
moved by the same eddies, so their fluctuations scale with their mean
gradients. At Armazones with 5 mm PWV (scale height about 1.75 km), the
humidity term is about 4% of the refractivity fluctuation:
`(dN/drho_w)(drho_w/dz)` against `(N/T)(dtheta/dz)`, which is 8e-11 against
2.3e-9 per meter. That is about 45 nm of the 1.2 um piston, with a
chromatic remainder of about 0.6 nm against the dry 8 nm.

What is implemented and what is assumed: the water vapor refractivity and
its dispersion are Ciddor's (`water_vapor_chromatic_fraction`), but the
amplitude of the humidity fluctuation is not simulated. It enters
`chromatic_piston_fractions` as the assumed share `f_w` of the raw piston
(`chromatic_piston_water_fraction`, default 0.036, the gradient estimate
above), fully correlated with the dry term, so `f = (1 - f_w) D_dry + f_w
D_water`. Long-baseline radio phase data scaled to 7 m suggest PWV
fluctuations of 1 to 10 um over minutes, which would reach the dry term at
the top of that range. Those data are daytime and slow, so the gradient
estimate is preferred for the tracking band.

## Proxima b at O2, planet-centered

Leak per unit-norm spectro port, relative to the star-centered coupled star,
from the physics with the Proxima config's AO residuals (servo lag 0.0056,
WFS noise 0.0085, fitting 0.24, static 0.083 rad^2; Strehl 0.714) and a row
symmetric in each duplicated pair:

| Term | Leak |
|---|---|
| Coherent star coupling (band mean) | 1.9e-3 (5.5e-3 with the speckle, design bin) |
| Nulled static star | from the retuned chip (full run) |
| Calibration noise, K = 2 | 1.4e-8 |
| AO halo: servo lag / WFS noise / fitting | 6.0e-6 / 9.2e-7 / 1.1e-8 |
| AO halo, total | 7.0e-6 (3.5e-6 with the old per-input projection) |
| Chromatic piston, tracked (5% feed-forward error) | 8.0e-9 |
| Chromatic piston, slope | 1.9e-9 |
| Total without the nulled static star | 7.0e-6 |

The planet, on the mode's axis, couples 1 relative to the star-centered
star, times the spectro row's planet throughput.

## Tests

`tests/physics/test_offset_pointing.py`:

- the open-iris limit against the pinned amplitude
- normalization for any `rho`
- the 2D brute-force overlap with iris and walk-off
- the grating note's passband and decenter phase
- the sign change at 1.4948
- the analytic iris optimum
- derivatives against finite differences
- star and planet pointing symmetry
- the star's field finite and odd through the coupling zero; the static
  field added to the star only
- tilt moments against brute-force draws on axis, at 1.69, and at the zero
- the phase-screen variance against the antenna theorem and the tilt limit
- the halo intensity correlation time against a time-domain integral

`tests/physics/test_chromatic_piston.py`:

- Ciddor against NIST
- the pressure and temperature independence of the dry fraction
- the feed-forward error and the dispersion slope
- the PSD integral against the Conan variance
- the two-aperture mean-referenced identity

## Known limitations (review of 2026-12-04)

Model limitations accepted for the final NAYRA runs. Those already stated
in the sections above are not repeated.

- **Feed-forward error.** The 5% default of
  `chromatic_piston_feed_forward_error` is asserted, not derived from the
  J/H measurement noise, command reconstruction, or latency. Chromatic
  piston results are conditional on achieving that reconstruction accuracy
  independently of the tracker.
- **Chromatic tracker sensor.** Every differential mode is measured
  ideally from the whole coupled science rate. The actual bright-port
  response is not used, and the same photons are not charged for also
  measuring the common-band piston, so the tracked remainder is optimistic,
  most of all in the star-centered comparison.
- **AWG window rates.** The AWG SNR and the optimizer weights use the
  band rates scaled by window width (or the full chip band), not the
  window's detected spectrum, which `characterization.hdc_ccf` resolves. In
  a synthetic R = 30000 O2 replay the window detected 0.80 Hz of planet and
  65 Hz of leak, against a width allocation of 1.88 Hz and 106 Hz.
- **Halo bandwidth fallbacks.** With manual amplitude control or without a
  Monte Carlo, the halo's own averaging leg at `1 / (2 tau_I)` can be
  dropped, and the halo then averages at the general bandwidth instead.
- **Calibration basis.** The calibration penalty charges `K` complex
  coefficients, but the optimizer is handed the exact field rather than a
  fit in that basis. A `K` too small for the field gives the same retune
  with a smaller penalty and no out-of-basis residual, so a short basis
  is optimistic.
- **Calibration spectrum.** `_calibration_noise_leak` averages a
  bare-unitary port projection over the band and copies that fraction to
  every bin. A coefficient whose basis function lies mostly outside the
  science window is still charged inside it, and the arm-dependent field
  factors are left out.
- **Tracker information scale.** The scalar `kappa` uses the photon over
  `lambda^2` band shares from before detector clipping, not the retuned
  chip's actual counts, clipping, and row noise.
- **Static field on the disk.** Besides the disk-center evaluation and the
  missing walk-off noted above, the screen overlap uses one mean
  sub-aperture diameter. Near a zero of the overlap this can change both
  the phase and the power of the disk's port leak.
- **Halo draws across wavelength.** Each physical aperture's halo draw is
  reused at every wavelength and is circular. Its chromatic covariance and
  its pseudo-covariance (about -4.7% of the variance for one aperture) are
  not modeled. The spatial correlations (up to about 2.7% between nearest
  neighbors) are noted above.
- **Star-centered iris with a grating.** For a star-centered chip behind an
  iris, the planet's factor is the product of separate angular and grating
  factors, which differs from the joint overlap `c(s; x, u)`. The grating
  also keeps the fixed optimum mode ratio when ideal injection makes it
  chromatic. This affects `examples/test/nayra_eelt_o2_proxima_iris.toml`.
- **Native template LSF.** The product of native templates gets one
  Gaussian correction for the lowest input resolution. A narrow telluric
  line on flat continua is broadened to 97.1% of the instrument width at
  R = 120000 and 87.7% at 240000, under the assumed R = 500000 input.
- **Spectrograph pixels.** At R = 30000 the O2 window has 988 physical
  pixels per arm, but `characterization.hdc_ccf` keeps 493 whole
  resolution-element channels. Each channel is charged two pixels' dark
  counts, and line and mask structure within a pixel pair is lost.
- **Chromatic piston covariance.** The tracked design-bin error and the
  untracked slope share the raw piston, but only their variances are kept.
  With the cross term, the weak-tracker Proxima variance is about 0.70 and
  1.31 times the reported value at opposite edges of the band. The slope
  adds only mean leak, with no instability or temporal leg.
- **Speckle drift in dispersed products.** `static_speckle_drift_var` enters
  the broadband SNR only. The AWG per-bin SNR, the maximum R, and both HDC
  statistics carry only the generic leakage drift. The drift fraction
  defaults to 0 and no shipped NAYRA config sets it, so shipped results
  are unaffected.
- **Tracker penalty and reference field.** The offset tracker penalty is
  evaluated on the star-centered tracker field. The coupled-star reference
  uses bare `b_m^2` weights rather than the per-arm, per-bin transported
  star field that the science projection uses. A static speckle on a weakly
  transmitted input therefore gets the wrong weight in the reference.
- **Native albedo normalization.** The intrinsic albedo normalization is
  weighted by the science chip's planet throughput. A grating or a retune
  toward an absorption feature therefore changes the brightness assigned
  to the same planet.
- **Halo transport phase in the Monte Carlo.** The Monte Carlo halo uses
  the azimuth-averaged magnitude of `stellar_field_factors`. Two copies of
  one input with opposite transport phases cancel in the analytic line but
  reinforce in the Monte Carlo.
- **HDC dynamic leak spectrum.** `characterization.hdc_ccf` builds each leak
  bin as static leak plus the band-average `realized_spectro_floor`. The
  wavelength dependence of the halo and the chromatic slope is flattened,
  so a slope that vanishes at the design bin is charged there at its band
  average.
- **Retuned chip setpoint.** When `spectro_setpoint_trim = false`, the
  planet-pointed chip inherits the star-centered detection chip's setpoint
  bias and dither share (`1/n_dark`), without the retuned actuator response
  or changed bright-port rate. When `spectro_setpoint_trim = true` (the
  shipped NAYRA baseline, with `spectro_n_trim_modes = 2`), the stage
  replaces that share with the spectrograph port's own 1f setpoint trim
  solved behind the spectrograph (with window-weighted lock-in floor and
  per-arm transported coupled star fraction).
- **Grating stop at `x = 1`.** The open Gaussian law at `x = 1` and the
  stopped overlap just below it do not join. At the 1 dB point the powers
  are 0.79433 and 0.79171, and at mismatch 1 they are 0.36788 and 0.34757.
  The published nominal efficiency behind a stop uses the open Gaussian.
- **Iris on `pupil_modes` geometry.** Without AO packing or an explicit
  diameter, the iris stops the tilt filter but leaves the piston and
  Strehl filters at their unstopped fractions. The shipped NAYRA path is
  AO-packed and stops all three.
- **Mixed native and legacy templates.** The native product order applies
  only when every template is native. A mix silently takes the legacy
  order, blurring each factor before multiplication, and gets past the
  native-data rejection in `performance.hdc`.
