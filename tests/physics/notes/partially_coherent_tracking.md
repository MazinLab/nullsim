# Piston Observability of a Resolved Star

This note covers `partially_coherent_channel_count_response` in
`physics/fringe_observability.py`, and the disk-source options that use it:
`observability_source` on the torch chip optimizer and `fiber_crlb_source` on
`fringe_tracking.closed_loop`.

## Counts and Jacobians

A resolved star is an incoherent sum of points. At one wavelength its chip
inputs have coherence `Gamma = <e e^H>`, and any factor `Gamma = sum_k r_k
r_k^H` (the disk-coherence rows of `physics.characterization.
disk_coherence_rows`) serves as a set of incoherent fields. Output `b` of the
chip `U` receives

```text
P_b = sum_k |E_bk|^2 = [U Gamma U^H]_bb,     E_bk = sum_m U_bm r_km.
```

A piston `p_m` multiplies input `m` by `exp(i k p_m)`, `k = 2 pi / lambda`,
in every row, so `dE_bk/dp_m = i k U_bm r_km` and

```text
dP_b/dp_m = 2 Re sum_k conj(E_bk) i k U_bm r_km = -2 k Im(U_bm G_bm),
G_bm = sum_k conj(E_bk) r_km = sum_n conj(U_bn) Gamma_mn.
```

A fractional intensity `delta_m` scales input `m` by `sqrt(1 + delta_m)`,
so `dE_bk/ddelta_m = U_bm r_km / 2` and `dP_b/ddelta_m = Re(U_bm G_bm)`.

Counts are `n_b = c_b P_b` per wavelength bin, summed over a channel's bins
with their Jacobians. The rows are one source: their powers and derivatives
add before the Poisson weighting `1/n_b`. Treating each row as a separate
measurement (as the optimizer treats delay states) would count the light of
every row in every output with its own noise, which is wrong.

With one row `r_1 = e` this is the point-source response
(`spectral_channel_count_response_matrix`). Contracting over rows first costs
one pass over the modes per output, so `K` rows cost little more than one.

## Why a near-null output loses its information

Take two inputs of unit total intensity and coherence `V` into a 50:50
combiner, with differential phase `phi`:

```text
n_pm = (N / 2) (1 +- V cos phi),     dn_pm/dphi = -+ (N / 2) V sin phi,
F(phi) = sum (dn/dphi)^2 / n = N V^2 sin^2 phi / (1 - V^2 cos^2 phi).
```

For `V = 1`, `F = N` at every phase off the null and tends to `N` at it: the
dark output's `(dn)^2 / n` stays finite as `n -> 0` because `dn` vanishes
like `sqrt(n)`. At the null itself `F` is that limit, a 0/0 form, not a
value the counts define.
For `V < 1` the dark output never goes below `N (1 - V) / 2`, and near the
null, `phi = pi + eps`,

```text
F ~ N V^2 eps^2 / (1 - V^2 + V^2 eps^2),
```

which is zero at the null. The information a point source keeps in a dark
output is the `V -> 1` end of a limit that any resolution breaks. The test
`test_partially_coherent_pair_fisher_falls_at_the_null_with_visibility` pins
`F(phi)` for `V = 1, 0.99, 0.9, 0.5`.

For KILO's design chip at J = 4 (1 mas star, 87 m baseline) four bright
output channels per chip receive 0.3 to 1.6 counts per frame on axis and
16.7 to 18.0 from the disk. The four-channel piston bound with intensities known
is 2.69 nm for the point and 4.21 nm for the disk; the paper's independent
script (`concurrent_tracking.py`, an 8 x 16 Gauss-Legendre disk) gives the
same point value and 4.2096 nm against this module's 4.2102 nm (41 x 16
trapezoid), a quadrature difference.

## Count normalization in the tracker

The detector stages price the star on axis. `fiber_crlb_source = "disk"`
recovers the detector's one conversion from power to counts at each
wavelength and arm, the arm's total unclipped rate over its total chip-output
power summed over every output (a per-output ratio would divide an exactly
dark output's zero rate by roundoff). It rescales the disk rows at each
wavelength and arm to the on-axis total power, so the star's total rate is
unchanged and only its distribution over outputs moves; the rescaling is the
disk-averaged off-axis coupling loss, about 1e-4 for 1 mas on 3 m
subapertures, which the paper script omits. Only then does the
per-output, per-AWG-group SNSPD cap act, on the disk's counts and Jacobian
rows together, as the on-axis path caps its rates. The tracker's published
usable rate and clipping flag stay the on-axis ones
(`tracker_rate_source = "on_axis"`).

## Floors

None of these paths floors a row's variance at one count, as the audit stage
`diagnostics.fringe_observability` does (`whiten_response_matrix`,
`noise_floor_counts = 1`). The optimizer's tracker term whitens with
`sqrt(max(P, eps))`, `eps = tracker_observability_eps` (1e-12 in field-power
units, far below any lit output), and the joint and amplitude terms with
`sqrt(P + b)`, `b` a fraction (1e-8 by default) of the arm's input power. The
tracker's Fisher bound uses the counts plus `dark_rate_hz_per_channel`, and
drops rows with zero signal.
