# Balanced-MZI chromatic cell model (`chip_chromaticity_model = "physical_mzi"`)

Pinned by `tests/physics/test_physical_mzi.py`. Implemented in
`nullsim/physics/clements.py` (`balanced_mzi_transfer`, `physical_mzi_cell`,
`reconstruct_clements_physical_mzi`, `PhysicalMZIChromaticity`) and in the
torch builder `nullsim/stages/chip_optimization/torch.py::_clements_unitary_ri_batched`.

## Why the legacy model is incomplete

The legacy cell is `T(theta, phi) = diag(e^{i phi}, 1) R(theta)` with
`R = [[cos, -sin], [sin, cos]]`. Off design it scales `phi` and the output
phases `alpha` by `s(lambda) = lambda0/lambda` and leaves `theta` fixed, as if
`theta` were set by an achromatic directional coupler. In a programmable mesh
`theta` is not a coupler. It is set by an internal phase shifter between two
fixed 3 dB couplers, so it is a path-length phase like `phi`, and the two
couplers have their own dispersion. The `parametric` model adds one common
offset to every `theta`, which captures neither effect.

## The cell

At wavelength `lambda`, from the stored design-wavelength angles
`(theta0, phi0)`:

    T(lambda) = diag(e^{i phi0 s}, 1) M(delta, kappa) diag(1, -1)
    M(delta, kappa) = -i C(kappa) diag(e^{+i delta/2}, e^{-i delta/2}) C(kappa)
    C(kappa) = [[cos kappa, i sin kappa], [i sin kappa, cos kappa]]
    delta(lambda) = (pi - 2 theta0) * s(lambda)
    kappa(lambda) = pi/4 + a x + b x^2,   x = lambda/lambda0 - 1

`s(lambda)` is the existing phase scale: `lambda0/lambda`
(`legacy_inverse_lambda`) or the fixed-OPD effective-index rule
(`fixed_opd_neff`). `a` and `b` are `coupler_kappa_slope_rad_per_frac` and
`coupler_kappa_quadratic_rad_per_frac2`, in rad per fractional wavelength
(default 0). The fixed `-i` and `diag(1, -1)` are reference-plane conventions,
treated as achromatic.

Multiplying out, with `h = delta/2`:

    M = [[ sin h - i cos(2 kappa) cos h,   sin(2 kappa) cos h           ],
         [ sin(2 kappa) cos h,            -sin h - i cos(2 kappa) cos h ]]

`det M = -1` and `M M^H = I` for any real `delta`, `kappa`, so every cell is
unitary at every wavelength.

### Reduction at the design wavelength

At `kappa = pi/4`, `M = [[sin h, cos h], [cos h, -sin h]]` and
`M diag(1, -1) = [[sin h, -cos h], [cos h, sin h]]`. With
`h = pi/2 - theta0` this is `[[cos theta0, -sin theta0], [sin theta0, cos theta0]] = R(theta0)`.
So `T(lambda0) = diag(e^{i phi0}, 1) R(theta0)` exactly; the test pins this to
`1e-14` over random angles, and pins the full-mesh reconstruction against
`reconstruct_clements` (whose cell is `T diag(e^{-i phi}, 1)`, the same phase
placement the physical builder keeps).

### Closed forms used as pins

- Bar state, `delta = pi` (`theta0 = 0`): `M = [[1, 0], [0, -1]]` for every
  `kappa`. Coupler dispersion cannot leak a bar cell: the two coupler errors
  cancel exactly.
- Cross state, `delta = 0` (`theta0 = pi/2`): bar-port leakage
  `|M_00|^2 = cos^2(2 kappa) = sin^2(2 (kappa - pi/4))`.
- Achromatic couplers (`a = b = 0`): `kappa = pi/4` at every wavelength and
  only the internal phase disperses; the splitting ratio is
  `|M_01|^2 = cos^2(delta/2)`.

## Internal-phase convention and which cells are chromatic

This is a balanced (equal-arm) MZI driven push-pull: zero internal phase is the
cross state. Because `delta(lambda) = delta0 s(lambda)`, a cell near cross
(`delta0 ~ 0`, `theta0 ~ pi/2`) is nearly achromatic in its splitting, and a
cell near bar (`|delta0| ~ pi`, `theta0 ~ 0 or pi`) carries the largest
internal-phase error, `~ pi (s - 1)`, or `pi x` rad for inverse-lambda scaling.
Over a 12% band this is about 0.19 rad at the band edge for a bar cell.

The alternative is a bar-biased cell, where zero drive is the bar state. It
would flip this: bar cells achromatic, cross cells worst. It is not
implemented. Note that the bias must be achromatic to help (for example an
output waveguide crossing, or a coupler pair whose relative phase supplies the
`pi`); a half-wave path-length bias scales with `s` like the drive, so the
total internal phase, and the chromatic error, would be unchanged. With an
achromatic bias the model would read `delta(lambda) = delta_drive s + pi`,
`delta_drive = -2 theta0` in the numpy layout. Since Clements
meshes for nulling put many cells near bar or cross, the bias is a real
design lever and could be added as a per-chip flag.

The coupler term is independent of the bias: `kappa - pi/4` leaks the cross
state but not the bar state.

## Torch layout

The torch optimizer's native cell is `K(theta) diag(e^{i phi}, 1)` with
`K = [[sin theta, cos theta], [cos theta, -sin theta]]`. That is `M(2 theta, pi/4)`
with no `diag(1, -1)`. The torch builder therefore uses
`delta0 = 2 theta`. The two mappings agree physically: in both
layouts the bar amplitude is `|sin(delta0/2)|`, so a given cell state has the
same `|delta0|` in either layout, and the chromatic behavior is a function of
the cell state, not of the parameter convention.

## Branch handling

`M` is `4 pi` periodic in `delta` (and `-M = M(delta + 2 pi)`), so at
`lambda0` a stored `theta` and `theta + 2 pi` (or `theta + pi` with a sign
absorbed elsewhere) program the same cell. Off design the branch matters:
`delta0 + 4 pi` gives a different chip.

The rule implemented is the one the code already uses for `phi` and `alpha`:
`delta0` is linear in whatever `theta` each path stores, with no wrap of its
own. The numpy paths (scipy objective, kernel rebuild from params, chip
diagnostics) wrap every stored phase, `theta` included, to `[0, 2 pi)` before
scaling, so `delta0 = pi - 2 theta in (-3 pi, pi]`. The torch optimizer trains
on its unwrapped native `theta` (`delta0 = 2 theta`) and publishes the
`U(lambda)` stack built from exactly that, which the kernel deploys verbatim.
The characterization backends do the same with their own params and stacks.
So in every path the optimizer and the deployed chip see the same `delta`.

A canonical branch was tried first: reduce `delta0` onto `[-2 pi, 2 pi)` in
every builder, programming the least-chromatic internal phase for each design
cell and making the branch independent of how a path wraps `theta`. It made
the off-design loss discontinuous wherever a cell crosses `|delta0| = 2 pi`
(the `-cross` state), and BFGS from random starts stalled there. On the J = 4
`kilo_keck_6` detection chip (2 + 2 restarts, 2000 iterations) the reduced
branch gave a broadband null of 1.9e-2 against 1.6e-5 with the linear rule.
The linear rule lets the optimizer choose the branch continuously; it pays for
that with internal phases that can exceed `2 pi` and so are more chromatic
than strictly necessary, which the optimizer already sees and trades off.
