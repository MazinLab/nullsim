---
date: 2026-11-09
---
### Added: `chip_chromaticity_model = "physical_mzi"`, a balanced-MZI chip chromaticity model

- **Why.** The legacy model scales `phi` and the output phases as
  `lambda0/lambda` but treats the splitting angle `theta` as achromatic. In a
  programmable mesh `theta` is set by an internal phase shifter between two
  fixed 3 dB couplers, so it is a path-length phase too, and the couplers
  disperse. `parametric` adds only one common `theta` offset.
- **Model.** Each cell is built from its design angles as
  `diag(e^{i phi0 s}, 1) (-i) C(kappa) diag(e^{i delta/2}, e^{-i delta/2}) C(kappa) diag(1, -1)`,
  with `delta = (pi - 2 theta0) s` and `kappa = pi/4 + a x + b x^2`,
  `x = lambda/lambda0 - 1`. `delta` follows each path's stored `theta`
  without its own wrap, the same branch rule as `phi`, so the optimizer and
  the deployed chip agree. `s` is the existing
  phase scale (`legacy_inverse_lambda` or `fixed_opd_neff`). New knobs
  `coupler_kappa_slope_rad_per_frac` (`a`) and
  `coupler_kappa_quadratic_rad_per_frac2` (`b`), default 0. It reduces exactly
  to the legacy cell at `lambda0`. Derivation and conventions:
  `tests/physics/notes/physical_mzi.md`.
- **Where.** Primitive in `physics/clements.py`. Accepted by
  `chip_optimization.*`, `chip.kernel_mzi_mesh`, `characterization.spectro`,
  and `characterization.detection_curve`; set it on each stage that models the
  same chip. The torch optimizer (eager and `torch.compile`), the scipy
  objective, the kernel rebuild, the torch-published `optimal_u_stack`, the
  chip diagnostics rebuild, and both characterization backends all evaluate it.
- **Compatibility.** `legacy` stays the default; legacy and parametric results
  are bit identical (checked on the numpy, kernel, torch optimizer, and both
  characterization backends against the parent commit). Payloads gain the two
  coupler keys only under `physical_mzi`.
