---
date: 2026-12-03
---
### Fixed: chip optimizer stalled on the dual-polarization joint observability term

At 7cf833c/a3cd1bd `examples/kilo_keck_6.toml` was byte-identical to its 80e529a version, yet its chip optimizer stopped every restart after about 1000 to 1300 BFGS iterations with "Desired error not necessarily achieved due to precision loss." The resulting chips had nulls 3 to 7 times worse than the 80e529a paper run (6.9e-5 against 1.04e-5 at J = 4).

- **Cause**: the tracker and amplitude observability matrices now keep one row per PBS arm, which is correct for KILO's two independent chips. The joint phase+amplitude CRLB regularizer (`joint_observability_port_set = "bright_dark"`) whitened each of those rows by `1/sqrt(P)`, clamped at 1e-12. A dark output's Fisher weight `(dP)^2 / P` has a finite limit as `P -> 0` that depends on direction. The optimizer drove one arm's dark output to 3e-12 of the bright power, where the term is not differentiable and the line search fails. Pooled rows had hidden this, because the other arm's leak never vanished at the same time. Putting the 80e529a pooled matrices back reproduces the 80e529a optimizer trajectory bit for bit, which isolates the cause.
- **Fix**: per-arm rows stay. Joint-observability rows are whitened by `sqrt(P + b)`, with `b = joint_observability_power_floor_fraction` times the arm's total input power. The new parameter defaults to 1e-8 (see below). Each row's Fisher weight is then `(dP)^2 / (P + b)`, which is smooth through a perfect null and zero there. The joint rank check now counts rows per polarization arm.
- **Validation, corrected**: the kilo_keck_6 J = 4 chip_opt at production settings now ends at the 5000-iteration cap, as 80e529a did. An earlier version of this entry compared `optimization_reported_null_depth_final` (now `optimization_objective_null_depth_final`; 8.96e-6 against 1.04e-5) as evidence of recovery. That number is the objective's row average: leakage summed over the on-axis row and five unit-weight Taylor derivative rows, divided by six. It is not the null the instrument sees. Evaluated by `sensitivity.detection_curve` on all 20 bins:

  | | 80e529a chip | floor 1e-6 | floor 1e-8 (default) |
  |---|---|---|---|
  | on-axis chip null | 1.13e-5 | 1.8-2.7e-5 | 1.3-1.6e-5 |
  | 5-sigma 4 h contrast at 10 mas | 2.50e-7 | 2.60-2.76e-7 | 2.47-2.58e-7 |
  | 5-sigma 4 h contrast at 36 mas | 6.70e-8 | 7.1-7.5e-8 | 6.8-7.2e-8 |

  The floor columns give ranges over seeds 42, 7, and 1234. The 1e-6 default held the on-axis null up: a row's Fisher weight falls as its output drops below the floor (an output at `P = b` keeps half its zero-background weight), so the CRLB term rewards keeping each dark output near or above `b`. The default is therefore 1e-8, about the sky per dark output relative to the arm's stellar power at J = 4. With it, the contrast is within 0-7% of the 80e529a chip, and the on-axis null is still 15-40% worse.
- **Test**: `test_torch_joint_crlb_is_smooth_through_a_single_arm_dark_null` checks the autograd slope against a central difference at a unitary that nulls one arm exactly. Without the floor, the difference stays about 12 times off at every step size.
- **Follow-ups from review**:
  - The floor applies to every illuminated arm, however dim. The 1e-12 clamp no longer overrides `P + b`. An arm with exactly zero input power has zero rows and unit denominators.
  - The standalone amplitude-observability term gets the same floor through `amplitude_observability_power_floor_fraction` (default 1e-8), because its port set can include dark outputs.
  - The joint rank check keeps the physical row count, published as `joint_observability_n_rows`, and tests against a structural bound instead: ports × (structurally distinct arm fields, summed over channels), published as `joint_observability_structural_rank_bound`. An exactly dark arm, or an arm proportional to another within floating-point backward error (unit-field orthogonal residual at most `16 M eps`, what rounding of a rescaled copy produces), adds nothing. Merely ill-conditioned arms, such as two differing at 4e-13, count in full: they are not impossible, only poorly conditioned. Their conditioning is reported separately as `joint_observability_min_arm_field_separation`, the smallest orthogonal residual among arms counted as distinct. With three or more arms the count follows the intensity projectors, which can outnumber the field rank.
  - `test_torch_stage_joint_crlb_loss_matches_independent_floored_whitening` pins the stage's own joint CRLB term against an independent numpy whitening with a large floor. It fails if any call site stops forwarding the floor.
