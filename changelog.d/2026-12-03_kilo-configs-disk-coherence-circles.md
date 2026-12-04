---
date: 2026-12-03
---
### Changed: KILO example configs use the disk-integrated stellar objective; upgraded config returns to circular subapertures

- **`examples/kilo_keck_6.toml`.** `chip_opt` now sets
  `kernel_basis = "disk_coherence"`, because the chip is retuned for each
  target's stellar diameter. The throughput, tracker, and joint weights are the
  former `kernel_order = 3` values divided by 4: `throughput_penalty_alpha`
  5e-3 to 1.25e-3, `tracker_observability_weight` 1e-2 to 2.5e-3, and both CRLB
  weights 1e-3 to 2.5e-4. A three-seed scan at J = 4 and a 1 mas star put the
  best 10 mas contrast at a divisor of 2 to 4 (the divisor of 6 quoted in the
  disk-coherence fragment was the first guess, one star against six unit rows).
  Detection SNR for a 1e-6 planet at 10 mas rises from 19.9 to 35.0.
- **Weights depend on stellar diameter.** One setting serves 0.25 to 2 mas
  within a few percent. A 4 mas star needs the four weights multiplied by 8, or
  the null widens over a 10 mas planet (throughput 0.118 to 0.006). Later
  scans found a divisor of 8 slightly better at 0.5 mas (+3%), and at 1.4 mas
  a trade between inner and outer separations. The example keeps one value.
  Diameter-grid sweeps carry the weights on a zip axis with the diameter.
- **`examples/kilo_keck_6_upgraded.toml`.** Drops `kernel_basis =
  "disk_eigenmodes"` and `disk_eigenmode_count = 4` and inherits the baseline's
  `disk_coherence` objective. Drops `subaperture_shape = "sector"` and
  `slicer_throughput = 0.96`: subapertures are the baseline's inscribed 3.14 m
  circles. The sector gain in the model assumes the circle's static wavefront
  error and no tip-tilt coupling jitter or pupil wander. The header says how to
  turn sectors back on.
- **Runtime.** A five-cell `kilo_keck_6` sweep now takes roughly 25 to 30
  minutes on a shared 36-core machine, not the 8 minutes of earlier notes.
  Characterization dominates.
