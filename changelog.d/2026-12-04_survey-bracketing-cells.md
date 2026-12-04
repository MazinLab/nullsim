---
date: 2026-12-04
---
### Changed: the paper survey prices each host on the cells bracketing it

Simulations of nine known planets, each retuned for its own star
(`scripts/kilo_hdc_drift.py`), disagreed with the survey rows by up to 1.46x
in leakage rate. Two grid rules caused it, and both are replaced.

- **Host J between simulated magnitudes.** The realized null rises steeply
  with host J on the upgraded design: 4.9e-5 at J = 4 and 1.14e-4 at J = 6.
  A host took the nearest cell's null, so a J = 5.24 host carried the J = 6
  null.
  - Now a host between two J cells is priced on both, each scaled to its flux.
    Log SNR is interpolated linearly in J.
  - The rate and null columns are interpolated the same way. When either
    level gives no positive value, the nearer level's value stands.
  - Hosts outside the J grid keep the edge cell.
- **Host diameter between retuned cells.** A host took the chip tuned for the
  smallest cell diameter at or above its own. HD 219134 (1.07 mas) used the
  1.4 mas chip, with 0.66 times the planet throughput of a chip tuned for it.
  - Now each J level offers the chips tuned just below and just above the
    host. Each is corrected to the host's diameter with its own response and
    keeps its own planet throughput.
  - Detection and characterization each keep the chip with the higher SNR.
    Both chips could be deployed on that host.
  - Hosts below the smallest or above the largest cell keep today's single
    cell, as does a host exactly on a cell diameter.
- **Characterization rarely gains from the smaller chip.** A characterization
  retune sits at its null floor. The chip tuned below the host, corrected up
  to the host's larger disk, fails the stage's null-constraint verdict at
  every anchor (checked on HD 219134 against the 1 mas chip). So
  characterization keeps the above chip in all but 2 of 580 bracketed
  pricings. Detection takes the below chip in 295 of them.
- **New columns.** `cell_jmag_lo`, `cell_jmag_hi`, and `cell_jmag_weight_hi`
  give the J cells and the weight on the upper. `det_chip_choice` and
  `char_chip_choice` give the chip each mode chose at each level and its
  candidates. `char_star_disk_source` records the characterization chip's
  disk source.
  - `cell_disk_mas`, `char_cell_disk_mas`, the verdicts, and the metadata
    come from the chosen chips at the nearer J level.
  - The table captions say how hosts between cells are priced.
- **Fixed: radius-free hosts aimed at the first cell's diameter.**
  `_scene_star_disk_config_mas` read `collection.config`, the first cell's
  materialized config. Under a diameter sweep that config carries the swept
  0.25 mas, not the configured star. It now reads the raw config's
  `[scene.star]`, so the two radius-free hosts take the 1 mas cell.
- **Agreement with the per-target runs** (`results/paper_v2/hdc/`):
  - **Detection:** survey over per-target SNR is now 0.97 to 1.06 for all
    nine, against 0.75 to 1.16 before. Barnard's star (J 5.24) is at 0.97
    to 0.98.
  - **Characterization:** still 0.68 to 0.99, from the above-chip rule and
    the anchor chord below.
- **Known limit kept: the characterization anchor chord.** Between curve
  anchors (log-spaced by 1.76x) the throughput and leak are interpolated
  linearly. This is conservative. Planet rates of targets sitting on an
  anchor (Barnard d at 10.3 mas, GJ 411 b at 30.9 mas) agree with an exact
  retune to 3 to 6%. Mid-interval (15 to 22 mas) the chord is 14 to 17%
  below it.
- **Survey effect** (`kilo_keck_6_upgraded_survey.toml`, 539 planets):
  - Detectable at 4 h, SNR >= 5: 47 -> 50, of which radius <= 2.1 R_earth:
    4 -> 8.
  - Characterizable: 112 -> 108, small 17 -> 16.
  - Among rows at SNR >= 5 in either version, detection SNR moved by a
    factor of 0.74 to 1.9 and characterization by 0.77 to 1.34; the medians
    are unchanged.
- **`scripts/kilo_hdc_drift.py` runs the upgraded design.** It runs the nine
  paper targets on `examples/test/kilo_keck_6_upgraded_hdc_targets.toml`.
  - Each target takes its host's J, distance, spectral type, and catalog
    angular diameter, the survey's chip weights for that diameter, and the
    planet at a/d and quadrature contrast. v_orb is sqrt(G M_star / a).
  - It also records the detection and `performance.pdi` payloads.
  - Output goes to `results/paper_v2/hdc/`.
