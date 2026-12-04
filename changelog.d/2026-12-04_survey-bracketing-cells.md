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
  - Hosts outside the J grid keep the edge cell.
- **Host diameter between retuned cells.** A host took the chip tuned for the
  smallest cell diameter at or above its own. HD 219134 (1.07 mas) used the
  1.4 mas chip, with 0.66 times the planet throughput of a chip tuned for it.
  - Now each J level offers the chips tuned just below and just above the
    host. Each is corrected to the host's diameter with its own response and
    keeps its own planet throughput.
  - A host on a cell diameter, below the smallest, or above the largest
    keeps a single cell on that axis. The other axis can still bracket.
- **How a mode picks its chip and builds its columns** (`_combine_cell_rows`).
  Detection and characterization each choose one chip per J level:
  - A valid price beats an invalid one. Valid means the separation is in
    range, the SNR is priced, and it is positive; a zero from a missing stage
    is not a price.
  - A chip whose disk correction to the host's diameter was applied beats one
    whose correction was not (missing or endpoint-only response arrays, or a
    clamp short of the host). Among equally eligible chips the higher SNR
    wins, with ties going to the larger diameter.
  - With no characterization stage at any level, characterization follows
    detection's chips and contributing levels.
  - A sole contributor's values pass through unchanged, so an SNR of exactly
    5 stays at the threshold.
  - The mode's contributors are the levels whose chosen chip is valid. Every
    column of the mode is built from exactly those, with the same weights:
    log-linear for positive values, linear for zero or signed values such as
    `disk_null_floor`, and NaN when either is not finite.
  - The blended columns include `photon_rate_at_chip`, the sky and dark
    rates, and the characterization null and disk-leak columns.
  - With no valid contributor, the nearer level's chosen chip stands, and the
    choice string starts "none valid:".
  - `char_max_R`, a threshold result, is the nearer contributing cell's value,
    not recomputed from the blended rates. 8 rows report a characterization
    SNR below 3 with R above 1.5 for that reason.
  - In the shipped survey, 452 detection and 437 characterization rows are
    blended across two J cells. 40 and 55 rows have only one valid level.
- **Characterization rarely gains from the smaller chip.** A characterization
  retune sits at its null floor. The chip tuned below the host, corrected up
  to the host's larger disk, fails the stage's null-constraint verdict at
  every anchor (checked on HD 219134 against the 1 mas chip). Of 580
  bracketed pricings, characterization takes the below chip twice, detection
  295 times, and 59 have no valid chip.
- **Characterization columns follow the curve.** `char_spectro_throughput`
  and `char_spectro_leak_fraction` are the curve anchors' values at the
  planet when the curve priced the SNR, else the scalar retune's.
  `char_separation_valid` is False when the characterization SNR could not
  be priced, and is now in the CSV.
  - A curve with separations but no usable anchors is not a price. Its SNR
    is NaN, with no fall-through to the scene retune.
  - A scalar retune without a static leak fraction reports its disk
    correction as not applied.
  - The scalar path reports the leak fraction that priced the rate (band
    value first).
- **Provenance.** "Beyond the retuned grid" compares the host with the grid's
  largest diameter (175 labels became the 4 true ones).
  - `star_disk_source` and `char_star_disk_source` each describe their own
    mode's chip.
  - New columns:
    - `det_chip_choice` and `char_chip_choice`: the chip at each level, its
      candidates, a borrowed curve's donor, and invalid or unused levels.
    - `cell_jmag` and `char_cell_jmag`, `char_chip_disk_mas`.
    - `cell_jmag_lo`/`_hi`, and `det_jmag_weight_hi` and
      `char_jmag_weight_hi`, the weight on the upper level.
    - `retuned_disk_grid_mas`, and `char_assumed_star_disk_mas` (the diameter
      characterization's disk terms used; the characterization caption reads
      it).
  - A donor used at either contributing level sets
    `char_floor_scaled_from_jmag` (55 Cnc b now records J = 4).
  - Table captions use each mode's own source and weights.
- **PDI follows each mode's chip.** PDI rows carry the J and diameter of each
  mode's chip, and the record lookups use them. Characterization PDI uses the
  characterization chip's PDI settings, or the donor cell's when the chip and
  spectro metadata came from a donor.
- **Fixed: radius-free hosts.** `_scene_star_disk_config_mas` read
  `collection.config`, the first cell's materialized config. Under a diameter
  sweep that config carries the swept 0.25 mas, not the configured star.
  - It now reads the raw config's `[scene.star]`.
  - That diameter is passed through the disk corrections as the host's
    assumed diameter.
- **Guards:**
  - An empty collection gives no rows.
  - A configured diameter of 0 selects a 0 mas cell.
  - A non-finite record J counts as unknown.
  - One tolerance (relative 1e-9) defines "on a cell" on both axes.
- **Limits kept:**
  - The record J is the `scene.star.jmag` sweep coordinate (else the config),
    not the executed `state.scene.star_jmag`, so a stage-level `star_jmag`
    override is not seen.
  - A collection with some records lacking a J keeps the single nearest
    record, with no bracketing.
  - A host without a J takes the first record's J level.
  - Extra sweep axes that duplicate a (J, diameter) coordinate resolve to the
    first record.
  - A characterization curve borrowed for a skipped J level comes from the
    donor nearest the host's J. A host crossing the midpoint between two
    donors switches donor, so the blended SNR can step there.
  - PDI settings are taken per chip but are equal across cells unless a
    sweep varies them.
  - The PDI sensitivity plot scales a J-blended row's stored 4 h SNR as the
    square root of time. That is wrong for a row limited by static leakage,
    whose SNR barely grows with time. The fix would evaluate each
    contributing cell's noise model at each time with that cell's own rates,
    which the row does not keep.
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
- **Survey effect** (`kilo_keck_6_upgraded_survey.toml`, 539 planets, against
  the nearest-cell survey):
  - Detectable at 4 h, SNR >= 5: 47 -> 50, of which radius <= 2.1 R_earth:
    4 -> 8.
  - Characterizable: 112 -> 108, small 17 -> 16.
  - Among rows at SNR >= 5 in either version, detection SNR moved by a
    factor of 0.74 to 1.9 and characterization by 0.77 to 1.34; the medians
    are unchanged.
- **`scripts/kilo_hdc_drift.py` runs the upgraded design.** It runs the nine
  paper targets on `examples/test/kilo_keck_6_upgraded_hdc_targets.toml`.
  - Each target takes its host's J, distance, spectral type, and catalog
    angular diameter. The chip weights are those of the survey cell at or
    above that diameter, a direct-retune convention. The planet sits at a/d
    and quadrature contrast. v_orb is sqrt(G M_star / a).
  - An unknown target name is an error.
  - It also records the detection and `performance.pdi` payloads.
  - Output goes to `results/paper_v2/hdc/`.
