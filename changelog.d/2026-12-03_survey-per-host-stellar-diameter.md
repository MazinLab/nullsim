---
date: 2026-12-03
---
### Fixed: paper survey prices each host's own stellar disk

- **Per-host disk terms.** The paper survey tables gave every catalog host the
  scene star's 1 mas disk, so resolved giants ranked as if unresolved (alf Tau,
  20.5 mas, was ninth among gas giants for characterization). Each row now
  reads the stages' published disk-vs-diameter arrays at its host's diameter.
  The excess over the point-source entry is interpolated as a local power law
  in diameter. Below the first positive grid point the power law continues
  with exponent at least 2, since a null's disk leak is at least quadratic.
  - **Checked against an analytic two-aperture null:** within 5e-4 down to
    0.005 mas and within 2% between grid points up to the first fringe
    minimum.
  - **Checked against the stage's own arithmetic on the upgraded J = 4
    chip:** within 2.2% off grid.

  The stages contribute as follows:
  - **Detection:** `disk_null_floor_vs_diameter`, composed in the stage's
    order. Chip plus disk comes first (the setpoint trim stays at its scene
    value), then `effective_null_override`, then the residual-starlight combine
    mode, then performance's floors.
  - **Characterization, scalar retune:** `spectro_disk_leak_per_wl_vs_diameter`,
    reduced the stage's three ways (band mean, optimizer-grid mean, and
    photon-weighted static leak).
  - **Characterization, curve:** each anchor's own
    `anchor_disk_leak_per_wl_vs_diameter`. A borrowed curve uses the donor
    cell's arrays.

  The detection disk term keeps its sign (a disk-averaged throughput minus
  the on-axis value), and only the composed leakage is bounded at zero. On
  the characterization side only the static leak moves, bounded at zero. The
  realized floor is added back, and eps is recomposed over the new leak with
  the speckle CV held fixed. When a borrowed curve's eps cannot be split, the
  characterization SNR is NaN. The design static leak interpolates each
  optimizer bin first, then reduces the stage's way: the bin mean for a
  resolved star, the design bin at exactly zero. A stage grid holding only
  the point source and the scene star is used at those two points only, and
  rows between them are labeled.
- **Characterization feasibility at the host.** The verdict is the stage's
  own rule: candidate valid (`spectro_candidate_valid`, per anchor on the
  curve) and, only when `enforce_null_constraint` is set, the optimizer null
  margin within the stage's tolerance. The margin is moved to the host by the
  stage's published response of its configured constraint
  (`*_null_constraint_leak_vs_diameter`).
  - Older payloads without that response use the physical optimizer-grid disk
    response when the stage's parameters say the constraint was the physical
    disk. Otherwise they keep the scene margin.
  - Payloads without candidate validity keep scene failures rejected, labeled
    as unrecoverable, and judge scene successes on the host full-band margin.
- **Chips retuned on a grid of stellar diameters.** When a sweep varies
  `scene.star.angular_diameter_mas`, each row takes the cell nearest its host
  in J and then the smallest cell diameter at or above the host's, so every
  correction runs toward a smaller disk than the chip was tuned for. A host
  larger than the largest cell takes the largest and is corrected upward,
  labeled as beyond the retuned grid. A host without a radius aims at the
  configured scene star. The per-host correction covers the remaining
  difference, using that cell's arrays.
  - Borrowed characterization curves come from the same diameter where a
    donor exists, and otherwise by the same at-or-above rule, with the
    correction applied.
  - New columns `cell_disk_mas` and `char_cell_disk_mas` record the cell
    diameters used.
  - With one diameter in the sweep the rows are unchanged.
- **One radius per host.** The archive's composite table gives some planets
  of one star different `st_rad` values: 13 hosts, for example HIP 57274 at
  0.78 and 0.68 R_sun. Each host now takes the median over its planets, and
  `host_archive_radii_rsun` keeps the archive values.
  - Hosts without a radius use a main-sequence radius from `st_mass`
    (Demircan & Kahraman 1991), only for 0.1 to 1.66 M_sun and O to M types
    with no evolved luminosity class: 3 hosts.
  - The remaining hosts use their cell's executed scene star: two white
    dwarfs, an L1.5 dwarf, a 0.07 M_sun M7.5 dwarf, and CD-35 2722.
  - 573 of 581 hosts have an archive radius.
- **Amended snapshot.** `nasa_exoplanet_archive_paperv3_corrected.csv` is
  rebuilt from the untouched paperv3 rows. It adds `st_rad`, `st_mass`, and
  `st_spectype` from the archive's pscomppars table, retrieved 2026-12-03 and
  joined on `pl_name`.
  - The Lalande 21185 distance is now 2.548420 pc, from the archive's own
    parallax of 392.4 mas. The archive's TICv8 `sy_dist` of 5.675773 pc
    contradicts that parallax.
  - The unrecorded J edit (4.32 to 4.20) is reverted to the archive's
    4.32 ± 0.28. 2MASS has two saturated detections of the star, 4.320 ± 0.282
    and 4.203 ± 0.242, which agree within their errors. No source was found
    for the audit's 4.11.
- **Catalog provenance.** `[catalog.exoplanets]` accepts `amendments` (each
  dated) and `retrieval_date_basis` (`"file_date"` when the pull date was not
  recorded). `kilo_keck_6_upgraded.toml` dates the original rows by the KILO
  file's date, 2026-05-13, with that basis. It dates both amendments
  2026-12-03. The survey JSON records the basis, the amendments, and the disk
  model.
- **New survey columns:** `star_disk_source`, `host_disk_mas`,
  `host_archive_radii_rsun`, and `disk_null_floor`. `assumed_star_disk_mas` is
  now the diameter the detection disk term was evaluated at. That is the
  grid's largest diameter when a host is clamped there, which the caption
  states without claiming a bound (the disk response is not monotonic);
  `host_disk_mas` is the requested diameter. `null_instability` is now the
  leak fluctuation's CV against the row's own effective null: 0 for a zero
  RMS, NaN for a nonzero RMS over a zero null. Table captions
  say the floors are per host and omit the sentence when no row records a
  diameter.
- **Known limits:**
  - With several sensitivity instances, the survey reads the newest
    sensitivity payload and takes `effective_null_override` from the first
    sensitivity spec when the payload omits it. It does not follow
    `performance.standard.upstream_sensitivity_component`.
  - A host without a radius that borrows a characterization curve from a
    cell with a different scene diameter keeps the donor's diameter
    response uncorrected.
  - Dark-port saturation is not recomputed for a host's larger leak.
  - Within a cell, the chip is the one tuned for that cell's diameter. A
    characterization retune sits at its null floor, so a host larger than its
    cell's star by more than the 1% tolerance fails the null test.
