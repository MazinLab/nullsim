---
date: 2026-12-04
---
### Fixed: 24 inflated planet masses in the corrected KILO catalog

The archive's composite table gives 24 planets astrometric true-mass
estimates in place of their RV minimum masses: 23 from Kiefer et al. 2021
(A&A 645, A7) and HD 160691 e from Benedict et al. 2022. These are 100 to 400
times Msini. None has a measured radius, so the survey's Chen & Kipping
relation made each an 11.2 Earth-radius giant.

- **The amendment.** `nasa_exoplanet_archive_paperv3_corrected.csv` now
  carries, for those 24 rows, the median of the other published masses in the
  archive's ps table. All are minimum masses, verified by TAP on 2026-12-04.
  - `pl_bmassj` moves with `pl_bmasse`, using the archive's ratio of 317.8284.
  - The snapshot's header (Amendment 3) and a third
    `[[catalog.exoplanets.amendments]]` entry in `kilo_keck_6_upgraded.toml`
    record the change, as for the Lalande 21185 distance.
- **Survey effect.** Nine of the 24 are in the 539-planet KILO survey:
  HD 215152 b, c, d, and e, BD-06 1339 b, HIP 57274 b, HD 176986 b and c, and
  BD-08 2823 b. They now price as the small planets their minimum masses
  imply.
  - The catalog is read only by output code, so the stage cache is
    untouched.
  - Detectable in 4 h (SNR >= 5): 50 -> 45. Characterizable: 108 -> 100.
    The small-planet counts (radius <= 2.1 R_earth) are unchanged at 8 and
    16, and the small population grows from 135 to 139.
