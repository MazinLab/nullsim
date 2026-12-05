---
date: 2026-12-04
---
### Fixed: HDC velocity scan graded the true velocity against its own copy

`characterization.hdc_ccf` builds its radial velocity scan as a symmetric grid around the scene's planet velocity and appends that velocity when the grid misses it. The test was exact float equality, and the center of a 61 point grid can miss by one ulp (-40.9 km/s comes out as -40.900000000000006). The scan then held the true velocity twice, so `rv_scan_margin_sigma` was exactly 0 and `rv_scan_localization_grade_modeled_leak` read "unreliable" on every Proxima b run. The grid now pins the nearest trial to the scene velocity when it is within 1e-9 of the spacing. No SNR changes: the scan is a localization diagnostic.

The description of `rv_scan_worst_case_margin_sigma` now says what the code computes: the margin under the residual leak applied coherently with either sign, not the margin minus the two shifts.
