---
date: 2026-12-03
---
### Changed: KILO sensitivity audit fixes and upgraded configuration

Implemented the Tier 1 and Tier 2 physics and modeling improvements identified in the KILO sensitivity audit while keeping `examples/kilo_keck_6.toml` untouched (`config_hash=79f2de023457`).

- **Pupil geometry and disk rejection**: Added exact Keck hexagonal-sector subaperture coupling (`pupil_geometry.py`, `planet_throughput.py`, `imaging.py`) and optional `kernel_basis = "disk_eigenmodes"` (`chip_optimization/`) to suppress resolved-star leakage without adding modes.
- **Fringe tracking and fiber drift**: Added exact joint multi-arm chip Fisher modeling with arm-differential inter-telescope fiber modes, delayed Kalman-Bucy OU filtering (including latency attenuation on common-to-local estimation cross-covariance), correlated multi-arm OPD draws (`realized_null.py`), and an optional fiber metrology residual model (`closed_loop.py`). Fixed 4-telescope differential fiber variance scaling and per-arm ABCD dark count accounting (`fringe_observability.py`).
- **Systematic bandwidth and noise budgets**: Separated static (0 Hz) and fast averaging legs across `systematic_bandwidth.py`, `sensitivity.detection_curve`, `performance.standard`, `performance.hdc`, `characterization.spectro`, `characterization.hdc_ccf`, `outputs/paper.py`, and `physics/imaging.py`. Isolated bilinear piston-fiber cross variance cleanly and preserved rank-1 common-mode vs fast IID AO piston static attribution.
- **Multi-port spectral matched filter**: Added `nullsim/physics/matched_filter.py` (whitened matched-filter and nuisance-projected SNR via cancellation-free thin SVD) and wired per-port/per-wavelength signal, leakage, and background routing into `sensitivity.detection_curve`, `background.nayra_sky`, and `background.space_zodi`.
- **Phase reference and deployment consistency**: Enforced design-bin vs absolute static-fiber and delay-state phase reference alignment between `chip_optimization.*` and `chip.kernel_mzi_mesh`, and fixed retuned spectro sky routing for dual-polarization chips.
- **Upgraded KILO config and catalog**: Added `examples/kilo_keck_6_upgraded.toml` (`config_hash=a073f598b598`), the corrected exoplanet catalog snapshot `nullsim/data/exoplanet_catalogs/nasa_exoplanet_archive_paperv3_corrected.csv`, and the `"kilo_paperv3"` planet classification rule (leaving `nasa_exoplanet_archive_paperv3.csv` unchanged).
- **Companion note (`NullSimTD`)**: No existing `NullSimTD` import paths or signatures broke; `../NullSimTD/nullsimtd/physics/chip_unitary.py:290` can be updated in a separate follow-up to forward `kernel_basis` and `disk_eigenmode_count` on its ideal-kernel fallback.
- **Validation**: `pytest -n auto` (`1788 passed, 54 warnings`), `nullsim validate` on `kilo_keck_6.toml` (`79f2de023457`) and `kilo_keck_6_upgraded.toml` (`a073f598b598`), `nullsim run examples/test/vertical_slice.toml --no-cache`, and cross-vendor review by `gpt-6.2-astra` and Claude Opus.
