# nullsim Code Map

Navigation guide for the `nullsim` package: load-bearing modules, data flow,
and the tests that pin each area. Hand-maintained — if this map contradicts
the source, trust the source and flag the drift. For parameter-level stage
detail, use `nullsim list-stages` and the stage module docstrings.

## Big Picture

`nullsim` is a Python package and CLI for simulating photonic nulling
instruments from a single TOML config, organized around an ordered pipeline:

```text
TOML config
  -> config load / preset merge / sweep expansion
  -> ordered stage validation and execution
  -> typed SimulationState budgets
  -> registered plots and tables
  -> results/<run>/<YYYYMMDD-HHMMSS>/
```

CLI surface (`nullsim ...` or `python -m nullsim`):

- `run <config>`: execute, expand sweeps, write outputs. `--dry-run` prints
  the expanded plan, output names, and dependency graph without executing.
- `validate <config>`: schema, output registry, sweep, and stage dependency
  check, no execution.
- `inspect <config>`: non-executing run plan with hashes, output dir, stage
  consumes/produces, and physics/trust notes.
- `list-stages [--family ...]` / `list-outputs [--kind ...]`: registry
  introspection.

## Repository Map

```text
nullsim/
  __init__.py                 import side effects: stage and output autoload
  __main__.py                 python -m nullsim entry point
  cli.py                      argparse CLI, sweep execution, manifests, outputs

  config/                     TOML schema, loader, hashing, sweep expansion
  pipeline/                   stage protocol, registry, state, runner, cache
  stages/                     built-in stage implementations
  physics/                    pure math / scientific primitives
  outputs/                    registered plot and table writers
  catalogs/                   versioned external catalog loaders
  data/                       packaged reference data and catalog snapshots

examples/                     canonical user-facing TOML configs
tests/                        unit, stage, output, and example tests
scripts/                      maintenance, reference-generation, benchmarks
changelog.d/                  fragment changelog entries

README.md                     user quick start and CLI overview
nullsim.md                    design document and roadmap
CONTRIBUTING.md               development workflow
pyproject.toml                package metadata, deps, pytest/ruff config
```

## Runtime Flow

1. `nullsim/__init__.py`
   - Sets `__version__`; imports `nullsim.stages._autoload` so stage
     registration decorators run.
   - Plot/table registration is deferred: `nullsim.outputs._autoload_outputs()`
     runs on output-writing/listing paths and when validation/inspection needs
     to check requested output names.

2. `nullsim/cli.py`
   - Builds the subcommands; loads configs via `config.load_config`; expands
     sweeps via `config.expand_sweeps`.
   - Validates requested plot/table names before expensive stage execution.
   - Runs each cell through `pipeline.run`; parallel sweep cells use a
     spawn-based `ProcessPoolExecutor`.
   - Writes `config.toml`, `config.resolved.toml`, `manifest.json`,
     `sweep_results.*`, registered outputs, and the opt-in paper bundle when
     `[output].paper = true`.

3. `nullsim/config/loader.py`
   - Parses TOML with `tomllib`; merges presets from `config/presets/`;
     materializes top-level fields into stage params via
     `stage_materialize.py`; validates with Pydantic models from `schema.py`.
   - Computes `config_hash`, initial `run_hash`, and a timestamp.

4. `nullsim/config/sweeps.py`
   - Expands `[[sweep]]` axes into independent `SweepCell` objects;
     re-materializes stage params after each sweep coordinate is applied.

5. `nullsim/pipeline/runner.py`
   - Builds stage instances in the declared TOML order (no topological
     reordering); validates that every required `consumes` key was produced
     by an earlier stage; wraps each stage in content-addressed cache
     lookup/store.
   - Returns `RunResult(state, diagnostics, timings, cache_hit_count,
     config_hash)`.

6. `nullsim/outputs/`
   - Receives a `RunCollection` of `RunRecord`s; writes selected plots/tables
     by registry lookup.

## Config Layer

- `nullsim/config/schema.py` — Pydantic models for the TOML surface.
  Top-level sections: `run`, `grid`, `site`, `telescope`, `scene`,
  `observation`, `instrument`, `pipeline`, `sweep`, `output`, `cache`,
  `catalog`. `[instrument]` is the shared port-topology section
  (`n_modes = n_bright_ports + n_dark_ports + n_spectro_ports` when all set;
  `n_input_modes` counts physical guided modes before any duplicated-input
  fanout). `StageSpec` allows extra keys (each stage owns its own params
  model); `PipelineConfig` rejects duplicate stage IDs.
- `nullsim/config/loader.py` — public `load_config(path)` entry point.
- `nullsim/config/stage_materialize.py` — bridges user-facing sections into
  stage params: `[scene.*]`, merged `[site]`/`[telescope]` presets, and
  `[instrument]` flow into the stages that need them, preserving explicit
  stage-level overrides.
- `nullsim/config/sweeps.py` — sweep params target `scene.*`,
  `observation.*`, or `pipeline.stages.<id>.<field>`; supports `values`,
  `range`, `linspace`, `logspace`, grid axes, and zip axes.
- `nullsim/config/hashes.py` — deterministic TOML serialization;
  `config_hash` from resolved config text, `run_hash` adds package/runtime
  identity, dependency versions, and external dependency hashes.
- `nullsim/config/catalog.py` — validates `[catalog.exoplanets]` and resolves
  relative snapshot paths.
- `nullsim/config/factories.py` — band-sweep dict helpers for cross-band
  studies. (Site sky brightness tables live in
  `stages/background/sky_surface_brightness.py`, not here.)

Tests: `tests/config/test_loader.py`, `test_sweeps.py`, `test_hashes.py`.

## Pipeline Layer

- `nullsim/pipeline/stage.py` — `Stage` protocol, `BaseStage`,
  `ExternalDependency`, `consumed_state_keys()`. Stage classes declare
  `type_name`, `family`, `consumes`, `produces`, optional `cache_key_extras`;
  an inner `Params` Pydantic model is validated once at construction.
- `nullsim/pipeline/state.py` — immutable `SimulationState` with eight
  budgets: `scene`, `geometry`, `field`, `opd_budget`, `throughput`,
  `wavefront`, `photon_rates`, `results`. Each budget supports named
  `components` and deterministic content hashing.
- `nullsim/pipeline/registry.py` — shared singleton registry;
  `@register_stage`, `@register_plot`, `@register_table` are the extension
  mechanism.
- `nullsim/pipeline/runner.py` — deterministic per-instance RNG contexts,
  dotted-path `consumes`/`produces` validation, declared-order execution,
  timings/diagnostics/cache-hit tracking.
- `nullsim/pipeline/cache.py` — content-addressed stage cache. Keys fold in
  validated stage params, the full input-state digest, a per-stage-family source
  digest (shared core + the family's import closure; output and CLI code
  excluded), class/instance identity, RNG identity, package version, external
  dependencies, and cache version. Entries are pickles under
  `.nullsim_cache`.
- `nullsim/pipeline/rng.py` — RNG derived from root seed, the stage's own
  spec digest, sweep coordinate, and stage instance ID. Stage-local by
  design: config edits that do not touch a stage's spec cannot change its
  draws.
- `nullsim/pipeline/manifest.py` — writes `manifest.json` (hashes,
  dependency versions, host info, seed, timings, cache stats, external
  dependencies).

Tests: `tests/pipeline/test_cache.py`, `test_registry.py`, `test_rng.py`,
`test_runner_validation.py`, `test_state.py`.

## Built-In Stages

Built-ins are imported by `nullsim/stages/_autoload.py`. Stage type names are
the strings used in TOML under `[[pipeline.stages]]`.

| Type | File | Consumes | Produces | Purpose |
|---|---|---|---|---|
| `scene.point_source` | `stages/scene/point_source.py` | none | `scene` | Source properties and pointing. Resolves `[scene.star]` `magnitudes` (catalog, colors relative to their J) and `derive_band_magnitudes` (class-letter colors) into the `star_band_magnitudes` component, read as `Scene.star_band_magnitudes`; absent unless one is set. |
| `telescope.fixed_aperture` | `stages/telescope/fixed_aperture.py` | `scene` | `geometry`, `throughput` | Aperture area, ENU positions, baselines, telescope throughput. |
| `telescope.pupil_modes` | `stages/telescope/pupil_modes.py` | `geometry` | `geometry` | Photonic input mode placement on a single circular pupil (single-primary geometry bridge). Raises when upstream `n_apertures > 1`; publishes per-mode `mode_areas_m2`, `mode_diameters_m`, and `mode_origin_positions_m`. |
| `atmosphere.kolmogorov` | `stages/atmosphere/kolmogorov_screens.py` | `geometry` | `opd_budget`, `wavefront`, `throughput` | Seeing, atmospheric transmission, OPD/wavefront budgets. |
| `ao.pyramid_wfs` | `stages/ao/pyramid_wfs.py` | `geometry`, `opd_budget`, `wavefront`, `scene` | `opd_budget`, `wavefront`, `geometry` | KILO-style pyramid WFS residuals and sub-aperture geometry; optional static WFE (`static_wfe_nm_rms`) enters Strehl/coupling but not the piston budget. `wfs_segments_um` replaces the single R-band budget with the scene star's SED summed over wavelength spans, noise scaled from the photon-weighted harmonic mean wavelength. `subaperture_shape = "sector"` (Keck template, six subapertures) slices the pupil into hexagonal sectors and hands their geometric coupling to `injection.ideal`. The default is `"circle"`. Publishes the single-axis sub-aperture tilt residual (`subaperture_tilt_rms_lambda_over_d`, `_edge_opd_nm`) from the dynamic residual terms. `servo_lag_variance_reduction` (predictive control) divides the servo-lag variance everywhere it enters. `iris_fraction` stops every photonic sub-aperture (filters over the stopped pupil, published as geometry `ao_iris`; every coupling stage reads it through `stages._utils.mode_acceptance_from_state`). |
| `wavefront.space_residual` | `stages/wavefront/space_residual.py` | none | `wavefront`, `opd_budget` | Scalar space-telescope WFE/Strehl and jitter residual budget. |
| `injection.ideal` | `stages/injection/ideal.py` | `scene`, `geometry` | `field`, `throughput`, `wavefront` | Seed ideal field amplitudes, optionally using upstream Strehl. `slicer_throughput` charges a sector slicer's loss. |
| `injection.grating_coupler` | `stages/injection/grating_coupler.py` | `field`, `throughput` | `field`, `throughput` | Free-space lenslet onto a surface grating coupler per mode and arm (after `polarization.pbs_split`): peak efficiency and Gaussian passband applied to the field, static per-coupler errors (center scatter, tilt, decenter) as `static_field_factor`, sky tilt and pupil shear jitter published as `jitter_log_field_basis` / `jitter_log_field_hessian` (not applied). `fabrication_seed` pins the static draws across sweep cells. Diffuse loss via `diffuse_transmission_fraction`. Behind an `ao_iris` the factor, jitter derivatives, and diffuse share come from the stopped pupil's overlap with the walked-off mode (`pupil_mode_overlap`). |
| `injection.mode_splitter` | `stages/injection/mode_splitter.py` | `field`, `geometry` | `field`, `geometry` | Guided-mode fanout for duplicated-input Clements mesh studies. |
| `injection.single_mode_fiber` | `stages/injection/single_mode_fiber.py` | `field`, `throughput`, `wavefront`, `geometry` | `field`, `throughput` | Ruilier-Cassaing SMF coupling. |
| `delay_lines.geometric` | `stages/delay_lines/geometric.py` | `geometry`, `throughput`, `scene`, `field` | `throughput`, `field` | Delay-line path equalization loss; opt-in chromatic phase diagnostics. |
| `transport.smf28` | `stages/transport/smf28.py` | `field`, `throughput`, `opd_budget` | `field`, `throughput`, `opd_budget` | SMF-28 loss, phase, and dispersion; publishes the per-mode GVD phase as the field component `static_field_factor`. |
| `transport.pm980` | `stages/transport/smf28.py` | `field`, `throughput`, `opd_budget` | `field`, `throughput`, `opd_budget` | PM980-XP PM fiber (SMF28Transport subclass). |
| `transport.pm780` | `stages/transport/smf28.py` | `field`, `throughput`, `opd_budget` | `field`, `throughput`, `opd_budget` | PM780-HP PM fiber for ~800 nm bands (SMF28Transport subclass). |
| `transport.dichroic_tree` | `stages/transport/dichroic_tree.py` | `field`, `throughput` | `field`, `throughput` | Flat dichroic tree loss `R^n_r T^n_t` on the field; a true loss for diffuse backgrounds too. |
| `transport.photometric_pickoff` | `stages/transport/photometric_pickoff.py` | `field`, `throughput` | `field`, `throughput` | Fixed photometric tap before the science mesh for amplitude sensing. |
| `background.nayra_sky` | `stages/background/nayra_sky.py` | `geometry`, `throughput`, `field` | `results` | Per-port sky background rates for single-pupil ELT (NAYRA) pipelines. |
| `background.sky_surface_brightness` | `stages/background/sky_surface_brightness.py` | `geometry`, `throughput`, `field` | `results` | Generic site sky surface brightness background. |
| `background.space_zodi` | `stages/background/space_zodi.py` | `geometry`, `throughput`, `field`, `scene`, `results` | `results` | Space local-zodi and exozodi background rates per dark/spectro port. |
| `polarization.hwp` | `stages/polarization/optics.py` | `field`, `throughput` | `field`, `throughput` | Half-wave plate Jones rotation per port. |
| `polarization.pbs_split` | `stages/polarization/optics.py` | `field`, `throughput` | `field`, `throughput` | Polarizing beam splitter into two orthogonal polarization arms. |
| `polarization.pm_fiber` | `stages/polarization/optics.py` | `field`, `throughput` | `field`, `throughput`, `results` | PM fiber Jones propagation with birefringence and leakage; publishes the per-mode, per-arm J00 as `static_field_factor`. |
| `instrument.nayra_six_chip` | `stages/instrument/nayra_six_chip.py` | none | `results` | NAYRA band × dual-pol six-chip channel manifest; `frontend` is the PM fiber and edge coupler (default) or `free_space_grating_coupler` (dichroic tree and grating couplers). |
| `chip.identity` | `stages/chip/identity.py` | `field`, `throughput` | `field`, `throughput` | Pass-through chip for smoke tests. |
| `chip.kernel_mzi_mesh` | `stages/chip/kernel_mzi_mesh.py` | `field`, `throughput` (+ `results` when `optimization_source` is set) | `field`, `throughput`, `results` | Kernel-nulling Clements MZI mesh; supports per-pol-arm deployment. |
| `chip.quadrature_reference_mesh` | `stages/chip/quadrature_reference_mesh.py` | `field`, `throughput` | `field`, `throughput`, `results` | Ideal 2N-output quadrature-reference mesh (N tracker + N science rows). |
| `chip_optimization.scipy` | `stages/chip_optimization/scipy.py` | `field`, `throughput`, `geometry` (+ `scene` with disk samples or a non-Taylor `kernel_basis`) | `results` | Scipy broadband chip optimization with optional finite-disk constraints. Restarts run in a spawn process pool when `n_workers > 1`. |
| `chip_optimization.torch` | `stages/chip_optimization/torch.py` | `field`, `throughput`, `geometry` (+ `scene` with disk samples or a non-Taylor `kernel_basis`, + `results` with `warm_start_source`) | `results` | Torch/autograd chip optimization: batched wavelength solves, Taylor, disk-eigenmode, or disk-coherence stellar rows, tracker/amplitude/joint observability regularization. BFGS runs on the BLAS driver in `_bfgs.py` (`bfgs_implementation = "scipy"` for comparison). Restarts run in a spawn process pool when `n_workers > 1`. Restart selection scores the DAC-quantized deployed chip on the full detector grid. `observability_source = "disk"` evaluates the observability regularizers on the scene star's disk (contract note below). |
| `chip_optimization.ideal_kernel` | `stages/chip_optimization/ideal_kernel.py` | `field`, `throughput`, `geometry` | `results` | Guyon et al. (2013) ideal achromatic kernel-null projector; warm-start source for Clements refinements. |
| `detector.ideal_counter` | `stages/detector/ideal_counter.py` | `field`, `throughput`, `scene`, `geometry` | `photon_rates`, `results` | Simple ideal detector for the vertical slice. |
| `detector.mkid` | `stages/detector/mkid.py` | `field`, `throughput`, `scene`, `geometry` | `photon_rates`, `results`, `throughput` | MKID QE, saturation, count rates, opt-in energy-resolution redistribution. Publishes its count model, `port_rate_hz_per_unit_power`. |
| `detector.snspd` | `stages/detector/snspd.py` | `field`, `throughput`, `scene`, `geometry` | `photon_rates`, `results`, `throughput` | SNSPD QE, saturation, dark counts. Publishes its count model, `port_rate_hz_per_unit_power`. |
| `fringe_tracking.closed_loop` | `stages/fringe_tracking/closed_loop.py` | `photon_rates`, `opd_budget`, `wavefront`, `geometry` | `opd_budget`, `results` | Closed-loop piston residuals from the full KILO servo model (the legacy servo-lag model is removed; `use_full_piston_servo_residual = false` raises), classical or photon-Kalman control; optional aperture-filtered von Karman piston, vibration, and (photon-Kalman only) Ornstein-Uhlenbeck fiber OPD drift disturbances. Opt-in fiber models: `fiber_estimator_model = "kalman_bucy"` (delayed continuous-time estimator), `fiber_covariance_model = "projected"`, `fiber_crlb_model = "chip_fisher"` (deployed-chip Fisher bound, which also replaces the common loop's CRLB; `fiber_crlb_source = "disk"` counts the resolved star's disk in the bright outputs and adds `scene` and `throughput` to the consumes). Laser fiber metrology: `fiber_metrology_residual_nm` and `fiber_metrology_bandwidth_hz` replace the raw drift with an asserted residual, left uncorrected by starlight unless `fiber_metrology_starlight_tracking = true`, which feeds it to the configured fiber estimator as an OU process. Publishes its validated params (`tracker_params`) for the characterization stages. |
| `calibration.floor_lookup` | `stages/calibration/floor_lookup.py` | `results`, `scene` | `results` | Calibration systematic floor lookup/subtraction. |
| `sensitivity.detection_curve` | `stages/sensitivity/detection_curve.py` | `results`, `geometry`, `wavefront`, `scene`, `field`, `throughput` | `results` | Planet throughput curve, stellar-disk floor (and its value against stellar diameter on the deployed chip), realized/effective null, leakage rates, static/fast systematic split. |
| `performance.standard` | `stages/performance/standard.py` | `results`, `scene` | `results` | SNR, integration time, and contrast curve. |
| `performance.pdi` | `stages/performance/pdi.py` | `results` | `results` | Polarimetric differential imaging SNR. |
| `performance.hdc` | `stages/performance/hdc.py` | `results`, `scene` | `results` | Detection-mode high dispersion coronagraphy: inverts the matched filter at each `sensitivity.detection_curve` separation anchor for a CCF contrast curve, alongside the broadband curve and their ratio. Needs an upstream `performance.standard`. |
| `characterization.spectro` | `stages/characterization/spectro.py` | `results`, `geometry`, `scene`, `throughput`, `field` (+ `wavefront` with `pointing = "planet"` or `chromatic_piston`; + `photon_rates`, `opd_budget`, `wavefront` with `tracking_mesh = "characterization"`) | `results` | Known-position spectro-port retuning and SNR (AWG or MKID-native accounting); `awg_window_um` (AWG only) disperses a sub-span of the detector grid, its rates flat-density estimates. Publishes the retuned chip's disk leak against stellar diameter and a candidate-validity verdict (below). `pointing = "planet"` and `chromatic_piston` add the offset-pointing terms (below). `tracking_mesh` and `spectro_setpoint_trim` (`stages/characterization/tracking.py`, note below) track on the retuned mesh and trim the spectrograph port. |
| `characterization.detection_curve` | `stages/characterization/detection_curve.py` | `results`, `geometry`, `scene`, `throughput`, `field` (+ `photon_rates`, `opd_budget`, `wavefront` with `tracking_mesh = "characterization"`) | `results` | Characterization-mode contrast curve anchors, with per-anchor disk leak against stellar diameter and candidate validity. Its `Params` model is independent of `characterization.spectro`'s: the two overlap heavily in field names but are separate models with their own defaults, and it reuses that stage's helper functions rather than its schema. The same `tracking_mesh` and `spectro_setpoint_trim`, each anchor on its own mesh. |
| `characterization.hdc_ccf` | `stages/characterization/hdc_ccf.py` | `results`, `scene` | `results` | High dispersion coronagraphy matched-filter cross-correlation on the spectro port (Wang et al. 2017); needs an upstream AWG-mode `characterization.spectro`. Rejects MKID-native spectro payloads (phase 1). Native-content templates (`line_content: native`, the `*_o2` files) are multiplied at their own resolution before the instrument profile, normalized at fixed intrinsic brightness (a featureless source reproduces the upstream rate; telluric absorption of shifted lines removes real photons), and the telluric template is Beer-Lambert rescaled to the scene airmass; a spectrograph window (`awg_window_um`) gets its true share. `star_telluric_rv_kms` moves the star against the tellurics, and the scene planet velocity is relative to the star. `ccf_snr` is the whole-planet statistic; `species_detection_snr` (with `planet_template_without_species`) is the significance of one species' lines alone. `ccf_*_rate_hz_total` are what the channels carry; `upstream_window_*` the width-allocated upstream budget. |
| `diagnostics.fringe_observability` | `stages/diagnostics/fringe_observability.py` | `field`, `photon_rates`, `results`, `geometry` | `results` | Fringe-tracker piston/amplitude observability audit (SVD/CRLB, acquisition, cophasing handoff). |

Contract notes (subtleties that are easy to get wrong):

- Stellar photons in a band: every stage that prices the star in a
  photometric band takes `state.scene.star_band_magnitudes[band]` when
  present, else its legacy rule (scene J straight into the band's zero
  point, or the detector's `derive_band_mag_from_scene_jmag` colors).
  Detector and characterization `band` defaults to `"J"` and is not
  inferred from the grid; a mismatch logs a warning. The background stages
  and the simultaneous-band helper (`stages/_science_bands.py`) infer the
  band nearest the grid center from `BANDPASS_UM` (0.7625 um is I).
  `simultaneous_science_band_specs` adds custom passbands to the letter
  list on `sensitivity.detection_curve`, `fringe_tracking.closed_loop`, and
  `diagnostics.fringe_observability`. One rule in `_science_bands.py`
  (`_pool_bands`) names the run's own band for all three; bands may not
  overlap; closed loop and observability clip each band on its own
  detectors, and observability stacks one Fisher block per band.
- Single-aperture piston (`ao_piston_residual_source = "fringe_observability"`):
  `fringe_observability_predictive_model = "causal_wiener"` builds the
  AO-residual piston spectrum from `ao.pyramid_wfs`'s
  `piston_temporal_model` and takes the Yovits-Jackson MMSE in the noise
  density `2 x CRLB x frame`; its bandwidth replaces the tracker's `f_3db`
  for the piston leg (characterization reads it from sensitivity's
  bandwidth diagnostics). `temporal_kalman` (the AR(1) surrogate stepped at
  the observability frame, about 40x optimistic in variance for NAYRA) is
  kept for the retired fiber config. Derivation in
  `tests/physics/notes/fringe_disturbances.md`.
- `sensitivity.detection_curve` and `performance.standard` read `opd_budget`
  opportunistically as a `cache_key_extras` entry, not a validated consume.
- `sensitivity.detection_curve`'s disk floor is the signed excess
  `<T(r) - T(0)>` on Gauss-Legendre nodes inside the stellar radius (16, or
  about three per radial fringe period once the disk spans several periods
  of the longest baseline), so the separation grid does not have to cover
  the stellar radius. It also publishes that floor on the deployed chip
  against stellar diameter (`disk_floor_diameters_mas`,
  `disk_null_floor_vs_diameter`: 0, the scene diameter, and a log grid set
  by `disk_floor_diameter_min_mas`, `_max_mas`, `n_disk_floor_diameters`).
  The chip is not retuned per diameter.
- Disk leak against diameter in the characterization stages:
  `characterization.spectro` publishes `disk_leak_diameters_mas` and
  `spectro_disk_leak_per_wl_vs_diameter`, the optimizer-grid and design
  responses, and `spectro_null_constraint_leak_vs_diameter` (what the
  configured null constraint measures, which equals the physical disk leak
  only under physical disk rows). `characterization.detection_curve` publishes
  the per-anchor `anchor_*` equivalents. Off the scene diameter the
  quadrature is refined per diameter (`disk_leak_vs_diameter_n_radial`,
  `_n_pa`). `spectro_candidate_valid` (`spectro_candidate_valid_per_anchor`)
  is everything `optimization_success` checks except the null margin, so a
  caller can re-judge the null at another diameter. The paper survey reads
  all of these.
- Draw identity between sensitivity and characterization: sensitivity
  publishes `mc_seed_resolved` (drawn from the stage RNG when `mc_seed` is
  `None`), `mc_arm_local_seeds`, `mc_joint_seed`, `arm_local_fibers_common`,
  `trim_shared_arms`, and `chip_deployment_mode`, and both characterization
  stages draw from those. `trim_shared_arms = None` follows the chip's
  `deployment_mode`: a `shared` chip pools trim photons and gives both
  polarization arms one fiber draw, and `per_pol_arm` (KILO) keeps them
  independent. A shared chip with per-arm fiber covariances from the tracker
  is rejected at stage entry. `systematic_static_variance_fraction` is the
  static share of the whole null-instability variance in all three stages.
- Tracking on the characterization mesh (`stages/characterization/tracking.py`).
  `tracking_mesh = "characterization"` runs `fringe_tracking.closed_loop`
  itself, built from its published `tracker_params`, on a view of the state
  with the retuned mesh deployed (`deployed_state`: the chip payload's stacks
  with the chip's `input_phase_correction`, the field `U_new U_old^H E_out`,
  and the detector's true-wavelength rates through its published count model
  `port_rate_hz_per_unit_power`). Sensitivity's `_opd_budget_piston_residual`
  and `_assemble_piston_covariances` rebuild the covariance keys on a
  stage-local copy of the sensitivity payload, with the common-piston
  bandwidths from `_ft_published_common_bw_split`; the stage's bandwidth split
  reads the new tracker payload from a state copy, while published results go
  on the original state. Sensitivity's detection trim, MC seeds, and the
  amplitude servo stay the detection run's. Needs a true-rate tracker
  (`photon_kalman` or `tracker_qe`) and `ao_piston_residual_source =
  "opd_budget"`, the retuned realized-null MC, a square chip, and the
  detection chip's and detector's port partition. Every tracker bandwidth the
  blend falls back on is the rerun tracker's (the fiber `f_fiber_hz`, and the
  piston-only fast bandwidth without a variance blend); an explicit override
  stays. The replay assumes no stage after the chip, up to this characterization stage, changes the field port by port, which published state cannot show. The
  view's capped rates, per-port totals (`port_rates`,
  `uncapped_port_rates`), saturation flags, and `photon_rates` stay the
  detection run's. The chip-Fisher bounds amplify last-bit field differences
  about 1e5 times, so the path reproduces the detection tracker on the
  detection mesh to about 1e-10.
- The spectro floor carries the detection setpoint trim and dither as the
  spectro share (`n_spectro / n_dark`) of `effective_null_with_disk` above
  the realized null plus disk floor (`_spectro_override_extra`), and the
  detection bias in the cross variance (`_spectro_bias_leakage`). With the
  port's own trim the share is taken of sensitivity's floor without its trim
  instead (`effective_null_with_disk_without_setpoint_trim`, under its
  residual-starlight rule, which can hide or replace the trim).
  `spectro_setpoint_trim` replaces both with the port's own trim per arm
  (`SPECTRO_TRIM_KEY` on the stage-local sensitivity copy), solved by
  `_solve_trim_fixed_point` on a first evaluation's static plus dynamic leak
  (plus any planet-pointing calibration noise, static-speckle drift, and
  chromatic-piston slope outside the MC) less that share, each arm's sky
  through the retuned rows (one averaged scalar per arm under
  `background.space_zodi`, an approximation) plus the readout's dark counts
  (`_readout_dark_rate_hz_per_arm_port`: every read pixel in every AWG bin, or
  the MKID `n_spectro_pixels`; one rate per arm and port on the curve), and
  the stage detector's stellar counts per arm
  (`_detector_arm_stellar_rates_hz`) times the lock-in throughput
  (`_lockin_throughput`: `awg_throughput` for an AWG—or an MKID with
  `broadband_through_awg`—times, on spectro, the AWG's dispersed fraction,
  else `1` for native MKID readout). Any planet-pointing calibration noise is
  allocated per arm as `calibration_noise_leak / (n_arms * w_a)`. When
  `awg_window_um` is set, every wavelength-resolved lock-in quantity—static
  leak, retuned MC dynamic floor, static-speckle drift, chromatic-piston
  slope, and each arm's transported off-axis coupled star fraction—is weighted
  over the detector bins inside the window, while science metrics retain
  full-band weights. Under `pointing = "planet"` the off-axis star coupling
  ratio cancels identically in `photon_limited_setpoint_trim` for any positive
  coupled starlight, zero coupled starlight returns zero trim leak, and
  solutions whose analytic fixed-point small-angle dither amplitude reaches
  1 rad or whose trim leak exceeds the sensed window's transported coupled
  star fraction are rejected as infeasible. The curve has no window settings, so the two stages agree for a
  full-band AWG and the upgraded KILO configuration, not behind a windowed
  AWG. The stage then evaluates again. Per-arm trims only, and the
  realized-null MC is required.
- Every stage or output that rebuilds input fields carries the product of
  the upstream `static_field_factor` components (`stages/_static_field.py`).
  The chip optimizers' `_require_field` multiplies them in relative to the
  design bin, so the chip is tuned against the fiber dispersion.
  Sensitivity applies them in the chip arms' phase frame (absolute for a
  shared chip, design-bin-relative under a per-arm trim) and publishes
  them as `static_field_factors`. The characterization stages stack one
  set of optimizer rows per chip arm (weighted by `sqrt(w_a)`), evaluate
  every leak per arm on `U(l) diag(f_a(l))`, and weight the per-arm
  results. Fields rebuilt from coupling and area power-normalize each
  arm's factors per bin (`power_normalized_factors`), as sensitivity
  normalizes by transported stellar power, because the detected rates
  already carry the fiber transmission. The chip-field plot helpers fold
  the normalized factors into the effective stack the same way.
- `performance.standard` recomputes leakage from the sensitivity-published
  effective null (the published leakage-rate keys are debug-report inputs)
  and applies `nsc_systematic_reduction` only to the null-instability
  systematic term, not mean-leakage photon noise.
- Spectrograph throughput on the broadband characterization numbers.
  `broadband_through_awg` (default false, on both characterization stages;
  `characterization.detection_curve` gains its own `awg_throughput` for it)
  charges `awg_throughput` to every optical term of the broadband SNR: `S`,
  `B`, `Sky` by the throughput, `systematic_var`, `leakage_drift_var`, and
  `static_speckle_drift_var` by its square, and so `snr`, `snr_per_anchor`,
  and `contrast_5sigma`. Under `spectrograph = "mkid"` it also charges the
  per-bin SNR and max R (an AWG always charges those). Dark counts are not
  charged. It is rejected with an AWG that disperses part of the band
  (`awg_window_um`, `awg_free_spectral_range_fraction < 1`), whose lost
  light the broadband number does not model. Which keys are before the
  spectrograph: `planet_signal_rate_hz`, `leakage_rate_hz`, the sky rates,
  the throughputs, and the leak fractions of both stages, and the survey's
  `char_planet_signal_rate`, `char_leakage_rate`,
  `char_sky_rate_per_spectro_port`, `char_planet_signal_rate_pdi`, and
  `char_leakage_rate_pdi`. Detected (after it): `awg_total_*` and the AWG
  per-bin arrays (`awg`), which always carried the AWG, so
  `characterization.hdc_ccf`, built on them, does not pay twice. Both stages
  publish `broadband_through_awg` and `broadband_optical_throughput`, and
  the spectro stage `integration_time_s`. `outputs/paper.py` reads
  `broadband_optical_throughput` (curve first, then spectro, else 1) when it
  reprices `char_snr_4h` and `char_max_R`, records it as
  `char_broadband_throughput` in the survey and PDI tables, and charges it
  to the characterization PDI's planet, leak, and sky. The survey assumes
  one throughput across its grid: a row blended from two cells carries the
  nearer cell's. The retune never sees it. The upgraded KILO survey keeps
  `spectrograph = "mkid"` accounting (MKID resolving power and sampling)
  with the AWG throughput charged; only the HDC target child
  (`kilo_keck_6_upgraded_hdc_targets.toml`) samples with the AWG.
- `leakage_drift_fraction` / `leakage_drift_correlation_time_s` (on
  `performance.standard` and both characterization stages) add a slow OU
  drift variance beside `systematic_var`, which keeps its meaning; NSC does
  not reduce the drift. `performance.hdc` and `characterization.hdc_ccf`
  inherit the two params from their upstream payload, not from their own
  `Params`.
- `characterization.spectro` and `characterization.detection_curve` (whose
  `Params` model is its own, not shared) both honor `NULLSIM_TORCH_COMPILE`
  for `compile_objective` and force serial restarts when compilation is on.
  `characterization.hdc_ccf` runs no optimizer and has neither knob.
- `chip_chromaticity_model` (`legacy` default, `parametric`, `physical_mzi`)
  lives separately on `chip_optimization.*`, `chip.kernel_mzi_mesh`, and both
  characterization optimizers (which accept only `legacy`/`physical_mzi`, via
  `PhysicalMZIChromaticityParams`); set it on every stage that models the
  same chip. Every `U(lambda)` rebuild goes through `_phase_scale_factors_numpy`
  / `_coupler_kappa_numpy` (stages) or `PhysicalMZIChromaticity` (physics).
  Under `physical_mzi` the internal phase is linear in each path's stored
  theta (no wrap), the same branch rule as phi: the torch optimizer publishes
  the stack built from the theta it trained, and the numpy paths all wrap
  theta to `[0, 2 pi)` before building.
- `injection.grating_coupler`'s `static_field_factor` is the full applied
  factor (peak efficiency and passband included), like `polarization.pm_fiber`'s
  J00. Its jitter is not applied by the stage: sensitivity's realized-null MC
  draws one unit normal per (term, physical mode) on its own stream
  (`grating_jitter_seed`), shared by both polarization arms and duplicated
  inputs, and multiplies the field by `exp(z . B + z . H . z / 2)`, exact
  because `ln f` is quadratic in tilt and decenter. The fringe tracker
  removes none of it. The variance rides in the amplitude leg of the
  bandwidth blend (excluded from the piston and fiber legs). Sensitivity
  publishes `grating_jitter_log_basis_per_arm` and
  `grating_jitter_log_hessian_per_arm` (per coupler, on the chip inputs,
  through `_static_field.field_jitter_basis`), `grating_jitter_seed`,
  `grating_jitter_null_first_order`, and
  `realized_null_depth_without_grating_jitter`; both characterization stages
  replay the basis with `include_amplitude`. `sky_tilt_jitter_rms_lambda_over_d`
  unset takes `ao.pyramid_wfs`'s sub-aperture tilt (a `cache_key_extras`
  read of `wavefront`), zero without AO.
- Chip optimizer null keys (`chip_optimization.torch`). The physical nulls
  are measured on the deployed chip (DAC-quantized, unwrapped, exactly
  `optimal_chip_params`) on every detector bin and reduced the way
  `sensitivity.detection_curve` reduces it: per delay state, arm, and bin,
  port power over transported on-axis stellar power. States are averaged,
  arms combined by photon share, and bins by photons (detector-free weights,
  `optimization_physical_null_arm_wavelength_weights`).
  `optimization_on_axis_null_depth_*` and
  `optimization_disk_integrated_null_depth_*` are the dark-port detection
  nulls. `optimization_constrained_port_*` adds the spectro ports the
  objective constrains. `optimization_selection_null_depth_final` (band
  disk-integrated detection null, or on-axis under
  `optimization_selection_null_metric = "on_axis_fallback"` when the disk
  cannot be integrated) drives restart selection, both target exits, and
  `optimization_null_target_met_final`. `optimization_objective_null_depth_final`
  is an objective diagnostic, not a physical null: a row average for the
  Taylor and eigenmode bases, and under `disk_coherence` still the
  objective's own spectral reduction and denominator. In the static limit
  the on-axis null equals sensitivity's `ideal_chip_null_depth`, and
  `optimization_disk_null_floor_final` its `disk_null_floor`.
- Piston observability on the resolved star. `observability_source = "disk"`
  (`chip_optimization.torch`) and `fiber_crlb_source = "disk"`
  (`fringe_tracking.closed_loop`, chip Fisher only) replace the on-axis point
  with the scene star's disk-coherence rows (`_disk_coherence_field_stack`,
  the grid of `_converged_disk_coherence_grid`). Rows add their powers and
  derivatives in every output before whitening: they are one source, unlike
  delay states, which stay separate pointings judged on the worst. In the
  torch helpers a field with a trailing row axis, `(W, M, P, K)`, selects the
  row path (`_source_rows_power_and_gram_torch`); the tracker, amplitude, and
  joint terms, their bootstrap versions, rank-priority selection, and the
  published singular values all take it, the amplitude-mismatch term does
  not, and the joint rank bound is still counted on the point fields. The
  tracker converts power to counts with one factor per wavelength and arm
  (total unclipped rate over total output power, all outputs), rescales the
  rows to the on-axis total power, and then applies the per-group cap to the
  disk's counts and Jacobian rows. Neither path floors row variances at one
  count as the audit stage does.
- Tracker term of the characterization retune. Both characterization stages
  take `observability_source`, `tracker_observability_n_spectral_channels`
  (default 1), and `tracker_observability_grouped_channels` with the torch
  chip optimizer's names. One rule (`spectro._uses_tracker_source`: a
  tracker weight or bound is set and one of these is off its default)
  selects the new term, and every refusal and the provenance key follow it.
  Otherwise the legacy term applies: the design bin and the stage's own
  on-axis field (`_tracker_field`, power-normalized arms, not the optimizer's
  units); its soft losses average over delay states, its hard bound holds
  per state, and its headline values are the state with the largest CRLB.
  The new term builds a `physics.characterization.TrackerSource`
  (`spectro._tracker_source`) from the star fields `chip_optimization.torch`
  publishes (`optimization_star_input_fields`, `(S, M, W, P)` on the
  detector grid, with `optimization_star_input_wavelengths_um`), because the
  chip stage has already replaced `state.field` with its outputs. Warm start
  and fields come from one component (`_chip_optimization_component`; `auto`
  refuses two). Under `"disk"` the fields become disk-coherence rows on the
  optimizer's published `optimization_disk_coherence_grid`. Channels follow
  the detection rule: grouped (unless one channel is asked of an optimizer
  with `optimization_broadband_refine` false) splits every detector bin into
  `n` contiguous groups; otherwise `n` representative bins of the
  optimizer's own grid (`optimizer_wavelength_indices`). The contract is
  equality with the optimizer's published diagnostic on the deployed chip,
  not with what it optimized: under `broadband_refine = false` its bootstrap
  tunes the bin nearest `wl_design_um` with the unscaled design unitary,
  which no deployed chromatic chip reproduces. `optimize_torch`
  then evaluates the detection optimizer's reductions on the chromatic chip
  at each source wavelength, one stack shared with the science terms:
  worst state for hinge, CRLB, and the published values, CRLB the largest
  over states, so a floor in nm^-1 means the same in both optimizers. Each
  state's hard bound is an extra output of the memoized SLSQP forward.
  `characterization_torch.tracker_singular_values_per_state` gives the
  published values for any deployed stack. With the term active, the scipy
  backend (refused at parameter time), `pointing = "planet"`, and no bright
  port are refused. The spectro stage's `tracker_observability_crlb_loss` is
  the objective's eps-regularized penalty `(CRLB / target)^2`: on the torch
  path 0 when its weight is 0, on the legacy scipy path computed whenever
  any tracker term is active. The detection optimizer's
  `tracker_observability_crlb_loss_final` is the unregularized worst-state
  value, always computed; the curve publishes the RMS CRLB
  (`tracker_crlb_rms_nm_per_anchor`), the comparable quantity. With a disk
  source and a hard bound the candidate verdict depends on the star's
  diameter, a point-source scene included
  (`tracker_validity_depends_on_diameter`), and the survey counts a host of
  any other diameter as infeasible whether or not it can move the disk leak
  (`outputs.paper._tracker_bound_gate`, with the caller's `_same_disk_mas`).
- `kernel_basis = "disk_coherence"` (both chip optimizers): the stellar rows
  are an exact factor of the scene star's disk coherence matrix at every
  optimizer wavelength and arm (`physics.characterization.disk_coherence_rows`,
  static phases carried), so the leakage term is the disk-integrated leak
  over dark plus spectro ports. `_converged_disk_coherence_grid`
  (`chip_optimization/__init__.py`) refines `disk_coherence_n_radial` x
  `disk_coherence_n_pa` once per run, before rows and score are built
  (`disk_coherence_fixed_grid = true` opts out and warns), and
  `optimization_disk_coherence_grid` records the result. `kernel_order` and
  `disk_eigenmode_count` are unused. One star replaces a sum of unit rows, so
  the other objective weights must be rescaled when switching bases.
- Characterization `pointing = "planet"` (`characterization.spectro` only;
  `characterization.detection_curve` and detection stay star-centered).
  Every field and published leak fraction is referred to the star-centered
  coupled star (`detected_stellar_rate_hz`, `leak_fraction_reference`), so
  nothing divides by the star's offset overlap and a planet on a zero of it
  runs. `ModeAcceptance.relative_amplitude` is `c(q - p) / c(0)`; the drawn
  static speckle rides on the acceptance as `star_static_field`
  (`StaticStarField`), which `star_amplitude` adds to every stellar disk
  point (never to the planet), so the disk builders and the optimizer rows
  carry it. Point-star paths fold `_PointingTerms.star_factors` into the
  stacks; disk paths use plain stacks. `null_floor` and every constraint
  margin are relative to the band-mean coupled star
  (`null_floor_reference_ratio`, the optimizer's `stellar_reference_power`
  scale), which keeps a config's `null_floor` meaning. The MC normalizes by
  the star-centered star (`realized_null_depth_mc` `reference_power`), the
  AO halo is an additive MC field with its own leg at
  `1 / (2 tau_I)` (`halo_intensity_correlation_time_s`), and the analytic
  halo, speckle, and chromatic lines group duplicated inputs
  (`_incoherent_port_leak`). Calibration noise (`calibration_n_spectral_coefficients`)
  and speckle drift are static leak; the drift also adds a slow variance
  (`static_speckle_drift_var`). The chromatic piston is one tracked
  design-bin remainder (MC piston covariance, or the scalar RMS) plus an
  untracked slope line, with an imperfect dry feed-forward
  (`chromatic_piston_feed_forward_error`). Extra MC inputs ride a
  stage-local copy of the sensitivity payload (`_with_pointing_terms`). The
  pooled tracker payload is found as sensitivity finds it
  (`_find_fringe_observability_payload`, instance ID or type prefix).
- Characterization `disk_weighting = "physical" (the default for
  `disk_kernel_order <= 1`) builds its optimizer rows from the same
  `disk_coherence_rows` factor that `spectro_disk_leak` integrates, so the
  constraint equals the reported disk leak on the
  `disk_integral_n_radial` x `disk_integral_n_pa` grid. `disk_n_rings` and
  `disk_n_azimuths` only switch the finite disk on or off. The disk integral
  warns when one refinement moves a port's leak by more than 5% or the
  fringe aliasing bound fails. The scipy characterization search is bounded
  to the deployed phase branch `[0, 2 pi - one DAC step]`.
- Process pools: `n_workers > 1` on the chip optimizers and on both torch
  characterization stages runs independent starts in spawned processes (torch
  children pinned to one intra-op thread), selecting in start order, so pooled and serial
  runs pick the same chip (endpoints agree to floating-point reduction order).
  The characterization pool is persistent per process. These compose with
  CLI sweep workers (five cells with five starts is 25 processes), and
  scripts that call these stages need an `if __name__ == "__main__":` guard.
  CLI sweep workers default to one intra-op thread, and an explicit
  `OMP_NUM_THREADS` supplies every unset backend variable.

Stage-family tests live under `tests/stages/`, with additional integration
coverage in `tests/examples/`.

## Physics Layer

`nullsim/physics/` should remain independent of TOML, `SimulationState`, and
stage execution except where explicitly documented. Derivation notes and
pinning rationale live in `tests/physics/notes/*.md`.

| File | Responsibility |
|---|---|
| `grating_coupler.py` | Surface grating coupler fed by a lenslet: passband `exp(-u^2)` with `u = (lambda_c/lambda)[(lambda - lambda_c)/L + tau]`, decenter amplitude and chromatic phase `u xi`, 1 dB bandwidth conversions, sky tilt to decenter and pupil shear to tilt at the Ruilier optimum, log-field derivatives for jitter, diffuse acceptance of the walked-off mode. Derivation in `notes/grating_coupler.md`. |
| `offset_pointing.py` | A mode's acceptance pointed away from the star: `ModeAcceptance` (pointing, iris, fixed-size mode, grating walk-off; `relative_amplitude` = `c(q - p) / c(0)`, the generalization of `angular_coupling_amplitude`; `star_amplitude` adds a `StaticStarField`), tilt moments, `phase_screen_coupling_variance`, the first-order field a residual phase screen couples into an off-axis mode, and `halo_intensity_correlation_time_s`, the frozen-flow integral time of that field's intensity. The overlap itself, with iris and walk-off, is `ruilier_cassaing.pupil_mode_overlap`. Derivation in `notes/offset_pointing.md`. |
| `chromatic_piston.py` | Ciddor (1996) refractivity of moist air, dry and water vapor chromatic fractions between bands, `chromatic_piston_fractions` (design-bin remainder with an imperfect dry feed-forward, and the untracked slope), and the frozen-flow PSD of the raw von Karman differential piston (pair and pupil-mean-referenced). |
| `aperture_filters.py` | Noll single-axis Zernike tilt filter `8 J2(x)^2/x^2` and its share of a power-law phase PSD; tilt in `lambda/d` and edge-to-edge OPD. Pinned to `0.448 (d/r0)^(5/3)`. Piston filter and the frozen-flow temporal PSD of a sub-aperture's piston (`frozen_flow_piston_psd`). |
| `kolmogorov.py` | Kolmogorov turbulence constants, r0 scaling, phase variance, effective wind speed. |
| `ruilier_cassaing.py` | Single-mode fiber coupling; exact off-axis overlap (`angular_coupling_amplitude`, signed, and `angular_coupling_factor`, by Gauss-Legendre quadrature); `DIFFUSE_SINGLE_MODE_ACCEPTANCE` (1 - exp(-2 rho^2) = 0.919) for diffuse backgrounds. |
| `clements.py` | Clements unitary decomposition and reconstruction; balanced-MZI chromatic cell (`physical_mzi_cell`, `reconstruct_clements_physical_mzi`, `PhysicalMZIChromaticity`), derivation in `notes/physical_mzi.md`. |
| `jones.py` | Jones matrices, waveplates, Stokes conversions, PM fiber birefringence/leakage, PBS arms, `DualPolField`. |
| `photometry.py` | Vega zero points (V, R, I, Y, J, H, K) and photon-rate conversions; per-band star magnitudes (`resolve_star_band_magnitudes`, catalog over colors over legacy) and a broad-band SED photon rate (`sed_photon_rate_per_m2_per_bin`). |
| `pupil_geometry.py` | Keck/KILO/E-ELT sub-aperture packing, pupil constraints, seed strategies. |
| `fresnel.py` | Angular-spectrum scalar propagation. |
| `uv_coverage.py` | Baseline enumeration, ENU-to-UV projection, off-zenith sky-plane projection. |
| `stellar_disk.py` | Uniform-disk null floor as the disk excess over the on-axis throughput, on a Gauss-Legendre radial quadrature. |
| `planet_throughput.py` | Off-axis input fields, chip throughput vs separation, dark-port transmission maps. |
| `realized_null.py` | Monte Carlo AO-realized null-depth statistics, including IID + common-mode piston covariance and an optional log-field jitter basis (grating coupler) on its own seeded stream; photon-weighted band leakage mean and within-azimuth RMS (`band_leakage_statistics`); first-order jitter leak (`field_jitter_first_order_leak`). |
| `quadrature_fringe_tracker.py` | Quadrature-reference mesh primitives and analytic observability/CRLB estimates. |
| `scintillation.py` | Scintillation and amplitude-servo residual model. |
| `fringe_tracking.py` | Piston-servo bandwidth, disturbance terms (aperture-filtered von Karman differential piston, Conan et al. 1995), Ornstein-Uhlenbeck fiber drift structure function and tracking residual, photon-Kalman residual budget, AR(1) temporal-Kalman covariance surrogate, and the causal (Yovits-Jackson) MMSE of a stationary process in white noise with its per-mode covariance (`causal_wiener_piston_covariance`). |
| `systematic_bandwidth.py` | Effective bandwidth for null-instability noise; slow leakage drift as an OU process (`ou_mean_variance_factor`, `leakage_drift_variance`, `integration_time_for_snr_with_drift`). |
| `spectroscopy.py` | Spectro-port SNR, max resolving power, AWG spectrograph model. |
| `mkid.py` | MKID resolving power and energy-response matrix primitives. |
| `spectra.py` | Template spectrum loading, constant-R grids, Doppler shift, resolving-power convolution, flux-conserving resampling; `observe_through_transmission` (multiply at native resolution, then the instrument profile). |
| `hdc.py` | High dispersion coronagraphy matched-filter CCF budget: channelization, template weights, self-subtraction (global and per island), the RV scan (`ccf_rv_scan`) with its grid-wide localization verdict under a modeled residual leak, and the inverse solve `ccf_contrast_at_target_snr` (faintest contrast reaching a target SNR). |
| `pdi.py` | Polarimetric differential imaging SNR primitives. |
| `characterization.py` | Known-position chip optimization for spectro mode (`optimize_characterization`, whose results carry `candidate_valid`, everything but the null margin). Piston-averaged port power (`piston_averaged_port_power`, `mode_piston_opd_covariance_m2`). Stellar disk: `spectro_disk_leak` integrates the cached disk coherence matrix, `disk_coherence_rows` factors it into at most `n_modes` optimizer rows per wavelength, and the quadrature checks are `disk_quadrature_excess` (one refinement per axis), `disk_quadrature_for_tolerance` (refine until it passes), and `disk_pa_aliasing_bound` (fringe-only angle bound, blind to sector coupling harmonics). |
| `characterization_torch.py` | Torch backend for characterization optimization: one memoized forward per SLSQP point serves objective, constraint, and their gradients. Independent starts in a persistent spawn pool (`n_workers`), discarded on any start failure. With a `TrackerSource` the tracker terms are the detection optimizer's (`tracker_singular_values_per_state`). |
| `matched_filter.py` | Whitened multi-port spectral matched filter and nuisance-projected SNR (thin SVD). Diagnostics only: no published SNR uses them. |
| `imaging.py` | Aperture-synthesis image reconstruction: beam patterns, photon-count observations, SNR maps, NNLS. |
| `fringe_observability.py` | Piston/amplitude observability primitives: response matrices, SVD/CRLB, Monte Carlo estimation, Gauss-Newton capture range, acquisition scans, cophasing handoff. `partially_coherent_channel_count_response`: channel counts and piston and fractional-intensity Jacobians of a source given as incoherent field rows (a resolved star's disk-coherence rows); derivation in `notes/partially_coherent_tracking.md`. |
| `reflected_light.py` | Reflected-light planet/star contrast (albedo × Lambertian phase × (R_p/a)²). |
| `ideal_coronagraph.py` | Guyon et al. (2006) ideal coronagraph bound and photon-limited 5σ contrast curve. |

Tests: `tests/physics/test_*.py`.

## Output Layer

The output layer is registry-driven: configs name plots/tables in `[output]`,
and the CLI resolves names against the shared registry.

- `nullsim/outputs/__init__.py` — `RunRecord` (one sweep cell or single run)
  and `RunCollection` (all records plus output directory).
- `nullsim/outputs/sweep_results.py` — long-format `sweep_results.parquet`
  with scalar results, spectra, contrast curves, and sensitivity/
  characterization scalars.
- `nullsim/outputs/paper.py` — opt-in `[output].paper = true` bundle writer.
  Creates `paper/` beside `plots/` and `tables/`; reuses registered writers
  and adds paper-only schematic PDFs and LaTeX result tables. The full
  emitted set is recorded in `paper_manifest.json`. The exoplanet survey
  tables price each host's own stellar disk on the cells bracketing it
  (`_bracketing_cells`): the two J cells around the host, each scaled to its
  flux, and at each J the chips tuned just below and just above the host's
  diameter. A host on a cell or beyond the grid takes one cell on that axis;
  the other axis can still bracket. `_combine_cell_rows` lets each mode pick
  its chip per J level (valid before invalid, disk correction applied before
  not, then higher SNR) and builds every column of the mode from its valid
  levels only, log-linear in J for positive values and linear for signed ones.
  Each priced chip interpolates the stages' published
  disk-vs-diameter arrays to the host diameter as a local power law in the
  excess over the point-source entry (`_interp_disk_vs_diameter`). Detection
  composes chip plus disk, then `effective_null_override`, the
  residual-starlight combine, and performance floors, in stage order.
  Characterization moves only the static leak and re-judges feasibility with
  the stage's own rule (`_host_null_verdict`). Columns `star_disk_source`,
  `host_disk_mas`, `assumed_star_disk_mas` (diameter evaluated, clamped to
  the grid), `host_archive_radii_rsun`, `disk_null_floor`, `cell_disk_mas`,
  `char_cell_disk_mas`, `char_chip_disk_mas`, `cell_jmag`, `char_cell_jmag`,
  `cell_jmag_lo`/`_hi`, `det_jmag_weight_hi`, `char_jmag_weight_hi`,
  `det_chip_choice`, `char_chip_choice`, and `char_star_disk_source` record
  the inputs; PDI rows carry each mode's chip and look it up again by it. Between
  characterization anchors the curve is interpolated linearly (a chord, about
  15% below an exact retune mid-interval on the upgraded design). The catalog's
  `phase_convention` selects the Lambert phase factor.

Registered plots:

| Name | File | Purpose |
|---|---|---|
| `contrast_curve` | `outputs/plots/__init__.py` | Basic contrast curve plot. |
| `detection_space` | `outputs/plots/detection_space.py` | Exoplanet population overlay with contrast curves; overlays `performance.hdc` CCF curves as dash-dot lines in one fixed HDC colour, with each record's J/time/R identity carried by the label rather than the colour. |
| `subaperture_layout` | `outputs/plots/subaperture_layout.py` | Pupil/sub-aperture layout panels. |
| `uv_coverage_grid` | `outputs/plots/uv_coverage_grid.py` | KILO-style UV coverage grid. |
| `chip_diagnostics` | `outputs/plots/chip_diagnostics.py` | Detection-chip power, matrix, DAC, and spectrum diagnostics. |
| `chip_diagnostics_characterization` | `outputs/plots/chip_diagnostics.py` | Characterization retune diagnostics. |
| `cophasing_unitary` | `outputs/plots/cophasing_unitary.py` | Cophasing-mode ABCD, pair graph, OPD-incidence, and handoff diagnostics. |
| `loss_budget` | `outputs/plots/loss_budget.py` | Throughput/loss breakdown. |
| `contrast_curves_multiband` | `outputs/plots/contrast_curves_multiband.py` | Multi-band/multi-time contrast curves. |
| `calibration_time` | `outputs/plots/calibration_time.py` | Optimizer convergence / calibration-time plot. |
| `debug_report` | `outputs/plots/debug_report.py` | Multi-page pipeline audit report. |
| `imaging_reconstruction` | `outputs/plots/imaging_reconstruction.py` | Truth/SNR/beam imaging artifacts for space nuller reconstruction. |
| `null_transmission_map` | `outputs/plots/null_transmission_map.py` | Summed dark-port transmission map over sky coordinates. |
| `fringe_observability` | `outputs/plots/fringe_observability.py` | Fringe-tracker observability diagnostic panels. |
| `hdc_ccf` | `outputs/plots/hdc_ccf.py` | HDC cross-correlation diagnostics: channelized spectra, template weights, SNR vs resolving power, SNR vs trial radial velocity. |

Registered tables:

| Name | File | Purpose |
|---|---|---|
| `performance_summary` | `outputs/tables/__init__.py` | One row per run with headline scalar metrics. |
| `characterization_summary` | `outputs/tables/__init__.py` | One row per `characterization.spectro` result component. |
| `hdc_detection` | `outputs/tables/__init__.py` | Long-form detection-mode HDC curve: one row per `performance.hdc` separation anchor (both contrasts, gain, target SNR, time, R). |

Tests: `tests/outputs/test_outputs.py`, `test_end_to_end.py`, `test_paper.py`,
`tests/outputs/plots/test_*.py`.

## Catalogs and Data

- `nullsim/catalogs/exoplanets.py` — validates NASA Exoplanet Archive-style
  CSV snapshots, computes/verifies snapshot hashes, classifies planets with
  versioned rules (including `kilo_paperv3`), derives separation in mas when
  needed. `host_stars` resolves one radius per host (the median over its
  planets' `st_rad`, archive values kept), falling back to a main-sequence
  radius from `st_mass` (Demircan & Kahraman 1991) only inside
  `main_sequence_domain`. `host_angular_diameter_mas` converts it with the
  distance. `[catalog.exoplanets]` accepts `phase_convention`
  (`"orbit_averaged"` 3/8 default, or `"quadrature"` 1/pi), dated
  `amendments`, and `retrieval_date_basis` (`"file_date"` when the pull date
  was not recorded).
- `nullsim/data/exoplanet_catalogs/nasa_exoplanet_archive_paperv3.csv` —
  packaged snapshot used by detection-space outputs (no host-star columns).
- `nullsim/data/exoplanet_catalogs/nasa_exoplanet_archive_paperv3_corrected.csv`
  — the paperv3 rows plus `st_rad`, `st_mass`, and `st_spectype` from the
  archive's pscomppars, the Lalande 21185 (GJ 411) distance corrected
  from its parallax, and 24 astrometric true masses replaced by the median of
  their other published (Msini) masses. Used by `kilo_keck_6_upgraded.toml`,
  which records all three amendments.
- `nullsim/data/kilo_reference/*.json` — KILO reference data for plot
  overlays and calibration floors.
- `nullsim/data/nayra_reference/*.json` — NAYRA E-ELT reference data
  (`calibration_time_J_M18.json`, `calibration_time_J_M36.json`).
- `nullsim/data/spectra/*.csv` — HDC template snapshots, 0.5–1.8 um, all on
  one constant-R grid. Two resolving powers, kept distinct in the headers and
  never conflated: `sampling_resolving_power` = 90000 (the grid, three samples
  per FWHM) and `lsf_resolving_power` = 30000 (the content). Nine files:
  reflected planet albedos (`earth_albedo`, `venus_albedo`) from the NASA
  Planetary Spectrum Generator, PHOENIX stellar photospheres (`stellar_g2v`,
  `stellar_k2v`, `stellar_m2v`), ESO SkyCalc total transmission
  (`telluric_maunakea`, `telluric_armazones`), and SkyCalc sky radiance
  (`sky_radiance_maunakea`, `sky_radiance_armazones`, airglow plus atmospheric
  thermal emission; packaged and loadable, consumed by no stage yet).
  A tenth, `stellar_f8v` (PHOENIX 6200 K), has no packaged name: a config
  passes its path as `star_template` (`scripts/kilo_hdc_drift.py` does for
  ups And).
  `scripts/generate_hdc_spectra.py` regenerates all nine, each from its own
  upstream: the albedos from the PSG web API driven by the frozen configs in
  `scripts/psg_config/*.cfg` (which pin the entire `GENERATOR` block, because
  PSG fills in anything omitted from its live defaults), the photospheres from
  the PHOENIX HiRes FITS archive, transmission and radiance from the SkyCalc
  REST service via `skycalc_cli`. `characterization.hdc_ccf` declares the ones
  it reads as `ExternalDependency` entries, so their bytes enter the run hash.
  Caveats that belong in the header and do: `earth_albedo` is a clear-column
  Lambert disk with no clouds, not a representative Earth; `venus_albedo` is
  reflected-only, its 1.7 um thermal emission measured and divided out;
  Armazones is SkyCalc's native 3060 m site model and Maunakea is a proxy.
  Five more files cover the O2 A band, 0.74-0.79 um, at native line content
  (`line_content: native`) on an R = 6e5 grid, 1.2 MB each:
  `telluric_armazones_o2` (SkyCalc at its maximum wres = 1e6, no LSF,
  airmass 1.41 for an 8 h Proxima track), `earth_albedo_o2` (PSG at
  R = 5e5 from `psg_config/earth_quadrature_o2.cfg`, the Earth config with
  only the resolution changed), and PHOENIX `stellar_f5v_o2`,
  `stellar_m2v_o2`, `stellar_m55v_o2` (3000 K, log g 5.0, for Proxima).
  A sixth, `earth_albedo_o2_no_o2` (1.18 MB), comes from
  `psg_config/earth_quadrature_o2_no_o2.cfg`, the O2 config with only the O2
  abundance scaler set to 0 (the generator enforces both single-line
  differences). It is the reference for `species_detection_snr`; removing O2
  also removes its Rayleigh scattering and collision-induced absorption,
  about a 1% smooth continuum change.
  Packaged names `armazones_o2`, `earth_o2`, `earth_o2_no_o2`, `f5v_o2`,
  `m2v_o2`, `m55v_o2`; `generate_hdc_spectra.py o2` writes them and leaves
  the nine alone. `characterization.hdc_ccf` can now read the sky radiance
  files (`sky_template`) to spread the sky by spectral shape.
  `scripts/nayra_o2_hdc_study.py` maps the O2 significance over velocity,
  resolving power, and barycentric epoch on them.

Tests: `tests/catalogs/test_exoplanets.py` with
`tests/catalogs/fixtures/sample_catalog.csv`.

## Examples

Reference/instrument configs in the root of `examples/`:

- `examples/kilo_keck.toml` — KILO Keck-only paper-baseline pipeline with
  `[output].paper = true`.
- `examples/kilo_keck_6.toml` — default KILO Keck config: reduced
  6-subaperture-per-pupil quadrature mesh extending `kilo_keck.toml`; source
  of the phasing-paper bundle. Its chip optimizer uses
  `kernel_basis = "disk_coherence"` (the other objective weights are the
  Taylor values divided by 4), and the chip and both characterization stages
  run restarts with `n_workers = 5`.
- `examples/kilo_keck_6_upgraded.toml` — upgraded KILO design extending
  `kilo_keck_6.toml` (inherits `disk_coherence`): 1 dB delay line loss on
  both telescopes (four pass vacuum rail), the whole J window (1.16 to
  1.34 um, 24 bins), 10% photometric tap, minimal-branch start, 4-channel AWG tracker,
  SNSPD tracker QE, Kalman-Bucy projected fiber tracking with the chip-Fisher
  CRLB, single-Stokes PDI, and the corrected catalog. The optimizer's
  observability terms and the chip-Fisher CRLB see the resolved star
  (`observability_source`, `fiber_crlb_source = "disk"`). Every
  characterization number is behind the 0.7 AWG (`broadband_through_awg` on
  both characterization stages). Both characterization stages use the
  detection optimizer's tracker term, track on the retuned mesh
  (`tracking_mesh = "characterization"`), and hold the spectrograph output
  with a 12 setpoint loop (`spectro_setpoint_trim`). Subapertures stay circular. Sector slicing
  is documented in the header but off. Fiber metrology is commented out.
- `examples/kilo_keck_6_honest.toml` — kilo_keck_6 with three conservative
  conventions: chromatic coupling rolloff, segment-gap fill fraction, and
  WFS delivered-flux fraction.
- `examples/nayra_eelt.toml` — single-pupil E-ELT NAYRA at Cerro Armazones,
  N=18 sub-apertures, dual pol, J sub-band (1.20-1.32 um), F star J sweep
  zipped with the AO loop rate. Free-space front end with no fiber:
  dichroic tree, HWP, PBS, grating couplers (projected efficiencies),
  200-across pyramid WFS on 0.55-0.74 and 0.79-1.15 um with predictive
  control (servo-lag variance / 3), tracker and
  amplitude servo pooling O2/J/H through `simultaneous_science_band_specs`.
- `examples/nayra_eelt_o2.toml`, `nayra_eelt_h.toml` — the O2 A band
  (0.745-0.780 um, I zero point) and H sub-band (1.55-1.71 um) runs,
  extending the J config with band-specific overrides only. The O2 spectro
  port feeds an R = 30000 spectrograph over 0.7590-0.7716 um
  (`awg_window_um`, 988 pixels per arm, on-chip AWG throughput 0.7 assumed)
  with `characterization.hdc_ccf`
  on the native `*_o2` templates.
- `examples/nayra_eelt_proxima.toml`, `nayra_eelt_o2_proxima.toml`,
  `nayra_eelt_h_proxima.toml` — one cell each: Proxima Centauri b
  (M5.5Ve, 1.3020 pc, catalog magnitudes; planet 37.3 mas at 8.9e-8),
  observed at the 8 h track's mean altitude (airmass 1.39), star at its
  systemic -22.204 km/s against the tellurics. The J and H ones run
  `characterization.hdc_ccf` on an R = 30000 AWG spectro port. The O2 one
  inherits the O2 config's R = 30000 port over 0.7590-0.7716 um,
  cross-correlates on the native `*_o2` templates with
  `species_detection_snr` against `earth_o2_no_o2`, and characterizes with
  the modes pointed at the planet (`pointing = "planet"`) and the chromatic
  piston on.
- `examples/hwo_space.toml` — HWO-class space nuller, no atmosphere/AO
  stages.

Regression and smoke-test configs under `examples/test/`:

- `vertical_slice.toml` — fast architecture smoke test with a J-mag sweep.
- `kilo_maunakea.toml` — compact four-telescope Maunakea demonstrator.
- `nayra_eelt_baseline.toml` — NAYRA regression reference: a five-cell J
  sweep (3 to 12), with its kernel order and N = 18 sub-aperture settings
  pinned by single-value sweep axes.
- `nayra_eelt_fiber.toml` — the retired PM fiber NAYRA front end (J grid
  1.25/0.16 um, J/H/K tracker letters); the `nayra_eelt_det_*`,
  `nayra_eelt_kernel3_ab`, and `nayra_eelt_tracker_floor_probe` tuning
  configs extend it.
- `nayra_eelt{,_o2,_h}_grating_today.toml` — the band configs at J = 5
  with today's measured grating couplers.
- `nayra_eelt{,_o2}_ao_cases.toml` — J = 5, zip over 128 across at 3 kHz,
  200 at 4 kHz, and 280 at 4 kHz.
- `nayra_eelt_o2_proxima_star_centered.toml` — the Proxima O2 config with
  star-centered characterization, for comparison with the planet-centered
  baseline.
- `nayra_eelt_o2_proxima_r120k.toml` — the Proxima O2 config at the
  previous R = 120000 spectrograph (throughput 0.5, 3952 pixels per arm,
  filter 120 elements = 0.77 nm), kept as a comparison to the R = 30000
  baseline.
- `nayra_eelt_o2_proxima_iris.toml` — star-centered with a 3.228 m iris
  (`2.405 lambda / (pi theta)` for Proxima b). `nayra_eelt_iris_owa.toml` —
  the J config at J = 5 with the iris at 100, 70, and 50%.
- `detection_space_example.toml` — minimal detection-space output exercise.
- `mkid_native_spectro.toml` — MKID-native spectroscopy smoke config. This
  and the three HDC configs below are one 10 m telescope with four pupil
  modes (`telescope.pupil_modes`), no delay lines.
- `hdc_ccf_smoke.toml` — HDC cross-correlation smoke config: four modes, M2V
  host, AWG spectro port at R = 5000, `characterization.hdc_ccf` + `hdc_ccf`
  plot. Runs in seconds. Photon limited, so the CCF loses to the broadband
  band SNR — correctly, there being no systematic to reject.
- `hdc_ccf_systematics.toml` — the same chain with a quasi-static leak
  instability (`residual_speckle_stability_factor = 9e-3`,
  `with_fringe_tracking = false`), the regime where characterization-mode HDC
  wins. Companion to `hdc_ccf_smoke.toml`; the config header carries the
  budget and the caveats on the asserted correlation time.
- `hdc_detection_smoke.toml` — detection-mode HDC: the same systematics knobs
  (eps = 1e-3) on `performance.standard`, `performance.hdc` over seven
  separation anchors, and the `detection_space` overlay. `ccf_contrast_gain`
  is 1.835 with the knobs (2026-12-03). The header's 5.007 with and 0.163
  without predate commits 7cf833c and a3cd1bd.
- `kilo_keck_6_upgraded_hdc_targets.toml` — base config for
  `scripts/kilo_hdc_drift.py` (the KILO paper's known-planets table):
  kilo_keck_6_upgraded without the J sweep or the characterization curve, AWG
  spectro port at R = 1e4, `characterization.hdc_ccf` over 4 h, catalog at
  quadrature. The script writes one child config per target with the host's
  J, distance, spectral type, and catalog angular diameter, the survey's chip
  objective weights for that diameter, and the planet at a/d and quadrature
  contrast, then compares broadband and cross correlation SNR under leakage
  drift and records the detection and PDI payloads.
- `kilo_keck_6_hdc_targets.toml` — the November base config on kilo_keck_6
  (four targets, orbit-averaged contrast); the current script no longer reads
  it.
- `kilo_vs_hwo_study.toml` — cross-config comparison study.
- `kilo_keck_quadrature_mesh.toml` — KILO Keck with a 48-mode
  duplicated-input Clements mesh and cophasing diagnostics.

Example tests live under `tests/examples/` and exercise config loading,
structural invariants, and runnable end-to-end slices.

## Adding a Stage

1. Create a module under the appropriate `nullsim/stages/<family>/` directory.
2. Subclass `BaseStage`.
3. Add class variables:
   - `type_name = "<family>.<name>"`
   - `family = "<family>"`
   - `consumes = frozenset({...})`
   - `produces = frozenset({...})`
4. Add an inner `Params(BaseModel)` if the stage has parameters.
5. Implement `apply(self, state: SimulationState) -> SimulationState`.
6. Return diagnostics from `diagnostics()` if the stage has audit values.
7. Return `ExternalDependency` objects from `external_dependencies()` for data
   files or snapshots that affect results.
8. Decorate the class with `@register_stage`.
9. Add the module path to `_STAGE_MODULES` in `nullsim/stages/_autoload.py`.
10. Add focused tests under `tests/stages/<family>/` and, if relevant, an
    example-level smoke test.

Important contracts:

- Do not mutate existing state budgets in place; return replaced budgets.
- Preserve existing components when adding a component to a budget.
- Declare every required state read in `consumes`.
- Use `cache_key_extras` only for opportunistic reads that should affect cache
  identity but should not be enforced by dependency validation.

## Adding an Output

1. Add a function that accepts `(collection, output_dir, formats)`.
2. Decorate it with `@register_plot` or `@register_table`.
3. Import the module from `outputs/plots/__init__.py` or
   `outputs/tables/__init__.py` so registration runs.
4. Add the output name to an example config if it is user-facing.
5. Add a focused test under `tests/outputs/`.

## Test Map

```text
tests/config/              config loading, hashing, sweeps
tests/pipeline/            registry, runner validation, cache, RNG, state
tests/physics/             pure mathematical primitives
tests/stages/              stage behavior and stage integration
tests/outputs/             output writers and plot modules
tests/catalogs/            exoplanet catalog loader
tests/examples/            end-to-end config checks
```

Default test command:

```bash
uv run pytest -n auto
```

Target subsets by appending a path: `tests/pipeline`, `tests/stages`,
`tests/examples/test_vertical_slice.py`.

## Common Navigation Tasks

- To understand a config field: start in `config/schema.py`, then inspect the
  stage `Params` model that consumes it.
- To understand why a pipeline fails validation: inspect the failing stage's
  `consumes`, the earlier stages' `produces`, and `pipeline/runner.py`.
- To understand stale or surprising results: inspect `pipeline/cache.py`,
  `external_dependencies()`, and the run's `manifest.json`.
- To understand a plotted quantity: inspect the output module first, then trace
  the `state.results.components` or budget field it reads.
- To add a physics formula: put it in `physics/`, test it in `tests/physics/`,
  then wrap it with a stage only after the primitive is pinned.
- To debug an end-to-end config: start with the relevant `examples/*.toml`, then
  inspect the corresponding structure or smoke test under `tests/examples/`.
