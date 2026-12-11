"""Characterization-mode detection-space curve.

Anchors ``optimize_characterization`` at N log-spaced separations and
emits a per-anchor 5σ contrast — the green curve in KILO paperv3's
``detection_space.pdf``. KILO equivalent:
``kilo/studies/natural_design.py:_char_mode_anchor_worker`` and
the per-J-mag char overlay loop around lines 2020-2240.

The stage consumes the realized null floor from
``sensitivity.detection_curve``, the detected stellar rate from the
detector + photometry stack, and produces a
``characterization.detection_curve`` component that the
``detection_space`` plot overlays.

Each anchor is one full SLSQP run; with the torch autograd-Jacobian
backend each takes ~30 s at M=24. 12 anchors give a smooth curve in
log-contrast vs log-separation. Disable by removing the stage from
the pipeline, or by sweeping J-mag cells you don't care about and
filtering at plot time.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Literal

import numpy as np
from pydantic import ConfigDict, model_validator
from pydantic import Field as PydanticField

from nullsim.physics.characterization import (
    disk_sample_stellar_stack,
    optimize_characterization,
    spectro_disk_leak_from_stack,
)
from nullsim.physics.planet_throughput import planet_input_field
from nullsim.pipeline import BaseStage, SimulationState, register_stage
from nullsim.stages._utils import (
    mode_acceptance_from_state,
    sector_bisector_angles_from_state,
    sector_coupling_design_wavelength_m,
    torch_compile_env_enabled,
    unique_component_name,
)
from nullsim.stages.characterization.tracking import (
    MESH_TRACKING_CONSUMES,
    SPECTRO_TRIM_KEY,
    MeshTrackingParams,
    mesh_tracking,
)
from nullsim.stages.characterization.spectro import (
    _RAD_PER_MAS,
    _arm_combined_with_index,
    _arms_share_chip,
    _lockin_throughput,
    _mesh_tracking_payload,
    _require_retuned_mc,
    _spectro_trim,
    _band_evaluated_spectro_metrics,
    _broadband_optical_throughput,
    _characterization_wavelength_grid,
    _detected_stellar_rate_by_wavelength_hz,
    _candidate_valid,
    _disk_leak_diameter_grid_mas,
    _disk_leak_per_wl_vs_diameter,
    _design_static_vs_diameter,
    _null_feasibility_tolerance,
    _optimizer_disk_surfaces,
    _optimizer_grid,
    _find_sensitivity_component,
    _mc_piston_opd_covariance_m2,
    _optional_float,
    _optional_index_array,
    _payload_array,
    _port_indices,
    _realized_spectro_floor_detail_for_stack,
    _representative_rate_weights,
    _require_positions,
    _resolve_band_bandwidth_m,
    _resolve_subaperture_shape,
    _resolve_wavelengths_m,
    _resolved_disk_weighting,
    _result_u_stack_or_build,
    _retuned_servo_bw_split,
    _spectro_null_instability,
    _spectro_sky_rate_hz,
    _static_arm_factors,
    _check_tracker_params,
    _initial_params,
    _tracker_active,
    _tracker_field,
    _tracker_source,
    _tracker_validity_depends_on_diameter,
    _uses_tracker_source,
    _wavelength_indices,
    _weighted_combine,
    _with_static_factor,
)

from nullsim.stages.chip_optimization import (
    PhysicalMZIChromaticityParams,
    _physical_mzi_chromaticity,
    _tracker_piston_basis_from_state,
)
from nullsim.stages.performance.standard import (
    DEFAULT_LEAKAGE_DRIFT_CORRELATION_TIME_S,
    _combined_systematic_eps,
    _compute_snr,
    _contrast_curve,
    _find_detector_component,
)

__all__ = ["CharacterizationDetectionCurve"]


@register_stage
class CharacterizationDetectionCurve(BaseStage):
    """Anchor-swept 5σ contrast curve in characterization mode."""

    type_name = "characterization.detection_curve"
    family = "characterization"
    consumes = frozenset({"results", "geometry", "scene", "throughput", "field"})
    produces = frozenset({"results"})

    def required_consumes(self) -> frozenset[str]:
        if self.params_model.tracking_mesh == "characterization":
            return self.consumes | MESH_TRACKING_CONSUMES
        return self.consumes

    class Params(PhysicalMZIChromaticityParams, MeshTrackingParams):
        """Validated parameters for the char-mode detection curve sweep.

        The inherited chip-chromaticity fields must match the detection
        chip stages: this stage retunes the same physical mesh.
        """

        model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

        n_modes: int = PydanticField(gt=0)
        n_bright_ports: int = PydanticField(ge=0)
        n_dark_ports: int = PydanticField(ge=0)
        n_spectro_ports: int = PydanticField(default=1, ge=1)
        wl_design_um: float | None = PydanticField(default=None, gt=0.0)
        null_floor: float = PydanticField(default=3.0e-5, gt=0.0)
        # Match detection mode (performance.standard): combine the speckle
        # stability systematic floor in quadrature with null_instability,
        # instead of using null_instability alone.
        residual_speckle_stability_factor: float = PydanticField(
            default=0.0, ge=0.0, le=1.0
        )
        # Photon-resolved null self-calibration gain applied only to the
        # instability/systematic term. Mean-leakage photon noise is untouched.
        nsc_systematic_reduction: float = PydanticField(default=1.0, ge=1.0)
        # Slow leak drift, as in performance.standard; NSC does not reduce it.
        leakage_drift_fraction: float = PydanticField(default=0.0, ge=0.0, le=1.0)
        leakage_drift_correlation_time_s: float = PydanticField(
            default=DEFAULT_LEAKAGE_DRIFT_CORRELATION_TIME_S, gt=0.0
        )
        n_anchors: int = PydanticField(default=12, ge=1)
        separation_min_mas: float | None = PydanticField(default=None, gt=0.0)
        separation_max_mas: float | None = PydanticField(default=None, gt=0.0)
        position_angle_deg: float = 0.0
        n_restarts: int = PydanticField(default=3, ge=0)
        max_iter: int = PydanticField(default=5000, ge=1)
        n_workers: int = PydanticField(default=1, ge=1)
        seed: int = 42
        dac_bits: int | None = PydanticField(default=None, gt=0)
        backend: str = "auto"
        compile_objective: bool = False
        throughput_weight: float = PydanticField(default=1.0, ge=0.0)
        bright_weight: float = PydanticField(default=1.0, ge=0.0)
        snr_proxy_weight: float = PydanticField(default=0.0, ge=0.0)
        tracker_observability_weight: float = PydanticField(default=0.0, ge=0.0)
        tracker_observability_min_singular_per_nm: float = PydanticField(
            default=1.0e-3,
            gt=0.0,
        )
        tracker_observability_crlb_weight: float = PydanticField(
            default=0.0,
            ge=0.0,
        )
        tracker_observability_crlb_target_nm: float = PydanticField(
            default=100.0,
            gt=0.0,
        )
        tracker_observability_crlb_constraint_nm: float | None = PydanticField(
            default=None,
            gt=0.0,
        )
        tracker_observability_eps: float = PydanticField(default=1.0e-12, gt=0.0)
        # As on characterization.spectro: any non-default value evaluates the
        # tracker terms as chip_optimization.torch does (torch only), equal to
        # its published diagnostic on the deployed chip.
        observability_source: Literal["on_axis", "disk"] = "on_axis"
        tracker_observability_n_spectral_channels: int = PydanticField(default=1, ge=0)
        tracker_observability_grouped_channels: bool = False
        target_snr: float = PydanticField(default=5.0, gt=0.0)
        band: str = "J"
        band_bandwidth_um: float | None = PydanticField(default=None, gt=0.0)
        broadband_n_wavelengths: int = PydanticField(default=1, ge=1)
        use_upstream_chip_params_start: bool = True
        preserve_bright_rows: bool = False
        enforce_null_constraint: bool = True
        optimization_source: str = "auto"

        # Finite-disk null constraint. disk_weighting='physical' (the default
        # for disk_kernel_order <= 1) constrains the exact disk leak on the
        # disk_integral_n_radial x disk_integral_n_pa grid, the same one the
        # reported spectro_disk_leak uses; disk_n_rings and disk_n_azimuths
        # are then only an on/off switch (either = 0 keeps the on-axis row
        # only). Under 'equalized' (the 80e529a proxy) they set the sample grid.
        disk_n_rings: int = PydanticField(default=3, ge=0)
        disk_n_azimuths: int = PydanticField(default=4, ge=0)
        disk_kernel_order: int = PydanticField(default=0, ge=0, le=4)
        disk_weighting: Literal["equalized", "physical"] | None = None
        disk_integral_n_radial: int = PydanticField(default=21, ge=2)
        disk_integral_n_pa: int = PydanticField(default=16, ge=1)
        # Published disk leak vs stellar diameter, as in characterization.spectro.
        disk_leak_vs_diameter_n: int = PydanticField(default=24, ge=0)
        disk_leak_vs_diameter_min_mas: float = PydanticField(default=0.1, gt=0.0)
        disk_leak_vs_diameter_max_mas: float = PydanticField(default=50.0, gt=0.0)

        n_dark_count_hz: float = PydanticField(default=0.0, ge=0.0)
        n_sky_background_hz: float = PydanticField(default=0.0, ge=0.0)
        with_fringe_tracking: bool = True
        default_servo_bw_hz: float = PydanticField(default=2000.0, gt=0.0)
        # As in characterization.spectro: with broadband_through_awg every
        # optical term of each anchor's SNR and contrast carries
        # awg_throughput; dark counts do not. Set both as on that stage.
        # The curve has no AWG window settings, so its spectro_setpoint_trim
        # lock-in counts the whole band behind awg_throughput, with the
        # broadband readout's one dark rate per arm and port. It agrees with
        # characterization.spectro's for a full-band AWG (and the upgraded
        # KILO configuration), not for a windowed one.
        awg_throughput: float = PydanticField(default=1.0, ge=0.0, le=1.0)
        broadband_through_awg: bool = False

        # Skip cells whose J-mag is in this set (treat the stage as a
        # no-op for those cells). Lets the user run a J-mag sweep but
        # only compute the expensive char curve at the cells whose
        # overlay matters (KILO plots J=4 and J=8 only).
        skip_jmags: tuple[float, ...] = ()

        @model_validator(mode="after")
        def _resolve_compile_env(self) -> CharacterizationDetectionCurve.Params:
            # Fold NULLSIM_TORCH_COMPILE into the validated param so the
            # executed objective path enters the stage cache key
            # (review 2026-06-10 Issue 25).
            if not self.compile_objective and torch_compile_env_enabled():
                object.__setattr__(self, "compile_objective", True)
            return self

        @model_validator(mode="after")
        def _check(self) -> CharacterizationDetectionCurve.Params:
            if (
                self.n_bright_ports + self.n_dark_ports + self.n_spectro_ports
                != self.n_modes
            ):
                raise ValueError(
                    "characterization.detection_curve port split mismatch: "
                    f"{self.n_bright_ports} + {self.n_dark_ports} + "
                    f"{self.n_spectro_ports} != {self.n_modes}."
                )
            if (
                self.separation_min_mas is not None
                and self.separation_max_mas is not None
                and self.separation_max_mas <= self.separation_min_mas
                and self.n_anchors > 1
            ):
                raise ValueError(
                    "separation_max_mas must be strictly greater than "
                    "separation_min_mas."
                )
            if self.disk_weighting == "physical" and self.disk_kernel_order >= 2:
                raise ValueError(
                    "disk_weighting='physical' cannot be combined with "
                    "disk_kernel_order >= 2; use disk_weighting='equalized' "
                    "for Taylor derivative constraints."
                )
            if self.disk_leak_vs_diameter_min_mas > self.disk_leak_vs_diameter_max_mas:
                raise ValueError(
                    "disk_leak_vs_diameter_min_mas must be <= "
                    "disk_leak_vs_diameter_max_mas."
                )
            _check_tracker_params(self, "characterization.detection_curve")
            return self

    def apply(self, state: SimulationState) -> SimulationState:
        params = self.params_model

        # Cheap escape hatch for J-mag cells we don't care about. isclose
        # rather than exact equality so linspace/logspace-generated sweep
        # values still match a hand-typed skip list (review 2026-06-10).
        scene_jmag = state.scene.star_jmag
        if scene_jmag is not None and any(
            math.isclose(float(scene_jmag), float(skip), abs_tol=1.0e-9)
            for skip in params.skip_jmags
        ):
            return state

        sensitivity_name, sensitivity = _find_sensitivity_component(state)
        detector_name, detector = _find_detector_component(state)

        positions_m = _require_positions(state, params.n_modes)
        coupling_per_sub = _payload_array(
            sensitivity, "coupling_per_sub", params.n_modes, dtype=np.float64,
        )
        sub_areas_m2 = _payload_array(
            sensitivity, "sub_areas_m2", params.n_modes, dtype=np.float64,
        )
        sub_diameters_m = _payload_array(
            sensitivity, "sub_diameters_m", params.n_modes, dtype=np.float64,
        )
        subaperture_shape = _resolve_subaperture_shape(state, sensitivity)
        sector_bisector_angles_rad = sector_bisector_angles_from_state(
            state, params.n_modes,
        )
        base_amplitudes = np.sqrt(coupling_per_sub * sub_areas_m2)

        wavelengths_m = _resolve_wavelengths_m(state, sensitivity)
        wl_design_m = (
            float(params.wl_design_um) * 1.0e-6
            if params.wl_design_um is not None
            else float(wavelengths_m[len(wavelengths_m) // 2])
        )
        broadband_wavelengths_m = _characterization_wavelength_grid(
            wavelengths_m,
            params.broadband_n_wavelengths,
            center_wavelength_m=wl_design_m,
        )
        design_index = int(np.argmin(np.abs(wavelengths_m - wl_design_m)))
        # Only a multi-bin broadband grid is a subset of the deployed grid.
        broadband_indices = (
            _wavelength_indices(
                source_wavelengths_m=wavelengths_m,
                target_wavelengths_m=broadband_wavelengths_m,
            )
            if params.broadband_n_wavelengths > 1
            else np.array([design_index])
        )
        arms = _static_arm_factors(
            sensitivity, base_amplitudes, wavelengths_m.size, state=state,
        )

        sep_min, sep_max = self._resolve_sep_bounds(sensitivity, params)
        separations_mas = np.geomspace(sep_min, sep_max, params.n_anchors)
        position_angle_rad = math.radians(float(params.position_angle_deg))

        stellar_radius_rad = 0.0
        if state.scene.star_angular_diameter_mas is not None:
            stellar_radius_rad = (
                float(state.scene.star_angular_diameter_mas) * _RAD_PER_MAS / 2.0
            )
        disk_weighting = _resolved_disk_weighting(
            params.disk_weighting, params.disk_kernel_order
        )
        mode_group_indices = _optional_index_array(
            sensitivity.get("realized_null_mode_group_indices"),
            n_modes=params.n_modes,
        )
        sector_design_wavelength_m = sector_coupling_design_wavelength_m(state)
        # Star-centered: the iris, if any (pointing is a spectro-only setting).
        acceptance = mode_acceptance_from_state(state)

        def stellar_rows(wavelength_m: float, wl_index: int) -> np.ndarray:
            return _with_static_factor(
                disk_sample_stellar_stack(
                    positions_m=positions_m,
                    base_amplitudes=base_amplitudes,
                    wavelength_m=wavelength_m,
                    sub_diameters_m=sub_diameters_m,
                    stellar_radius_rad=stellar_radius_rad,
                    n_rings=params.disk_n_rings,
                    n_azimuths=params.disk_n_azimuths,
                    kernel_order=params.disk_kernel_order,
                    disk_weighting=disk_weighting,
                    n_radial=params.disk_integral_n_radial,
                    n_pa=params.disk_integral_n_pa,
                    subaperture_shape=subaperture_shape,
                    sector_bisector_angles_rad=sector_bisector_angles_rad,
                    sector_design_wavelength_m=sector_design_wavelength_m,
                    acceptance=acceptance,
                ),
                arms,
                wl_index,
            )

        stellar_stack = stellar_rows(wl_design_m, design_index)
        stellar_fields_per_wl = [
            stellar_rows(float(wavelength_m), int(wl_index))
            for wl_index, wavelength_m in zip(
                broadband_indices, broadband_wavelengths_m, strict=True,
            )
        ]
        selection_stellar_fields_per_wl = [
            stellar_rows(float(wavelength_m), wl_index)
            for wl_index, wavelength_m in enumerate(wavelengths_m)
        ]

        bright_idx, dark_idx, spectro_idx = _port_indices(params)
        tracker_basis = _tracker_piston_basis_from_state(state, params.n_modes)
        tracker_active = _tracker_active(params)
        tracker_source = (
            _tracker_source(
                state, params, wavelengths_m=wavelengths_m, stage=self.type_name
            )
            if _uses_tracker_source(params)
            else None
        )
        legacy_tracker = tracker_active and tracker_source is None
        initial_params = _initial_params(state, params)
        anchor_initial_params = initial_params

        detected_stellar_rate_by_wavelength_hz = (
            _detected_stellar_rate_by_wavelength_hz(
                state=state,
                detector_component=detector,
                wavelength_grid_um=tuple(float(w * 1.0e6) for w in wavelengths_m),
                band=params.band,
                band_bandwidth_um_override=params.band_bandwidth_um,
            )
        )
        detected_stellar_rate_hz = float(np.sum(detected_stellar_rate_by_wavelength_hz))
        optimization_stellar_weights = _representative_rate_weights(
            representative_wavelengths_m=broadband_wavelengths_m,
            full_wavelengths_m=wavelengths_m,
            full_rate_by_wavelength_hz=detected_stellar_rate_by_wavelength_hz,
        )
        aperture_weight = coupling_per_sub * sub_areas_m2
        aperture_weight_sum = float(np.sum(aperture_weight))
        if aperture_weight_sum <= 0.0:
            raise ValueError(
                "characterization.detection_curve aperture weights sum to zero."
            )

        fiber_phase_noise_rms_rad = float(
            _optional_float(sensitivity.get("fiber_phase_noise_rms_rad")) or 0.0
        )
        integration_time_s = float(detector["integration_time_s"])

        contrast_5sigma = np.empty(params.n_anchors, dtype=np.float64)
        throughput_per = np.empty(params.n_anchors, dtype=np.float64)
        on_axis_null_per = np.empty(params.n_anchors, dtype=np.float64)
        disk_leak_per = np.empty(params.n_anchors, dtype=np.float64)
        static_leak_per = np.empty(params.n_anchors, dtype=np.float64)
        realized_spectro_floor_per = np.empty(params.n_anchors, dtype=np.float64)
        leak_fraction_per = np.empty(params.n_anchors, dtype=np.float64)
        leakage_rate_per = np.empty(params.n_anchors, dtype=np.float64)
        snr_per = np.empty(params.n_anchors, dtype=np.float64)
        null_instability_per = np.empty(params.n_anchors, dtype=np.float64)
        sky_rate_per = np.empty(params.n_anchors, dtype=np.float64)
        sky_rate_per_arm = np.empty(params.n_anchors, dtype=np.float64)
        eps_systematic_per = np.empty(params.n_anchors, dtype=np.float64)
        servo_bw_hz_per = np.empty(params.n_anchors, dtype=np.float64)
        fast_bw_hz_per = np.empty(params.n_anchors, dtype=np.float64)
        static_var_frac_per = np.empty(params.n_anchors, dtype=np.float64)
        optimization_success_per = np.empty(params.n_anchors, dtype=bool)
        constraint_margin_per = np.empty(params.n_anchors, dtype=np.float64)
        full_band_constraint_margin_per = np.empty(params.n_anchors, dtype=np.float64)
        tracker_crlb_rms_nm_per = np.full(
            params.n_anchors,
            np.nan,
            dtype=np.float64,
        )
        tracker_min_singular_per = np.full(params.n_anchors, np.nan, dtype=np.float64)
        on_axis_null_per_wavelength = np.empty(
            (params.n_anchors, wavelengths_m.size),
            dtype=np.float64,
        )
        static_leak_per_wavelength = np.empty_like(on_axis_null_per_wavelength)
        planet_throughput_per_wavelength = np.empty_like(on_axis_null_per_wavelength)
        planet_to_star_ratio_per_wavelength = np.empty_like(on_axis_null_per_wavelength)

        # Per anchor: (per-arm transport-state stacks, arm combine weights),
        # replayed at other stellar diameters after the loop.
        anchor_disk_chips: list[tuple[list[list[np.ndarray]], Any]] = []
        anchor_opt_grids: list[Any] = []
        anchor_opt_stacks: list[list[list[np.ndarray]]] = []
        anchor_opt_arms: list[Any] = []
        candidate_valid_per: list[bool | None] = []
        anchor_tracking: list[dict[str, Any]] = []
        anchor_leak_without_trim = np.empty(params.n_anchors, dtype=np.float64)

        for index, sep_mas in enumerate(separations_mas):
            separation_rad = float(sep_mas) * _RAD_PER_MAS

            def planet_row(
                wavelength_m: float, wl_index: int, separation_rad: float = separation_rad,
            ) -> np.ndarray:
                return _with_static_factor(
                    planet_input_field(
                        positions_m=positions_m,
                        coupling_per_sub=coupling_per_sub,
                        sub_areas_m2=sub_areas_m2,
                        sub_diameters_m=sub_diameters_m,
                        wavelength_m=wavelength_m,
                        separation_rad=separation_rad,
                        position_angle_rad=position_angle_rad,
                        subaperture_shape=subaperture_shape,
                        sector_bisector_angles_rad=sector_bisector_angles_rad,
                        sector_design_wavelength_m=sector_design_wavelength_m,
                        acceptance=acceptance,
                    ),
                    arms,
                    wl_index,
                )

            planet_field = planet_row(wl_design_m, design_index)
            planet_fields_per_wl = [
                planet_row(float(wavelength_m), int(wl_index))
                for wl_index, wavelength_m in zip(
                    broadband_indices, broadband_wavelengths_m, strict=True,
                )
            ]
            planet_weight_per_wl = np.asarray(
                [
                    float(np.sum(np.abs(field) ** 2)) / aperture_weight_sum
                    for field in planet_fields_per_wl
                ],
                dtype=np.float64,
            )
            optimization_planet_weights = (
                optimization_stellar_weights * planet_weight_per_wl
            )
            selection_planet_fields_per_wl = [
                planet_row(float(wavelength_m), wl_index)
                for wl_index, wavelength_m in enumerate(wavelengths_m)
            ]
            selection_planet_weight_per_wl = np.asarray(
                [
                    float(np.sum(np.abs(field) ** 2)) / aperture_weight_sum
                    for field in selection_planet_fields_per_wl
                ],
                dtype=np.float64,
            )
            selection_kwargs: dict[str, Any] = {
                "selection_wavelengths_m": wavelengths_m,
                "selection_stellar_fields_per_wl": selection_stellar_fields_per_wl,
                "selection_planet_fields_per_wl": selection_planet_fields_per_wl,
                "selection_stellar_weights_per_wl": (
                    detected_stellar_rate_by_wavelength_hz
                ),
                "selection_planet_weights_per_wl": (
                    detected_stellar_rate_by_wavelength_hz
                    * selection_planet_weight_per_wl
                ),
            }
            broadband_kwargs: dict[str, Any] = {}
            if params.broadband_n_wavelengths > 1:
                broadband_kwargs = {
                    "wavelengths_m": broadband_wavelengths_m,
                    "stellar_fields_per_wl": stellar_fields_per_wl,
                    "planet_fields_per_wl": planet_fields_per_wl,
                    "stellar_weights_per_wl": optimization_stellar_weights,
                    "planet_weights_per_wl": optimization_planet_weights,
                }
            result = optimize_characterization(
                stellar_field=stellar_stack,
                planet_field=planet_field,
                n_modes=params.n_modes,
                dark_port_indices=dark_idx,
                spectro_port_indices=spectro_idx,
                bright_port_indices=bright_idx,
                null_floor=params.null_floor,
                n_restarts=params.n_restarts,
                seed=int(params.seed + 1009 * index),
                max_iter=params.max_iter,
                n_workers=params.n_workers,
                throughput_weight=params.throughput_weight,
                bright_weight=params.bright_weight,
                snr_proxy_weight=params.snr_proxy_weight,
                initial_params=anchor_initial_params,
                wl_design_m=wl_design_m,
                dac_bits=params.dac_bits,
                backend=params.backend,
                compile_objective=params.compile_objective,
                tracker_piston_basis=(
                    tracker_basis.chip_basis if tracker_active else None
                ),
                tracker_field=(
                    _tracker_field(base_amplitudes, arms, design_index)
                    if legacy_tracker
                    else None
                ),
                tracker_wavelength_m=wl_design_m if legacy_tracker else None,
                tracker_source=tracker_source,
                tracker_observability_weight=params.tracker_observability_weight,
                tracker_observability_min_singular_per_nm=(
                    params.tracker_observability_min_singular_per_nm
                ),
                tracker_observability_crlb_weight=(
                    params.tracker_observability_crlb_weight
                ),
                tracker_observability_crlb_target_nm=(
                    params.tracker_observability_crlb_target_nm
                ),
                tracker_observability_crlb_constraint_nm=(
                    params.tracker_observability_crlb_constraint_nm
                ),
                tracker_observability_eps=params.tracker_observability_eps,
                preserve_bright_rows=params.preserve_bright_rows,
                enforce_null_constraint=params.enforce_null_constraint,
                deployment_wavelengths_m=wavelengths_m,
                chromaticity=_physical_mzi_chromaticity(params),
                stellar_reference_power=(
                    float(np.sum(base_amplitudes ** 2))
                    if disk_weighting == "physical"
                    else None
                ),
                **selection_kwargs,
                **broadband_kwargs,
            )
            u_stack = _result_u_stack_or_build(
                result=result,
                n_modes=params.n_modes,
                wavelengths_m=wavelengths_m,
                wl_design_m=wl_design_m,
                chromaticity=_physical_mzi_chromaticity(params),
            )
            # Each anchor tracks on its own retuned mesh.
            tracking = (
                mesh_tracking(
                    state,
                    sensitivity,
                    u_stack,
                    port_counts=(params.n_bright_ports, params.n_dark_ports, params.n_spectro_ports),
                    arms_share_chip=_arms_share_chip(
                        sensitivity, 1 if arms is None else len(arms.weights)
                    ),
                    context=self.context,
                    stage_name=self.type_name,
                )
                if params.tracking_mesh == "characterization"
                else None
            )
            anchor_sensitivity = sensitivity if tracking is None else tracking.sensitivity
            from nullsim.stages.characterization.spectro import _chromatic_arm_rate_split

            arm_share_wl_curve, arm_comb_weights_curve, arm_cond_rate_wl_curve = (
                _chromatic_arm_rate_split(
                    state, arms, detected_stellar_rate_by_wavelength_hz,
                )
            )
            arm_disk_stacks: dict[int, list[np.ndarray]] = {}
            arm_static_leak: dict[int, float] = {}

            def evaluate(
                u_eval: np.ndarray,
                arm_index: int = 0,
                separation_rad: float = separation_rad,
                arm_disk_stacks: dict[int, list[np.ndarray]] = arm_disk_stacks,
                arm_static_leak: dict[int, float] = arm_static_leak,
            ) -> dict[str, Any]:
                """Leak metrics of one chip arm, its static and transport
                factors folded into per-azimuth stacks."""

                piston_cov_arm = _mc_piston_opd_covariance_m2(
                    anchor_sensitivity, params.n_modes, arm_index=arm_index,
                    n_arms=len(arms.weights) if arms is not None else 1,
                )
                if arms is not None and arms.arm_az_factors is not None:
                    az_factors = arms.arm_az_factors[arm_index]
                    u_az_list = [
                        u_stack * az_factors[az_idx].T[np.newaxis]
                        for az_idx in range(az_factors.shape[0])
                    ]
                    mc_u_stack = u_stack
                    mc_stellar_factors = az_factors
                else:
                    u_az_list = [u_eval]
                    mc_u_stack = u_eval
                    mc_stellar_factors = None
                arm_disk_stacks[arm_index] = u_az_list

                az_results: list[dict[str, Any]] = []
                for u_az in u_az_list:
                    _band_disk_leak, az_disk_leak_per_wl = spectro_disk_leak_from_stack(
                        u_stack=u_az,
                        positions_m=positions_m,
                        base_amplitudes=base_amplitudes,
                        spectro_port_indices=spectro_idx,
                        wavelengths_m=wavelengths_m,
                        sub_diameters_m=sub_diameters_m,
                        stellar_radius_mas=(
                            float(state.scene.star_angular_diameter_mas or 0.0) / 2.0
                        ),
                        n_radial=params.disk_integral_n_radial,
                        n_pa=params.disk_integral_n_pa,
                        subaperture_shape=subaperture_shape,
                        sector_bisector_angles_rad=sector_bisector_angles_rad,
                        sector_design_wavelength_m=sector_design_wavelength_m,
                        acceptance=acceptance,
                    )
                    az_results.append({
                        "band_disk_leak_per_wl": az_disk_leak_per_wl,
                        "band_metrics": _band_evaluated_spectro_metrics(
                            u_stack=u_az,
                            wavelengths_m=wavelengths_m,
                            detected_stellar_rate_by_wavelength_hz=(
                                arm_cond_rate_wl_curve[arm_index]
                            ),
                            positions_m=positions_m,
                            coupling_per_sub=coupling_per_sub,
                            sub_areas_m2=sub_areas_m2,
                            sub_diameters_m=sub_diameters_m,
                            base_amplitudes=base_amplitudes,
                            spectro_idx=spectro_idx,
                            separation_rad=separation_rad,
                            position_angle_rad=position_angle_rad,
                            planet_contrast=1.0,
                            disk_leak_per_wavelength=az_disk_leak_per_wl,
                            stellar_angular_diameter_mas=(
                                state.scene.star_angular_diameter_mas
                            ),
                            piston_opd_covariance_m2=piston_cov_arm,
                            fiber_phase_noise_rms_rad=fiber_phase_noise_rms_rad,
                            mode_group_indices=mode_group_indices,
                            subaperture_shape=subaperture_shape,
                            sector_bisector_angles_rad=sector_bisector_angles_rad,
                            sector_design_wavelength_m=sector_design_wavelength_m,
                            acceptance=acceptance,
                        ),
                    })
                if len(az_results) == 1:
                    combined_az = az_results[0]
                else:
                    az_weights = np.full(
                        len(az_results), 1.0 / len(az_results), dtype=np.float64,
                    )
                    combined_az = _weighted_combine(az_results, az_weights)

                combined_az["realized_floor_detail"] = (
                    _realized_spectro_floor_detail_for_stack(
                        sensitivity=anchor_sensitivity,
                        u_stack=mc_u_stack,
                        base_amplitudes=base_amplitudes,
                        spectro_idx=spectro_idx,
                        wavelengths_m=wavelengths_m,
                        stellar_rate_weights=arm_cond_rate_wl_curve[arm_index],
                        n_dark_ports=params.n_dark_ports,
                        n_spectro_ports=params.n_spectro_ports,
                        arm_index=arm_index,
                        n_arms=len(arms.weights) if arms is not None else 1,
                        stellar_field_factors=mc_stellar_factors,
                    )
                )
                arm_static_leak[arm_index] = float(
                    combined_az["band_metrics"]["static_leak_fraction"]
                )
                return combined_az

            arms_curve_combine = (
                None
                if arms is None
                else replace(
                    arms,
                    weights=arm_comb_weights_curve,
                    weights_per_wl=arm_share_wl_curve,
                )
            )
            metrics = _arm_combined_with_index(evaluate, u_stack, arms_curve_combine)
            metrics_without_trim, trim = metrics, None
            _require_retuned_mc(params, metrics, self.type_name)
            if params.spectro_setpoint_trim:
                # As in characterization.spectro: solve the trim on this
                # anchor's leak, then evaluate again with it.
                trim = _spectro_trim(
                    state=state,
                    sensitivity=anchor_sensitivity,
                    metrics=metrics,
                    arm_static_leak=arm_static_leak,
                    detector=detector,
                    u_stack=u_stack,
                    spectro_idx=spectro_idx,
                    params=params,
                    # The curve has no AWG window settings: its lock-in
                    # counts the whole band behind awg_throughput, on the
                    # broadband readout's one dark rate per arm and port.
                    throughput=_lockin_throughput(params),
                    dark_rate_hz_per_arm_port=float(params.n_dark_count_hz),
                    stage_name=self.type_name,
                )
                anchor_sensitivity = {
                    **anchor_sensitivity, SPECTRO_TRIM_KEY: trim.leakage_per_arm,
                }
                metrics = _arm_combined_with_index(evaluate, u_stack, arms_curve_combine)
            anchor_disk_chips.append(
                (
                    [arm_disk_stacks[a] for a in sorted(arm_disk_stacks)],
                    arms_curve_combine,
                )
            )
            opt_grid = _optimizer_grid(
                result=result,
                u_stack=u_stack,
                wavelengths_m=wavelengths_m,
                broadband_wavelengths_m=broadband_wavelengths_m,
                broadband_n_wavelengths=params.broadband_n_wavelengths,
                wl_design_m=wl_design_m,
                design_index=design_index,
                chromaticity=_physical_mzi_chromaticity(params),
                optimization_stellar_weights=optimization_stellar_weights,
            )
            anchor_opt_grids.append(opt_grid)
            anchor_opt_stacks.append(
                [
                    opt_grid.stacks_for_arm(arms_curve_combine, a)
                    for a in sorted(arm_disk_stacks)
                ]
            )
            anchor_opt_arms.append(opt_grid.restrict_arms(arms_curve_combine))
            candidate_valid_per.append(_candidate_valid(result))
            band_disk_leak_per_wl = metrics["band_disk_leak_per_wl"]
            band_metrics = metrics["band_metrics"]
            realized_spectro_floor, realized_spectro_floor_model, leak_rms = (
                metrics["realized_floor"]
            )
            on_axis_null = float(band_metrics["on_axis_null_depth"])
            static_leak_fraction = float(band_metrics["static_leak_fraction"])
            band_constraint_margin = float(params.null_floor - static_leak_fraction)
            if detected_stellar_rate_hz > 0.0:
                rate_weights = (
                    detected_stellar_rate_by_wavelength_hz / detected_stellar_rate_hz
                )
                disk_leak = float(np.sum(rate_weights * band_disk_leak_per_wl))
            else:
                disk_leak = float(np.mean(band_disk_leak_per_wl))
            leak_fraction = static_leak_fraction + realized_spectro_floor
            anchor_leak_without_trim[index] = leak_fraction - (
                realized_spectro_floor - metrics_without_trim["realized_floor"][0]
            )
            anchor_tracking.append(
                _mesh_tracking_payload(
                    state=state,
                    params=params,
                    detection_sensitivity=sensitivity,
                    tracking=tracking,
                    trim=trim,
                    combine_weights=(
                        np.ones(1) if arms_curve_combine is None else arms_curve_combine.weights
                    ),
                )
            )
            # Sky through this anchor's retuned spectro rows (Issue 11).
            n_pol_arms, sky_rate_hz_per_spectro_arm, sky_rate_hz_per_spectro_port, (
                sky_rate_source
            ) = _spectro_sky_rate_hz(
                state,
                detector,
                params.n_sky_background_hz,
                u_stack=u_stack,
                spectro_idx=spectro_idx,
            )
            leakage_rate_hz = leak_fraction * detected_stellar_rate_hz
            # Epsilon is this anchor's retuned spectro-port leakage CV.
            null_instability, null_instability_source = _spectro_null_instability(
                sensitivity=anchor_sensitivity,
                leak_rms=leak_rms,
                leak_fraction=leak_fraction,
            )
            eps_systematic = _combined_systematic_eps(
                null_instability=null_instability
                / float(params.nsc_systematic_reduction),
                residual_speckle_stability_factor=float(
                    params.residual_speckle_stability_factor
                ),
            )
            anchor_bw_split = _retuned_servo_bw_split(
                state=state if tracking is None else tracking.state,
                sensitivity=anchor_sensitivity,
                params=params,
                u_stack=u_stack,
                arms=arms,
                base_amplitudes=base_amplitudes,
                spectro_idx=spectro_idx,
                wavelengths_m=wavelengths_m,
                detected_stellar_rate_by_wavelength_hz=(
                    detected_stellar_rate_by_wavelength_hz
                ),
                realized_floor_details=metrics["realized_floor_details"],
            )
            anchor_servo_bw_hz = float(anchor_bw_split.effective_bandwidth_hz)
            anchor_fast_bw_hz = float(anchor_bw_split.fast_bandwidth_hz)
            anchor_static_var_frac = float(anchor_bw_split.static_variance_fraction)
            if anchor_static_var_frac > 0.0 and eps_systematic > 0.0:
                eps_instab_a = float(null_instability) / float(
                    params.nsc_systematic_reduction
                )
                anchor_static_var_frac *= min(
                    1.0, (eps_instab_a / float(eps_systematic)) ** 2
                )
            planet_rate_per_unit_contrast_hz = float(
                band_metrics["planet_signal_rate_hz"]
            )
            planet_rate_hz = (
                planet_rate_per_unit_contrast_hz
                * float(state.scene.planet_contrast or 0.0)
            )
            optical = _broadband_optical_throughput(params)
            snr_payload = _compute_snr(
                planet_rate_hz=optical * planet_rate_hz,
                leakage_rate_hz=optical * leakage_rate_hz,
                dark_rate_hz_per_port=params.n_dark_count_hz * n_pol_arms,
                sky_rate_hz_per_port=optical * sky_rate_hz_per_spectro_port,
                n_dark_ports=params.n_spectro_ports,
                integration_time_s=integration_time_s,
                eps=eps_systematic,
                with_fringe_tracking=params.with_fringe_tracking,
                servo_bw_hz=anchor_servo_bw_hz,
                static_variance_fraction=anchor_static_var_frac,
                fast_servo_bw_hz=anchor_fast_bw_hz,
                drift_eps=float(params.leakage_drift_fraction),
                drift_correlation_time_s=float(
                    params.leakage_drift_correlation_time_s
                ),
            )
            effective_throughput = (
                planet_rate_per_unit_contrast_hz / detected_stellar_rate_hz
                if detected_stellar_rate_hz > 0.0
                else 0.0
            )

            # Characterization mode does not carry a bright/dark port
            # split — ``detected_stellar_rate_hz`` is the post-throughput
            # total. Passing it as ``bright_rate_hz`` is safe: that arg
            # only acts as a positivity guard in ``_contrast_curve``
            # (see its docstring). ``stellar_rate_hz`` is the contrast
            # denominator, where total post-throughput stellar is the
            # KILO convention.
            contrast = _contrast_curve(
                separations_mas=(float(sep_mas),),
                bright_rate_hz=detected_stellar_rate_hz,
                stellar_rate_hz=detected_stellar_rate_hz,
                leakage_rate_hz=optical * leakage_rate_hz,
                dark_rate_hz_per_port=params.n_dark_count_hz * n_pol_arms,
                sky_rate_hz_per_port=optical * sky_rate_hz_per_spectro_port,
                n_dark_ports=params.n_spectro_ports,
                integration_time_s=integration_time_s,
                eps=eps_systematic,
                with_fringe_tracking=params.with_fringe_tracking,
                servo_bw_hz=anchor_servo_bw_hz,
                static_variance_fraction=anchor_static_var_frac,
                fast_servo_bw_hz=anchor_fast_bw_hz,
                target_snr=params.target_snr,
                planet_throughput_per_sep=(optical * effective_throughput,),
                drift_eps=float(params.leakage_drift_fraction),
                drift_correlation_time_s=float(
                    params.leakage_drift_correlation_time_s
                ),
            )[0]

            contrast_5sigma[index] = float(contrast)
            throughput_per[index] = float(effective_throughput)
            on_axis_null_per[index] = float(on_axis_null)
            disk_leak_per[index] = float(disk_leak)
            static_leak_per[index] = float(static_leak_fraction)
            realized_spectro_floor_per[index] = float(realized_spectro_floor)
            leak_fraction_per[index] = float(leak_fraction)
            leakage_rate_per[index] = float(leakage_rate_hz)
            snr_per[index] = float(snr_payload["snr"])
            null_instability_per[index] = null_instability
            sky_rate_per[index] = sky_rate_hz_per_spectro_port
            sky_rate_per_arm[index] = sky_rate_hz_per_spectro_arm
            eps_systematic_per[index] = eps_systematic
            servo_bw_hz_per[index] = float(anchor_servo_bw_hz)
            fast_bw_hz_per[index] = float(anchor_fast_bw_hz)
            static_var_frac_per[index] = float(anchor_static_var_frac)
            optimization_success_per[index] = bool(result.optimization_success)
            constraint_margin_per[index] = float(result.constraint_margin)
            full_band_constraint_margin_per[index] = band_constraint_margin
            if result.tracker_crlb_rms_nm is not None:
                tracker_crlb_rms_nm_per[index] = float(result.tracker_crlb_rms_nm)
            if result.tracker_singular_values_per_nm_per_state is not None:
                # The weakest mode over every state, not over the headline
                # state (which the legacy term picks by largest CRLB).
                tracker_min_singular_per[index] = float(
                    np.min(result.tracker_singular_values_per_nm_per_state)
                )
            if result.optimization_success and np.all(np.isfinite(result.params)):
                anchor_initial_params = (np.asarray(result.params, dtype=np.float64),)
            on_axis_null_per_wavelength[index] = np.asarray(
                band_metrics["on_axis_null_per_wavelength"],
                dtype=np.float64,
            )
            static_leak_per_wavelength[index] = np.asarray(
                band_metrics["static_leak_fraction_per_wavelength"],
                dtype=np.float64,
            )
            planet_throughput_per_wavelength[index] = np.asarray(
                band_metrics["planet_throughput_per_wavelength"],
                dtype=np.float64,
            )
            planet_to_star_ratio_per_wavelength[index] = np.asarray(
                band_metrics["planet_to_star_ratio_per_wavelength"],
                dtype=np.float64,
            )

        band_bandwidth_m = _resolve_band_bandwidth_m(
            wavelengths_m, params.band_bandwidth_um,
        )
        disk_leak_diameters_mas = _disk_leak_diameter_grid_mas(
            state.scene.star_angular_diameter_mas, params,
        )
        anchor_disk_leak_per_wl_vs_diameter, disk_leak_quadrature = _disk_leak_per_wl_vs_diameter(
            chips=anchor_disk_chips,
            diameters_mas=disk_leak_diameters_mas,
            positions_m=positions_m,
            base_amplitudes=base_amplitudes,
            spectro_idx=spectro_idx,
            wavelengths_m=wavelengths_m,
            sub_diameters_m=sub_diameters_m,
            n_radial=params.disk_integral_n_radial,
            n_pa=params.disk_integral_n_pa,
            subaperture_shape=subaperture_shape,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
            acceptance=acceptance,
            scene_diameter_mas=state.scene.star_angular_diameter_mas,
        )
        (
            anchor_optimizer_disk_leak_vs_diameter,
            optimizer_quadrature,
            anchor_null_constraint_leak_vs_diameter,
        ) = _optimizer_disk_surfaces(
            opt_grids=anchor_opt_grids,
            arm_opt_stacks=anchor_opt_stacks,
            arms_combine=anchor_opt_arms,
            arms_rows=arms,
            full_leak=anchor_disk_leak_per_wl_vs_diameter,
            full_quadrature=disk_leak_quadrature,
            params=params,
            disk_weighting=disk_weighting,
            diameters_mas=disk_leak_diameters_mas,
            positions_m=positions_m,
            base_amplitudes=base_amplitudes,
            spectro_idx=spectro_idx,
            sub_diameters_m=sub_diameters_m,
            subaperture_shape=subaperture_shape,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
            acceptance=acceptance,
            scene_diameter_mas=state.scene.star_angular_diameter_mas,
        )
        opt_grid = anchor_opt_grids[0]

        component_name = unique_component_name(
            self.type_name,
            state.results.components,
            self.context.instance_id,
        )
        payload = {
            # Static spectro leak per wavelength vs stellar diameter, each
            # anchor on its own retuned chip (not retuned per diameter); see
            # characterization.spectro's spectro_disk_leak_per_wl_vs_diameter.
            # At the scene diameter each anchor's row is its
            # spectro_static_leak_fraction_per_anchor_wavelength row, and its
            # detected-rate weighted sum is spectro_static_leak_fraction_per_anchor.
            "disk_leak_diameters_mas": disk_leak_diameters_mas,
            "anchor_disk_leak_per_wl_vs_diameter": anchor_disk_leak_per_wl_vs_diameter,
            "disk_leak_vs_diameter_n_radial": disk_leak_quadrature[:, 0].copy(),
            "disk_leak_vs_diameter_n_pa": disk_leak_quadrature[:, 1].copy(),
            # Knots between 0 and the scene diameter; 0 means the grid holds
            # only those two measured endpoints, not a curve to interpolate.
            "disk_leak_vs_diameter_n_knots": int(params.disk_leak_vs_diameter_n),
            # Physical disk leak at the optimizer's own wavelengths per
            # anchor, (n_anchors, n_d, n_opt), row 0 the on-axis null, and its
            # quadrature; anchor_design_static_leak_vs_diameter reduces it as
            # characterization.spectro does (d > 0: mean over optimizer bins;
            # d == 0 exactly: the bin at optimizer_design_position).
            "optimizer_wavelengths_m": opt_grid.wavelengths_m.copy(),
            "optimizer_design_position": int(opt_grid.design_position),
            "anchor_optimizer_disk_leak_vs_diameter": anchor_optimizer_disk_leak_vs_diameter,
            "optimizer_disk_leak_n_radial": optimizer_quadrature[:, 0].copy(),
            "optimizer_disk_leak_n_pa": optimizer_quadrature[:, 1].copy(),
            "anchor_design_static_leak_vs_diameter": np.stack(
                [
                    _design_static_vs_diameter(
                        disk_leak_diameters_mas, anchor_leak, opt_grid.design_position,
                    )
                    for anchor_leak in anchor_optimizer_disk_leak_vs_diameter
                ]
            ),
            # What each anchor's null constraint measures for a star of each
            # diameter, (n_anchors, n_d, n_opt) (see characterization.spectro's
            # spectro_null_constraint_leak_vs_diameter). Null margin:
            # null_floor - optimizer_null_weights @ row, binding only when
            # enforce_null_constraint is true.
            "optimizer_null_weights": opt_grid.null_weights.copy(),
            "anchor_null_constraint_leak_vs_diameter": (
                anchor_null_constraint_leak_vs_diameter
            ),
            # Acceptable apart from the null-margin test; None when the
            # optimizer results do not report it. The null verdict is
            # margin >= -null_feasibility_tolerance.
            "spectro_candidate_valid_per_anchor": (
                None
                if any(v is None for v in candidate_valid_per)
                else np.asarray(candidate_valid_per, dtype=bool)
            ),
            "null_feasibility_tolerance": _null_feasibility_tolerance(params.null_floor),
            "separations_mas": separations_mas.astype(np.float64, copy=True),
            "contrast_5sigma": contrast_5sigma.astype(np.float64, copy=True),
            "spectro_throughput_per_anchor": throughput_per.astype(
                np.float64, copy=True,
            ),
            "spectro_on_axis_null_per_anchor": on_axis_null_per.astype(
                np.float64, copy=True,
            ),
            "spectro_disk_leak_per_anchor": disk_leak_per.astype(
                np.float64, copy=True,
            ),
            "spectro_static_leak_fraction_per_anchor": static_leak_per.astype(
                np.float64, copy=True,
            ),
            "realized_spectro_floor_per_anchor": realized_spectro_floor_per.astype(
                np.float64, copy=True,
            ),
            "spectro_leak_fraction_per_anchor": leak_fraction_per.astype(
                np.float64, copy=True,
            ),
            "spectro_on_axis_null_per_anchor_wavelength": (
                on_axis_null_per_wavelength.astype(np.float64, copy=True)
            ),
            "spectro_static_leak_fraction_per_anchor_wavelength": (
                static_leak_per_wavelength.astype(np.float64, copy=True)
            ),
            "spectro_planet_throughput_per_anchor_wavelength": (
                planet_throughput_per_wavelength.astype(np.float64, copy=True)
            ),
            "spectro_planet_to_star_ratio_per_anchor_wavelength": (
                planet_to_star_ratio_per_wavelength.astype(np.float64, copy=True)
            ),
            "leakage_rate_hz_per_anchor": leakage_rate_per.astype(
                np.float64, copy=True,
            ),
            "snr_per_anchor": snr_per.astype(np.float64, copy=True),
            "optimization_success_per_anchor": optimization_success_per.astype(
                bool, copy=True,
            ),
            "optimization_constraint_margin_per_anchor": (
                constraint_margin_per.astype(np.float64, copy=True)
            ),
            "full_band_constraint_margin_per_anchor": (
                full_band_constraint_margin_per.astype(np.float64, copy=True)
            ),
            "full_band_constraint_margin_model": (
                "full detector-grid static spectro leakage: "
                "null_floor - spectro_static_leak_fraction_per_anchor"
            ),
            "tracker_crlb_rms_nm_per_anchor": tracker_crlb_rms_nm_per.astype(
                np.float64,
                copy=True,
            ),
            "tracker_min_singular_per_nm_per_anchor": tracker_min_singular_per,
            "tracker_validity_depends_on_diameter": (
                _tracker_validity_depends_on_diameter(params)
            ),
            "observability_source": params.observability_source,
            "tracker_observability_n_spectral_channels": int(
                params.tracker_observability_n_spectral_channels
            ),
            "tracker_observability_grouped_channels": bool(
                params.tracker_observability_grouped_channels
            ),
            "tracker_observability_crlb_constraint_nm": (
                None
                if params.tracker_observability_crlb_constraint_nm is None
                else float(params.tracker_observability_crlb_constraint_nm)
            ),
            "realized_spectro_floor": float(np.nanmedian(realized_spectro_floor_per)),
            "realized_spectro_floor_model": realized_spectro_floor_model,
            "detected_stellar_rate_hz": float(detected_stellar_rate_hz),
            "detected_stellar_rate_by_wavelength_hz": (
                detected_stellar_rate_by_wavelength_hz.astype(np.float64, copy=True)
            ),
            "integration_time_s": integration_time_s,
            # Rates, throughputs, and leak fractions are pre-spectrograph;
            # snr_per_anchor and contrast_5sigma carry this on every optical term.
            "broadband_through_awg": bool(params.broadband_through_awg),
            "broadband_optical_throughput": _broadband_optical_throughput(params),
            "band_lambda_m": float(wl_design_m),
            "band_bandwidth_m": float(band_bandwidth_m),
            "wavelengths_m": tuple(float(w) for w in wavelengths_m),
            "broadband_wavelengths_m": tuple(
                float(w) for w in broadband_wavelengths_m
            ),
            "selection_wavelengths_m": tuple(float(w) for w in wavelengths_m),
            "candidate_selection_model": (
                "restart candidates ranked on the full detector wavelength grid "
                "using photon-rate-weighted characterization SNR proxy"
            ),
            # Anchor medians; the sky depends on each anchor's retuned rows.
            "sky_rate_hz_per_spectro_port": float(np.median(sky_rate_per)),
            "sky_rate_hz_per_spectro_port_per_anchor": sky_rate_per.astype(
                np.float64, copy=True,
            ),
            "sky_rate_hz_per_spectro_arm": float(np.median(sky_rate_per_arm)),
            "n_pol_arms": int(n_pol_arms),
            "sky_rate_source": sky_rate_source,
            "position_angle_deg": float(params.position_angle_deg),
            "target_snr": float(params.target_snr),
            "n_anchors": int(params.n_anchors),
            "n_workers": int(params.n_workers),
            "null_floor": float(params.null_floor),
            # Scalars are anchor medians, like realized_spectro_floor.
            "null_instability": float(np.nanmedian(null_instability_per)),
            "null_instability_per_anchor": null_instability_per.astype(
                np.float64, copy=True,
            ),
            "null_instability_source": null_instability_source,
            "eps_systematic": float(np.nanmedian(eps_systematic_per)),
            "eps_systematic_per_anchor": eps_systematic_per.astype(
                np.float64, copy=True,
            ),
            # 0 when with_fringe_tracking is false: the quasi-static branch.
            "servo_bw_hz": float(np.nanmedian(servo_bw_hz_per)),
            "servo_bw_hz_per_anchor": servo_bw_hz_per.astype(
                np.float64, copy=True,
            ),
            "systematic_fast_bandwidth_hz": float(np.nanmedian(fast_bw_hz_per)),
            "systematic_fast_bandwidth_hz_per_anchor": fast_bw_hz_per.astype(
                np.float64, copy=True,
            ),
            "systematic_static_variance_fraction": float(
                np.nanmedian(static_var_frac_per)
            ),
            "systematic_static_variance_fraction_per_anchor": (
                static_var_frac_per.astype(np.float64, copy=True)
            ),
            "with_fringe_tracking": bool(params.with_fringe_tracking),
            "nsc_systematic_reduction": float(params.nsc_systematic_reduction),
            "leakage_drift_fraction": float(params.leakage_drift_fraction),
            "leakage_drift_correlation_time_s": float(
                params.leakage_drift_correlation_time_s
            ),
            "throughput_weight": float(params.throughput_weight),
            "bright_weight": float(params.bright_weight),
            "snr_proxy_weight": float(params.snr_proxy_weight),
            "enforce_null_constraint": bool(params.enforce_null_constraint),
            "source_model": (
                "Anchors optimize on a representative wavelength grid and "
                "evaluate stellar leakage plus planet signal over the full "
                "detector wavelength grid using photon-rate weights."
            ),
            "upstream_sensitivity_component": sensitivity_name,
            "upstream_detector_component": detector_name,
            **_anchor_mesh_tracking_payload(anchor_tracking, anchor_leak_without_trim),
        }
        results = state.results.add_component(component_name, payload)
        return replace(state, results=results)

    def _resolve_sep_bounds(
        self,
        sensitivity: dict[str, Any],
        params: CharacterizationDetectionCurve.Params,
    ) -> tuple[float, float]:
        if params.separation_min_mas is not None and params.separation_max_mas is not None:
            return float(params.separation_min_mas), float(params.separation_max_mas)
        sens_seps = sensitivity.get("separations_mas")
        if sens_seps is not None and len(sens_seps) >= 2:
            seps_arr = np.asarray(sens_seps, dtype=np.float64)
            seps_arr = seps_arr[seps_arr > 0.0]
            if seps_arr.size >= 2:
                return (
                    float(params.separation_min_mas) if params.separation_min_mas
                    else float(seps_arr.min()),
                    float(params.separation_max_mas) if params.separation_max_mas
                    else float(seps_arr.max()),
                )
        raise ValueError(
            "characterization.detection_curve: cannot resolve separation "
            "bounds. Either set separation_min_mas + separation_max_mas, or "
            "ensure the upstream sensitivity.detection_curve component "
            "publishes a separations_mas grid."
        )


def _anchor_mesh_tracking_payload(
    per_anchor: list[dict[str, Any]], leak_without_trim: np.ndarray
) -> dict[str, Any]:
    """spectro's tracking and trim keys, per anchor: settings once, values as
    anchor arrays (the characterization-mesh tracker as a dict of them).
    Missing numbers are NaN, never object arrays, which hash by address."""

    first = per_anchor[0]
    mesh = [a["tracker_characterization_mesh"] for a in per_anchor]

    def column(values: list[Any]) -> Any:
        if all(isinstance(v, str) for v in values):
            return tuple(values)
        if all(isinstance(v, (bool, np.bool_)) for v in values):
            return np.array(values, dtype=bool)
        return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)

    clipped = [a["tracker_rate_clipped"] for a in per_anchor]
    return {
        "tracking_mesh": first["tracking_mesh"],
        "tracker_detection_mesh": first["tracker_detection_mesh"],
        "anchor_tracker_characterization_mesh": (
            None if mesh[0] is None else {key: column([m[key] for m in mesh]) for key in mesh[0]}
        ),
        "anchor_tracker_rate_clipped": (
            None if any(c is None for c in clipped) else np.array(clipped, dtype=bool)
        ),
        "spectro_setpoint_trim": first["spectro_setpoint_trim"],
        **{
            key: first[key]
            for key in (
                "spectro_n_trim_modes",
                "spectro_trim_loop_bandwidth_hz",
                "spectro_trim_throughput",
                "spectro_detection_trim_share",
            )
        },
        "anchor_spectro_trim_leakage": (
            None
            if first["spectro_trim_leakage"] is None
            else np.array([a["spectro_trim_leakage"] for a in per_anchor], dtype=np.float64)
        ),
        "anchor_spectro_trim_leakage_per_arm": (
            None
            if first["spectro_trim_leakage_per_arm"] is None
            else np.stack([a["spectro_trim_leakage_per_arm"] for a in per_anchor])
        ),
        "anchor_leak_fraction_without_trim": leak_without_trim.astype(np.float64, copy=True),
    }
