"""Known-position spectro-port characterization stage."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, model_validator
from pydantic import Field as PydanticField

from nullsim.physics.characterization import (
    build_unitary_stack_from_params,
    disk_sample_stellar_stack,
    mode_piston_opd_covariance_m2,
    optimize_characterization,
    piston_averaged_port_power,
    spectro_disk_leak,
    spectro_disk_leak_from_stack,
)
from nullsim.physics.clements import PhysicalMZIChromaticity
from nullsim.physics.mkid import mkid_resolving_power
from nullsim.physics.photometry import photon_rate_per_m2_per_bin
from nullsim.physics.planet_throughput import planet_input_field
from nullsim.physics.pupil_geometry import keck_sector_angular_coupling_amplitude
from nullsim.physics.realized_null import (
    bias_cross_moments,
    draw_correlated_opd_realizations,
    realized_null_depth_mc,
)
from nullsim.physics.ruilier_cassaing import angular_coupling_factor
from nullsim.physics.spectroscopy import (
    AWGSpectrum,
    awg_spectrum,
    max_spectral_resolution,
    per_bin_snr,
)
from nullsim.physics.systematic_bandwidth import (
    SystematicBandwidthSplit,
    equivalent_bandwidth_at_exposure_hz,
    split_systematic_bandwidth_hz,
)
from nullsim.pipeline import BaseStage, SimulationState, register_stage
from nullsim.stages._static_field import power_normalized_factors
from nullsim.stages.background.nayra_sky import _diffuse_port_routing
from nullsim.stages.sensitivity.detection_curve import (
    _fiber_effective_bandwidths_from_chip,
    _piston_dc_leakage_static_fraction,
)
from nullsim.stages._utils import (
    mode_origin_positions_m,
    project_aperture_positions_for_pointing,
    sector_bisector_angles_from_state,
    sector_coupling_design_wavelength_m,
    unique_component_name,
    torch_compile_env_enabled,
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
    _find_detector_component,
    _resolve_background_rate_hz_per_port,
)

__all__ = ["SpectroCharacterization"]

_RAD_PER_MAS = 1.0 / 206265e3
_SENSITIVITY_PREFIX = "sensitivity.detection_curve"
_CHIP_OPT_PREFIX = "chip_optimization"

# AWG channel count is a hardware design parameter, independent of the
# ``resolving_power_cap`` search bound used by ``max_spectral_resolution``.
# Defaulting it here (instead of reusing ``resolving_power_cap``) keeps a
# deliberately uncapped max-R search from inflating the AWG bin grid into a
# multi-gigabyte allocation.
_DEFAULT_AWG_RESOLVING_POWER = 10_000.0


@register_stage
class SpectroCharacterization(BaseStage):
    """Retune the chip for a known planet and compute spectro-port SNR."""

    type_name = "characterization.spectro"
    family = "characterization"
    consumes = frozenset({"results", "geometry", "scene", "throughput", "field"})
    produces = frozenset({"results"})

    class Params(PhysicalMZIChromaticityParams):
        """Validated parameters for spectro-port characterization.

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
        # Match detection mode (performance.standard): a known-position retune
        # carries the same speckle-stability systematic floor, combined in
        # quadrature with null_instability.
        residual_speckle_stability_factor: float = PydanticField(
            default=0.0, ge=0.0, le=1.0
        )
        # Photon-resolved null self-calibration gain applied only to the
        # instability/systematic term. Mean-leakage photon noise is untouched.
        nsc_systematic_reduction: float = PydanticField(default=1.0, ge=1.0)
        # Slow leak drift, as in performance.standard: a fraction of the
        # spectro leak wanders with this correlation time; NSC does not
        # reduce it.
        leakage_drift_fraction: float = PydanticField(default=0.0, ge=0.0, le=1.0)
        leakage_drift_correlation_time_s: float = PydanticField(
            default=DEFAULT_LEAKAGE_DRIFT_CORRELATION_TIME_S, gt=0.0
        )
        n_restarts: int = PydanticField(default=1, ge=0)
        max_iter: int = PydanticField(default=1000, ge=1)
        n_workers: int = PydanticField(default=1, ge=1)
        seed: int | None = None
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

        disk_n_rings: int = PydanticField(default=3, ge=0)
        disk_n_azimuths: int = PydanticField(default=4, ge=0)
        disk_kernel_order: int = PydanticField(default=0, ge=0, le=4)
        disk_weighting: Literal["equalized", "physical"] | None = None
        disk_integral_n_radial: int = PydanticField(default=21, ge=2)
        disk_integral_n_pa: int = PydanticField(default=16, ge=1)
        broadband_n_wavelengths: int = PydanticField(default=1, ge=1)

        use_upstream_chip_params_start: bool = True
        preserve_bright_rows: bool = False
        enforce_null_constraint: bool = True
        optimization_source: str = "auto"
        dac_bits: int | None = PydanticField(default=None, gt=0)

        snr_min_per_bin: float = PydanticField(default=3.0, gt=0.0)
        resolving_power_cap: float = PydanticField(default=10_000.0, gt=0.0)
        resolving_power_floor: float = PydanticField(default=1.0, gt=0.0)
        awg_resolving_power: float | None = PydanticField(default=None, gt=0.0)
        awg_throughput: float = PydanticField(default=1.0, ge=0.0, le=1.0)
        awg_free_spectral_range_fraction: float = PydanticField(
            default=1.0,
            gt=0.0,
            le=1.0,
        )
        awg_order: int = PydanticField(default=1, ge=1)
        awg_pixels_per_resolution_element: int = PydanticField(default=2, ge=1)
        spectrograph: Literal["awg", "mkid"] = "awg"
        band_bandwidth_um: float | None = PydanticField(default=None, gt=0.0)
        band: str = "J"
        n_spectro_pixels: int = PydanticField(default=1, ge=1)
        # Both rates are **per port** (KILO ``n_*`` convention from
        # signal_to_noise). The total count budget for the n_spectro_ports
        # spectro-detector layout is n_dark_count_hz * n_spectro_ports *
        # T (and likewise for sky). Set as if you're configuring a
        # single detector pixel/port.
        n_dark_count_hz: float = PydanticField(default=0.0, ge=0.0)
        n_sky_background_hz: float = PydanticField(default=0.0, ge=0.0)
        with_fringe_tracking: bool = True
        default_servo_bw_hz: float = PydanticField(default=2000.0, gt=0.0)

        backend: str = "auto"
        compile_objective: bool = False

        @model_validator(mode="after")
        def _resolve_compile_env(self) -> SpectroCharacterization.Params:
            # Fold NULLSIM_TORCH_COMPILE into the validated param so the
            # executed objective path enters the stage cache key
            # (review 2026-06-10 Issue 25).
            if not self.compile_objective and torch_compile_env_enabled():
                object.__setattr__(self, "compile_objective", True)
            return self

        @model_validator(mode="after")
        def _check_port_split(self) -> SpectroCharacterization.Params:
            if (
                self.n_bright_ports
                + self.n_dark_ports
                + self.n_spectro_ports
                != self.n_modes
            ):
                raise ValueError(
                    "characterization.spectro requires "
                    "n_bright_ports + n_dark_ports + n_spectro_ports == n_modes "
                    f"(got {self.n_bright_ports} + {self.n_dark_ports} + "
                    f"{self.n_spectro_ports} != {self.n_modes})."
                )
            if self.resolving_power_cap < self.resolving_power_floor:
                raise ValueError(
                    "resolving_power_cap must be >= resolving_power_floor."
                )
            if self.spectrograph == "mkid" and self.n_spectro_ports != 1:
                raise ValueError(
                    'characterization.spectro spectrograph="mkid" currently '
                    "supports exactly one spectro port; multi-port MKID "
                    "aggregation has not been defined yet."
                )
            if self.disk_weighting == "physical" and self.disk_kernel_order >= 2:
                raise ValueError(
                    "disk_weighting='physical' cannot be combined with "
                    "disk_kernel_order >= 2; use disk_weighting='equalized' "
                    "for Taylor derivative constraints."
                )
            return self

    def apply(self, state: SimulationState) -> SimulationState:
        params = self.params_model

        sensitivity_name, sensitivity = _find_sensitivity_component(state)
        if params.spectrograph == "mkid":
            detector_name, detector = _find_mkid_detector_component(state)
        else:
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
        sector_design_wavelength_m = sector_coupling_design_wavelength_m(state)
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
        arms = _static_arm_factors(
            sensitivity, base_amplitudes, wavelengths_m.size, state=state,
        )

        separation_rad = _require_scene_float(
            state.scene.planet_separation_mas,
            "scene.planet_separation_mas",
        ) * _RAD_PER_MAS
        position_angle_rad = math.radians(
            _require_scene_float(
                state.scene.planet_position_angle_deg,
                "scene.planet_position_angle_deg",
            )
        )
        planet_field = planet_input_field(
            positions_m=positions_m,
            coupling_per_sub=coupling_per_sub,
            sub_areas_m2=sub_areas_m2,
            sub_diameters_m=sub_diameters_m,
            wavelength_m=wl_design_m,
            separation_rad=separation_rad,
            position_angle_rad=position_angle_rad,
            subaperture_shape=subaperture_shape,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
        )
        planet_field = _with_static_factor(planet_field, arms, design_index)

        detected_stellar_rate_by_wavelength_hz = _detected_stellar_rate_by_wavelength_hz(
            state=state,
            detector_component=detector,
            wavelength_grid_um=tuple(float(w * 1.0e6) for w in wavelengths_m),
            band=params.band,
            band_bandwidth_um_override=params.band_bandwidth_um,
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
            raise ValueError("characterization.spectro aperture weights sum to zero.")

        stellar_radius_rad = 0.0
        if state.scene.star_angular_diameter_mas is not None:
            stellar_radius_rad = (
                float(state.scene.star_angular_diameter_mas) * _RAD_PER_MAS / 2.0
            )
        disk_weighting = _resolved_disk_weighting(
            params.disk_weighting, params.disk_kernel_order
        )
        stellar_stack = disk_sample_stellar_stack(
            positions_m=positions_m,
            base_amplitudes=base_amplitudes,
            wavelength_m=wl_design_m,
            sub_diameters_m=sub_diameters_m,
            stellar_radius_rad=stellar_radius_rad,
            n_rings=params.disk_n_rings,
            n_azimuths=params.disk_n_azimuths,
            kernel_order=params.disk_kernel_order,
            disk_weighting=disk_weighting,
            subaperture_shape=subaperture_shape,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
        )
        stellar_stack = _with_static_factor(stellar_stack, arms, design_index)
        selection_stellar_fields_per_wl = [
            _with_static_factor(
                disk_sample_stellar_stack(
                    positions_m=positions_m,
                    base_amplitudes=base_amplitudes,
                    wavelength_m=float(wavelength_m),
                    sub_diameters_m=sub_diameters_m,
                    stellar_radius_rad=stellar_radius_rad,
                    n_rings=params.disk_n_rings,
                    n_azimuths=params.disk_n_azimuths,
                    kernel_order=params.disk_kernel_order,
                    disk_weighting=disk_weighting,
                    subaperture_shape=subaperture_shape,
                    sector_bisector_angles_rad=sector_bisector_angles_rad,
                    sector_design_wavelength_m=sector_design_wavelength_m,
                ),
                arms,
                wl_index,
            )
            for wl_index, wavelength_m in enumerate(wavelengths_m)
        ]
        selection_planet_fields_per_wl = [
            _with_static_factor(
                planet_input_field(
                    positions_m=positions_m,
                    coupling_per_sub=coupling_per_sub,
                    sub_areas_m2=sub_areas_m2,
                    sub_diameters_m=sub_diameters_m,
                    wavelength_m=float(wavelength_m),
                    separation_rad=separation_rad,
                    position_angle_rad=position_angle_rad,
                    subaperture_shape=subaperture_shape,
                    sector_bisector_angles_rad=sector_bisector_angles_rad,
                    sector_design_wavelength_m=sector_design_wavelength_m,
                ),
                arms,
                wl_index,
            )
            for wl_index, wavelength_m in enumerate(wavelengths_m)
        ]
        # Weight each wavelength's normalized optimizer planet throughput by
        # the post-transport planet-to-star input power ratio so unequal mode
        # transport cancels the optimizer's transported-field normalization
        # and matches _band_evaluated_spectro_metrics's planet_signal_rate_hz.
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
            "selection_stellar_weights_per_wl": detected_stellar_rate_by_wavelength_hz,
            "selection_planet_weights_per_wl": (
                detected_stellar_rate_by_wavelength_hz
                * selection_planet_weight_per_wl
            ),
        }

        broadband_kwargs: dict[str, Any] = {}
        if params.broadband_n_wavelengths > 1:
            broadband_indices = _wavelength_indices(
                source_wavelengths_m=wavelengths_m,
                target_wavelengths_m=broadband_wavelengths_m,
            )
            stellar_fields_per_wl = [
                _with_static_factor(
                    disk_sample_stellar_stack(
                        positions_m=positions_m,
                        base_amplitudes=base_amplitudes,
                        wavelength_m=float(wavelength_m),
                        sub_diameters_m=sub_diameters_m,
                        stellar_radius_rad=stellar_radius_rad,
                        n_rings=params.disk_n_rings,
                        n_azimuths=params.disk_n_azimuths,
                        kernel_order=params.disk_kernel_order,
                        disk_weighting=disk_weighting,
                        subaperture_shape=subaperture_shape,
                        sector_bisector_angles_rad=sector_bisector_angles_rad,
                        sector_design_wavelength_m=sector_design_wavelength_m,
                    ),
                    arms,
                    int(wl_index),
                )
                for wl_index, wavelength_m in zip(
                    broadband_indices, broadband_wavelengths_m, strict=True,
                )
            ]
            planet_fields_per_wl = [
                _with_static_factor(
                    planet_input_field(
                        positions_m=positions_m,
                        coupling_per_sub=coupling_per_sub,
                        sub_areas_m2=sub_areas_m2,
                        sub_diameters_m=sub_diameters_m,
                        wavelength_m=float(wavelength_m),
                        separation_rad=separation_rad,
                        position_angle_rad=position_angle_rad,
                        subaperture_shape=subaperture_shape,
                        sector_bisector_angles_rad=sector_bisector_angles_rad,
                        sector_design_wavelength_m=sector_design_wavelength_m,
                    ),
                    arms,
                    int(wl_index),
                )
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
            broadband_kwargs = {
                "wavelengths_m": broadband_wavelengths_m,
                "stellar_fields_per_wl": stellar_fields_per_wl,
                "planet_fields_per_wl": planet_fields_per_wl,
                "stellar_weights_per_wl": optimization_stellar_weights,
                "planet_weights_per_wl": optimization_planet_weights,
            }

        bright_idx, dark_idx, spectro_idx = _port_indices(params)
        initial_params = _initial_params(state, params)
        tracker_basis = _tracker_piston_basis_from_state(state, params.n_modes)
        tracker_active = (
            params.tracker_observability_weight > 0.0
            or params.tracker_observability_crlb_weight > 0.0
            or params.tracker_observability_crlb_constraint_nm is not None
        )
        result = optimize_characterization(
            stellar_field=stellar_stack,
            planet_field=planet_field,
            n_modes=params.n_modes,
            dark_port_indices=dark_idx,
            spectro_port_indices=spectro_idx,
            bright_port_indices=bright_idx,
            null_floor=params.null_floor,
            n_restarts=params.n_restarts,
            seed=params.seed,
            max_iter=params.max_iter,
            n_workers=params.n_workers,
            throughput_weight=params.throughput_weight,
            bright_weight=params.bright_weight,
            snr_proxy_weight=params.snr_proxy_weight,
            initial_params=initial_params,
            wl_design_m=wl_design_m,
            dac_bits=params.dac_bits,
            backend=params.backend,
            compile_objective=params.compile_objective,
            tracker_piston_basis=tracker_basis.chip_basis if tracker_active else None,
            tracker_field=(
                _tracker_field(base_amplitudes, arms, design_index)
                if tracker_active
                else None
            ),
            tracker_wavelength_m=wl_design_m if tracker_active else None,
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
        planet_contrast = _require_scene_float(
            state.scene.planet_contrast,
            "scene.planet_contrast",
        )
        stellar_radius_mas = float(state.scene.star_angular_diameter_mas or 0.0) / 2.0

        arm_share_wl_char, arm_comb_weights_char, arm_cond_rate_wl_char = (
            _chromatic_arm_rate_split(
                state, arms, detected_stellar_rate_by_wavelength_hz,
            )
        )

        def evaluate(
            u_eval: NDArray[np.complex128],
            arm_index: int = 0,
        ) -> dict[str, Any]:
            """Leak metrics of one chip arm. The evaluators rebuild fields from
            base_amplitudes, so static and transport factors come folded into
            per-azimuth stacks."""

            piston_cov_arm = _mc_piston_opd_covariance_m2(
                sensitivity, params.n_modes, arm_index=arm_index,
            )
            if arms is not None and arms.arm_az_factors is not None:
                az_factors = arms.arm_az_factors[arm_index]
                u_az_list = [
                    u_stack * az_factors[az_idx].T[np.newaxis]
                    for az_idx in range(az_factors.shape[0])
                ]
                mc_u_stack = u_stack
                mc_stellar_factors: NDArray[np.complex128] | None = az_factors
            else:
                u_az_list = [u_eval]
                mc_u_stack = u_eval
                mc_stellar_factors = None

            mode_group_indices_arm = _optional_index_array(
                sensitivity.get("realized_null_mode_group_indices"),
                n_modes=params.n_modes,
            )
            az_results: list[dict[str, Any]] = []
            for u_az in u_az_list:
                _, az_band_disk_leak_per_wl = spectro_disk_leak_from_stack(
                    u_stack=u_az,
                    positions_m=positions_m,
                    base_amplitudes=base_amplitudes,
                    spectro_port_indices=spectro_idx,
                    wavelengths_m=wavelengths_m,
                    sub_diameters_m=sub_diameters_m,
                    stellar_radius_mas=stellar_radius_mas,
                    n_radial=params.disk_integral_n_radial,
                    n_pa=params.disk_integral_n_pa,
                    subaperture_shape=subaperture_shape,
                    sector_bisector_angles_rad=sector_bisector_angles_rad,
                    sector_design_wavelength_m=sector_design_wavelength_m,
                )
                if params.broadband_n_wavelengths > 1:
                    if np.allclose(
                        broadband_wavelengths_m,
                        wavelengths_m[broadband_indices],
                        rtol=0.0,
                        atol=1.0e-15,
                    ):
                        az_disk_leak_per_wl = az_band_disk_leak_per_wl[
                            broadband_indices
                        ].copy()
                    else:
                        _, az_disk_leak_per_wl = spectro_disk_leak_from_stack(
                            u_stack=u_az[:, :, broadband_indices],
                            positions_m=positions_m,
                            base_amplitudes=base_amplitudes,
                            spectro_port_indices=spectro_idx,
                            wavelengths_m=broadband_wavelengths_m,
                            sub_diameters_m=sub_diameters_m,
                            stellar_radius_mas=stellar_radius_mas,
                            n_radial=params.disk_integral_n_radial,
                            n_pa=params.disk_integral_n_pa,
                            subaperture_shape=subaperture_shape,
                            sector_bisector_angles_rad=sector_bisector_angles_rad,
                            sector_design_wavelength_m=sector_design_wavelength_m,
                        )
                else:
                    if math.isclose(
                        wl_design_m,
                        float(wavelengths_m[design_index]),
                        rel_tol=0.0,
                        abs_tol=1.0e-15,
                    ):
                        az_disk_leak = float(az_band_disk_leak_per_wl[design_index])
                    else:
                        az_disk_leak = spectro_disk_leak(
                            unitary=u_az[:, :, design_index],
                            positions_m=positions_m,
                            base_amplitudes=base_amplitudes,
                            spectro_port_indices=spectro_idx,
                            wavelength_m=wl_design_m,
                            sub_diameters_m=sub_diameters_m,
                            stellar_radius_mas=stellar_radius_mas,
                            n_radial=params.disk_integral_n_radial,
                            n_pa=params.disk_integral_n_pa,
                            subaperture_shape=subaperture_shape,
                            sector_bisector_angles_rad=sector_bisector_angles_rad,
                            sector_design_wavelength_m=sector_design_wavelength_m,
                        )
                    az_disk_leak_per_wl = np.array([az_disk_leak], dtype=np.float64)
                on_axis_field = base_amplitudes.astype(np.complex128)
                on_axis_total = float(np.sum(np.abs(on_axis_field) ** 2))
                if on_axis_total > 0.0:
                    on_axis_output = u_az[:, :, design_index] @ on_axis_field
                    az_on_axis_null = float(
                        np.sum(np.abs(on_axis_output[spectro_idx]) ** 2)
                    ) / on_axis_total
                else:
                    az_on_axis_null = 0.0
                az_results.append({
                    "disk_leak_per_wl": az_disk_leak_per_wl,
                    "band_disk_leak_per_wl": az_band_disk_leak_per_wl,
                    "on_axis_null": az_on_axis_null,
                    "band_metrics": _band_evaluated_spectro_metrics(
                        u_stack=u_az,
                        wavelengths_m=wavelengths_m,
                        detected_stellar_rate_by_wavelength_hz=(
                            arm_cond_rate_wl_char[arm_index]
                        ),
                        positions_m=positions_m,
                        coupling_per_sub=coupling_per_sub,
                        sub_areas_m2=sub_areas_m2,
                        sub_diameters_m=sub_diameters_m,
                        base_amplitudes=base_amplitudes,
                        spectro_idx=spectro_idx,
                        separation_rad=separation_rad,
                        position_angle_rad=position_angle_rad,
                        planet_contrast=planet_contrast,
                        disk_leak_per_wavelength=az_band_disk_leak_per_wl,
                        stellar_angular_diameter_mas=state.scene.star_angular_diameter_mas,
                        piston_opd_covariance_m2=piston_cov_arm,
                        fiber_phase_noise_rms_rad=float(
                            _optional_float(sensitivity.get("fiber_phase_noise_rms_rad"))
                            or 0.0
                        ),
                        mode_group_indices=mode_group_indices_arm,
                        subaperture_shape=subaperture_shape,
                        sector_bisector_angles_rad=sector_bisector_angles_rad,
                        sector_design_wavelength_m=sector_design_wavelength_m,
                    ),
                })

            if len(az_results) == 1:
                combined_az = az_results[0]
            else:
                az_weights = np.full(len(az_results), 1.0 / len(az_results), dtype=np.float64)
                combined_az = _weighted_combine(az_results, az_weights)
            combined_az["realized_floor_detail"] = _realized_spectro_floor_detail_for_stack(
                sensitivity=sensitivity,
                u_stack=mc_u_stack,
                base_amplitudes=base_amplitudes,
                spectro_idx=spectro_idx,
                wavelengths_m=wavelengths_m,
                stellar_rate_weights=arm_cond_rate_wl_char[arm_index],
                n_dark_ports=params.n_dark_ports,
                n_spectro_ports=params.n_spectro_ports,
                arm_index=arm_index,
                n_arms=len(arms.weights) if arms is not None else 1,
                stellar_field_factors=mc_stellar_factors,
            )
            return combined_az

        arms_for_combine = (
            None
            if arms is None
            else replace(
                arms,
                weights=arm_comb_weights_char,
                weights_per_wl=arm_share_wl_char,
            )
        )
        key_weights: dict[str, NDArray[np.float64]] | None = None
        if arms_for_combine is not None:
            arm_share_bb = (
                arm_share_wl_char[:, broadband_indices]
                if params.broadband_n_wavelengths > 1
                else arm_share_wl_char[:, [design_index]]
            )
            key_weights = {
                "disk_leak_per_wl": arm_share_bb,
                "on_axis_null": arm_share_wl_char[:, design_index],
            }
        metrics = _arm_combined_with_index(
            evaluate, u_stack, arms_for_combine, key_weights=key_weights,
        )
        disk_leak_per_wl = np.asarray(metrics["disk_leak_per_wl"], dtype=np.float64)
        disk_leak = float(np.mean(disk_leak_per_wl))
        realized_spectro_floor, realized_spectro_floor_model, spectro_leak_rms = (
            metrics["realized_floor"]
        )
        band_disk_leak_per_wl = np.asarray(
            metrics["band_disk_leak_per_wl"], dtype=np.float64
        )
        band_disk_leak = float(np.mean(band_disk_leak_per_wl))
        on_axis_null = float(metrics["on_axis_null"])
        static_leak_fraction = _static_spectro_leak_fraction(
            on_axis_null=on_axis_null,
            disk_leak=disk_leak,
            stellar_angular_diameter_mas=state.scene.star_angular_diameter_mas,
        )
        band_metrics = metrics["band_metrics"]
        static_leak_fraction_for_rates = float(
            band_metrics["static_leak_fraction"]
        )
        planet_signal_rate_hz = float(band_metrics["planet_signal_rate_hz"])
        spectro_design_leak_fraction = static_leak_fraction + realized_spectro_floor
        spectro_leak_fraction = (
            static_leak_fraction_for_rates + realized_spectro_floor
        )
        leakage_rate_hz = spectro_leak_fraction * detected_stellar_rate_hz

        null_instability, null_instability_source = _spectro_null_instability(
            sensitivity=sensitivity,
            leak_rms=spectro_leak_rms,
            leak_fraction=spectro_leak_fraction,
        )
        eps_systematic = _combined_systematic_eps(
            null_instability=null_instability
            / float(params.nsc_systematic_reduction),
            residual_speckle_stability_factor=float(
                params.residual_speckle_stability_factor
            ),
        )
        bw_split = _retuned_servo_bw_split(
            state=state,
            sensitivity=sensitivity,
            params=params,
            u_stack=u_stack,
            arms=arms_for_combine,
            base_amplitudes=base_amplitudes,
            spectro_idx=spectro_idx,
            wavelengths_m=wavelengths_m,
            detected_stellar_rate_by_wavelength_hz=(
                detected_stellar_rate_by_wavelength_hz
            ),
            realized_floor_details=metrics["realized_floor_details"],
        )
        servo_bw_hz = float(bw_split.effective_bandwidth_hz)
        spectro_fast_bw_hz = float(bw_split.fast_bandwidth_hz)
        spectro_static_var_frac = float(bw_split.static_variance_fraction)
        if spectro_static_var_frac > 0.0 and eps_systematic > 0.0:
            eps_instab_s = float(null_instability) / float(params.nsc_systematic_reduction)
            spectro_static_var_frac *= min(1.0, (eps_instab_s / float(eps_systematic)) ** 2)
        n_pol_arms, sky_rate_hz_per_spectro_arm, sky_rate_hz_per_spectro_port, (
            sky_rate_source
        ) = _spectro_sky_rate_hz(
            state,
            detector,
            params.n_sky_background_hz,
            u_stack=u_stack,
            spectro_idx=spectro_idx,
        )
        snr_breakdown = _compute_snr(
            planet_rate_hz=planet_signal_rate_hz,
            leakage_rate_hz=leakage_rate_hz,
            dark_rate_hz_per_port=params.n_dark_count_hz * n_pol_arms,
            sky_rate_hz_per_port=sky_rate_hz_per_spectro_port,
            n_dark_ports=params.n_spectro_ports,
            integration_time_s=float(detector["integration_time_s"]),
            eps=eps_systematic,
            with_fringe_tracking=params.with_fringe_tracking,
            servo_bw_hz=servo_bw_hz,
            static_variance_fraction=spectro_static_var_frac,
            fast_servo_bw_hz=spectro_fast_bw_hz,
            drift_eps=float(params.leakage_drift_fraction),
            drift_correlation_time_s=float(params.leakage_drift_correlation_time_s),
        )

        band_bandwidth_m = _resolve_band_bandwidth_m(
            wavelengths_m,
            params.band_bandwidth_um,
        )
        integration_time_s = float(detector["integration_time_s"])
        spectro_pixels_per_resolution_element = (
            1
            if params.spectrograph == "mkid"
            else int(params.awg_pixels_per_resolution_element)
        )
        # Use the SAME combined systematic eps and exposure-equivalent bandwidth
        # as the headline SNR so per-bin/max-R metrics match mixed static+fast
        # systematic variance identically.
        servo_bw_for_bins_hz = equivalent_bandwidth_at_exposure_hz(
            servo_bw_hz=servo_bw_hz,
            static_variance_fraction=spectro_static_var_frac,
            fast_bandwidth_hz=spectro_fast_bw_hz,
            integration_time_s=integration_time_s,
            with_fringe_tracking=params.with_fringe_tracking,
        )
        snr_limited_max_r = _snr_limited_max_spectral_resolution(
            params=params,
            planet_signal_rate_hz=planet_signal_rate_hz,
            leakage_rate_hz=leakage_rate_hz,
            wl_design_m=wl_design_m,
            band_bandwidth_m=band_bandwidth_m,
            integration_time_s=integration_time_s,
            null_instability=eps_systematic,
            servo_bw_hz=servo_bw_for_bins_hz,
            sky_rate_hz_per_spectro_port=sky_rate_hz_per_spectro_port,
            pixels_per_resolution_element=spectro_pixels_per_resolution_element,
            n_pol_arms=n_pol_arms,
        )
        if params.spectrograph == "mkid":
            achievable_max_r, spectrograph_payload = _mkid_spectrograph_payload(
                params=params,
                detector=detector,
                planet_signal_rate_hz=planet_signal_rate_hz,
                leakage_rate_hz=leakage_rate_hz,
                wl_design_m=wl_design_m,
                band_bandwidth_m=band_bandwidth_m,
                integration_time_s=integration_time_s,
                null_instability=eps_systematic,
                servo_bw_hz=servo_bw_for_bins_hz,
                sky_rate_hz_per_spectro_port=sky_rate_hz_per_spectro_port,
                snr_limited_max_r=snr_limited_max_r,
                n_pol_arms=n_pol_arms,
            )
        else:
            achievable_max_r, spectrograph_payload = _awg_spectrograph_payload(
                params=params,
                planet_signal_rate_hz=planet_signal_rate_hz,
                leakage_rate_hz=leakage_rate_hz,
                wl_design_m=wl_design_m,
                band_bandwidth_m=band_bandwidth_m,
                integration_time_s=integration_time_s,
                null_instability=eps_systematic,
                servo_bw_hz=servo_bw_for_bins_hz,
                sky_rate_hz_per_spectro_port=sky_rate_hz_per_spectro_port,
                snr_limited_max_r=snr_limited_max_r,
                n_pol_arms=n_pol_arms,
            )

        component_name = unique_component_name(
            self.type_name,
            state.results.components,
            self.context.instance_id,
        )
        payload = {
            "spectro_throughput": float(
                band_metrics["planet_throughput_per_wavelength"][design_index]
            ),
            "spectro_null_depth": float(result.spectro_null_depth),
            "spectro_on_axis_null_depth": float(on_axis_null),
            "dark_null_depth": float(result.dark_null_depth),
            "bright_stellar_fraction": float(result.bright_stellar_fraction),
            "snr_proxy_weight": float(params.snr_proxy_weight),
            "tracker_observability_weight": float(
                params.tracker_observability_weight
            ),
            "tracker_observability_min_singular_per_nm": float(
                params.tracker_observability_min_singular_per_nm
            ),
            "tracker_observability_crlb_weight": float(
                params.tracker_observability_crlb_weight
            ),
            "tracker_observability_crlb_target_nm": float(
                params.tracker_observability_crlb_target_nm
            ),
            "tracker_observability_crlb_constraint_nm": (
                None
                if params.tracker_observability_crlb_constraint_nm is None
                else float(params.tracker_observability_crlb_constraint_nm)
            ),
            "preserve_bright_rows": bool(params.preserve_bright_rows),
            "enforce_null_constraint": bool(params.enforce_null_constraint),
            "tracker_observability_basis_source": tracker_basis.source,
            "tracker_observability_n_physical_modes": int(
                tracker_basis.n_physical_modes
            ),
            "tracker_observability_singular_values_per_nm": np.asarray(
                result.tracker_singular_values_per_nm,
                dtype=np.float64,
            )
            if result.tracker_singular_values_per_nm is not None
            else np.empty(0, dtype=np.float64),
            "tracker_observability_crlb_rms_nm": (
                None
                if result.tracker_crlb_rms_nm is None
                else float(result.tracker_crlb_rms_nm)
            ),
            "tracker_observability_loss": float(result.tracker_loss),
            "tracker_observability_crlb_loss": float(result.tracker_crlb_loss),
            "spectro_disk_leak": float(disk_leak),
            "spectro_disk_leak_per_wavelength": disk_leak_per_wl.astype(
                np.float64, copy=True,
            ),
            "spectro_band_disk_leak": float(band_disk_leak),
            "spectro_band_disk_leak_per_wavelength": band_disk_leak_per_wl.astype(
                np.float64, copy=True,
            ),
            "realized_spectro_floor": float(realized_spectro_floor),
            "realized_spectro_floor_model": realized_spectro_floor_model,
            "spectro_design_static_leak_fraction": float(static_leak_fraction),
            "spectro_design_leak_fraction": float(spectro_design_leak_fraction),
            "spectro_static_leak_fraction": static_leak_fraction_for_rates,
            "spectro_leak_fraction": float(spectro_leak_fraction),
            "spectro_band_static_leak_fraction": static_leak_fraction_for_rates,
            # Audit margin against the FULL detector grid, mirroring the
            # curve stage's full_band_constraint_margin_per_anchor: with the
            # cheap design-bin objective, optimization_constraint_margin
            # reflects design-bin feasibility only (review 2026-06-10
            # Issue 22).
            "full_band_constraint_margin": float(
                params.null_floor - float(static_leak_fraction_for_rates)
            ),
            "full_band_constraint_margin_model": (
                "full detector-grid static spectro leakage: "
                "null_floor - spectro_band_static_leak_fraction"
            ),
            "spectro_band_leak_fraction": float(spectro_leak_fraction),
            "spectro_band_on_axis_null_depth": float(
                band_metrics["on_axis_null_depth"]
            ),
            "spectro_on_axis_null_depth_per_wavelength": np.asarray(
                band_metrics["on_axis_null_per_wavelength"],
                dtype=np.float64,
            ),
            "spectro_static_leak_fraction_per_wavelength": np.asarray(
                band_metrics["static_leak_fraction_per_wavelength"],
                dtype=np.float64,
            ),
            "spectro_planet_throughput_per_wavelength": np.asarray(
                band_metrics["planet_throughput_per_wavelength"],
                dtype=np.float64,
            ),
            "spectro_planet_to_star_ratio_per_wavelength": np.asarray(
                band_metrics["planet_to_star_ratio_per_wavelength"],
                dtype=np.float64,
            ),
            "planet_signal_rate_hz": float(planet_signal_rate_hz),
            "leakage_rate_hz": float(leakage_rate_hz),
            "detected_stellar_rate_hz": float(detected_stellar_rate_hz),
            "detected_stellar_rate_by_wavelength_hz": (
                detected_stellar_rate_by_wavelength_hz.astype(np.float64, copy=True)
            ),
            "snr": float(snr_breakdown["snr"]),
            "S": float(snr_breakdown["S"]),
            "B": float(snr_breakdown["B"]),
            "D": float(snr_breakdown["D"]),
            "Sky": float(snr_breakdown["Sky"]),
            "sky_rate_hz_per_spectro_port": float(sky_rate_hz_per_spectro_port),
            "sky_rate_hz_per_spectro_arm": float(sky_rate_hz_per_spectro_arm),
            "n_pol_arms": int(n_pol_arms),
            "sky_rate_source": sky_rate_source,
            "systematic_var": float(snr_breakdown["systematic_var"]),
            "leakage_drift_var": float(snr_breakdown["leakage_drift_var"]),
            "leakage_drift_fraction": float(params.leakage_drift_fraction),
            "leakage_drift_correlation_time_s": float(
                params.leakage_drift_correlation_time_s
            ),
            "max_spectral_resolution": float(achievable_max_r),
            "snr_min_per_bin": float(params.snr_min_per_bin),
            "resolving_power_cap": float(params.resolving_power_cap),
            "resolving_power_floor": float(params.resolving_power_floor),
            "band_lambda_m": float(wl_design_m),
            "band_bandwidth_m": float(band_bandwidth_m),
            "null_instability": float(null_instability),
            "null_instability_source": null_instability_source,
            "spectro_leak_rms_fraction": (
                None if spectro_leak_rms is None else float(spectro_leak_rms)
            ),
            "detection_null_instability": float(
                sensitivity.get("null_instability", 0.0)
            ),
            "eps_systematic": float(eps_systematic),
            "nsc_systematic_reduction": float(params.nsc_systematic_reduction),
            "null_floor": float(params.null_floor),
            # 0 when with_fringe_tracking is false: the quasi-static branch.
            "servo_bw_hz": float(servo_bw_hz),
            "systematic_fast_bandwidth_hz": float(spectro_fast_bw_hz),
            "systematic_static_variance_fraction": float(spectro_static_var_frac),
            # Which branch of _systematic_variance produced systematic_var.
            # Downstream consumers (characterization.hdc_ccf) otherwise have to
            # infer it by matching the published variance against both closed
            # forms, which is ambiguous at 2 * servo_bw_hz * t == 1. When
            # servo_bw_hz == 0 and no fast leg averages down, publish False to
            # match physics.hdc's validation contract.
            "with_fringe_tracking": bool(
                params.with_fringe_tracking and servo_bw_for_bins_hz > 0.0
            ),
            "optimal_chip_params": tuple(float(v) for v in result.params),
            "optimal_u_stack": u_stack.astype(np.complex128, copy=True),
            "wavelengths_m": tuple(float(w) for w in wavelengths_m),
            "broadband_wavelengths_m": tuple(
                float(w) for w in broadband_wavelengths_m
            ),
            "selection_wavelengths_m": tuple(float(w) for w in wavelengths_m),
            "candidate_selection_model": (
                "restart candidates ranked on the full detector wavelength grid "
                "using photon-rate-weighted characterization SNR proxy"
            ),
            "bright_indices": bright_idx.astype(np.intp, copy=True),
            "dark_indices": dark_idx.astype(np.intp, copy=True),
            "spectro_indices": spectro_idx.astype(np.intp, copy=True),
            "n_restarts_completed": int(result.n_restarts_completed),
            "n_workers": int(params.n_workers),
            # Deployed-design metric recomputed at the design wavelength;
            # in broadband mode this is NOT the objective SLSQP minimized
            # (review 2026-06-10 Issue 22) — that is published separately.
            "objective_value": float(result.objective_value),
            "optimizer_objective_value": (
                None
                if result.optimizer_objective_value is None
                else float(result.optimizer_objective_value)
            ),
            "optimization_success": bool(result.optimization_success),
            "optimization_constraint_margin": float(result.constraint_margin),
            "upstream_detector_component": detector_name,
            "upstream_sensitivity_component": sensitivity_name,
            "source_model": (
                "Known-position characterization port of KILO "
                "optimize_characterization and spectro max-R primitives, "
                "wired to nullsim's sensitivity-stage physical floors. Rates "
                "are evaluated over the full wavelength grid using the deployed "
                "chromatic unitary; the optimizer may still use a smaller "
                "representative wavelength set."
            ),
        }
        payload.update(spectrograph_payload)
        results = state.results.add_component(component_name, payload)
        return replace(state, results=results)


def _snr_limited_max_spectral_resolution(
    *,
    params: SpectroCharacterization.Params,
    planet_signal_rate_hz: float,
    leakage_rate_hz: float,
    wl_design_m: float,
    band_bandwidth_m: float,
    integration_time_s: float,
    null_instability: float,
    servo_bw_hz: float,
    sky_rate_hz_per_spectro_port: float,
    pixels_per_resolution_element: int,
    n_pol_arms: int = 1,
) -> float:
    # Rates are pre-spectrograph; the AWG's optical throughput applies to
    # every optical term, as in ``awg_spectrum``. Sky and dark pixels are
    # summed over all physical spectro ports and polarization arms.
    return max_spectral_resolution(
        planet_rate_total_hz=planet_signal_rate_hz,
        leakage_rate_total_hz=leakage_rate_hz,
        spectro_throughput=(
            params.awg_throughput if params.spectrograph == "awg" else 1.0
        ),
        band_lambda_m=wl_design_m,
        band_bandwidth_m=band_bandwidth_m,
        integration_time_s=integration_time_s,
        dark_rate_hz_per_pixel=params.n_dark_count_hz,
        n_spectro_pixels=(
            int(params.n_spectro_pixels)
            * max(int(params.n_spectro_ports), 1)
            * max(int(n_pol_arms), 1)
        ),
        null_instability=null_instability,
        servo_bandwidth_hz=servo_bw_hz,
        snr_min=params.snr_min_per_bin,
        resolving_power_cap=params.resolving_power_cap,
        resolving_power_floor=params.resolving_power_floor,
        sky_rate_hz_per_spectro_port=(
            sky_rate_hz_per_spectro_port * params.n_spectro_ports
        ),
        pixels_per_resolution_element=pixels_per_resolution_element,
        leakage_drift_fraction=params.leakage_drift_fraction,
        leakage_drift_correlation_time_s=params.leakage_drift_correlation_time_s,
    )


def _servo_bw_hz(
    sensitivity: dict[str, Any],
    params: Any,
    state: SimulationState | None = None,
) -> float:
    """Systematic averaging bandwidth, or 0 (quasi-static) without fringe tracking.

    ``physics.spectroscopy`` treats a zero bandwidth as the unaveraged
    systematic branch, so every spectrograph SNR call honors
    ``with_fringe_tracking`` the way the headline ``_compute_snr`` does.
    When ``sensitivity`` publishes no effective blend (for example when
    ``auto_amplitude_servo_residual=False``), read the newest upstream
    ``fringe_tracking.*`` stage's ``f_3db_hz`` / ``servo_bandwidth_hz`` /
    ``effective_common_bandwidth_hz`` before falling back to
    ``params.default_servo_bw_hz``.
    """

    if not params.with_fringe_tracking:
        return 0.0
    sens_bw = sensitivity.get("effective_systematic_bandwidth_hz")
    if sens_bw is not None:
        val = float(sens_bw)
        if math.isfinite(val) and val >= 0.0:
            return val
    if state is not None:
        for name, payload in reversed(tuple(state.results.components.items())):
            if not name.startswith("fringe_tracking.") or not isinstance(payload, Mapping):
                continue
            for key in ("f_3db_hz", "servo_bandwidth_hz"):
                bw = payload.get(key)
                if isinstance(bw, (int, float)) and math.isfinite(float(bw)) and float(bw) > 0.0:
                    return float(bw)
            eff_open = payload.get("effective_common_bandwidth_hz")
            if (
                isinstance(eff_open, (int, float))
                and math.isfinite(float(eff_open))
                and float(eff_open) > 0.0
            ):
                return float(eff_open)
            if any(
                k in payload
                for k in ("f_3db_hz", "servo_bandwidth_hz", "effective_common_bandwidth_hz")
            ):
                return 0.0
            break
    return float(params.default_servo_bw_hz)


def _retuned_servo_bw_split(
    *,
    state: SimulationState,
    sensitivity: dict[str, Any],
    params: Any,
    u_stack: NDArray[np.complex128],
    arms: _ArmFactors | None,
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    detected_stellar_rate_by_wavelength_hz: NDArray[np.float64],
    realized_floor_details: list[dict[str, Any]],
) -> SystematicBandwidthSplit:
    """Systematic averaging bandwidth split recomputed for the retuned spectro ports."""

    if not params.with_fringe_tracking:
        return SystematicBandwidthSplit(0.0, 0.0, 1.0)
    fallback_bw = _servo_bw_hz(sensitivity, params, state=state)
    sens_fast = _optional_float(sensitivity.get("systematic_fast_bandwidth_hz"))
    sens_static = _optional_float(
        sensitivity.get("systematic_static_variance_fraction")
    )
    ft_opd_s_fb: float | None = None
    if fallback_bw <= 0.0:
        for name, payload in reversed(tuple(state.results.components.items())):
            if name.startswith("fringe_tracking.") and isinstance(payload, Mapping):
                ft_fast = _optional_float(
                    payload.get("effective_common_fast_bandwidth_hz")
                )
                ft_opd_s = _optional_float(
                    payload.get("effective_common_opd_static_variance_fraction")
                )
                if ft_opd_s is None:
                    ft_opd_s = _optional_float(
                        payload.get("effective_common_static_variance_fraction")
                    )
                if ft_opd_s is not None and math.isfinite(ft_opd_s):
                    ft_opd_s_fb = min(max(float(ft_opd_s), 0.0), 1.0)
                if (
                    sens_fast is None
                    and ft_fast is not None
                    and math.isfinite(ft_fast)
                    and ft_fast > 0.0
                    and ft_opd_s_fb is not None
                    and 0.0 < ft_opd_s_fb < 1.0
                ):
                    sens_fast = float(ft_fast)
                    if sens_static is None:
                        sens_static = ft_opd_s_fb * ft_opd_s_fb
                break
    fallback_split = SystematicBandwidthSplit(
        effective_bandwidth_hz=fallback_bw,
        fast_bandwidth_hz=(
            float(sens_fast)
            if sens_fast is not None and math.isfinite(sens_fast) and sens_fast >= 0.0
            else (fallback_bw if fallback_bw > 0.0 else 0.0)
        ),
        static_variance_fraction=(
            min(max(float(sens_static), 0.0), 1.0)
            if sens_static is not None and math.isfinite(sens_static)
            else (0.0 if fallback_bw > 0.0 else 1.0)
        ),
    )
    bw_diag = sensitivity.get("effective_systematic_bandwidth_diagnostics")
    is_variance_blend = (
        isinstance(bw_diag, Mapping)
        and bw_diag.get("source")
        == "leakage_variance_weighted_piston_scintillation_blend"
    )
    if not is_variance_blend:
        if (
            fallback_bw <= 0.0
            and fallback_split.fast_bandwidth_hz > 0.0
            and ft_opd_s_fb is not None
            and ft_opd_s_fb > 0.0
            and realized_floor_details
            and all(d.get("mc_result") is not None for d in realized_floor_details)
        ):
            weights_wl_fb = np.asarray(
                detected_stellar_rate_by_wavelength_hz, dtype=np.float64
            )
            wl_sum_fb = float(np.sum(weights_wl_fb))
            shared_cov_fb = _optional_matrix(
                sensitivity.get("shared_piston_opd_covariance_m2")
            )
            if shared_cov_fb is None:
                shared_cov_fb = _optional_matrix(
                    sensitivity.get("ao_piston_opd_covariance_m2")
                )
            common_cov_fb = _optional_matrix(
                sensitivity.get("common_piston_opd_covariance_m2")
            )
            if wl_sum_fb > 0.0 and math.isfinite(wl_sum_fb) and shared_cov_fb is not None:
                weights_wl_fb = weights_wl_fb / wl_sum_fb
                if arms is None:
                    n_arms_fb = 1
                    mc_u_fb = [u_stack]
                    fields_fb = [np.asarray(base_amplitudes, dtype=np.complex128)]
                else:
                    n_arms_fb = int(np.asarray(arms.weights).size)
                    if arms.arm_az_factors is not None:
                        mc_u_fb = [u_stack] * n_arms_fb
                        fields_fb = [
                            np.asarray(base_amplitudes, dtype=np.complex128)[
                                np.newaxis, np.newaxis, :
                            ]
                            * arms.arm_az_factors[a]
                            for a in range(n_arms_fb)
                        ]
                    else:
                        mc_u_fb = [
                            u_stack * arms.factors[a].T[np.newaxis]
                            for a in range(n_arms_fb)
                        ]
                        fields_fb = [
                            np.asarray(base_amplitudes, dtype=np.complex128)
                        ] * n_arms_fb
                if len(realized_floor_details) == n_arms_fb:
                    arm_share_fb, arm_w_fb, _ = _chromatic_arm_rate_split(
                        state, arms, detected_stellar_rate_by_wavelength_hz
                    )
                    arm_wl_fb = arm_share_fb * weights_wl_fb[np.newaxis, :]
                    if float(np.sum(arm_wl_fb)) > 0.0:
                        arm_wl_fb = arm_wl_fb / float(np.sum(arm_wl_fb))
                    retuned_s_fb = _piston_dc_leakage_static_fraction(
                        opd_static_fraction=ft_opd_s_fb,
                        unitary_stacks=np.stack(mc_u_fb, axis=0),
                        unitary_arm_weights=arm_w_fb,
                        stellar_fields_per_arm=fields_fb,
                        dark_indices=spectro_idx,
                        wavelengths_m=wavelengths_m,
                        wavelength_weights=weights_wl_fb,
                        arm_wl_weights=arm_wl_fb,
                        mode_group_indices=_optional_index_array(
                            sensitivity.get("realized_null_mode_group_indices"),
                            n_modes=int(base_amplitudes.size),
                        ),
                        bias_leakage_per_arm=tuple(
                            float(d.get("bias_leakage", 0.0))
                            for d in realized_floor_details
                        ),
                        mc_per_arm=[d["mc_result"] for d in realized_floor_details],
                        shared_piston_covariance_m2=shared_cov_fb,
                        common_piston_covariance_m2=common_cov_fb,
                    )
                    return SystematicBandwidthSplit(
                        effective_bandwidth_hz=(
                            0.0
                            if retuned_s_fb > 0.0
                            else fallback_split.fast_bandwidth_hz
                        ),
                        fast_bandwidth_hz=fallback_split.fast_bandwidth_hz,
                        static_variance_fraction=retuned_s_fb,
                    )
        return fallback_split
    n_per_az = _optional_int(sensitivity.get("n_realizations_per_azimuth"))
    if n_per_az is None or n_per_az <= 0:
        return fallback_split
    if not realized_floor_details or any(
        d.get("mc_result") is None for d in realized_floor_details
    ):
        return fallback_split

    f_piston_hz = _optional_float(bw_diag.get("f_piston_hz"))
    f_amp_hz = _optional_float(bw_diag.get("resolved_amp_servo_bandwidth_hz"))
    if f_piston_hz is None or not (math.isfinite(f_piston_hz) and f_piston_hz >= 0.0):
        return fallback_split
    piston_fast_bw_hz = _optional_float(bw_diag.get("piston_fast_bandwidth_hz"))
    piston_opd_static_frac = _optional_float(
        bw_diag.get("piston_opd_static_variance_fraction")
    )
    if piston_fast_bw_hz is None or piston_opd_static_frac is None:
        for name, payload in reversed(tuple(state.results.components.items())):
            if name.startswith("fringe_tracking.") and isinstance(payload, Mapping):
                if piston_fast_bw_hz is None:
                    piston_fast_bw_hz = _optional_float(
                        payload.get("effective_common_fast_bandwidth_hz")
                    )
                if piston_opd_static_frac is None:
                    piston_opd_static_frac = _optional_float(
                        payload.get("effective_common_opd_static_variance_fraction")
                    )
                break
    piston_opd_static_val = (
        min(max(float(piston_opd_static_frac), 0.0), 1.0)
        if (piston_opd_static_frac is not None and math.isfinite(piston_opd_static_frac))
        else (
            float(_optional_float(bw_diag.get("piston_static_variance_fraction")) or 0.0)
        )
    )
    f_piston_for_cross = (
        float(piston_fast_bw_hz)
        if (piston_fast_bw_hz is not None and math.isfinite(piston_fast_bw_hz) and piston_fast_bw_hz > 0.0)
        else float(f_piston_hz)
    )
    weights_wl = np.asarray(detected_stellar_rate_by_wavelength_hz, dtype=np.float64)
    wl_sum = float(np.sum(weights_wl))
    if wl_sum <= 0.0 or not math.isfinite(wl_sum):
        return fallback_split
    weights_wl = weights_wl / wl_sum

    if arms is None:
        arm_weights = np.array([1.0], dtype=np.float64)
        n_arms = 1
        mc_u_stacks = [u_stack]
        mc_factors_list: list[NDArray[np.complex128] | None] = [None]
        stellar_fields_per_arm = [np.asarray(base_amplitudes, dtype=np.complex128)]
    else:
        arm_weights = np.asarray(arms.weights, dtype=np.float64)
        n_arms = int(arm_weights.size)
        if arms.arm_az_factors is not None:
            mc_u_stacks = [u_stack] * n_arms
            mc_factors_list = [arms.arm_az_factors[a] for a in range(n_arms)]
            stellar_fields_per_arm = [
                np.asarray(base_amplitudes, dtype=np.complex128)[
                    np.newaxis, np.newaxis, :
                ]
                * arms.arm_az_factors[a]
                for a in range(n_arms)
            ]
        else:
            mc_u_stacks = [
                u_stack * arms.factors[a].T[np.newaxis] for a in range(n_arms)
            ]
            mc_factors_list = [None] * n_arms
            stellar_fields_per_arm = [
                np.asarray(base_amplitudes, dtype=np.complex128)
            ] * n_arms
    if len(realized_floor_details) != n_arms:
        return fallback_split

    arm_share_wl_bw, arm_weights, arm_cond_rate_wl_bw = _chromatic_arm_rate_split(
        state, arms, detected_stellar_rate_by_wavelength_hz,
    )
    arm_wl_joint_bw = arm_share_wl_bw * weights_wl[np.newaxis, :]
    joint_sum_bw = float(np.sum(arm_wl_joint_bw))
    if joint_sum_bw > 0.0:
        arm_wl_joint_bw = arm_wl_joint_bw / joint_sum_bw

    shared_cov = _optional_matrix(sensitivity.get("shared_piston_opd_covariance_m2"))
    common_cov = _optional_matrix(sensitivity.get("common_piston_opd_covariance_m2"))
    static_piston_cov: NDArray[np.float64] | None = None
    if piston_opd_static_val > 0.0 and shared_cov is not None:
        static_piston_cov = piston_opd_static_val * (
            common_cov if common_cov is not None else shared_cov
        )
    has_fiber_split = shared_cov is not None and any(
        _arm_local_fiber_cov_for_arm(sensitivity, arm_idx) is not None
        for arm_idx in range(n_arms)
    )

    def _leg_variance(
        *,
        include_piston: bool,
        include_fiber: bool,
        include_amplitude: bool,
        include_common_local_cross: bool = True,
    ) -> float:
        leg_details = [
            _realized_spectro_floor_detail_for_stack(
                sensitivity=sensitivity,
                u_stack=mc_u_stacks[arm_idx],
                base_amplitudes=base_amplitudes,
                spectro_idx=spectro_idx,
                wavelengths_m=wavelengths_m,
                stellar_rate_weights=arm_cond_rate_wl_bw[arm_idx],
                n_dark_ports=params.n_dark_ports,
                n_spectro_ports=params.n_spectro_ports,
                arm_index=arm_idx,
                n_arms=n_arms,
                stellar_field_factors=mc_factors_list[arm_idx],
                include_piston=include_piston,
                include_fiber=include_fiber,
                include_amplitude=include_amplitude,
                include_fiber_phase_noise=False,
                include_common_local_cross=include_common_local_cross,
            )
            for arm_idx in range(n_arms)
        ]
        _, _, leg_rms = _combine_arm_realized_floors(leg_details, arm_weights)
        return 0.0 if leg_rms is None else float(leg_rms) ** 2

    v_fiber = (
        _leg_variance(
            include_piston=False,
            include_fiber=True,
            include_amplitude=False,
        )
        if has_fiber_split
        else 0.0
    )
    v_piston = _leg_variance(
        include_piston=True,
        include_fiber=False,
        include_amplitude=False,
    )
    raw_scint = _optional_array_or_scalar(
        sensitivity.get("scintillation_index_per_sub"), default=0.0,
    )
    has_scint = bool(np.any(np.asarray(raw_scint, dtype=np.float64) > 0.0))
    if has_scint:
        v_amp = _leg_variance(
            include_piston=False,
            include_fiber=False,
            include_amplitude=True,
        )
    else:
        v_amp = 0.0
    v_cross = 0.0
    if has_fiber_split:
        v_pf = _leg_variance(
            include_piston=True,
            include_fiber=True,
            include_amplitude=False,
            include_common_local_cross=False,
        )
        v_cross = max(v_pf - v_piston - v_fiber, 0.0)
    if v_amp > 0.0 and (
        f_amp_hz is None or not (math.isfinite(f_amp_hz) and f_amp_hz >= 0.0)
    ):
        return fallback_split
    f_amp_resolved = float(f_amp_hz) if (f_amp_hz is not None and f_amp_hz >= 0.0) else 0.0

    f_fiber_resolved = 0.0
    f_cross_resolved = 0.0
    if v_fiber > 0.0 or v_cross > 0.0:
        n_modes = int(base_amplitudes.size)
        mode_group_indices = _optional_index_array(
            sensitivity.get("realized_null_mode_group_indices"),
            n_modes=n_modes,
        )
        piston_diag = sensitivity.get("ao_piston_residual")
        ao_piston_scale = (
            float(piston_diag.get("ao_piston_scale", 1.0))
            if isinstance(piston_diag, Mapping)
            else 1.0
        )
        trim_shared_arms = bool(sensitivity.get("trim_shared_arms", False))
        if trim_shared_arms and n_arms > 1:
            d_comb = float(
                sum(
                    float(w) * float(d.get("bias_d", 0.0))
                    for w, d in zip(arm_weights, realized_floor_details, strict=True)
                )
            )
            bias_tot = float(
                sum(
                    float(w) * float(d.get("bias_leakage", 0.0))
                    for w, d in zip(arm_weights, realized_floor_details, strict=True)
                )
            )
            if d_comb > 0.0 and bias_tot > 0.0:
                bias_for_bw = tuple(
                    bias_tot * float(d.get("bias_d", 0.0)) / d_comb
                    for d in realized_floor_details
                )
            else:
                bias_for_bw = tuple(
                    float(d.get("bias_leakage", 0.0)) for d in realized_floor_details
                )
        else:
            bias_for_bw = tuple(
                float(d.get("bias_leakage", 0.0)) for d in realized_floor_details
            )
        chip_f_fiber, chip_f_cross = _fiber_effective_bandwidths_from_chip(
            state=state,
            unitary_stacks=np.stack(mc_u_stacks, axis=0),
            unitary_arm_weights=arm_weights,
            stellar_fields_per_arm=stellar_fields_per_arm,
            dark_indices=spectro_idx,
            wavelengths_m=wavelengths_m,
            wavelength_weights=weights_wl,
            arm_wl_weights=arm_wl_joint_bw,
            mode_group_indices=mode_group_indices,
            bias_leakage_per_arm=bias_for_bw,
            mc_per_arm=[d["mc_result"] for d in realized_floor_details],
            variance_scale=ao_piston_scale * ao_piston_scale,
            f_piston_hz=f_piston_for_cross,
            shared_piston_covariance_m2=shared_cov,
            static_piston_covariance_m2=static_piston_cov,
        )
        ft_fiber_opd_bw: float | None = None
        for name, payload in reversed(tuple(state.results.components.items())):
            if name.startswith("fringe_tracking.") and isinstance(payload, Mapping):
                ft_fiber_opd_bw = _optional_float(
                    payload.get("fiber_per_mode_bandwidth_hz")
                )
                break
        if chip_f_fiber is not None and math.isfinite(chip_f_fiber) and chip_f_fiber >= 0.0:
            f_fiber_resolved = float(chip_f_fiber)
        else:
            f_fiber_diag = _optional_float(bw_diag.get("f_fiber_hz"))
            if f_fiber_diag is None or not (math.isfinite(f_fiber_diag) and f_fiber_diag >= 0.0):
                f_fiber_diag = ft_fiber_opd_bw
            if f_fiber_diag is None or not (math.isfinite(f_fiber_diag) and f_fiber_diag >= 0.0):
                return fallback_split
            f_fiber_resolved = float(f_fiber_diag)
        if v_cross > 0.0:
            if chip_f_cross is not None and math.isfinite(chip_f_cross) and chip_f_cross >= 0.0:
                f_cross_resolved = float(chip_f_cross)
            else:
                f_fiber_lin_r = (
                    float(ft_fiber_opd_bw)
                    if (
                        ft_fiber_opd_bw is not None
                        and math.isfinite(ft_fiber_opd_bw)
                        and ft_fiber_opd_bw >= 0.0
                    )
                    else float(f_fiber_resolved)
                )
                f_cross_fast_r = f_piston_for_cross + f_fiber_lin_r
                if (
                    0.0 < piston_opd_static_val < 1.0
                    and f_fiber_lin_r > 0.0
                    and f_cross_fast_r > 0.0
                ):
                    f_cross_resolved = float(
                        1.0
                        / (
                            piston_opd_static_val / f_fiber_lin_r
                            + (1.0 - piston_opd_static_val) / f_cross_fast_r
                        )
                    )
                elif piston_opd_static_val >= 1.0 and f_fiber_lin_r > 0.0:
                    f_cross_resolved = float(f_fiber_lin_r)
                else:
                    f_cross_resolved = float(f_cross_fast_r)
    n_modes_bw = int(base_amplitudes.size)
    mode_group_idx_bw = _optional_index_array(
        sensitivity.get("realized_null_mode_group_indices"),
        n_modes=n_modes_bw,
    )
    bias_for_piston_s = tuple(
        float(d.get("bias_leakage", 0.0)) for d in realized_floor_details
    )
    piston_static_frac = _piston_dc_leakage_static_fraction(
        opd_static_fraction=piston_opd_static_val,
        unitary_stacks=np.stack(mc_u_stacks, axis=0),
        unitary_arm_weights=arm_weights,
        stellar_fields_per_arm=stellar_fields_per_arm,
        dark_indices=spectro_idx,
        wavelengths_m=wavelengths_m,
        wavelength_weights=weights_wl,
        arm_wl_weights=arm_wl_joint_bw,
        mode_group_indices=mode_group_idx_bw,
        bias_leakage_per_arm=bias_for_piston_s,
        mc_per_arm=[d["mc_result"] for d in realized_floor_details],
        shared_piston_covariance_m2=shared_cov,
        common_piston_covariance_m2=common_cov,
    )
    return split_systematic_bandwidth_hz(
        piston_leakage_variance=v_piston,
        amplitude_leakage_variance=v_amp,
        f_piston_hz=float(f_piston_hz),
        f_amp_hz=f_amp_resolved,
        fiber_leakage_variance=v_fiber,
        f_fiber_hz=f_fiber_resolved,
        cross_leakage_variance=v_cross,
        f_cross_hz=f_cross_resolved,
        piston_static_variance_fraction=piston_static_frac,
        piston_fast_bandwidth_hz=piston_fast_bw_hz,
    )


def _spectro_sky_rate_hz(
    state: SimulationState,
    detector: dict[str, Any],
    configured_rate_hz_per_port: float,
    *,
    u_stack: NDArray[np.complex128],
    spectro_idx: NDArray[np.intp],
) -> tuple[int, float, float, str]:
    """Return ``(n_pol_arms, sky per arm, sky per logical spectro port, source)``.

    Background stages and ``n_sky_background_hz`` give the sky per physical
    detector channel. A dual-pol pipeline feeds each logical spectro port
    from ``n_pol_arms`` PBS arms, each carrying that sky, while the spectro
    stellar and planet rates are arm totals; charge every arm, as
    ``performance.standard`` counts every dark channel.

    A background stage that publishes ``sky_rate_hz_per_input_mode`` gets
    its sky re-routed through the retuned chip ``u_stack``: the published
    spectro value is the all-output mean, but a retuned spectro row can add
    coherent splitter copies in phase (review 2026-11-07 Issue 11).
    """

    sky_per_arm_hz, source = _resolve_background_rate_hz_per_port(
        state=state,
        configured_rate_hz_per_port=configured_rate_hz_per_port,
        port_kind="spectro",
    )
    background = state.results.components.get(source)
    if isinstance(background, dict) and "sky_rate_hz_per_input_mode" in background:
        published_sky = float(background["sky_rate_hz_per_spectro_port"])
        additive_hz = float(
            background.get("background_rate_hz_per_spectro_port", published_sky)
        ) - published_sky
        sky_per_arm_hz = (
            _retuned_spectro_sky_per_arm_hz(state, background, u_stack, spectro_idx)
            + additive_hz
        )
        source = f"{source} routed through the retuned spectro rows"
    n_pol_arms = max(int(detector.get("n_pol_arms") or 1), 1)
    return n_pol_arms, sky_per_arm_hz, sky_per_arm_hz * n_pol_arms, source


def _retuned_spectro_sky_per_arm_hz(
    state: SimulationState,
    background: dict[str, Any],
    u_stack: NDArray[np.complex128],
    spectro_idx: NDArray[np.intp],
) -> float:
    """Diffuse sky per arm in one retuned spectro port.

    ``sum_w P_w mean_s sum_k |(U_char S)_{s,k}|^2``, where ``P_w`` is the
    sky per physical input per bin and ``S`` the splitter isometry, evaluated
    by the background stage's own ``_diffuse_port_routing`` with the retuned
    stack as the newest chip.
    """

    from nullsim.stages.background.nayra_sky import _latest_chip_transfer

    n_bins = int(u_stack.shape[2])
    retuned_payload: dict[str, Any] = {"u_stack": u_stack}
    prev_chip = _latest_chip_transfer(state)
    if prev_chip is not None:
        prev_payload = prev_chip[1]
        prev_per_arm = prev_payload.get("u_stack_per_arm")
        if prev_per_arm is not None:
            n_prev_arms = int(np.asarray(prev_per_arm).shape[0])
            retuned_payload["u_stack_per_arm"] = np.broadcast_to(
                u_stack[np.newaxis], (n_prev_arms, *u_stack.shape)
            )
        ref_idx = prev_payload.get("phase_reference_wavelength_index")
        if ref_idx is not None:
            retuned_payload["phase_reference_wavelength_index"] = int(ref_idx)
    elif state.field.amplitudes is not None:
        amp_arr = np.asarray(state.field.amplitudes)
        if amp_arr.ndim >= 3 and int(amp_arr.shape[2]) > 1:
            retuned_payload["u_stack_per_arm"] = np.broadcast_to(
                u_stack[np.newaxis], (int(amp_arr.shape[2]), *u_stack.shape)
            )
    retuned = replace(
        state,
        results=state.results.add_component(
            "chip.characterization_retune", retuned_payload,
        ),
    )
    routing = _diffuse_port_routing(retuned, n_bins)[0]
    spectro_share = np.mean(routing[spectro_idx], axis=0)
    return float(spectro_share @ _sky_per_input_per_bin_hz(background, n_bins))


def _sky_per_input_per_bin_hz(
    background: dict[str, Any],
    n_bins: int,
) -> NDArray[np.float64]:
    """Per-bin sky per physical input, recovered from the background payload.

    The stage publishes only the band sum, but its per-bin dark sky is that
    rate times the published dark-row routing share, so dividing recovers it.
    Without a usable dark share, spread the band sum evenly over the bins.
    """

    total_hz = float(background["sky_rate_hz_per_input_mode"])
    dark_per_bin = background.get("sky_rate_hz_per_bin")
    routing = background.get("sky_routing_fraction_per_port")
    dark_idx = background.get("sky_routing_dark_port_indices")
    if dark_per_bin is not None and routing is not None and dark_idx is not None:
        dark_share = np.mean(
            np.asarray(routing, dtype=np.float64)[np.asarray(dark_idx, dtype=np.intp)],
            axis=0,
        )
        dark_per_bin = np.asarray(dark_per_bin, dtype=np.float64)
        if dark_share.shape == dark_per_bin.shape == (n_bins,) and np.all(dark_share > 0.0):
            per_bin = dark_per_bin / dark_share
            if math.isclose(float(np.sum(per_bin)), total_hz, rel_tol=1.0e-9):
                return per_bin
    return np.full(n_bins, total_hz / n_bins, dtype=np.float64)


def _result_u_stack_or_build(
    *,
    result: Any,
    n_modes: int,
    wavelengths_m: NDArray[np.float64],
    wl_design_m: float,
    chromaticity: PhysicalMZIChromaticity | None = None,
) -> NDArray[np.complex128]:
    raw_stack = getattr(result, "optimal_u_stack", None)
    raw_wavelengths = getattr(result, "optimal_u_stack_wavelengths_m", None)
    if raw_stack is not None and raw_wavelengths is not None:
        stack = np.asarray(raw_stack, dtype=np.complex128)
        stack_wl = np.asarray(raw_wavelengths, dtype=np.float64)
        if stack.shape == (n_modes, n_modes, wavelengths_m.size) and np.allclose(
            stack_wl,
            wavelengths_m,
            rtol=0.0,
            atol=1.0e-15,
        ):
            return stack
    return build_unitary_stack_from_params(
        params=result.params,
        n_modes=n_modes,
        wavelengths_m=wavelengths_m,
        wl_design_m=wl_design_m,
        dac_bits=None,
        chromaticity=chromaticity,
    )


@dataclass(frozen=True)
class _ArmFactors:
    """Per-arm static fiber factors (and optional complex transport states),
    power-normalized per bin, with scalar and per-wavelength arm weights."""

    factors: NDArray[np.complex128]  # (n_arms, n_wl, n_modes)
    weights: NDArray[np.float64]  # (n_arms,), summing to one
    arm_az_factors: NDArray[np.complex128] | None = None  # (n_arms, n_az, n_wl, n_modes)
    weights_per_wl: NDArray[np.float64] | None = None  # (n_arms, n_wl), summing to one per wl


def _chromatic_arm_rate_split(
    state: SimulationState,
    arms: _ArmFactors | None,
    detected_stellar_rate_by_wavelength_hz: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[NDArray[np.float64]]]:
    """Return ``(arm_share_wl, arm_comb_weights, arm_cond_rate_wl)`` for chromatic arms."""

    from nullsim.stages._static_field import unitary_arm_weights_per_wavelength

    rates = np.asarray(detected_stellar_rate_by_wavelength_hz, dtype=np.float64)
    n_wl = int(rates.size)
    n_arms = len(arms.weights) if arms is not None else 1
    if arms is not None and arms.weights_per_wl is not None and arms.weights_per_wl.shape == (n_arms, n_wl):
        arm_share_wl = np.asarray(arms.weights_per_wl, dtype=np.float64).copy()
    elif n_arms > 1:
        arm_share_wl = unitary_arm_weights_per_wavelength(
            state,
            n_arms,
            n_wl,
            fallback_weights=arms.weights if arms is not None else None,
        )
    else:
        arm_share_wl = np.ones((1, n_wl), dtype=np.float64)
    arm_rate_wl = rates[np.newaxis, :] * arm_share_wl
    arm_rate_totals = np.sum(arm_rate_wl, axis=1)
    tot_rate = float(np.sum(arm_rate_totals))
    arm_comb_weights = (
        arm_rate_totals / tot_rate
        if tot_rate > 0.0
        else (arms.weights if arms is not None else np.ones(1, dtype=np.float64))
    )
    arm_cond_rate_wl = [
        (
            arm_rate_wl[a] / float(arm_comb_weights[a])
            if float(arm_comb_weights[a]) > 0.0
            else rates
        )
        for a in range(n_arms)
    ]
    return arm_share_wl, arm_comb_weights, arm_cond_rate_wl


def _transport_scales_for_characterization(
    *,
    state: SimulationState | None,
    sensitivity: Mapping[str, Any],
    base_amplitudes: NDArray[np.float64],
    n_wl: int,
) -> NDArray[np.complex128] | None:
    """Return complex per-(az, wl, mode) transport scales power-normalized over
    ``base_amplitudes``, or ``None`` when transport is uniform across modes."""

    n_modes = int(base_amplitudes.size)
    raw_3d = sensitivity.get("planet_transport_scales")
    raw_scales: NDArray[np.complex128] | None = None
    if raw_3d is not None:
        arr = np.asarray(raw_3d, dtype=np.complex128)
        if (
            arr.ndim == 3
            and arr.shape[0] > 0
            and arr.shape[1:] == (n_wl, n_modes)
            and np.all(np.isfinite(arr))
        ):
            raw_scales = arr
    if raw_scales is None:
        raw_1d = sensitivity.get("mode_transport_amplitude_scale")
        if raw_1d is not None:
            arr1 = np.asarray(raw_1d, dtype=np.float64)
            if arr1.shape == (n_modes,) and np.all(np.isfinite(arr1)) and np.all(arr1 >= 0.0):
                raw_scales = np.broadcast_to(
                    arr1.astype(np.complex128)[np.newaxis, np.newaxis, :],
                    (1, n_wl, n_modes),
                ).copy()
    if raw_scales is None and state is not None:
        from nullsim.stages._static_field import delay_line_complex_factors

        raw_scales = delay_line_complex_factors(
            state,
            n_modes=n_modes,
            n_wl=n_wl,
            design_index=None,
            require_field_applied=False,
        )
    if raw_scales is None:
        return None
    normed = power_normalized_factors(raw_scales, base_amplitudes)
    if np.allclose(normed, 1.0, rtol=1.0e-12, atol=1.0e-12):
        return None
    return normed


def _static_arm_factors(
    sensitivity: Mapping[str, Any],
    base_amplitudes: NDArray[np.float64],
    n_wl: int,
    *,
    state: SimulationState | None = None,
) -> _ArmFactors | None:
    """Per-arm static fiber factors and optional complex transport states.

    Each arm's factors are divided, per bin, by their power-weighted RMS
    over ``base_amplitudes``, so a factor rescales no power: the detected
    stellar rate already carries the field-applied fiber transmission, and
    sensitivity likewise normalizes each arm by its transported stellar
    power. The arms are separate chips whose powers add, so every leak is
    evaluated per arm and combined with the arm weights — including dual-PBS
    runs with no static fiber dispersion (unity factors, multi-arm weights).
    """

    n_modes = int(base_amplitudes.size)
    raw = sensitivity.get("static_field_factors")
    raw_weights = sensitivity.get("unitary_arm_weights")
    transport = _transport_scales_for_characterization(
        state=state,
        sensitivity=sensitivity,
        base_amplitudes=base_amplitudes,
        n_wl=n_wl,
    )
    if raw is not None:
        factors = np.asarray(raw, dtype=np.complex128)
        if factors.ndim != 3 or factors.shape[1:] != (n_wl, n_modes):
            raise ValueError(
                "characterization: sensitivity static_field_factors has shape "
                f"{factors.shape}; expected (n_arms, {n_wl}, {n_modes})."
            )
        norm_factors = power_normalized_factors(factors, base_amplitudes)
        n_arms = int(norm_factors.shape[0])
        weights = np.asarray(
            raw_weights if raw_weights is not None else np.ones(n_arms, dtype=np.float64),
            dtype=np.float64,
        )
        weights = weights / np.sum(weights)
    else:
        n_arms = 1
        weights = np.ones(1, dtype=np.float64)
        if raw_weights is not None:
            w_arr = np.asarray(raw_weights, dtype=np.float64)
            if (
                w_arr.ndim == 1
                and w_arr.size > 0
                and np.all(np.isfinite(w_arr))
                and np.all(w_arr >= 0.0)
                and float(np.sum(w_arr)) > 0.0
            ):
                n_arms = int(w_arr.size)
                weights = w_arr / float(np.sum(w_arr))
        if n_arms <= 1 and transport is None:
            return None
        norm_factors = np.ones((n_arms, n_wl, n_modes), dtype=np.complex128)

    arm_az_factors: NDArray[np.complex128] | None = None
    if transport is not None:
        n_az = int(transport.shape[0])
        arm_az_factors = np.empty((n_arms, n_az, n_wl, n_modes), dtype=np.complex128)
        for arm_idx in range(n_arms):
            prod = norm_factors[arm_idx][np.newaxis, :, :] * transport
            arm_az_factors[arm_idx] = power_normalized_factors(prod, base_amplitudes)

    weights_per_wl: NDArray[np.float64] | None = None
    if state is not None and n_arms > 1:
        from nullsim.stages._static_field import unitary_arm_weights_per_wavelength

        weights_per_wl = unitary_arm_weights_per_wavelength(
            state, n_arms, n_wl, fallback_weights=weights,
        )

    return _ArmFactors(
        factors=norm_factors,
        weights=weights,
        arm_az_factors=arm_az_factors,
        weights_per_wl=weights_per_wl,
    )


def _with_static_factor(
    field: NDArray[np.complex128],
    arms: _ArmFactors | None,
    wl_index: int,
) -> NDArray[np.complex128]:
    """Optimizer rows for one bin: the field rows of every arm (and transport
    azimuth state when present), stacked.

    Arm ``a`` and azimuth ``z`` contribute ``sqrt(w_{a,wl} / n_az) f_{a,z} * rows``.
    """

    if arms is None:
        return field
    rows = np.atleast_2d(field)
    bin_weights = (
        arms.weights_per_wl[:, wl_index]
        if arms.weights_per_wl is not None and wl_index < arms.weights_per_wl.shape[1]
        else arms.weights
    )
    if arms.arm_az_factors is not None:
        n_az = int(arms.arm_az_factors.shape[1])
        return np.concatenate([
            math.sqrt(max(float(weight), 0.0) / float(n_az)) * rows * arms.arm_az_factors[arm_idx, az_idx, wl_index]
            for arm_idx, weight in enumerate(bin_weights)
            for az_idx in range(n_az)
        ])
    return np.concatenate([
        math.sqrt(max(float(weight), 0.0)) * rows * arm_factor[wl_index]
        for weight, arm_factor in zip(bin_weights, arms.factors, strict=True)
    ])


def _resolved_disk_weighting(
    disk_weighting: Literal["equalized", "physical"] | None,
    disk_kernel_order: int,
) -> Literal["equalized", "physical"]:
    """Resolve optional ``disk_weighting`` against ``disk_kernel_order``.

    Defaults to ``"physical"`` for ``disk_kernel_order <= 1`` and
    ``"equalized"`` when Taylor derivative rows (``disk_kernel_order >= 2``)
    are requested without an explicit weighting override.
    """

    if disk_weighting is not None:
        return disk_weighting
    return "equalized" if int(disk_kernel_order) >= 2 else "physical"


def _tracker_field(
    base_amplitudes: NDArray[np.float64],
    arms: _ArmFactors | None,
    design_index: int,
) -> NDArray[np.complex128]:
    """On-axis fields for the tracker terms across all arms and delay states.

    Returns ``(n_modes,)`` without arm factors, ``(1, n_arms, n_modes)`` with
    static per-arm factors, or ``(n_az, n_arms, n_modes)`` when azimuth-resolved
    delay states are active. Each arm ``a`` is scaled by ``sqrt(w_a)`` so every
    delay state preserves full starlight power while keeping arms separately
    detected.
    """

    field = base_amplitudes.astype(np.complex128)
    if arms is None:
        return field
    if (
        arms.weights_per_wl is not None
        and arms.weights_per_wl.ndim == 2
        and design_index < arms.weights_per_wl.shape[1]
    ):
        arm_weights_at_design = np.asarray(
            arms.weights_per_wl[:, design_index], dtype=np.float64
        )
    else:
        arm_weights_at_design = np.asarray(arms.weights, dtype=np.float64)
    arm_scales = np.sqrt(np.maximum(arm_weights_at_design, 0.0))
    if arms.arm_az_factors is not None:
        factors_at_wl = arms.arm_az_factors[:, :, design_index, :]
        scaled = (
            factors_at_wl
            * arm_scales[:, np.newaxis, np.newaxis]
            * field[np.newaxis, np.newaxis, :]
        )
        return np.transpose(scaled, (1, 0, 2)).astype(np.complex128, copy=False)
    factors_at_wl = arms.factors[:, design_index, :]
    scaled = factors_at_wl * arm_scales[:, np.newaxis] * field[np.newaxis, :]
    return scaled[np.newaxis, :, :].astype(np.complex128, copy=False)


def _combine_arm_realized_floors(
    details: list[dict[str, Any]],
    weights: NDArray[np.float64],
) -> tuple[float, str, float | None]:
    """Combine per-arm retuned realized floors with paired MC samples and
    shared- or independent-actuator bias cross-variance."""

    floor = float(
        sum(float(w) * float(d["floor"]) for w, d in zip(weights, details, strict=True))
    )
    model = str(details[0]["model"])
    if any(d["var_mc"] is None for d in details):
        return floor, model, None
    if all(d["band_samples"] is not None for d in details):
        paired = sum(
            float(w) * np.asarray(d["band_samples"], dtype=np.float64)
            for w, d in zip(weights, details, strict=True)
        )
        var_mc_tot = float(np.mean(np.var(paired, axis=1)))
    else:
        rms_mc = sum(
            float(w) * math.sqrt(max(float(d["var_mc"]), 0.0))
            for w, d in zip(weights, details, strict=True)
        )
        var_mc_tot = float(rms_mc * rms_mc)
    if len(details) > 1 and bool(details[0].get("trim_shared_arms", False)):
        d_comb = float(
            sum(
                float(w) * float(d.get("bias_d", 0.0))
                for w, d in zip(weights, details, strict=True)
            )
        )
        bias_tot = float(
            sum(
                float(w) * float(d.get("bias_leakage", 0.0))
                for w, d in zip(weights, details, strict=True)
            )
        )
        if d_comb > 0.0 and bias_tot > 0.0:
            if all(d.get("bias_g") is not None for d in details):
                g_comb = sum(
                    float(w) * np.asarray(d["bias_g"], dtype=np.float64)
                    for w, d in zip(weights, details, strict=True)
                )
                s_comb = float(np.mean(np.sum(np.var(g_comb, axis=1), axis=1)))
            else:
                s_comb = float(
                    sum(
                        float(w) * math.sqrt(max(float(d.get("bias_s", 0.0)), 0.0))
                        for w, d in zip(weights, details, strict=True)
                    )
                ) ** 2
            cross_var_tot = 4.0 * bias_tot * s_comb / d_comb
        else:
            cross_var_tot = 0.0
    else:
        cross_var_tot = float(
            sum(
                (float(w) ** 2) * float(d["cross_var"])
                for w, d in zip(weights, details, strict=True)
            )
        )
    return floor, model, math.sqrt(max(var_mc_tot + cross_var_tot, 0.0))


_SCALAR_WEIGHT_ONLY_KEYS: frozenset[str] = frozenset(
    {"planet_rate_by_wavelength_hz"}
)


def _arm_combined_with_index(
    evaluate: Callable[[NDArray[np.complex128], int], dict[str, Any]],
    u_stack: NDArray[np.complex128],
    arms: _ArmFactors | None,
    *,
    key_weights: Mapping[str, NDArray[np.float64]] | None = None,
) -> dict[str, Any]:
    """Evaluate per arm with its index and combine paired MC leakage samples
    plus shared- or independent-actuator bias cross-variance."""

    if arms is None:
        raw = evaluate(u_stack, 0)
        out = {k: v for k, v in raw.items() if k != "realized_floor_detail"}
        details = [raw["realized_floor_detail"]]
        out["realized_floor"] = _combine_arm_realized_floors(
            details, np.array([1.0], dtype=np.float64),
        )
        out["realized_floor_details"] = details
        return out
    results = [
        evaluate(u_stack * arm_factor.T[np.newaxis], arm_index)
        for arm_index, arm_factor in enumerate(arms.factors)
    ]
    out = _weighted_combine(
        [{k: v for k, v in r.items() if k != "realized_floor_detail"} for r in results],
        arms.weights,
        per_wl_weights=arms.weights_per_wl,
        key_weights=key_weights,
    )
    details = [r["realized_floor_detail"] for r in results]
    out["realized_floor"] = _combine_arm_realized_floors(
        details,
        arms.weights,
    )
    out["realized_floor_details"] = details
    return out


def _weighted_combine(
    results: list[Any],
    weights: NDArray[np.float64],
    *,
    per_wl_weights: NDArray[np.float64] | None = None,
    key_weights: Mapping[str, NDArray[np.float64]] | None = None,
) -> Any:
    first = results[0]
    if isinstance(first, dict):
        combined_dict: dict[str, Any] = {}
        for key in first:
            override = key_weights.get(key) if key_weights is not None else None
            if override is not None:
                ov_arr = np.asarray(override, dtype=np.float64)
                combined_dict[key] = _weighted_combine(
                    [result[key] for result in results],
                    ov_arr if ov_arr.ndim == 1 else weights,
                    per_wl_weights=ov_arr if ov_arr.ndim == 2 else None,
                    key_weights=key_weights,
                )
            elif key in _SCALAR_WEIGHT_ONLY_KEYS:
                combined_dict[key] = _weighted_combine(
                    [result[key] for result in results],
                    weights,
                    per_wl_weights=None,
                    key_weights=key_weights,
                )
            else:
                combined_dict[key] = _weighted_combine(
                    [result[key] for result in results],
                    weights,
                    per_wl_weights=per_wl_weights,
                    key_weights=key_weights,
                )
        return combined_dict
    if isinstance(first, tuple):
        return tuple(
            _weighted_combine(
                list(parts),
                weights,
                per_wl_weights=per_wl_weights,
                key_weights=key_weights,
            )
            for parts in zip(*results, strict=True)
        )
    if first is None or isinstance(first, str):
        return first
    first_arr = np.asarray(first, dtype=np.float64)
    if (
        per_wl_weights is not None
        and first_arr.ndim == 1
        and per_wl_weights.ndim == 2
        and per_wl_weights.shape == (len(results), first_arr.size)
    ):
        combined = sum(
            per_wl_weights[idx] * np.asarray(result, dtype=np.float64)
            for idx, result in enumerate(results)
        )
    else:
        combined = sum(
            float(weight) * np.asarray(result, dtype=np.float64)
            for weight, result in zip(weights, results, strict=True)
        )
    return float(combined) if np.ndim(combined) == 0 else combined


def _wavelength_indices(
    *,
    source_wavelengths_m: NDArray[np.float64],
    target_wavelengths_m: NDArray[np.float64],
) -> NDArray[np.intp]:
    source = np.asarray(source_wavelengths_m, dtype=np.float64)
    target = np.asarray(target_wavelengths_m, dtype=np.float64)
    indices = np.empty(target.size, dtype=np.intp)
    for index, wavelength_m in enumerate(target):
        source_index = int(np.argmin(np.abs(source - float(wavelength_m))))
        if not np.isclose(
            source[source_index],
            float(wavelength_m),
            rtol=0.0,
            atol=1.0e-15,
        ):
            raise ValueError(
                "characterization.spectro broadband wavelengths must be a "
                "subset of the deployed wavelength stack."
            )
        indices[index] = source_index
    return indices


def _mkid_spectrograph_payload(
    *,
    params: SpectroCharacterization.Params,
    detector: dict[str, Any],
    planet_signal_rate_hz: float,
    leakage_rate_hz: float,
    wl_design_m: float,
    band_bandwidth_m: float,
    integration_time_s: float,
    null_instability: float,
    servo_bw_hz: float,
    sky_rate_hz_per_spectro_port: float,
    snr_limited_max_r: float,
    n_pol_arms: int = 1,
) -> tuple[float, dict[str, Any]]:
    mkid_r_ref = float(detector["resolving_power_ref"])
    mkid_lambda_ref_um = float(detector["lambda_ref_um"])
    mkid_r = float(
        mkid_resolving_power(
            np.array([wl_design_m * 1.0e6], dtype=np.float64),
            mkid_r_ref,
            mkid_lambda_ref_um,
        )[0]
    )
    n_ports = max(int(params.n_spectro_ports), 1)
    n_arms = max(int(n_pol_arms), 1)
    mkid_snr_per_bin = per_bin_snr(
        planet_rate_total_hz=planet_signal_rate_hz,
        leakage_rate_total_hz=leakage_rate_hz,
        spectro_throughput=1.0,
        band_lambda_m=wl_design_m,
        band_bandwidth_m=band_bandwidth_m,
        resolving_power=mkid_r,
        integration_time_s=integration_time_s,
        dark_rate_hz_per_pixel=params.n_dark_count_hz * n_arms,
        n_spectro_pixels=int(params.n_spectro_pixels) * n_ports,
        pixels_per_resolution_element=1,
        null_instability=null_instability,
        servo_bandwidth_hz=servo_bw_hz,
        sky_rate_hz_per_spectro_port=sky_rate_hz_per_spectro_port * n_ports,
        leakage_drift_fraction=params.leakage_drift_fraction,
        leakage_drift_correlation_time_s=params.leakage_drift_correlation_time_s,
    )
    achievable_max_r = (
        min(float(snr_limited_max_r), mkid_r) if snr_limited_max_r > 0.0 else 0.0
    )
    # The current flat-spectrum MKID model yields one representative bin SNR.
    return achievable_max_r, {
        "spectrograph": "mkid",
        "mkid_snr_model": (
            "representative flat-spectrum bin using total band planet/leakage "
            "rates; does not propagate an MKID energy-response matrix"
        ),
        "max_spectral_resolution_snr_limited": float(snr_limited_max_r),
        "mkid_resolving_power": mkid_r,
        "mkid_resolving_power_ref": mkid_r_ref,
        "mkid_lambda_ref_um": mkid_lambda_ref_um,
        "mkid_pixels_per_resolution_element": 1,
        # Per-bin detector dark exactly as per_bin_snr charges it above
        # (dark_rate_hz_per_pixel * n_pol_arms * n_spectro_pixels * n_spectro_ports).
        "mkid_n_spectro_pixels": int(params.n_spectro_pixels),
        "mkid_dark_rate_hz_per_bin_total": float(
            params.n_dark_count_hz * n_arms * int(params.n_spectro_pixels) * n_ports
        ),
        "mkid_snr_per_bin": float(mkid_snr_per_bin),
        "mkid_min_snr_per_bin": float(mkid_snr_per_bin),
    }


def _awg_spectrograph_payload(
    *,
    params: SpectroCharacterization.Params,
    planet_signal_rate_hz: float,
    leakage_rate_hz: float,
    wl_design_m: float,
    band_bandwidth_m: float,
    integration_time_s: float,
    null_instability: float,
    servo_bw_hz: float,
    sky_rate_hz_per_spectro_port: float,
    snr_limited_max_r: float,
    n_pol_arms: int = 1,
) -> tuple[float, dict[str, Any]]:
    awg_resolving_power = (
        float(params.awg_resolving_power)
        if params.awg_resolving_power is not None
        else _DEFAULT_AWG_RESOLVING_POWER
    )
    n_arms = max(int(n_pol_arms), 1)
    awg = awg_spectrum(
        planet_rate_total_hz=planet_signal_rate_hz,
        leakage_rate_total_hz=leakage_rate_hz,
        sky_rate_total_hz=(sky_rate_hz_per_spectro_port * params.n_spectro_ports),
        throughput=params.awg_throughput,
        resolving_power=awg_resolving_power,
        band_lambda_m=wl_design_m,
        band_bandwidth_m=band_bandwidth_m,
        integration_time_s=integration_time_s,
        dark_rate_hz_per_pixel=params.n_dark_count_hz * n_arms,
        n_detector_pixels_per_bin=(
            params.n_spectro_pixels * params.n_spectro_ports
        ),
        free_spectral_range_fraction=params.awg_free_spectral_range_fraction,
        order=params.awg_order,
        pixels_per_resolution_element=params.awg_pixels_per_resolution_element,
        null_instability=null_instability,
        servo_bandwidth_hz=servo_bw_hz,
        leakage_drift_fraction=params.leakage_drift_fraction,
        leakage_drift_correlation_time_s=params.leakage_drift_correlation_time_s,
    )
    awg_payload = _awg_payload(awg)
    return float(snr_limited_max_r), {
        "spectrograph": "awg",
        "max_spectral_resolution_snr_limited": float(snr_limited_max_r),
        "awg_resolving_power": float(awg.resolving_power),
        "awg_n_bins": int(awg.n_bins),
        "awg_min_snr_per_bin": float(awg_payload["min_snr_per_bin"]),
        "awg_mean_snr_per_bin": float(awg_payload["mean_snr_per_bin"]),
        "awg_total_planet_rate_hz": float(awg_payload["total_planet_rate_hz"]),
        "awg_total_leakage_rate_hz": float(awg_payload["total_leakage_rate_hz"]),
        "awg_total_sky_rate_hz": float(awg_payload["total_sky_rate_hz"]),
        "awg": awg_payload,
    }


def _find_sensitivity_component(state: SimulationState) -> tuple[str, dict[str, Any]]:
    # Newest first: the component the latest upstream stage produced wins
    # (review 2026-11-07 Issue 25).
    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith(_SENSITIVITY_PREFIX) or not isinstance(payload, dict):
            continue
        required = {
            "coupling_per_sub",
            "sub_areas_m2",
            "sub_diameters_m",
            "effective_null_with_disk",
            "wavelengths_m",
        }
        if required.issubset(payload):
            return name, payload
    raise ValueError(
        "characterization.spectro requires an upstream "
        "sensitivity.detection_curve component. Add the sensitivity stage before "
        "characterization so the spectro calculation reuses the same physical "
        "coupling, disk-floor, and realized-null budget."
    )


def _find_mkid_detector_component(
    state: SimulationState,
) -> tuple[str, dict[str, Any]]:
    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("detector.mkid") or not isinstance(payload, dict):
            continue
        required_base = {"port_rates", "port_labels", "integration_time_s"}
        if not required_base.issubset(payload):
            continue
        # The newest MKID is the deployed detector; an older R-enabled one
        # must not stand in for it.
        if (
            payload.get("resolving_power_ref") is None
            or payload.get("lambda_ref_um") is None
        ):
            raise ValueError(
                'characterization.spectro with spectrograph="mkid" requires the '
                f"upstream MKID detector component {name!r} to be R-enabled. "
                "Set detector.mkid resolving_power_ref and lambda_ref_um."
            )
        return name, payload
    raise ValueError(
        'characterization.spectro with spectrograph="mkid" requires an '
        "upstream detector.mkid stage with resolving_power_ref and lambda_ref_um."
    )


def _require_positions(
    state: SimulationState,
    n_modes: int,
) -> NDArray[np.float64]:
    if state.geometry.aperture_positions_pupil_m is None:
        raise ValueError(
            "characterization.spectro requires geometry.aperture_positions_pupil_m."
        )
    positions = np.asarray(state.geometry.aperture_positions_pupil_m, dtype=np.float64)
    if positions.shape != (n_modes, 2):
        raise ValueError(
            "characterization.spectro aperture_positions_pupil_m has shape "
            f"{positions.shape}; expected ({n_modes}, 2)."
        )
    # Project onto the sky plane so the known-position planet phase rows
    # foreshorten correctly off-zenith (inter-telescope component only when
    # per-mode origins are published; review 2026-06-10 Issue 20).
    return project_aperture_positions_for_pointing(
        positions,
        altitude_deg=state.scene.altitude_deg,
        azimuth_deg=state.scene.azimuth_deg,
        aperture_origins_m=mode_origin_positions_m(state.geometry, n_modes),
    )


def _payload_array(
    payload: dict[str, Any],
    key: str,
    n_modes: int,
    *,
    dtype: Any,
) -> NDArray[Any]:
    array = np.asarray(payload[key], dtype=dtype)
    if array.shape != (n_modes,):
        raise ValueError(
            f"characterization.spectro sensitivity payload {key!r} has shape "
            f"{array.shape}; expected ({n_modes},)."
        )
    return array


def _resolve_wavelengths_m(
    state: SimulationState,
    sensitivity: dict[str, Any],
) -> NDArray[np.float64]:
    if "wavelengths_m" in sensitivity:
        wavelengths = np.asarray(sensitivity["wavelengths_m"], dtype=np.float64)
    elif state.field.wavelength_grid_um:
        wavelengths = (
            np.asarray(state.field.wavelength_grid_um, dtype=np.float64) * 1e-6
        )
    else:
        raise ValueError("characterization.spectro requires a wavelength grid.")
    if wavelengths.ndim != 1 or wavelengths.size == 0:
        raise ValueError("characterization.spectro wavelength grid must be 1-D.")
    return wavelengths


def _characterization_wavelength_grid(
    wavelengths_m: NDArray[np.float64],
    n_wavelengths: int,
    *,
    center_wavelength_m: float | None = None,
) -> NDArray[np.float64]:
    wavelengths = np.asarray(wavelengths_m, dtype=np.float64)
    if wavelengths.ndim != 1 or wavelengths.size == 0:
        raise ValueError("characterization wavelength grid must be a non-empty 1-D array.")
    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    if center_wavelength_m is None:
        preferred_index = int(wavelengths.size // 2)
    else:
        preferred_index = int(
            np.argmin(np.abs(wavelengths - float(center_wavelength_m))),
        )
    if n_wavelengths <= 1 or wavelengths.size == 1:
        return np.array([float(wavelengths[preferred_index])])
    if int(n_wavelengths) >= wavelengths.size:
        return wavelengths.astype(np.float64, copy=True)
    indices = np.rint(
        np.linspace(0, wavelengths.size - 1, int(n_wavelengths)),
    ).astype(np.intp)
    indices = np.unique(indices)
    if preferred_index not in set(int(index) for index in indices):
        replace_at = int(np.argmin(np.abs(indices - preferred_index)))
        indices[replace_at] = preferred_index
        indices = np.unique(indices)
    return wavelengths[indices].astype(np.float64, copy=True)


def _require_scene_float(value: float | None, name: str) -> float:
    if value is None:
        raise ValueError(f"characterization.spectro requires {name}.")
    return float(value)


def _port_indices(
    params: SpectroCharacterization.Params,
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp]]:
    bright = np.arange(0, params.n_bright_ports, dtype=np.intp)
    dark = np.arange(
        params.n_bright_ports,
        params.n_bright_ports + params.n_dark_ports,
        dtype=np.intp,
    )
    spectro = np.arange(
        params.n_bright_ports + params.n_dark_ports,
        params.n_modes,
        dtype=np.intp,
    )
    return bright, dark, spectro


def _realized_spectro_floor(
    *,
    sensitivity: dict[str, Any],
    n_dark_ports: int,
    n_spectro_ports: int,
) -> float:
    """Return the upstream dynamic/systematic floor assigned to spectro ports.

    The characterization chip computes its own static stellar leakage
    (on-axis for an unresolved star, finite-disk integrated for a resolved
    star). Do not reuse ``effective_null_with_disk`` directly here: that
    scalar already includes the detection chip's static ideal/disk terms,
    which would double count stellar leakage after retuning.
    """

    realized_null = _optional_float(sensitivity.get("realized_null_depth"))
    ideal_null = _optional_float(sensitivity.get("ideal_chip_null_depth"))
    disk_floor = _optional_float(sensitivity.get("disk_null_floor")) or 0.0
    effective_null = _optional_float(sensitivity.get("effective_null_with_disk"))

    if realized_null is None:
        if effective_null is None:
            raise ValueError(
                "characterization.spectro requires sensitivity realized_null_depth "
                "or effective_null_with_disk."
            )
        dynamic_floor = max(effective_null - disk_floor, 0.0)
        realized_null_for_extra = dynamic_floor
    elif ideal_null is None:
        dynamic_floor = max(realized_null, 0.0)
        realized_null_for_extra = realized_null
    else:
        dynamic_floor = max(realized_null - ideal_null, 0.0)
        realized_null_for_extra = realized_null

    # Preserve explicit calibration/override floors that lift the effective
    # null above the physical realized+disk budget, while still removing the
    # detection chip's static disk contribution before retuned-chip leakage
    # is added below.
    if effective_null is not None:
        override_extra = max(
            effective_null - disk_floor - realized_null_for_extra,
            0.0,
        )
        dynamic_floor += override_extra

    # ``sensitivity.detection_curve`` reports realized leakage summed over
    # its dark-port set; spectro ports are not included in that upstream total.
    null_port_count = max(int(n_dark_ports), 1)
    spectro_port_count = max(int(n_spectro_ports), 0)
    return float(dynamic_floor * spectro_port_count / null_port_count)


def _realized_spectro_floor_detail_for_stack(
    *,
    sensitivity: dict[str, Any],
    u_stack: NDArray[np.complex128],
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    stellar_rate_weights: NDArray[np.float64],
    n_dark_ports: int,
    n_spectro_ports: int,
    arm_index: int = 0,
    n_arms: int = 1,
    stellar_field_factors: NDArray[np.complex128] | None = None,
    include_piston: bool = True,
    include_fiber: bool = True,
    include_amplitude: bool = True,
    include_fiber_phase_noise: bool = True,
    include_common_local_cross: bool = True,
) -> dict[str, Any]:
    """Return per-arm retuned dynamic floor detail for exact multi-arm combination."""

    retuned = _retuned_spectro_dynamic_floor(
        sensitivity=sensitivity,
        u_stack=u_stack,
        base_amplitudes=base_amplitudes,
        spectro_idx=spectro_idx,
        wavelengths_m=wavelengths_m,
        stellar_rate_weights=stellar_rate_weights,
        arm_index=arm_index,
        n_arms=n_arms,
        stellar_field_factors=stellar_field_factors,
        include_piston=include_piston,
        include_fiber=include_fiber,
        include_amplitude=include_amplitude,
        include_fiber_phase_noise=include_fiber_phase_noise,
        include_common_local_cross=include_common_local_cross,
    )
    override_extra = _spectro_override_extra(
        sensitivity=sensitivity,
        n_dark_ports=n_dark_ports,
        n_spectro_ports=n_spectro_ports,
    )
    if retuned is not None:
        retuned_floor, var_mc, mc_result, band_samples = retuned
        bias_leakage = _spectro_bias_leakage(
            sensitivity=sensitivity,
            n_dark_ports=n_dark_ports,
            n_spectro_ports=n_spectro_ports,
            arm_index=arm_index,
        )
        bias_s = 0.0
        bias_d = 0.0
        bias_g: NDArray[np.float64] | None = None
        if mc_result is None:
            cross_var = 0.0
        else:
            norm_weights = (
                np.asarray(stellar_rate_weights, dtype=np.float64)
                / float(np.sum(stellar_rate_weights))
            )
            bias_s, bias_d = bias_cross_moments(mc_result, norm_weights)
            cross_var = (
                4.0 * float(bias_leakage) * bias_s / bias_d
                if bias_leakage > 0.0 and bias_d > 0.0
                else 0.0
            )
            dev = mc_result.dark_field_deviations
            resp = mc_result.bias_dark_response
            if dev is not None and resp is not None:
                n_az_r = int(mc_result.n_azimuths)
                n_wl_r, n_samp_r, n_dk_r = dev.shape
                per_az_r = dev.reshape(
                    n_wl_r, n_az_r, n_samp_r // n_az_r, n_dk_r,
                )
                bias_g = np.einsum(
                    "l,aldk,lard->ark",
                    norm_weights,
                    resp.conj(),
                    per_az_r,
                ).imag
        return {
            "floor": float(retuned_floor + override_extra),
            "model": (
                "retuned spectro unitary realized-null MC using the upstream "
                "piston/scintillation covariance, with detection-mode static "
                "terms removed; photon-weighted over the band"
            ),
            "var_mc": float(var_mc),
            "cross_var": float(cross_var),
            "band_samples": band_samples,
            "bias_s": float(bias_s),
            "bias_d": float(bias_d),
            "bias_g": bias_g,
            "bias_leakage": float(bias_leakage),
            "trim_shared_arms": bool(sensitivity.get("trim_shared_arms", False)),
            "mc_result": mc_result,
        }
    return {
        "floor": _realized_spectro_floor(
            sensitivity=sensitivity,
            n_dark_ports=n_dark_ports,
            n_spectro_ports=n_spectro_ports,
        ),
        "model": (
            "legacy upstream realized dynamic floor after removing detection-chip "
            "static terms, assigned to retuned spectro ports in proportion to "
            "their share of the detection dark-port set"
        ),
        "var_mc": None,
        "cross_var": 0.0,
        "band_samples": None,
        "mc_result": None,
    }


def _realized_spectro_floor_for_stack(
    *,
    sensitivity: dict[str, Any],
    u_stack: NDArray[np.complex128],
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    stellar_rate_weights: NDArray[np.float64],
    n_dark_ports: int,
    n_spectro_ports: int,
) -> tuple[float, str, float | None]:
    """Return dynamic spectro leakage for the retuned characterization chip.

    Returns ``(floor, model, leak_rms)``. ``leak_rms`` is the RMS of the
    photon-weighted band leakage fraction of the retuned spectro ports, or
    ``None`` on the legacy path where the retuned MC cannot run.
    """

    detail = _realized_spectro_floor_detail_for_stack(
        sensitivity=sensitivity,
        u_stack=u_stack,
        base_amplitudes=base_amplitudes,
        spectro_idx=spectro_idx,
        wavelengths_m=wavelengths_m,
        stellar_rate_weights=stellar_rate_weights,
        n_dark_ports=n_dark_ports,
        n_spectro_ports=n_spectro_ports,
    )
    return _combine_arm_realized_floors([detail], np.array([1.0], dtype=np.float64))


def _spectro_null_instability(
    *,
    sensitivity: dict[str, Any],
    leak_rms: float | None,
    leak_fraction: float,
) -> tuple[float, str]:
    """Return the spectro port's leakage CV used as characterization epsilon.

    The CV is the retuned port's band-leakage RMS over its total (static plus
    dynamic) leak fraction, so ``eps * leakage_rate`` is the leakage-rate
    fluctuation in the same normalization as the rates. Without the retuned
    MC, fall back to the detection chip's published CV.
    """

    if leak_rms is None:
        return (
            float(sensitivity.get("null_instability", 0.0)),
            "sensitivity.detection_curve null_instability (retuned MC unavailable)",
        )
    cv = leak_rms / leak_fraction if leak_fraction > 0.0 else 0.0
    return float(cv), "retuned spectro port band-leakage RMS / spectro_leak_fraction"


def _arm_local_fiber_cov_for_arm(
    sensitivity: Mapping[str, Any],
    arm_index: int,
) -> NDArray[np.float64] | None:
    """Return the per-arm fiber covariance when published, else the shared 2D matrix."""

    per_arm = sensitivity.get("arm_local_fiber_opd_covariance_m2_per_arm")
    if per_arm is not None:
        arr = np.asarray(per_arm, dtype=np.float64)
        if arr.ndim == 3 and 0 <= int(arm_index) < arr.shape[0] and arr.shape[1] == arr.shape[2]:
            return np.asarray(arr[int(arm_index)], dtype=np.float64)
    return _optional_matrix(sensitivity.get("arm_local_fiber_opd_covariance_m2"))


def _mc_piston_opd_covariance_m2(
    sensitivity: dict[str, Any],
    n_modes: int,
    *,
    arm_index: int = 0,
) -> NDArray[np.float64] | None:
    """Per-mode piston covariance the retuned realized-floor MC draws from.

    ``None`` when that MC does not run, so planet and stellar leakage see the
    same piston (or none).
    """

    n_per_az = _optional_int(sensitivity.get("n_realizations_per_azimuth"))
    if n_per_az is None or n_per_az <= 0:
        return None
    shared_cov = _optional_matrix(sensitivity.get("shared_piston_opd_covariance_m2"))
    arm_local_cov = _arm_local_fiber_cov_for_arm(sensitivity, arm_index)
    joint_total = _optional_matrix(
        sensitivity.get("total_piston_opd_covariance_m2_joint")
    )
    n_phys_ref = (
        int(shared_cov.shape[0])
        if shared_cov is not None
        else (int(arm_local_cov.shape[0]) if arm_local_cov is not None else 0)
    )
    if (
        joint_total is not None
        and n_phys_ref > 0
        and joint_total.shape[0] % n_phys_ref == 0
        and (int(arm_index) + 1) * n_phys_ref <= joint_total.shape[0]
    ):
        sl_a = slice(int(arm_index) * n_phys_ref, (int(arm_index) + 1) * n_phys_ref)
        blk = joint_total[sl_a, sl_a]
        total_cov = 0.5 * (blk + blk.T)
    elif (
        shared_cov is not None
        and arm_local_cov is not None
        and shared_cov.shape == arm_local_cov.shape
    ):
        total_cov = shared_cov + arm_local_cov
    else:
        total_cov = _optional_matrix(sensitivity.get("ao_piston_opd_covariance_m2"))
    return mode_piston_opd_covariance_m2(
        n_modes=n_modes,
        opd_rms_per_sub_m=_optional_array_or_scalar(
            sensitivity.get("ao_piston_opd_rms_per_sub_m"), default=0.0,
        ),
        opd_covariance_m2=total_cov,
        mode_group_indices=_optional_index_array(
            sensitivity.get("realized_null_mode_group_indices"), n_modes=n_modes,
        ),
    )


def _retuned_spectro_dynamic_floor(
    *,
    sensitivity: dict[str, Any],
    u_stack: NDArray[np.complex128],
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    stellar_rate_weights: NDArray[np.float64],
    arm_index: int = 0,
    n_arms: int = 1,
    stellar_field_factors: NDArray[np.complex128] | None = None,
    include_piston: bool = True,
    include_fiber: bool = True,
    include_amplitude: bool = True,
    include_fiber_phase_noise: bool = True,
    include_common_local_cross: bool = True,
) -> tuple[float, float, Any, NDArray[np.float64] | None] | None:
    """Return the retuned port's band leakage statistics.

    Returns ``(floor, var_mc, mc, band_samples)``. Both use per-realization
    band leakage ``L_r = sum_k w_k N_kr`` with ``w`` the normalized detected
    stellar rate per bin: the floor is ``E[L] - L_static`` and ``var_mc`` the
    within-azimuth variance of ``L_r``. ``mc`` is the MC result with its
    dark fields, which sets the bias cross term (``None`` when the MC is
    disabled). Shared atmospheric/AO disturbances use ``mc_seed`` while
    post-PBS arm-local fiber disturbances use a per-arm seed.
    """

    n_per_az = _optional_int(sensitivity.get("n_realizations_per_azimuth"))
    if n_per_az is None:
        return None

    n_modes = int(base_amplitudes.size)
    shared_covariance = _optional_matrix(
        sensitivity.get("shared_piston_opd_covariance_m2")
    )
    arm_local_covariance = _arm_local_fiber_cov_for_arm(sensitivity, arm_index)
    if shared_covariance is not None and arm_local_covariance is not None:
        piston_covariance = shared_covariance if include_piston else None
        arm_local_covariance = arm_local_covariance if include_fiber else None
    else:
        piston_covariance = (
            _optional_matrix(sensitivity.get("ao_piston_opd_covariance_m2"))
            if include_piston
            else None
        )
        arm_local_covariance = None
    piston_rms = (
        _optional_array_or_scalar(
            sensitivity.get("ao_piston_opd_rms_per_sub_m"),
            default=0.0,
        )
        if include_piston
        else 0.0
    )
    mode_group_indices = _optional_index_array(
        sensitivity.get("realized_null_mode_group_indices"),
        n_modes=n_modes,
    )
    scintillation = (
        _optional_array_or_scalar(
            sensitivity.get("scintillation_index_per_sub"), default=0.0,
        )
        if include_amplitude
        else 0.0
    )
    fiber_phase_rms = (
        float(_optional_float(sensitivity.get("fiber_phase_noise_rms_rad")) or 0.0)
        if include_fiber_phase_noise
        else 0.0
    )
    base_seed = _optional_int(sensitivity.get("mc_seed"))
    arm_local_seed = (
        None
        if (base_seed is None or (n_arms <= 1 and arm_local_covariance is None))
        else int(base_seed) + 1_000_003 * (int(arm_index) + 1)
    )
    if stellar_field_factors is not None:
        stellar_field_mc = (
            np.asarray(base_amplitudes, dtype=np.complex128)[np.newaxis, np.newaxis, :]
            * np.asarray(stellar_field_factors, dtype=np.complex128)
        )
    else:
        stellar_field_mc = np.asarray(base_amplitudes, dtype=np.complex128)

    arm_local_draws_m: NDArray[np.float64] | None = None
    joint_seed_offset = 7_919_003
    total_joint_cov = _optional_matrix(
        sensitivity.get("total_piston_opd_covariance_m2_joint")
    )
    joint_cov = _optional_matrix(
        sensitivity.get("arm_local_fiber_opd_covariance_m2_joint")
    )
    if (
        include_common_local_cross
        and include_piston
        and include_fiber
        and arm_local_covariance is not None
        and total_joint_cov is not None
        and n_per_az > 0
        and base_seed is not None
        and total_joint_cov.shape[0] % max(n_arms, 1) == 0
    ):
        n_phys_j = total_joint_cov.shape[0] // max(n_arms, 1)
        n_az_mc = int(stellar_field_mc.shape[0]) if stellar_field_mc.ndim in (2, 3) else 1
        joint_draws = draw_correlated_opd_realizations(
            total_joint_cov,
            n_azimuths=n_az_mc,
            n_per_az=n_per_az,
            seed=int(base_seed) + joint_seed_offset,
        )
        arm_local_draws_m = joint_draws[
            :, :, int(arm_index) * n_phys_j : (int(arm_index) + 1) * n_phys_j
        ]
        piston_covariance = None
        piston_rms = 0.0
        arm_local_covariance = None
    elif (
        include_fiber
        and arm_local_covariance is not None
        and joint_cov is not None
        and n_arms > 1
        and n_per_az > 0
        and base_seed is not None
        and joint_cov.shape[0] % n_arms == 0
    ):
        n_phys_j = joint_cov.shape[0] // n_arms
        n_az_mc = int(stellar_field_mc.shape[0]) if stellar_field_mc.ndim in (2, 3) else 1
        joint_draws = draw_correlated_opd_realizations(
            joint_cov,
            n_azimuths=n_az_mc,
            n_per_az=n_per_az,
            seed=int(base_seed) + joint_seed_offset,
        )
        arm_local_draws_m = joint_draws[
            :, :, int(arm_index) * n_phys_j : (int(arm_index) + 1) * n_phys_j
        ]
        arm_local_covariance = None

    def run_mc(scintillation_index_per_sub: Any) -> Any:
        return realized_null_depth_mc(
            return_dark_fields=True,
            u_stack=np.asarray(u_stack, dtype=np.complex128),
            stellar_field=stellar_field_mc,
            dark_indices=np.asarray(spectro_idx, dtype=np.intp),
            ao_piston_opd_rms_per_sub_m=piston_rms,
            ao_piston_opd_covariance_m2=piston_covariance,
            arm_local_piston_covariance_m2=arm_local_covariance,
            arm_local_piston_draws_m=arm_local_draws_m,
            arm_local_seed=arm_local_seed,
            wavelengths_m=np.asarray(wavelengths_m, dtype=np.float64),
            n_realizations_per_azimuth=n_per_az,
            seed=base_seed,
            scintillation_index_per_sub=scintillation_index_per_sub,
            mode_group_indices=mode_group_indices,
            fiber_phase_noise_rms_rad=fiber_phase_rms,
        )

    mc = run_mc(scintillation)
    if mc.samples_by_wavelength is None:  # MC disabled: no dynamic term
        return 0.0, 0.0, None, None
    weights = np.asarray(stellar_rate_weights, dtype=np.float64)
    weights = weights / np.sum(weights)
    if stellar_field_mc.ndim == 3:
        out_3d = np.einsum("pmk,akm->akp", u_stack, stellar_field_mc)
        pwr_3d = np.abs(out_3d) ** 2
        ideal_per_wl = np.mean(
            np.sum(pwr_3d[:, :, spectro_idx], axis=2) / np.sum(pwr_3d, axis=2),
            axis=0,
        )
        ideal_band = float(weights @ ideal_per_wl)
    else:
        out = np.einsum("pmk,m->kp", u_stack, stellar_field_mc)
        power = np.abs(out) ** 2
        ideal_band = float(
            weights @ (np.sum(power[:, spectro_idx], axis=1) / np.sum(power, axis=1))
        )

    def band_stats(result: Any) -> tuple[float, float, NDArray[np.float64]]:
        samples = result.samples_by_wavelength.reshape(
            wavelengths_m.size, result.n_azimuths, result.n_realizations_per_azimuth,
        )
        band_leak = np.einsum("k,kar->ar", weights, samples)
        dynamic = max(float(np.mean(band_leak)) - ideal_band, 0.0)
        return dynamic, float(np.mean(np.var(band_leak, axis=1))), band_leak

    floor, var_mc, band_samples = band_stats(mc)
    return floor, var_mc, mc, band_samples


def _spectro_override_extra(
    *,
    sensitivity: dict[str, Any],
    n_dark_ports: int,
    n_spectro_ports: int,
) -> float:
    override_extra = _detection_floor_override_extra(sensitivity)
    if override_extra <= 0.0:
        return 0.0
    null_port_count = max(int(n_dark_ports), 1)
    spectro_port_count = max(int(n_spectro_ports), 0)
    return float(override_extra * spectro_port_count / null_port_count)


def _spectro_bias_leakage(
    *,
    sensitivity: dict[str, Any],
    n_dark_ports: int,
    n_spectro_ports: int,
    arm_index: int | None = None,
) -> float:
    """Spectro ports' share of the setpoint-residual plus dither leakage."""

    per_arm = sensitivity.get("bias_leakage_per_arm")
    if (
        arm_index is not None
        and isinstance(per_arm, (list, tuple, np.ndarray))
        and 0 <= int(arm_index) < len(per_arm)
    ):
        bias = float(per_arm[int(arm_index)])
    else:
        bias = float(_optional_float(sensitivity.get("null_setpoint_leakage")) or 0.0) + float(
            _optional_float(sensitivity.get("setpoint_dither_leakage")) or 0.0
        )
    return bias * max(int(n_spectro_ports), 0) / max(int(n_dark_ports), 1)


def _detection_floor_override_extra(sensitivity: dict[str, Any]) -> float:
    realized_null = _optional_float(sensitivity.get("realized_null_depth"))
    disk_floor = _optional_float(sensitivity.get("disk_null_floor")) or 0.0
    effective_null = _optional_float(sensitivity.get("effective_null_with_disk"))
    if effective_null is None or realized_null is None:
        return 0.0
    return max(effective_null - disk_floor - realized_null, 0.0)


def _static_spectro_leak_fraction(
    *,
    on_axis_null: float,
    disk_leak: float,
    stellar_angular_diameter_mas: float | None,
) -> float:
    """Return static stellar leakage for the retuned characterization chip."""

    if (
        stellar_angular_diameter_mas is not None
        and float(stellar_angular_diameter_mas) > 0.0
    ):
        return float(disk_leak)
    return max(float(on_axis_null), float(disk_leak))


def _resolve_subaperture_shape(
    state: SimulationState,
    sensitivity: Mapping[str, Any],
) -> Literal["circle", "sector"]:
    raw = sensitivity.get("subaperture_shape")
    if raw is None:
        packing = state.geometry.components.get("ao_subaperture_packing")
        if isinstance(packing, Mapping):
            raw = packing.get("subaperture_shape")
    return "sector" if raw == "sector" else "circle"


def _angular_coupling_power(
    separation_rad: float,
    sub_diameters_m: NDArray[np.float64],
    wavelength_m: float,
    subaperture_shape: Literal["circle", "sector"] = "circle",
    *,
    position_angle_rad: float | None = None,
    sector_bisector_angles_rad: NDArray[np.float64] | None = None,
    sector_design_wavelength_m: float | None = None,
) -> NDArray[np.float64]:
    if subaperture_shape == "sector":
        if position_angle_rad is not None:
            from nullsim.physics.planet_throughput import _default_sector_bisectors
            bisectors = _default_sector_bisectors(
                sub_diameters_m.size, sector_bisector_angles_rad,
            )
            amp = np.asarray(
                keck_sector_angular_coupling_amplitude(
                    separation_rad,
                    float(wavelength_m),
                    position_angle_rad=float(position_angle_rad),
                    bisector_angle_rad=bisectors,
                    return_complex=True,
                    design_wavelength_m=sector_design_wavelength_m,
                ),
                dtype=np.complex128,
            )
            return np.asarray(np.abs(amp) ** 2, dtype=np.float64)
        amp_scalar = float(
            keck_sector_angular_coupling_amplitude(
                separation_rad,
                float(wavelength_m),
                design_wavelength_m=sector_design_wavelength_m,
            )
        )
        return np.full(sub_diameters_m.shape, amp_scalar * amp_scalar, dtype=np.float64)
    return np.asarray(
        angular_coupling_factor(separation_rad, sub_diameters_m, float(wavelength_m)),
        dtype=np.float64,
    )


def _band_evaluated_spectro_metrics(
    *,
    u_stack: NDArray[np.complex128],
    wavelengths_m: NDArray[np.float64],
    detected_stellar_rate_by_wavelength_hz: NDArray[np.float64],
    positions_m: NDArray[np.float64],
    coupling_per_sub: NDArray[np.float64],
    sub_areas_m2: NDArray[np.float64],
    sub_diameters_m: NDArray[np.float64],
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    separation_rad: float,
    position_angle_rad: float,
    planet_contrast: float,
    disk_leak_per_wavelength: NDArray[np.float64],
    stellar_angular_diameter_mas: float | None,
    piston_opd_covariance_m2: NDArray[np.float64] | None = None,
    fiber_phase_noise_rms_rad: float = 0.0,
    mode_group_indices: NDArray[np.intp] | None = None,
    subaperture_shape: Literal["circle", "sector"] = "circle",
    sector_bisector_angles_rad: NDArray[np.float64] | None = None,
    sector_design_wavelength_m: float | None = None,
) -> dict[str, Any]:
    """Evaluate deployed spectro leakage and planet signal over the band.

    With ``piston_opd_covariance_m2`` (the realized-floor MC's per-mode
    covariance) the planet throughput is the piston expectation
    ``E|U_s(X exp(i phi))|^2`` with phase covariance ``k^2 C + Sigma_fiber``,
    ``k = 2 pi / lambda``, matching the piston and group-correlated fiber
    phase noise the stellar floor carries.
    """

    expected_shape = (base_amplitudes.size, base_amplitudes.size, wavelengths_m.size)
    if u_stack.shape != expected_shape:
        raise ValueError("characterization.spectro u_stack shape mismatch.")
    if detected_stellar_rate_by_wavelength_hz.shape != wavelengths_m.shape:
        raise ValueError(
            "characterization.spectro detected stellar-rate grid mismatch."
        )
    if disk_leak_per_wavelength.shape != wavelengths_m.shape:
        raise ValueError("characterization.spectro disk-leak grid mismatch.")

    total_stellar_rate_hz = float(np.sum(detected_stellar_rate_by_wavelength_hz))
    if total_stellar_rate_hz <= 0.0 or not math.isfinite(total_stellar_rate_hz):
        raise ValueError("characterization.spectro detected stellar rate is invalid.")

    on_axis_total = float(np.sum(np.abs(base_amplitudes) ** 2))
    if on_axis_total <= 0.0:
        raise ValueError("characterization.spectro on-axis field has zero power.")
    aperture_weight = coupling_per_sub * sub_areas_m2
    aperture_weight_sum = float(np.sum(aperture_weight))
    if aperture_weight_sum <= 0.0:
        raise ValueError("characterization.spectro aperture weights sum to zero.")

    on_axis_null = np.zeros(wavelengths_m.size, dtype=np.float64)
    static_leak = np.zeros(wavelengths_m.size, dtype=np.float64)
    planet_throughput = np.zeros(wavelengths_m.size, dtype=np.float64)
    planet_to_star_ratio = np.zeros(wavelengths_m.size, dtype=np.float64)
    planet_rate_by_wavelength = np.zeros(wavelengths_m.size, dtype=np.float64)
    n_modes = base_amplitudes.size
    if piston_opd_covariance_m2 is None:
        opd_covariance = np.zeros((n_modes, n_modes), dtype=np.float64)
    else:
        opd_covariance = np.asarray(piston_opd_covariance_m2, dtype=np.float64)
    if float(fiber_phase_noise_rms_rad) > 0.0:
        if mode_group_indices is not None:
            groups = np.asarray(mode_group_indices, dtype=np.intp)
            same_group = groups[:, None] == groups[None, :]
            phase_noise_covariance = np.where(
                same_group, float(fiber_phase_noise_rms_rad) ** 2, 0.0
            )
        else:
            phase_noise_covariance = (
                float(fiber_phase_noise_rms_rad) ** 2 * np.eye(n_modes)
            )
    else:
        phase_noise_covariance = np.zeros((n_modes, n_modes), dtype=np.float64)

    for index, wavelength_m in enumerate(wavelengths_m):
        unitary = u_stack[:, :, index]
        on_axis_output = unitary @ base_amplitudes.astype(np.complex128)
        on_axis_null[index] = (
            float(np.sum(np.abs(on_axis_output[spectro_idx]) ** 2)) / on_axis_total
        )
        static_leak[index] = _static_spectro_leak_fraction(
            on_axis_null=float(on_axis_null[index]),
            disk_leak=float(disk_leak_per_wavelength[index]),
            stellar_angular_diameter_mas=stellar_angular_diameter_mas,
        )
        planet_field = planet_input_field(
            positions_m=positions_m,
            coupling_per_sub=coupling_per_sub,
            sub_areas_m2=sub_areas_m2,
            sub_diameters_m=sub_diameters_m,
            wavelength_m=float(wavelength_m),
            separation_rad=separation_rad,
            position_angle_rad=position_angle_rad,
            subaperture_shape=subaperture_shape,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
        )
        planet_total = float(np.sum(np.abs(planet_field) ** 2))
        if planet_total > 0.0:
            k = 2.0 * math.pi / float(wavelength_m)
            phase_covariance = k * k * opd_covariance + phase_noise_covariance
            planet_throughput[index] = piston_averaged_port_power(
                unitary=unitary,
                field=planet_field,
                port_indices=spectro_idx,
                phase_covariance_rad2=phase_covariance,
            ) / planet_total
        ang_power_planet = _angular_coupling_power(
            separation_rad,
            sub_diameters_m,
            wavelength_m,
            subaperture_shape,
            position_angle_rad=position_angle_rad,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
        )
        planet_to_star_ratio[index] = (
            float(np.sum(aperture_weight * ang_power_planet)) / aperture_weight_sum
        )
        planet_rate_by_wavelength[index] = (
            float(planet_contrast)
            * float(detected_stellar_rate_by_wavelength_hz[index])
            * planet_throughput[index]
            * planet_to_star_ratio[index]
        )

    weights = detected_stellar_rate_by_wavelength_hz / total_stellar_rate_hz
    return {
        "static_leak_fraction": float(np.sum(weights * static_leak)),
        "on_axis_null_depth": float(np.sum(weights * on_axis_null)),
        "planet_signal_rate_hz": float(np.sum(planet_rate_by_wavelength)),
        "on_axis_null_per_wavelength": on_axis_null,
        "static_leak_fraction_per_wavelength": static_leak,
        "planet_throughput_per_wavelength": planet_throughput,
        "planet_to_star_ratio_per_wavelength": planet_to_star_ratio,
        "planet_rate_by_wavelength_hz": planet_rate_by_wavelength,
    }


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_matrix(value: Any) -> NDArray[np.float64] | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2:
        return None
    return array


def _optional_index_array(
    value: Any,
    *,
    n_modes: int,
) -> NDArray[np.intp] | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.intp)
    if array.shape != (n_modes,):
        return None
    return array


def _optional_array_or_scalar(value: Any, *, default: float) -> Any:
    if value is None:
        return float(default)
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return float(array)
    return array


def _representative_rate_weights(
    *,
    representative_wavelengths_m: NDArray[np.float64],
    full_wavelengths_m: NDArray[np.float64],
    full_rate_by_wavelength_hz: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Interpolate full-grid photon rates onto optimizer wavelengths."""

    representatives = np.asarray(representative_wavelengths_m, dtype=np.float64)
    wavelengths = np.asarray(full_wavelengths_m, dtype=np.float64)
    rates = np.asarray(full_rate_by_wavelength_hz, dtype=np.float64)
    if representatives.ndim != 1 or wavelengths.ndim != 1 or rates.ndim != 1:
        raise ValueError("representative rate weights require 1-D arrays.")
    if wavelengths.shape != rates.shape:
        raise ValueError("full wavelength and rate arrays must have matching shape.")
    if representatives.size == 0 or wavelengths.size == 0:
        raise ValueError("representative rate weights require non-empty grids.")
    order = np.argsort(wavelengths)
    ordered_wavelengths = wavelengths[order]
    ordered_rates = rates[order]
    return np.interp(
        representatives,
        ordered_wavelengths,
        ordered_rates,
        left=float(ordered_rates[0]),
        right=float(ordered_rates[-1]),
    ).astype(np.float64, copy=False)


def _awg_payload(awg: AWGSpectrum) -> dict[str, Any]:
    snr_per_bin = awg.snr_per_bin.astype(np.float64, copy=True)
    if snr_per_bin.size:
        min_snr = float(np.min(snr_per_bin))
        mean_snr = float(np.mean(snr_per_bin))
        dark_rate_hz_per_bin = float(awg.dark_rate_hz_per_bin[0])
    else:
        min_snr = 0.0
        mean_snr = 0.0
        dark_rate_hz_per_bin = 0.0
    return {
        "resolving_power": float(awg.resolving_power),
        "throughput": float(awg.throughput),
        "free_spectral_range_fraction": float(awg.free_spectral_range_fraction),
        "order": int(awg.order),
        "pixels_per_resolution_element": int(awg.pixels_per_resolution_element),
        "n_detector_pixels_per_bin": int(awg.n_detector_pixels_per_bin),
        "n_bins": int(awg.n_bins),
        "bin_edges_m": awg.bin_edges_m.astype(np.float64, copy=True),
        "bin_centers_m": awg.bin_centers_m.astype(np.float64, copy=True),
        "planet_rate_hz_per_bin": awg.planet_rate_hz_per_bin.astype(
            np.float64,
            copy=True,
        ),
        "leakage_rate_hz_per_bin": awg.leakage_rate_hz_per_bin.astype(
            np.float64,
            copy=True,
        ),
        "sky_rate_hz_per_bin": awg.sky_rate_hz_per_bin.astype(
            np.float64,
            copy=True,
        ),
        "dark_rate_hz_per_bin": awg.dark_rate_hz_per_bin.astype(
            np.float64,
            copy=True,
        ),
        "snr_per_bin": snr_per_bin,
        "min_snr_per_bin": min_snr,
        "mean_snr_per_bin": mean_snr,
        "total_planet_rate_hz": float(np.sum(awg.planet_rate_hz_per_bin)),
        "total_leakage_rate_hz": float(np.sum(awg.leakage_rate_hz_per_bin)),
        "total_sky_rate_hz": float(np.sum(awg.sky_rate_hz_per_bin)),
        "dark_rate_hz_per_bin_total": dark_rate_hz_per_bin,
        "total_dark_rate_hz_across_bins": float(np.sum(awg.dark_rate_hz_per_bin)),
    }


def _initial_params(
    state: SimulationState,
    params: SpectroCharacterization.Params,
) -> tuple[NDArray[np.float64], ...]:
    if not params.use_upstream_chip_params_start:
        return ()
    components = state.results.components
    if params.optimization_source.lower() == "auto":
        candidates = [
            payload for name, payload in components.items()
            if name.startswith(_CHIP_OPT_PREFIX)
            and isinstance(payload, dict)
            and "optimal_chip_params" in payload
        ]
        if not candidates:
            return ()
        raw = candidates[0]["optimal_chip_params"]
    else:
        payload = components.get(params.optimization_source)
        if not isinstance(payload, dict) or "optimal_chip_params" not in payload:
            raise KeyError(
                "characterization.spectro optimization_source "
                f"{params.optimization_source!r} did not resolve to a "
                "chip_optimization component with optimal_chip_params."
            )
        raw = payload["optimal_chip_params"]
    return (np.asarray(raw, dtype=np.float64),)


def _detected_stellar_rate_by_wavelength_hz(
    *,
    state: SimulationState,
    detector_component: dict[str, Any],
    wavelength_grid_um: tuple[float, ...],
    band: str,
    band_bandwidth_um_override: float | None = None,
) -> NDArray[np.float64]:
    if state.scene.star_jmag is None:
        raise ValueError("characterization.spectro requires scene.star_jmag.")
    area_m2 = _resolve_collecting_area_m2(state)
    bandwidth_um = _bandwidth_per_bin_um(
        wavelength_grid_um,
        total_band_bandwidth_um=band_bandwidth_um_override,
    )
    rate_per_m2 = np.array(
        [
            photon_rate_per_m2_per_bin(
                float(state.scene.star_jmag),
                float(wavelength_um),
                float(bin_width_um),
                band=band,
            )
            for wavelength_um, bin_width_um in zip(wavelength_grid_um, bandwidth_um)
        ],
        dtype=np.float64,
    )
    throughput = _throughput_or_unity(state, len(wavelength_grid_um))
    detector_qe = float(detector_component.get("detector_qe", 1.0))
    qe_factor = 1.0 if _throughput_includes_detector_qe(state) else detector_qe
    return (rate_per_m2 * throughput * area_m2 * qe_factor).astype(
        np.float64,
        copy=False,
    )


def _resolve_collecting_area_m2(state: SimulationState) -> float:
    if state.geometry.effective_collecting_area_m2 is not None:
        return float(state.geometry.effective_collecting_area_m2)
    if state.geometry.collecting_area_m2 is not None:
        return float(state.geometry.collecting_area_m2)
    if state.geometry.area_m2 is None:
        raise ValueError("characterization.spectro requires geometry area.")
    if state.geometry.n_apertures is None:
        return float(state.geometry.area_m2)
    return float(state.geometry.area_m2) * int(state.geometry.n_apertures)


def _throughput_or_unity(
    state: SimulationState,
    n_bins: int,
) -> NDArray[np.float64]:
    throughput = (
        np.asarray(state.throughput.transmission_fraction, dtype=np.float64)
        if state.throughput.transmission_fraction
        else np.ones(n_bins, dtype=np.float64)
    )
    if throughput.shape != (n_bins,):
        raise ValueError(
            "characterization.spectro throughput length does not match wavelength grid."
        )
    for name, payload in state.throughput.components.items():
        if not isinstance(payload, Mapping):
            continue
        if not _is_field_applied_throughput(payload):
            continue
        component_fraction = payload.get("transmission_fraction")
        if component_fraction is None:
            continue
        component = np.asarray(component_fraction, dtype=np.float64)
        if component.shape != (n_bins,):
            raise ValueError(
                "characterization.spectro field-applied throughput component "
                f"{name!r} length {component.size} does not match wavelength grid "
                f"length {n_bins}."
            )
        throughput = throughput * component
    return throughput


def _is_field_applied_throughput(payload: Mapping[str, Any]) -> bool:
    for key in (
        "field_amplitude_applied",
        "field_applied_loss",
        "per_mode_field_amplitude_applied",
    ):
        if payload.get(key) is True:
            return True
    source_model = str(payload.get("source_model", "")).lower()
    return "applied to field" in source_model or "field amplitudes" in source_model


def _throughput_includes_detector_qe(state: SimulationState) -> bool:
    return any(name.startswith("detector.mkid_qe") for name in state.throughput.components)


def _bandwidth_per_bin_um(
    wavelength_grid_um: tuple[float, ...],
    total_band_bandwidth_um: float | None = None,
) -> NDArray[np.float64]:
    wavelengths = np.asarray(wavelength_grid_um, dtype=np.float64)
    if wavelengths.size == 1:
        if total_band_bandwidth_um is None:
            raise ValueError(
                "characterization.spectro requires band_bandwidth_um when the "
                "wavelength grid has a single bin (cannot infer bin width)."
            )
        return np.array([float(total_band_bandwidth_um)], dtype=np.float64)
    edges = np.empty(wavelengths.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (wavelengths[:-1] + wavelengths[1:])
    edges[0] = wavelengths[0] - 0.5 * (wavelengths[1] - wavelengths[0])
    edges[-1] = wavelengths[-1] + 0.5 * (wavelengths[-1] - wavelengths[-2])
    return np.diff(edges)


def _resolve_band_bandwidth_m(
    wavelengths_m: NDArray[np.float64],
    override_um: float | None,
) -> float:
    if override_um is not None:
        return float(override_um) * 1.0e-6
    widths_um = _bandwidth_per_bin_um(
        tuple(float(w * 1.0e6) for w in wavelengths_m),
        total_band_bandwidth_um=None,
    )
    return float(np.sum(widths_um) * 1.0e-6)
