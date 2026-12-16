"""Known-position spectro-port characterization stage."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import ConfigDict, model_validator
from pydantic import Field as PydanticField

from nullsim.physics.characterization import (
    _DISK_PA_ALIAS_TOL,
    TrackerSource,
    build_unitary_stack_from_params,
    disk_pa_aliasing_bound,
    disk_quadrature_for_tolerance,
    disk_sample_stellar_stack,
    mode_piston_opd_covariance_m2,
    optimize_characterization,
    piston_averaged_port_power,
    spectro_disk_leak,
    spectro_disk_leak_from_stack,
)
from nullsim.physics.clements import PhysicalMZIChromaticity
from nullsim.physics.mkid import mkid_resolving_power
from nullsim.physics.offset_pointing import ModeAcceptance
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
    awg_bin_count,
    awg_spectrum,
    max_spectral_resolution,
    per_bin_snr,
)
from nullsim.physics.systematic_bandwidth import (
    SystematicBandwidthSplit,
    equivalent_bandwidth_at_exposure_hz,
    leakage_drift_variance,
    split_systematic_bandwidth_hz,
)
from nullsim.pipeline import BaseStage, SimulationState, register_stage
from nullsim.stages._science_bands import band_magnitude, warn_if_band_mismatch
from nullsim.stages._static_field import power_normalized_factors
from nullsim.stages.background.nayra_sky import _diffuse_port_routing
from nullsim.stages.injection.grating_coupler import JITTER_TERMS
from nullsim.stages.sensitivity.detection_curve import (
    _fiber_effective_bandwidths_from_chip,
    _piston_dc_leakage_static_fraction,
)
from nullsim.stages._utils import (
    mode_acceptance_from_state,
    mode_origin_positions_m,
    project_aperture_positions_for_pointing,
    sector_bisector_angles_from_state,
    sector_coupling_design_wavelength_m,
    subaperture_shape_from_state,
    unique_component_name,
    torch_compile_env_enabled,
)
from nullsim.stages.characterization.tracking import (
    MESH_TRACKING_CONSUMES,
    SPECTRO_TRIM_KEY,
    TRACKER_PREFIX,
    MeshTracking,
    MeshTrackingParams,
    SpectroTrim,
    mesh_tracking,
    spectro_trim,
    tracker_summary,
)
from nullsim.stages.chip_optimization import (
    PhysicalMZIChromaticityParams,
    _disk_coherence_field_stack,
    _mode_diameters_m,
    _physical_mzi_chromaticity,
    _stellar_radius_rad,
    _tracker_piston_basis_from_state,
)
from nullsim.stages.chip_optimization.torch import (
    _tracker_observability_wavelength_indices,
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

    def required_consumes(self) -> frozenset[str]:
        # Planet pointing reads the AO residual, actuator pitch, and wind;
        # the chromatic piston reads r0, the outer scale, and the wind.
        p = self.params_model
        consumes = self.consumes
        if p.pointing == "planet" or p.chromatic_piston:
            consumes = consumes | {"wavefront"}
        if p.tracking_mesh == "characterization":
            consumes = consumes | MESH_TRACKING_CONSUMES
        return consumes

    class Params(PhysicalMZIChromaticityParams, MeshTrackingParams):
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
        # Source and spectral channels of the tracker terms. The defaults keep
        # the design-bin term on this stage's own on-axis field. Any other
        # setting evaluates them as chip_optimization.torch does, with its
        # option names and on its published star fields, so a floor means the
        # same in both optimizers (_tracker_source). Torch backend only. The
        # contract is equality with the optimizer's published diagnostic on
        # the deployed chip; one grouped channel without broadband refinement
        # is that diagnostic's bin, not the design bin its bootstrap tuned
        # with an unscaled unitary.
        observability_source: Literal["on_axis", "disk"] = "on_axis"
        tracker_observability_n_spectral_channels: int = PydanticField(default=1, ge=0)
        tracker_observability_grouped_channels: bool = False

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
        # Published disk leak vs stellar diameter: 0, the scene diameter, and
        # this many log-spaced diameters (see _disk_leak_diameter_grid_mas).
        disk_leak_vs_diameter_n: int = PydanticField(default=24, ge=0)
        disk_leak_vs_diameter_min_mas: float = PydanticField(default=0.1, gt=0.0)
        disk_leak_vs_diameter_max_mas: float = PydanticField(default=50.0, gt=0.0)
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
        # Every photon on the spectro port passes the AWG before detection:
        # awg_throughput also charges the broadband SNR terms (S, B, Sky, the
        # systematic and drift variances) and, under spectrograph = "mkid",
        # the per-bin SNR and max R. Dark counts are not charged. The
        # published rates stay pre-spectrograph (characterization.hdc_ccf
        # applies the AWG itself).
        broadband_through_awg: bool = False
        awg_free_spectral_range_fraction: float = PydanticField(
            default=1.0,
            gt=0.0,
            le=1.0,
        )
        awg_order: int = PydanticField(default=1, ge=1)
        awg_pixels_per_resolution_element: int = PydanticField(default=2, ge=1)
        # Wavelength span (um) the AWG disperses, when it covers only part of
        # the detector grid (e.g. an R ~ 1e5 port on the O2 lines). Light on
        # the port outside it is not dispersed and not detected. Sets the
        # dispersed centre and fraction; leave the free spectral range at 1.
        # The window's rates are the band's at flat spectral density
        # (_awg_spectrograph_payload). AWG only.
        awg_window_um: tuple[float, float] | None = None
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

        # Where every mode's single-mode acceptance points during the retune.
        # "planet" centers it on the known planet: the planet couples fully,
        # the star couples c(-p) (common to all sub-apertures, chromatic), and
        # the AO halo and static speckle the off-axis modes collect are
        # independent between sub-apertures (_pointing_terms). Detection
        # stays star-centered.
        pointing: Literal["star", "planet"] = "star"
        # Grating dispersion axis against the star-planet line; 90 keeps the
        # walk-off out of the star's offset to first order.
        grating_dispersion_axis_offset_deg: float = 90.0
        # Assumed spectrum of the static WFE allowance (see _pointing_terms);
        # k_low None is 1 / telescope diameter.
        static_speckle_psd_exponent: float = -2.0
        static_speckle_k_low_m_inv: float | None = PydanticField(default=None, gt=0.0)
        # Fixed seed of the static screen: every cell sees the same optics.
        static_speckle_seed: int = PydanticField(default=0, ge=0)
        # Share of the static speckle power that changes within one
        # calibration (left un-nulled); 0 assumes the static term is static.
        static_speckle_drift_fraction: float = PydanticField(default=0.0, ge=0.0, le=1.0)
        # Time over which the chip's own bright-port photons estimate the
        # star's input field it nulls (the trim loop period), and the number
        # of spectral coefficients estimated per physical input
        # (_calibration_noise_leak).
        calibration_time_s: float = PydanticField(default=1.0, gt=0.0)
        calibration_n_spectral_coefficients: int = PydanticField(default=2, ge=1)
        # Piston between this band and the other pooled tracker bands from
        # air's dispersion (_tracker_and_chromatic_terms). The water fraction
        # is humidity's share of the refractivity fluctuation (about 4% at a
        # dry 3 km site, tests/physics/notes/offset_pointing.md).
        chromatic_piston: bool = False
        chromatic_piston_feed_forward: bool = True
        # Fractional error of the fed-forward dry term: the calibration
        # accuracy of the raw atmospheric piston reconstructed from the
        # deformable mirror commands plus the measured residuals.
        chromatic_piston_feed_forward_error: float = PydanticField(default=0.05, ge=0.0)
        chromatic_piston_water_fraction: float = PydanticField(default=0.036, ge=0.0, le=1.0)

        @model_validator(mode="after")
        def _resolve_compile_env(self) -> SpectroCharacterization.Params:
            # Fold NULLSIM_TORCH_COMPILE into the validated param so the
            # executed objective path enters the stage cache key
            # (review 2026-06-10 Issue 25).
            if not self.compile_objective and torch_compile_env_enabled():
                object.__setattr__(self, "compile_objective", True)
            return self

        @model_validator(mode="after")
        def _check_awg_window(self) -> SpectroCharacterization.Params:
            if self.awg_window_um is not None:
                lo, hi = self.awg_window_um
                if not 0.0 < lo < hi:
                    raise ValueError("awg_window_um must satisfy 0 < lo < hi.")
                if self.awg_free_spectral_range_fraction != 1.0:
                    raise ValueError(
                        "awg_window_um sets the dispersed span; leave "
                        "awg_free_spectral_range_fraction at 1."
                    )
                if self.spectrograph != "awg":
                    raise ValueError(
                        "awg_window_um applies to the AWG spectrograph only; the "
                        "MKID spectrograph resolves the whole band."
                    )
            if self.broadband_through_awg and (
                self.awg_window_um is not None
                or self.awg_free_spectral_range_fraction < 1.0
            ):
                raise ValueError(
                    "broadband_through_awg charges only the AWG's throughput to "
                    "the broadband SNR. An AWG that disperses part of the band "
                    "(awg_window_um, or awg_free_spectral_range_fraction < 1) "
                    "drops the rest before the detector, which the broadband "
                    "number does not model; leave broadband_through_awg off."
                )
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
            if self.disk_leak_vs_diameter_min_mas > self.disk_leak_vs_diameter_max_mas:
                raise ValueError(
                    "disk_leak_vs_diameter_min_mas must be <= "
                    "disk_leak_vs_diameter_max_mas."
                )
            _check_tracker_params(self, "characterization.spectro")
            if self.pointing == "planet" and _uses_tracker_source(self):
                raise ValueError(
                    "characterization.spectro: the tracker term on the detection "
                    "optimizer's star fields (observability_source, "
                    "tracker_observability_n_spectral_channels, "
                    "tracker_observability_grouped_channels) is star-centered; it "
                    "is not defined for pointing = 'planet'."
                )
            if (self.pointing == "planet" or self.chromatic_piston) and (
                self.tracking_mesh != "detection"
            ):
                raise ValueError(
                    "characterization.spectro: tracking_mesh = 'characterization' "
                    "is star-centered and leaves out the chromatic piston; "
                    "use pointing = 'star' without chromatic_piston."
                )
            return self

    def apply(self, state: SimulationState) -> SimulationState:
        params = self.params_model

        sensitivity_name, sensitivity = _find_sensitivity_component(state)
        detection_sensitivity = sensitivity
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
        acceptance = _mode_acceptance(
            state,
            params,
            subaperture_shape=subaperture_shape,
            separation_rad=separation_rad,
            position_angle_rad=position_angle_rad,
            wl_design_m=wl_design_m,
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
            acceptance=acceptance,
        )
        planet_field = _with_static_factor(planet_field, arms, design_index)

        detected_stellar_rate_by_wavelength_hz = _detected_stellar_rate_by_wavelength_hz(
            state=state,
            detector_component=detector,
            wavelength_grid_um=tuple(float(w * 1.0e6) for w in wavelengths_m),
            band=params.band,
            band_bandwidth_um_override=params.band_bandwidth_um,
        )
        # Every field and leak fraction below is referred to the star-centered
        # coupled star, whose rate this is. An off-axis pointing's star (its
        # coherent part plus the static speckle) couples star_power_ratio of
        # it; no field is divided by the star's offset overlap.
        detected_stellar_rate_hz = float(np.sum(detected_stellar_rate_by_wavelength_hz))
        coupled_stellar_rate_hz = detected_stellar_rate_hz
        pointing_terms = None
        if params.pointing == "planet":
            pointing_terms = _pointing_terms(
                state,
                params,
                acceptance,
                sub_diameters_m=sub_diameters_m,
                aperture_weight=coupling_per_sub * sub_areas_m2,
                wavelengths_m=wavelengths_m,
                extra_wavelengths_m=np.append(broadband_wavelengths_m, wl_design_m),
                wl_design_m=wl_design_m,
                positions_m=positions_m,
                base_amplitudes=base_amplitudes,
            )
            acceptance = pointing_terms.acceptance
            coupled_stellar_rate_hz = float(
                detected_stellar_rate_by_wavelength_hz @ pointing_terms.star_power_ratio
            )
        # null_floor is relative to the band-mean coupled star (1 on the star).
        null_reference_ratio = coupled_stellar_rate_hz / detected_stellar_rate_hz
        piston_delta, chromatic, tracker_diag = (
            _tracker_and_chromatic_terms(
                state,
                sensitivity,
                params,
                pointing=pointing_terms,
                star_centered_rate_by_wavelength_hz=detected_stellar_rate_by_wavelength_hz,
                coupled_stellar_rate_hz=coupled_stellar_rate_hz,
                positions_m=positions_m,
                sub_diameters_m=sub_diameters_m,
                wavelengths_m=wavelengths_m,
                wl_design_m=wl_design_m,
                iris_fraction=1.0 if acceptance is None else acceptance.iris_fraction,
            )
            if pointing_terms is not None or params.chromatic_piston
            else (None, None, {})
        )
        if pointing_terms is not None or chromatic is not None or piston_delta is not None:
            sensitivity = _with_pointing_terms(
                sensitivity,
                pointing=pointing_terms,
                chromatic=chromatic,
                piston_delta_m2=piston_delta,
                tracker_diag=tracker_diag,
            )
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
            n_radial=params.disk_integral_n_radial,
            n_pa=params.disk_integral_n_pa,
            subaperture_shape=subaperture_shape,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
            acceptance=acceptance,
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
                    acceptance=acceptance,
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
                        n_radial=params.disk_integral_n_radial,
                        n_pa=params.disk_integral_n_pa,
                        subaperture_shape=subaperture_shape,
                        sector_bisector_angles_rad=sector_bisector_angles_rad,
                        sector_design_wavelength_m=sector_design_wavelength_m,
                        acceptance=acceptance,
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
                        acceptance=acceptance,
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
        tracker_active = _tracker_active(params)
        tracker_source = (
            _tracker_source(
                state, params, wavelengths_m=wavelengths_m, stage=self.type_name
            )
            if _uses_tracker_source(params)
            else None
        )
        legacy_tracker = tracker_active and tracker_source is None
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
                if legacy_tracker
                else None
            ),
            tracker_wavelength_m=wl_design_m if legacy_tracker else None,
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
            tracker_source=tracker_source,
            preserve_bright_rows=params.preserve_bright_rows,
            enforce_null_constraint=params.enforce_null_constraint,
            deployment_wavelengths_m=wavelengths_m,
            chromaticity=_physical_mzi_chromaticity(params),
            stellar_reference_power=(
                float(np.sum(base_amplitudes ** 2)) * null_reference_ratio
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
        if tracking is not None:
            sensitivity = tracking.sensitivity
        planet_contrast = _require_scene_float(
            state.scene.planet_contrast,
            "scene.planet_contrast",
        )
        stellar_radius_mas = float(state.scene.star_angular_diameter_mas or 0.0) / 2.0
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

        arm_share_wl_char, arm_comb_weights_char, arm_cond_rate_wl_char = (
            _chromatic_arm_rate_split(
                state, arms, detected_stellar_rate_by_wavelength_hz,
            )
        )

        arm_disk_stacks: dict[int, list[NDArray[np.complex128]]] = {}
        arm_opt_stacks: dict[int, list[NDArray[np.complex128]]] = {}
        arm_static_leak: dict[int, float] = {}
        arm_lockin_realized_floor: dict[int, float] = {}
        arm_extra_lockin_leak: dict[int, float] = {}
        arm_coupled_star_fraction: dict[int, float] = {}
        lockin_window_overlaps = _awg_window_bin_overlaps(params, wavelengths_m)
        calibration_noise_leak = (
            _calibration_noise_leak(
                u_stack,
                base_amplitudes,
                spectro_idx,
                _optional_index_array(
                    sensitivity.get("realized_null_mode_group_indices"),
                    n_modes=params.n_modes,
                ),
                n_arms=len(arms.weights) if arms is not None else 1,
                stellar_rate_hz=detected_stellar_rate_hz,
                calibration_time_s=params.calibration_time_s,
                n_coefficients=params.calibration_n_spectral_coefficients,
            )
            if pointing_terms is not None
            else 0.0
        )

        # The point star's input field over base_amplitudes (coherent star
        # plus static speckle) folds into the stacks that evaluate a point
        # star; the disk evaluators rebuild it from the acceptance.
        star_factor_wl = None if pointing_terms is None else pointing_terms.star_factors
        star_factor_opt = (
            None
            if pointing_terms is None
            else np.array([
                acceptance.star_amplitude(0.0, 0.0, sub_diameters_m, float(w))
                for w in opt_grid.wavelengths_m
            ])
        )

        def star_stack(u: NDArray[np.complex128], factors: NDArray[np.complex128] | None):
            return u if factors is None else u * factors.T[np.newaxis]

        def evaluate(
            u_eval: NDArray[np.complex128],
            arm_index: int = 0,
        ) -> dict[str, Any]:
            """Leak metrics of one chip arm. The evaluators rebuild fields from
            base_amplitudes, so static and transport factors come folded into
            per-azimuth stacks."""

            piston_cov_arm = _mc_piston_opd_covariance_m2(
                sensitivity, params.n_modes, arm_index=arm_index,
                n_arms=len(arms.weights) if arms is not None else 1,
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
            u_opt_list = opt_grid.stacks_for_arm(arms, arm_index)
            u_az_star_list = [star_stack(u, star_factor_wl) for u in u_az_list]
            u_opt_star_list = [star_stack(u, star_factor_opt) for u in u_opt_list]
            arm_disk_stacks[arm_index] = u_az_list
            arm_opt_stacks[arm_index] = u_opt_list

            mode_group_indices_arm = _optional_index_array(
                sensitivity.get("realized_null_mode_group_indices"),
                n_modes=params.n_modes,
            )
            az_results: list[dict[str, Any]] = []
            for u_az, u_az_star, u_opt, u_opt_star in zip(
                u_az_list, u_az_star_list, u_opt_list, u_opt_star_list, strict=True
            ):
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
                    acceptance=acceptance,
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
                            acceptance=acceptance,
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
                        # Off-grid design wavelength: the chip there, not
                        # the nearest detector bin's.
                        az_disk_leak = spectro_disk_leak(
                            unitary=u_opt[:, :, 0],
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
                            acceptance=acceptance,
                        )
                    az_disk_leak_per_wl = np.array([az_disk_leak], dtype=np.float64)
                on_axis_field = base_amplitudes.astype(np.complex128)
                on_axis_total = float(np.sum(np.abs(on_axis_field) ** 2))
                if on_axis_total > 0.0:
                    on_axis_output = (
                        u_opt_star[:, :, opt_grid.design_position] @ on_axis_field
                    )
                    az_on_axis_null = float(
                        np.sum(np.abs(on_axis_output[spectro_idx]) ** 2)
                    ) / on_axis_total
                else:
                    az_on_axis_null = 0.0
                az_result = {
                    "disk_leak_per_wl": az_disk_leak_per_wl,
                    "band_disk_leak_per_wl": az_band_disk_leak_per_wl,
                    "on_axis_null": az_on_axis_null,
                    "band_metrics": _band_evaluated_spectro_metrics(
                        u_stack=u_az,
                        stellar_u_stack=u_az_star,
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
                        acceptance=acceptance,
                    ),
                }
                az_results.append(az_result)

            if len(az_results) == 1:
                combined_az = az_results[0]
            else:
                az_weights = np.full(len(az_results), 1.0 / len(az_results), dtype=np.float64)
                combined_az = _weighted_combine(az_results, az_weights)
            if pointing_terms is not None or chromatic is not None:
                b2_sum = float(np.sum(base_amplitudes**2))

                def line(field, variance, remove_mean=False):
                    return _incoherent_port_leak(
                        u_az_list, field, mode_group_indices_arm, spectro_idx, variance,
                        reference_power=b2_sum, remove_mean=remove_mean,
                    )

                lines: dict[str, NDArray[np.float64]] = {}
                if pointing_terms is not None:
                    # The halo and the speckle ensemble are fields of their
                    # own, relative to the star-centered star.
                    for term, v in pointing_terms.halo_relative_variance.items():
                        lines[term] = line(base_amplitudes, v)
                    lines["static"] = line(
                        base_amplitudes, pointing_terms.static_relative_variance
                    )
                if chromatic is not None:
                    # Piston rides on the coupled star's own field.
                    star_field = base_amplitudes * (
                        1.0 if star_factor_wl is None else star_factor_wl
                    )
                    k2 = (2.0 * math.pi / wavelengths_m) ** 2
                    lines["chromatic"] = line(star_field, k2 * chromatic.tracked_m2, True)
                    lines["chromatic_slope"] = line(star_field, k2 * chromatic.slope_m2, True)
                combined_az["incoherent_leak_per_wl"] = lines
            if pointing_terms is not None:
                halo_only = _retuned_spectro_dynamic_floor(
                    sensitivity=sensitivity,
                    u_stack=mc_u_stack,
                    base_amplitudes=base_amplitudes,
                    spectro_idx=spectro_idx,
                    wavelengths_m=wavelengths_m,
                    stellar_rate_weights=arm_cond_rate_wl_char[arm_index],
                    arm_index=arm_index,
                    n_arms=len(arms.weights) if arms is not None else 1,
                    stellar_field_factors=mc_stellar_factors,
                    include_piston=False,
                    include_fiber=False,
                    include_amplitude=False,
                    include_fiber_phase_noise=False,
                )
                combined_az["halo_mc_floor"] = (
                    None if halo_only is None or halo_only[2] is None else float(halo_only[0])
                )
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
            if params.spectro_setpoint_trim and SPECTRO_TRIM_KEY not in sensitivity:
                # Weight all wavelength-resolved lock-in terms (static, MC dynamic,
                # pointing/chromatic terms, and coupled star fraction) over the
                # bins that actually reach the spectrograph detector (awg_window_um),
                # while leaving full-band science weights unchanged.
                window_rates = arm_cond_rate_wl_char[arm_index] * lockin_window_overlaps
                arm_wl_sum = float(np.sum(window_rates))
                if arm_wl_sum > 0.0:
                    arm_wl_w = window_rates / arm_wl_sum
                else:
                    ov_sum = float(np.sum(lockin_window_overlaps))
                    arm_wl_w = (
                        lockin_window_overlaps / ov_sum
                        if ov_sum > 0.0
                        else np.full(wavelengths_m.size, 1.0 / wavelengths_m.size)
                    )
                arm_static_leak[arm_index] = float(
                    arm_wl_w @ combined_az["band_metrics"]["static_leak_fraction_per_wavelength"]
                )
                detail = combined_az["realized_floor_detail"]
                dynamic_per_wl = detail.get("dynamic_per_wavelength")
                if dynamic_per_wl is not None:
                    arm_lockin_realized_floor[arm_index] = (
                        max(float(arm_wl_w @ dynamic_per_wl), 0.0)
                        + float(detail["override_extra"])
                    )
                else:
                    arm_lockin_realized_floor[arm_index] = float(detail["floor"])
                if pointing_terms is None:
                    arm_coupled_star_fraction[arm_index] = 1.0
                else:
                    # Use the arm's actual transported stellar field (including
                    # static and per-arm transport factors) so unequal mode
                    # transmission weights spatially varying static speckle
                    # consistently with the science evaluation.
                    b2 = base_amplitudes ** 2
                    s2 = np.abs(star_factor_wl) ** 2
                    if arms is not None and arms.arm_az_factors is not None:
                        f2 = (
                            np.abs(arms.arm_az_factors[arm_index]) ** 2
                            * b2[np.newaxis, np.newaxis, :]
                        )
                        p0 = np.sum(f2, axis=-1)
                        p_star = np.sum(f2 * s2[np.newaxis, :, :], axis=-1)
                        arm_star_ratio_wl = np.mean(
                            np.divide(p_star, p0, out=np.zeros_like(p_star), where=p0 > 0.0),
                            axis=0,
                        )
                    elif arms is not None:
                        f2 = np.abs(arms.factors[arm_index]) ** 2 * b2[np.newaxis, :]
                        p0 = np.sum(f2, axis=-1)
                        p_star = np.sum(f2 * s2, axis=-1)
                        arm_star_ratio_wl = np.divide(
                            p_star, p0, out=np.zeros_like(p_star), where=p0 > 0.0
                        )
                    else:
                        arm_star_ratio_wl = pointing_terms.star_power_ratio
                    arm_coupled_star_fraction[arm_index] = float(arm_wl_w @ arm_star_ratio_wl)
                extra_lockin = 0.0
                if pointing_terms is not None or chromatic is not None:
                    if pointing_terms is not None and params.static_speckle_drift_fraction > 0.0:
                        extra_lockin += float(
                            arm_wl_w @ (params.static_speckle_drift_fraction * lines["static"])
                        )
                    if chromatic is not None:
                        extra_lockin += float(arm_wl_w @ lines["chromatic_slope"])
                arm_extra_lockin_leak[arm_index] = float(extra_lockin)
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
        metrics_without_trim, trim = metrics, None
        _require_retuned_mc(params, metrics, self.type_name)
        if params.spectro_setpoint_trim:
            # The lock-in trims the leak it sees: solve it on this pass's
            # floors, then evaluate again with it in place of the detection
            # trim's share.
            trim = _spectro_trim(
                state=state,
                sensitivity=sensitivity,
                metrics=metrics,
                arm_static_leak=arm_static_leak,
                arm_realized_floor=arm_lockin_realized_floor,
                arm_extra_lockin_leak=arm_extra_lockin_leak,
                calibration_noise_leak=calibration_noise_leak,
                coupled_star_fraction=[
                    arm_coupled_star_fraction[a]
                    for a in range(len(metrics["realized_floor_details"]))
                ],
                detector=detector,
                u_stack=u_stack,
                spectro_idx=spectro_idx,
                params=params,
                throughput=_lockin_throughput(
                    params,
                    _awg_window(
                        params,
                        wl_design_m=wl_design_m,
                        band_bandwidth_m=_resolve_band_bandwidth_m(
                            wavelengths_m, params.band_bandwidth_um,
                        ),
                        wavelengths_m=wavelengths_m,
                    )[2]
                    if params.spectrograph == "awg"
                    else 1.0,
                ),
                dark_rate_hz_per_arm_port=_readout_dark_rate_hz_per_arm_port(
                    params, wl_design_m=wl_design_m, wavelengths_m=wavelengths_m,
                ),
                stage_name=self.type_name,
            )
            sensitivity = {**sensitivity, SPECTRO_TRIM_KEY: trim.leakage_per_arm}
            metrics = _arm_combined_with_index(
                evaluate, u_stack, arms_for_combine, key_weights=key_weights,
            )
        disk_leak_per_wl = np.asarray(metrics["disk_leak_per_wl"], dtype=np.float64)
        disk_leak = float(np.mean(disk_leak_per_wl))
        realized_spectro_floor, realized_spectro_floor_model, spectro_leak_rms = (
            metrics["realized_floor"]
        )
        trim_floor_change = realized_spectro_floor - metrics_without_trim["realized_floor"][0]
        band_disk_leak_per_wl = np.asarray(
            metrics["band_disk_leak_per_wl"], dtype=np.float64
        )
        band_disk_leak = float(np.mean(band_disk_leak_per_wl))
        disk_leak_diameters_mas = _disk_leak_diameter_grid_mas(
            state.scene.star_angular_diameter_mas, params,
        )
        disk_leak_per_wl_vs_diameter, disk_leak_quadrature = _disk_leak_per_wl_vs_diameter(
            chips=[
                (
                    [arm_disk_stacks[a] for a in sorted(arm_disk_stacks)],
                    arms_for_combine,
                )
            ],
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
            star_point_factors=star_factor_wl,
            scene_diameter_mas=state.scene.star_angular_diameter_mas,
        )
        (
            optimizer_disk_leak_vs_diameter,
            optimizer_quadrature,
            null_constraint_leak_vs_diameter,
        ) = _optimizer_disk_surfaces(
            opt_grids=[opt_grid],
            arm_opt_stacks=[[arm_opt_stacks[a] for a in sorted(arm_opt_stacks)]],
            arms_combine=[opt_grid.restrict_arms(arms_for_combine)],
            arms_rows=arms,
            full_leak=disk_leak_per_wl_vs_diameter,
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
            star_point_factors=star_factor_opt,
            null_reference_ratio=null_reference_ratio,
            scene_diameter_mas=state.scene.star_angular_diameter_mas,
        )
        disk_leak_per_wl_vs_diameter = disk_leak_per_wl_vs_diameter[0]
        optimizer_disk_leak_vs_diameter = optimizer_disk_leak_vs_diameter[0]
        null_constraint_leak_vs_diameter = null_constraint_leak_vs_diameter[0]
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
        coherent_static_leak_for_rates = static_leak_fraction_for_rates
        static_leak_per_wl = np.asarray(
            band_metrics["static_leak_fraction_per_wavelength"], dtype=np.float64
        )
        incoherent = metrics.get("incoherent_leak_per_wl", {})
        rate_weights = detected_stellar_rate_by_wavelength_hz / detected_stellar_rate_hz
        nulled_static_per_wl = static_leak_per_wl.copy()
        extra_static: dict[str, NDArray[np.float64]] = {}
        if pointing_terms is not None:
            # The static speckle is in the star's field the chip nulled; what
            # it cannot null is the drift within a calibration and the error
            # of the field estimate the chip nulls against.
            extra_static["drift"] = params.static_speckle_drift_fraction * incoherent["static"]
            extra_static["calibration"] = np.full(
                wavelengths_m.size,
                calibration_noise_leak,
            )
            for values in extra_static.values():
                static_leak_per_wl = static_leak_per_wl + values
                static_leak_fraction_for_rates += float(rate_weights @ values)
        mc_ran = all(d.get("mc_result") is not None for d in metrics["realized_floor_details"])
        # The MC carries the halo and the tracked chromatic piston when it
        # runs; the chromatic slope (an OPD that changes with wavelength) is
        # never in it.
        dynamic_lines = [
            incoherent[t]
            for t in ((*_HALO_TERMS, "chromatic") if not mc_ran else ()) + ("chromatic_slope",)
            if t in incoherent
        ]
        if dynamic_lines:
            realized_spectro_floor += float(rate_weights @ sum(dynamic_lines))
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
            state=state if tracking is None else tracking.state,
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
        optical = _broadband_optical_throughput(params)
        snr_breakdown = _compute_snr(
            planet_rate_hz=optical * planet_signal_rate_hz,
            leakage_rate_hz=optical * leakage_rate_hz,
            dark_rate_hz_per_port=params.n_dark_count_hz * n_pol_arms,
            sky_rate_hz_per_port=optical * sky_rate_hz_per_spectro_port,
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
        speckle_drift_var = 0.0
        if pointing_terms is not None and params.static_speckle_drift_fraction > 0.0:
            # The drifted speckle is a circular Gaussian field in the port, so
            # its leak fluctuates by its own mean, and each calibration resets
            # it: a slow OU term with the calibration time as its correlation
            # time, beside the configured leakage drift. The AWG per-bin SNR
            # and characterization.hdc_ccf see only the configured drift.
            speckle_drift_var = leakage_drift_variance(
                drift_fraction=1.0,
                leakage_rate_hz=optical
                * float(rate_weights @ extra_static["drift"])
                * detected_stellar_rate_hz,
                integration_time_s=float(detector["integration_time_s"]),
                correlation_time_s=float(params.calibration_time_s),
            )
            noise_var = speckle_drift_var + sum(
                float(snr_breakdown[k])
                for k in ("S", "B", "D", "Sky", "systematic_var", "leakage_drift_var")
            )
            signal = float(snr_breakdown["S"])
            snr_breakdown["snr"] = (
                signal / math.sqrt(noise_var) if noise_var > 0.0 and signal > 0.0 else 0.0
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
                wavelengths_m=wavelengths_m,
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
            **_tracker_source_metadata(state, params, result),
            "spectro_disk_leak": float(disk_leak),
            "spectro_disk_leak_per_wavelength": disk_leak_per_wl.astype(
                np.float64, copy=True,
            ),
            "spectro_band_disk_leak": float(band_disk_leak),
            "spectro_band_disk_leak_per_wavelength": band_disk_leak_per_wl.astype(
                np.float64, copy=True,
            ),
            # Static spectro leak per wavelength on this retuned chip for other
            # stellar diameters (the chip is not retuned per diameter). Row 0
            # (diameter 0) is the on-axis null, the point-source static leak;
            # other rows are the disk leak. At the scene diameter: the row
            # mean is spectro_band_disk_leak, the mean over
            # spectro_disk_leak_wavelength_indices is spectro_disk_leak, and
            # the spectro_static_leak_wavelength_weights sum is
            # spectro_static_leak_fraction.
            "disk_leak_diameters_mas": disk_leak_diameters_mas,
            "spectro_disk_leak_per_wl_vs_diameter": disk_leak_per_wl_vs_diameter,
            "disk_leak_vs_diameter_n_radial": disk_leak_quadrature[:, 0].copy(),
            "disk_leak_vs_diameter_n_pa": disk_leak_quadrature[:, 1].copy(),
            "spectro_disk_leak_wavelength_indices": (
                np.asarray(broadband_indices, dtype=np.intp).copy()
                if params.broadband_n_wavelengths > 1
                else np.array([design_index], dtype=np.intp)
            ),
            "spectro_static_leak_wavelength_weights": (
                detected_stellar_rate_by_wavelength_hz / detected_stellar_rate_hz
            ),
            # Knots between 0 and the scene diameter; 0 means the grid holds
            # only those two measured endpoints, not a curve to interpolate.
            "disk_leak_vs_diameter_n_knots": int(params.disk_leak_vs_diameter_n),
            # The physical disk leak at the optimizer's own wavelengths (the
            # design wavelength itself when it is off the detector grid),
            # (n_d, n_opt), row 0 the on-axis null; its quadrature per
            # diameter. Design static leak at diameter d, per bin first:
            # d > 0, the mean over optimizer bins; d == 0 exactly, the bin at
            # spectro_optimizer_design_position. spectro_design_static_leak_vs_diameter
            # is that reduction on this grid.
            "spectro_optimizer_wavelengths_m": opt_grid.wavelengths_m.copy(),
            "spectro_optimizer_design_position": int(opt_grid.design_position),
            "spectro_optimizer_disk_leak_vs_diameter": optimizer_disk_leak_vs_diameter,
            "spectro_optimizer_disk_leak_n_radial": optimizer_quadrature[:, 0].copy(),
            "spectro_optimizer_disk_leak_n_pa": optimizer_quadrature[:, 1].copy(),
            "spectro_design_static_leak_vs_diameter": _design_static_vs_diameter(
                disk_leak_diameters_mas,
                optimizer_disk_leak_vs_diameter,
                opt_grid.design_position,
            ),
            # What the optimizer's null constraint measures for a star of
            # each diameter, (n_d, n_opt): the physical disk leak above when
            # it constrains the physical disk, else the configured rows (the
            # on-axis row alone when disk rows are off, the equalized proxy).
            # Null margin at d: null_floor - spectro_optimizer_null_weights
            # @ row d; optimization_constraint_margin at the scene diameter.
            # It is binding only when enforce_null_constraint is true.
            "spectro_optimizer_null_weights": opt_grid.null_weights.copy(),
            "spectro_null_constraint_leak_vs_diameter": null_constraint_leak_vs_diameter,
            "realized_spectro_floor": float(realized_spectro_floor),
            "realized_spectro_floor_model": realized_spectro_floor_model,
            "spectro_design_static_leak_fraction": float(static_leak_fraction),
            "spectro_design_leak_fraction": float(spectro_design_leak_fraction),
            "spectro_static_leak_fraction": static_leak_fraction_for_rates,
            "spectro_leak_fraction": float(spectro_leak_fraction),
            # Before the spectro port's own trim, which changes only the
            # realized floor (equal to the above without it).
            "realized_spectro_floor_without_trim": float(
                realized_spectro_floor - trim_floor_change
            ),
            "spectro_leak_fraction_without_trim": float(
                spectro_leak_fraction - trim_floor_change
            ),
            **_mesh_tracking_payload(
                state=state,
                params=params,
                detection_sensitivity=detection_sensitivity,
                tracking=tracking,
                trim=trim,
                combine_weights=(
                    np.ones(1) if arms_for_combine is None else arms_for_combine.weights
                ),
            ),
            "spectro_band_static_leak_fraction": static_leak_fraction_for_rates,
            # Audit margin against the FULL detector grid, mirroring the
            # curve stage's full_band_constraint_margin_per_anchor: with the
            # cheap design-bin objective, optimization_constraint_margin
            # reflects design-bin feasibility only (review 2026-06-10
            # Issue 22).
            "full_band_constraint_margin": float(
                params.null_floor - float(coherent_static_leak_for_rates) / null_reference_ratio
            ),
            "full_band_constraint_margin_model": (
                "full detector-grid static spectro leakage the chip's null "
                "constraint sees, the nulled star alone (without the drift and "
                "calibration-noise lines that spectro_band_static_leak_fraction "
                "adds under planet pointing): null_floor - "
                "spectro_nulled_static_leak_fraction / null_floor_reference_ratio "
                "(both 1 and spectro_band_static_leak_fraction on the star)"
            ),
            "spectro_band_leak_fraction": float(spectro_leak_fraction),
            "spectro_band_on_axis_null_depth": float(
                band_metrics["on_axis_null_depth"]
            ),
            "spectro_on_axis_null_depth_per_wavelength": np.asarray(
                band_metrics["on_axis_null_per_wavelength"],
                dtype=np.float64,
            ),
            "spectro_static_leak_fraction_per_wavelength": static_leak_per_wl,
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
            # The rates above are pre-spectrograph. The SNR terms below carry
            # broadband_optical_throughput (awg_throughput when
            # broadband_through_awg, else 1) on every optical term.
            "broadband_through_awg": bool(params.broadband_through_awg),
            "broadband_optical_throughput": float(optical),
            "integration_time_s": integration_time_s,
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
            "static_speckle_drift_var": float(speckle_drift_var),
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
            # Acceptable apart from the null-margin test (tracker included);
            # None when the optimizer result does not report it. The null
            # verdict is then margin >= -spectro_null_feasibility_tolerance.
            "spectro_candidate_valid": _candidate_valid(result),
            "spectro_null_feasibility_tolerance": _null_feasibility_tolerance(
                params.null_floor
            ),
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
        if pointing_terms is not None or params.chromatic_piston:
            payload.update(
                _pointing_payload(
                    params=params,
                    acceptance=acceptance,
                    pointing=pointing_terms,
                    incoherent=incoherent,
                    rate_weights=rate_weights,
                    coherent_static_leak=coherent_static_leak_for_rates,
                    nulled_static_per_wl=nulled_static_per_wl,
                    extra_static=extra_static,
                    null_reference_ratio=null_reference_ratio,
                    coupled_stellar_rate_hz=coupled_stellar_rate_hz,
                    halo_mc_floor=metrics.get("halo_mc_floor"),
                    tracker_diag=tracker_diag,
                )
            )
        results = state.results.add_component(component_name, payload)
        return replace(state, results=results)


# Stage-local keys that _with_pointing_terms adds to its copy of the
# sensitivity payload, which carries every MC input down the call chain.
_HALO_RELATIVE_RMS_KEY = "characterization_halo_relative_rms"
_HALO_BANDWIDTH_KEY = "characterization_halo_bandwidth_hz"
_STAR_FACTOR_KEY = "characterization_star_field_factors"
_CHROMATIC_FREQUENCY_HZ = np.geomspace(1.0e-4, 200.0, 400)
_HALO_TERMS = ("temporal", "wfs_noise", "fitting")
_HALO_MAX_K_TIMES_D = 60.0  # |c(s)|^2 falls as s^-3; the fitting tail beyond is negligible
_HALO_NODES = 5  # wavelengths the halo integral is evaluated at, then interpolated


@dataclass(frozen=True)
class _PointingTerms:
    """Stellar coupling terms of an off-axis pointing, per detector bin.

    Every field and leak here is referred to the star-centered coupled star,
    ``base_amplitudes`` (the mode's on-axis coupling), which stays finite at
    every pointing. ``acceptance`` carries the drawn static speckle as its
    ``star_static_field``, so the star's input field from disk point ``q`` is
    ``base * acceptance.star_amplitude(q)``: the coherent ``c(q - p) / c(0)``
    plus the speckle. ``star_factors`` is that field at the disk center over
    ``base``, ``(n_wl, M)``; ``star_power_ratio`` is its power over the
    star-centered star's, ``coherent_power_ratio`` the coherent part's. The
    relative variances are per sub-aperture field variances over the
    star-centered coupled star, by AO term, and for the static allowance's
    ensemble (the un-nulled diagnostic).
    """

    acceptance: ModeAcceptance
    star_factors: NDArray[np.complex128]
    star_power_ratio: NDArray[np.float64]
    coherent_power_ratio: NDArray[np.float64]
    halo_relative_variance: dict[str, NDArray[np.float64]]
    static_relative_variance: NDArray[np.float64]
    halo_correlation_time_s: float
    static_speckle_model: str

    @property
    def halo_bandwidth_hz(self) -> float:
        """``1 / (2 tau_I)``, the ``sigma^2 / (2 f T)`` convention."""

        return 0.5 / self.halo_correlation_time_s


@dataclass(frozen=True)
class _ChromaticPiston:
    """Chromatic piston on this chip, as OPD variances per unit differential
    direction (sub-aperture pistons relative to their mean, ``(I - J/n)``):
    ``tracked_m2`` what this chip's own tracker leaves of the design-bin
    remainder, ``slope_m2`` per detector bin what no scalar trim removes."""

    tracked_m2: float
    slope_m2: NDArray[np.float64]


def _mode_acceptance(
    state: SimulationState,
    params: Any,
    *,
    subaperture_shape: str,
    separation_rad: float,
    position_angle_rad: float,
    wl_design_m: float,
) -> ModeAcceptance | None:
    """The modes' acceptance: pointed at the planet for ``pointing =
    "planet"``, else the star-centered iris (``None`` when it is open).

    The grating's walk-off uses the nominal coupler of an upstream
    ``injection.grating_coupler``; its dispersion axis lies at
    ``grating_dispersion_axis_offset_deg`` from the star-planet line. Field
    rotation turns the line against the chip over a track unless the chip
    is derotated; the angle here is the one held.
    """

    iris = mode_acceptance_from_state(state)
    if params.pointing == "star":
        return iris
    if subaperture_shape == "sector":
        raise ValueError("characterization.spectro: pointing = 'planet' needs circular sub-apertures.")
    center_m = length_m = None
    for payload in state.field.components.values():
        if isinstance(payload, Mapping) and "passband_length_um" in payload:
            center_m = float(payload["center_wavelength_um"]) * 1.0e-6
            length_m = float(payload["passband_length_um"]) * 1.0e-6
    return ModeAcceptance(
        pointing_rad=(
            separation_rad * math.sin(position_angle_rad),
            separation_rad * math.cos(position_angle_rad),
        ),
        iris_fraction=1.0 if iris is None else iris.iris_fraction,
        mode_matched_wavelength_m=wl_design_m,
        dispersion_axis_pa_rad=position_angle_rad
        + math.radians(params.grating_dispersion_axis_offset_deg),
        grating_center_wavelength_m=center_m,
        grating_passband_length_m=length_m,
    )


def _wavefront_component_with(state: SimulationState, key: str) -> Mapping[str, Any]:
    for payload in state.wavefront.components.values():
        if isinstance(payload, Mapping) and key in payload:
            return payload
    raise ValueError(f"characterization.spectro: no wavefront component publishes {key!r}.")


def _wind_speed_m_s(state: SimulationState, ao: Mapping[str, Any]) -> float:
    model = ao.get("piston_temporal_model", {}) or {}
    return float(
        model.get("wind_speed_m_s")
        or _wavefront_component_with(state, "wind_speed_m_s")["wind_speed_m_s"]
    )


def _pointing_terms(
    state: SimulationState,
    params: Any,
    acceptance: ModeAcceptance,
    *,
    sub_diameters_m: NDArray[np.float64],
    aperture_weight: NDArray[np.float64],
    wavelengths_m: NDArray[np.float64],
    extra_wavelengths_m: NDArray[np.float64],
    wl_design_m: float,
    positions_m: NDArray[np.float64],
    base_amplitudes: NDArray[np.float64],
) -> _PointingTerms:
    """Star coupling, AO halo, and static speckle of an off-axis pointing.

    The static speckle is the field one fixed screen (``static_speckle_seed``,
    the same optics in every sweep cell) couples into each off-axis mode, by
    direct overlap (``screen_coupled_field``): part of the star's static input
    field (the acceptance's ``star_static_field``, tabulated on the detector
    grid and ``extra_wavelengths_m``), which the retuned chip nulls with the
    coherent star. What survives is its chromatic part that one chip setting
    cannot follow, the calibration noise, and ``static_speckle_drift_fraction``
    of it (``_pointing_payload``).

    The halo is the first-order field the residual phase couples into the
    off-axis mode (``phase_screen_coupling_variance``), with each AO term's
    spatial PSD from ``ao.pyramid_wfs``. It is taken independent between
    sub-apertures: for the servo-lag spectrum at Proxima b's 1.69 lambda/d the
    translated aperture kernels of nearest neighbours (7.24 m) correlate at
    about 0.3% along the offset and 3% across it. Its leak decorrelates with
    the intensity correlation time of ``halo_intensity_correlation_time_s``
    (frozen flow at the AO wind speed, all three terms; the WFS noise
    decorrelates faster than frozen flow, so this is conservative for it).
    The static wavefront allowance has no spectrum upstream; it is assigned
    ``k^p`` on ``[static_speckle_k_low_m_inv, k_dm]`` (default ``p = -2``,
    the slope of polishing and non-common-path errors, from
    ``1 / D_telescope``). That spectrum is an assumption, and the speckle
    scales with it.

    Approximations. The static screen is evaluated at the stellar disk's
    center and its field added to every disk point; each point would couple
    the screen through its own overlap, which matters where the coherent
    coupling has a zero inside the disk. The halo and the static field are
    computed without the grating walk-off; that holds to first order with the
    dispersion axis perpendicular to the offset
    (``grating_dispersion_axis_offset_deg = 90``). The halo uses the
    aperture-weighted mean diameter for every mode, so unequal diameters
    straddling a coupling zero lose their per-aperture signs.
    """

    from nullsim.physics.offset_pointing import (
        StaticStarField,
        halo_intensity_correlation_time_s,
        phase_screen_coupling_variance,
        power_law_phase_psd,
        power_law_phase_screen,
        screen_coupled_field,
    )
    from nullsim.physics.ruilier_cassaing import pupil_mode_overlap
    from nullsim.stages.ao.pyramid_wfs import _residual_spatial_spectra

    weights = aperture_weight / float(np.sum(aperture_weight))
    diameters = np.asarray(sub_diameters_m, dtype=np.float64)
    d = float(weights @ diameters)
    coherent_power_ratio = np.array(
        [
            sum(
                float(np.sum(weights[diameters == dd])) * acceptance.star_power_ratio(float(dd), wl)
                for dd in np.unique(diameters)
            )
            for wl in wavelengths_m
        ]
    )

    ao = _wavefront_component_with(state, "residual_phase_variance_rad2")
    ao_grid_m = np.asarray(ao["wavelength_grid_um"], dtype=np.float64) * 1.0e-6
    residual = ao["residual_phase_variance_rad2"]
    strehl = np.asarray(
        ao.get("subaperture_strehl_ratio", ao.get("strehl_ratio")), dtype=np.float64
    )
    spectra = _residual_spatial_spectra(float(ao["actuator_pitch_m"]))
    k_dm = spectra["temporal"][2]
    k_low_static = params.static_speckle_k_low_m_inv
    if k_low_static is None:
        k_low_static = 1.0 / float(
            _wavefront_component_with(state, "aperture_diameter_m")["aperture_diameter_m"]
        )
    spectra = {**spectra, "static": (params.static_speckle_psd_exponent, k_low_static, k_dm)}
    offset_rad = math.hypot(*acceptance.pointing_rad)
    iris = acceptance.iris_fraction

    def strehl_at(wl: float) -> float:
        return float(np.interp(wl, ao_grid_m, np.atleast_1d(strehl)))

    def on_axis(wl: float) -> float:
        """The star-centered coupled amplitude per incident light, no walk-off."""
        rho = acceptance.pupil_to_mode_ratio(wl)
        return math.sqrt(strehl_at(wl)) * float(
            pupil_mode_overlap((0.0, 0.0), iris_fraction=iris, pupil_to_mode_ratio=rho).real
        )

    def term_psd(term: str, wl: float):
        exponent, k_low, k_high = spectra[term]
        variance = float(np.interp(wl, ao_grid_m, np.atleast_1d(residual[term])))
        return power_law_phase_psd(variance, exponent, k_low, k_high), variance, k_high

    nodes = np.unique(np.round(np.linspace(0, wavelengths_m.size - 1, min(_HALO_NODES, wavelengths_m.size))))
    node_wl = wavelengths_m[nodes.astype(int)]
    relative: dict[str, NDArray[np.float64]] = {}
    for term in (*_HALO_TERMS, "static"):
        values = []
        for wl in node_wl:
            psd, variance, k_high = term_psd(term, float(wl))
            v = phase_screen_coupling_variance(
                offset_rad * d / wl,
                psd,
                sub_diameter_m=d,
                k_max_m_inv=min(k_high, _HALO_MAX_K_TIMES_D / d),
                iris_fraction=iris,
                pupil_to_mode_ratio=acceptance.pupil_to_mode_ratio(wl),
            ) if variance > 0.0 else 0.0
            values.append(v / on_axis(float(wl)) ** 2)
        relative[term] = np.interp(wavelengths_m, node_wl, values)

    halo_psds = [term_psd(t, wl_design_m)[0] for t in _HALO_TERMS]
    halo_tau_s = halo_intensity_correlation_time_s(
        offset_rad * d / wl_design_m,
        lambda k: sum(psd(k) for psd in halo_psds),
        sub_diameter_m=d,
        k_max_m_inv=_HALO_MAX_K_TIMES_D / d,
        wind_speed_m_s=_wind_speed_m_s(state, ao),
        iris_fraction=iris,
        pupil_to_mode_ratio=acceptance.pupil_to_mode_ratio(wl_design_m),
    )

    # The static screen: one draw over the whole pupil, so neighbours share
    # its large scales. Extent four times the lowest frequency's period;
    # pixels resolve both the sub-aperture and the DM cutoff.
    mid = len(ao_grid_m) // 2
    static_opd_m = math.sqrt(float(np.atleast_1d(residual["static"])[mid])) * ao_grid_m[mid] / (
        2.0 * math.pi
    )
    extent = 4.0 / k_low_static
    n_grid = int(2 ** math.ceil(math.log2(extent / min(d / 32.0, 0.5 / k_dm))))
    unit_screen = power_law_phase_screen(
        power_law_phase_psd(1.0, params.static_speckle_psd_exponent, k_low_static, k_dm),
        extent_m=extent,
        n_grid=n_grid,
        seed=params.static_speckle_seed,
    )
    ap, bp = acceptance.pointing_rad

    def speckle(wl: float) -> NDArray[np.complex128]:
        return screen_coupled_field(
            unit_screen * (2.0 * math.pi * static_opd_m / wl),
            extent,
            positions_m,
            sub_diameter_m=d,
            offset_lambda_over_d=(-ap * d / wl, -bp * d / wl),
            iris_fraction=iris,
            pupil_to_mode_ratio=acceptance.pupil_to_mode_ratio(wl),
        ) / on_axis(wl)

    table_wl = np.unique(np.concatenate([wavelengths_m, np.atleast_1d(extra_wavelengths_m)]))
    speckled = replace(
        acceptance,
        star_static_field=StaticStarField(
            wavelengths_m=tuple(float(w) for w in table_wl),
            values=tuple(tuple(complex(v) for v in speckle(float(w))) for w in table_wl),
        ),
    )
    star_factors = np.array(
        [speckled.star_amplitude(0.0, 0.0, diameters, float(wl)) for wl in wavelengths_m]
    )
    b2 = np.asarray(base_amplitudes, dtype=np.float64) ** 2
    return _PointingTerms(
        acceptance=speckled,
        star_factors=star_factors,
        star_power_ratio=(np.abs(star_factors) ** 2 @ b2) / float(np.sum(b2)),
        coherent_power_ratio=coherent_power_ratio,
        halo_relative_variance={t: relative[t] for t in _HALO_TERMS},
        static_relative_variance=relative["static"],
        halo_correlation_time_s=halo_tau_s,
        static_speckle_model=(
            f"static WFE allowance ({static_opd_m * 1e9:.1f} nm) as one screen "
            f"k^{params.static_speckle_psd_exponent:g} on [{k_low_static:.4g}, "
            f"{k_dm:.4g}] cycles/m (assumed spectrum, seed "
            f"{params.static_speckle_seed}), coupled by direct overlap at the disk "
            "center, added to every disk point, and nulled with the star"
        ),
    )


def _with_star_factors(
    sensitivity: Mapping[str, Any], field: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """The MC's stellar field times the offset star's input factors
    (``_STAR_FACTOR_KEY``, ``(n_wl, M)``, relative to the star-centered
    coupled star), as an ``(n_az, n_wl, M)`` field."""

    factors = sensitivity.get(_STAR_FACTOR_KEY)
    if factors is None:
        return field
    f = np.asarray(field, dtype=np.complex128)
    if f.ndim == 1:
        f = f[np.newaxis, np.newaxis, :]
    elif f.ndim == 2:
        f = f[:, np.newaxis, :]
    return f * np.asarray(factors, dtype=np.complex128)[np.newaxis]


def _calibration_noise_leak(
    u_stack: NDArray[np.complex128],
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    mode_group_indices: NDArray[np.intp] | None,
    *,
    n_arms: int,
    stellar_rate_hz: float,
    calibration_time_s: float,
    n_coefficients: int,
) -> float:
    """Spectro leak from nulling an estimated, not the true, stellar input field.

    What the chip is assumed to know: its own unitary at every wavelength
    exactly, and a fixed basis of ``n_coefficients`` spectral shapes, known
    in advance, that spans each physical input's field across the band (the
    subspace analysis of tests/physics/notes/offset_pointing.md needs two
    for the planet-centered O2 field). What it estimates: the complex
    coefficient of every shape at every physical input, from its own
    bright-port photons over one calibration, quantum-limited (heterodyne,
    ``E|da|^2 = 1`` photon per coefficient; an ideal measurement of only the
    needed quadratures halves it), errors independent between coefficients
    and inputs, no photons spent on probing beyond the calibration exposure.
    Errors split over duplicated inputs in proportion to their amplitudes.
    Nulling the estimate leaves ``n_coefficients sum_g |sum_{m in g} U_sm
    b_m|^2 / sum_{m in g} b_m^2`` photons in the spectro ports per
    calibration and arm, whatever the star's brightness. Returned as a
    fraction of ``stellar_rate_hz`` (both arms) over the band:
    ``n_arms n_coefficients G / (R T)``, ``G`` averaged over the band.
    """

    b = np.asarray(base_amplitudes, dtype=np.float64)
    groups = np.arange(b.size) if mode_group_indices is None else np.asarray(mode_group_indices)
    rows = np.asarray(u_stack)[np.asarray(spectro_idx)]  # (n_s, M, n_wl)
    g_sum = 0.0
    for g in np.unique(groups):
        members = groups == g
        proj = np.einsum("smk,m->sk", rows[:, members], b[members])
        g_sum += np.sum(np.abs(proj) ** 2, axis=0) / float(np.sum(b[members] ** 2))
    return float(
        n_arms * n_coefficients * np.mean(g_sum) / (stellar_rate_hz * calibration_time_s)
    )


def _incoherent_port_leak(
    stacks: Sequence[NDArray[np.complex128]],
    field: NDArray[np.complex128],
    mode_group_indices: NDArray[np.intp] | None,
    port_indices: NDArray[np.intp],
    variance: NDArray[np.float64],
    *,
    reference_power: float,
    remove_mean: bool = False,
) -> NDArray[np.float64]:
    """Mean port leak of a fluctuation independent between physical inputs.

    Input ``m`` of physical group ``g`` carries ``field_m z_g`` with
    ``E|z_g|^2 = variance`` per bin and ``z_g`` shared by the duplicated
    copies of one physical input, so the copies interfere:
    ``sum_p sum_g |sum_{m in g} U_pm field_m|^2 variance``. With
    ``remove_mean`` the ``z_g`` have covariance ``variance (I - J/n_g)``
    (pistons referred to their mean), which subtracts
    ``|sum_g sum_{m in g} U_pm field_m|^2 variance / n_g``. Divided by
    ``reference_power`` and averaged over the transport states in ``stacks``
    (static factors folded in). ``field`` is ``(M,)`` or ``(n_wl, M)``.
    """

    m = np.asarray(stacks[0]).shape[1]
    groups = np.arange(m) if mode_group_indices is None else np.asarray(mode_group_indices)
    one_hot = (groups[:, np.newaxis] == np.unique(groups)[np.newaxis, :]).astype(np.float64)
    amp = np.asarray(field, dtype=np.complex128)
    amp = np.broadcast_to(amp if amp.ndim == 2 else amp[np.newaxis], (np.asarray(stacks[0]).shape[2], m))
    per_state = []
    for u in stacks:
        rows = np.asarray(u)[port_indices]  # (n_p, M, n_wl)
        grouped = np.einsum("pmk,km,mg->pkg", rows, amp, one_hot)
        leak = np.sum(np.abs(grouped) ** 2, axis=(0, 2))
        if remove_mean:
            leak = leak - np.sum(np.abs(np.sum(grouped, axis=2)) ** 2, axis=0) / one_hot.shape[1]
        per_state.append(leak)
    return np.mean(per_state, axis=0) / float(reference_power) * np.asarray(variance)


def _unique_physical_positions(positions_m: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.unique(np.round(np.asarray(positions_m, dtype=np.float64)[:, :2], 9), axis=0)


@lru_cache(maxsize=8)
def _mean_referenced_raw_piston_psd(
    positions_bytes: bytes, n: int, r0_m: float, outer_scale_m: float, wind_m_s: float, d_m: float
) -> NDArray[np.float64]:
    from nullsim.physics.chromatic_piston import mean_referenced_piston_psd_m2_per_hz

    positions = np.frombuffer(positions_bytes, dtype=np.float64).reshape(n, 2)
    return mean_referenced_piston_psd_m2_per_hz(
        _CHROMATIC_FREQUENCY_HZ,
        positions,
        r0_500nm_m=r0_m,
        outer_scale_m=outer_scale_m,
        wind_speed_m_s=wind_m_s,
        aperture_diameter_m=d_m,
    )


def _fringe_observability_payload(state: SimulationState) -> tuple[str, Mapping[str, Any]]:
    """The tracker's observability payload, found as ``sensitivity.detection_curve``
    finds it. Planet pointing and the chromatic piston need its pooled band
    shares, so a missing payload raises rather than assuming this band tracks
    alone."""

    from nullsim.stages.sensitivity.detection_curve import _find_fringe_observability_payload

    try:
        return _find_fringe_observability_payload(state, "characterization.spectro")
    except ValueError as exc:
        raise ValueError(
            "characterization.spectro: pointing = 'planet' and chromatic_piston "
            "need the fringe tracker's per-band information shares "
            "(pooled_band_information_share), published by an upstream "
            "diagnostics.fringe_observability stage; none was found in the results."
        ) from exc


def _tracker_and_chromatic_terms(
    state: SimulationState,
    sensitivity: Mapping[str, Any],
    params: Any,
    *,
    pointing: _PointingTerms | None,
    star_centered_rate_by_wavelength_hz: NDArray[np.float64],
    coupled_stellar_rate_hz: float,
    positions_m: NDArray[np.float64],
    sub_diameters_m: NDArray[np.float64],
    wavelengths_m: NDArray[np.float64],
    wl_design_m: float,
    iris_fraction: float,
) -> tuple[NDArray[np.float64] | None, _ChromaticPiston | None, dict[str, Any]]:
    """Extra common-to-arms piston covariance of the retuned chip, its
    chromatic piston, and diagnostics.

    Tracker: with an off-axis pointing this chip contributes only its star
    coupling ratio ``r`` of its pooled photons. The CRLB scales by
    ``kappa = 1 / ((1 - s) + s r)`` with ``s`` this band's share of the pooled
    Fisher information (``diagnostics.fringe_observability``), and the
    covariance is re-solved through sensitivity's causal Wiener estimator (or
    scaled by ``kappa`` for the other predictive models), each solution
    bounded by sensitivity's piston RMS floor before differencing. The rescale is exact
    only when this band's Fisher matrix is a multiple of the pooled one; the
    general update is ``F' = F - F_b + r F_b`` before the temporal estimator,
    and a retuned chip or the speckle can redistribute this band's
    information between differential directions.

    Chromatic piston (``physics.chromatic_piston.chromatic_piston_fractions``):
    the tracker's achromatic correction, referred to the information-weighted
    refractivity of the other pooled bands, leaves a fraction of the raw
    atmospheric piston on this band; optional feed-forward of the dry term
    from that estimate is one scalar trim at the design bin with a fractional
    calibration error. This chip tracks the design-bin remainder on its own
    starlight with the causal Wiener error plus the tracker loop latency's
    structure function. Its sensor is ideal: each physical input's phase is
    measured with variance one over the photons that input delivers (the
    detected coupled stellar rate of both arms over the inputs), so every
    unit differential direction has noise density ``2 (lambda / 2 pi)^2 n /
    R``. The raw piston is the pupil-mean-referenced von Karman spectrum of
    the sub-apertures (through the iris when one is set) under frozen flow,
    whose per-aperture value is ``(n - 1) / n`` of a unit differential
    direction's. The dispersion slope across the band is untracked.
    """

    from nullsim.physics.chromatic_piston import (
        chromatic_piston_fractions,
        ciddor_refractivity,
    )
    from nullsim.physics.fringe_tracking import (
        causal_wiener_dc_error_density,
        causal_wiener_mmse,
        half_variance_frequency_hz,
        structure_function,
    )
    from nullsim.stages.sensitivity.detection_curve import (
        _causal_wiener_covariance_m2,
        _floor_piston_covariance_m2,
    )

    stage = "characterization.spectro"
    shared = _optional_matrix(sensitivity.get("shared_piston_opd_covariance_m2"))
    if shared is None:
        shared = _optional_matrix(sensitivity.get("ao_piston_opd_covariance_m2"))
    obs_name, obs = _fringe_observability_payload(state)
    shares = np.asarray(obs.get("pooled_band_information_share", ()), dtype=np.float64)
    is_current = np.asarray(obs.get("pooled_band_is_current", ()), dtype=bool)
    diag: dict[str, Any] = {}
    delta: NDArray[np.float64] | None = None
    tracker_var_m2 = tracker_bw_hz = None

    if pointing is not None:
        rates = np.asarray(star_centered_rate_by_wavelength_hz, dtype=np.float64)
        r = float(rates @ pointing.star_power_ratio / np.sum(rates))
        s_band = float(shares[is_current].sum()) if shares.size else 1.0
        # (1 - s) + s r, not 1 - s (1 - r): the latter rounds to zero for s = 1
        # and r below machine epsilon.
        information = (1.0 - s_band) + s_band * r
        if information <= 0.0:
            raise ValueError(
                f"{stage}: the offset pointing leaves the fringe tracker no "
                f"information (this band carries share {s_band:.3g} of the pooled "
                f"tracker information and couples star power ratio {r:.3g}); "
                "point closer to the star or pool another tracker band."
            )
        kappa = 1.0 / information
        piston_diag = sensitivity.get("ao_piston_residual") or {}
        model = piston_diag.get("fringe_observability_predictive_model")
        crlb = obs.get("piston_crlb_covariance_m2")
        if model == "causal_wiener" and crlb is not None:
            crlb = np.asarray(crlb, dtype=np.float64)
            # Sensitivity's RMS floor bounds each solution on its own before
            # they are differenced; scaling the difference by the base floor
            # scale would magnify a binding floor.
            floor_nm = float(piston_diag.get("fringe_observability_floor_nm", 0.0))
            base_w, _ = _causal_wiener_covariance_m2(
                state=state, payload=dict(obs), covariance_m2=crlb,
                temporal_sample_time_s=None, stage_name=stage,
            )
            scaled_w, scaled_diag = _causal_wiener_covariance_m2(
                state=state, payload=dict(obs), covariance_m2=kappa * crlb,
                temporal_sample_time_s=None, stage_name=stage,
            )
            base_w, _ = _floor_piston_covariance_m2(base_w, floor_nm)
            scaled_w, _ = _floor_piston_covariance_m2(scaled_w, floor_nm)
            scale = float(piston_diag.get("ao_piston_scale", 1.0)) ** 2
            delta = scale * (scaled_w - base_w)
            tracker_var_m2 = scale * float(np.trace(scaled_w))
            tracker_bw_hz = float(scaled_diag["fringe_observability_causal_wiener_bandwidth_hz"])
            method = "causal Wiener re-solved at kappa x CRLB"
        elif shared is not None:
            delta = (kappa - 1.0) * shared
            method = f"{model or 'published'} covariance scaled by kappa"
        else:
            method = "scalar piston RMS scaled by sqrt(kappa)"
        diag.update({
            "tracker_band_information_share": s_band,
            "tracker_band_information_share_source": (
                f"results.{obs_name}.pooled_band_information_share"
                if shares.size
                else f"results.{obs_name}: unpooled tracker, this band is the only tracker"
            ),
            "tracker_information_scale": float(kappa),
            "tracker_piston_rescale_method": method,
            "tracker_piston_delta_rms_nm": (
                None if delta is None
                else float(math.sqrt(max(np.trace(delta), 0.0) / delta.shape[0]) * 1.0e9)
            ),
        })

    chromatic = None
    if params.chromatic_piston:
        others = ~is_current if shares.size else np.zeros(0, dtype=bool)
        if not np.any(others):
            raise ValueError(
                "characterization.spectro: chromatic_piston needs pooled tracker "
                "bands other than this one (diagnostics.fringe_observability "
                "simultaneous_science_band_specs)."
            )
        centers_m = np.asarray(obs["pooled_band_center_um"], dtype=np.float64)[others] * 1.0e-6
        w = shares[others]
        tracked, slope, ff_error = chromatic_piston_fractions(
            wavelengths_m,
            wl_design_m,
            centers_m,
            w,
            water_fraction=params.chromatic_piston_water_fraction,
            feed_forward=params.chromatic_piston_feed_forward,
            feed_forward_error=params.chromatic_piston_feed_forward_error,
        )
        # The von Karman piston is path at 500 nm; the tracked path is at N_t.
        to_tracked = float(np.average(ciddor_refractivity(centers_m), weights=w)) / float(
            ciddor_refractivity(500.0e-9)
        )
        atmosphere = _wavefront_component_with(state, "r0_500nm_m")
        r0 = float(atmosphere["r0_500nm_m"]) * float(atmosphere.get("airmass", 1.0)) ** -0.6
        positions = _unique_physical_positions(positions_m)
        n_phys = positions.shape[0]
        raw_psd = _mean_referenced_raw_piston_psd(
            np.ascontiguousarray(positions).tobytes(), n_phys, r0,
            float(atmosphere["L0_m"]), float(atmosphere["wind_speed_m_s"]),
            float(np.mean(sub_diameters_m)) * float(iris_fraction),
        )
        f = _CHROMATIC_FREQUENCY_HZ
        mode_psd = raw_psd * to_tracked**2 * n_phys / (n_phys - 1.0)
        noise = (wl_design_m / (2.0 * math.pi)) ** 2 * 2.0 * n_phys / max(
            coupled_stellar_rate_hz, 1.0e-300
        )
        ft = _latest_fringe_tracking_payload(state) or {}
        latency_s = float(ft.get("loop_latency_s", 0.0) or 0.0)
        psd = tracked**2 * mode_psd
        tracked_m2 = causal_wiener_mmse(f, psd, noise) + (
            structure_function(f, psd, latency_s) if latency_s > 0.0 else 0.0
        )
        mode_var = float(np.trapezoid(mode_psd, f) + f[0] * mode_psd[0])
        chromatic = _ChromaticPiston(tracked_m2=float(tracked_m2), slope_m2=slope**2 * mode_var)
        chrom_cov = None
        if shared is not None:
            n = shared.shape[0]
            chrom_cov = tracked_m2 * (np.eye(n) - np.full((n, n), 1.0 / n))
            delta = chrom_cov if delta is None else delta + chrom_cov
        if tracker_var_m2 is not None and tracker_bw_hz:
            # One piston leg: the re-solved tracker residual and the chromatic
            # residual, variance-weighted harmonically (sigma^2 / (2 f T)).
            chrom_var = tracked_m2 * (n_phys - 1.0)
            density = causal_wiener_dc_error_density(float(psd[0]), noise)
            chrom_bw = tracked_m2 / density if density > 0.0 else math.inf
            tracker_bw_hz = (tracker_var_m2 + chrom_var) / (
                tracker_var_m2 / tracker_bw_hz + chrom_var / chrom_bw
            )
        diag.update({
            "chromatic_piston_feed_forward": bool(params.chromatic_piston_feed_forward),
            "chromatic_piston_feed_forward_error": float(params.chromatic_piston_feed_forward_error),
            "chromatic_piston_fraction": float(tracked),
            "chromatic_piston_feed_forward_error_fraction": float(ff_error),
            "chromatic_piston_slope_fraction_per_wavelength": slope.astype(np.float64),
            "chromatic_piston_raw_rms_nm": math.sqrt(mode_var * (n_phys - 1.0) / n_phys) * 1.0e9,
            "chromatic_piston_untracked_rms_nm": (
                tracked * math.sqrt(mode_var * (n_phys - 1.0) / n_phys) * 1.0e9
            ),
            "chromatic_piston_feed_forward_error_rms_nm": (
                ff_error * math.sqrt(mode_var * (n_phys - 1.0) / n_phys) * 1.0e9
            ),
            "chromatic_piston_residual_rms_nm": math.sqrt(tracked_m2 * (n_phys - 1.0) / n_phys) * 1.0e9,
            "chromatic_piston_slope_rms_nm_per_wavelength": (
                np.sqrt(chromatic.slope_m2 * (n_phys - 1.0) / n_phys) * 1.0e9
            ),
            "chromatic_piston_half_variance_frequency_hz": half_variance_frequency_hz(f, raw_psd),
            "chromatic_piston_tracking_rate_per_input_hz": float(coupled_stellar_rate_hz / n_phys),
            "chromatic_piston_latency_s": latency_s,
        })
    if tracker_bw_hz:
        diag["tracker_piston_bandwidth_hz"] = float(tracker_bw_hz)
    return delta, chromatic, diag


def _with_pointing_terms(
    sensitivity: Mapping[str, Any],
    *,
    pointing: _PointingTerms | None,
    chromatic: _ChromaticPiston | None,
    piston_delta_m2: NDArray[np.float64] | None,
    tracker_diag: Mapping[str, Any],
) -> dict[str, Any]:
    """A copy of the sensitivity payload carrying this stage's extra MC inputs:
    the halo's relative RMS and bandwidth, the star's input factors, and the
    extra piston of the retuned tracker and the chromatic piston. The extra
    covariance goes on every published covariance the MC may draw from, and
    the chromatic part also on the scalar piston RMS (with the tracker's
    ``sqrt(kappa)`` when no covariance exists); the MC uses a covariance
    when one is set, so either path counts it once. The piston leg's
    bandwidth follows the re-solved tracker."""

    out = dict(sensitivity)
    rms = np.asarray(
        _optional_array_or_scalar(out.get("ao_piston_opd_rms_per_sub_m"), default=0.0),
        dtype=np.float64,
    )
    if str(tracker_diag.get("tracker_piston_rescale_method", "")).startswith("scalar"):
        rms = rms * math.sqrt(float(tracker_diag["tracker_information_scale"]))
    if chromatic is not None:
        rms = np.sqrt(rms**2 + chromatic.tracked_m2)
    out["ao_piston_opd_rms_per_sub_m"] = rms
    if pointing is not None:
        out[_HALO_RELATIVE_RMS_KEY] = np.sqrt(sum(pointing.halo_relative_variance.values()))
        out[_HALO_BANDWIDTH_KEY] = float(pointing.halo_bandwidth_hz)
        out[_STAR_FACTOR_KEY] = pointing.star_factors
    if piston_delta_m2 is not None:
        n = piston_delta_m2.shape[0]
        for key in ("ao_piston_opd_covariance_m2", "shared_piston_opd_covariance_m2"):
            m = _optional_matrix(out.get(key))
            if m is not None and m.shape == (n, n):
                out[key] = m + piston_delta_m2
        joint = _optional_matrix(out.get("total_piston_opd_covariance_m2_joint"))
        if joint is not None and joint.shape[0] % n == 0:
            k = joint.shape[0] // n
            out["total_piston_opd_covariance_m2_joint"] = joint + np.tile(piston_delta_m2, (k, k))
    bw = tracker_diag.get("tracker_piston_bandwidth_hz")
    bw_diag = out.get("effective_systematic_bandwidth_diagnostics")
    if bw and isinstance(bw_diag, Mapping) and bw_diag.get("f_piston_hz") is not None:
        out["effective_systematic_bandwidth_diagnostics"] = {
            **bw_diag, "f_piston_hz": float(bw), "piston_fast_bandwidth_hz": float(bw),
        }
    return out


def _pointing_payload(
    *,
    params: Any,
    acceptance: ModeAcceptance | None,
    pointing: _PointingTerms | None,
    incoherent: Mapping[str, NDArray[np.float64]],
    rate_weights: NDArray[np.float64],
    coherent_static_leak: float,
    nulled_static_per_wl: NDArray[np.float64],
    extra_static: Mapping[str, NDArray[np.float64]],
    null_reference_ratio: float,
    coupled_stellar_rate_hz: float,
    halo_mc_floor: float | None,
    tracker_diag: Mapping[str, Any],
) -> dict[str, Any]:
    """Budget lines of the pointing and chromatic piston terms.

    Every leak fraction is spectro-port power over the star-centered coupled
    star (the stage's ``detected_stellar_rate_hz``), the normalization of
    ``spectro_leak_fraction``; it stays finite wherever the planet sits. The
    halo and tracked chromatic piston lines are analytic means that the MC
    (in ``realized_spectro_floor``) also carries; the chromatic slope line is
    not in the MC. The static speckle is part of the star's field the chip
    nulls, so after nulling it is inside ``spectro_nulled_static_leak_fraction``
    (the whole star's static leak) and cannot be separated from the coherent
    part: the chip nulls their sum, not each. ``_unnulled`` is what a chip
    ignorant of it would leak (the ensemble mean). Drift and calibration
    noise are static leak.
    """

    def band(values: NDArray[np.float64]) -> float:
        return float(rate_weights @ values)

    out: dict[str, Any] = {
        "pointing": params.pointing,
        "leak_fraction_reference": "star-centered coupled star (detected_stellar_rate_hz)",
        **tracker_diag,
    }
    if pointing is not None:
        halo = sum(incoherent[t] for t in _HALO_TERMS)
        out.update({
            "pointing_offset_mas": tuple(v / _RAD_PER_MAS for v in acceptance.pointing_rad),
            "grating_dispersion_axis_offset_deg": float(params.grating_dispersion_axis_offset_deg),
            "star_coupling_ratio_per_wavelength": pointing.star_power_ratio.copy(),
            "star_coupling_ratio": band(pointing.star_power_ratio),
            "star_coherent_coupling_ratio_per_wavelength": pointing.coherent_power_ratio.copy(),
            "star_coherent_coupling_ratio": band(pointing.coherent_power_ratio),
            "detected_coupled_stellar_rate_hz": float(coupled_stellar_rate_hz),
            # null_floor and the optimizer's constraint margins are relative
            # to this multiple of the star-centered star (the band-mean
            # coupled star), so a config's null_floor keeps its meaning.
            "null_floor_reference_ratio": float(null_reference_ratio),
            "spectro_nulled_static_leak_fraction": float(coherent_static_leak),
            "spectro_nulled_static_leak_fraction_per_wavelength": nulled_static_per_wl.copy(),
            "spectro_halo_leak_fraction_per_wavelength": halo,
            "spectro_halo_leak_fraction": band(halo),
            "spectro_halo_leak_fraction_by_term": {t: band(incoherent[t]) for t in _HALO_TERMS},
            "spectro_halo_leak_fraction_mc": halo_mc_floor,
            "halo_correlation_time_s": float(pointing.halo_correlation_time_s),
            "halo_bandwidth_hz": float(pointing.halo_bandwidth_hz),
            "spectro_static_speckle_leak_fraction_unnulled_per_wavelength": (
                incoherent["static"].copy()
            ),
            "spectro_static_speckle_leak_fraction_unnulled": band(incoherent["static"]),
            "spectro_static_speckle_drift_leak_fraction": band(extra_static["drift"]),
            "static_speckle_drift_fraction": float(params.static_speckle_drift_fraction),
            "spectro_calibration_noise_leak_fraction": band(extra_static["calibration"]),
            "calibration_time_s": float(params.calibration_time_s),
            "calibration_n_spectral_coefficients": int(params.calibration_n_spectral_coefficients),
            "static_speckle_model": pointing.static_speckle_model,
            "pointing_model": (
                "Single-mode acceptance centered on the planet, every field "
                "referred to the star-centered coupled star: coherent star "
                "c(-p)/c(0) common to all sub-apertures (Ruilier overlap with "
                "grating walk-off, mode size fixed at the design wavelength) "
                "plus the static speckle of one drawn screen, nulled together; "
                "the AO halo an independent per-sub-aperture field "
                "(phase_screen_coupling_variance) decorrelating with the "
                "frozen-flow intensity correlation time; the grating sky-tilt "
                "decenter jitter is superseded by the halo."
            ),
        })
    if params.chromatic_piston:
        out["spectro_chromatic_piston_leak_fraction_per_wavelength"] = incoherent["chromatic"].copy()
        out["spectro_chromatic_piston_leak_fraction"] = band(incoherent["chromatic"])
        out["spectro_chromatic_piston_slope_leak_fraction_per_wavelength"] = (
            incoherent["chromatic_slope"].copy()
        )
        out["spectro_chromatic_piston_slope_leak_fraction"] = band(incoherent["chromatic_slope"])
    return out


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
        spectro_throughput=_per_bin_optical_throughput(params),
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


def _broadband_optical_throughput(params: Any) -> float:
    """Optical throughput between the spectro port and its detector charged
    to the broadband SNR: the AWG's when every photon passes it."""

    return float(params.awg_throughput) if params.broadband_through_awg else 1.0


def _per_bin_optical_throughput(params: SpectroCharacterization.Params) -> float:
    """The same for the per-bin SNR and max R: an AWG always charges it."""

    if params.spectrograph == "awg":
        return float(params.awg_throughput)
    return _broadband_optical_throughput(params)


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
    mc_ran = bool(realized_floor_details) and all(
        d.get("mc_result") is not None for d in realized_floor_details
    )
    if isinstance(bw_diag, Mapping) and bw_diag.get("source") == (
        "params.effective_systematic_bandwidth_hz_override"
    ):
        # An explicit bandwidth is the whole contract: a positive one is all
        # fast (no static share), zero is all static.
        return fallback_split
    if not is_variance_blend:
        return _retuned_manual_amplitude_split(
            state=state,
            sensitivity=sensitivity,
            params=params,
            u_stack=u_stack,
            arms=arms,
            base_amplitudes=base_amplitudes,
            spectro_idx=spectro_idx,
            wavelengths_m=wavelengths_m,
            detected_stellar_rate_by_wavelength_hz=detected_stellar_rate_by_wavelength_hz,
            realized_floor_details=realized_floor_details,
            bw_diag=bw_diag,
            fallback_split=fallback_split,
            fallback_bw=fallback_bw,
            sens_fast=_optional_float(sensitivity.get("systematic_fast_bandwidth_hz")),
            mc_ran=mc_ran,
        )
    n_per_az = _optional_int(sensitivity.get("n_realizations_per_azimuth"))
    if n_per_az is None or n_per_az <= 0 or not mc_ran:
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
    mc = _retuned_arm_mc(
        state=state,
        sensitivity=sensitivity,
        params=params,
        u_stack=u_stack,
        arms=arms,
        base_amplitudes=base_amplitudes,
        spectro_idx=spectro_idx,
        wavelengths_m=wavelengths_m,
        detected_stellar_rate_by_wavelength_hz=detected_stellar_rate_by_wavelength_hz,
        realized_floor_details=realized_floor_details,
    )
    if mc is None:
        return fallback_split
    n_arms = mc.n_arms
    arm_weights = mc.arm_weights
    mc_u_stacks = mc.mc_u_stacks
    stellar_fields_per_arm = mc.stellar_fields_per_arm
    weights_wl = mc.weights_wl
    arm_wl_joint_bw = mc.arm_wl_joint
    share = _arms_share_chip(sensitivity, n_arms)

    shared_cov = _optional_matrix(sensitivity.get("shared_piston_opd_covariance_m2"))
    common_cov = _optional_matrix(sensitivity.get("common_piston_opd_covariance_m2"))
    static_piston_cov: NDArray[np.float64] | None = None
    if piston_opd_static_val > 0.0 and shared_cov is not None:
        static_piston_cov = piston_opd_static_val * (
            common_cov if common_cov is not None else shared_cov
        )
    has_fiber_split = shared_cov is not None and any(
        _arm_local_fiber_cov_for_arm(sensitivity, arm_idx, arms_share_chip=share)
        is not None
        for arm_idx in range(n_arms)
    )
    _leg_variance = mc.leg_variance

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
    # Grating coupler jitter rides in the amplitude leg at its bandwidth, as in
    # sensitivity (same limitations: tied to the amplitude servo settings,
    # and the piston-grating beat has no bandwidth of its own).
    if has_scint or sensitivity.get("grating_jitter_log_basis_per_arm") is not None:
        v_amp = _leg_variance(
            include_piston=False,
            include_fiber=False,
            include_amplitude=True,
        )
    else:
        v_amp = 0.0
    # The AO halo of an off-axis pointing decorrelates as the residual screen
    # moves across the mode's acceptance (_HALO_BANDWIDTH_KEY).
    v_halo = (
        _leg_variance(
            include_piston=False,
            include_fiber=False,
            include_amplitude=False,
            include_halo=True,
        )
        if sensitivity.get(_HALO_RELATIVE_RMS_KEY) is not None
        else 0.0
    )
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
            fibers_common_across_arms=share,
            trim_shared_arms=trim_shared_arms,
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
    piston_static_frac = mc.piston_dc_static_fraction(
        opd_static_fraction=piston_opd_static_val,
        shared_piston_covariance_m2=shared_cov,
        common_piston_covariance_m2=common_cov,
    )
    split = split_systematic_bandwidth_hz(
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
        extra_legs=(
            ((v_halo, float(sensitivity[_HALO_BANDWIDTH_KEY])),) if v_halo > 0.0 else ()
        ),
    )
    # The split's fraction is relative to its leg sum; publish the static
    # share of the whole retuned fluctuation variance, as sensitivity does.
    return replace(
        split,
        static_variance_fraction=mc.share_of_total(
            split.static_variance_fraction
            * (v_piston + v_amp + v_fiber + v_cross + v_halo)
        ),
    )


def _latest_fringe_tracking_payload(state: SimulationState) -> Mapping[str, Any] | None:
    for name, payload in reversed(tuple(state.results.components.items())):
        if name.startswith("fringe_tracking.") and isinstance(payload, Mapping):
            return payload
    return None


def _retuned_manual_amplitude_split(
    *,
    state: SimulationState,
    sensitivity: Mapping[str, Any],
    params: Any,
    u_stack: NDArray[np.complex128],
    arms: _ArmFactors | None,
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    detected_stellar_rate_by_wavelength_hz: NDArray[np.float64],
    realized_floor_details: list[dict[str, Any]],
    bw_diag: Any,
    fallback_split: SystematicBandwidthSplit,
    fallback_bw: float,
    sens_fast: float | None,
    mc_ran: bool,
) -> SystematicBandwidthSplit:
    """Static/fast split of the retuned port with a manual amplitude servo.

    Only the piston leg is resolved, so the static share is the retuned
    piston leg's static variance over the retuned total fluctuation
    variance, as sensitivity publishes it. It is computed whenever the MC
    ran with piston in it and the common-piston static OPD share is known,
    from sensitivity's diagnostics or else the fringe tracker (whose older
    payloads publish only the squared, leakage share; its square root is the
    OPD share). The piston covariance is the one that drove the draws: the
    published matrix, or for a scalar per-subaperture RMS the IID model built
    from it. The detection chip's fraction is used only when these are
    missing. The fast bandwidth is resolved on its own: sensitivity's fast
    leg, else its effective bandwidth, else the tracker's fast common
    bandwidth.
    """

    ft = _latest_fringe_tracking_payload(state)
    opd_static = (
        _optional_float(bw_diag.get("piston_opd_static_variance_fraction"))
        if isinstance(bw_diag, Mapping)
        else None
    )
    if opd_static is None and ft is not None:
        opd_static = _optional_float(
            ft.get("effective_common_opd_static_variance_fraction")
        )
        if opd_static is None:
            leakage_share = _optional_float(
                ft.get("effective_common_static_variance_fraction")
            )
            if leakage_share is not None and math.isfinite(leakage_share):
                opd_static = math.sqrt(min(max(leakage_share, 0.0), 1.0))
    n_modes = int(np.asarray(base_amplitudes).size)
    shared_cov = _optional_matrix(sensitivity.get("shared_piston_opd_covariance_m2"))
    if shared_cov is None:
        shared_cov = _optional_matrix(sensitivity.get("ao_piston_opd_covariance_m2"))
    if shared_cov is None:
        rms = np.asarray(
            _optional_array_or_scalar(
                sensitivity.get("ao_piston_opd_rms_per_sub_m"), default=0.0,
            ),
            dtype=np.float64,
        )
        if np.any(rms > 0.0):
            shared_cov = mode_piston_opd_covariance_m2(
                n_modes=n_modes,
                opd_rms_per_sub_m=rms,
                opd_covariance_m2=None,
                mode_group_indices=_optional_index_array(
                    sensitivity.get("realized_null_mode_group_indices"),
                    n_modes=n_modes,
                ),
            )
    if not mc_ran or opd_static is None or not math.isfinite(opd_static) or shared_cov is None:
        return fallback_split
    mc = _retuned_arm_mc(
        state=state,
        sensitivity=sensitivity,
        params=params,
        u_stack=u_stack,
        arms=arms,
        base_amplitudes=base_amplitudes,
        spectro_idx=spectro_idx,
        wavelengths_m=wavelengths_m,
        detected_stellar_rate_by_wavelength_hz=detected_stellar_rate_by_wavelength_hz,
        realized_floor_details=realized_floor_details,
    )
    if mc is None:
        return fallback_split

    ft_fast = None if ft is None else _optional_float(
        ft.get("effective_common_fast_bandwidth_hz")
    )
    fast_bw = next(
        (
            float(bw)
            for bw in (sens_fast, fallback_bw, ft_fast)
            if bw is not None and math.isfinite(float(bw)) and float(bw) > 0.0
        ),
        0.0,
    )
    s_opd = min(max(float(opd_static), 0.0), 1.0)
    static_of_total = 0.0
    if s_opd > 0.0:
        piston_static = mc.piston_dc_static_fraction(
            opd_static_fraction=s_opd,
            shared_piston_covariance_m2=shared_cov,
            common_piston_covariance_m2=_optional_matrix(
                sensitivity.get("common_piston_opd_covariance_m2")
            ),
        )
        static_of_total = mc.share_of_total(
            piston_static
            * mc.leg_variance(
                include_piston=True, include_fiber=False, include_amplitude=False,
            )
        )
    return SystematicBandwidthSplit(
        effective_bandwidth_hz=0.0 if static_of_total > 0.0 else fast_bw,
        fast_bandwidth_hz=fast_bw,
        static_variance_fraction=static_of_total,
    )


@dataclass(frozen=True)
class _RetunedArmMC:
    """Per-arm inputs for the retuned spectro port's variance legs.

    ``details`` are the stage's own per-arm realized-floor results, whose
    combined RMS squared is the total fluctuation variance the static
    fractions are normalized by.
    """

    sensitivity: Mapping[str, Any]
    params: Any
    base_amplitudes: NDArray[np.float64]
    spectro_idx: NDArray[np.intp]
    wavelengths_m: NDArray[np.float64]
    weights_wl: NDArray[np.float64]
    arm_weights: NDArray[np.float64]
    arm_cond_rate_wl: list[NDArray[np.float64]]
    arm_wl_joint: NDArray[np.float64]
    mc_u_stacks: list[NDArray[np.complex128]]
    mc_factors: list[NDArray[np.complex128] | None]
    stellar_fields_per_arm: list[NDArray[np.complex128]]
    details: list[dict[str, Any]]

    @property
    def n_arms(self) -> int:
        return len(self.mc_u_stacks)

    def leg_variance(
        self,
        *,
        include_piston: bool,
        include_fiber: bool,
        include_amplitude: bool,
        include_common_local_cross: bool = True,
        include_halo: bool = False,
    ) -> float:
        leg_details = [
            _realized_spectro_floor_detail_for_stack(
                sensitivity=self.sensitivity,
                u_stack=self.mc_u_stacks[arm_idx],
                base_amplitudes=self.base_amplitudes,
                spectro_idx=self.spectro_idx,
                wavelengths_m=self.wavelengths_m,
                stellar_rate_weights=self.arm_cond_rate_wl[arm_idx],
                n_dark_ports=self.params.n_dark_ports,
                n_spectro_ports=self.params.n_spectro_ports,
                arm_index=arm_idx,
                n_arms=self.n_arms,
                stellar_field_factors=self.mc_factors[arm_idx],
                include_piston=include_piston,
                include_fiber=include_fiber,
                include_amplitude=include_amplitude,
                include_fiber_phase_noise=False,
                include_common_local_cross=include_common_local_cross,
                include_halo=include_halo,
            )
            for arm_idx in range(self.n_arms)
        ]
        _, _, leg_rms = _combine_arm_realized_floors(leg_details, self.arm_weights)
        return 0.0 if leg_rms is None else float(leg_rms) ** 2

    def share_of_total(self, variance: float) -> float:
        """``variance`` as a share of the total retuned fluctuation variance."""

        _, _, total_rms = _combine_arm_realized_floors(self.details, self.arm_weights)
        total = 0.0 if total_rms is None else float(total_rms) ** 2
        return min(max(float(variance), 0.0) / total, 1.0) if total > 0.0 else 0.0

    def piston_dc_static_fraction(
        self,
        *,
        opd_static_fraction: float,
        shared_piston_covariance_m2: NDArray[np.float64] | None,
        common_piston_covariance_m2: NDArray[np.float64] | None,
    ) -> float:
        """Static share of the piston leg's leakage variance."""

        return _piston_dc_leakage_static_fraction(
            opd_static_fraction=opd_static_fraction,
            unitary_stacks=np.stack(self.mc_u_stacks, axis=0),
            unitary_arm_weights=self.arm_weights,
            stellar_fields_per_arm=self.stellar_fields_per_arm,
            dark_indices=self.spectro_idx,
            wavelengths_m=self.wavelengths_m,
            wavelength_weights=self.weights_wl,
            arm_wl_weights=self.arm_wl_joint,
            mode_group_indices=_optional_index_array(
                self.sensitivity.get("realized_null_mode_group_indices"),
                n_modes=int(self.base_amplitudes.size),
            ),
            bias_leakage_per_arm=tuple(
                float(d.get("bias_leakage", 0.0)) for d in self.details
            ),
            mc_per_arm=[d["mc_result"] for d in self.details],
            shared_piston_covariance_m2=shared_piston_covariance_m2,
            common_piston_covariance_m2=common_piston_covariance_m2,
            trim_shared_arms=bool(self.sensitivity.get("trim_shared_arms", False)),
        )


def _retuned_arm_mc(
    *,
    state: SimulationState,
    sensitivity: Mapping[str, Any],
    params: Any,
    u_stack: NDArray[np.complex128],
    arms: _ArmFactors | None,
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    detected_stellar_rate_by_wavelength_hz: NDArray[np.float64],
    realized_floor_details: list[dict[str, Any]],
) -> _RetunedArmMC | None:
    """Assemble the per-arm stacks and weights the variance legs replay, or
    ``None`` when the band weights are unusable or the arm count disagrees."""

    weights_wl = np.asarray(detected_stellar_rate_by_wavelength_hz, dtype=np.float64)
    wl_sum = float(np.sum(weights_wl))
    if wl_sum <= 0.0 or not math.isfinite(wl_sum):
        return None
    weights_wl = weights_wl / wl_sum
    base = np.asarray(base_amplitudes, dtype=np.complex128)
    if arms is None:
        mc_u_stacks = [u_stack]
        mc_factors: list[NDArray[np.complex128] | None] = [None]
        fields = [base]
    else:
        n_arms = int(np.asarray(arms.weights).size)
        if arms.arm_az_factors is not None:
            mc_u_stacks = [u_stack] * n_arms
            mc_factors = [arms.arm_az_factors[a] for a in range(n_arms)]
            fields = [
                base[np.newaxis, np.newaxis, :] * arms.arm_az_factors[a]
                for a in range(n_arms)
            ]
        else:
            mc_u_stacks = [u_stack * arms.factors[a].T[np.newaxis] for a in range(n_arms)]
            mc_factors = [None] * n_arms
            fields = [base] * n_arms
    if len(realized_floor_details) != len(mc_u_stacks):
        return None
    fields = [_with_star_factors(sensitivity, f) for f in fields]
    arm_share_wl, arm_weights, arm_cond_rate_wl = _chromatic_arm_rate_split(
        state, arms, detected_stellar_rate_by_wavelength_hz,
    )
    arm_wl_joint = arm_share_wl * weights_wl[np.newaxis, :]
    joint_sum = float(np.sum(arm_wl_joint))
    if joint_sum > 0.0:
        arm_wl_joint = arm_wl_joint / joint_sum
    return _RetunedArmMC(
        sensitivity=sensitivity,
        params=params,
        base_amplitudes=np.asarray(base_amplitudes, dtype=np.float64),
        spectro_idx=spectro_idx,
        wavelengths_m=wavelengths_m,
        weights_wl=weights_wl,
        arm_weights=np.asarray(arm_weights, dtype=np.float64),
        arm_cond_rate_wl=list(arm_cond_rate_wl),
        arm_wl_joint=arm_wl_joint,
        mc_u_stacks=list(mc_u_stacks),
        mc_factors=list(mc_factors),
        stellar_fields_per_arm=list(fields),
        details=list(realized_floor_details),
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

    n_bins = int(u_stack.shape[2])
    routing = _diffuse_port_routing(_with_retuned_chip(state, u_stack), n_bins)[0]
    spectro_share = np.mean(routing[spectro_idx], axis=0)
    return float(spectro_share @ _sky_per_input_per_bin_hz(background, n_bins))


def _with_retuned_chip(state: SimulationState, u_stack: NDArray[np.complex128]) -> SimulationState:
    """The state with the retuned stack as the newest chip, every PBS arm
    deploying it, for the background stages' diffuse routing."""

    from nullsim.stages.background.nayra_sky import _latest_chip_transfer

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
    return replace(
        state,
        results=state.results.add_component(
            "chip.characterization_retune", retuned_payload,
        ),
    )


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


def _disk_leak_diameter_grid_mas(
    scene_diameter_mas: float | None,
    params: Any,
) -> NDArray[np.float64]:
    """Ascending stellar diameters for the published disk leak: 0 (point
    source), the scene star's own diameter exactly, and
    ``disk_leak_vs_diameter_n`` log-spaced diameters."""

    grid = [0.0, float(scene_diameter_mas or 0.0)]
    if params.disk_leak_vs_diameter_n > 0:
        grid.extend(
            np.geomspace(
                params.disk_leak_vs_diameter_min_mas,
                params.disk_leak_vs_diameter_max_mas,
                params.disk_leak_vs_diameter_n,
            ).tolist()
        )
    return np.unique(np.asarray(grid, dtype=np.float64))


def _disk_leak_per_wl_vs_diameter(
    *,
    chips: Sequence[tuple[Sequence[Sequence[NDArray[np.complex128]]], _ArmFactors | None]],
    diameters_mas: NDArray[np.float64],
    positions_m: NDArray[np.float64],
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    sub_diameters_m: NDArray[np.float64],
    n_radial: int,
    n_pa: int,
    subaperture_shape: Literal["circle", "sector"],
    sector_bisector_angles_rad: NDArray[np.float64] | None,
    sector_design_wavelength_m: float | None,
    acceptance: ModeAcceptance | None = None,
    star_point_factors: NDArray[np.complex128] | None = None,
    scene_diameter_mas: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Static spectro leak per wavelength vs stellar diameter, ``(n_chips, n_d, n_wl)``,
    and the disk quadrature used at each diameter.

    ``star_point_factors`` (``(n_wl, M)``, an offset pointing) is the point
    star's field over ``base_amplitudes``; the disk rebuilds its own fields
    from ``acceptance``. Every leak is relative to ``sum(base^2)``.

    Each chip is ``(arm_az_stacks, arms)``: per arm, the transport-state
    stacks the stage evaluated, with the arm weights it combined them with.
    The arithmetic is the stage's own (``spectro_disk_leak_from_stack``,
    equal-weight azimuth mean, per-wavelength arm shares), so the scene
    diameter's row reproduces the published per-wavelength disk leak. At
    diameter 0 the entry is the on-axis null, the static leak the stage
    charges for a point source. The chip stays the one retuned for the scene
    star; it is not retuned per diameter. Diameters run in the outer loop so
    the cached coherence matrix is reused across chips and arms.

    The scene diameter keeps the stage's ``(n_radial, n_pa)`` so its row is
    the published number. Every other diameter first takes enough angles
    that the fringe-harmonic ``disk_pa_aliasing_bound`` is within its
    tolerance at the shortest wavelength (16 angles alias a 20 mas disk by
    about 20% on a 92 m baseline), then refines radius and angle until
    ``disk_quadrature_for_tolerance`` reports convergence at every
    wavelength in use, which catches sector coupling harmonics and radial
    undersampling the bound does not see. Neither step suffices alone. A
    refinement test from too coarse a grid compares two aliased integrals:
    a 38 mas disk on a 90 m baseline passes at 16 angles while 16 angles
    are 10% off the converged leak. And the refinement difference oscillates
    with the fringe argument, so a 29 mas disk passes at 16 angles at 1.20 um
    but not at 1.25 um. Wavelengths run shortest first, each starting from
    the grid the previous one needed. Returns ``(leak, quadrature)`` with
    ``quadrature`` the ``(n_d, 2)`` ``(n_radial, n_pa)`` used at each
    diameter.
    """

    scene_mas = float(scene_diameter_mas or 0.0)
    baselines = positions_m[:, np.newaxis, :2] - positions_m[np.newaxis, :, :2]
    max_baseline_m = float(np.max(np.hypot(baselines[..., 0], baselines[..., 1])))
    min_wavelength_m = float(np.min(wavelengths_m))

    def quadrature_for(diameter_mas: float) -> tuple[int, int]:
        if diameter_mas == scene_mas or diameter_mas <= 0.0:
            return int(n_radial), int(n_pa)
        n_pa_fringe = int(n_pa)
        while True:
            bound = disk_pa_aliasing_bound(
                n_pa=n_pa_fringe,
                max_baseline_m=max_baseline_m,
                stellar_radius_rad=diameter_mas / 2.0 * _RAD_PER_MAS,
                wavelength_m=min_wavelength_m,
                n_modes=int(positions_m.shape[0]),
            )
            if not math.isfinite(bound):
                raise ValueError(
                    "characterization: disk aliasing bound is not finite for "
                    f"{diameter_mas} mas; check the pupil positions and wavelengths."
                )
            if bound <= _DISK_PA_ALIAS_TOL:
                break
            n_pa_fringe += 1
        grid = (int(n_radial), n_pa_fringe)
        for wavelength_m in np.sort(np.asarray(wavelengths_m, dtype=np.float64)):
            grid = disk_quadrature_for_tolerance(
                positions_m=positions_m,
                base_amplitudes=base_amplitudes,
                wavelength_m=float(wavelength_m),
                sub_diameters_m=sub_diameters_m,
                stellar_radius_mas=diameter_mas / 2.0,
                n_radial=grid[0],
                n_pa=grid[1],
                subaperture_shape=subaperture_shape,
                sector_bisector_angles_rad=sector_bisector_angles_rad,
                sector_design_wavelength_m=sector_design_wavelength_m,
                acceptance=acceptance,
            )
        return grid

    quadrature = np.array(
        [quadrature_for(float(d)) for d in diameters_mas], dtype=np.intp,
    ).reshape(-1, 2)

    on_axis = np.broadcast_to(
        np.asarray(base_amplitudes, dtype=np.complex128)
        * (1.0 if star_point_factors is None else np.asarray(star_point_factors)),
        (wavelengths_m.size, np.asarray(base_amplitudes).size),
    )
    on_axis_total = float(np.sum(np.asarray(base_amplitudes, dtype=np.float64) ** 2))

    def leak(
        u: NDArray[np.complex128], diameter_mas: float, n_radial_d: int, n_pa_d: int,
    ) -> NDArray[np.float64]:
        if diameter_mas <= 0.0:
            out = np.empty(wavelengths_m.size, dtype=np.float64)
            for index in range(wavelengths_m.size):
                power = np.abs(u[:, :, index] @ on_axis[index]) ** 2
                out[index] = float(np.sum(power[spectro_idx])) / on_axis_total
            return out
        return spectro_disk_leak_from_stack(
            u_stack=u,
            positions_m=positions_m,
            base_amplitudes=base_amplitudes,
            spectro_port_indices=spectro_idx,
            wavelengths_m=wavelengths_m,
            sub_diameters_m=sub_diameters_m,
            stellar_radius_mas=diameter_mas / 2.0,
            n_radial=n_radial_d,
            n_pa=n_pa_d,
            subaperture_shape=subaperture_shape,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
            acceptance=acceptance,
        )[1]

    def mean_over(values: list[NDArray[np.float64]]) -> NDArray[np.float64]:
        if len(values) == 1:
            return values[0]
        return _weighted_combine(values, np.full(len(values), 1.0 / len(values)))

    out = np.empty((len(chips), diameters_mas.size, wavelengths_m.size), dtype=np.float64)
    for d_index, diameter_mas in enumerate(diameters_mas):
        for c_index, (arm_az_stacks, arms) in enumerate(chips):
            per_arm = [
                mean_over([
                    leak(
                        u,
                        float(diameter_mas),
                        int(quadrature[d_index, 0]),
                        int(quadrature[d_index, 1]),
                    )
                    for u in az_stacks
                ])
                for az_stacks in arm_az_stacks
            ]
            out[c_index, d_index] = (
                per_arm[0]
                if arms is None
                else _weighted_combine(
                    per_arm, arms.weights, per_wl_weights=arms.weights_per_wl,
                )
            )
    return out, quadrature


def _candidate_valid(result: Any) -> bool | None:
    """The optimizer's verdict on the selected candidate apart from the null
    margin, or ``None`` when the result predates the field."""

    value = getattr(result, "candidate_valid", None)
    return None if value is None else bool(value)


def _null_feasibility_tolerance(null_floor: float) -> float:
    """The optimizers' null-feasibility slack: a candidate passes the null
    test when its margin is at least ``-0.01 * null_floor``."""

    return 0.01 * float(null_floor)


@dataclass(frozen=True)
class _OptimizerGrid:
    """The chip at the optimizer's own wavelengths.

    ``bins`` index the detector grid's per-bin arm factors and shares; for
    one off-grid design wavelength that is the nearest bin, as the optimizer
    used it, while ``u_stack`` is the chip at the design wavelength itself.
    """

    wavelengths_m: NDArray[np.float64]
    bins: NDArray[np.intp]
    u_stack: NDArray[np.complex128]
    null_weights: NDArray[np.float64]
    design_position: int
    on_grid: bool

    def stacks_for_arm(
        self, arms: _ArmFactors | None, arm_index: int,
    ) -> list[NDArray[np.complex128]]:
        """One stack per transport state, the arm's factors folded in as the
        stage folds them into its full-grid stacks."""

        if arms is None:
            return [self.u_stack]
        factors = (
            list(arms.arm_az_factors[arm_index])
            if arms.arm_az_factors is not None
            else [arms.factors[arm_index]]
        )
        return [self.u_stack * f[self.bins].T[np.newaxis] for f in factors]

    def restrict_arms(self, arms: _ArmFactors | None) -> _ArmFactors | None:
        if arms is None or arms.weights_per_wl is None:
            return arms
        return replace(arms, weights_per_wl=arms.weights_per_wl[:, self.bins])


def _optimizer_grid(
    *,
    result: Any,
    u_stack: NDArray[np.complex128],
    wavelengths_m: NDArray[np.float64],
    broadband_wavelengths_m: NDArray[np.float64],
    broadband_n_wavelengths: int,
    wl_design_m: float,
    design_index: int,
    chromaticity: PhysicalMZIChromaticity | None,
    optimization_stellar_weights: NDArray[np.float64],
) -> _OptimizerGrid:
    if broadband_n_wavelengths > 1:
        bins = _wavelength_indices(
            source_wavelengths_m=wavelengths_m,
            target_wavelengths_m=broadband_wavelengths_m,
        )
        weights = np.asarray(optimization_stellar_weights, dtype=np.float64)
        position = int(np.argmin(np.abs(bins - int(design_index))))
        return _OptimizerGrid(
            wavelengths_m=np.asarray(broadband_wavelengths_m, dtype=np.float64),
            bins=bins,
            u_stack=u_stack[:, :, bins],
            null_weights=weights / float(np.sum(weights)),
            design_position=position,
            on_grid=True,
        )
    bins = np.array([design_index], dtype=np.intp)
    on_grid = math.isclose(
        float(wl_design_m), float(wavelengths_m[design_index]), rel_tol=0.0, abs_tol=1.0e-15,
    )
    u_design = (
        u_stack[:, :, bins]
        if on_grid
        else build_unitary_stack_from_params(
            params=result.params,
            n_modes=int(u_stack.shape[0]),
            wavelengths_m=np.array([wl_design_m]),
            wl_design_m=float(wl_design_m),
            dac_bits=None,
            chromaticity=chromaticity,
        )
    )
    return _OptimizerGrid(
        wavelengths_m=np.array([float(wl_design_m)]),
        bins=bins,
        u_stack=u_design,
        null_weights=np.ones(1, dtype=np.float64),
        design_position=0,
        on_grid=on_grid,
    )


def _optimizer_disk_surfaces(
    *,
    opt_grids: Sequence[_OptimizerGrid],
    arm_opt_stacks: Sequence[Sequence[Sequence[NDArray[np.complex128]]]],
    arms_combine: Sequence[_ArmFactors | None],
    arms_rows: _ArmFactors | None,
    full_leak: NDArray[np.float64],
    full_quadrature: NDArray[np.intp],
    params: Any,
    disk_weighting: Literal["equalized", "physical"],
    diameters_mas: NDArray[np.float64],
    positions_m: NDArray[np.float64],
    base_amplitudes: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    sub_diameters_m: NDArray[np.float64],
    subaperture_shape: Literal["circle", "sector"],
    sector_bisector_angles_rad: NDArray[np.float64] | None,
    sector_design_wavelength_m: float | None,
    acceptance: ModeAcceptance | None = None,
    star_point_factors: NDArray[np.complex128] | None = None,
    null_reference_ratio: float = 1.0,
    scene_diameter_mas: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.float64]]:
    """Disk responses at the optimizer's wavelengths, one row per chip.

    Returns ``(physical, quadrature, constraint)``. ``physical`` is the
    physical disk leak (on-axis null at diameter 0), ``(n_chips, n_d,
    n_opt)``: on the detector grid the matching columns of ``full_leak``, for
    an off-grid design wavelength its own integrals, whose ``(n_d, 2)``
    quadrature is returned (else ``full_quadrature``). ``constraint`` is the
    leak the optimizer's null constraint measures for a star of each
    diameter: the physical leak when it constrains the physical disk
    (``disk_weighting='physical'`` with disk rows on), otherwise the
    configured rows (on-axis only, or the equalized proxy with its own
    reference power) rebuilt at each diameter, which for on-axis-only
    optimization does not depend on the diameter. ``physical`` is relative to
    the star-centered coupled star, ``constraint`` to ``null_reference_ratio``
    times it, the reference ``null_floor`` is held to.
    """

    grid = opt_grids[0]
    if grid.on_grid:
        physical = full_leak[:, :, grid.bins]
        quadrature = full_quadrature
    else:
        physical, quadrature = _disk_leak_per_wl_vs_diameter(
            chips=list(zip(arm_opt_stacks, arms_combine, strict=True)),
            diameters_mas=diameters_mas,
            positions_m=positions_m,
            base_amplitudes=base_amplitudes,
            spectro_idx=spectro_idx,
            wavelengths_m=grid.wavelengths_m,
            sub_diameters_m=sub_diameters_m,
            n_radial=params.disk_integral_n_radial,
            n_pa=params.disk_integral_n_pa,
            subaperture_shape=subaperture_shape,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
            acceptance=acceptance,
            star_point_factors=star_point_factors,
            scene_diameter_mas=scene_diameter_mas,
        )
    if (
        disk_weighting == "physical"
        and params.disk_n_rings > 0
        and params.disk_n_azimuths > 0
    ):
        return physical, quadrature, physical / null_reference_ratio

    reference_power = (
        float(np.sum(np.asarray(base_amplitudes, dtype=np.float64) ** 2)) * null_reference_ratio
        if disk_weighting == "physical"
        else None
    )
    constraint = np.empty_like(physical)
    for d_index, diameter_mas in enumerate(diameters_mas):
        for k, (wavelength_m, wl_bin) in enumerate(
            zip(grid.wavelengths_m, grid.bins, strict=True)
        ):
            rows = _with_static_factor(
                disk_sample_stellar_stack(
                    positions_m=positions_m,
                    base_amplitudes=base_amplitudes,
                    wavelength_m=float(wavelength_m),
                    sub_diameters_m=sub_diameters_m,
                    stellar_radius_rad=float(diameter_mas) * _RAD_PER_MAS / 2.0,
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
                arms_rows,
                int(wl_bin),
            )
            rows = np.atleast_2d(rows)
            total = (
                reference_power
                if reference_power is not None
                else float(np.sum(np.abs(rows) ** 2))
            )
            for c_index, opt_grid in enumerate(opt_grids):
                out = opt_grid.u_stack[spectro_idx, :, k] @ rows.T
                constraint[c_index, d_index, k] = float(np.sum(np.abs(out) ** 2)) / total
    return physical, quadrature, constraint


def _design_static_vs_diameter(
    diameters_mas: NDArray[np.float64],
    optimizer_leak: NDArray[np.float64],
    design_position: int,
) -> NDArray[np.float64]:
    """``spectro_design_static_leak_fraction`` at each diameter: the
    optimizer-grid mean of the disk leak, or the design-wavelength on-axis
    null for a point source."""

    return np.where(
        diameters_mas > 0.0,
        np.mean(optimizer_leak, axis=1),
        optimizer_leak[:, design_position],
    )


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


def _tracker_active(params: Any) -> bool:
    """Whether the retune carries a tracker observability term at all."""

    return (
        params.tracker_observability_weight > 0.0
        or params.tracker_observability_crlb_weight > 0.0
        or params.tracker_observability_crlb_constraint_nm is not None
    )


def _uses_tracker_source(params: Any) -> bool:
    """Whether the active tracker term is the detection optimizer's (on its
    star fields) rather than the legacy design-bin, on-axis term. The one
    rule behind every refusal, the field read, and the provenance key."""

    return _tracker_active(params) and (
        params.observability_source != "on_axis"
        or params.tracker_observability_n_spectral_channels != 1
        or params.tracker_observability_grouped_channels
    )


def _check_tracker_params(params: Any, stage: str) -> None:
    """Parameter-time refusals shared by both characterization stages."""

    if _tracker_active(params) and params.n_bright_ports <= 0:
        raise ValueError(f"{stage}: a tracker observability term needs a bright port.")
    if _uses_tracker_source(params) and params.backend == "scipy":
        raise ValueError(
            f"{stage}: the tracker term on the detection optimizer's star fields "
            "(observability_source, tracker_observability_n_spectral_channels, "
            "tracker_observability_grouped_channels) needs backend = 'torch'."
        )


_STAR_FIELDS_KEY = "optimization_star_input_fields"


def _tracker_source(
    state: SimulationState,
    params: Any,
    *,
    wavelengths_m: NDArray[np.float64],
    stage: str,
) -> TrackerSource:
    """The star as chip_optimization.torch's tracker terms see it.

    The chip stage has replaced ``state.field`` with its outputs, so the
    chip-input fields come from the detection optimizer's payload (its
    delay-state fields on the detector grid, ``_STAR_FIELDS_KEY``), not from
    this stage's own normalization: a floor in nm^-1 then means the same in
    both optimizers. Channels follow that optimizer's rule: grouped (unless
    one channel is asked of an optimizer without broadband refinement), ``n``
    contiguous groups of every detector bin summed before whitening (``0``:
    one per bin); otherwise ``n`` representative bins of its optimizer grid
    (``optimizer_wavelength_indices``). Under ``observability_source =
    "disk"`` each field becomes the scene star's disk-coherence rows on the
    optimizer's converged quadrature grid; a star of zero diameter stays the
    on-axis field, as there.
    """

    _, payload = _chip_optimization_component(state, params.optimization_source, stage)
    if payload is None or _STAR_FIELDS_KEY not in payload:
        raise ValueError(
            f"{stage}: the tracker term on observability_source = 'disk' or in "
            "several spectral channels reads the star fields chip_optimization."
            f"torch publishes ({_STAR_FIELDS_KEY}); optimization_source = "
            f"{params.optimization_source!r} found none."
        )
    fields = np.asarray(payload[_STAR_FIELDS_KEY], dtype=np.complex128)  # (S, M, W, P)
    grid_um = np.asarray(payload["optimization_star_input_wavelengths_um"], dtype=np.float64)
    if grid_um.shape != wavelengths_m.shape or not np.allclose(
        grid_um * 1.0e-6, wavelengths_m, rtol=1.0e-12, atol=0.0
    ):
        raise ValueError(
            f"{stage}: the chip optimizer's star fields are on a different "
            "wavelength grid from this stage's detector grid."
        )
    n_wl = grid_um.size
    n_channels = int(params.tracker_observability_n_spectral_channels)
    groups: tuple[NDArray[np.int64], ...] | None = None
    if params.tracker_observability_grouped_channels and (
        n_channels != 1 or bool(payload["optimization_broadband_refine"])
    ):
        wave_idx = np.arange(n_wl, dtype=np.int64)
        groups = tuple(
            np.array_split(wave_idx, min(n_channels, n_wl) if n_channels > 0 else n_wl)
        )
    else:
        optimizer_idx = np.asarray(payload["optimizer_wavelength_indices"], dtype=np.int64)
        wave_idx = optimizer_idx[
            _tracker_observability_wavelength_indices(optimizer_idx.size, n_channels)
        ]
    fields = fields[:, :, wave_idx]
    grid_um = grid_um[wave_idx]
    # This stage's own wavelengths, so the retune's science and tracker
    # grids share bins exactly (one chip stack serves both).
    source_wavelengths_m = np.asarray(wavelengths_m, dtype=np.float64)[wave_idx]

    radius_rad = _stellar_radius_rad(state)
    if params.observability_source == "on_axis" or radius_rad <= 0.0:
        return TrackerSource(np.transpose(fields, (0, 2, 1, 3)), source_wavelengths_m, groups)
    disk_grid = payload.get("optimization_disk_coherence_grid")
    if disk_grid is None:
        raise ValueError(
            f"{stage}: observability_source = 'disk' needs the chip optimizer's "
            "disk quadrature grid, which it publishes only with pupil positions "
            "and per-mode diameters."
        )
    n_modes = int(params.n_modes)
    rows = [
        _disk_coherence_field_stack(
            source,
            _require_positions(state, n_modes),
            wavelength_grid_um=tuple(float(w) for w in grid_um),
            sub_diameters_m=_mode_diameters_m(state, n_modes),
            stellar_radius_rad=radius_rad,
            n_radial=int(disk_grid[0]),
            n_pa=int(disk_grid[1]),
            grid_checked=True,
            subaperture_shape=subaperture_shape_from_state(state),
            sector_bisector_angles_rad=sector_bisector_angles_from_state(state, n_modes),
            sector_design_wavelength_m=sector_coupling_design_wavelength_m(state),
            acceptance=mode_acceptance_from_state(state),
        )
        for source in fields
    ]  # each (K, M, W, P)
    stack = np.zeros(
        (len(rows), max(r.shape[0] for r in rows)) + fields.shape[1:], dtype=np.complex128
    )
    for index, r in enumerate(rows):
        stack[index, : r.shape[0]] = r
    return TrackerSource(np.transpose(stack, (0, 3, 2, 4, 1)), source_wavelengths_m, groups)


def _chip_optimization_component(
    state: SimulationState, source: str, stage: str
) -> tuple[str | None, Mapping[str, Any] | None]:
    """The one chip optimizer component a retune reads, for its warm start
    and its star fields alike. ``auto`` takes the only ``chip_optimization*``
    component and raises when there are several, as the deployment stage
    does; an explicit key must exist. ``(None, None)`` when ``auto`` finds
    none."""

    components = state.results.components
    if source.lower() == "auto":
        matching = [
            name for name, value in components.items()
            if name.startswith(_CHIP_OPT_PREFIX) and isinstance(value, dict)
        ]
        if len(matching) > 1:
            raise ValueError(
                f"{stage}: optimization_source = 'auto' is ambiguous; matching "
                f"components: {matching}. Set optimization_source to the exact "
                "component key."
            )
        return (matching[0], components[matching[0]]) if matching else (None, None)
    payload = components.get(source)
    if not isinstance(payload, dict):
        raise KeyError(
            f"{stage}: optimization_source {source!r} did not resolve to a "
            "chip_optimization component."
        )
    return source, payload


def _tracker_validity_depends_on_diameter(params: Any) -> bool:
    """A hard CRLB bound on the star's disk makes the candidate verdict a
    property of the scene star's diameter, which the survey must not carry
    to another host (``outputs.paper._tracker_bound_gate``). A point-source
    scene is the disk at zero diameter, so it is flagged too."""

    return bool(
        _uses_tracker_source(params)
        and params.observability_source == "disk"
        and params.tracker_observability_crlb_constraint_nm is not None
    )


def _tracker_source_metadata(
    state: SimulationState, params: Any, result: Any
) -> dict[str, Any]:
    per_state = result.tracker_singular_values_per_nm_per_state
    return {
        "observability_source": params.observability_source,
        "tracker_observability_n_spectral_channels": int(
            params.tracker_observability_n_spectral_channels
        ),
        "tracker_observability_grouped_channels": bool(
            params.tracker_observability_grouped_channels
        ),
        "tracker_observability_field_source": (
            "chip_optimization_star_input_fields"
            if _uses_tracker_source(params)
            else "characterization_design_bin_field"
            if _tracker_active(params)
            else None
        ),
        "tracker_observability_singular_values_per_nm_per_state": (
            None if per_state is None else np.asarray(per_state, dtype=np.float64)
        ),
        "tracker_validity_depends_on_diameter": _tracker_validity_depends_on_diameter(params),
    }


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
        spectro_throughput=_per_bin_optical_throughput(params),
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


def _awg_window(
    params: Any,
    *,
    wl_design_m: float,
    band_bandwidth_m: float,
    wavelengths_m: NDArray[np.float64] | None,
) -> tuple[float, float, float]:
    """``(centre, band width, dispersed fraction)`` of the AWG: a window
    disperses its own span, its centre and its share of the band. The share
    scales the band-total rates as a flat spectrum would;
    characterization.hdc_ccf redistributes them with the real shapes."""

    band_lambda_m = wl_design_m
    dispersed_fraction = params.awg_free_spectral_range_fraction
    if params.awg_window_um is not None:
        lo_m, hi_m = (float(v) * 1.0e-6 for v in params.awg_window_um)
        # One set of detector edges gives both the validation span and the
        # share's denominator.
        if wavelengths_m is not None and np.size(wavelengths_m) > 1:
            widths_m = _bandwidth_per_bin_um(tuple(float(w) for w in wavelengths_m))
            band_lo_m = float(wavelengths_m[0] - 0.5 * widths_m[0])
            band_hi_m = float(wavelengths_m[-1] + 0.5 * widths_m[-1])
        else:
            center_m = wl_design_m if wavelengths_m is None else float(np.ravel(wavelengths_m)[0])
            band_lo_m = center_m - 0.5 * band_bandwidth_m
            band_hi_m = center_m + 0.5 * band_bandwidth_m
        if lo_m < band_lo_m * (1.0 - 1.0e-9) or hi_m > band_hi_m * (1.0 + 1.0e-9):
            raise ValueError(
                f"characterization.spectro awg_window_um {params.awg_window_um} "
                f"lies outside the detector band [{band_lo_m * 1e6:.5g}, "
                f"{band_hi_m * 1e6:.5g}] um."
            )
        band_lambda_m = 0.5 * (lo_m + hi_m)
        band_bandwidth_m = band_hi_m - band_lo_m
        # A full-grid window passes the tolerance above but can exceed 1 by
        # roundoff, which the AWG model rejects.
        dispersed_fraction = min((hi_m - lo_m) / band_bandwidth_m, 1.0)
    return band_lambda_m, band_bandwidth_m, dispersed_fraction


def _awg_window_bin_overlaps(
    params: Any, wavelengths_m: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Fraction of each detector bin inside ``awg_window_um`` (all 1s without a window)."""

    if getattr(params, "spectrograph", "awg") != "awg" or params.awg_window_um is None:
        return np.ones(wavelengths_m.size, dtype=np.float64)
    lo_m, hi_m = (float(v) * 1.0e-6 for v in params.awg_window_um)
    if wavelengths_m.size == 1:
        return np.ones(1, dtype=np.float64)
    widths_m = _bandwidth_per_bin_um(tuple(float(w) for w in wavelengths_m))
    bin_lo = wavelengths_m - 0.5 * widths_m
    bin_hi = wavelengths_m + 0.5 * widths_m
    overlap = np.maximum(0.0, np.minimum(bin_hi, hi_m) - np.maximum(bin_lo, lo_m))
    return np.divide(overlap, widths_m, out=np.zeros_like(overlap), where=widths_m > 0.0)


def _lockin_throughput(params: Any, dispersed_fraction: float = 1.0) -> float:
    """Share of the spectro port's photons the spectrograph trim's lock-in
    counts: those at the spectrograph's detector, behind its optical
    throughput and its dispersed fraction. An AWG always charges
    ``awg_throughput``; an MKID readout charges it only when
    ``broadband_through_awg`` places an AWG ahead of the MKID."""

    if hasattr(params, "spectrograph"):
        optical = _per_bin_optical_throughput(params)
    else:
        optical = float(params.awg_throughput)
    return optical * float(dispersed_fraction)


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
    wavelengths_m: NDArray[np.float64] | None = None,
) -> tuple[float, dict[str, Any]]:
    """AWG spectrograph metrics. With ``awg_window_um`` the window must lie on
    the detector grid (bin edges of ``wavelengths_m``), and its rates are the
    band's scaled by the window's share of the band width: flat-density
    estimates, not the resolved spectrum (characterization.hdc_ccf
    integrates the resolved products over the same window)."""

    awg_resolving_power = (
        float(params.awg_resolving_power)
        if params.awg_resolving_power is not None
        else _DEFAULT_AWG_RESOLVING_POWER
    )
    n_arms = max(int(n_pol_arms), 1)
    band_lambda_m, band_bandwidth_m, dispersed_fraction = _awg_window(
        params,
        wl_design_m=wl_design_m,
        band_bandwidth_m=band_bandwidth_m,
        wavelengths_m=wavelengths_m,
    )
    awg = awg_spectrum(
        planet_rate_total_hz=planet_signal_rate_hz,
        leakage_rate_total_hz=leakage_rate_hz,
        sky_rate_total_hz=(sky_rate_hz_per_spectro_port * params.n_spectro_ports),
        throughput=params.awg_throughput,
        resolving_power=awg_resolving_power,
        band_lambda_m=band_lambda_m,
        band_bandwidth_m=band_bandwidth_m,
        integration_time_s=integration_time_s,
        dark_rate_hz_per_pixel=params.n_dark_count_hz * n_arms,
        n_detector_pixels_per_bin=(
            params.n_spectro_pixels * params.n_spectro_ports
        ),
        free_spectral_range_fraction=dispersed_fraction,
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
        "awg_rate_model": (
            "band rates at flat spectral density"
            if params.awg_window_um is None
            else "window rates = band rates x window width / band width "
            "(flat-density estimate; characterization.hdc_ccf resolves the window)"
        ),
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
    include_halo: bool = True,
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
        include_halo=include_halo,
    )
    override_extra = _spectro_override_extra(
        sensitivity=sensitivity,
        n_dark_ports=n_dark_ports,
        n_spectro_ports=n_spectro_ports,
        arm_index=arm_index,
    )
    if retuned is not None:
        retuned_floor, var_mc, mc_result, band_samples, dynamic_per_wl = retuned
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
            "override_extra": float(override_extra),
            "dynamic_per_wavelength": dynamic_per_wl,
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
        "override_extra": float(override_extra),
        "dynamic_per_wavelength": None,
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


def _arms_share_chip(sensitivity: Mapping[str, Any], n_arms: int) -> bool:
    """True when the PBS arms ride one chip and one fiber set.

    Reads sensitivity's ``arm_local_fibers_common``; older payloads fall back
    to its rule that any deployment other than ``per_pol_arm`` carries every
    arm through the same fibers, so their fiber OPD is one draw.
    """

    if int(n_arms) <= 1:
        return False
    published = sensitivity.get("arm_local_fibers_common")
    if published is not None:
        return bool(published)
    return str(sensitivity.get("chip_deployment_mode", "shared")) != "per_pol_arm"


def _arm_local_seed(
    sensitivity: Mapping[str, Any], base_seed: int, arm_index: int, share: bool,
) -> int:
    """Sensitivity's published arm-local stream (``mc_arm_local_seeds``), else
    its arithmetic: one stream per physical fiber set."""

    published = sensitivity.get("mc_arm_local_seeds")
    if published is not None and 0 <= int(arm_index) < len(published):
        return int(published[int(arm_index)])
    return int(base_seed) + 1_000_003 * ((0 if share else int(arm_index)) + 1)


def _mc_seed(sensitivity: Mapping[str, Any]) -> int | None:
    """The seed sensitivity's MC actually used (``mc_seed_resolved``), falling
    back to ``mc_seed`` for payloads that predate the resolved key."""

    resolved = _optional_int(sensitivity.get("mc_seed_resolved"))
    return resolved if resolved is not None else _optional_int(sensitivity.get("mc_seed"))


def _arm_local_fiber_cov_for_arm(
    sensitivity: Mapping[str, Any],
    arm_index: int,
    *,
    arms_share_chip: bool = False,
) -> NDArray[np.float64] | None:
    """Return the per-arm fiber covariance when published, else the shared 2D
    matrix (always the shared matrix for arms on one chip and fiber set)."""

    per_arm = sensitivity.get("arm_local_fiber_opd_covariance_m2_per_arm")
    if per_arm is not None and not arms_share_chip:
        arr = np.asarray(per_arm, dtype=np.float64)
        if arr.ndim == 3 and 0 <= int(arm_index) < arr.shape[0] and arr.shape[1] == arr.shape[2]:
            return np.asarray(arr[int(arm_index)], dtype=np.float64)
    return _optional_matrix(sensitivity.get("arm_local_fiber_opd_covariance_m2"))


def _mc_piston_opd_covariance_m2(
    sensitivity: dict[str, Any],
    n_modes: int,
    *,
    arm_index: int = 0,
    n_arms: int = 1,
) -> NDArray[np.float64] | None:
    """Per-mode piston covariance the retuned realized-floor MC draws from.

    ``None`` when that MC does not run, so planet and stellar leakage see the
    same piston (or none). Arms sharing a chip skip the joint per-arm blocks,
    as the MC does.
    """

    n_per_az = _optional_int(sensitivity.get("n_realizations_per_azimuth"))
    if n_per_az is None or n_per_az <= 0:
        return None
    share = _arms_share_chip(sensitivity, n_arms)
    shared_cov = _optional_matrix(sensitivity.get("shared_piston_opd_covariance_m2"))
    arm_local_cov = _arm_local_fiber_cov_for_arm(
        sensitivity, arm_index, arms_share_chip=share,
    )
    joint_total = (
        None
        if share
        else _optional_matrix(sensitivity.get("total_piston_opd_covariance_m2_joint"))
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


def _grating_jitter_for_arm(
    sensitivity: Mapping[str, Any], arm_index: int, n_modes: int, n_wl: int
) -> tuple[NDArray[np.complex128] | None, NDArray[np.complex128] | None, int | None]:
    """Sensitivity's grating coupler jitter basis for one arm, with its stream.

    The same basis, Hessian, and seed as sensitivity's realized-null MC, so
    the retuned spectro port sees the same per-sub-aperture tilt draws. The
    basis multiplies the chip input field, so it is independent of the chip.
    """

    per_arm = sensitivity.get("grating_jitter_log_basis_per_arm")
    if per_arm is None:
        return None, None, None
    basis = np.asarray(per_arm, dtype=np.complex128)[int(arm_index)].copy()
    if basis.shape[1:] != (n_wl, n_modes):
        raise ValueError(
            "characterization: sensitivity grating_jitter_log_basis_per_arm has "
            f"per-arm shape {basis.shape}; expected (n_terms, {n_wl}, {n_modes})."
        )
    hessian = np.asarray(
        sensitivity["grating_jitter_log_hessian_per_arm"], dtype=np.complex128
    )[int(arm_index)].copy()
    if sensitivity.get(_HALO_RELATIVE_RMS_KEY) is not None:
        # An off-axis mode's sky-tilt response is the full overlap, which the
        # halo carries (phase_screen_coupling_variance); the coupler's
        # Gaussian decenter term is its on-axis approximation. Keep the draws
        # (zeroed rows) so the pupil-shear term sees the same stream.
        k = JITTER_TERMS.index("sky_tilt_decenter")
        basis[k] = 0.0
        hessian[k, :] = 0.0
        hessian[:, k] = 0.0
    return basis, hessian, int(sensitivity["grating_jitter_seed"])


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
    include_halo: bool = True,
) -> tuple[float, float, Any, NDArray[np.float64] | None, NDArray[np.float64] | None] | None:
    """Return the retuned port's band leakage statistics.

    With a characterization pointing (``_with_pointing_terms``), the AO halo the
    off-axis modes collect is an additive field (``include_halo``), and every
    leak is referred to the star-centered coupled star (the MC's
    ``reference_power``), not to the much weaker offset star.

    Returns ``(floor, var_mc, mc, band_samples, dynamic_per_wl)``. The band
    quantities use per-realization band leakage ``L_r = sum_k w_k N_kr`` with
    ``w`` the normalized detected stellar rate per bin: the floor is
    ``E[L] - L_static``, ``var_mc`` is the within-azimuth variance of ``L_r``,
    and ``dynamic_per_wl`` is ``E[N_k] - L_static,k`` per wavelength bin so
    windowed lock-in trims can reweight the MC floor over ``awg_window_um``.
    ``mc`` is the MC result with its dark fields, which sets the bias cross
    term (``None`` when the MC is disabled). Shared atmospheric/AO disturbances use sensitivity's resolved
    seed. Arm-local fiber disturbances use one stream per physical fiber set,
    as ``sensitivity.detection_curve`` draws them: a per-arm stream (and the
    joint per-arm covariances) for ``per_pol_arm`` chips, one common stream
    for arms sharing a chip.
    """

    n_per_az = _optional_int(sensitivity.get("n_realizations_per_azimuth"))
    if n_per_az is None:
        return None

    share = _arms_share_chip(sensitivity, n_arms)
    n_modes = int(base_amplitudes.size)
    shared_covariance = _optional_matrix(
        sensitivity.get("shared_piston_opd_covariance_m2")
    )
    arm_local_covariance = _arm_local_fiber_cov_for_arm(
        sensitivity, arm_index, arms_share_chip=share,
    )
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
    jitter_basis, jitter_hessian, jitter_seed = (
        _grating_jitter_for_arm(sensitivity, arm_index, n_modes, wavelengths_m.size)
        if include_amplitude
        else (None, None, None)
    )
    base_seed = _mc_seed(sensitivity)
    joint_seed = (
        None
        if base_seed is None
        else int(
            _optional_int(sensitivity.get("mc_joint_seed"))
            or int(base_seed) + 7_919_003
        )
    )
    if stellar_field_factors is not None:
        stellar_field_mc = (
            np.asarray(base_amplitudes, dtype=np.complex128)[np.newaxis, np.newaxis, :]
            * np.asarray(stellar_field_factors, dtype=np.complex128)
        )
    else:
        stellar_field_mc = np.asarray(base_amplitudes, dtype=np.complex128)
    halo_rms = None
    halo_rel = sensitivity.get(_HALO_RELATIVE_RMS_KEY)
    if include_halo and halo_rel is not None:
        factor_rms = (
            np.sqrt(np.mean(np.abs(np.asarray(stellar_field_factors)) ** 2, axis=0))
            if stellar_field_factors is not None
            else 1.0
        )
        halo_rms = (
            np.asarray(halo_rel, dtype=np.float64)[:, np.newaxis]
            * np.abs(np.asarray(base_amplitudes, dtype=np.float64))[np.newaxis, :]
            * factor_rms
        )
    # An offset pointing's star is a fraction of the star-centered one; its
    # leaks are referred to the star-centered star (the transport-only field).
    reference_power = (
        None
        if sensitivity.get(_STAR_FACTOR_KEY) is None
        else np.sum(np.abs(np.asarray(stellar_field_mc)) ** 2, axis=-1)
    )
    stellar_field_mc = _with_star_factors(sensitivity, stellar_field_mc)

    arm_local_draws_m: NDArray[np.float64] | None = None
    # The joint covariances describe independent fiber runs per arm.
    total_joint_cov = (
        None
        if share
        else _optional_matrix(sensitivity.get("total_piston_opd_covariance_m2_joint"))
    )
    joint_cov = (
        None
        if share
        else _optional_matrix(sensitivity.get("arm_local_fiber_opd_covariance_m2_joint"))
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
            seed=joint_seed,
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
            seed=joint_seed,
        )
        arm_local_draws_m = joint_draws[
            :, :, int(arm_index) * n_phys_j : (int(arm_index) + 1) * n_phys_j
        ]
        arm_local_covariance = None
    # Decided after the joint branches clear the local covariance, as
    # sensitivity.detection_curve does: a single arm whose fiber comes in a
    # joint draw takes no arm-local stream.
    arm_local_seed = (
        None
        if (base_seed is None or (n_arms <= 1 and arm_local_covariance is None))
        else _arm_local_seed(sensitivity, base_seed, arm_index, share)
    )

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
            field_jitter_log_basis=jitter_basis,
            field_jitter_log_hessian=jitter_hessian,
            field_jitter_seed=jitter_seed,
            field_additive_rms=halo_rms,
            reference_power=reference_power,
        )

    mc = run_mc(scintillation)
    if mc.samples_by_wavelength is None:  # MC disabled: no dynamic term
        return 0.0, 0.0, None, None, None
    weights = np.asarray(stellar_rate_weights, dtype=np.float64)
    weights = weights / np.sum(weights)
    if stellar_field_mc.ndim == 3:
        out_3d = np.einsum("pmk,akm->akp", u_stack, stellar_field_mc)
        pwr_3d = np.abs(out_3d) ** 2
        norm_3d = (
            np.sum(pwr_3d, axis=2)
            if reference_power is None
            else np.broadcast_to(reference_power, pwr_3d.shape[:2])
        )
        ideal_per_wl = np.mean(np.sum(pwr_3d[:, :, spectro_idx], axis=2) / norm_3d, axis=0)
        ideal_band = float(weights @ ideal_per_wl)
    else:
        out = np.einsum("pmk,m->kp", u_stack, stellar_field_mc)
        power = np.abs(out) ** 2
        ideal_per_wl = np.sum(power[:, spectro_idx], axis=1) / np.sum(power, axis=1)
        ideal_band = float(weights @ ideal_per_wl)

    def band_stats(
        result: Any,
    ) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64]]:
        samples = result.samples_by_wavelength.reshape(
            wavelengths_m.size, result.n_azimuths, result.n_realizations_per_azimuth,
        )
        band_leak = np.einsum("k,kar->ar", weights, samples)
        dynamic_per_wl = np.mean(samples, axis=(1, 2)) - ideal_per_wl
        dynamic = max(float(np.mean(band_leak)) - ideal_band, 0.0)
        return dynamic, float(np.mean(np.var(band_leak, axis=1))), band_leak, dynamic_per_wl

    floor, var_mc, band_samples, dynamic_per_wl = band_stats(mc)
    return floor, var_mc, mc, band_samples, dynamic_per_wl


def _spectro_override_extra(
    *,
    sensitivity: dict[str, Any],
    n_dark_ports: int,
    n_spectro_ports: int,
    arm_index: int | None = None,
    without_setpoint_trim: bool = False,
) -> float:
    """The spectro ports' share of the detection floor above its realized
    null plus disk floor. That excess holds the detection setpoint trim and
    dither; with the spectro port's own trim (SPECTRO_TRIM_KEY) that trim
    replaces the detection one's share."""

    trim = sensitivity.get(SPECTRO_TRIM_KEY)
    override_extra = _detection_floor_override_extra(
        sensitivity, without_setpoint_trim=without_setpoint_trim or trim is not None
    )
    own_trim = 0.0 if trim is None else float(trim[int(arm_index or 0)])
    if override_extra <= 0.0:
        return own_trim
    null_port_count = max(int(n_dark_ports), 1)
    spectro_port_count = max(int(n_spectro_ports), 0)
    return float(override_extra * spectro_port_count / null_port_count) + own_trim


def _detection_trim_spectro_share(
    sensitivity: dict[str, Any], n_dark_ports: int, n_spectro_ports: int
) -> float:
    """The detection setpoint trim and dither the spectro floor carries."""

    kwargs = {"n_dark_ports": n_dark_ports, "n_spectro_ports": n_spectro_ports}
    return _spectro_override_extra(sensitivity=sensitivity, **kwargs) - _spectro_override_extra(
        sensitivity=sensitivity, without_setpoint_trim=True, **kwargs
    )


def _require_retuned_mc(params: Any, metrics: Mapping[str, Any], stage_name: str) -> None:
    """Both options act through the retuned realized-null MC: its covariances,
    its bandwidth legs, and its bias cross variance."""

    if (params.tracking_mesh == "characterization" or params.spectro_setpoint_trim) and any(
        d.get("mc_result") is None for d in metrics["realized_floor_details"]
    ):
        raise ValueError(
            f"{stage_name}: tracking_mesh = 'characterization' and "
            "spectro_setpoint_trim need the retuned realized-null MC, which did "
            "not run (sensitivity's n_realizations_per_azimuth, or no MC inputs)."
        )


def _spectro_trim(
    *,
    state: SimulationState,
    sensitivity: dict[str, Any],
    metrics: Mapping[str, Any],
    arm_static_leak: Mapping[int, float],
    detector: Mapping[str, Any],
    u_stack: NDArray[np.complex128],
    spectro_idx: NDArray[np.intp],
    params: Any,
    throughput: float,
    dark_rate_hz_per_arm_port: float,
    stage_name: str,
    arm_realized_floor: Mapping[int, float] | None = None,
    arm_extra_lockin_leak: Mapping[int, float] | None = None,
    calibration_noise_leak: float = 0.0,
    coupled_star_fraction: float | Sequence[float] = 1.0,
) -> SpectroTrim:
    """The spectro port's own trim, solved on one evaluation's per-arm leak
    (static plus realized floor plus any pointing/chromatic terms outside the
    MC, weighted over the sensed AWG window when set, with the detection
    trim's share still in it), on the stellar counts of the stage's own
    detector (its total and each arm's share), each arm's sky through the
    retuned rows, and the readout's dark counts."""

    details = metrics["realized_floor_details"]
    n_arms = len(details)
    arm_rates_hz = _detector_arm_stellar_rates_hz(detector, n_arms, stage_name)
    stellar_rate_hz = float(np.sum(arm_rates_hz))
    arm_weights = [
        float(r) / stellar_rate_hz if stellar_rate_hz > 0.0 else 0.0
        for r in arm_rates_hz
    ]
    extra = {} if arm_extra_lockin_leak is None else arm_extra_lockin_leak
    # _calibration_noise_leak is n_arms * K * G / (R_total * T); an
    # independently calibrated arm carrying share w_a has K * G / (w_a R_total T).
    cal_per_arm = [
        float(calibration_noise_leak) / (float(n_arms) * w) if w > 0.0 else 0.0
        for w in arm_weights
    ]
    return spectro_trim(
        sensitivity=sensitivity,
        stellar_rate_hz=stellar_rate_hz,
        arm_weights=arm_weights,
        floor_per_arm=[
            arm_static_leak[a]
            + float(extra.get(a, 0.0))
            + cal_per_arm[a]
            + (float(d["floor"]) if arm_realized_floor is None else float(arm_realized_floor[a]))
            for a, d in enumerate(details)
        ],
        detection_share=_detection_trim_spectro_share(
            sensitivity, params.n_dark_ports, params.n_spectro_ports
        ),
        sky_rate_hz_per_spectro_arm=_spectro_sky_rate_hz_by_arm(
            state, params.n_sky_background_hz, n_arms,
            u_stack=u_stack, spectro_idx=spectro_idx,
        ),
        dark_rate_hz_per_spectro_arm=float(dark_rate_hz_per_arm_port),
        n_spectro_ports=int(spectro_idx.size),
        throughput=throughput,
        n_trim_modes=params.spectro_n_trim_modes,
        loop_bandwidth_hz=params.spectro_trim_loop_bandwidth_hz,
        stage_name=stage_name,
        coupled_star_fraction=coupled_star_fraction,
    )


def _detector_arm_stellar_rates_hz(
    detector: Mapping[str, Any], n_arms: int, stage_name: str
) -> NDArray[np.float64]:
    """The detected stellar rate per chip arm on one detector payload: its
    uncapped (else its, unsaturated) port rates summed over every port of the
    arm, the ports being mode-major with the arms interleaved."""

    rates = np.asarray(detector.get("uncapped_port_rates", detector["port_rates"]), dtype=np.float64)
    n_detector_arms = max(int(detector.get("n_pol_arms") or 1), 1)
    if n_detector_arms != int(n_arms) or rates.size % n_detector_arms:
        raise ValueError(
            f"{stage_name}: the detector resolves {n_detector_arms} arms; the "
            f"chip deploys {n_arms}."
        )
    return rates.reshape(-1, n_detector_arms).sum(axis=0)


def _readout_dark_rate_hz_per_arm_port(
    params: Any, *, wl_design_m: float, wavelengths_m: NDArray[np.float64]
) -> float:
    """Dark counts of the pixels that read one spectro port in one arm: every
    read pixel in every collected AWG bin, or the MKID readout's
    ``n_spectro_pixels``."""

    pixels = float(params.n_dark_count_hz) * int(params.n_spectro_pixels)
    if params.spectrograph != "awg":
        return pixels
    band_lambda_m, band_bandwidth_m, fraction = _awg_window(
        params,
        wl_design_m=wl_design_m,
        band_bandwidth_m=_resolve_band_bandwidth_m(wavelengths_m, params.band_bandwidth_um),
        wavelengths_m=wavelengths_m,
    )
    return pixels * awg_bin_count(
        resolving_power=(
            float(params.awg_resolving_power)
            if params.awg_resolving_power is not None
            else _DEFAULT_AWG_RESOLVING_POWER
        ),
        band_lambda_m=band_lambda_m,
        band_bandwidth_m=band_bandwidth_m,
        free_spectral_range_fraction=fraction,
        pixels_per_resolution_element=params.awg_pixels_per_resolution_element,
    )


def _spectro_sky_rate_hz_by_arm(
    state: SimulationState,
    configured_rate_hz_per_port: float,
    n_arms: int,
    *,
    u_stack: NDArray[np.complex128],
    spectro_idx: NDArray[np.intp],
) -> NDArray[np.float64]:
    """``_spectro_sky_rate_hz``'s sky per arm, arm by arm: a background
    routed through the retuned rows gives each PBS arm its own routing."""

    sky_hz, source = _resolve_background_rate_hz_per_port(
        state=state,
        configured_rate_hz_per_port=configured_rate_hz_per_port,
        port_kind="spectro",
    )
    background = state.results.components.get(source)
    if not (isinstance(background, dict) and "sky_rate_hz_per_input_mode" in background):
        return np.full(n_arms, float(sky_hz))
    from nullsim.stages.background.nayra_sky import _diffuse_port_routing_with_arms

    n_bins = int(u_stack.shape[2])
    published_sky = float(background["sky_rate_hz_per_spectro_port"])
    additive_hz = float(
        background.get("background_rate_hz_per_spectro_port", published_sky)
    ) - published_sky
    routing = _diffuse_port_routing_with_arms(
        _with_retuned_chip(state, u_stack), n_bins
    )[3]  # (arms, outputs, bins)
    if routing.shape[0] != n_arms:
        routing = np.broadcast_to(routing.mean(axis=0), (n_arms, *routing.shape[1:]))
    per_input = _sky_per_input_per_bin_hz(background, n_bins)
    return np.array(
        [float(np.mean(r[spectro_idx], axis=0) @ per_input) + additive_hz for r in routing]
    )


def _mesh_tracking_payload(
    *,
    state: SimulationState,
    params: Any,
    detection_sensitivity: Mapping[str, Any],
    tracking: MeshTracking | None,
    trim: SpectroTrim | None,
    combine_weights: NDArray[np.float64],
) -> dict[str, Any]:
    """Which tracking and trim the leak uses, and the tracker on each mesh.
    The combined trim is weighted as the arms' floors are combined."""

    detection = next(
        (
            tracker_summary(payload, detection_sensitivity)
            for name, payload in reversed(tuple(state.results.components.items()))
            if name.startswith(TRACKER_PREFIX) and isinstance(payload, dict)
        ),
        None,
    )
    used = detection if tracking is None else tracking.summary
    return {
        "tracking_mesh": params.tracking_mesh,
        "tracker_detection_mesh": detection,
        "tracker_characterization_mesh": None if tracking is None else tracking.summary,
        "tracker_rate_clipped": None if used is None else used["tracker_rate_clipped"],
        "spectro_setpoint_trim": bool(params.spectro_setpoint_trim),
        "spectro_n_trim_modes": None if trim is None else trim.n_trim_modes,
        "spectro_trim_loop_bandwidth_hz": None if trim is None else trim.loop_bandwidth_hz,
        "spectro_trim_throughput": None if trim is None else trim.throughput,
        "spectro_trim_leakage_per_arm": (
            None if trim is None else np.asarray(trim.leakage_per_arm, dtype=np.float64)
        ),
        "spectro_trim_leakage": (
            None
            if trim is None
            else float(np.asarray(combine_weights) @ np.asarray(trim.leakage_per_arm))
        ),
        "spectro_trim_arm_stellar_shares": (
            None if trim is None else np.asarray(trim.arm_weights, dtype=np.float64)
        ),
        "spectro_detection_trim_share": None if trim is None else trim.detection_share,
    }


def _spectro_bias_leakage(
    *,
    sensitivity: dict[str, Any],
    n_dark_ports: int,
    n_spectro_ports: int,
    arm_index: int | None = None,
) -> float:
    """Spectro ports' share of the setpoint-residual plus dither leakage, or
    the spectro port's own trim when the stage solved one (SPECTRO_TRIM_KEY)."""

    trim = sensitivity.get(SPECTRO_TRIM_KEY)
    if trim is not None:
        return float(trim[int(arm_index or 0)])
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


def _detection_floor_override_extra(
    sensitivity: dict[str, Any], *, without_setpoint_trim: bool = False
) -> float:
    if without_setpoint_trim and "effective_null_with_disk_without_setpoint_trim" not in sensitivity:
        # Checked first: a legacy payload must not run with a zero share.
        raise ValueError(
            "spectro_setpoint_trim needs sensitivity's "
            "effective_null_with_disk_without_setpoint_trim."
        )
    realized_null = _optional_float(sensitivity.get("realized_null_depth"))
    disk_floor = _optional_float(sensitivity.get("disk_null_floor")) or 0.0
    effective_null = _optional_float(sensitivity.get("effective_null_with_disk"))
    if effective_null is None or realized_null is None:
        return 0.0
    if without_setpoint_trim:
        # The floor sensitivity would publish without its trim, under its
        # residual-starlight rule (which can hide or replace the trim).
        effective_null = float(sensitivity["effective_null_with_disk_without_setpoint_trim"])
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
    acceptance: ModeAcceptance | None = None,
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
    if acceptance is not None:
        if position_angle_rad is None:
            raise ValueError("an acceptance model needs the planet position angle.")
        amp = acceptance.relative_amplitude(
            separation_rad * math.sin(position_angle_rad),
            separation_rad * math.cos(position_angle_rad),
            sub_diameters_m,
            float(wavelength_m),
        )
        return np.asarray(np.abs(amp) ** 2, dtype=np.float64)
    return np.asarray(
        angular_coupling_factor(separation_rad, sub_diameters_m, float(wavelength_m)),
        dtype=np.float64,
    )


def _band_evaluated_spectro_metrics(
    *,
    u_stack: NDArray[np.complex128],
    stellar_u_stack: NDArray[np.complex128] | None = None,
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
    acceptance: ModeAcceptance | None = None,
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

    star_stack = u_stack if stellar_u_stack is None else stellar_u_stack
    for index, wavelength_m in enumerate(wavelengths_m):
        unitary = u_stack[:, :, index]
        on_axis_output = star_stack[:, :, index] @ base_amplitudes.astype(np.complex128)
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
            acceptance=acceptance,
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
            acceptance=acceptance,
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
    params: Any,
) -> tuple[NDArray[np.float64], ...]:
    """The upstream chip as a warm start, from the component the tracker
    term also reads (``_chip_optimization_component``)."""

    if not params.use_upstream_chip_params_start:
        return ()
    name, payload = _chip_optimization_component(
        state, params.optimization_source, "characterization"
    )
    if payload is None:
        return ()
    if "optimal_chip_params" not in payload:
        raise KeyError(
            f"characterization optimization_source {name!r} has no optimal_chip_params."
        )
    return (np.asarray(payload["optimal_chip_params"], dtype=np.float64),)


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
    warn_if_band_mismatch(band, wavelength_grid_um, "characterization")
    magnitude = band_magnitude(
        float(state.scene.star_jmag), band.upper(), state.scene.star_band_magnitudes
    )
    area_m2 = _resolve_collecting_area_m2(state)
    bandwidth_um = _bandwidth_per_bin_um(
        wavelength_grid_um,
        total_band_bandwidth_um=band_bandwidth_um_override,
    )
    rate_per_m2 = np.array(
        [
            photon_rate_per_m2_per_bin(
                magnitude,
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
