"""Closed-loop fringe-tracking residual piston OPD stage (SPEC §15.3 Pass 4b).

The residual follows the full KILO ``piston_servo_residual`` model below.
The former legacy path (``use_full_piston_servo_residual=False``: bare
Shao-Colavita shot noise plus a standalone Conan lag term) is rejected at
validation: its lag variance ``(f_piston/f_servo)^(5/3)`` rad^2 carries no
r0 or upstream piston amplitude, and a fixed phase variance makes the OPD
scale with wavelength.

Full-physics path (KILO_PARITY_PLAN §2.3) — reproduces KILO ``piston_servo_residual``
(``kilo/fringe_tracking.py:335-471``) using the per-component AO piston
breakdown the upstream ``ao.pyramid_wfs`` publishes on
``state.wavefront.components['ao_residual']['piston_opd_nm']``:

    σ²_residual = η · σ²_temp · (f_char / f_s)^{5/3} · g_pred
                + σ²_photon
                + (1 − η) · σ²_temp
                + σ²_irreducible

with ``η`` from :func:`_piston_sensing_efficiency`, ``σ²_temp`` =
piston-filtered AO temporal variance, and ``σ²_irreducible`` =
piston-filtered AO fitting + WFS-noise variance. Capped at the
uncorrected total so the servo never makes things worse.

The result is written to ``state.opd_budget.components``
as the named component ``fringe_tracking.closed_loop_residual`` with

    rms_opd_nm = sqrt(σ²_residual) · λ_center_m / (2 π) · 1e9

The upstream piston components the tracker replaces are marked
``superseded=True`` via ``dataclasses.replace`` so they stay in
``components`` for plot history but stop counting toward the rebuilt
``total_rms_opd_nm`` (the same pattern Pass 1's ``pyramid_wfs`` uses on
``atmos_piston``; see SPEC §6.2).

The stage emits one global residual rather than per-arm components
because the current ``OPDBudget`` is a single global sub-budget.
KILO's multi-telescope ``compute_servo_corrected_piston`` likewise
returns a single per-telescope residual that the caller broadcasts;
per-aperture diagnostics are deferred to a future ``state.results``-
only stage.

References:

- Shao & Colavita 1992, A&A 262, 353 — shot-noise-limited fringe
  estimator.
- Conan, Rousset & Madec 1995, JOSA-A 12, 1559 — piston-specific
  Greenwood frequency ``f_piston = 0.134 · v_wind / D_eff``.
- KILO ``fringe_tracking.py`` lines 67-95 (Shao-Colavita primitive),
  335-471 (``piston_servo_residual`` full-physics reference).
- NAYRA ``fringe_tracking.py`` predictive-default overrides.
- ``tests/stages/notes/fringe_tracking.md`` for the full source survey.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator
from pydantic import Field as PydanticField

from nullsim.physics.fringe_observability import (
    differential_piston_basis,
    partially_coherent_channel_count_response,
    spectral_channel_count_response_matrix,
)
from nullsim.physics.fringe_tracking import (
    PhotonKalmanResidual,
    VIBRATION_BROADBAND_CUTOFF_HZ,
    fiber_drift_kalman_bucy_residual,
    fiber_drift_tracking_residual,
    fusion_effective_broadband_rms_m,
    ornstein_uhlenbeck_structure_function_m2,
    photon_kalman_residual_budget,
    piston_psd_knee_hz,
    projected_within_telescope_covariance_m2,
    servo_residual_variance_flat_knee,
    vibration_residual_rms_nm,
    von_karman_differential_piston_rms_m,
)
from nullsim.pipeline import (
    BaseStage,
    OPDBudget,
    OPDComponent,
    SimulationState,
    register_stage,
)
from nullsim.stages._science_bands import (
    ScienceBandSpec,
    pooled_band_photon_ratios,
    simultaneous_band_rate_scale,
)
from nullsim.stages._utils import detector_n_pol_arms, unique_component_name

_MICRON_TO_M = 1.0e-6
_M_TO_NM = 1.0e9
_CONAN_PISTON_COEFFICIENT = 0.134
_FIVE_THIRDS = 5.0 / 3.0
# Per-SNSPD count-rate capability (0.1e9 cps); trackers gang multiple
# SNSPDs per port for higher capacity via tracker_n_detectors_per_port.
# Matches the detector.snspd stage's 1e8 Hz device default.
_SNSPD_MAX_RATE_HZ = 1.0e8
# Detector payload keys holding the true-wavelength, uncapped port rates the
# tracker reads (_tracker_true_wavelength_rates), first present wins.
TRUE_RATE_KEYS = (
    "pre_energy_response_port_rate_hz_per_wavelength",
    "true_rates_hz_per_port_wavelength",
    "uncapped_port_rate_hz_per_wavelength",
)


@dataclass(frozen=True)
class _ResidualTermsRad2:
    iid_per_mode: float
    common_differential: float
    inter_telescope: float
    vibration: float

    @property
    def total(self) -> float:
        return self.iid_per_mode + self.common_differential


@dataclass(frozen=True)
class _TrackerPhotonBudget:
    photons_per_channel_per_frame: float
    rate_per_port_hz: float
    usable_rate_per_port_hz: float
    rate_cap_hz: float
    rate_clipped: bool
    # Polarization arms whose counts were pooled into each physical port.
    n_pol_arms: int = 1
    # Per-detector-port true-wavelength usable rates (n_bright_channels, n_wl),
    # QE-adjusted, per-port SNSPD-capped, and scaled by information_scale.
    bright_usable_rates_by_wl_hz: np.ndarray | None = None
    # Unclipped physical rates (n_bright_channels, n_wl) and per-channel cap so
    # multi-channel AWG Fisher builders can apply the cap per spectral channel.
    bright_unclipped_phys_by_wl_hz: np.ndarray | None = None
    information_to_photon_scale: float = 1.0
    per_channel_cap_hz: float = 0.0
    # Unclipped physical rates of every detector output (bright, dark, and
    # spectro rows in photon_rates order), QE-adjusted like the bright rows:
    # the detector's one power-to-counts conversion, for fiber_crlb_source.
    all_unclipped_phys_by_wl_hz: np.ndarray | None = None


@register_stage
class ClosedLoopFringeTracker(BaseStage):
    """Add closed-loop fringe-tracking residual piston OPD to the budget."""

    type_name = "fringe_tracking.closed_loop"
    family = "fringe_tracking"
    consumes = frozenset({"photon_rates", "opd_budget", "wavefront", "geometry"})
    produces = frozenset({"opd_budget", "results"})
    # Reads ``scene.star_jmag`` (simultaneous-band rate scale), ``field``, and
    # ``results`` (detector QE for ``tracker_qe``) opportunistically when those
    # params are active.
    cache_key_extras = frozenset({"scene", "field", "results"})

    class Params(BaseModel):
        """Validated params matching KILO/NAYRA fringe-tracking config names."""

        model_config = ConfigDict(
            extra="forbid",
            frozen=True,
            allow_inf_nan=False,
        )

        # Phase 2: None (default) triggers KILO's photon-limited optimum
        # (optimal_piston_servo_bandwidth, KILO fringe_tracking.py L286).
        # An explicit float pins the bandwidth as before (legacy configs).
        servo_bw_hz: float | None = PydanticField(default=None, gt=0.0)
        control_model: Literal["classical", "photon_kalman"] = "classical"
        fringe_visibility: float = PydanticField(default=0.9, gt=0.0, le=1.0)
        n_spectral_channels: int = PydanticField(default=10, ge=1)
        # n_spectral_eff is the KILO ``piston_servo_residual`` averaging
        # factor; used both by ``piston_sensing_efficiency`` (when
        # ``use_full_piston_servo_residual=True``) and reserved on the
        # params for back-compat with existing configs.
        n_spectral_eff: float = PydanticField(default=2.5, gt=0.0)
        predictive_lag_reduction: float = PydanticField(
            default=0.33, gt=0.0, le=1.0
        )
        inter_telescope_piston: bool = False
        outer_scale_m: float = PydanticField(default=25.0, gt=0.0)
        vibration_line_frequencies_hz: tuple[float, ...] = ()
        vibration_line_rms_nm: tuple[float, ...] = ()
        vibration_broadband_rms_nm: float = PydanticField(default=0.0, ge=0.0)
        loop_latency_s: float = PydanticField(default=5.0e-5, gt=0.0)
        accelerometer_fusion: bool = False
        # Hardware-characterization input: coherent broadband vibration fraction
        # observed in accelerometer telemetry, not a free fit parameter.
        fusion_coherent_fraction: float = PydanticField(default=0.7, ge=0.0, le=1.0)
        # Hardware-characterization input: feedforward RMS suppression on the
        # coherent broadband floor, not a free fit parameter.
        fusion_broadband_suppression: float = PydanticField(default=2.5, ge=1.0)
        line_tracking_residual_floor_nm: float = PydanticField(default=2.0, ge=0.0)
        tracker_n_detectors_per_port: int = PydanticField(default=1, ge=1)
        servo_bandwidth_fraction: float = PydanticField(default=0.05, gt=0.0, le=1.0)
        sample_rate_max_hz: float = PydanticField(default=10000.0, gt=20.0)
        # Per-channel dark-count rate at the FT readout (counts/s).
        # 0.0 reproduces KILO's photon-counting limit for MKID/SNSPD;
        # set to ``snspd_dark_rate_hz / n_spectral_channels`` to mirror
        # KILO ``fringe_tracking_phase_noise``'s dark-count contribution.
        dark_rate_hz_per_channel: float = PydanticField(default=0.0, ge=0.0)
        wind_speed_m_s: float = PydanticField(default=10.0, gt=0.0)
        # Phase 2: When None (default), f_char defaults to the
        # subaperture diameter published by upstream ao.pyramid_wfs
        # (``piston_subaperture_diameter_m``). Atmospheric piston between
        # sub-apertures is driven by independent wind crossings of each
        # sub-aperture, so the timescale is d_sub / v_wind (KILO
        # fringe_tracking.py L376). The pre-Phase-2 default fell back to
        # the full primary diameter and over-stated f_char by ~5x for
        # Keck (~10 m / ~1.93 m).
        effective_baseline_m: float | None = PydanticField(default=None, gt=0.0)
        superseded_components: tuple[str, ...] = PydanticField(
            default=(
                "atmos_piston",
                "ao_temporal",
                "ao_fitting",
                "ao_wfs_noise",
            ),
            min_length=1,
        )
        # KILO_PARITY_PLAN §2.3: the residual is the full KILO
        # ``piston_servo_residual`` decomposition (lag_reduced + photon +
        # uncorrectable_temporal + irreducible piston-filtered fitting+WFS
        # noise) read from the upstream ``ao_residual`` component. Kept as a
        # field so existing configs validate; False is rejected below.
        use_full_piston_servo_residual: bool = True
        # Total number of chip-input modes. Used by
        # ``piston_sensing_efficiency`` when the full residual mode is
        # enabled. Falls back to ``geometry.n_apertures × n_subapertures``
        # when None.
        n_modes: int | None = PydanticField(default=None, ge=2)
        # Instruments such as NAYRA observe multiple science bands
        # simultaneously and can feed all those bright-port photons to the
        # fringe tracker. The resolved run still carries one spectral grid;
        # this optional list scales the current-grid bright-port rate to the
        # summed science-band rate for servo photon noise and auto bandwidth.
        simultaneous_science_bands: tuple[str, ...] = ()
        simultaneous_science_band_transmissions: tuple[float, ...] = ()
        # Bands outside the letter table (center, width, zero-point band,
        # relative transmission); pooled with the letters above.
        simultaneous_science_band_specs: tuple[ScienceBandSpec, ...] = ()
        # Thermomechanical OPD drift per fiber, a stationary Ornstein-Uhlenbeck
        # process independent between fibers (0 disables). The intra-telescope
        # part is tracked per mode; each telescope's fiber mean feeds the
        # inter-telescope loop. See tests/physics/notes/fringe_disturbances.md.
        fiber_opd_rms_nm: float = PydanticField(default=0.0, ge=0.0)
        fiber_correlation_time_s: float = PydanticField(default=1.0, gt=0.0)
        # Optional tracker detector QE (e.g. 0.85 for SNSPD when upstream
        # science rates carry MKID QE 0.70). Scales pre-clip bright rates by
        # tracker_qe / upstream_detector_qe without breaking configs that
        # already run SNSPD rates.
        tracker_qe: float | None = PydanticField(default=None, gt=0.0, le=1.0)
        # Fiber-tracking estimator and covariance models (opt-in upgrades;
        # defaults preserve legacy boxcar/IID/scalar behavior).
        fiber_estimator_model: Literal["boxcar", "kalman_bucy"] = "boxcar"
        fiber_covariance_model: Literal["iid", "projected"] = "iid"
        fiber_crlb_model: Literal["scalar", "chip_fisher"] = "scalar"
        fiber_crlb_n_spectral_channels: int = PydanticField(default=4, ge=1)
        # Star seen by the chip_fisher bright-output counts. "on_axis" is the
        # detector's on-axis rates. "disk" is the scene star's uniform disk:
        # the disk-coherence rows of each arm's chip-input field, counted at
        # the detector's counts per unit power and the on-axis total stellar
        # power, so an output the on-axis star leaves nearly dark collects
        # the disk's light (and loses the piston information a near-null
        # point source keeps). Reads the scene and the pupil geometry.
        fiber_crlb_source: Literal["on_axis", "disk"] = "on_axis"
        # Optional post-metrology science-wavelength fiber OPD residual (nm).
        # By default it is left uncorrected by starlight (the same disturbance
        # is never corrected twice); fiber_metrology_starlight_tracking below
        # lets the starlight tracker act on it instead.
        fiber_metrology_residual_nm: float | None = PydanticField(
            default=None, ge=0.0
        )
        fiber_metrology_bandwidth_hz: float | None = PydanticField(
            default=None, gt=0.0
        )
        # Opt-in: let the starlight fiber tracker act on what metrology leaves.
        # Metrology removes the raw fiber_opd_rms_nm drift; its residual is
        # modeled as an independent Ornstein-Uhlenbeck process per fiber per
        # PBS arm with RMS fiber_metrology_residual_nm and correlation time
        # 1 / (4 fiber_metrology_bandwidth_hz) (the averaging-bandwidth
        # convention, so an untracked residual keeps fiber_metrology_bandwidth_hz;
        # fiber_correlation_time_s when the bandwidth is unset). The residual
        # is real path error at the science wavelength (non-common-path
        # metrology error included), so starlight sees it, and it is tracked in
        # place of the raw drift. Modeled for two telescopes with projected
        # covariance and the chip_fisher CRLB (see
        # _complete_metrology_fiber_modes). False keeps the residual
        # uncorrected at its asserted value.
        fiber_metrology_starlight_tracking: bool = False

        @model_validator(mode="after")
        def _validate_vibration_lines(self) -> Self:
            if (
                self.fiber_metrology_starlight_tracking
                and self.fiber_metrology_residual_nm is None
            ):
                raise ValueError(
                    "fiber_metrology_starlight_tracking = true needs "
                    "fiber_metrology_residual_nm."
                )
            if self.fiber_metrology_starlight_tracking and (
                self.fiber_estimator_model != "kalman_bucy"
                or self.fiber_covariance_model != "projected"
                or self.fiber_crlb_model != "chip_fisher"
            ):
                raise ValueError(
                    "fiber_metrology_starlight_tracking = true is modeled only "
                    "with fiber_estimator_model = 'kalman_bucy', "
                    "fiber_covariance_model = 'projected', and "
                    "fiber_crlb_model = 'chip_fisher'."
                )
            if self.fiber_crlb_source == "disk" and self.fiber_crlb_model != "chip_fisher":
                raise ValueError(
                    "fiber_crlb_source = 'disk' needs fiber_crlb_model = 'chip_fisher'."
                )
            if (
                self.fiber_opd_rms_nm > 0.0
                or self.fiber_metrology_residual_nm is not None
                or self.fiber_crlb_model == "chip_fisher"
            ) and self.control_model != "photon_kalman":
                raise ValueError(
                    "fiber_opd_rms_nm > 0, fiber_metrology_residual_nm, and "
                    "fiber_crlb_model='chip_fisher' are modeled only for "
                    "control_model='photon_kalman'."
                )
            if not self.use_full_piston_servo_residual:
                raise ValueError(
                    "use_full_piston_servo_residual=false selected the removed "
                    "legacy servo-lag model, whose lag variance "
                    "(f_piston/f_servo)^(5/3) rad^2 ignores r0 and the upstream "
                    "AO piston and so scales the OPD residual with wavelength. "
                    "Drop the key (the full KILO piston_servo_residual model is "
                    "the only one) and add an ao.pyramid_wfs stage upstream."
                )
            if len(self.vibration_line_frequencies_hz) != len(self.vibration_line_rms_nm):
                raise ValueError(
                    "vibration_line_frequencies_hz and vibration_line_rms_nm "
                    "must have equal length."
                )
            if any(value < 0.0 for value in self.vibration_line_frequencies_hz):
                raise ValueError("vibration_line_frequencies_hz must be non-negative.")
            if any(value < 0.0 for value in self.vibration_line_rms_nm):
                raise ValueError("vibration_line_rms_nm must be non-negative.")
            return self

    def required_consumes(self) -> frozenset[str]:
        required = set(self.consumes)
        params = self.params_model
        if params.fiber_crlb_model == "chip_fisher":
            required.update({"field", "results"})
        if params.fiber_crlb_source == "disk":
            # The star's diameter and pointing, and (sector subapertures) the
            # injection's coupling design wavelength.
            required.update({"scene", "throughput"})
        if params.simultaneous_science_bands or params.simultaneous_science_band_specs:
            # Pooled bands price each band's photons from the scene star.
            required.add("scene")
        return frozenset(required)

    def apply(self, state: SimulationState) -> SimulationState:
        params = self.params_model

        wavelength_grid_um = _require_wavelength_grid_um(state, self.type_name)
        wavelength_center_m = _representative_wavelength_m(wavelength_grid_um)

        upstream_name, upstream_component = _require_upstream_component(
            state, params.superseded_components, self.type_name
        )
        # σ²_atmos is still pulled (and rolled into provenance) so the
        # upstream-component contract stays the same, but the Conan
        # lag formula no longer multiplies by it (Tier 2.1 fix).
        _ = _opd_nm_to_phase_variance_rad2(
            upstream_component.rms_opd_nm, wavelength_center_m
        )

        effective_baseline_m = _effective_baseline_m(state, params, self.type_name)
        ao_payload = state.wavefront.components.get("ao_residual")
        if isinstance(ao_payload, dict):
            v_char_m_s = float(
                ao_payload.get("effective_wind_speed_m_s", params.wind_speed_m_s)
            )
        else:
            v_char_m_s = float(params.wind_speed_m_s)
        f_char_hz = _CONAN_PISTON_COEFFICIENT * v_char_m_s / effective_baseline_m
        if params.control_model == "photon_kalman":
            common_terms, photon_kalman_breakdown = _photon_kalman_common_terms_rad2(
                state=state,
                params=params,
                wavelength_center_m=wavelength_center_m,
                wind_speed_m_s=v_char_m_s,
                stage_name=self.type_name,
            )
            f_3db_hz = float(photon_kalman_breakdown["photon_kalman_f_3db_equiv_hz"])
            # Frame-free photon counting: the real update cadence is the
            # loop latency, not f_3db / servo_bandwidth_fraction (which
            # published a fictional f_sample_hz above sample_rate_max_hz
            # in the same payload — review 2026-06-10).
            sample_rate_hz = 1.0 / float(params.loop_latency_s)
            servo_bandwidth_source = "photon_kalman"
            # Accounting convention (review 2026-06-10 Issue 16):
            # ALL tracker measurement noise is charged to the rank-1
            # inter-telescope common mode (the photon-Kalman estimation
            # term inside common_terms); the per-mode IID budget keeps
            # sigma2_shot=0 under the assumption that per-mode pistons
            # are slow/small and tracked with long effective windows.
            # The lag term below still uses the fast common-mode
            # f_3db — conservative for slow per-mode loops since the
            # lag contribution is negligible at f_char << f_3db.
            sigma2_iid_per_mode, breakdown = _piston_servo_residual_rad2(
                state=state,
                params=params,
                wavelength_center_m=wavelength_center_m,
                f_3db_hz=f_3db_hz,
                f_char_hz=f_char_hz,
                sigma2_shot=0.0,
                stage_name=self.type_name,
            )
            if (
                params.fiber_opd_rms_nm > 0.0
                or params.fiber_metrology_residual_nm is not None
            ):
                sigma2_iid_per_mode += photon_kalman_breakdown.get(
                    "sigma2_fiber_per_mode_rad2", 0.0
                )
            breakdown.update(photon_kalman_breakdown)
        else:
            sample_rate_hz, servo_bandwidth_source = _resolve_sample_rate_hz(
                state=state,
                params=params,
                wavelength_center_m=wavelength_center_m,
                f_char_hz=f_char_hz,
                stage_name=self.type_name,
            )
            f_3db_hz = float(params.servo_bandwidth_fraction) * sample_rate_hz
            sigma2_shot = _photon_residual_variance_rad2(
                state=state,
                params=params,
                stage_name=self.type_name,
                sample_rate_hz=sample_rate_hz,
            )

            sigma2_iid_per_mode, breakdown = _piston_servo_residual_rad2(
                state=state,
                params=params,
                wavelength_center_m=wavelength_center_m,
                f_3db_hz=f_3db_hz,
                f_char_hz=f_char_hz,
                sigma2_shot=sigma2_shot,
                stage_name=self.type_name,
            )
            common_terms = _common_disturbance_terms_rad2(
                state=state,
                params=params,
                wavelength_center_m=wavelength_center_m,
                f_3db_hz=f_3db_hz,
                wind_speed_m_s=v_char_m_s,
                stage_name=self.type_name,
            )
        terms = _ResidualTermsRad2(
            iid_per_mode=float(sigma2_iid_per_mode),
            **common_terms,
        )
        tracker_budget = _tracker_photon_budget(
            state,
            params,
            self.type_name,
            sample_rate_hz=sample_rate_hz,
        )
        breakdown["control_model"] = params.control_model
        breakdown["tracker_rate_per_port_hz"] = float(tracker_budget.rate_per_port_hz)
        breakdown["tracker_usable_rate_per_port_hz"] = float(
            tracker_budget.usable_rate_per_port_hz
        )
        breakdown["tracker_rate_cap_hz"] = float(tracker_budget.rate_cap_hz)
        breakdown["tracker_rate_clipped"] = bool(tracker_budget.rate_clipped)
        sigma2_residual = terms.total
        breakdown["sigma2_residual_rad2"] = float(sigma2_residual)
        breakdown["sigma2_iid_per_mode_rad2"] = float(terms.iid_per_mode)
        breakdown["sigma2_common_differential_rad2"] = float(
            terms.common_differential
        )
        breakdown["sigma2_inter_telescope_rad2"] = float(terms.inter_telescope)
        if params.inter_telescope_piston:
            # The pair-averaged disturbance the servo acts on, for audit.
            breakdown["inter_telescope_uncorrected_piston_rms_m"] = math.sqrt(
                _inter_telescope_piston_variance_m2(state, params, self.type_name)
            )
        breakdown["sigma2_vibration_rad2"] = float(terms.vibration)
        breakdown["servo_bandwidth_hz"] = float(f_3db_hz)
        breakdown["f_sample_hz"] = float(sample_rate_hz)
        breakdown["f_3db_hz"] = float(f_3db_hz)
        breakdown["servo_bandwidth_fraction"] = float(params.servo_bandwidth_fraction)
        breakdown["sample_rate_max_hz"] = float(params.sample_rate_max_hz)
        breakdown["servo_bandwidth_source"] = servo_bandwidth_source
        (
            simultaneous_rate_scale,
            simultaneous_bands,
            current_band,
        ) = _simultaneous_science_band_scale(state, params, self.type_name)
        breakdown["current_science_band"] = current_band
        breakdown["simultaneous_science_bands"] = simultaneous_bands
        breakdown["simultaneous_science_band_rate_scale"] = float(
            simultaneous_rate_scale
        )
        breakdown["simultaneous_science_band_information_scale"] = float(
            _simultaneous_science_band_scale(
                state, params, self.type_name, information_weighted=True,
            )[0]
        )
        residual_rms_opd_nm = _phase_variance_rad2_to_opd_nm(
            sigma2_residual, wavelength_center_m
        )
        residual_iid_per_mode_nm = _phase_variance_rad2_to_opd_nm(
            terms.iid_per_mode,
            wavelength_center_m,
        )
        sigma_inter_telescope_residual_nm = _phase_variance_rad2_to_opd_nm(
            terms.inter_telescope,
            wavelength_center_m,
        )
        sigma_vibration_residual_nm = _phase_variance_rad2_to_opd_nm(
            terms.vibration,
            wavelength_center_m,
        )
        residual_common_differential_nm = _phase_variance_rad2_to_opd_nm(
            terms.common_differential,
            wavelength_center_m,
        )

        opd_budget = _updated_opd_budget(
            state=state,
            superseded_names=params.superseded_components,
            residual_rms_opd_nm=residual_rms_opd_nm,
            instance_id=self.context.instance_id,
        )
        # Publish the σ² breakdown as a results component so the debug
        # report can render the lag / photon / uncorrectable / irreducible
        # waterfall directly (KILO_PARITY_PLAN §2.3 visualization).
        component_name = unique_component_name(
            self.type_name,
            state.results.components,
            self.context.instance_id,
        )
        results = state.results.add_component(
            component_name,
            {
                **breakdown,
                "residual_rms_opd_nm": float(residual_rms_opd_nm),
                "residual_iid_per_mode_nm": float(residual_iid_per_mode_nm),
                "sigma_inter_telescope_residual_nm": float(
                    sigma_inter_telescope_residual_nm
                ),
                "sigma_vibration_residual_nm": float(sigma_vibration_residual_nm),
                "residual_common_differential_nm": float(
                    residual_common_differential_nm
                ),
                "wavelength_center_m": float(wavelength_center_m),
                # The validated params, so the characterization stages can
                # run this tracker on their retuned mesh.
                "tracker_params": dict(self.params),
                "upstream_component": upstream_name,
                "source_model": (
                    "nullsim.stages.fringe_tracking.closed_loop "
                    f"({breakdown['mode']})."
                ),
            },
        )
        return replace(state, opd_budget=opd_budget, results=results)


def _require_wavelength_grid_um(
    state: SimulationState, stage_name: str
) -> tuple[float, ...]:
    wavelength_grid_um = (
        state.field.wavelength_grid_um
        or state.wavefront.wavelength_grid_um
        or state.throughput.wavelength_grid_um
        or state.photon_rates.wavelength_grid_um
    )
    if not wavelength_grid_um:
        raise ValueError(
            f"{stage_name} requires a non-empty wavelength grid from a "
            "Pass 1+ stage (field, wavefront, throughput, or photon_rates)."
        )
    return wavelength_grid_um


def _representative_wavelength_m(wavelength_grid_um: tuple[float, ...]) -> float:
    representative_index = len(wavelength_grid_um) // 2
    return float(wavelength_grid_um[representative_index]) * _MICRON_TO_M


def _require_upstream_component(
    state: SimulationState, names: tuple[str, ...], stage_name: str
) -> tuple[str, OPDComponent]:
    components = state.opd_budget.components
    for name in names:
        component = components.get(name)
        if isinstance(component, OPDComponent):
            break
    else:
        raise ValueError(
            f"{stage_name} requires at least one upstream OPDComponent from "
            f"{names!r} in state.opd_budget.components (set "
            "Params.superseded_components to the upstream piston components "
            "that the fringe tracker replaces)."
        )
    if not math.isfinite(component.rms_opd_nm) or component.rms_opd_nm < 0.0:
        raise ValueError(
            f"{stage_name} expects finite non-negative rms_opd_nm on "
            f"upstream component {name!r}, got {component.rms_opd_nm!r}."
        )
    return name, component


def _effective_baseline_m(
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    stage_name: str,
) -> float:
    """Resolve the wind-crossing scale used in the Conan f_char formula.

    Phase 2 (KILO ``fringe_tracking.py`` L376): the atmospheric piston
    timescale between two sub-apertures is set by independent wind
    crossings of each sub-aperture, so ``f_char = 0.134 * v_wind / d_sub``.
    Priority:
      1. Explicit ``params.effective_baseline_m`` (legacy override).
      2. ``piston_subaperture_diameter_m`` from the upstream
         ``ao_residual`` component.
      3. ``state.geometry.diameter_m`` — the pre-Phase-2 fallback,
         retained for atmosphere-only configs that omit ao.pyramid_wfs.
    """

    if params.effective_baseline_m is not None:
        return float(params.effective_baseline_m)

    ao_payload = state.wavefront.components.get("ao_residual")
    if isinstance(ao_payload, dict):
        sub_diameter = ao_payload.get("piston_subaperture_diameter_m")
        if sub_diameter is not None and math.isfinite(float(sub_diameter)) and float(sub_diameter) > 0.0:
            return float(sub_diameter)

    geometry_diameter_m = state.geometry.diameter_m
    if geometry_diameter_m is None or not math.isfinite(geometry_diameter_m):
        raise ValueError(
            f"{stage_name} requires either Params.effective_baseline_m, "
            "an upstream ao.pyramid_wfs publishing "
            "piston_subaperture_diameter_m, or geometry.diameter_m."
        )
    if geometry_diameter_m <= 0.0:
        raise ValueError(
            f"{stage_name} requires positive geometry.diameter_m, got "
            f"{geometry_diameter_m}."
        )
    return float(geometry_diameter_m)


def _resolve_sample_rate_hz(
    *,
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    wavelength_center_m: float,
    f_char_hz: float,
    stage_name: str,
) -> tuple[float, str]:
    """Resolve the fringe-tracker sample rate and a one-word source tag.

    ``params.servo_bw_hz`` remains the user-facing explicit 3 dB bandwidth.
    When pinned, the implied sample rate is ``f_3db / bandwidth_fraction``.
    When omitted, the stage grid-searches sample rate directly.
    """

    if params.servo_bw_hz is not None:
        return (
            float(params.servo_bw_hz) / float(params.servo_bandwidth_fraction),
            "params",
        )

    f_grid_hz = np.logspace(
        math.log10(20.0),
        math.log10(float(params.sample_rate_max_hz)),
        241,
    )
    return (
        _optimize_sample_rate_hz(
            state=state,
            params=params,
            wavelength_center_m=wavelength_center_m,
            f_char_hz=f_char_hz,
            f_grid_hz=f_grid_hz,
            stage_name=stage_name,
        ),
        "auto",
    )


def _optimize_sample_rate_hz(
    *,
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    wavelength_center_m: float,
    f_char_hz: float,
    f_grid_hz: np.ndarray,
    stage_name: str,
) -> float:
    """Grid-minimize total residual variance over fringe-tracker sample rate."""

    total_variances = np.array(
        [
            _total_residual_variance_for_sample_rate_rad2(
                state=state,
                params=params,
                wavelength_center_m=wavelength_center_m,
                f_char_hz=f_char_hz,
                sample_rate_hz=float(sample_rate_hz),
                stage_name=stage_name,
            )
            for sample_rate_hz in f_grid_hz
        ],
        dtype=np.float64,
    )
    finite = np.isfinite(total_variances)
    if not finite.any():
        raise ValueError(
            f"{stage_name}: sample-rate optimizer found no finite residual "
            "variance; pin servo_bw_hz explicitly or check the photon budget."
        )
    masked = np.where(finite, total_variances, np.inf)
    return float(f_grid_hz[int(np.argmin(masked))])


def _total_residual_variance_for_sample_rate_rad2(
    *,
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    wavelength_center_m: float,
    f_char_hz: float,
    sample_rate_hz: float,
    stage_name: str,
) -> float:
    f_3db_hz = float(params.servo_bandwidth_fraction) * float(sample_rate_hz)
    sigma2_photon = _photon_residual_variance_rad2(
        state=state,
        params=params,
        stage_name=stage_name,
        sample_rate_hz=sample_rate_hz,
    )
    sigma2_iid_per_mode, _breakdown = _piston_servo_residual_rad2(
        state=state,
        params=params,
        wavelength_center_m=wavelength_center_m,
        f_3db_hz=f_3db_hz,
        f_char_hz=f_char_hz,
        sigma2_shot=sigma2_photon,
        stage_name=stage_name,
    )

    common_terms = _common_disturbance_terms_rad2(
        state=state,
        params=params,
        wavelength_center_m=wavelength_center_m,
        f_3db_hz=f_3db_hz,
        wind_speed_m_s=_effective_wind_speed_m_s(state, params),
        stage_name=stage_name,
    )
    return float(sigma2_iid_per_mode + common_terms["common_differential"])


def _effective_wind_speed_m_s(
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
) -> float:
    ao_payload = state.wavefront.components.get("ao_residual")
    if isinstance(ao_payload, dict):
        return float(ao_payload.get("effective_wind_speed_m_s", params.wind_speed_m_s))
    return float(params.wind_speed_m_s)


def _photon_residual_variance_rad2(
    *,
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    stage_name: str,
    sample_rate_hz: float,
) -> float:
    sigma2_shot_frame, _budget = _shot_frame_variance_and_budget_rad2(
        state,
        params,
        stage_name,
        sample_rate_hz=sample_rate_hz,
    )
    if not math.isfinite(sigma2_shot_frame):
        return sigma2_shot_frame
    return float(
        (math.pi / 2.0)
        * 2.0
        * float(params.servo_bandwidth_fraction)
        * sigma2_shot_frame
    )


def _shot_frame_variance_and_budget_rad2(
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    stage_name: str,
    *,
    sample_rate_hz: float,
) -> tuple[float, _TrackerPhotonBudget]:
    budget = _tracker_photon_budget(
        state,
        params,
        stage_name,
        sample_rate_hz=sample_rate_hz,
    )
    sigma2_per_channel = _shao_colavita_shot_variance_rad2(
        photons_per_channel_per_frame=budget.photons_per_channel_per_frame,
        dark_per_channel_per_frame=params.dark_rate_hz_per_channel
        / float(sample_rate_hz),
        visibility=params.fringe_visibility,
    )
    if not math.isfinite(sigma2_per_channel):
        return sigma2_per_channel, budget
    return sigma2_per_channel / float(params.n_spectral_channels), budget


def _tracker_photon_budget(
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    stage_name: str,
    *,
    sample_rate_hz: float,
) -> _TrackerPhotonBudget:
    rates_hz = state.photon_rates.rates_hz
    if rates_hz is None:
        raise ValueError(
            f"{stage_name} requires state.photon_rates.rates_hz populated by "
            "a Pass 4a detector stage (SNSPDDetector, MKIDDetector, or "
            "IdealCounter)."
        )
    rates = np.asarray(rates_hz, dtype=np.float64)
    if rates.ndim != 2:
        raise ValueError(
            f"{stage_name} expects photon_rates.rates_hz with shape "
            f"(n_ports, n_wavelength); got shape {rates.shape!r}."
        )
    if rates.size == 0:
        raise ValueError(
            f"{stage_name} received empty photon_rates.rates_hz; cannot "
            "compute shot-noise variance."
        )
    if not np.all(np.isfinite(rates)) or bool(np.any(rates < 0.0)):
        raise ValueError(
            f"{stage_name} expects finite non-negative photon_rates.rates_hz."
        )

    # FT shot noise is set by the BRIGHT-port fringe photons, not the dark-
    # port residuals (those would inflate noise on a bad chip without
    # actually carrying fringe signal). Mask on port_labels — same
    # convention as performance.standard._partition_port_rates.
    port_labels = state.photon_rates.port_labels
    if port_labels is None or len(port_labels) != rates.shape[0]:
        raise ValueError(
            f"{stage_name} requires photon_rates.port_labels matching "
            f"rates_hz axis 0 (got {len(port_labels) if port_labels else 0} "
            f"labels vs {rates.shape[0]} ports)."
        )
    bright_mask = np.array(
        [str(label).lower().startswith("bright") for label in port_labels],
        dtype=bool,
    )
    if not bright_mask.any():
        raise ValueError(
            f"{stage_name} found no bright ports in photon_rates.port_labels; "
            "fringe-tracking shot noise needs bright-port fringe photons."
        )

    # KILO_PARITY_PLAN §2.5: KILO ``fringe_tracking_phase_noise``
    # (kilo/fringe_tracking.py:159-162) distributes the total bright-
    # port rate evenly across ``n_bright_ports`` so the per-baseline
    # phase estimator sees per-port × per-channel photons, not the
    # total over all bright ports. Without this division the photon
    # rate per channel is n_bright_ports× too high — Keck 6-bright =
    # 6× over, √6 ≈ 2.4× SNR overestimate on the FT path.
    # Prefer pre-energy-response, pre-MKID-cap true-wavelength rates when
    # modeling a dedicated SNSPD tracker (photon_kalman or explicit tracker_qe)
    # so science-detector MKID saturation and energy redistribution never
    # corrupt tracker flux or chromatic Fisher derivatives.
    raw_detector_rates = _tracker_true_wavelength_rates(state, params, rates)
    n_bright_channels = int(bright_mask.sum())
    bright_rates_2d = np.array(raw_detector_rates[bright_mask], dtype=np.float64, copy=True)
    qe_scale = 1.0
    if params.tracker_qe is not None:
        upstream_qe = _upstream_detector_qe(state)
        if upstream_qe > 0.0:
            qe_scale = float(params.tracker_qe) / upstream_qe
            bright_rates_2d *= qe_scale
    bright_rate_hz = float(bright_rates_2d.sum())
    # Dual-pol PBS-arm detectors publish each tracker port as n_pol_arms
    # channels (bright_0_A, bright_0_B, ...). Both arms of one physical
    # port carry the same piston fringe, so the per-port estimator pools
    # their counts: divide the summed bright rate by PHYSICAL ports, not
    # detector channels (otherwise the per-port shot variance doubles).
    # Each arm chip carries its own tracker detector set, so the per-port
    # SNSPD capacity applies to each detector channel independently.
    n_pol_arms = detector_n_pol_arms(state)
    if n_pol_arms > 1 and n_bright_channels % n_pol_arms == 0:
        n_bright_ports = n_bright_channels // n_pol_arms
    else:
        n_pol_arms = 1
        n_bright_ports = n_bright_channels
    # Physical photons set the detector cap; information-equivalent photons
    # at the reference wavelength set the phase noise (see
    # simultaneous_band_rate_scale). Each pooled band has its own chips and
    # SNSPDs, so each band's photons clip against its own detector set.
    photon_scale, _bands, _current_band = _simultaneous_science_band_scale(
        state, params, stage_name,
    )
    band_weights = _pooled_band_weights(state, params, stage_name)
    information_scale, _bands, _current_band = _simultaneous_science_band_scale(
        state, params, stage_name, information_weighted=True,
    )
    rate_per_port_hz = bright_rate_hz * photon_scale / max(n_bright_ports, 1)
    if params.control_model == "photon_kalman":
        per_channel_cap_hz = float(params.tracker_n_detectors_per_port) * _SNSPD_MAX_RATE_HZ
        n_wl_rates = int(bright_rates_2d.shape[1])
        use_awg_group_cap = (
            params.fiber_crlb_model == "chip_fisher"
            and n_wl_rates > 1
            and min(int(params.fiber_crlb_n_spectral_channels), n_wl_rates) > 1
        )
        if use_awg_group_cap:
            n_ch_cap = min(int(params.fiber_crlb_n_spectral_channels), n_wl_rates)
            wl_groups_cap = tuple(
                arr.astype(np.intp)
                for arr in np.array_split(np.arange(n_wl_rates, dtype=np.intp), n_ch_cap)
                if arr.size > 0
            )
            bright_usable_2d = np.zeros_like(bright_rates_2d)
            rate_clipped = False
            for ratio, weight in band_weights:
                phys_2d = bright_rates_2d * ratio
                for grp in wl_groups_cap:
                    grp_phys = phys_2d[:, grp].sum(axis=1)
                    if bool(np.any(grp_phys > per_channel_cap_hz)):
                        rate_clipped = True
                    grp_clip = np.where(
                        grp_phys > per_channel_cap_hz,
                        per_channel_cap_hz / np.maximum(grp_phys, 1.0e-30),
                        1.0,
                    )
                    bright_usable_2d[:, grp] += (
                        phys_2d[:, grp] * weight * grp_clip[:, np.newaxis]
                    )
            rate_cap_hz = (
                per_channel_cap_hz * n_pol_arms * len(wl_groups_cap) * len(band_weights)
            )
            usable_rate_per_port_hz = float(bright_usable_2d.sum()) / max(n_bright_ports, 1)
        else:
            rate_cap_hz = per_channel_cap_hz * n_pol_arms * len(band_weights)
            channel_rates_hz = bright_rates_2d.sum(axis=1)
            usable_factor = np.zeros_like(channel_rates_hz)
            rate_clipped = False
            for ratio, weight in band_weights:
                per_channel_phys_hz = channel_rates_hz * ratio
                clip_factors = np.where(
                    per_channel_phys_hz > per_channel_cap_hz,
                    per_channel_cap_hz / np.maximum(per_channel_phys_hz, 1.0e-30),
                    1.0,
                )
                rate_clipped |= bool(np.any(per_channel_phys_hz > per_channel_cap_hz))
                usable_factor += ratio * weight * clip_factors
            bright_usable_2d = bright_rates_2d * usable_factor[:, np.newaxis]
            usable_rate_per_port_hz = float(bright_usable_2d.sum()) / max(n_bright_ports, 1)
    else:
        per_channel_cap_hz = 0.0
        rate_cap_hz = 0.0
        bright_usable_2d = bright_rates_2d * information_scale
        usable_rate_per_port_hz = float(bright_usable_2d.sum()) / max(n_bright_ports, 1)
        rate_clipped = False
    tau_frame_s = 1.0 / float(sample_rate_hz)
    rate_per_channel_hz = usable_rate_per_port_hz / params.n_spectral_channels
    return _TrackerPhotonBudget(
        photons_per_channel_per_frame=float(rate_per_channel_hz * tau_frame_s),
        rate_per_port_hz=float(rate_per_port_hz),
        usable_rate_per_port_hz=float(usable_rate_per_port_hz),
        rate_cap_hz=float(rate_cap_hz),
        rate_clipped=bool(rate_clipped),
        n_pol_arms=int(n_pol_arms),
        bright_usable_rates_by_wl_hz=bright_usable_2d,
        bright_unclipped_phys_by_wl_hz=bright_rates_2d * photon_scale,
        information_to_photon_scale=(
            float(information_scale / photon_scale) if photon_scale > 0.0 else 1.0
        ),
        per_channel_cap_hz=float(per_channel_cap_hz),
        all_unclipped_phys_by_wl_hz=np.asarray(raw_detector_rates, dtype=np.float64)
        * (qe_scale * photon_scale),
    )


def _simultaneous_science_band_scale(
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    stage_name: str,
    *,
    information_weighted: bool = False,
) -> tuple[float, tuple[str, ...], str]:
    """Return bright-rate scaling for simultaneous science-band FT photons.

    ``information_weighted`` weights each band by ``(lambda_ref/lambda_b)^2``
    with ``lambda_ref`` the closed-loop reference wavelength (the grid
    middle bin), giving information-equivalent photons for OPD estimation.
    """

    pooled = bool(
        params.simultaneous_science_bands or params.simultaneous_science_band_specs
    )
    if state.scene.star_jmag is None:
        if pooled:
            raise ValueError(
                f"{stage_name}: simultaneous_science_bands requires "
                "scene.star_jmag so the extra band photon budget can be "
                "computed."
            )
        wavelength_grid_um = _require_wavelength_grid_um(state, stage_name)
        return 1.0, (), _infer_current_band(wavelength_grid_um, stage_name)
    wavelength_grid_um = (
        state.photon_rates.wavelength_grid_um
        or _require_wavelength_grid_um(state, stage_name)
    )
    if not pooled:
        return 1.0, (), _infer_current_band(wavelength_grid_um, stage_name)
    reference_wavelength_um = (
        _representative_wavelength_m(_require_wavelength_grid_um(state, stage_name))
        / _MICRON_TO_M
        if information_weighted
        else None
    )
    return simultaneous_band_rate_scale(
        magnitude=float(state.scene.star_jmag),
        current_wavelength_grid_um=wavelength_grid_um,
        science_bands=params.simultaneous_science_bands,
        band_transmissions=params.simultaneous_science_band_transmissions,
        stage_name=stage_name,
        reference_wavelength_um=reference_wavelength_um,
        custom_bands=params.simultaneous_science_band_specs,
        band_magnitudes=state.scene.star_band_magnitudes,
    )


def _pooled_band_weights(
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    stage_name: str,
) -> tuple[tuple[float, float], ...]:
    """``(photon ratio, OPD information weight)`` per pooled band.

    The terms ``simultaneous_band_rate_scale`` sums, kept apart so each
    band's photons can clip on its own detectors. ``((1, 1),)`` when nothing
    is pooled: the run's own band alone.
    """

    if not (params.simultaneous_science_bands or params.simultaneous_science_band_specs):
        return ((1.0, 1.0),)
    grid_um = state.photon_rates.wavelength_grid_um or _require_wavelength_grid_um(
        state, stage_name
    )
    reference_um = (
        _representative_wavelength_m(_require_wavelength_grid_um(state, stage_name))
        / _MICRON_TO_M
    )
    return tuple(
        (ratio, (reference_um / center_um) ** 2)
        for _label, center_um, ratio, _is_current in pooled_band_photon_ratios(
            magnitude=float(state.scene.star_jmag),
            current_wavelength_grid_um=grid_um,
            stage_name=stage_name,
            custom_bands=params.simultaneous_science_band_specs,
            band_magnitudes=state.scene.star_band_magnitudes,
            science_bands=params.simultaneous_science_bands,
            band_transmissions=params.simultaneous_science_band_transmissions,
        )
    )


def _infer_current_band(
    wavelength_grid_um: tuple[float, ...],
    stage_name: str,
) -> str:
    from nullsim.stages._science_bands import infer_band_from_wavelength_um

    if not wavelength_grid_um:
        raise ValueError(f"{stage_name}: wavelength grid is empty.")
    return infer_band_from_wavelength_um(
        wavelength_grid_um[len(wavelength_grid_um) // 2]
    )


def _shao_colavita_shot_variance_rad2(
    *,
    photons_per_channel_per_frame: float,
    dark_per_channel_per_frame: float,
    visibility: float,
) -> float:
    """Per-frame Shao-Colavita 1992 shot-noise phase variance in rad^2.

    Direct port of KILO ``shot_noise_phase_variance_per_frame``
    (kilo/fringe_tracking.py:67-95):

        sigma2_phi_per_channel = (N_s + N_d) / (V^2 * N_s^2)

    where ``N_s`` is the per-channel signal photons per frame and
    ``N_d`` the corresponding dark counts per frame. Cross-channel
    averaging (division by ``n_spectral_channels``) is applied by the
    caller. Returns ``inf`` when the photon budget collapses.
    """

    if photons_per_channel_per_frame <= 0.0 or visibility <= 0.0:
        return float("inf")
    n_signal = photons_per_channel_per_frame
    n_dark = dark_per_channel_per_frame
    denom = visibility * visibility * n_signal * n_signal
    if denom <= 0.0:
        return float("inf")
    return float((n_signal + n_dark) / denom)


def _piston_sensing_efficiency(
    *,
    n_bright: int,
    n_spectral_eff: float,
    total_modes: int,
) -> float:
    """Fraction of independent piston DOFs observable from bright-port fringes.

    Direct port of KILO ``piston_sensing_efficiency``
    (``kilo/fringe_tracking.py:257``). Each bright port × spectral
    channel provides one complex visibility measurement; with
    ``n_bright`` ports and ``n_spectral_eff`` effective channels the
    number of observable piston DOFs is
    ``min(2 × n_bright × n_spectral_eff, M − 1)`` (one global piston is
    unobservable).
    """
    if n_bright <= 0 or total_modes <= 1:
        return 0.0
    n_dof = total_modes - 1
    n_observable = min(2.0 * n_bright * n_spectral_eff, float(n_dof))
    return min(1.0, n_observable / n_dof)


def _piston_servo_residual_rad2(
    *,
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    wavelength_center_m: float,
    f_3db_hz: float,
    f_char_hz: float,
    sigma2_shot: float,
    stage_name: str,
) -> tuple[float, dict[str, float]]:
    """Full KILO ``piston_servo_residual`` decomposition (KILO_PARITY_PLAN §2.3).

        σ²_residual = η · σ²_temp · (f_char / f_s)^{5/3} · g_pred
                    + σ²_photon
                    + (1 − η) · σ²_temp
                    + σ²_irreducible

    where ``σ²_temp``, ``σ²_irreducible = σ²_fitting + σ²_wfs_noise`` are
    the piston-filtered AO components published by the upstream
    ``ao.pyramid_wfs`` stage. ``η`` is the bright-port × spectral-
    channel piston sensing efficiency.

    Returns ``(sigma2_residual, breakdown_dict)``. The breakdown is
    used by the FT-stage's results component for the debug-report
    waterfall.
    """

    ao_payload = state.wavefront.components.get("ao_residual")
    if not isinstance(ao_payload, dict):
        raise ValueError(
            f"{stage_name}: the piston servo residual requires an "
            "upstream ao.pyramid_wfs stage that publishes the piston "
            "breakdown on the 'ao_residual' wavefront component."
        )
    piston = ao_payload.get("piston_opd_nm")
    if not isinstance(piston, dict):
        raise ValueError(
            f"{stage_name}: 'ao_residual' component is missing the "
            "piston_opd_nm dict (expected keys: temporal, fitting, "
            "wfs_noise, total). Re-run with a current ao.pyramid_wfs."
        )

    sigma2_temporal = _opd_nm_to_phase_variance_rad2(
        _scalar_opd_nm(piston, "temporal", stage_name),
        wavelength_center_m,
    )
    sigma2_fitting = _opd_nm_to_phase_variance_rad2(
        _scalar_opd_nm(piston, "fitting", stage_name),
        wavelength_center_m,
    )
    sigma2_wfs_noise = _opd_nm_to_phase_variance_rad2(
        _scalar_opd_nm(piston, "wfs_noise", stage_name),
        wavelength_center_m,
    )
    sigma2_irreducible = sigma2_fitting + sigma2_wfs_noise

    n_bright_ports = _resolve_n_bright_ports(state, stage_name)
    n_modes = _resolve_n_modes(state, params, stage_name)
    eta = _piston_sensing_efficiency(
        n_bright=n_bright_ports,
        n_spectral_eff=float(params.n_spectral_eff),
        total_modes=n_modes,
    )

    f_piston_hz = float(f_char_hz)
    sigma2_temp_correctable = eta * sigma2_temporal
    sigma2_temp_uncorrectable = (1.0 - eta) * sigma2_temporal
    if f_3db_hz <= 0.0:
        sigma2_lag = sigma2_temp_correctable
    else:
        bandwidth_ratio = f_piston_hz / f_3db_hz
        sigma2_lag = (
            params.predictive_lag_reduction
            * sigma2_temp_correctable
            * bandwidth_ratio ** _FIVE_THIRDS
        )

    sigma2_residual_raw = (
        sigma2_lag + sigma2_shot + sigma2_temp_uncorrectable + sigma2_irreducible
    )
    # The raw sum IS the published residual. The KILO-heritage cap at the
    # open-loop total (``piston_servo_residual`` lines 451-454) hid the
    # sensor shot noise from both the published residual and the sample-rate
    # optimizer: above the cap the iid term went rate-independent, so the
    # bandwidth scan always pinned at sample_rate_max while still claiming
    # full common-mode rejection (2026-06-10 classical-ablation flux-scaling
    # bug; J=12 residual understated ~7x). A loop forced faster than its
    # photon budget honestly does worse than open loop; the numeric
    # sample-rate optimizer avoids that regime on its own. The
    # ``shot_exceeds_open_loop`` flag remains as a diagnostic.
    sigma2_uncorrected = sigma2_temporal + sigma2_irreducible
    shot_exceeds_open_loop = sigma2_residual_raw > sigma2_uncorrected
    sigma2_residual = sigma2_residual_raw

    breakdown = {
        "mode": "full_piston_servo_residual",
        "sigma2_lag_reduced_rad2": float(sigma2_lag),
        "sigma2_photon_rad2": float(sigma2_shot),
        "sigma2_uncorrectable_temporal_rad2": float(sigma2_temp_uncorrectable),
        "sigma2_irreducible_rad2": float(sigma2_irreducible),
        "sigma2_residual_rad2": float(sigma2_residual),
        "sigma2_uncorrected_rad2": float(sigma2_uncorrected),
        "sigma2_temporal_rad2": float(sigma2_temporal),
        "sigma2_fitting_rad2": float(sigma2_fitting),
        "sigma2_wfs_noise_rad2": float(sigma2_wfs_noise),
        "piston_sensing_efficiency": float(eta),
        "f_piston_hz": float(f_piston_hz),
        "n_bright_ports": int(n_bright_ports),
        "n_modes": int(n_modes),
        "shot_exceeds_open_loop": bool(shot_exceeds_open_loop),
    }
    return sigma2_residual, breakdown


def _photon_kalman_common_terms_rad2(
    *,
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    wavelength_center_m: float,
    wind_speed_m_s: float,
    stage_name: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Return the Phase B frame-free common-mode residual budget."""

    rad_per_m = 2.0 * math.pi / float(wavelength_center_m)
    atm_sigma2_m2 = 0.0
    atm_f_knee_hz = 0.0
    if params.inter_telescope_piston:
        primary_diameter_m = _primary_diameter_m(state, stage_name)
        atm_sigma2_m2 = _inter_telescope_piston_variance_m2(state, params, stage_name)
        atm_f_knee_hz = piston_psd_knee_hz(
            wind_speed_m_s=float(wind_speed_m_s),
            outer_scale_m=float(params.outer_scale_m),
            aperture_diameter_m=primary_diameter_m,
        )

    raw_broadband_rms_m = float(params.vibration_broadband_rms_nm) / _M_TO_NM
    if params.accelerometer_fusion and raw_broadband_rms_m > 0.0:
        broadband_rms_m = fusion_effective_broadband_rms_m(
            broadband_rms_m=raw_broadband_rms_m,
            coherent_fraction=float(params.fusion_coherent_fraction),
            suppression=float(params.fusion_broadband_suppression),
        )
    else:
        broadband_rms_m = raw_broadband_rms_m

    crlb_sample_rate_hz = 1.0 / float(params.loop_latency_s)
    sigma2_shot_frame_rad2, tracker_budget = _shot_frame_variance_and_budget_rad2(
        state,
        params,
        stage_name,
        sample_rate_hz=crlb_sample_rate_hz,
    )
    if not math.isfinite(sigma2_shot_frame_rad2):
        raise ValueError(
            f"{stage_name}: photon_kalman control requires a finite bright-port "
            "shot-noise CRLB; check photon_rates and tracker rate caps."
        )
    sigma_shot_frame_m = (
        math.sqrt(max(float(sigma2_shot_frame_rad2), 0.0))
        * float(wavelength_center_m)
        / (2.0 * math.pi)
    )
    crlb_m_sqrt_s = sigma_shot_frame_m * math.sqrt(1.0 / crlb_sample_rate_hz)
    fisher_model: _ChipFisherResult | None = None
    if params.fiber_crlb_model == "chip_fisher":
        fisher_model = _chip_fisher_result(
            state=state,
            params=params,
            tracker_budget=tracker_budget,
            stage_name=stage_name,
        )
        crlb_m_sqrt_s = float(fisher_model.common_crlb_m_sqrt_s)
    tracks_metrology = _tracks_metrology_residual(params)
    if tracks_metrology:
        n_apertures = int(state.geometry.n_apertures or 1)
        n_fisher_arms = len(fisher_model.arm_alone_common_crlbs_m_sqrt_s)
        if n_apertures != 2 or n_fisher_arms != tracker_budget.n_pol_arms:
            raise ValueError(
                f"{stage_name}: fiber_metrology_starlight_tracking is modeled for "
                "two telescopes with the detector's PBS arm count matching the "
                f"chip's; got {n_apertures} telescope(s), {n_fisher_arms} chip "
                f"arm(s), and {tracker_budget.n_pol_arms} detector arm(s)."
            )
    fiber_rms_nm, fiber_tau_s = _tracked_fiber_disturbance(params)
    n_fibers, fiber_intra_m2, fiber_diff_m2 = _fiber_drift_split_m2(
        state, fiber_rms_nm, stage_name
    )
    if params.fiber_metrology_residual_nm is not None:
        # Post-metrology science-wavelength residual: independent per fiber per
        # PBS arm, so the full per-arm covariance sigma^2 * I (including its
        # per-arm telescope-mean differential part) lives in arm_local_cov at
        # fiber_metrology_bandwidth_hz rather than the shared atmospheric loop.
        # When starlight tracks it, each arm's telescope-mean mode gets its own
        # filter (see _complete_metrology_fiber_modes), so the common loop is
        # the asserted path's in both cases.
        n_fibers = _fibers_per_telescope(state, stage_name)
        fiber_diff_for_pk_m2 = 0.0
    elif (
        params.fiber_covariance_model == "projected"
        and params.fiber_crlb_model == "chip_fisher"
        and tracker_budget.n_pol_arms >= 2
    ):
        # Independent post-PBS arms split their inter-telescope telescope-mean
        # fiber drift into a symmetric (shared) part of variance fiber_diff_m2 / n_arms
        # and (n_arms - 1) orthogonal arm-differential modes carried in the joint
        # arm-local Fisher / OU filter, preserving full 2*sigma_f^2/N per-arm
        # prior variance with zero cross-arm prior correlation.
        fiber_diff_for_pk_m2 = fiber_diff_m2 / float(tracker_budget.n_pol_arms)
    else:
        fiber_diff_for_pk_m2 = fiber_diff_m2
    open_loop_common_bw_hz: float | None = None
    if not math.isfinite(crlb_m_sqrt_s):
        # Unobservable common piston: zero Fisher information -> zero tracker
        # gain, so the residual equals the open-loop disturbance variance.
        open_pred_m2 = (
            float(atm_sigma2_m2)
            + float(broadband_rms_m) ** 2
            + float(fiber_diff_for_pk_m2)
        )
        open_lines_m2 = float(
            sum((float(rms_nm) / _M_TO_NM) ** 2 for rms_nm in params.vibration_line_rms_nm)
        )
        result = PhotonKalmanResidual(
            total_m2=open_pred_m2 + open_lines_m2,
            estimation_m2=0.0,
            prediction_m2=open_pred_m2,
            line_floor_m2=open_lines_m2,
            window_s=math.inf,
            f_3db_equiv_hz=0.0,
        )
        # Open-loop averaging bandwidth of the untracked common disturbance:
        # variance-weighted harmonic mean of active open-loop DC-PSD legs so
        # downstream sensitivity does not substitute the 100 Hz servo fallback.
        open_legs: list[tuple[float, float]] = []
        if float(atm_sigma2_m2) > 0.0 and float(atm_f_knee_hz) > 0.0:
            # Flat-to-knee / f^(-17/3) PSD has S(0) = 14/(17 f_knee) * sigma^2,
            # so f_eff = sigma^2 / S(0) = (17/14) * f_knee.
            open_legs.append(
                (float(atm_sigma2_m2), (17.0 / 14.0) * float(atm_f_knee_hz))
            )
        if float(broadband_rms_m) > 0.0 and VIBRATION_BROADBAND_CUTOFF_HZ > 0.0:
            # One-sided flat PSD on [0, f_max] has S(0) = sigma^2 / f_max,
            # so f_eff = sigma^2 / S(0) = f_max.
            open_legs.append(
                (float(broadband_rms_m) ** 2, float(VIBRATION_BROADBAND_CUTOFF_HZ))
            )
        if float(fiber_diff_for_pk_m2) > 0.0 and fiber_tau_s > 0.0:
            open_legs.append(
                (
                    float(fiber_diff_for_pk_m2),
                    1.0 / (4.0 * fiber_tau_s),
                )
            )
        dc_line_m2 = float(
            sum(
                (float(rms_nm) / _M_TO_NM) ** 2
                for freq_hz, rms_nm in zip(
                    params.vibration_line_frequencies_hz,
                    params.vibration_line_rms_nm,
                    strict=True,
                )
                if float(freq_hz) <= 0.0 and float(rms_nm) > 0.0
            )
        )
        pos_lines: list[tuple[float, float]] = [
            ((float(rms_nm) / _M_TO_NM) ** 2, float(freq_hz))
            for freq_hz, rms_nm in zip(
                params.vibration_line_frequencies_hz,
                params.vibration_line_rms_nm,
                strict=True,
            )
            if float(freq_hz) > 0.0 and float(rms_nm) > 0.0
        ]
        pos_lines_m2 = sum(v for v, _ in pos_lines)
        v_fast_open = sum(v for v, _ in open_legs) + pos_lines_m2
        if open_legs:
            # Positive-frequency narrowband lines contribute variance
            # pos_lines_m2 and zero DC spectral density: f_eff = sigma^2 / S(0).
            inv_f_open = sum(v / f for v, f in open_legs)
            open_loop_common_fast_bw_hz = (
                v_fast_open / inv_f_open if inv_f_open > 0.0 else 0.0
            )
        elif pos_lines:
            # Pure positive-frequency lines (no continuous DC PSD) average at
            # least as fast as their harmonic line frequency, never quasi-static 0 Hz.
            inv_f_lines = sum(v / f for v, f in pos_lines)
            open_loop_common_fast_bw_hz = (
                pos_lines_m2 / inv_f_lines if inv_f_lines > 0.0 else 0.0
            )
        else:
            open_loop_common_fast_bw_hz = 0.0
        if dc_line_m2 > 0.0:
            # A 0 Hz vibration line is a static DC offset (infinite S(0));
            # retain its OPD variance share separately so fast atmospheric /
            # broadband terms still average at open_loop_common_fast_bw_hz.
            open_loop_common_bw_hz = 0.0
            open_loop_common_static_frac = (
                dc_line_m2 / (dc_line_m2 + v_fast_open)
                if (dc_line_m2 + v_fast_open) > 0.0
                else 1.0
            )
        else:
            open_loop_common_bw_hz = open_loop_common_fast_bw_hz
            open_loop_common_static_frac = 0.0
    else:
        open_loop_common_fast_bw_hz = None
        open_loop_common_static_frac = 0.0
        result = photon_kalman_residual_budget(
            atm_sigma2_m2=atm_sigma2_m2,
            atm_f_knee_hz=atm_f_knee_hz,
            broadband_sigma2_m2=broadband_rms_m**2,
            broadband_max_hz=VIBRATION_BROADBAND_CUTOFF_HZ,
            tracked_line_count=len(params.vibration_line_frequencies_hz),
            line_tracking_floor_m=float(params.line_tracking_residual_floor_nm) / _M_TO_NM,
            crlb_m_sqrt_s=crlb_m_sqrt_s,
            latency_s=float(params.loop_latency_s),
            ou_sigma2_m2=fiber_diff_for_pk_m2,
            ou_correlation_time_s=fiber_tau_s,
        )
    estimation_rad2 = result.estimation_m2 * rad_per_m**2
    prediction_rad2 = result.prediction_m2 * rad_per_m**2
    line_floor_rad2 = result.line_floor_m2 * rad_per_m**2
    total_rad2 = result.total_m2 * rad_per_m**2

    common_terms = {
        "common_differential": float(total_rad2),
        # Label caveat: in photon_kalman mode the prediction residual
        # covers BOTH the von Karman atmospheric piston and the broadband
        # vibration disturbance (both live inside the structure function);
        # the "vibration" bucket carries only the narrowband line floor
        # (review 2026-06-10). Totals are unaffected.
        "inter_telescope": float(prediction_rad2),
        "vibration": float(line_floor_rad2),
    }
    breakdown = {
        "pk_prediction_includes_broadband_vibration": True,
        "photon_kalman_window_s": float(result.window_s),
        "photon_kalman_f_3db_equiv_hz": float(result.f_3db_equiv_hz),
        "effective_common_bandwidth_hz": (
            float(result.f_3db_equiv_hz)
            if result.f_3db_equiv_hz > 0.0
            else (
                float(open_loop_common_bw_hz)
                if open_loop_common_bw_hz is not None
                else 0.0
            )
        ),
        "effective_common_fast_bandwidth_hz": (
            float(result.f_3db_equiv_hz)
            if result.f_3db_equiv_hz > 0.0
            else (
                float(open_loop_common_fast_bw_hz)
                if open_loop_common_fast_bw_hz is not None
                else 0.0
            )
        ),
        "effective_common_opd_static_variance_fraction": (
            0.0
            if result.f_3db_equiv_hz > 0.0
            else float(open_loop_common_static_frac)
        ),
        "effective_common_static_variance_fraction": (
            0.0
            if result.f_3db_equiv_hz > 0.0
            else float(open_loop_common_static_frac ** 2)
        ),
        "photon_kalman_estimation_nm": float(math.sqrt(result.estimation_m2) * _M_TO_NM),
        "photon_kalman_prediction_nm": float(math.sqrt(result.prediction_m2) * _M_TO_NM),
        "photon_kalman_line_floor_nm": float(math.sqrt(result.line_floor_m2) * _M_TO_NM),
        "photon_kalman_total_common_nm": float(math.sqrt(result.total_m2) * _M_TO_NM),
        "sigma2_photon_kalman_estimation_rad2": float(estimation_rad2),
        "sigma2_photon_kalman_prediction_rad2": float(prediction_rad2),
        "sigma2_photon_kalman_line_floor_rad2": float(line_floor_rad2),
        "sigma2_photon_kalman_total_common_rad2": float(total_rad2),
        "sigma2_photon_rad2": float(estimation_rad2),
        "loop_latency_s": float(params.loop_latency_s),
        "crlb_m_sqrt_s": float(crlb_m_sqrt_s),
        # The star chip_fisher priced this CRLB with (fiber_crlb_source).
        "crlb_source": params.fiber_crlb_source,
        "crlb_sample_rate_hz": float(crlb_sample_rate_hz),
        "accelerometer_fusion": bool(params.accelerometer_fusion),
        "fusion_coherent_fraction": float(params.fusion_coherent_fraction),
        "fusion_broadband_suppression": float(params.fusion_broadband_suppression),
        "vibration_broadband_rms_effective_nm": float(broadband_rms_m * _M_TO_NM),
        "tracked_line_count": int(len(params.vibration_line_frequencies_hz)),
        "line_tracking_residual_floor_nm": float(
            params.line_tracking_residual_floor_nm
        ),
        "tracker_rate_per_port_hz": float(tracker_budget.rate_per_port_hz),
        "tracker_usable_rate_per_port_hz": float(
            tracker_budget.usable_rate_per_port_hz
        ),
        "tracker_rate_cap_hz": float(tracker_budget.rate_cap_hz),
        "tracker_rate_clipped": bool(tracker_budget.rate_clipped),
        # The rates and clipping flag above are the on-axis star's, whatever
        # fiber_crlb_source the chip Fisher CRLB used.
        "tracker_rate_source": "on_axis",
    }
    if params.fiber_metrology_residual_nm is not None and not tracks_metrology:
        metro_sigma_m = float(params.fiber_metrology_residual_nm) / _M_TO_NM
        n_ap = int(state.geometry.n_apertures or 1)
        n_phys = n_ap * n_fibers
        mode_var_m2 = metro_sigma_m**2
        # Every post-PBS fiber carries independent metrology residual sigma_m^2,
        # including its per-arm telescope-mean differential mode, averaged at
        # fiber_metrology_bandwidth_hz (never placed in the shared atmospheric draw).
        arm_local_cov = np.eye(n_phys, dtype=np.float64) * mode_var_m2
        marginal_var_m2 = mode_var_m2
        metro_bw_hz = (
            float(params.fiber_metrology_bandwidth_hz)
            if params.fiber_metrology_bandwidth_hz is not None
            else 1.0 / (4.0 * float(params.fiber_correlation_time_s))
        )
        n_arms = tracker_budget.n_pol_arms
        metro_eigenmodes = [
            {
                "variances_m2": np.full(n_phys, mode_var_m2, dtype=np.float64),
                "bandwidths_hz": np.full(n_phys, float(metro_bw_hz), dtype=np.float64),
                "basis": np.eye(n_phys, dtype=np.float64),
            }
            for _ in range(n_arms)
        ]
        breakdown.update(
            {
                "fiber_opd_rms_nm": float(params.fiber_opd_rms_nm),
                "fiber_metrology_residual_nm": float(params.fiber_metrology_residual_nm),
                "fiber_correlation_time_s": float(params.fiber_correlation_time_s),
                "fibers_per_telescope": int(n_fibers),
                "fiber_per_mode_residual_nm": math.sqrt(marginal_var_m2) * _M_TO_NM,
                "fiber_per_mode_f_3db_equiv_hz": float(metro_bw_hz),
                "fiber_per_mode_bandwidth_hz": float(metro_bw_hz),
                "fiber_covariance_model": "metrology_iid",
                "fiber_crlb_model": params.fiber_crlb_model,
                "arm_local_fiber_covariance_m2": arm_local_cov,
                "arm_local_fiber_covariance_m2_per_arm": np.stack(
                    [arm_local_cov] * n_arms, axis=0
                ),
                "arm_local_fiber_eigenmodes_per_arm": metro_eigenmodes,
                "sigma2_fiber_per_mode_rad2": float(marginal_var_m2 * rad_per_m**2),
            }
        )
        if params.fiber_metrology_starlight_tracking:
            # A zero residual leaves nothing to track; keep the provenance.
            breakdown["fiber_metrology_starlight_tracking"] = True
    elif fiber_rms_nm > 0.0:
        tau_f_s = fiber_tau_s
        # Atmospheric and AO piston are common to both polarization arms and
        # pool their counts; each arm's fiber drift is seen only by that
        # arm's own bright ports, so its tracker gets one arm's photons.
        n_arms = tracker_budget.n_pol_arms
        fiber_solver = (
            fiber_drift_kalman_bucy_residual
            if params.fiber_estimator_model == "kalman_bucy"
            else fiber_drift_tracking_residual
        )
        n_ap = int(state.geometry.n_apertures or 1)
        n_phys = n_ap * n_fibers
        tel_ids = np.repeat(np.arange(n_ap, dtype=np.intp), n_fibers)
        arm_local_cov_per_arm: tuple[np.ndarray, ...] | None = None
        arm_local_cov_joint: np.ndarray | None = None
        arm_eigenmodes_joint: dict[str, np.ndarray] | None = None
        common_local_cross_cov_joint: np.ndarray | None = None

        if (
            fisher_model is not None
            and params.fiber_covariance_model == "projected"
            and (
                tracks_metrology
                or n_fibers > 1
                or (
                    fisher_model.joint_intra_eigen_crlbs_m_sqrt_s is not None
                    and fisher_model.joint_intra_eigen_crlbs_m_sqrt_s.size > 0
                )
            )
        ):
            # Solve the OU filter along the exact joint multi-arm arm-local
            # Fisher eigenmodes (both intra-telescope and arm-differential
            # inter-telescope fiber modes, retaining cross-arm estimation
            # covariance) and compute the exact common-to-local estimation
            # cross-covariance from the inverse Fisher cross block.
            sigma2_full_m2 = (fiber_rms_nm / _M_TO_NM) ** 2
            is_kb = params.fiber_estimator_model == "kalman_bucy"
            a_ou = 1.0 / tau_f_s

            def _solve_ou_eigenmodes(
                eig_crlbs: np.ndarray,
            ) -> tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                list[float],
                list[float],
                list[float],
            ]:
                p_v = np.empty(eig_crlbs.size, dtype=np.float64)
                bw_v = np.empty(eig_crlbs.size, dtype=np.float64)
                p0_v = np.empty(eig_crlbs.size, dtype=np.float64)
                a_v = np.full(eig_crlbs.size, a_ou, dtype=np.float64)
                a_cl_v = np.empty(eig_crlbs.size, dtype=np.float64)
                lat_v = np.full(
                    eig_crlbs.size,
                    float(params.loop_latency_s) if is_kb else 0.0,
                    dtype=np.float64,
                )
                win_v = np.empty(eig_crlbs.size, dtype=np.float64)
                tots: list[float] = []
                ests: list[float] = []
                preds: list[float] = []
                for k_i, c_k in enumerate(eig_crlbs):
                    if not math.isfinite(c_k):
                        res_k = PhotonKalmanResidual(
                            total_m2=sigma2_full_m2,
                            estimation_m2=0.0,
                            prediction_m2=sigma2_full_m2,
                            line_floor_m2=0.0,
                            window_s=math.inf,
                            f_3db_equiv_hz=0.0,
                        )
                        p0_v[k_i] = sigma2_full_m2
                        a_cl_v[k_i] = a_ou
                    else:
                        res_k = fiber_solver(
                            sigma2_m2=sigma2_full_m2,
                            correlation_time_s=tau_f_s,
                            crlb_m_sqrt_s=float(c_k),
                            latency_s=float(params.loop_latency_s),
                        )
                        if is_kb:
                            if float(c_k) == 0.0:
                                p0_v[k_i] = 0.0
                                a_cl_v[k_i] = math.inf
                            else:
                                snr_p = (2.0 * sigma2_full_m2) / (a_ou * float(c_k) * float(c_k))
                                p0_v[k_i] = (2.0 * sigma2_full_m2) / (1.0 + math.sqrt(1.0 + snr_p))
                                a_cl_v[k_i] = math.sqrt(
                                    a_ou * a_ou + (2.0 * a_ou * sigma2_full_m2) / (float(c_k) * float(c_k))
                                )
                        else:
                            p0_v[k_i] = res_k.total_m2
                            f_tmp = (
                                res_k.f_3db_equiv_hz
                                if res_k.f_3db_equiv_hz > 0.0
                                else 1.0 / (4.0 * tau_f_s)
                            )
                            a_cl_v[k_i] = 4.0 * f_tmp
                    p_v[k_i] = res_k.total_m2
                    win_v[k_i] = float(res_k.window_s)
                    tots.append(res_k.total_m2)
                    ests.append(res_k.estimation_m2)
                    preds.append(res_k.prediction_m2)
                    bw_v[k_i] = (
                        res_k.f_3db_equiv_hz
                        if res_k.f_3db_equiv_hz > 0.0
                        else 1.0 / (4.0 * tau_f_s)
                    )
                return p_v, bw_v, p0_v, a_v, a_cl_v, lat_v, win_v, tots, ests, preds

            arm_covs: list[np.ndarray] = []
            arm_eigenmodes_out: list[dict[str, np.ndarray]] = []
            joint_crlbs = fisher_model.joint_intra_eigen_crlbs_m_sqrt_s
            joint_bases = fisher_model.joint_intra_eigen_bases
            n_fisher_modes = 0 if joint_crlbs is None else int(joint_crlbs.size)
            if tracks_metrology:
                joint_crlbs, joint_bases = _complete_metrology_fiber_modes(
                    joint_crlbs,
                    joint_bases,
                    n_arms=n_arms,
                    n_fibers=n_fibers,
                    arm_alone_crlbs_m_sqrt_s=fisher_model.arm_alone_common_crlbs_m_sqrt_s,
                )
            if joint_crlbs is not None and joint_bases is not None:
                (
                    p_j,
                    bw_j,
                    p0_j,
                    a_j,
                    a_cl_j,
                    lat_j,
                    win_j,
                    mode_totals,
                    mode_ests,
                    mode_preds,
                ) = _solve_ou_eigenmodes(joint_crlbs)
                b_joint = np.asarray(joint_bases, dtype=np.float64)
                b_flat = b_joint.reshape(n_arms * n_phys, -1)
                cov_j = (b_flat * p_j[np.newaxis, :]) @ b_flat.T
                arm_local_cov_joint = 0.5 * (cov_j + cov_j.T)
                for arm_i in range(n_arms):
                    sl_p = slice(arm_i * n_phys, (arm_i + 1) * n_phys)
                    c_blk = arm_local_cov_joint[sl_p, sl_p]
                    c_blk = 0.5 * (c_blk + c_blk.T)
                    arm_covs.append(c_blk)
                    # Build per-arm eigenmodes directly from c_blk so reconstructing
                    # sum_k p_k v_k v_k^T matches arm_local_fiber_covariance_m2_per_arm
                    # identically, with exact S(0)-projected harmonic bandwidths.
                    lam_a, vec_a = np.linalg.eigh(c_blk)
                    lam_max = float(np.max(lam_a)) if lam_a.size else 0.0
                    keep_a = lam_a > 1.0e-15 * max(lam_max, 1.0e-30)
                    p_a = np.maximum(lam_a[keep_a], 0.0)
                    v_a = vec_a[:, keep_a]
                    if p_a.size > 0:
                        proj_mj = v_a.T @ b_joint[arm_i]
                        w_mj = (proj_mj * proj_mj) * p_j[np.newaxis, :]
                        inv_bw_a = np.sum(w_mj / bw_j[np.newaxis, :], axis=1)
                        bw_a = np.where(
                            inv_bw_a > 0.0, p_a / inv_bw_a, 1.0 / (4.0 * tau_f_s)
                        )
                    else:
                        bw_a = np.zeros(0, dtype=np.float64)
                    arm_eigenmodes_out.append({
                        "variances_m2": p_a.copy(),
                        "bandwidths_hz": bw_a.copy(),
                        "basis": v_a.copy(),
                    })
                inv_bw_weighted = float(np.sum(p_j / bw_j))
                total_var_sum = float(np.sum(p_j))
                arm_eigenmodes_joint = {
                    "variances_m2": p_j.copy(),
                    "bandwidths_hz": bw_j.copy(),
                    "basis": b_joint.copy(),
                }
                if is_kb:
                    arm_eigenmodes_joint.update({
                        "sigma2_m2": np.full(p_j.size, sigma2_full_m2, dtype=np.float64),
                        "p0_m2": p0_j.copy(),
                        "a_s_inv": a_j.copy(),
                        "a_cl_s_inv": a_cl_j.copy(),
                        "latency_s": lat_j.copy(),
                    })
                # Exact L2-Gram cross-covariance between shared common-piston
                # estimation error and arm-local fiber estimation errors.
                if (
                    fisher_model.common_local_crlb_cross_m2_s is not None
                    and n_ap >= 2
                    and math.isfinite(result.window_s)
                    and result.window_s > 0.0
                ):
                    r_cross = np.asarray(
                        fisher_model.common_local_crlb_cross_m2_s, dtype=np.float64
                    )
                    t_c = float(result.window_s)
                    # Modes appended for metrology tracking carry no cross term.
                    cov_delta_ek = np.zeros(b_flat.shape[1], dtype=np.float64)
                    for k_i, (r_ck, c_k) in enumerate(
                        zip(r_cross, joint_crlbs[:n_fisher_modes], strict=True)
                    ):
                        if not (math.isfinite(c_k) and c_k > 0.0 and math.isfinite(r_ck)):
                            continue
                        if is_kb:
                            a_cl_k = float(a_cl_j[k_i])
                            g_k = max(a_cl_k - a_ou, 0.0)
                            if math.isfinite(a_cl_k) and a_cl_k > 0.0 and g_k > 0.0:
                                x_ct = a_cl_k * t_c
                                lat_atten = (
                                    math.exp(-a_ou * float(lat_j[k_i]))
                                    if float(lat_j[k_i]) > 0.0
                                    else 1.0
                                )
                                overlap_k = lat_atten * g_k * (
                                    -math.expm1(-x_ct) / x_ct
                                    if x_ct > 1.0e-12
                                    else 1.0
                                )
                            else:
                                overlap_k = 0.0
                        else:
                            t_k = float(win_j[k_i])
                            overlap_k = (
                                1.0 / max(t_c, t_k)
                                if (math.isfinite(t_k) and t_k > 0.0)
                                else 0.0
                            )
                        cov_delta_ek[k_i] = float(r_ck) * overlap_k
                    if np.any(cov_delta_ek != 0.0):
                        signs_phys = np.where(tel_ids < (n_ap / 2.0), 1.0, -1.0)
                        u_common_phys = np.tile(0.5 * signs_phys, n_arms)
                        v_local_cross = b_flat @ cov_delta_ek
                        cross_mat = (
                            np.outer(u_common_phys, v_local_cross)
                            + np.outer(v_local_cross, u_common_phys)
                        )
                        common_local_cross_cov_joint = 0.5 * (cross_mat + cross_mat.T)
            else:
                mode_totals = []
                mode_ests = []
                mode_preds = []
                inv_bw_weighted = 0.0
                total_var_sum = 0.0
                for eig_crlbs, eig_basis in zip(
                    fisher_model.arm_intra_eigen_crlbs_m_sqrt_s,
                    fisher_model.arm_intra_eigen_bases,
                    strict=True,
                ):
                    p_vec, bw_vec, p0_vec, a_vec, a_cl_vec, lat_vec, _, tots, ests, preds = (
                        _solve_ou_eigenmodes(eig_crlbs)
                    )
                    mode_totals.extend(tots)
                    mode_ests.extend(ests)
                    mode_preds.extend(preds)
                    inv_bw_weighted += float(np.sum(p_vec / bw_vec))
                    total_var_sum += float(np.sum(p_vec))
                    cov_a = (eig_basis * p_vec[np.newaxis, :]) @ eig_basis.T
                    arm_covs.append(0.5 * (cov_a + cov_a.T))
                    entry_dict = {
                        "variances_m2": p_vec.copy(),
                        "bandwidths_hz": bw_vec.copy(),
                        "basis": np.asarray(eig_basis, dtype=np.float64).copy(),
                    }
                    if is_kb:
                        entry_dict.update({
                            "sigma2_m2": np.full(eig_crlbs.size, sigma2_full_m2, dtype=np.float64),
                            "p0_m2": p0_vec.copy(),
                            "a_s_inv": a_vec.copy(),
                            "a_cl_s_inv": a_cl_vec.copy(),
                            "latency_s": lat_vec.copy(),
                        })
                    arm_eigenmodes_out.append(entry_dict)
            arm_local_cov_per_arm = tuple(arm_covs)
            arm_local_cov = np.mean(arm_covs, axis=0)
            # Marginal per-fiber variance carried in arm_local_cov is trace / n_phys.
            marginal_total_m2 = float(np.trace(arm_local_cov)) / float(n_phys)
            sum_tots = float(np.sum(mode_totals))
            scale_est = float(np.sum(mode_ests)) / sum_tots if sum_tots > 0.0 else 0.0
            scale_pred = float(np.sum(mode_preds)) / sum_tots if sum_tots > 0.0 else 0.0
            marginal_est_m2 = marginal_total_m2 * scale_est
            marginal_pred_m2 = marginal_total_m2 * scale_pred
            fiber_bandwidth_hz = (
                total_var_sum / inv_bw_weighted
                if inv_bw_weighted > 0.0
                else 1.0 / (4.0 * tau_f_s)
            )
            fiber_f3db_hz = fiber_bandwidth_hz
            fiber_crlb_m_sqrt_s = fisher_model.intra_rms_crlb_m_sqrt_s
        else:
            if fisher_model is not None:
                fiber_crlb_mode_m_sqrt_s = fisher_model.intra_rms_crlb_m_sqrt_s
                fiber_crlb_m_sqrt_s = (
                    fiber_crlb_mode_m_sqrt_s
                    if params.fiber_covariance_model == "projected"
                    else fiber_crlb_mode_m_sqrt_s * math.sqrt(max(1.0 - 1.0 / n_fibers, 1.0e-12))
                )
            else:
                sigma2_arm_frame_rad2 = _shao_colavita_shot_variance_rad2(
                    photons_per_channel_per_frame=(
                        tracker_budget.photons_per_channel_per_frame / n_arms
                    ),
                    dark_per_channel_per_frame=params.dark_rate_hz_per_channel
                    / crlb_sample_rate_hz,
                    visibility=params.fringe_visibility,
                ) / float(params.n_spectral_channels)
                fiber_crlb_m_sqrt_s = (
                    math.sqrt(sigma2_arm_frame_rad2 / crlb_sample_rate_hz)
                    * float(wavelength_center_m)
                    / (2.0 * math.pi)
                )
                fiber_crlb_mode_m_sqrt_s = fiber_crlb_m_sqrt_s

            if params.fiber_covariance_model == "projected" and n_fibers > 1:
                sigma2_full_m2 = (fiber_rms_nm / _M_TO_NM) ** 2
                if not math.isfinite(fiber_crlb_mode_m_sqrt_s):
                    per_mode = PhotonKalmanResidual(
                        total_m2=sigma2_full_m2,
                        estimation_m2=0.0,
                        prediction_m2=sigma2_full_m2,
                        line_floor_m2=0.0,
                        window_s=math.inf,
                        f_3db_equiv_hz=0.0,
                    )
                else:
                    per_mode = fiber_solver(
                        sigma2_m2=sigma2_full_m2,
                        correlation_time_s=tau_f_s,
                        crlb_m_sqrt_s=fiber_crlb_mode_m_sqrt_s,
                        latency_s=float(params.loop_latency_s),
                    )
                arm_local_cov = projected_within_telescope_covariance_m2(
                    mode_variance_m2=per_mode.total_m2,
                    telescope_indices=tel_ids,
                )
                marginal_factor = 1.0 - 1.0 / n_fibers
                marginal_total_m2 = per_mode.total_m2 * marginal_factor
                marginal_est_m2 = per_mode.estimation_m2 * marginal_factor
                marginal_pred_m2 = per_mode.prediction_m2 * marginal_factor
            else:
                if not math.isfinite(fiber_crlb_m_sqrt_s):
                    per_mode = PhotonKalmanResidual(
                        total_m2=fiber_intra_m2,
                        estimation_m2=0.0,
                        prediction_m2=fiber_intra_m2,
                        line_floor_m2=0.0,
                        window_s=math.inf,
                        f_3db_equiv_hz=0.0,
                    )
                else:
                    per_mode = fiber_solver(
                        sigma2_m2=fiber_intra_m2,
                        correlation_time_s=tau_f_s,
                        crlb_m_sqrt_s=fiber_crlb_m_sqrt_s,
                        latency_s=float(params.loop_latency_s),
                    )
                arm_local_cov = np.eye(n_phys, dtype=np.float64) * per_mode.total_m2
                marginal_total_m2 = per_mode.total_m2
                marginal_est_m2 = per_mode.estimation_m2
                marginal_pred_m2 = per_mode.prediction_m2

            fiber_f3db_hz = float(per_mode.f_3db_equiv_hz)
            fiber_bandwidth_hz = (
                fiber_f3db_hz if fiber_f3db_hz > 0.0 else 1.0 / (4.0 * tau_f_s)
            )
        # The fiber share of the joint inter-telescope prediction residual.
        if not math.isfinite(result.window_s):
            common_prediction_m2 = fiber_diff_for_pk_m2
        else:
            common_prediction_m2 = (
                ornstein_uhlenbeck_structure_function_m2(
                    tau_s=result.window_s + float(params.loop_latency_s),
                    sigma2_m2=fiber_diff_for_pk_m2,
                    correlation_time_s=tau_f_s,
                )
                / 2.0
            )
        breakdown.update(
            {
                "fiber_opd_rms_nm": float(params.fiber_opd_rms_nm),
                "fiber_correlation_time_s": tau_f_s,
                "fibers_per_telescope": int(n_fibers),
                "fiber_estimator_model": params.fiber_estimator_model,
                "fiber_covariance_model": params.fiber_covariance_model,
                "fiber_crlb_model": params.fiber_crlb_model,
                "fiber_intra_telescope_rms_nm": math.sqrt(fiber_intra_m2) * _M_TO_NM,
                "fiber_inter_telescope_differential_rms_nm": (
                    math.sqrt(fiber_diff_m2) * _M_TO_NM
                ),
                "fiber_per_mode_residual_nm": math.sqrt(marginal_total_m2) * _M_TO_NM,
                "fiber_per_mode_estimation_nm": (
                    math.sqrt(marginal_est_m2) * _M_TO_NM
                ),
                "fiber_per_mode_prediction_nm": (
                    math.sqrt(marginal_pred_m2) * _M_TO_NM
                ),
                "fiber_per_mode_f_3db_equiv_hz": float(fiber_f3db_hz),
                "fiber_per_mode_bandwidth_hz": float(fiber_bandwidth_hz),
                "fiber_crlb_m_sqrt_s": float(fiber_crlb_m_sqrt_s),
                "fiber_crlb_source": params.fiber_crlb_source,
                "fiber_photon_budget": (
                    f"per_pol_arm (1 of {n_arms} pooled arms)"
                    if n_arms > 1
                    else "all_bright_ports"
                ),
                "fiber_common_prediction_nm": math.sqrt(common_prediction_m2) * _M_TO_NM,
                "arm_local_fiber_covariance_m2": arm_local_cov,
                "sigma2_fiber_per_mode_rad2": float(marginal_total_m2 * rad_per_m**2),
            }
        )
        if tracks_metrology:
            breakdown.update(
                {
                    "fiber_covariance_model": (
                        f"metrology_tracked_{params.fiber_covariance_model}"
                    ),
                    "fiber_metrology_residual_nm": float(
                        params.fiber_metrology_residual_nm
                    ),
                    "fiber_metrology_bandwidth_hz": (
                        float(params.fiber_metrology_bandwidth_hz)
                        if params.fiber_metrology_bandwidth_hz is not None
                        else 1.0 / (4.0 * tau_f_s)
                    ),
                    "fiber_metrology_starlight_tracking": True,
                    "fiber_metrology_assumptions": (
                        "Metrology removes the raw fiber_opd_rms_nm drift. Its "
                        "residual is an independent Ornstein-Uhlenbeck process "
                        "per fiber per PBS arm (RMS fiber_metrology_residual_nm, "
                        "tau = 1/(4 fiber_metrology_bandwidth_hz)), is real path "
                        "error at the science wavelength and so visible to "
                        "starlight. Per arm, the intra-telescope modes (joint "
                        "chip Fisher CRLBs) and the telescope-mean differential "
                        "(that arm's own CRLB) are each filtered beside the "
                        "common loop, which is the asserted path's; the global "
                        "piston stays at its prior. Each mode's post-tracker "
                        "variance is at most the asserted one."
                    ),
                }
            )
        if arm_local_cov_per_arm is not None:
            breakdown["arm_local_fiber_covariance_m2_per_arm"] = arm_local_cov_per_arm
            if "arm_eigenmodes_out" in locals() and arm_eigenmodes_out:
                breakdown["arm_local_fiber_eigenmodes_per_arm"] = tuple(arm_eigenmodes_out)
        if arm_local_cov_joint is not None:
            breakdown["arm_local_fiber_covariance_m2_joint"] = arm_local_cov_joint
        if arm_eigenmodes_joint is not None:
            breakdown["arm_local_fiber_eigenmodes_joint"] = arm_eigenmodes_joint
        if common_local_cross_cov_joint is not None:
            breakdown["common_local_fiber_cross_covariance_m2_joint"] = (
                common_local_cross_cov_joint
            )
    return common_terms, breakdown


def _tracks_metrology_residual(params: ClosedLoopFringeTracker.Params) -> bool:
    """True when the starlight fiber tracker follows a nonzero metrology residual."""

    return bool(
        params.fiber_metrology_starlight_tracking
        and params.fiber_metrology_residual_nm is not None
        and params.fiber_metrology_residual_nm > 0.0
    )


def _tracked_fiber_disturbance(
    params: ClosedLoopFringeTracker.Params,
) -> tuple[float, float]:
    """``(rms_nm, correlation_time_s)`` of the fiber OU drift the tracker follows.

    The raw ``fiber_opd_rms_nm`` drift by default. With
    ``fiber_metrology_starlight_tracking``, metrology has removed that drift
    and the tracker follows the metrology residual instead: RMS
    ``fiber_metrology_residual_nm``, correlation time
    ``tau_m = 1 / (4 fiber_metrology_bandwidth_hz)``. That inverts the
    open-loop OU averaging bandwidth ``1 / (4 tau)`` used throughout this
    stage, so a residual the tracker cannot follow keeps exactly the asserted
    bandwidth. Without a bandwidth, ``fiber_correlation_time_s`` is used, which
    matches the asserted path's default of ``1 / (4 fiber_correlation_time_s)``.
    """

    if _tracks_metrology_residual(params):
        bandwidth_hz = params.fiber_metrology_bandwidth_hz
        tau_s = (
            1.0 / (4.0 * float(bandwidth_hz))
            if bandwidth_hz is not None
            else float(params.fiber_correlation_time_s)
        )
        return float(params.fiber_metrology_residual_nm), tau_s
    return float(params.fiber_opd_rms_nm), float(params.fiber_correlation_time_s)


def _complete_metrology_fiber_modes(
    crlbs_m_sqrt_s: np.ndarray | None,
    bases: np.ndarray | None,
    *,
    n_arms: int,
    n_fibers: int,
    arm_alone_crlbs_m_sqrt_s: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Complete the joint intra-telescope fiber modes to every fiber direction.

    For a tracked metrology residual (two telescopes, ``N`` fibers each) each
    arm adds two unit modes to the intra-telescope Fisher modes:

    - the telescope-mean differential ``u = (+1, ..., -1, ...) / sqrt(2N)``.
      It is followed by its own filter on that arm's photons, whose CRLB is
      the arm's own CRLB for ``delta = mean_0 - mean_1`` scaled by
      ``sqrt(2N) / 2`` (``delta = (2 / sqrt(2N)) y``). Its estimation noise is
      the common-piston noise of that arm. Booking it beside the common loop
      rather than inside it keeps the common loop identical to the asserted
      path and adds the two filters' errors, an upper bound on the joint
      filter's error for the sum (the Wiener error is subadditive in the
      signal spectrum).
    - the arm's global piston, invisible to every port, left at its prior
      (CRLB ``inf``).

    With every CRLB infinite the completed covariance is ``sigma_m^2 I``, the
    asserted one.
    """

    n_phys = 2 * n_fibers
    crlbs = (
        np.zeros(0)
        if crlbs_m_sqrt_s is None
        else np.asarray(crlbs_m_sqrt_s, dtype=np.float64)
    )
    basis = (
        np.zeros((n_arms, n_phys, 0))
        if bases is None
        else np.asarray(bases, dtype=np.float64)
    )
    u_diff = np.repeat([1.0, -1.0], n_fibers) / math.sqrt(n_phys)
    u_mean = np.full(n_phys, 1.0 / math.sqrt(n_phys))
    extra = np.zeros((n_arms, n_phys, 2 * n_arms))
    extra_crlbs = np.empty(2 * n_arms)
    for arm_i, c_delta in enumerate(arm_alone_crlbs_m_sqrt_s):
        extra[arm_i, :, 2 * arm_i] = u_diff
        extra[arm_i, :, 2 * arm_i + 1] = u_mean
        extra_crlbs[2 * arm_i] = float(c_delta) * math.sqrt(n_phys) / 2.0
        extra_crlbs[2 * arm_i + 1] = math.inf
    return (
        np.concatenate([crlbs, extra_crlbs]),
        np.concatenate([basis, extra], axis=2),
    )


def _fiber_drift_split_m2(
    state: SimulationState,
    fiber_rms_nm: float,
    stage_name: str,
) -> tuple[int, float, float]:
    """Split independent per-fiber OU drift into per-mode and differential parts.

    With ``N`` fibers per telescope (one per subaperture), fiber ``i`` on
    telescope ``k`` is ``(x_i - m_k) + m_k``: the intra-telescope part has
    variance ``sigma_f^2 (1 - 1/N)`` and the difference of two telescope means
    ``2 sigma_f^2 / N``. A single telescope's mean is global piston. Returns
    ``(N, intra_m2, differential_m2)``; ``(0, 0, 0)`` when drift is off.
    """

    if fiber_rms_nm == 0.0:
        return 0, 0.0, 0.0
    n_fibers = _fibers_per_telescope(state, stage_name)
    sigma2_m2 = (float(fiber_rms_nm) / _M_TO_NM) ** 2
    intra_m2 = sigma2_m2 * (1.0 - 1.0 / n_fibers)
    n_ap = int(state.geometry.n_apertures or 1)
    if n_ap >= 2:
        midpoint = n_ap / 2.0
        n_pos = sum(1 for ap in range(n_ap) if ap < midpoint)
        n_neg = n_ap - n_pos
        differential_m2 = (1.0 / n_pos + 1.0 / n_neg) * sigma2_m2 / n_fibers
    else:
        differential_m2 = 0.0
    return n_fibers, intra_m2, differential_m2


def _fibers_per_telescope(state: SimulationState, stage_name: str) -> int:
    """Physical fibers (single-mode inputs) per telescope.

    From the AO ``n_subapertures_per_aperture``, else the mode splitter's
    pre-split ``n_input_modes``, else the per-mode pupil positions. Raises when
    none is published: guessing would move the drift between the per-mode and
    the inter-telescope terms.
    """

    n_apertures = int(state.geometry.n_apertures or 1)
    ao_payload = state.wavefront.components.get("ao_residual")
    if isinstance(ao_payload, dict) and ao_payload.get("n_subapertures_per_aperture"):
        return int(ao_payload["n_subapertures_per_aperture"])
    from nullsim.stages._mode_splitter import unwind_splitter_chain

    n_chip_modes: int | None = None
    if state.field.amplitudes is not None:
        n_chip_modes = int(np.asarray(state.field.amplitudes).shape[0])
    elif state.geometry.aperture_positions_pupil_m is not None:
        n_chip_modes = len(state.geometry.aperture_positions_pupil_m)
    else:
        n_chip_modes = next(
            (
                int(payload["n_output_modes"])
                for payload in reversed(tuple(state.geometry.components.values()))
                if isinstance(payload, dict) and payload.get("n_output_modes")
            ),
            None,
        )
    n_physical: int | None = None
    if n_chip_modes is not None:
        unwound = unwind_splitter_chain(state, n_chip_modes)
        if unwound is not None:
            n_physical = int(unwound[1])
    if n_physical is None:
        # Rectangular chips (e.g. quadrature reference mesh) widen the field
        # beyond the last splitter's output count; start unwinding from the
        # newest splitter's own n_output_modes when present.
        last_splitter_out = next(
            (
                int(payload["n_output_modes"])
                for payload in reversed(tuple(state.geometry.components.values()))
                if isinstance(payload, dict)
                and payload.get("n_output_modes")
                and payload.get("n_input_modes")
                and payload.get("copies")
            ),
            None,
        )
        if last_splitter_out is not None:
            unwound = unwind_splitter_chain(state, last_splitter_out)
            if unwound is not None:
                n_physical = int(unwound[1])
    if n_physical is None:
        n_physical = next(
            (
                int(payload["n_input_modes"])
                for payload in reversed(tuple(state.geometry.components.values()))
                if isinstance(payload, dict) and payload.get("n_input_modes")
            ),
            None,
        )
    if n_physical is None and state.geometry.aperture_positions_pupil_m is not None:
        n_physical = len(state.geometry.aperture_positions_pupil_m)
    if n_physical is None or n_physical % n_apertures != 0:
        raise ValueError(
            f"{stage_name}: fiber_opd_rms_nm > 0 needs the fiber count per "
            "telescope; set ao.pyramid_wfs n_subapertures_per_aperture (or run "
            "a mode splitter / pupil-mode stage that publishes the physical "
            f"modes). Got {n_physical!r} physical modes for {n_apertures} "
            "telescope(s)."
        )
    return n_physical // n_apertures


def _common_disturbance_terms_rad2(
    *,
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    wavelength_center_m: float,
    f_3db_hz: float,
    wind_speed_m_s: float,
    stage_name: str,
) -> dict[str, float]:
    rad_per_m = 2.0 * math.pi / float(wavelength_center_m)
    sigma2_inter_rad2 = 0.0
    if params.inter_telescope_piston:
        primary_diameter_m = _primary_diameter_m(state, stage_name)
        sigma2_it_m2 = _inter_telescope_piston_variance_m2(state, params, stage_name)
        f_knee_hz = piston_psd_knee_hz(
            wind_speed_m_s=float(wind_speed_m_s),
            outer_scale_m=float(params.outer_scale_m),
            aperture_diameter_m=primary_diameter_m,
        )
        sigma2_inter_m2 = servo_residual_variance_flat_knee(
            sigma2=sigma2_it_m2,
            f_knee_hz=f_knee_hz,
            f_3db_hz=float(f_3db_hz),
            predictive_gain_variance=1.0 / float(params.predictive_lag_reduction),
        )
        sigma2_inter_rad2 = sigma2_inter_m2 * rad_per_m**2

    sigma2_vibration_rad2 = 0.0
    if params.vibration_line_frequencies_hz or params.vibration_broadband_rms_nm > 0.0:
        broadband_rms_nm = float(params.vibration_broadband_rms_nm)
        if params.accelerometer_fusion and broadband_rms_nm > 0.0:
            broadband_rms_m = fusion_effective_broadband_rms_m(
                broadband_rms_m=broadband_rms_nm / _M_TO_NM,
                coherent_fraction=float(params.fusion_coherent_fraction),
                suppression=float(params.fusion_broadband_suppression),
            )
            broadband_rms_nm = broadband_rms_m * _M_TO_NM
        sigma_vibration_nm = vibration_residual_rms_nm(
            line_frequencies_hz=params.vibration_line_frequencies_hz,
            line_rms_nm=params.vibration_line_rms_nm,
            broadband_rms_nm=broadband_rms_nm,
            broadband_max_hz=VIBRATION_BROADBAND_CUTOFF_HZ,
            f_3db_hz=float(f_3db_hz),
        )
        sigma2_vibration_rad2 = (sigma_vibration_nm / _M_TO_NM * rad_per_m) ** 2

    return {
        "common_differential": float(sigma2_inter_rad2 + sigma2_vibration_rad2),
        "inter_telescope": float(sigma2_inter_rad2),
        "vibration": float(sigma2_vibration_rad2),
    }


def _resolve_r0_500nm_m(state: SimulationState, stage_name: str) -> float:
    """Return r0 at 500 nm along the line of sight, ``r0_zenith X^(-3/5)``.

    The AO and atmosphere payloads store the zenith r0 beside the airmass
    they applied; the bare ``wavefront.r0_at_500nm_m`` fallback is zenith.
    """

    for name in ("ao_residual", "atmosphere"):
        payload = state.wavefront.components.get(name)
        if not isinstance(payload, dict) or payload.get("r0_500nm_m") is None:
            continue
        r0_500nm_m = float(payload["r0_500nm_m"])
        if math.isfinite(r0_500nm_m) and r0_500nm_m > 0.0:
            return r0_500nm_m * float(payload.get("airmass") or 1.0) ** -0.6
    if state.wavefront.r0_at_500nm_m is not None:
        r0_500nm_m = float(state.wavefront.r0_at_500nm_m)
        if math.isfinite(r0_500nm_m) and r0_500nm_m > 0.0:
            return r0_500nm_m
    raise ValueError(
        f"{stage_name}: inter_telescope_piston=True requires r0_500nm_m from "
        "ao_residual or wavefront.r0_at_500nm_m."
    )


def _inter_telescope_piston_variance_m2(
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    stage_name: str,
) -> float:
    """Uncorrected inter-telescope differential piston variance in m^2.

    Conan et al. (1995) aperture-filtered von Karman differential piston for
    each telescope pair, at its horizontal (E, N) baseline from
    ``geometry.aperture_positions_enu_m`` and the full primary diameter
    ``geometry.diameter_m`` (each telescope's piston averages its whole
    pupil), then averaged over pairs. Without aperture positions the pair is
    treated as fully decorrelated (B -> inf), the saturated upper bound.
    """

    r0_500nm_m = _resolve_r0_500nm_m(state, stage_name)
    diameter_m = _primary_diameter_m(state, stage_name)
    positions = state.geometry.aperture_positions_enu_m
    baselines_m: list[float] = [math.inf]
    if positions is not None and len(positions) >= 2:
        xy = np.asarray(positions, dtype=np.float64)[:, :2]
        i, j = np.triu_indices(xy.shape[0], k=1)
        baselines_m = [float(b) for b in np.linalg.norm(xy[i] - xy[j], axis=1)]
    return float(
        np.mean(
            [
                von_karman_differential_piston_rms_m(
                    r0_500nm_m=r0_500nm_m,
                    outer_scale_m=float(params.outer_scale_m),
                    baseline_m=baseline_m,
                    aperture_diameter_m=diameter_m,
                )
                ** 2
                for baseline_m in baselines_m
            ]
        )
    )


def _primary_diameter_m(state: SimulationState, stage_name: str) -> float:
    diameter_m = state.geometry.diameter_m
    if diameter_m is None:
        raise ValueError(
            f"{stage_name}: inter_telescope_piston=True requires geometry.diameter_m."
        )
    diameter_value = float(diameter_m)
    if not math.isfinite(diameter_value) or diameter_value <= 0.0:
        raise ValueError(
            f"{stage_name}: geometry.diameter_m must be finite and positive, "
            f"got {diameter_m}."
        )
    return diameter_value


def _scalar_opd_nm(piston: dict[str, Any], key: str, stage_name: str) -> float:
    value = piston.get(key)
    if value is None:
        raise ValueError(
            f"{stage_name}: piston_opd_nm missing required key {key!r}."
        )
    if isinstance(value, (tuple, list)):
        if not value:
            raise ValueError(
                f"{stage_name}: piston_opd_nm[{key!r}] is empty."
            )
        return float(value[len(value) // 2])
    return float(value)


def _resolve_n_bright_ports(state: SimulationState, stage_name: str) -> int:
    port_labels = state.photon_rates.port_labels
    if port_labels is None:
        raise ValueError(
            f"{stage_name}: photon_rates.port_labels missing; cannot resolve "
            "n_bright_ports for the piston sensing efficiency."
        )
    n_bright = sum(
        1 for label in port_labels if str(label).lower().startswith("bright")
    )
    if n_bright <= 0:
        raise ValueError(
            f"{stage_name}: photon_rates.port_labels has no 'bright' ports."
        )
    # Dual-pol PBS-arm detectors publish each logical port once per arm
    # (bright_0_A, bright_0_B, ...); the sensing efficiency counts logical
    # ports, the same pooling _tracker_photon_budget applies.
    n_pol_arms = detector_n_pol_arms(state)
    if n_pol_arms > 1 and n_bright % n_pol_arms == 0:
        return n_bright // n_pol_arms
    return n_bright


def _resolve_n_modes(
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    stage_name: str,
) -> int:
    if params.n_modes is not None:
        return int(params.n_modes)
    field = state.field
    if field is not None and field.amplitudes is not None:
        return int(field.amplitudes.shape[0])
    n_apertures = state.geometry.n_apertures
    if n_apertures is not None:
        ao_payload = state.wavefront.components.get("ao_residual")
        if isinstance(ao_payload, dict):
            n_sub = ao_payload.get("n_subapertures_per_aperture")
            if isinstance(n_sub, int) and n_sub >= 1:
                return int(n_apertures) * int(n_sub)
        return int(n_apertures)
    raise ValueError(
        f"{stage_name}: cannot resolve n_modes for the piston sensing "
        "efficiency. Set Params.n_modes explicitly, or run a field-aware "
        "upstream stage."
    )


def _opd_nm_to_phase_variance_rad2(
    rms_opd_nm: float, wavelength_center_m: float
) -> float:
    """Convert an RMS OPD in nanometers to phase variance in rad^2."""

    rms_opd_m = rms_opd_nm / _M_TO_NM
    sigma_rad = 2.0 * math.pi * rms_opd_m / wavelength_center_m
    return sigma_rad * sigma_rad


def _phase_variance_rad2_to_opd_nm(
    sigma2_rad2: float, wavelength_center_m: float
) -> float:
    """Convert a phase variance in rad^2 to an RMS OPD in nanometers."""

    if not math.isfinite(sigma2_rad2):
        return float("inf")
    sigma_rad = math.sqrt(max(sigma2_rad2, 0.0))
    return sigma_rad * wavelength_center_m / (2.0 * math.pi) * _M_TO_NM


def _updated_opd_budget(
    *,
    state: SimulationState,
    superseded_names: tuple[str, ...],
    residual_rms_opd_nm: float,
    instance_id: str,
) -> OPDBudget:
    # Mark upstream piston components superseded so they stay in
    # `components` for plot history but stop counting toward the rebuilt
    # quadrature total. Mirrors pyramid_wfs's treatment of `atmos_piston`.
    updated_components: dict[str, Any] = dict(state.opd_budget.components)
    for name in superseded_names:
        upstream = updated_components.get(name)
        if isinstance(upstream, OPDComponent) and not upstream.superseded:
            updated_components[name] = replace(upstream, superseded=True)

    residual_name = unique_component_name(
        "fringe_tracking.closed_loop_residual",
        updated_components,
        instance_id,
    )
    updated_components[residual_name] = OPDComponent(
        rms_opd_nm=float(residual_rms_opd_nm),
        reduction_stage="fringe_tracking.closed_loop",
    )

    total_rms_opd_nm = math.sqrt(
        sum(
            component.rms_opd_nm * component.rms_opd_nm
            for component in updated_components.values()
            if isinstance(component, OPDComponent) and not component.superseded
        )
    )
    return replace(
        state.opd_budget,
        components=updated_components,
        total_rms_opd_nm=total_rms_opd_nm,
    )


def _upstream_detector_qe(state: SimulationState) -> float:
    """Return upstream detector QE from the newest detector results component."""

    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("detector.") or not isinstance(payload, dict):
            continue
        raw = payload.get("detector_qe")
        if raw is None:
            continue
        try:
            qe = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(qe) and qe > 0.0:
            return qe
    return 1.0


def reads_true_rates(params: ClosedLoopFringeTracker.Params) -> bool:
    """Whether the tracker counts the detector's true-wavelength, uncapped rates
    (a dedicated SNSPD tracker) rather than ``state.photon_rates``."""

    return params.control_model == "photon_kalman" or params.tracker_qe is not None


def _tracker_true_wavelength_rates(
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    fallback_rates: np.ndarray,
) -> np.ndarray:
    """Return pre-MKID-response, pre-MKID-cap rates when modeling an SNSPD tracker."""

    if not reads_true_rates(params):
        return fallback_rates
    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("detector.") or not isinstance(payload, dict):
            continue
        for key in TRUE_RATE_KEYS:
            raw = payload.get(key)
            if raw is not None:
                arr = np.asarray(raw, dtype=np.float64)
                if arr.shape == fallback_rates.shape and np.all(np.isfinite(arr)):
                    return arr
        break
    return fallback_rates


def _physical_mode_collapse_matrix(
    state: SimulationState,
    n_modes: int,
    n_phys: int,
) -> np.ndarray:
    """Map ``n_phys`` physical mode pistons onto ``n_modes`` chip inputs (coherent copies)."""

    if n_modes == n_phys:
        return np.eye(n_modes, dtype=np.float64)
    from nullsim.stages._mode_splitter import splitter_indices_for_input_count

    chained = splitter_indices_for_input_count(state, n_modes, n_phys)
    if chained is not None:
        mat = np.zeros((n_modes, n_phys), dtype=np.float64)
        mat[np.arange(n_modes), chained] = 1.0
        return mat
    for payload in reversed(tuple(state.geometry.components.values())):
        if not isinstance(payload, dict):
            continue
        for key in ("physical_mode_indices", "mode_group_indices"):
            groups = payload.get(key)
            if groups is not None:
                arr = np.asarray(groups, dtype=np.intp)
                if arr.shape == (n_modes,) and int(arr.max(initial=-1)) + 1 == n_phys:
                    mat = np.zeros((n_modes, n_phys), dtype=np.float64)
                    mat[np.arange(n_modes), arr] = 1.0
                    return mat
    # Fallback: repeated copies per telescope (kilo_keck_6 layout: K1 c0, K1 c1, K2 c0, K2 c1)
    n_ap = max(int(state.geometry.n_apertures or 1), 1)
    if n_modes % n_phys == 0 and n_phys % n_ap == 0:
        copies = n_modes // n_phys
        per_tel = n_phys // n_ap
        mat = np.zeros((n_modes, n_phys), dtype=np.float64)
        for t in range(n_ap):
            for c in range(copies):
                for s in range(per_tel):
                    row = (t * copies + c) * per_tel + s
                    col = t * per_tel + s
                    mat[row, col] = 1.0
        return mat
    return np.eye(n_modes, dtype=np.float64)[:, :n_phys]


@dataclass(frozen=True)
class _ChipFisherResult:
    common_crlb_m_sqrt_s: float
    intra_rms_crlb_m_sqrt_s: float
    arm_intra_eigen_crlbs_m_sqrt_s: tuple[np.ndarray, ...]
    arm_intra_eigen_bases: tuple[np.ndarray, ...]
    joint_intra_eigen_crlbs_m_sqrt_s: np.ndarray | None = None
    joint_intra_eigen_bases: np.ndarray | None = None
    common_local_crlb_cross_m2_s: np.ndarray | None = None
    # Metrology-residual tracking only: each arm's own CRLB for its
    # telescope-mean differential piston, intra-telescope offsets marginalized.
    arm_alone_common_crlbs_m_sqrt_s: tuple[float, ...] | None = None


def _chip_fisher_result(
    *,
    state: SimulationState,
    params: ClosedLoopFringeTracker.Params,
    tracker_budget: _TrackerPhotonBudget,
    stage_name: str,
) -> _ChipFisherResult:
    """Compute rank-checked joint 2-arm deployed-chip Fisher CRLBs and eigenmodes.

    Treats the inter-telescope common piston ``q`` as shared across PBS arms
    while giving each PBS arm its own independent within-telescope fiber
    nuisance coordinates ``x_a``, applies ``fringe_visibility``, and uses
    pre-MKID-response per-port SNSPD-capped bright-port rates. Unobservable
    directions return ``math.inf`` rather than zero-variance ``pinv`` artifacts.
    """

    chip_payload = next(
        (
            payload
            for name, payload in reversed(tuple(state.results.components.items()))
            if name.startswith("chip.")
            and isinstance(payload, dict)
            and ("u_stack_per_arm" in payload or "u_stack" in payload)
        ),
        None,
    )
    if chip_payload is None:
        raise ValueError(
            f"{stage_name}: fiber_crlb_model='chip_fisher' requires an upstream "
            "chip stage publishing 'u_stack' or 'u_stack_per_arm'."
        )
    if state.field.amplitudes is None:
        raise ValueError(
            f"{stage_name}: fiber_crlb_model='chip_fisher' requires state.field.amplitudes."
        )
    if tracker_budget.bright_usable_rates_by_wl_hz is None:
        raise ValueError(
            f"{stage_name}: fiber_crlb_model='chip_fisher' requires bright-port rates."
        )

    wavelength_grid_um = _require_wavelength_grid_um(state, stage_name)
    wavelengths_m = np.asarray(wavelength_grid_um, dtype=np.float64) * _MICRON_TO_M
    n_wl = wavelengths_m.size
    if n_wl == 0:
        raise ValueError(f"{stage_name}: empty wavelength grid for chip_fisher.")

    # Reconstruct pre-chip input fields per arm via U^H @ E_out (exact up to scalar chip loss).
    field_out = np.asarray(state.field.amplitudes, dtype=np.complex128)
    raw_stacks = chip_payload.get("u_stack_per_arm")
    if raw_stacks is not None:
        arm_stacks = [np.asarray(u, dtype=np.complex128) for u in raw_stacks]
    else:
        base_stack = np.asarray(chip_payload["u_stack"], dtype=np.complex128)
        n_pol_field = int(field_out.shape[2]) if field_out.ndim == 3 else 1
        arm_stacks = [base_stack] * max(n_pol_field, 1)
    n_arms = len(arm_stacks)
    n_ports, n_modes, stack_wl = arm_stacks[0].shape
    if stack_wl != n_wl:
        raise ValueError(
            f"{stage_name}: chip u_stack wavelength axis {stack_wl} != grid {n_wl}."
        )

    n_bright = int(chip_payload.get("n_bright_ports") or 0)
    if n_bright <= 0 or n_bright > n_ports:
        raise ValueError(
            f"{stage_name}: invalid n_bright_ports={n_bright} for chip_fisher."
        )
    bright_idx = np.arange(n_bright, dtype=np.intp)

    if field_out.ndim != 3 or field_out.shape[0] != n_ports or field_out.shape[1] != n_wl:
        raise ValueError(
            f"{stage_name}: field_out shape {field_out.shape} incompatible with chip "
            f"({n_ports}, {n_modes}, {n_wl})."
        )

    bright_usable_2d = np.asarray(
        tracker_budget.bright_usable_rates_by_wl_hz, dtype=np.float64
    )
    if bright_usable_2d.shape[1] != n_wl:
        raise ValueError(
            f"{stage_name}: bright-port rate wavelength axis {bright_usable_2d.shape[1]} != {n_wl}."
        )

    n_ch = min(int(params.fiber_crlb_n_spectral_channels), n_wl)
    wl_groups = tuple(
        arr.astype(np.intp)
        for arr in np.array_split(np.arange(n_wl, dtype=np.intp), n_ch)
        if arr.size > 0
    )
    # Apply the per-channel SNSPD capacity cap independently to each AWG
    # spectral group (matching diagnostics.fringe_observability) rather than
    # clipping the full wavelength-integrated port rate first.
    if (
        tracker_budget.bright_unclipped_phys_by_wl_hz is not None
        and tracker_budget.per_channel_cap_hz > 0.0
    ):
        phys_2d = np.asarray(
            tracker_budget.bright_unclipped_phys_by_wl_hz, dtype=np.float64
        )
        cap_ch = float(tracker_budget.per_channel_cap_hz)
        info_scale = float(tracker_budget.information_to_photon_scale)
        bright_group_clipped_2d = phys_2d * info_scale
        for grp in wl_groups:
            grp_phys = phys_2d[:, grp].sum(axis=1)
            grp_clip = np.where(
                grp_phys > cap_ch,
                cap_ch / np.maximum(grp_phys, 1.0e-30),
                1.0,
            )
            bright_group_clipped_2d[:, grp] *= grp_clip[:, np.newaxis]
        bright_usable_2d = bright_group_clipped_2d

    n_ap = max(int(state.geometry.n_apertures or 1), 1)
    n_fibers = _fibers_per_telescope(state, stage_name)
    n_phys = n_ap * n_fibers
    if n_phys < 2:
        raise ValueError(f"{stage_name}: chip_fisher requires at least 2 physical modes.")

    collapse = _physical_mode_collapse_matrix(state, n_modes, n_phys)
    vis = float(params.fringe_visibility)
    in_arms = [
        np.einsum(
            "pmk,pk->mk", u_arm.conj(), field_out[:, :, min(arm_i, field_out.shape[2] - 1)]
        )
        for arm_i, u_arm in enumerate(arm_stacks)
    ]
    disk_rows = (
        _stellar_disk_rows(state, np.stack(in_arms, axis=2), wavelength_grid_um, stage_name)
        if params.fiber_crlb_source == "disk"
        else None
    )
    arm_jacobians: list[np.ndarray] = []
    arm_rates: list[np.ndarray] = []
    for arm_i, u_arm in enumerate(arm_stacks):
        in_arm = in_arms[arm_i]
        if bright_usable_2d.shape[0] == n_bright * n_arms:
            # Match detector.mkid's arm-interleaved (bright_0_A, bright_0_B) layout.
            arm_rows = bright_usable_2d[arm_i::n_arms]
            if arm_rows.shape[0] != n_bright:
                arm_rows = bright_usable_2d[arm_i * n_bright : (arm_i + 1) * n_bright]
        elif bright_usable_2d.shape[0] == n_bright:
            arm_rows = bright_usable_2d / n_arms
        else:
            raise ValueError(
                f"{stage_name}: bright-port count {bright_usable_2d.shape[0]} "
                f"does not match n_bright={n_bright} x n_arms={n_arms}."
            )
        if disk_rows is None:
            resp = spectral_channel_count_response_matrix(
                u_stack=u_arm,
                input_fields=in_arm,
                wavelengths_m=wavelengths_m,
                port_indices=bright_idx,
                wavelength_groups=wl_groups,
                expected_counts_by_wavelength=arm_rows,
            )
            mu_src = np.asarray(resp.expected_counts, dtype=np.float64)
            jacobian = resp.response_counts_per_m
        else:
            mu_src, jacobian = _disk_channel_counts(
                u_arm=u_arm,
                rows=disk_rows[..., arm_i],
                field_out_arm=field_out[:, :, min(arm_i, field_out.shape[2] - 1)],
                wavelengths_m=wavelengths_m,
                bright_idx=bright_idx,
                wl_groups=wl_groups,
                tracker_budget=tracker_budget,
                arm_i=arm_i,
                n_arms=n_arms,
                stage_name=stage_name,
            )
        dark_ch = float(params.dark_rate_hz_per_channel)
        mu_var = np.where(mu_src > 0.0, mu_src + dark_ch, 0.0)
        arm_jacobians.append(vis * (jacobian @ collapse))
        arm_rates.append(mu_var)

    return _fisher_for_params(
        params,
        arm_jacobians=arm_jacobians,
        arm_rates=arm_rates,
        n_apertures=n_ap,
        n_fibers=n_fibers,
    )


def _stellar_disk_rows(
    state: SimulationState,
    in_fields: np.ndarray,
    wavelength_grid_um: tuple[float, ...],
    stage_name: str,
) -> np.ndarray:
    """The scene star's uniform disk as incoherent rows of each arm's
    chip-input field: ``(M, n_wl, n_arms)`` -> ``(K, M, n_wl, n_arms)``.

    The rows are the chip optimizer's disk-coherence rows (the static field
    phases carried, the quadrature grid converged as there), rescaled at
    each wavelength and arm to the on-axis field's total power: the detector
    rates price the star on axis, and the disk redistributes that light over
    the outputs. The rescaling is the disk-averaged off-axis coupling loss,
    about 1e-4 for 1 mas on 3 m subapertures. A point star is its field.
    """

    from nullsim.stages._utils import (
        mode_acceptance_from_state,
        mode_origin_positions_m,
        project_aperture_positions_for_pointing,
        sector_bisector_angles_from_state,
        sector_coupling_design_wavelength_m,
        subaperture_shape_from_state,
    )
    from nullsim.stages.chip_optimization import (
        _converged_disk_coherence_grid,
        _disk_coherence_field_stack,
        _mode_diameters_m,
        _stellar_radius_rad,
    )

    radius_rad = _stellar_radius_rad(state)
    if radius_rad <= 0.0:
        return in_fields[np.newaxis]
    n_modes = in_fields.shape[0]
    positions = state.geometry.aperture_positions_pupil_m
    diameters = _mode_diameters_m(state, n_modes)
    if positions is None or diameters is None:
        raise ValueError(
            f"{stage_name}: fiber_crlb_source='disk' needs "
            "geometry.aperture_positions_pupil_m and per-mode diameters."
        )
    positions = project_aperture_positions_for_pointing(
        np.asarray(positions, dtype=np.float64),
        altitude_deg=state.scene.altitude_deg,
        azimuth_deg=state.scene.azimuth_deg,
        aperture_origins_m=mode_origin_positions_m(state.geometry, n_modes),
    )
    common = dict(
        wavelength_grid_um=wavelength_grid_um,
        sub_diameters_m=diameters,
        stellar_radius_rad=radius_rad,
        subaperture_shape=subaperture_shape_from_state(state),
        sector_bisector_angles_rad=sector_bisector_angles_from_state(state, n_modes),
        sector_design_wavelength_m=sector_coupling_design_wavelength_m(state),
        acceptance=mode_acceptance_from_state(state),
    )
    # The chip optimizer's starting grid (disk_coherence_n_radial, _n_pa).
    n_radial, n_pa = _converged_disk_coherence_grid(
        in_fields[np.newaxis], positions, n_radial=41, n_pa=16, **common
    )
    rows = _disk_coherence_field_stack(
        in_fields, positions, n_radial=n_radial, n_pa=n_pa, grid_checked=True, **common
    )
    point_power = np.sum(np.abs(in_fields) ** 2, axis=0)
    disk_power = np.sum(np.abs(rows) ** 2, axis=(0, 1))
    ratio = np.divide(
        point_power, disk_power, out=np.zeros_like(point_power), where=disk_power > 0.0
    )
    return rows * np.sqrt(ratio)


def _disk_channel_counts(
    *,
    u_arm: np.ndarray,
    rows: np.ndarray,
    field_out_arm: np.ndarray,
    wavelengths_m: np.ndarray,
    bright_idx: np.ndarray,
    wl_groups: tuple[np.ndarray, ...],
    tracker_budget: _TrackerPhotonBudget,
    arm_i: int,
    n_arms: int,
    stage_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Bright channel counts and piston Jacobian of one arm for the star's disk.

    The detector converts power to counts with one factor per wavelength and
    arm; it is recovered as the arm's total unclipped rate over its total
    chip-output power, summed over every output so no port's ratio rests on
    a near-zero power. The disk's counts are that factor times its power in
    each output; then the per-output, per-AWG-group SNSPD cap clips counts
    and Jacobian rows together, as the on-axis path clips its rates.
    """

    rates = tracker_budget.all_unclipped_phys_by_wl_hz
    n_ports = field_out_arm.shape[0]
    if rates is None or rates.shape[0] != n_ports * n_arms:
        raise ValueError(
            f"{stage_name}: fiber_crlb_source='disk' needs detector rates for all "
            f"{n_ports} chip outputs x {n_arms} arm(s); got "
            f"{None if rates is None else rates.shape[0]} rows."
        )
    info_scale = float(tracker_budget.information_to_photon_scale)
    total_rate = rates[arm_i::n_arms].sum(axis=0) * info_scale
    total_power = np.sum(np.abs(field_out_arm) ** 2, axis=0)
    counts_per_power = np.divide(
        total_rate, total_power, out=np.zeros_like(total_rate), where=total_power > 0.0
    )
    resp = partially_coherent_channel_count_response(
        u_stack=u_arm,
        field_rows=rows,
        wavelengths_m=wavelengths_m,
        port_indices=bright_idx,
        wavelength_groups=wl_groups,
        counts_per_power=np.broadcast_to(counts_per_power, (bright_idx.size, total_power.size)),
    )
    counts = resp.expected_counts
    cap = float(tracker_budget.per_channel_cap_hz)
    clip = np.ones_like(counts)
    if cap > 0.0 and info_scale > 0.0:
        phys = counts / info_scale
        clip = np.where(phys > cap, cap / np.maximum(phys, 1.0e-30), 1.0)
    return counts * clip, resp.response_counts_per_m * clip[:, np.newaxis]


def _fisher_for_params(
    params: ClosedLoopFringeTracker.Params,
    *,
    arm_jacobians: Sequence[np.ndarray],
    arm_rates: Sequence[np.ndarray],
    n_apertures: int,
    n_fibers: int,
) -> _ChipFisherResult:
    """Joint Fisher CRLBs for the configured fiber model, plus each arm's own
    telescope-mean CRLB when starlight tracks the metrology residual."""

    n_ap = int(n_apertures)
    effective_fiber_rms_nm = (
        float(params.fiber_metrology_residual_nm)
        if params.fiber_metrology_residual_nm is not None
        else float(params.fiber_opd_rms_nm)
    )
    result = _chip_fisher_from_jacobians(
        arm_jacobians=arm_jacobians,
        arm_rates=arm_rates,
        n_apertures=n_ap,
        n_fibers=n_fibers,
        marginalize_intra_fiber=effective_fiber_rms_nm > 0.0,
        include_arm_diff_inter=(
            params.fiber_covariance_model == "projected"
            and params.fiber_metrology_residual_nm is None
            and len(arm_jacobians) >= 2
            and effective_fiber_rms_nm > 0.0
        ),
    )
    if not _tracks_metrology_residual(params):
        return result
    arm_alone = tuple(
        _chip_fisher_from_jacobians(
            arm_jacobians=[jac],
            arm_rates=[rates],
            n_apertures=n_ap,
            n_fibers=n_fibers,
        ).common_crlb_m_sqrt_s
        for jac, rates in zip(arm_jacobians, arm_rates, strict=True)
    )
    return replace(result, arm_alone_common_crlbs_m_sqrt_s=arm_alone)


def _chip_fisher_from_jacobians(
    *,
    arm_jacobians: Sequence[np.ndarray],
    arm_rates: Sequence[np.ndarray],
    n_apertures: int,
    n_fibers: int,
    marginalize_intra_fiber: bool = True,
    include_arm_diff_inter: bool = False,
) -> _ChipFisherResult:
    """Build the joint multi-arm Fisher matrix with shared inter-telescope
    pistons, arm-local intra-telescope fiber offsets, and optional
    arm-differential inter-telescope fiber modes, checking null spaces so
    unobservable directions always return ``math.inf``."""

    n_ap = int(n_apertures)
    n_fib = int(n_fibers)
    n_phys = n_ap * n_fib
    n_arms = len(arm_jacobians)
    tel_ids = np.repeat(np.arange(n_ap, dtype=np.intp), n_fib)
    if n_ap >= 2:
        h_ap = differential_piston_basis(n_ap)
        q_inter = np.zeros((n_phys, h_ap.shape[1]), dtype=np.float64)
        for col_i in range(h_ap.shape[1]):
            for tel in range(n_ap):
                q_inter[tel_ids == tel, col_i] = h_ap[tel, col_i] / math.sqrt(n_fib)
    else:
        q_inter = np.zeros((n_phys, 0), dtype=np.float64)
    d_inter = int(q_inter.shape[1])

    intra_cols: list[np.ndarray] = []
    for tel in range(n_ap):
        idx = np.flatnonzero(tel_ids == tel)
        if idx.size <= 1:
            continue
        sub_h = differential_piston_basis(idx.size)
        for col_i in range(sub_h.shape[1]):
            vec = np.zeros(n_phys, dtype=np.float64)
            vec[idx] = sub_h[:, col_i]
            intra_cols.append(vec)
    q_intra = (
        np.column_stack(intra_cols)
        if intra_cols
        else np.zeros((n_phys, 0), dtype=np.float64)
    )
    d_intra = int(q_intra.shape[1])
    d_arm_diff_inter = (
        (n_arms - 1) * d_inter
        if (include_arm_diff_inter and n_arms >= 2 and d_inter > 0)
        else 0
    )
    d_local = n_arms * d_intra + d_arm_diff_inter

    # Build orthonormal arm-local fiber basis Q_local (n_arms, n_phys, d_local):
    # first n_arms * d_intra intra-telescope modes, followed by (n_arms - 1) * d_inter
    # antisymmetric arm-differential inter-telescope modes when enabled.
    q_local = np.zeros((n_arms, n_phys, d_local), dtype=np.float64)
    for arm_i in range(n_arms):
        if d_intra > 0:
            q_local[arm_i, :, arm_i * d_intra : (arm_i + 1) * d_intra] = q_intra
    if d_arm_diff_inter > 0:
        h_arms = differential_piston_basis(n_arms)  # (n_arms, n_arms - 1)
        col_off = n_arms * d_intra
        for k_arm in range(n_arms - 1):
            for j_int in range(d_inter):
                for arm_i in range(n_arms):
                    q_local[arm_i, :, col_off] = h_arms[arm_i, k_arm] * q_inter[:, j_int]
                col_off += 1

    d_joint = d_inter + d_local
    f_joint = np.zeros((d_joint, d_joint), dtype=np.float64)
    for arm_i, (j_raw, mu) in enumerate(zip(arm_jacobians, arm_rates, strict=True)):
        mu_arr = np.asarray(mu, dtype=np.float64)
        inv_mu = np.where(mu_arr > 0.0, 1.0 / np.maximum(mu_arr, 1.0e-30), 0.0)
        j_inter = j_raw @ q_inter
        j_local = j_raw @ q_local[arm_i]
        j_all = np.hstack([j_inter, j_local])
        f_joint += (j_all.T * inv_mu) @ j_all

    f_joint = 0.5 * (f_joint + f_joint.T)
    evals_j, evecs_j = np.linalg.eigh(f_joint)
    max_ev = float(np.max(evals_j)) if evals_j.size else 0.0
    tol = 1.0e-12 * max_ev if max_ev > 0.0 else 0.0
    pos_mask = evals_j > tol
    pos_vecs = evecs_j[:, pos_mask]
    pos_inv = 1.0 / evals_j[pos_mask]
    null_vecs = evecs_j[:, ~pos_mask]

    # Exact inter-telescope differential common-piston CRLB. When post-PBS
    # intra-telescope fiber drift is active (marginalize_intra_fiber=True),
    # marginalize arm-local fiber offsets as independent nuisances;
    # when fiber_opd_rms_nm == 0, those offsets are fixed and only the
    # inter-telescope Fisher block enters.
    v_inter = np.zeros(d_inter, dtype=np.float64)
    if n_ap >= 2 and d_inter > 0:
        # Match sensitivity.detection_curve._telescope_signs_for_modes:
        # differential piston between the first half (ap < n_ap / 2) and
        # second half (ap >= n_ap / 2) of the telescope list. For 2 telescopes
        # this is mean(tel 0) - mean(tel 1); for 4 telescopes it is
        # mean(tel 0, tel 1) - mean(tel 2, tel 3).
        midpoint = n_ap / 2.0
        n_pos_ap = sum(1 for ap in range(n_ap) if ap < midpoint)
        n_neg_ap = n_ap - n_pos_ap
        g_diff = np.zeros(n_phys, dtype=np.float64)
        for ap in range(n_ap):
            sl_ap = slice(ap * n_fib, (ap + 1) * n_fib)
            if ap < midpoint:
                g_diff[sl_ap] = 1.0 / (n_pos_ap * n_fib)
            else:
                g_diff[sl_ap] = -1.0 / (n_neg_ap * n_fib)
        v_inter = q_inter.T @ g_diff
        if marginalize_intra_fiber:
            v_q = np.zeros(d_joint, dtype=np.float64)
            v_q[:d_inter] = v_inter
            v_norm = float(np.linalg.norm(v_q))
            if (
                max_ev <= 0.0
                or (
                    null_vecs.shape[1] > 0
                    and float(np.linalg.norm(null_vecs.T @ v_q)) > 1.0e-9 * v_norm
                )
            ):
                common_crlb = math.inf
            else:
                proj = pos_vecs.T @ v_q
                common_var = float(np.sum((proj * proj) * pos_inv))
                common_crlb = math.sqrt(common_var) if common_var > 0.0 else math.inf
        else:
            f_inter = 0.5 * (f_joint[:d_inter, :d_inter] + f_joint[:d_inter, :d_inter].T)
            ev_c, vec_c = np.linalg.eigh(f_inter)
            max_ev_c = float(np.max(ev_c)) if ev_c.size else 0.0
            tol_c = 1.0e-12 * max_ev_c if max_ev_c > 0.0 else 0.0
            pos_c = ev_c > tol_c
            null_c = vec_c[:, ~pos_c]
            v_norm_c = float(np.linalg.norm(v_inter))
            if (
                max_ev_c <= 0.0
                or (
                    null_c.shape[1] > 0
                    and float(np.linalg.norm(null_c.T @ v_inter)) > 1.0e-9 * v_norm_c
                )
            ):
                common_crlb = math.inf
            else:
                proj_c = vec_c[:, pos_c].T @ v_inter
                common_var = float(np.sum((proj_c * proj_c) / ev_c[pos_c]))
                common_crlb = math.sqrt(common_var) if common_var > 0.0 else math.inf
    else:
        common_crlb = math.inf

    # Per-arm and joint multi-arm arm-local Fisher eigenmodes & exact 1-second CRLBs,
    # plus exact common-to-local measurement-error cross-covariance R_{c, local}.
    arm_eig_crlbs: list[np.ndarray] = []
    arm_eig_bases: list[np.ndarray] = []
    all_intra_vars: list[float] = []
    joint_eig_crlbs: np.ndarray | None = None
    joint_eig_bases: np.ndarray | None = None
    common_local_cross: np.ndarray | None = None
    if d_local > 0:
        sl_all = slice(d_inter, d_inter + d_local)
        if max_ev <= 0.0:
            joint_eig_crlbs = np.full(d_local, math.inf, dtype=np.float64)
            joint_eig_bases = q_local.copy()
            common_local_cross = np.zeros(d_local, dtype=np.float64)
        elif null_vecs.shape[1] == 0:
            c_all = (pos_vecs[sl_all, :] * pos_inv) @ pos_vecs[sl_all, :].T
            c_all = 0.5 * (c_all + c_all.T)
            lam_all, vec_all = np.linalg.eigh(c_all)
            lam_all = np.maximum(lam_all, 0.0)
            joint_eig_crlbs = np.sqrt(lam_all)
            joint_eig_bases = np.einsum("apk,kl->apl", q_local, vec_all)
            if d_inter > 0 and math.isfinite(common_crlb):
                c_cl = (pos_vecs[:d_inter, :] * pos_inv) @ pos_vecs[sl_all, :].T
                common_local_cross = (v_inter @ c_cl) @ vec_all
            else:
                common_local_cross = np.zeros(d_local, dtype=np.float64)
        else:
            n_all = null_vecs[sl_all, :]
            u_n_all, s_n_all, _ = np.linalg.svd(n_all, full_matrices=True)
            unobs_all = np.zeros(d_local, dtype=bool)
            unobs_all[: s_n_all.size] = s_n_all > 1.0e-9
            u_unobs_all = u_n_all[:, unobs_all]
            u_obs_all = u_n_all[:, ~unobs_all]
            j_crlbs: list[float] = []
            j_vecs: list[np.ndarray] = []
            j_cross: list[float] = []
            c_cl_obs = (
                (pos_vecs[:d_inter, :] * pos_inv) @ pos_vecs[sl_all, :].T
                if (d_inter > 0 and math.isfinite(common_crlb))
                else None
            )
            if u_obs_all.shape[1] > 0:
                c_blk_all = (pos_vecs[sl_all, :] * pos_inv) @ pos_vecs[sl_all, :].T
                c_obs_all = u_obs_all.T @ c_blk_all @ u_obs_all
                c_obs_all = 0.5 * (c_obs_all + c_obs_all.T)
                lam_oa, vec_oa = np.linalg.eigh(c_obs_all)
                lam_oa = np.maximum(lam_oa, 0.0)
                for lv, col_i in zip(lam_oa, range(vec_oa.shape[1]), strict=True):
                    w_col = u_obs_all @ vec_oa[:, col_i]
                    j_crlbs.append(math.sqrt(float(lv)))
                    j_vecs.append(w_col)
                    j_cross.append(
                        float((v_inter @ c_cl_obs) @ w_col)
                        if c_cl_obs is not None
                        else 0.0
                    )
            for col_i in range(u_unobs_all.shape[1]):
                j_crlbs.append(math.inf)
                j_vecs.append(u_unobs_all[:, col_i])
                j_cross.append(0.0)
            j_mat = np.column_stack(j_vecs)
            joint_eig_crlbs = np.asarray(j_crlbs, dtype=np.float64)
            joint_eig_bases = np.einsum("apk,kl->apl", q_local, j_mat)
            common_local_cross = np.asarray(j_cross, dtype=np.float64)

    if d_intra > 0:
        for arm_i in range(n_arms):
            sl_a = slice(d_inter + arm_i * d_intra, d_inter + (arm_i + 1) * d_intra)
            if max_ev <= 0.0:
                arm_eig_crlbs.append(np.full(d_intra, math.inf, dtype=np.float64))
                arm_eig_bases.append(q_intra.copy())
                all_intra_vars.append(math.inf)
                continue
            if null_vecs.shape[1] == 0:
                c_intra = (pos_vecs[sl_a, :] * pos_inv) @ pos_vecs[sl_a, :].T
                c_intra = 0.5 * (c_intra + c_intra.T)
                lam_c, vec_c = np.linalg.eigh(c_intra)
                lam_c = np.maximum(lam_c, 0.0)
                arm_eig_crlbs.append(np.sqrt(lam_c))
                arm_eig_bases.append(q_intra @ vec_c)
                all_intra_vars.extend(float(v) for v in lam_c)
            else:
                n_a = null_vecs[sl_a, :]
                u_n, s_n, _ = np.linalg.svd(n_a, full_matrices=True)
                unobs = np.zeros(d_intra, dtype=bool)
                unobs[: s_n.size] = s_n > 1.0e-9
                u_unobs = u_n[:, unobs]
                u_obs = u_n[:, ~unobs]
                crlb_list: list[float] = []
                basis_list: list[np.ndarray] = []
                if u_obs.shape[1] > 0:
                    c_block = (pos_vecs[sl_a, :] * pos_inv) @ pos_vecs[sl_a, :].T
                    c_obs = u_obs.T @ c_block @ u_obs
                    c_obs = 0.5 * (c_obs + c_obs.T)
                    lam_obs, vec_obs = np.linalg.eigh(c_obs)
                    lam_obs = np.maximum(lam_obs, 0.0)
                    for lv, col_i in zip(lam_obs, range(vec_obs.shape[1]), strict=True):
                        crlb_list.append(math.sqrt(float(lv)))
                        basis_list.append(q_intra @ (u_obs @ vec_obs[:, col_i]))
                        all_intra_vars.append(float(lv))
                for col_i in range(u_unobs.shape[1]):
                    crlb_list.append(math.inf)
                    basis_list.append(q_intra @ u_unobs[:, col_i])
                    all_intra_vars.append(math.inf)
                arm_eig_crlbs.append(np.asarray(crlb_list, dtype=np.float64))
                arm_eig_bases.append(np.column_stack(basis_list))
        if all(math.isfinite(v) for v in all_intra_vars):
            intra_rms = math.sqrt(float(np.mean(all_intra_vars)))
        else:
            intra_rms = math.inf
    else:
        intra_rms = common_crlb

    if n_ap == 1:
        common_crlb = intra_rms

    return _ChipFisherResult(
        common_crlb_m_sqrt_s=float(common_crlb),
        intra_rms_crlb_m_sqrt_s=float(intra_rms),
        arm_intra_eigen_crlbs_m_sqrt_s=tuple(arm_eig_crlbs),
        arm_intra_eigen_bases=tuple(arm_eig_bases),
        joint_intra_eigen_crlbs_m_sqrt_s=joint_eig_crlbs,
        joint_intra_eigen_bases=joint_eig_bases,
        common_local_crlb_cross_m2_s=common_local_cross,
    )


__all__ = ["ClosedLoopFringeTracker"]
