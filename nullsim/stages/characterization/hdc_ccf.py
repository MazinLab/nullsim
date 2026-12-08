"""High dispersion coronagraphy (HDC) cross-correlation stage.

Sits downstream of ``characterization.spectro``. That stage publishes the
retuned chip's per-wavelength planet throughput, static stellar leakage, and
detected stellar photon rates on the (coarse) detector wavelength grid, plus
the AWG spectrograph description (resolving power, bin count, dispersed span,
and the detected band totals behind it). This stage takes those broadband
budgets, dresses them with real spectral shapes -- a planet albedo, a stellar photosphere, and
an optional telluric transmission -- channelizes them at the spectrograph
resolving power, and evaluates the matched-filter cross-correlation budget of
`nullsim.physics.hdc`.

Nothing about the nuller changes here: the null depth, the throughput, and the
photon rates are exactly the ones ``characterization.spectro`` published. HDC
is an *after-the-fact* analysis gain -- it digs planets out of the noise at
fixed nuller performance by exploiting the spectral asymmetry between a smooth
leaked-starlight continuum and the planet's line forest, shifted away from the
stellar rest frame by the planet's radial velocity. Framing and the
sqrt(N_lines) scaling follow Wang, Mawet, Ruane, Hu & Benneke 2017, AJ 153,
183.

Model choices worth knowing before reading the payload:

- The planet spectrum is reflected starlight: ``contrast x stellar_flux x
  chip throughput x planet-to-star coupling ratio x albedo x telluric shape``,
  Doppler shifted as a whole by ``star_telluric_rv_kms +
  scene.planet_radial_velocity_kms`` against the tellurics. It therefore
  carries the stellar line forest as well as the planet's own albedo
  features.
- The leaked stellar spectrum is ``leak_fraction x stellar_flux x telluric
  shape``, shifted by ``star_telluric_rv_kms``. Its *mean* never contributes signal (the
  bright port measures it); what it contributes is shot noise and, through the
  null-instability amplitude ``eps_systematic``, the systematic term. The
  template projection of the filtered leak (``systematic_ccf_leakage``) is the
  CCF-space replacement for the broadband leakage rate, and its ratio to the
  raw leak (``ccf_systematic_rejection``) is the HDC systematic gain.
- ``ccf_snr`` is a whole-planet detection statistic: it counts every
  structure in the detected planet spectrum, including the reflected stellar
  lines and the telluric imprint. ``species_detection_snr`` (with
  ``planet_template_without_species``) is the significance of one species'
  lines alone; see `_species_budget`. It is the achieved significance of the
  weighted cross correlation with weights ``H dP / v``, not the optimal
  generalized-least-squares filter, so it is conservative.
- Both are renormalized to the band totals actually *detected* behind the
  spectrograph. For an AWG that means the ``awg_total_*`` rates, which already
  carry the AWG throughput and free-spectral-range losses -- normalizing to
  the pre-AWG optical rates would credit the CCF with photons the instrument
  never delivered.
- Telluric absorption enters as a unit-band-mean *shape*, not an absolute
  transmission. The broadband atmospheric loss is already in the upstream
  rates (``atmosphere.kolmogorov`` folds a band-averaged transmission into
  ``throughput.transmission_fraction``, which the spectro stage multiplies
  into its detected stellar rate); what that single scalar cannot carry is
  line structure, and that is exactly what the template adds. The absolute
  transmission is kept separately, convolved through the instrument
  line-spread function, for the channel mask. This assumes the upstream
  throughput really does carry the broadband loss, which the stage cannot
  check: the atmosphere stage no-ops when ``atmospheric_transmission`` is
  None, and a config that never set it gets telluric line structure on an
  unattenuated continuum.
- Native-content templates (``line_content: native``, the ``*_o2``
  snapshots) take a different normalization: fixed intrinsic brightness
  rather than a renormalized band total (`_RateDensities._build_native`). A
  featureless source reproduces the upstream rate, and line structure in
  the product then changes the detected rate as it physically would, so a
  planet line Doppler shifted into a saturated telluric core loses its
  photons and epochs are comparable. Their products are formed at native
  resolution and the instrument profile is applied to the product, and the
  telluric template is Beer-Lambert rescaled to the scene airmass
  (``telluric_airmass_rescale``). Two approximations remain. The product is
  broadened from the lowest content resolving power as though every factor
  shared one Gaussian line-spread function; the inputs do not (SkyCalc
  line-by-line, PSG at R = 5e5, PHOENIX at its own), so for a narrow line
  the profile applied is 97% of the instrument width at R = 120000 and 88%
  at 240000, and results above 120000 are template limited. And each
  channel is one resolution element: the two detector pixels per element
  are binned before matching, which loses about 1.6% in SNR against
  matching at the pixel scale.
- ``ccf_*_rate_hz_total`` are the sums of the per-channel rates, the rates
  every SNR here is built from. ``upstream_window_*`` are the spectro
  stage's window budget (full-band rates scaled by the window's fractional
  width), the normalization input; on native templates the two differ by
  the spectral structure across the band.
- The radial-velocity scan therefore correlates trial templates against the
  *leak-subtracted* dark-port residual, with the leak's shot noise retained in
  the per-channel variance. Without that subtraction the statistic would peak
  in the stellar rest frame, which is a statement about the star, not the
  planet.

Phase 1 supports AWG-dispersed spectro ports only. MKID-native spectroscopy is
refused with a clear error: an MKID has constant energy resolution rather than
constant resolving power, so it needs the energy-response-matrix line-spread
operator from ``nullsim.physics.mkid`` rather than the Gaussian constant-R
convolution used here. See `_reject_unsupported_spectrograph`.

Deterministic: the stage draws no random numbers.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from pydantic import Field as PydanticField

from nullsim.physics.hdc import (
    ChannelSpectra,
    RvLocalization,
    RvScan,
    build_channel_edges,
    ccf_rv_scan,
    channelize,
    matched_filter_ccf,
    rv_leak_contamination,
)
from nullsim.physics.spectra import (
    TemplateSpectrum,
    constant_r_grid,
    convolve_to_resolving_power,
    doppler_shift,
    load_template_csv,
    packaged_spectrum_path,
    provenance_number,
    resample_flux_conserving,
    rescale_transmission_airmass,
)
from nullsim.physics.systematic_bandwidth import (
    integration_time_for_snr_with_drift,
)
from nullsim.pipeline import (
    BaseStage,
    ExternalDependency,
    SimulationState,
    register_stage,
)
from nullsim.stages._utils import unique_component_name
from nullsim.stages.characterization.acceptance import (
    SpectroAcceptance,
    spectro_solution_acceptance,
)

__all__ = ["HdcCcfStage"]

_SPECTRO_PREFIX = "characterization.spectro"

# Keys the upstream spectro payload must carry for this stage to do anything.
_REQUIRED_SPECTRO_KEYS = frozenset(
    {
        "wavelengths_m",
        "detected_stellar_rate_by_wavelength_hz",
        "spectro_planet_throughput_per_wavelength",
        "spectro_static_leak_fraction_per_wavelength",
        "planet_signal_rate_hz",
        "leakage_rate_hz",
        "eps_systematic",
        "servo_bw_hz",
    }
)

_DEFAULT_PLANET_RV_KMS = 30.0
_R_SCAN_MIN = 100.0
_R_SCAN_MAX = 30_000.0
_STELLAR_TEMPLATE_BY_TYPE = {"G": "G", "K": "K", "M": "M"}


@register_stage
class HdcCcfStage(BaseStage):
    """Matched-filter cross-correlation budget for the spectro port."""

    type_name = "characterization.hdc_ccf"
    family = "characterization"
    consumes = frozenset({"results", "scene"})
    produces = frozenset({"results"})

    class Params(BaseModel):
        """Validated parameters for the HDC cross-correlation stage."""

        model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

        # Packaged name ("earth", "venus", "G"/"K"/"M", "maunakea",
        # "armazones") or a path to a two-column CSV.
        planet_template: str = "earth"
        # None resolves from scene.star_spectral_type.
        star_template: str | None = None
        # None (or "none") means no atmosphere: the right setting for space.
        telluric_template: str | None = None
        # Name an upstream characterization.spectro component explicitly.
        # None binds to the most recently added compatible one, which is the
        # one immediately upstream in pipeline order.
        upstream_spectro: str | None = None
        # None takes the AWG resolving power from the spectro payload.
        resolving_power: float | None = PydanticField(default=None, gt=0.0)
        telluric_mask_threshold: float = PydanticField(default=0.8, ge=0.0, le=1.0)
        # Analysis grid resolving power = grid_oversampling * instrument R.
        # Must exceed 1 so the instrument line-spread function is resolved.
        grid_oversampling: float = PydanticField(default=3.0, gt=1.0)
        continuum_filter_width_res_elements: int = PydanticField(default=30, ge=0)
        integration_time_s: float = PydanticField(default=3600.0, gt=0.0)
        target_snr: float = PydanticField(default=5.0, gt=0.0)
        snr_vs_r_points: int = PydanticField(default=12, ge=0)
        rv_scan_halfwidth_kms: float = PydanticField(default=150.0, gt=0.0)
        rv_scan_points: int = PydanticField(default=61, ge=0)
        # Radial velocity of the star relative to the telluric (observatory)
        # frame: systemic velocity plus the barycentric correction at the
        # epoch. It moves the stellar lines, in the leak and in the reflected
        # light, against the tellurics. scene.planet.radial_velocity_kms is
        # the planet relative to the star and adds to it for the planet.
        star_telluric_rv_kms: float = 0.0
        # The same planet with one species removed and nothing else changed
        # (packaged "earth_o2_no_o2": the frozen PSG request with the O2
        # abundance set to 0). When set, the stage publishes
        # species_detection_snr, the significance of that species' lines
        # alone. None skips it. It is the achieved significance of one stated
        # cross correlation, weights H dP / v (the continuum-filtered spectral
        # difference over the per-channel variance), not the optimal
        # generalized-least-squares filter, so it is conservative.
        # Reflected stellar and telluric lines modulate even a featureless
        # albedo difference and leak into it slightly.
        planet_template_without_species: str | None = None
        # Sky radiance whose spectral shape distributes the upstream sky over
        # the detector band ("armazones_radiance", "maunakea_radiance", or a
        # CSV path). None keeps the flat allocation by width.
        sky_template: str | None = None
        # Beer-Lambert rescale of the telluric template from the airmass in
        # its header (skycalc_airmass) to the scene's (scene.altitude_deg).
        # Exact only for line-resolved curves, so None means on for native
        # templates whose header states the airmass and off otherwise; the
        # R = 30000 path never rescales by default.
        telluric_airmass_rescale: bool | None = None

    def apply(self, state: SimulationState) -> SimulationState:
        params = self.params_model
        spectro_name, spectro = _find_spectro_component(
            state, params.upstream_spectro
        )
        _reject_unsupported_spectrograph(spectro, spectro_name)

        # A spectro solution the pipeline rejected must not produce a
        # plausible-looking CCF. Every number below is built from that
        # solution's throughput, leak, and photon budgets, so a finite ccf_snr
        # would describe a retune nothing downstream accepted -- and unlike the
        # table and the plot, which mask and skip, the stage payload is what a
        # scripted consumer reads first. Publish NaN and say why.
        acceptance = spectro_solution_acceptance(spectro)
        if not acceptance.accepted:
            component_name = unique_component_name(
                self.type_name,
                state.results.components,
                self.context.instance_id,
            )
            results = state.results.add_component(
                component_name, _rejected_payload(spectro_name, acceptance)
            )
            return replace(state, results=results)

        resolving_power, resolving_power_source = _resolve_resolving_power(
            spectro, params.resolving_power
        )
        spectro_integration_time_s = _spectro_integration_time_s(spectro)
        detection_budget = _DetectionBudget.from_spectro(
            spectro, spectro_integration_time_s
        )
        # The detector only sees the AWG's dispersed span. With a
        # free-spectral-range fraction below 1 that is narrower than the
        # detector band, and channelizing across the whole band would let
        # blocked lines into the statistic and charge dark for channels the
        # AWG never illuminates.
        band = _CoarseBand.from_spectro(spectro).restricted_to(
            detection_budget.observed_band_um
        )
        eps_systematic = float(spectro["eps_systematic"])
        servo_bw_hz = float(spectro["servo_bw_hz"])
        raw_fast_bw = spectro.get("systematic_fast_bandwidth_hz")
        fast_bw_hz = (
            float(raw_fast_bw)
            if raw_fast_bw is not None and math.isfinite(float(raw_fast_bw))
            else None
        )
        static_var_frac = min(
            max(float(spectro.get("systematic_static_variance_fraction", 0.0) or 0.0), 0.0),
            1.0,
        )
        # The slow drift is inherited from characterization.spectro like eps:
        # a wavelength-common fraction of the leak. Older payloads carry none.
        drift_fraction = float(spectro.get("leakage_drift_fraction", 0.0))
        drift_tau_s = float(
            spectro.get("leakage_drift_correlation_time_s", math.inf)
        )
        with_fringe_tracking, systematic_branch_source = _resolve_fringe_tracking(
            spectro,
            eps_systematic=eps_systematic,
            leakage_rate_hz=float(spectro["leakage_rate_hz"]),
            integration_time_s=spectro_integration_time_s,
        )
        from nullsim.physics.systematic_bandwidth import (
            equivalent_bandwidth_at_exposure_hz,
        )

        servo_bw_for_ccf_hz = equivalent_bandwidth_at_exposure_hz(
            servo_bw_hz=servo_bw_hz,
            static_variance_fraction=static_var_frac,
            fast_bandwidth_hz=fast_bw_hz,
            integration_time_s=float(params.integration_time_s),
            with_fringe_tracking=with_fringe_tracking,
        )
        ccf_with_fringe_tracking = bool(
            with_fringe_tracking and servo_bw_for_ccf_hz > 0.0
        )

        planet_rv_kms = _planet_radial_velocity_kms(state)
        # One analysis grid for the whole run, sized for the finest resolving
        # power any part of it could ask for. Sizing it off the baseline R
        # alone would cap the R scan at a fraction of its requested range; and
        # the ceiling is deliberately the fixed _R_SCAN_MAX rather than
        # "_R_SCAN_MAX only when the scan is on", so that turning a diagnostic
        # scan on or off cannot move the headline ccf_snr.
        r_grid = float(params.grid_oversampling) * max(
            resolving_power, _R_SCAN_MAX
        )
        grid_um = constant_r_grid(
            band.lambda_min_um, band.lambda_max_um, r_grid
        )

        max_shift_kms = (
            abs(planet_rv_kms)
            + float(params.rv_scan_halfwidth_kms)
            + abs(float(params.star_telluric_rv_kms))
        )
        templates = _Templates.load(
            params=params,
            state=state,
            config_dir=_config_dir_from_context(self.context),
            lambda_min_um=band.lambda_min_um,
            lambda_max_um=float(grid_um[-1]),
            max_shift_kms=max_shift_kms,
        )
        # Native-content templates (``line_content: native``) are multiplied
        # at their own resolution and the instrument profile is applied to
        # the product: a saturated telluric line hides a coincident planet
        # line completely only if the product is formed before blurring. The
        # analysis grid then has to sample that content, and the densities
        # are normalized over the whole detector band so that a spectrograph
        # window narrower than the band receives its true share of the light
        # (stellar shape and telluric absorption included) rather than a
        # flat share. Light outside the window is not dispersed and does not
        # enter the statistic.
        normalization_band = band
        normalization_scale = 1.0
        if templates.native:
            r_grid = max(r_grid, templates.min_grid_resolving_power)
            normalization_band = _CoarseBand.from_spectro(spectro)
            normalization_scale = 1.0 / _dispersed_fraction(spectro)
            grid_um = constant_r_grid(
                normalization_band.lambda_min_um,
                normalization_band.lambda_max_um,
                r_grid,
            )
            templates = _Templates.load(
                params=params,
                state=state,
                config_dir=_config_dir_from_context(self.context),
                lambda_min_um=normalization_band.lambda_min_um,
                lambda_max_um=float(grid_um[-1]),
                max_shift_kms=max_shift_kms,
            )
        scene_airmass = _scene_airmass(state)
        template_airmass = templates.telluric_airmass()
        airmass_rescale = (
            templates.native and template_airmass is not None
            if params.telluric_airmass_rescale is None
            else bool(params.telluric_airmass_rescale)
        )
        if airmass_rescale and templates.telluric is not None:
            templates = templates.with_telluric_airmass(scene_airmass)
        if templates.planet_reference is not None and not templates.native:
            raise ValueError(
                "characterization.hdc_ccf: planet_template_without_species needs "
                "native-content templates (line_content: native). The R = 30000 "
                "path renormalizes each planet spectrum to the band rate, so a "
                "with/without pair there would not share one intrinsic "
                "normalization."
            )
        content_resolving_power = templates.content_resolving_power(r_grid)
        if content_resolving_power < resolving_power:
            raise ValueError(
                "characterization.hdc_ccf: the spectral templates only resolve "
                f"R={content_resolving_power:.4g}, below the instrument "
                f"R={resolving_power:.4g}. Raise grid_oversampling or use finer "
                "template snapshots."
            )
        # Only now is the cap known: the scan cannot ask for a resolving power
        # the templates and the analysis grid do not jointly carry.
        r_scan = _r_scan_values(
            params.snr_vs_r_points,
            content_resolving_power,
            r_ceiling=max(_R_SCAN_MAX, resolving_power),
        )

        densities = _RateDensities.build(
            band=normalization_band,
            grid_um=grid_um,
            templates=templates,
            r_grid=r_grid,
            planet_contrast=_planet_contrast(state),
            planet_signal_rate_hz=detection_budget.planet_rate_hz * normalization_scale,
            leakage_rate_hz=detection_budget.leak_rate_hz * normalization_scale,
            planet_rv_kms=planet_rv_kms,
            star_rv_kms=float(params.star_telluric_rv_kms),
        )
        sky_density, sky_source = _sky_density(
            params.sky_template,
            config_dir=_config_dir_from_context(self.context),
            grid_um=grid_um,
            full_band=_CoarseBand.from_spectro(spectro),
            full_band_sky_rate_hz=(
                detection_budget.sky_rate_hz / _dispersed_fraction(spectro)
            ),
        )

        channel_builder = _ChannelBuilder(
            band=band,
            grid_um=grid_um,
            densities=densities,
            content_resolving_power=content_resolving_power,
            budget=detection_budget,
            sky_density=sky_density,
        )
        channels = channel_builder.channels(resolving_power, planet_rv_kms)
        telluric_per_channel = channel_builder.telluric_per_channel(resolving_power)

        mf_kwargs: dict[str, Any] = {
            "integration_time_s": float(params.integration_time_s),
            "eps_systematic": eps_systematic,
            "servo_bw_hz": servo_bw_for_ccf_hz,
            "with_fringe_tracking": ccf_with_fringe_tracking,
            "continuum_filter_width_channels": int(
                params.continuum_filter_width_res_elements
            ),
            "telluric_transmission_per_channel": telluric_per_channel,
            "telluric_mask_threshold": float(params.telluric_mask_threshold),
            "leakage_drift_fraction": drift_fraction,
            "leakage_drift_correlation_time_s": drift_tau_s,
        }
        budget = matched_filter_ccf(channels, **mf_kwargs)
        species = _species_budget(
            channel_builder,
            channels,
            resolving_power=resolving_power,
            planet_rv_kms=planet_rv_kms,
            mf_kwargs=mf_kwargs,
        )

        snr_vs_r, snr_vs_r_photon_limited = _snr_vs_r(
            r_scan,
            channel_builder=channel_builder,
            planet_rv_kms=planet_rv_kms,
            mf_kwargs=mf_kwargs,
            headline_resolving_power=resolving_power,
        )
        rv_scan, rv_localization, rv_leak_contamination_value = _ccf_vs_rv(
            params=params,
            planet_rv_kms=planet_rv_kms,
            channels=channels,
            channel_builder=channel_builder,
            resolving_power=resolving_power,
            mf_kwargs=mf_kwargs,
            # The drift's unaveraged amplitude joins eps in quadrature: both
            # scale the same leak spectrum.
            residual_leak_fraction=(
                math.hypot(eps_systematic, drift_fraction)
                if drift_fraction > 0.0
                else eps_systematic
            ),
        )

        component_name = unique_component_name(
            self.type_name,
            state.results.components,
            self.context.instance_id,
        )
        payload = {
            # Whole-planet detection statistic: every structure in the
            # detected planet spectrum counts as signal -- its own molecular
            # lines, the reflected stellar lines, and the telluric imprint.
            "ccf_snr": float(budget.ccf_snr),
            "ccf_snr_photon_limited": float(budget.ccf_snr_photon_limited),
            # Significance of one species' lines alone; NaN without
            # planet_template_without_species. See _species_budget.
            "species_detection_snr": species.snr,
            "species_detection_snr_photon_limited": species.snr_photon_limited,
            "species_signal_counts": species.signal_counts,
            "species_photon_var_counts": species.photon_var_counts,
            "species_systematic_var_counts": species.systematic_var_counts,
            "species_leakage_drift_var_counts": species.drift_var_counts,
            "species_planet_rate_deficit_hz": species.rate_deficit_hz,
            "species_template_weights_per_channel": species.weights,
            "ccf_signal_counts": float(budget.signal_counts),
            "ccf_photon_var_counts": float(budget.photon_var_counts),
            "ccf_systematic_var_counts": float(budget.systematic_var_counts),
            "ccf_leakage_drift_var_counts": float(budget.drift_var_counts),
            "systematic_ccf_leakage": float(budget.systematic_ccf_leakage),
            "ccf_systematic_rejection": _ccf_systematic_rejection(
                budget, channels
            ),
            "self_subtraction_factor": float(budget.self_subtraction_factor),
            "n_effective_channels": float(budget.n_effective_channels),
            # Deprecated alias: the participation ratio counts channels, and a
            # line spans several of them. Kept so existing table/plot consumers
            # keep resolving.
            "n_effective_lines": float(budget.n_effective_channels),
            "n_channels_used": int(budget.n_channels_used),
            "n_channels": int(channels.n_channels),
            "telluric_masked_fraction": _telluric_masked_fraction(
                telluric_per_channel, float(params.telluric_mask_threshold)
            ),
            "ccf_channel_centers_um": channels.channel_centers_um.astype(
                np.float64, copy=True
            ),
            "ccf_channel_edges_um": channels.channel_edges_um.astype(
                np.float64, copy=True
            ),
            "ccf_planet_rate_hz_per_channel": channels.planet_rate_hz.astype(
                np.float64, copy=True
            ),
            "ccf_leak_rate_hz_per_channel": channels.leak_rate_hz.astype(
                np.float64, copy=True
            ),
            "ccf_sky_rate_hz_per_channel": channels.sky_rate_hz.astype(
                np.float64, copy=True
            ),
            # v_i = P_i + L_i + S_sky,i + D_i, the Poisson variance rate the
            # filter divides by. Published because the weights alone do not
            # determine a channel's noise contribution: that is u_i^2 v_i with
            # u = H^T w, NOT w_i^2 v_i. The continuum filter correlates
            # neighbouring channels, so a channel's share depends on its
            # neighbours' weights as well as its own.
            "ccf_variance_rate_hz_per_channel": channels.total_rate_hz().astype(
                np.float64, copy=True
            ),
            "template_weights_per_channel": budget.template_weights.astype(
                np.float64, copy=True
            ),
            # Needed to reproduce the statistic from published fields: the
            # filter runs blockwise on the admitted islands, so w and v alone
            # are not enough. V_ph = t * sum_i u_i^2 v_i with u published here.
            "ccf_admitted_mask_per_channel": budget.admitted_mask.astype(
                bool, copy=True
            ),
            "noise_weights_per_channel": budget.noise_weights.astype(
                np.float64, copy=True
            ),
            "snr_vs_resolving_power": snr_vs_r.astype(np.float64, copy=True),
            "snr_vs_resolving_power_photon_limited": (
                snr_vs_r_photon_limited.astype(np.float64, copy=True)
            ),
            "snr_vs_resolving_power_r": r_scan.astype(np.float64, copy=True),
            "snr_vs_rv": rv_scan.scores.astype(np.float64, copy=True),
            "snr_vs_rv_kms": rv_scan.rv_grid_kms.astype(np.float64, copy=True),
            # What the modeled residual leak does to EVERY trial's score, in
            # the same sigma units as snr_vs_rv. The verdict below is a
            # comparison between this array and the score margin; a projection
            # at the true velocity alone cannot validate an argmax.
            "rv_leak_score_shift_sigma": (
                rv_scan.residual_leak_score_shift.astype(np.float64, copy=True)
            ),
            "rv_scan_margin_sigma": float(rv_localization.margin_sigma),
            "rv_scan_leak_shift_at_truth_sigma": float(
                rv_localization.shift_at_truth_sigma
            ),
            "rv_scan_max_off_truth_leak_shift_sigma": float(
                rv_localization.max_off_truth_shift_sigma
            ),
            "rv_scan_worst_case_margin_sigma": float(
                rv_localization.worst_case_margin_sigma
            ),
            # Named for its scope: the verdict covers the eps_systematic * L
            # residual and nothing else. A static subtraction error, a template
            # mismatch or a detector systematic moves the peak without moving
            # this flag.
            "rv_scan_localization_valid_modeled_leak": bool(
                rv_localization.valid
            ),
            "rv_scan_localization_grade_modeled_leak": rv_localization.grade,
            # |a . L| / |a . P| for the whitened RV filter at the scene
            # velocity. Descriptive only -- NOT the verdict input, which is the
            # grid-wide margin comparison above. NaN when no scan was run.
            "rv_leak_contamination": float(rv_leak_contamination_value),
            # Per admitted island, in ascending wavelength. The global
            # self_subtraction_factor is not an average of these -- it is
            # sum(S_k) / sqrt(sum(V_k) sum(U_k)), which can sit below every
            # island factor; a one-channel island retains nothing at all.
            "ccf_island_channel_counts": budget.island_channel_counts.astype(
                np.int64, copy=True
            ),
            "ccf_island_self_subtraction_factors": (
                budget.island_self_subtraction_factors.astype(
                    np.float64, copy=True
                )
            ),
            "integration_time_for_target_snr_s": _integration_time_for_target_snr_s(
                budget=budget,
                integration_time_s=float(params.integration_time_s),
                target_snr=float(params.target_snr),
                with_fringe_tracking=ccf_with_fringe_tracking,
                static_variance_fraction=static_var_frac,
                fast_servo_bw_hz=fast_bw_hz,
                drift_fraction=drift_fraction,
                drift_tau_s=drift_tau_s,
            ),
            "integration_time_s": float(params.integration_time_s),
            "target_snr": float(params.target_snr),
            "resolving_power_used": float(resolving_power),
            "resolving_power_source": resolving_power_source,
            "analysis_grid_resolving_power": float(r_grid),
            "content_resolving_power": float(content_resolving_power),
            "grid_oversampling": float(params.grid_oversampling),
            "continuum_filter_width_res_elements": int(
                params.continuum_filter_width_res_elements
            ),
            "telluric_mask_threshold": float(params.telluric_mask_threshold),
            "planet_radial_velocity_kms": float(planet_rv_kms),
            "star_telluric_rv_kms": float(params.star_telluric_rv_kms),
            "scene_airmass": float(scene_airmass),
            "telluric_template_airmass": (
                float("nan") if template_airmass is None else template_airmass
            ),
            "telluric_airmass_rescaled": bool(
                airmass_rescale and templates.telluric is not None
            ),
            "sky_density_source": sky_source,
            "leak_normalization": float(densities.leak_normalization),
            "planet_normalization": float(densities.planet_normalization),
            "eps_systematic_used": eps_systematic,
            "servo_bw_hz_used": float(servo_bw_for_ccf_hz),
            "upstream_servo_bw_hz": float(servo_bw_hz),
            "systematic_fast_bandwidth_hz": (
                None if fast_bw_hz is None else float(fast_bw_hz)
            ),
            "systematic_static_variance_fraction": float(static_var_frac),
            "leakage_drift_fraction": drift_fraction,
            "leakage_drift_correlation_time_s": drift_tau_s,
            "with_fringe_tracking": bool(ccf_with_fringe_tracking),
            "systematic_branch_source": systematic_branch_source,
            # What the channels carry and what every SNR above is built from:
            # the sums of the published per-channel rates.
            "ccf_planet_rate_hz_total": float(np.sum(channels.planet_rate_hz)),
            "ccf_leak_rate_hz_total": float(np.sum(channels.leak_rate_hz)),
            "ccf_sky_rate_hz_total": float(np.sum(channels.sky_rate_hz)),
            # The upstream AWG window budget: characterization.spectro's
            # full-band rates scaled by the window's fractional width, with no
            # spectral shape. It is the normalization input, not what the
            # channels receive; on native templates the two differ by the
            # star, albedo, telluric, and sky structure across the band.
            "upstream_window_planet_rate_hz": float(detection_budget.planet_rate_hz),
            "upstream_window_leak_rate_hz": float(detection_budget.leak_rate_hz),
            "upstream_window_sky_rate_hz": float(detection_budget.sky_rate_hz),
            # Deprecated aliases of the three upstream_window_* keys, kept for
            # existing consumers.
            "detected_planet_rate_hz": float(detection_budget.planet_rate_hz),
            "detected_leak_rate_hz": float(detection_budget.leak_rate_hz),
            "sky_rate_hz_total": float(detection_budget.sky_rate_hz),
            "dark_rate_hz_per_channel": float(
                detection_budget.dark_rate_hz_per_channel
            ),
            "detection_budget_source": detection_budget.source,
            "channel_band_coverage_fraction": (
                channel_builder.band_coverage_fraction(resolving_power)
            ),
            "upstream_spectro_component": spectro_name,
            "spectro_solution_accepted": True,
            "invalidity_reason": None,
            "invalidity_detail": None,
            "planet_template_provenance": templates.planet.provenance,
            "star_template_provenance": templates.star.provenance,
            "telluric_template_provenance": (
                templates.telluric.provenance
                if templates.telluric is not None
                else "none (no telluric absorption applied)"
            ),
            "planet_template_without_species_provenance": (
                templates.planet_reference.provenance
                if templates.planet_reference is not None
                else None
            ),
            "planet_template_sha256": _template_sha256(templates.planet.path),
            "star_template_sha256": _template_sha256(templates.star.path),
            "telluric_template_sha256": (
                _template_sha256(templates.telluric.path)
                if templates.telluric is not None
                else None
            ),
            # The coarse upstream arrays this stage interpolated, so a reader
            # can reproduce the densities without re-reading the spectro
            # component. Ordered ascending in wavelength like the band.
            "coarse_wavelength_um": band.wavelength_um.astype(
                np.float64, copy=True
            ),
            "coarse_bin_width_um": band.bin_width_um.astype(np.float64, copy=True),
            "coarse_stellar_rate_hz": band.stellar_rate_hz.astype(
                np.float64, copy=True
            ),
            "coarse_planet_throughput": band.planet_throughput.astype(
                np.float64, copy=True
            ),
            "coarse_leak_fraction": band.leak_fraction.astype(
                np.float64, copy=True
            ),
            "observed_band_um": (
                float(band.lambda_min_um),
                float(band.lambda_max_um),
            ),
            "ccf_model": _CCF_MODEL,
            "snr_vs_resolving_power_model": (
                "matched-filter CCF SNR rebuilt at each resolving power: new "
                "constant-R channel grid, re-convolved and re-channelized "
                "planet/leak/sky densities, dark held fixed per channel so its "
                "band total grows with the channel count, and the continuum "
                "filter held at the headline's physical width (its channel "
                "count scales with R). Capped at the resolving power the "
                "templates and the analysis grid jointly carry. "
                "snr_vs_resolving_power_photon_limited is the same scan with "
                "the null-instability variance off, taken from the same budget "
                "at each point: the photon limit is R dependent and must not be "
                "read off the operating-point scalar. Infeasible R values (not "
                "one whole channel fits the band) record NaN in both arrays."
            ),
            "snr_vs_rv_model": (
                "Unbounded whitened cross-correlation score in sigma-like "
                "units, NOT a bounded correlation coefficient: the generalized "
                "matched filter for the filtered data y = H N under its own "
                "covariance C_y = t H diag(v) H^T, "
                "sqrt(t) * (a(rv) . R_obs) / sqrt(a^T diag(v) a) with "
                "a_i = m_i (T_i(rv) - lambda_k) / v_i and lambda_k the "
                "variance-weighted template mean of ISLAND k -- the closed "
                "form of the C_y-pseudoinverse optimum, since null(H) is "
                "spanned by the island indicator vectors (H is block diagonal "
                "over the maximal runs of admitted channels, so there is one "
                "Lagrange offset per island, not one global constant). Being a "
                "cosine under one inner product, it is maximized where the "
                "template best matches the OBSERVED spectrum, which is the "
                "true radial velocity only when the leak's contribution to the "
                "score is small; a structured leak can move the peak, by "
                "-5.99 at the truth against 9.80 four channels away on the "
                "physics-side counterexample. Read "
                "rv_scan_localization_valid_modeled_leak and the margin fields "
                "before reading the argmax as a velocity. It is a LOCALIZATION diagnostic and is NOT "
                "ccf_snr_photon_limited: whitening undoes the continuum "
                "filter's suppression of smooth leak structure, which the "
                "fixed-template detection statistic keeps on purpose. The two "
                "are not comparable in either direction and neither bounds the "
                "other -- a planet flat in total against its leak scores 1e-15 "
                "here while detection reads 0.258."
            ),
            "rv_scan_localization_model": (
                "Verdict on whether the RV scan's argmax survives the leak "
                "this stage models, evaluated over the WHOLE grid rather than "
                "at one trial. The scan is rerun with a residual leak of "
                "eps_systematic * L -- the part of the leak a bright-port mean "
                "subtraction cannot remove, taken static with no averaging "
                "credit, the same amplitude charged as V_sys -- and each "
                "trial's score shift is recorded in sigma "
                "(rv_leak_score_shift_sigma). The comparison is then between "
                "two quantities in the same units: rv_scan_margin_sigma, the "
                "truth's score over its best competitor, against "
                "rv_scan_leak_shift_at_truth_sigma + "
                "rv_scan_max_off_truth_leak_shift_sigma, the worst alignment "
                "of that residual (truth pushed down, a competitor pushed up). "
                "rv_scan_worst_case_margin_sigma is the margin that survives "
                "the residual applied coherently with either sign (every trial "
                "moves together), which is never below margin minus the two "
                "shifts. Grades: "
                "'reliable' when the worst case still peaks at the truth, "
                "'marginal' when the unperturbed scan does but the residual "
                "could overturn it, 'unreliable' when the peak is already "
                "elsewhere, 'not evaluated' with no scan. No dimensionless cut "
                "is involved -- the criterion is a comparison of two sigma "
                "quantities -- but the SCOPE is narrow and the key names say "
                "so: only the modeled eps_systematic * L residual is covered "
                "(with leakage_drift_fraction added in quadrature when set). "
                "An independent static subtraction error, a template mismatch "
                "or a detector systematic moves the peak with eps_systematic = "
                "0 and grades clean here. A truth-only projection would be "
                "worse still: a leak can be far better aligned with the "
                "filter a few trials away than with the filter at the true "
                "velocity, and on the physics-side probe that ratio (0.061 "
                "sigma at the truth against 1.343 sigma four channels away) "
                "moves the argmax while the truth-only ratio, 31.4 raw and "
                "0.031 after the eps scaling, cleared the cut that verdict "
                "used. "
                "rv_leak_contamination is that truth-only ratio, kept as a "
                "descriptive scalar and deliberately not used as the verdict."
            ),
            "source_model": (
                "nullsim characterization.hdc_ccf: nullsim.physics.hdc "
                "matched-filter CCF over nullsim.physics.spectra templates "
                "(packaged snapshots by name, or user CSVs by path -- see the "
                "per-template provenance strings for what was actually used), "
                "driven by the upstream characterization.spectro "
                "per-wavelength budgets and its spectrograph detection budget."
            ),
        }
        results = state.results.add_component(component_name, payload)
        return replace(state, results=results)

    def external_dependencies(self) -> list[ExternalDependency]:
        """Declare every template CSV whose bytes affect the result.

        Copies the ``calibration.floor_lookup`` pattern: precompute the
        SHA-256 so the manifest carries a stable fingerprint, and fall back to
        a path-only declaration when the file cannot be read (``apply`` will
        surface the same error with a better message).

        ``star_template = None`` resolves from ``scene.star_spectral_type``,
        which is not visible here, so all three packaged stellar snapshots are
        declared as candidates rather than leaving the run hash blind to them.
        """

        params = self.params_model
        config_dir = _config_dir_from_context(self.context)
        entries: list[tuple[str, Path]] = [
            (
                "planet_template",
                _resolve_template_path(params.planet_template, config_dir),
            )
        ]
        if params.star_template is not None:
            entries.append(
                (
                    "star_template",
                    _resolve_template_path(params.star_template, config_dir),
                )
            )
        else:
            for key in sorted(_STELLAR_TEMPLATE_BY_TYPE.values()):
                entries.append(
                    (
                        f"star_template_candidate_{key}",
                        packaged_spectrum_path(key),
                    )
                )
        telluric = _normalized_optional_template(params.telluric_template)
        if telluric is not None:
            entries.append(
                ("telluric_template", _resolve_template_path(telluric, config_dir))
            )
        for role in ("planet_template_without_species", "sky_template"):
            name = _normalized_optional_template(getattr(params, role))
            if name is not None:
                entries.append((role, _resolve_template_path(name, config_dir)))

        dependencies: list[ExternalDependency] = []
        for role, path in entries:
            source = f"characterization.hdc_ccf.{role}"
            digest = _template_sha256(path)
            if digest is None:
                dependencies.append(ExternalDependency(source=source, path=path))
                continue
            dependencies.append(
                ExternalDependency(source=source, path=path, content_hash=digest)
            )
        return dependencies


_CCF_MODEL = (
    "Photon-weighted cross-correlation after Wang, Mawet, Ruane, Hu & Benneke "
    "2017, AJ 153, 183 ('Observing Exoplanets with High Dispersion "
    "Coronagraphy. I.'). This is an after-the-fact analysis gain: it digs "
    "planets out of the noise at fixed nuller performance, changing no null "
    "depth, throughput, or photon rate published upstream by "
    "characterization.spectro. Planet spectrum = contrast x stellar flux x "
    "chip planet throughput x planet-to-star coupling ratio "
    "(spectro_planet_to_star_ratio_per_wavelength) x albedo x telluric shape, "
    "Doppler shifted as a whole by star_telluric_rv_kms + "
    "scene.planet_radial_velocity_kms against the tellurics; leaked "
    "starlight = leak fraction (static leak + realized floor) x stellar flux "
    "x telluric shape, shifted by star_telluric_rv_kms. On the R = 30000 "
    "templates both are renormalized so their "
    "band integrals equal the DETECTED band totals behind the spectrograph "
    "(see detection_budget_source); on native-content templates they are "
    "normalized at fixed intrinsic brightness instead, so a featureless "
    "source reproduces those totals and telluric absorption of shifted lines "
    "removes real photons. Then continuum filtered by a linear "
    "boxcar high-pass (identity minus a normalized boxcar smoother, applied "
    "blockwise on each contiguous run of admitted channels so it never bridges "
    "a telluric gap) before the template-weighted sum. Telluric absorption "
    "enters as a "
    "unit-band-mean SHAPE, not an absolute transmission, because the upstream "
    "rates already carry a band-averaged atmospheric transmission from "
    "atmosphere.kolmogorov; the template supplies only the line structure that "
    "the single upstream scalar cannot. That is an ASSUMPTION about the "
    "upstream pipeline which this stage cannot verify: atmosphere.kolmogorov "
    "no-ops when atmospheric_transmission is None, so a config that never set "
    "it gets telluric line structure riding on an unattenuated continuum. "
    "The absolute (unnormalized) transmission is what the telluric channel "
    "mask thresholds on. "
    "ccf_systematic_rejection = |sum_i w_i Ltilde_i| / sum_i |w_i| L_i is the "
    "fraction of the leak that SURVIVES continuum filtering into the "
    "statistic: filtered leak projection over the total unfiltered leak the "
    "same matched-filter weights touch, so the arbitrary weight normalization "
    "cancels and the ratio is non-negative and in practice well below 1. Small "
    "means the leak's spectral structure is nearly orthogonal to the planet "
    "template, which is where the HDC systematic gain comes from -- the "
    "null-instability amplitude eps_systematic multiplies that surviving "
    "projection rather than the whole band leak. Do not read it as a ratio to "
    "the raw dark-port leak rate: that earlier definition scaled with the "
    "weight normalization and could go negative. "
    "ccf_snr is a whole-planet detection statistic (reflected stellar lines "
    "and telluric imprint included); species_detection_snr is the matched "
    "filter for the planet with one species against the same planet without "
    "it, at one intrinsic normalization, through the same filter, mask, and "
    "variances: the achieved significance of the cross correlation weighted "
    "H dP / v, not the optimal generalized-least-squares filter, so it is "
    "conservative."
)


_REJECTED_NAN_KEYS: tuple[str, ...] = (
    "ccf_snr",
    "ccf_snr_photon_limited",
    "ccf_signal_counts",
    "ccf_photon_var_counts",
    "ccf_systematic_var_counts",
    "ccf_leakage_drift_var_counts",
    "systematic_ccf_leakage",
    "ccf_systematic_rejection",
    "self_subtraction_factor",
    "n_effective_channels",
    "n_effective_lines",
    "rv_leak_contamination",
    "rv_scan_margin_sigma",
    "rv_scan_leak_shift_at_truth_sigma",
    "rv_scan_max_off_truth_leak_shift_sigma",
    "rv_scan_worst_case_margin_sigma",
    "telluric_masked_fraction",
    "integration_time_for_target_snr_s",
    "resolving_power_used",
    "detected_planet_rate_hz",
    "detected_leak_rate_hz",
    "sky_rate_hz_total",
    "dark_rate_hz_per_channel",
    "leak_normalization",
    "planet_normalization",
    "channel_band_coverage_fraction",
    "species_detection_snr",
    "species_detection_snr_photon_limited",
    "species_signal_counts",
    "species_photon_var_counts",
    "species_systematic_var_counts",
    "species_leakage_drift_var_counts",
    "species_planet_rate_deficit_hz",
    "ccf_planet_rate_hz_total",
    "ccf_leak_rate_hz_total",
    "ccf_sky_rate_hz_total",
    "upstream_window_planet_rate_hz",
    "upstream_window_leak_rate_hz",
    "upstream_window_sky_rate_hz",
)

# Every array key an accepted payload publishes, with the dtype it publishes it
# in. A consumer must not have to know whether the optimizer succeeded to know
# what keys exist: the schema is the same either way, and rejection empties the
# arrays rather than dropping them. A behavioral test compares the two key sets.
_REJECTED_EMPTY_ARRAY_KEYS: dict[str, np.dtype[Any]] = {
    "ccf_channel_centers_um": np.dtype(np.float64),
    "ccf_channel_edges_um": np.dtype(np.float64),
    "ccf_planet_rate_hz_per_channel": np.dtype(np.float64),
    "ccf_leak_rate_hz_per_channel": np.dtype(np.float64),
    "ccf_sky_rate_hz_per_channel": np.dtype(np.float64),
    "ccf_variance_rate_hz_per_channel": np.dtype(np.float64),
    "template_weights_per_channel": np.dtype(np.float64),
    "species_template_weights_per_channel": np.dtype(np.float64),
    "ccf_admitted_mask_per_channel": np.dtype(bool),
    "noise_weights_per_channel": np.dtype(np.float64),
    "ccf_island_channel_counts": np.dtype(np.int64),
    "ccf_island_self_subtraction_factors": np.dtype(np.float64),
    "snr_vs_resolving_power": np.dtype(np.float64),
    "snr_vs_resolving_power_photon_limited": np.dtype(np.float64),
    "snr_vs_resolving_power_r": np.dtype(np.float64),
    "snr_vs_rv": np.dtype(np.float64),
    "snr_vs_rv_kms": np.dtype(np.float64),
    "rv_leak_score_shift_sigma": np.dtype(np.float64),
    "coarse_wavelength_um": np.dtype(np.float64),
    "coarse_bin_width_um": np.dtype(np.float64),
    "coarse_stellar_rate_hz": np.dtype(np.float64),
    "coarse_planet_throughput": np.dtype(np.float64),
    "coarse_leak_fraction": np.dtype(np.float64),
}


def _rejected_payload(
    spectro_name: str, acceptance: SpectroAcceptance
) -> dict[str, Any]:
    """The payload published when the upstream spectro solution is unusable.

    Every metric is NaN and every spectrum is empty, so a consumer that plots
    or tabulates the payload without checking ``spectro_solution_accepted``
    gets a visible hole rather than a number. ``invalidity_reason`` is one of
    the machine-readable codes in
    ``nullsim.stages.characterization.acceptance``.
    """

    payload: dict[str, Any] = {
        key: float("nan") for key in _REJECTED_NAN_KEYS
    }
    payload.update(
        {
            key: np.empty(0, dtype=dtype)
            for key, dtype in _REJECTED_EMPTY_ARRAY_KEYS.items()
        }
    )
    payload.update(
        {
            "n_channels": 0,
            "n_channels_used": 0,
            "rv_scan_localization_valid_modeled_leak": False,
            "rv_scan_localization_grade_modeled_leak": "not evaluated",
            "upstream_spectro_component": spectro_name,
            "spectro_solution_accepted": False,
            "invalidity_reason": acceptance.reason,
            "invalidity_detail": acceptance.detail,
            "source_model": (
                "nullsim characterization.hdc_ccf: NOT EVALUATED. The upstream "
                f"characterization.spectro component {spectro_name!r} was "
                "rejected by the shared acceptance predicate "
                "(nullsim.stages.characterization.acceptance) because "
                f"{acceptance.detail}. Every CCF quantity here is NaN on "
                "purpose: the cross-correlation is built entirely from that "
                "solution's throughput, leakage, and photon budgets, so any "
                "finite value would describe a retune the pipeline never "
                "accepted. See invalidity_reason for the machine-readable code."
            ),
        }
    )
    return payload


class _CoarseBand:
    """The upstream detector wavelength grid and its band edges, in microns."""

    __slots__ = (
        "wavelength_um",
        "bin_width_um",
        "lambda_min_um",
        "lambda_max_um",
        "stellar_rate_hz",
        "planet_throughput",
        "leak_fraction",
    )

    def __init__(
        self,
        *,
        wavelength_um: NDArray[np.float64],
        bin_width_um: NDArray[np.float64],
        stellar_rate_hz: NDArray[np.float64],
        planet_throughput: NDArray[np.float64],
        leak_fraction: NDArray[np.float64],
    ) -> None:
        self.wavelength_um = wavelength_um
        self.bin_width_um = bin_width_um
        self.stellar_rate_hz = stellar_rate_hz
        self.planet_throughput = planet_throughput
        self.leak_fraction = leak_fraction
        self.lambda_min_um = float(wavelength_um[0] - 0.5 * bin_width_um[0])
        self.lambda_max_um = float(wavelength_um[-1] + 0.5 * bin_width_um[-1])

    def restricted_to(
        self, observed_band_um: tuple[float, float] | None
    ) -> _CoarseBand:
        """Narrow the observed limits to a spectrograph's dispersed span.

        The coarse arrays are untouched -- they are still the interpolation
        source over the full detector grid -- but every band-limited operation
        (the density window, the shape normalizations, the analysis grid, and
        the channel edges) now works over the intersection with what the
        spectrograph actually disperses onto the detector.
        """

        if observed_band_um is None:
            return self
        lo = max(self.lambda_min_um, float(observed_band_um[0]))
        hi = min(self.lambda_max_um, float(observed_band_um[1]))
        if not hi > lo:
            raise ValueError(
                "characterization.hdc_ccf: the spectrograph's dispersed span "
                f"[{observed_band_um[0]:.4g}, {observed_band_um[1]:.4g}] um does "
                f"not overlap the detector band [{self.lambda_min_um:.4g}, "
                f"{self.lambda_max_um:.4g}] um."
            )
        narrowed = _CoarseBand(
            wavelength_um=self.wavelength_um,
            bin_width_um=self.bin_width_um,
            stellar_rate_hz=self.stellar_rate_hz,
            planet_throughput=self.planet_throughput,
            leak_fraction=self.leak_fraction,
        )
        narrowed.lambda_min_um = lo
        narrowed.lambda_max_um = hi
        return narrowed

    @classmethod
    def from_spectro(cls, spectro: dict[str, Any]) -> _CoarseBand:
        wavelength_um = (
            np.asarray(spectro["wavelengths_m"], dtype=np.float64) * 1.0e6
        )
        if wavelength_um.ndim != 1 or wavelength_um.size < 2:
            raise ValueError(
                "characterization.hdc_ccf requires an upstream "
                "characterization.spectro wavelength grid with at least two "
                "bins; a single-bin band carries no spectral information."
            )
        order = np.argsort(wavelength_um)
        wavelength_um = wavelength_um[order]

        def column(key: str) -> NDArray[np.float64]:
            values = np.asarray(spectro[key], dtype=np.float64)
            if values.shape != wavelength_um.shape:
                raise ValueError(
                    f"characterization.hdc_ccf: spectro payload {key!r} has "
                    f"shape {values.shape}; expected {wavelength_um.shape} to "
                    "match the wavelength grid."
                )
            return values[order]

        edges = np.empty(wavelength_um.size + 1, dtype=np.float64)
        edges[1:-1] = 0.5 * (wavelength_um[:-1] + wavelength_um[1:])
        edges[0] = wavelength_um[0] - 0.5 * (wavelength_um[1] - wavelength_um[0])
        edges[-1] = wavelength_um[-1] + 0.5 * (
            wavelength_um[-1] - wavelength_um[-2]
        )

        # The retuned-chip static leak already folds in the finite stellar disk
        # (see spectro._static_spectro_leak_fraction); the realized dynamic
        # floor is the scalar added on top, exactly as spectro forms
        # spectro_leak_fraction.
        leak_fraction = column("spectro_static_leak_fraction_per_wavelength") + float(
            spectro.get("realized_spectro_floor", 0.0)
        )
        planet_throughput = column("spectro_planet_throughput_per_wavelength")
        ratio_key = "spectro_planet_to_star_ratio_per_wavelength"
        if ratio_key in spectro:
            planet_throughput = planet_throughput * column(ratio_key)

        return cls(
            wavelength_um=wavelength_um,
            bin_width_um=np.diff(edges),
            stellar_rate_hz=column("detected_stellar_rate_by_wavelength_hz"),
            planet_throughput=planet_throughput,
            leak_fraction=np.clip(leak_fraction, 0.0, None),
        )


class _Template:
    """A band-cropped template resampled onto an exact constant-R grid.

    The packaged CSVs store their constant-R grids to ten significant digits,
    which is not log-uniform enough for `convolve_to_resolving_power`'s 1e-6
    check. Re-laying the samples on an exact `constant_r_grid` of the same
    spacing fixes that without changing the content.
    """

    __slots__ = (
        "spectrum",
        "spectral_resolving_power",
        "grid_resolving_power",
        "path",
    )

    def __init__(
        self,
        *,
        spectrum: TemplateSpectrum,
        spectral_resolving_power: float,
        grid_resolving_power: float,
        path: Path,
    ) -> None:
        self.spectrum = spectrum
        self.spectral_resolving_power = spectral_resolving_power
        self.grid_resolving_power = grid_resolving_power
        self.path = path

    @property
    def native(self) -> bool:
        """The snapshot carries native line content (``line_content: native``)."""

        return "line_content: native" in self.spectrum.provenance

    def as_energy_flux_shape(self) -> _Template:
        """Divide out the photon-flux lambda factor: F_lambda * lambda -> F_lambda.

        See the call site in `_Templates.load` for why the stellar template has
        to be an energy-flux shape rather than the photon-flux shape the
        snapshots store.
        """

        spectrum = self.spectrum
        return _Template(
            spectrum=TemplateSpectrum(
                wavelength_um=spectrum.wavelength_um,
                values=spectrum.values / spectrum.wavelength_um,
                kind=spectrum.kind,
                provenance=(
                    f"{spectrum.provenance}; converted from the stored "
                    "photon-flux shape (F_lambda * lambda) to an energy-flux "
                    "shape (F_lambda) by characterization.hdc_ccf"
                ),
            ),
            spectral_resolving_power=self.spectral_resolving_power,
            grid_resolving_power=self.grid_resolving_power,
            path=self.path,
        )

    @property
    def provenance(self) -> str:
        return self.spectrum.provenance

    @property
    def content_resolving_power(self) -> float:
        """Resolution the samples actually carry (content or sampling limited)."""

        return min(self.spectral_resolving_power, self.grid_resolving_power)


class _Templates:
    """The loaded planet / star / telluric templates, cropped to the band.

    ``planet_reference`` is the optional same planet without one species
    (``planet_template_without_species``), normalized with the planet.
    """

    __slots__ = ("planet", "star", "telluric", "planet_reference", "resolving_powers")

    def __init__(
        self,
        *,
        planet: _Template,
        star: _Template,
        telluric: _Template | None,
        planet_reference: _Template | None = None,
    ) -> None:
        self.planet = planet
        self.star = star
        self.telluric = telluric
        self.planet_reference = planet_reference
        self.resolving_powers = {
            "planet": planet.content_resolving_power,
            "star": star.content_resolving_power,
            "telluric": (
                telluric.content_resolving_power
                if telluric is not None
                else math.inf
            ),
        }
        if planet_reference is not None:
            self.resolving_powers["planet_reference"] = (
                planet_reference.content_resolving_power
            )

    @classmethod
    def load(
        cls,
        *,
        params: HdcCcfStage.Params,
        state: SimulationState,
        config_dir: Path | None,
        lambda_min_um: float,
        lambda_max_um: float,
        max_shift_kms: float,
    ) -> _Templates:
        # Doppler shifting moves the grid by rv/c; crop with that margin plus
        # a little slack so no interpolation ever runs off the template.
        margin = 1.0e-3 + abs(max_shift_kms) / 299792.458
        lo = lambda_min_um * (1.0 - margin)
        hi = lambda_max_um * (1.0 + margin)

        star_name = params.star_template
        if star_name is None:
            star_name = _star_template_name(state.scene.star_spectral_type)
        telluric_name = _normalized_optional_template(params.telluric_template)

        planet = _load_cropped(
            params.planet_template, "albedo", config_dir, lo, hi, "planet"
        )
        # performance.hdc shares this loader with its own Params model.
        reference_name = _normalized_optional_template(
            getattr(params, "planet_template_without_species", None)
        )
        planet_reference = (
            _load_cropped(reference_name, "albedo", config_dir, lo, hi, "planet_reference")
            if reference_name is not None
            else None
        )
        # The packaged PHOENIX snapshots store a PHOTON-flux shape, F_lambda *
        # lambda (scripts/generate_hdc_spectra.py drops h c). The coarse
        # detected rates this shape multiplies are ALREADY photon rates, and
        # they already carry the photon-rate lambda tilt: photometry's
        # zero-point model is flat in F_lambda across a band, so
        # photon_rate_per_m2_per_bin gives a rate density proportional to
        # lambda * F_flat. Multiplying that by a photon-flux shape would apply
        # the lambda tilt twice and give lambda^2 * F_lambda -- a ~13% spurious
        # slope across J. Convert the template to an ENERGY-flux shape here, so
        # coarse (proportional to lambda * F_flat) times a normalized F_lambda
        # shape lands on lambda * F_lambda, which is the photon rate density of
        # the actual stellar spectrum.
        star = _load_cropped(
            star_name, "stellar_flux", config_dir, lo, hi, "star"
        ).as_energy_flux_shape()
        telluric = (
            _load_cropped(
                telluric_name, "transmission", config_dir, lo, hi, "telluric"
            )
            if telluric_name is not None
            else None
        )
        return cls(
            planet=planet,
            star=star,
            telluric=telluric,
            planet_reference=planet_reference,
        )

    def _all(self) -> tuple[_Template, ...]:
        return tuple(
            t
            for t in (self.planet, self.star, self.telluric, self.planet_reference)
            if t is not None
        )

    def telluric_airmass(self) -> float | None:
        """Airmass the telluric template was computed at (``skycalc_airmass``)."""

        if self.telluric is None:
            return None
        return provenance_number(self.telluric.provenance, "skycalc_airmass")

    def with_telluric_airmass(self, airmass: float) -> _Templates:
        """Beer-Lambert rescale of the telluric template to ``airmass``."""

        telluric = self.telluric
        source = self.telluric_airmass()
        if telluric is None or source is None:
            raise ValueError(
                "characterization.hdc_ccf: telluric_airmass_rescale needs a "
                "telluric template whose header states skycalc_airmass; "
                f"{getattr(telluric, 'path', None)} does not. Set "
                "telluric_airmass_rescale = false to use it as is."
            )
        spectrum = telluric.spectrum
        rescaled = _Template(
            spectrum=TemplateSpectrum(
                wavelength_um=spectrum.wavelength_um,
                values=rescale_transmission_airmass(spectrum.values, source, airmass),
                kind=spectrum.kind,
                provenance=(
                    f"{spectrum.provenance}; rescaled by characterization.hdc_ccf "
                    f"from airmass {source:g} to the scene's {airmass:.4g} "
                    "(T ** (X_scene / X_template))"
                ),
            ),
            spectral_resolving_power=telluric.spectral_resolving_power,
            grid_resolving_power=telluric.grid_resolving_power,
            path=telluric.path,
        )
        return _Templates(
            planet=self.planet,
            star=self.star,
            telluric=rescaled,
            planet_reference=self.planet_reference,
        )

    def content_resolving_power(self, r_grid: float) -> float:
        """Resolving power the analysis grid actually carries after sampling."""

        return min(min(self.resolving_powers.values()), float(r_grid))

    @property
    def native(self) -> bool:
        """Every template present carries native line content."""

        return all(t.native for t in self._all())

    @property
    def min_grid_resolving_power(self) -> float:
        return min(t.grid_resolving_power for t in self._all())


class _RateDensities:
    """Planet and leak photon-rate densities (Hz/um) on the analysis grid."""

    __slots__ = (
        "grid_um",
        "telluric_transmission",
        "telluric_shape",
        "has_telluric",
        "leak_density",
        "leak_normalization",
        "planet_normalization",
        "_planet_density_at_rv",
        "_reference_density_at_rv",
    )

    def __init__(
        self,
        *,
        grid_um: NDArray[np.float64],
        telluric_transmission: NDArray[np.float64],
        telluric_shape: NDArray[np.float64],
        has_telluric: bool,
        leak_density: NDArray[np.float64],
        leak_normalization: float,
        planet_normalization: float,
        planet_density_at_rv: Any,
        reference_density_at_rv: Any = None,
    ) -> None:
        self.grid_um = grid_um
        # Absolute transmission in [0, 1]: what the telluric mask thresholds on.
        self.telluric_transmission = telluric_transmission
        # The same curve divided by its band mean: what multiplies the rate
        # densities, so it adds line structure without re-applying the
        # broadband loss the upstream throughput already carries.
        self.telluric_shape = telluric_shape
        self.has_telluric = has_telluric
        self.leak_density = leak_density
        self.leak_normalization = leak_normalization
        self.planet_normalization = planet_normalization
        self._planet_density_at_rv = planet_density_at_rv
        self._reference_density_at_rv = reference_density_at_rv

    @property
    def has_reference(self) -> bool:
        return self._reference_density_at_rv is not None

    def planet_density(
        self, rv_kms: float, *, reference: bool = False
    ) -> NDArray[np.float64]:
        """Planet rate density (Hz/um) with the whole spectrum shifted by rv.

        ``reference`` selects the planet without the species under test, at
        the same intrinsic normalization.
        """

        if reference:
            return self._reference_density_at_rv(rv_kms)
        return self._planet_density_at_rv(rv_kms)

    @classmethod
    def build(
        cls,
        *,
        band: _CoarseBand,
        grid_um: NDArray[np.float64],
        templates: _Templates,
        r_grid: float,
        planet_contrast: float,
        planet_signal_rate_hz: float,
        leakage_rate_hz: float,
        planet_rv_kms: float,
        star_rv_kms: float = 0.0,
    ) -> _RateDensities:
        # Coarse detector budgets, interpolated and then windowed to the band:
        # outside the detector band there is no flux, and a hard window keeps
        # the band integrals equal to the published totals.
        in_band = (grid_um >= band.lambda_min_um) & (grid_um <= band.lambda_max_um)
        stellar_density = np.where(
            in_band,
            np.interp(
                grid_um,
                band.wavelength_um,
                band.stellar_rate_hz / band.bin_width_um,
            ),
            0.0,
        )
        throughput = np.interp(grid_um, band.wavelength_um, band.planet_throughput)
        leak_fraction = np.interp(grid_um, band.wavelength_um, band.leak_fraction)

        coarse_density = np.where(
            in_band,
            np.interp(
                grid_um,
                band.wavelength_um,
                band.stellar_rate_hz / band.bin_width_um,
            ),
            0.0,
        )

        # Every template is degraded to the LOWEST content resolving power
        # before the products below are formed, so the product carries one
        # line-spread function and `_ChannelBuilder._channelize` can broaden it
        # from that R. Broadening each template to a different R and
        # multiplying would leave the sharper ones' lines unbroadened whenever
        # the instrument R reaches the coarsest template (review row 51).
        r_content = templates.content_resolving_power(r_grid)
        # Native templates are laid on the grid at their own resolution; the
        # products below are formed there, and _ChannelBuilder applies the
        # instrument profile from r_content to the product.
        r_shape = math.inf if templates.native else r_content
        if templates.native:
            return cls._build_native(
                grid_um=grid_um,
                templates=templates,
                coarse_density=coarse_density,
                throughput=throughput,
                leak_fraction=leak_fraction,
                planet_contrast=planet_contrast,
                planet_signal_rate_hz=planet_signal_rate_hz,
                leakage_rate_hz=leakage_rate_hz,
                star_rv_kms=star_rv_kms,
            )
        star_shape = _shape_on_grid(templates.star, grid_um, r_shape, star_rv_kms)
        star_norm = _weighted_mean(star_shape, coarse_density, grid_um)
        star_shape = star_shape / star_norm
        stellar_density = coarse_density * star_shape

        # Atmospheric transmission enters this stage twice over, and the two
        # roles need different normalizations.
        #
        # The broadband loss is ALREADY in the upstream rates:
        # ``atmosphere.kolmogorov`` folds a band-averaged transmission into
        # ``throughput.transmission_fraction``, which
        # ``spectro._detected_stellar_rate_by_wavelength_hz`` multiplies into
        # ``detected_stellar_rate_by_wavelength_hz`` -- and therefore into the
        # published ``planet_signal_rate_hz`` and ``leakage_rate_hz``. What the
        # upstream factor does NOT carry is line structure: it is one scalar
        # broadcast to every wavelength bin. So the template contributes only
        # the structure, as a shape normalized to unit band mean, multiplied in
        # BEFORE renormalization. The band totals stay equal to the published
        # detected rates, the normalization factors stay a truthful audit of
        # the interpolation, and the broadband transmission is not counted
        # twice.
        #
        # The mask, by contrast, thresholds on ABSOLUTE transmission, so it
        # keeps the raw curve.
        telluric_transmission = (
            np.clip(_shape_on_grid(templates.telluric, grid_um, r_shape, 0.0), 0.0, 1.0)
            if templates.telluric is not None
            else np.ones_like(grid_um)
        )
        if templates.telluric is not None:
            telluric_shape = telluric_transmission / _weighted_mean(
                telluric_transmission, stellar_density, grid_um
            )
        else:
            telluric_shape = np.ones_like(grid_um)

        leak_density_raw = stellar_density * leak_fraction * telluric_shape
        leak_normalization = _normalization(
            leakage_rate_hz, leak_density_raw, grid_um
        )
        leak_density = leak_density_raw * leak_normalization

        albedo_rest = _shape_on_grid(templates.planet, grid_um, r_shape, 0.0)
        # Weight the albedo by everything it actually multiplies, telluric shape
        # included. For an Earth analogue seen through Earth's atmosphere the
        # albedo dips and the telluric dips are the same molecules, so leaving
        # the telluric out of these weights would leave a real ~10% correlation
        # for the renormalization to absorb -- and the published normalization
        # factor is supposed to audit interpolation error, not shape overlap.
        albedo_norm = _weighted_mean(
            albedo_rest, stellar_density * throughput * telluric_shape, grid_um
        )

        def planet_density_raw(rv_kms: float) -> NDArray[np.float64]:
            # rv_kms is the planet relative to the star; the star itself sits
            # at star_rv_kms in the telluric frame.
            total_rv = star_rv_kms + rv_kms
            albedo = _shape_on_grid(templates.planet, grid_um, r_shape, total_rv)
            star_rv = (
                star_shape
                if rv_kms == 0.0
                else _shape_on_grid(templates.star, grid_um, r_shape, total_rv)
                / star_norm
            )
            return (
                planet_contrast
                * coarse_density
                * star_rv
                * throughput
                * albedo
                / albedo_norm
                * telluric_shape
            )

        planet_normalization = _normalization(
            planet_signal_rate_hz, planet_density_raw(planet_rv_kms), grid_um
        )

        def planet_density(rv_kms: float) -> NDArray[np.float64]:
            return planet_density_raw(rv_kms) * planet_normalization

        return cls(
            grid_um=grid_um,
            telluric_transmission=telluric_transmission,
            telluric_shape=telluric_shape,
            has_telluric=templates.telluric is not None,
            leak_density=leak_density,
            leak_normalization=leak_normalization,
            planet_normalization=planet_normalization,
            planet_density_at_rv=planet_density,
        )

    @classmethod
    def _build_native(
        cls,
        *,
        grid_um: NDArray[np.float64],
        templates: _Templates,
        coarse_density: NDArray[np.float64],
        throughput: NDArray[np.float64],
        leak_fraction: NDArray[np.float64],
        planet_contrast: float,
        planet_signal_rate_hz: float,
        leakage_rate_hz: float,
        star_rv_kms: float,
    ) -> _RateDensities:
        """Densities at fixed intrinsic brightness, for native-content templates.

        Each component is ``K F(lambda) s(lambda) T(lambda)``: ``F`` its
        featureless upstream density (coarse stellar rate times the chip's
        leak fraction or planet throughput and contrast), ``s`` its intrinsic
        spectral shape, ``T`` the absolute telluric transmission. ``K`` is
        fixed by one condition: a featureless source (``s = 1``) reproduces
        the upstream rate, ``K = rate / int F T dlambda``. The upstream rates
        carry the atmosphere stage's band-mean transmission, and ``K``
        replaces that scalar with ``T(lambda)`` instead of applying both.
        Structure in ``s T`` then changes the detected rate as it physically
        would: a planet line Doppler shifted into a saturated telluric core
        loses its photons, so ``K`` does not depend on any velocity and
        epochs share one intrinsic brightness.

        Intrinsic shapes are normalized in the rest frame and never against
        the telluric: the star to unit band mean (its photometric magnitude
        fixes the band integral), the albedo to unit mean over the reflected
        stellar light (the scene contrast is the band-integrated intrinsic
        contrast). The planet without the species under test shares the
        planet's albedo normalization, so the pair differs only by that
        species' lines.
        """

        telluric_transmission = (
            np.clip(_shape_on_grid(templates.telluric, grid_um, math.inf, 0.0), 0.0, 1.0)
            if templates.telluric is not None
            else np.ones_like(grid_um)
        )
        star_rest = _shape_on_grid(templates.star, grid_um, math.inf, 0.0)
        star_norm = _weighted_mean(star_rest, coarse_density, grid_um)
        star_rest = star_rest / star_norm

        def star_at(rv_kms: float) -> NDArray[np.float64]:
            if rv_kms == 0.0:
                return star_rest
            return _shape_on_grid(templates.star, grid_um, math.inf, rv_kms) / star_norm

        leak_featureless = coarse_density * leak_fraction
        leak_normalization = _normalization(
            leakage_rate_hz, leak_featureless * telluric_transmission, grid_um
        )
        leak_density = (
            leak_normalization
            * leak_featureless
            * star_at(star_rv_kms)
            * telluric_transmission
        )

        planet_featureless = planet_contrast * coarse_density * throughput
        planet_normalization = _normalization(
            planet_signal_rate_hz, planet_featureless * telluric_transmission, grid_um
        )
        albedo_norm = _weighted_mean(
            _shape_on_grid(templates.planet, grid_um, math.inf, 0.0),
            planet_featureless * star_rest,
            grid_um,
        )

        def density_for(template: _Template) -> Any:
            def density(rv_kms: float) -> NDArray[np.float64]:
                total_rv = star_rv_kms + rv_kms
                albedo = _shape_on_grid(template, grid_um, math.inf, total_rv)
                return (
                    planet_normalization
                    * planet_featureless
                    * star_at(total_rv)
                    * albedo
                    / albedo_norm
                    * telluric_transmission
                )

            return density

        # Published for reference only on this path: the curve normalized by
        # its featureless-weighted band mean.
        telluric_shape = telluric_transmission / _weighted_mean(
            telluric_transmission, coarse_density, grid_um
        )
        return cls(
            grid_um=grid_um,
            telluric_transmission=telluric_transmission,
            telluric_shape=telluric_shape,
            has_telluric=templates.telluric is not None,
            leak_density=leak_density,
            leak_normalization=leak_normalization,
            planet_normalization=planet_normalization,
            planet_density_at_rv=density_for(templates.planet),
            reference_density_at_rv=(
                density_for(templates.planet_reference)
                if templates.planet_reference is not None
                else None
            ),
        )


class _ChannelBuilder:
    """Turns the analysis-grid densities into `ChannelSpectra` at any R."""

    __slots__ = (
        "band",
        "grid_um",
        "densities",
        "content_resolving_power",
        "budget",
        "sky_density",
    )

    def __init__(
        self,
        *,
        band: _CoarseBand,
        grid_um: NDArray[np.float64],
        densities: _RateDensities,
        content_resolving_power: float,
        budget: _DetectionBudget,
        sky_density: NDArray[np.float64] | None = None,
    ) -> None:
        self.band = band
        self.grid_um = grid_um
        self.densities = densities
        self.content_resolving_power = content_resolving_power
        self.budget = budget
        # Sky is carried as a rate DENSITY and channelized like the planet and
        # the leak, rather than allocated by an area rule. A flat surface
        # brightness windowed to the detector band is what it physically is,
        # and running it through the same line-spread function and the same
        # binning is the only way it forfeits exactly the same uncovered-band
        # share the other components do. An allocation rule cannot match that:
        # at coarse R the LSF pulls flux from just outside the retained span
        # back into it, so the retained fraction is not the geometric
        # bandwidth ratio. A caller with a sky radiance spectrum passes its
        # density instead (see `_sky_density`).
        if sky_density is not None:
            self.sky_density = sky_density
            return
        band_width_um = band.lambda_max_um - band.lambda_min_um
        self.sky_density = np.where(
            (grid_um >= band.lambda_min_um) & (grid_um <= band.lambda_max_um),
            budget.sky_rate_hz / band_width_um,
            0.0,
        )

    def n_complete_channels(self, resolving_power: float) -> int:
        """How many whole resolution elements fit inside the detector band."""

        span = math.log(self.band.lambda_max_um / self.band.lambda_min_um)
        return int(math.floor(span * float(resolving_power) + 1.0e-9))

    def supports(self, resolving_power: float) -> bool:
        """Whether a channel grid can be built at this resolving power."""

        return self.n_complete_channels(resolving_power) >= 1

    def edges(self, resolving_power: float) -> NDArray[np.float64]:
        """Channel edges that stay inside the detector band.

        ``constant_r_grid`` overshoots the top of the band by up to one
        resolution element. A channel that only partly overlaps the band is
        not a usable resolution element -- its sources would be zero-windowed
        over the uncovered part while its sky and dark allocations stayed
        whole -- so the partial channel is dropped rather than clipped. What
        that costs is reported as ``channel_band_coverage_fraction``.

        Raises when not even one whole channel fits. Callers on the headline
        path want that hard error; the diagnostic R scan checks `supports`
        first and records NaN instead.
        """

        edges = build_channel_edges(
            self.band.lambda_min_um, self.band.lambda_max_um, resolving_power
        )
        limit = self.band.lambda_max_um * (1.0 + 1.0e-12)
        while edges.size > 2 and edges[-1] > limit:
            edges = edges[:-1]
        if edges.size < 2 or edges[-1] > limit:
            raise ValueError(
                "characterization.hdc_ccf: the detector band "
                f"[{self.band.lambda_min_um:.4g}, {self.band.lambda_max_um:.4g}] "
                f"um is narrower than one resolution element at R="
                f"{resolving_power:.4g}; there is no usable channel to build. "
                "Widen the band or raise the resolving power."
            )
        return edges

    def band_coverage_fraction(self, resolving_power: float) -> float:
        """Fraction of the detector band the whole channels actually tile."""

        edges = self.edges(resolving_power)
        return float(
            (edges[-1] - edges[0])
            / (self.band.lambda_max_um - self.band.lambda_min_um)
        )

    def telluric_per_channel(
        self, resolving_power: float
    ) -> NDArray[np.float64] | None:
        """Per-channel telluric transmission, seen through the instrument LSF.

        The mask has to describe the transmission the *instrument* sees, so
        the raw curve goes through the same line-spread function as the rates
        before it is bin-averaged. Masking on the unconvolved curve would
        threshold structure the spectrograph cannot resolve. The curve is
        continued at its edge values past the grid: zero padding would read as
        absorption and push the edge channels under the mask threshold.
        """

        # ``None`` means "no telluric mask at all", which is what
        # matched_filter_ccf wants for a space config or a unit-transmission
        # atmosphere; anything else would mask on an all-ones array.
        if not self.densities.has_telluric:
            return None
        edges = self.edges(resolving_power)
        transmission = self.densities.telluric_transmission
        if resolving_power < self.content_resolving_power:
            transmission = convolve_to_resolving_power(
                self.grid_um,
                transmission,
                resolving_power,
                r_in=self.content_resolving_power,
                outside="edge",
            )
        # Bin MEANS, not integrals: this is a transmission, not a rate.
        return np.clip(
            resample_flux_conserving(self.grid_um, transmission, edges), 0.0, 1.0
        )

    def channels(
        self,
        resolving_power: float,
        rv_kms: float,
        *,
        planet_only: bool = False,
    ) -> ChannelSpectra:
        edges = self.edges(resolving_power)
        n_channels = edges.size - 1
        planet = self._channelize(
            self.densities.planet_density(rv_kms), edges, resolving_power
        )
        if planet_only:
            zeros = np.zeros(n_channels, dtype=np.float64)
            return ChannelSpectra(
                channel_centers_um=_channel_centers(edges),
                channel_edges_um=edges,
                planet_rate_hz=planet,
                leak_rate_hz=zeros,
                sky_rate_hz=zeros,
                dark_rate_hz=zeros,
            )
        leak = self._channelize(
            self.densities.leak_density, edges, resolving_power
        )
        sky = self._channelize(self.sky_density, edges, resolving_power)
        return ChannelSpectra(
            channel_centers_um=_channel_centers(edges),
            channel_edges_um=edges,
            planet_rate_hz=planet,
            leak_rate_hz=leak,
            sky_rate_hz=sky,
            dark_rate_hz=np.full(
                n_channels,
                self.budget.dark_rate_hz_per_channel,
                dtype=np.float64,
            ),
        )

    def reference_planet_rates(
        self, resolving_power: float, rv_kms: float
    ) -> NDArray[np.float64]:
        """Channel rates of the planet without the species under test."""

        return self._channelize(
            self.densities.planet_density(rv_kms, reference=True),
            self.edges(resolving_power),
            resolving_power,
        )

    def channelize_density(
        self,
        density: NDArray[np.float64],
        resolving_power: float,
    ) -> NDArray[np.float64]:
        """Public entry point to `_channelize` for out-of-module callers.

        ``performance.hdc`` rechannelizes a per-anchor leak density through the
        same line-spread function and channel grid; exposing it keeps that from
        reaching into a private method or restating the logic.
        """

        return self._channelize(density, self.edges(resolving_power), resolving_power)

    def _channelize(
        self,
        density: NDArray[np.float64],
        edges: NDArray[np.float64],
        resolving_power: float,
    ) -> NDArray[np.float64]:
        if resolving_power < self.content_resolving_power:
            return _clip_tiny_negatives(
                channelize(
                    self.grid_um,
                    density,
                    edges,
                    resolving_power,
                    r_in=self.content_resolving_power,
                )
            )
        # At (or beyond) the resolution the templates carry there is no further
        # broadening to apply -- `_RateDensities.build` degraded every template
        # to that common content R, so the product's line-spread function is
        # already the instrument's -- and the density is bin-averaged directly. This is exactly
        # ``channelize`` minus a convolution by a zero-width kernel, and it lets
        # the R scan reach the template resolution instead of stopping short of
        # it on ``convolve_to_resolving_power``'s strict r_in > r_out guard.
        return _clip_tiny_negatives(
            resample_flux_conserving(self.grid_um, density, edges)
            * np.diff(edges)
        )


def _snr_vs_r(
    r_values: NDArray[np.float64],
    *,
    channel_builder: _ChannelBuilder,
    planet_rv_kms: float,
    mf_kwargs: dict[str, Any],
    headline_resolving_power: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """CCF SNR across the resolving-power scan, remasking tellurics at each R.

    The continuum filter keeps the headline's physical width: its channel
    count scales as ``R / R_headline``, so the scan changes the instrument and
    not the filter. A width fixed in channels would span 0.77 nm at 120000 and
    3.06 nm at 30000.

    Returns ``(ccf_snr, ccf_snr_photon_limited)`` on the same axis. The photon
    limit is R dependent for the same reason the realized SNR is -- both are
    rebuilt on a new channel grid at every point -- so it has to be scanned,
    not carried across the axis as the scalar at the operating point.

    ``snr_vs_resolving_power`` forwards a single fixed ``mf_kwargs`` mapping,
    but the telluric mask is per channel and therefore R dependent, so the scan
    is driven one point at a time with the mask rebuilt for that grid. Calling
    ``matched_filter_ccf`` directly rather than through that wrapper is what
    lets both SNRs come from one budget instead of two identical solves;
    ``snr_vs_resolving_power(build, (r,), **kwargs)[0]`` is exactly
    ``matched_filter_ccf(build(r), **kwargs).ccf_snr``.

    The scan axis is a fixed 100..30000 sweep, so on a narrow band its low end
    can ask for a resolving power at which not one whole channel fits. Those
    points record NaN: a diagnostic sweep running off the bottom of the band
    is not a reason to fail a run whose headline resolving power is fine. The
    headline path keeps its hard error.
    """

    if r_values.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy()

    values = np.full(r_values.size, np.nan, dtype=np.float64)
    photon_limited = np.full(r_values.size, np.nan, dtype=np.float64)
    width = int(mf_kwargs["continuum_filter_width_channels"])
    for index, resolving_power in enumerate(r_values):
        if not channel_builder.supports(float(resolving_power)):
            continue
        kwargs = dict(mf_kwargs)
        if width > 0:
            kwargs["continuum_filter_width_channels"] = max(
                1, round(width * float(resolving_power) / headline_resolving_power)
            )
        kwargs["telluric_transmission_per_channel"] = (
            channel_builder.telluric_per_channel(float(resolving_power))
        )
        budget = matched_filter_ccf(
            channel_builder.channels(float(resolving_power), planet_rv_kms),
            **kwargs,
        )
        values[index] = budget.ccf_snr
        photon_limited[index] = budget.ccf_snr_photon_limited
    return values, photon_limited


class _SpeciesBudget:
    """The species detection statistic, or NaN fields when not requested."""

    __slots__ = (
        "snr",
        "snr_photon_limited",
        "signal_counts",
        "photon_var_counts",
        "systematic_var_counts",
        "drift_var_counts",
        "rate_deficit_hz",
        "weights",
    )

    def __init__(self, budget: Any = None, rate_deficit_hz: float = math.nan) -> None:
        nan = float("nan")
        self.snr = nan if budget is None else float(budget.ccf_snr)
        self.snr_photon_limited = (
            nan if budget is None else float(budget.ccf_snr_photon_limited)
        )
        self.signal_counts = nan if budget is None else float(budget.signal_counts)
        self.photon_var_counts = (
            nan if budget is None else float(budget.photon_var_counts)
        )
        self.systematic_var_counts = (
            nan if budget is None else float(budget.systematic_var_counts)
        )
        self.drift_var_counts = nan if budget is None else float(budget.drift_var_counts)
        self.rate_deficit_hz = float(rate_deficit_hz)
        self.weights = (
            np.empty(0, dtype=np.float64)
            if budget is None
            else budget.template_weights.astype(np.float64, copy=True)
        )


def _species_budget(
    channel_builder: _ChannelBuilder,
    channels: ChannelSpectra,
    *,
    resolving_power: float,
    planet_rv_kms: float,
    mf_kwargs: dict[str, Any],
) -> _SpeciesBudget:
    """Matched-filter significance of one species' lines in the planet spectrum.

    Estimator: with ``P1`` the detected planet channel rates and ``P0`` the
    same planet without the species, both at one intrinsic normalization, the
    template is ``D = P1 - P0`` and the statistic is the production cross
    correlation applied to it: ``SNR = t w . (H D) / sqrt(t sum u_i^2 v_i +
    V_sys + V_drift)`` with ``w = H D / v``, ``u = H^T w``, ``H`` the
    continuum filter on the admitted islands, ``v`` the per-channel variance
    of the data (planet with the species, leak, sky, dark), and ``V_sys`` and
    ``V_drift`` the configured leak systematic and drift through ``B_w = w .
    (H L)``. It is the significance of the species' lines given that the
    planet's continuum and every other feature are fit, i.e. known: they are
    common to both hypotheses and cancel in ``D``.

    ``ccf_snr`` stays the whole-planet detection statistic, which also counts
    the reflected stellar lines and the telluric imprint.
    """

    if not channel_builder.densities.has_reference:
        return _SpeciesBudget()
    without = channel_builder.reference_planet_rates(resolving_power, planet_rv_kms)
    difference = channels.planet_rate_hz - without
    budget = matched_filter_ccf(channels, template_rate_hz=difference, **mf_kwargs)
    return _SpeciesBudget(budget, rate_deficit_hz=-float(np.sum(difference)))


def _sky_density(
    sky_template: str | None,
    *,
    config_dir: Path | None,
    grid_um: NDArray[np.float64],
    full_band: _CoarseBand,
    full_band_sky_rate_hz: float,
) -> tuple[NDArray[np.float64] | None, str]:
    """Sky photon-rate density (Hz/um) from a radiance spectrum's shape.

    ``characterization.spectro`` allocates the band's sky to the AWG window
    by fractional width; the radiance spectrum is not flat (Armazones puts
    22.8% of the O2 band's sky photons in the P+R window, against 36% by
    width). The full-band total (the window rate divided by the dispersed
    fraction) is spread over the full detector band in proportion to the
    radiance, normalized on the template's own grid, so the window receives
    its radiance-weighted share on either template path. The packaged radiance files carry
    R = 30000 content: adequate for distributing the sky across the band, not
    a line-resolved airglow model at higher R. Returns ``(None, reason)`` for
    the flat allocation when no template is configured.
    """

    name = _normalized_optional_template(sky_template)
    if name is None:
        return None, "flat over the observed band (upstream allocation by width)"
    path = _resolve_template_path(name, config_dir)
    spectrum = load_template_csv(path)
    lo, hi = full_band.lambda_min_um, full_band.lambda_max_um
    wl, values = spectrum.wavelength_um, spectrum.values
    if wl[0] > lo or wl[-1] < hi:
        raise ValueError(
            f"characterization.hdc_ccf sky_template {path} does not cover the "
            f"detector band [{lo:.4g}, {hi:.4g}] um."
        )
    inside = (wl > lo) & (wl < hi)
    nodes = np.concatenate(([lo], wl[inside], [hi]))
    integral = float(np.trapezoid(np.interp(nodes, wl, values), nodes))
    if not integral > 0.0:
        raise ValueError(
            f"characterization.hdc_ccf sky_template {path} has no positive "
            "radiance over the detector band."
        )
    in_band = (grid_um >= lo) & (grid_um <= hi)
    density = np.where(in_band, np.interp(grid_um, wl, values), 0.0)
    return full_band_sky_rate_hz * density / integral, (
        f"radiance shape of {path.name} over the detector band [{lo:.5g}, "
        f"{hi:.5g}] um, scaled to the full-band upstream sky"
    )


def _scene_airmass(state: SimulationState) -> float:
    """Plane-parallel airmass from scene.altitude_deg; 1.0 when unset.

    The same convention as ``atmosphere.kolmogorov``.
    """

    altitude_deg = state.scene.altitude_deg
    if altitude_deg is None:
        return 1.0
    return max(1.0, 1.0 / math.sin(math.radians(float(altitude_deg))))


def _ccf_vs_rv(
    *,
    params: HdcCcfStage.Params,
    planet_rv_kms: float,
    channels: ChannelSpectra,
    channel_builder: _ChannelBuilder,
    resolving_power: float,
    mf_kwargs: dict[str, Any],
    residual_leak_fraction: float,
) -> tuple[RvScan, RvLocalization, float]:
    """The RV scan, its localization verdict, and the leak contamination ratio.

    The verdict is a statement about the **whole grid**, not about one trial.
    The scan is run with a residual leak of ``residual_leak_fraction * L``
    (``eps_systematic``, with any slow drift fraction added in quadrature) --
    the part of the leak the bright-port mean subtraction cannot remove, taken
    static (the no-fringe-tracking worst case, no averaging credit) -- and
    `RvScan.localization` compares the truth's score margin over its best
    competitor against the largest score change that residual can produce
    anywhere on the grid. A leak orthogonal to the filter at the true velocity
    can be strongly aligned with the filter a few trials away, so a projection
    evaluated at the truth alone cannot validate an argmax.

    The third return value is `nullsim.physics.hdc.rv_leak_contamination` at the
    scene velocity, kept as a descriptive scalar only: it is NOT what the
    verdict is computed from.
    """
    empty_scan = RvScan(
        rv_grid_kms=np.empty(0, dtype=np.float64),
        scores=np.empty(0, dtype=np.float64),
        residual_leak_score_shift=np.empty(0, dtype=np.float64),
    )
    if params.rv_scan_points <= 1:
        return empty_scan, empty_scan.localization(planet_rv_kms), float("nan")

    rv_grid = np.linspace(
        planet_rv_kms - float(params.rv_scan_halfwidth_kms),
        planet_rv_kms + float(params.rv_scan_halfwidth_kms),
        int(params.rv_scan_points),
    )
    # The scene velocity has to BE on the grid, not near it. An even
    # rv_scan_points gives a symmetric linspace that straddles it -- at 61
    # points nothing straddles, but at 60 the nearest trial to a 30 km/s planet
    # is 22.1 km/s, and grading that trial as "the truth" would be a verdict
    # about a different velocity. Inserting it is cheaper than refusing to
    # scan, and costs one extra trial only when the grid missed it.
    # A linspace centre can miss it by one ulp (-40.9 comes out as
    # -40.900000000000006), so match within the spacing and pin that trial to
    # the scene velocity; appending it would duplicate the truth and grade the
    # scan against its own copy.
    nearest = int(np.argmin(np.abs(rv_grid - planet_rv_kms)))
    if abs(rv_grid[nearest] - planet_rv_kms) <= 1e-9 * (rv_grid[1] - rv_grid[0]):
        rv_grid[nearest] = planet_rv_kms
    else:
        rv_grid = np.sort(np.append(rv_grid, planet_rv_kms))
    # The leaked starlight mean is measured on the bright port and removed
    # before cross-correlation (standard HDC practice, and already implicit in
    # matched_filter_ccf, whose signal term uses the planet alone). Its shot
    # noise is not removed, so it is folded into the variance budget here.
    data_channels = ChannelSpectra(
        channel_centers_um=channels.channel_centers_um,
        channel_edges_um=channels.channel_edges_um,
        planet_rate_hz=channels.planet_rate_hz,
        leak_rate_hz=np.zeros(channels.n_channels, dtype=np.float64),
        sky_rate_hz=channels.sky_rate_hz + channels.leak_rate_hz,
        dark_rate_hz=channels.dark_rate_hz,
    )

    def trial(rv_kms: float) -> ChannelSpectra:
        return channel_builder.channels(resolving_power, rv_kms, planet_only=True)

    # The residual the bright-port subtraction leaves behind, in the same model
    # the rest of this stage prices as V_sys (+ V_drift): a fraction of the
    # leak, static, with no averaging credit.
    scan = ccf_rv_scan(
        trial,
        rv_grid,
        data_channels=data_channels,
        residual_leak_rate_hz_per_channel=(
            float(residual_leak_fraction) * channels.leak_rate_hz
        ),
        **mf_kwargs,
    )
    filter_kwargs = {
        key: value
        for key, value in mf_kwargs.items()
        if key
        in (
            "continuum_filter_width_channels",
            "telluric_transmission_per_channel",
            "telluric_mask_threshold",
        )
    }
    contamination = rv_leak_contamination(
        trial(planet_rv_kms).planet_rate_hz,
        data_channels=data_channels,
        leak_rate_hz_per_channel=channels.leak_rate_hz,
        **filter_kwargs,
    )
    return scan, scan.localization(planet_rv_kms), contamination


def _find_spectro_component(
    state: SimulationState, requested: str | None = None
) -> tuple[str, dict[str, Any]]:
    """Locate the upstream spectro component this stage should consume.

    With ``upstream_spectro`` set, the named component must exist and carry the
    required keys. Otherwise the MOST RECENTLY ADDED compatible component wins:
    components are inserted in pipeline order, so in a
    ``spectro_a -> hdc_a -> spectro_b -> hdc_b`` pipeline that binds each HDC
    stage to the spectro run immediately before it. Taking the first match
    instead would have bound both HDC stages to ``spectro_a``.
    """

    components = state.results.components
    if requested is not None:
        payload = components.get(requested)
        if payload is None:
            available = sorted(
                name for name in components if name.startswith(_SPECTRO_PREFIX)
            )
            raise ValueError(
                "characterization.hdc_ccf upstream_spectro "
                f"{requested!r} is not present on state.results. "
                f"Available characterization.spectro components: {available}."
            )
        if not isinstance(payload, dict) or not _REQUIRED_SPECTRO_KEYS.issubset(
            payload
        ):
            missing = sorted(
                _REQUIRED_SPECTRO_KEYS - set(payload)
                if isinstance(payload, dict)
                else _REQUIRED_SPECTRO_KEYS
            )
            raise ValueError(
                "characterization.hdc_ccf upstream_spectro "
                f"{requested!r} is not a usable characterization.spectro "
                f"payload; missing keys {missing}."
            )
        return requested, payload

    for name, payload in reversed(list(components.items())):
        if not name.startswith(_SPECTRO_PREFIX) or not isinstance(payload, dict):
            continue
        if _REQUIRED_SPECTRO_KEYS.issubset(payload):
            return name, payload
    raise ValueError(
        "characterization.hdc_ccf requires an upstream characterization.spectro "
        "component carrying the per-wavelength instrument budgets "
        f"({sorted(_REQUIRED_SPECTRO_KEYS)}). Add the characterization.spectro "
        "stage before characterization.hdc_ccf so the cross-correlation reuses "
        "the same retuned chip throughput, leakage, and photon rates."
    )

def _resolve_resolving_power(
    spectro: dict[str, Any], override: float | None
) -> tuple[float, str]:
    if override is not None:
        return float(override), "characterization.hdc_ccf resolving_power param"
    value = spectro.get("awg_resolving_power")
    key = "awg_resolving_power"
    if value is None or not (float(value) > 0.0):
        raise ValueError(
            "characterization.hdc_ccf could not resolve a spectrograph "
            f"resolving power: the upstream spectro payload has no usable "
            f"{key!r}. Set the stage's resolving_power param explicitly."
        )
    return float(value), f"characterization.spectro {key}"


def _spectro_integration_time_s(spectro: dict[str, Any]) -> float:
    """The upstream integration time.

    ``characterization.spectro`` publishes it. Payloads that predate that
    carry no spectrograph throughput in ``S``/``B``, so there the ratio of
    those counts to ``planet_signal_rate_hz``/``leakage_rate_hz`` recovers it
    exactly (under ``broadband_through_awg`` it would not).
    """

    if spectro.get("integration_time_s") is not None:
        return float(spectro["integration_time_s"])
    for count_key, rate_key in (
        ("S", "planet_signal_rate_hz"),
        ("B", "leakage_rate_hz"),
    ):
        count = spectro.get(count_key)
        rate = spectro.get(rate_key)
        if count is None or rate is None:
            continue
        if float(rate) > 0.0 and float(count) > 0.0:
            return float(count) / float(rate)
    raise ValueError(
        "characterization.hdc_ccf could not recover the upstream integration "
        "time from the characterization.spectro payload: none of the "
        "(S, planet_signal_rate_hz) or (B, leakage_rate_hz) pairs are both "
        "positive."
    )


class _DetectionBudget:
    """Band totals as actually *detected* behind the spectrograph.

    ``characterization.spectro`` publishes ``planet_signal_rate_hz`` and
    ``leakage_rate_hz`` as the optical rates *entering* the spectrograph. For
    an AWG those are not what lands on the detector: ``awg_spectrum`` applies
    the AWG throughput and the free-spectral-range fraction to every optical
    rate before binning (``physics/spectroscopy.py``). Normalizing the HDC
    densities to the pre-AWG rates would hand the cross-correlation photons
    the instrument never delivered -- an ``awg_throughput`` of zero would still
    produce a positive CCF SNR. So the AWG branch normalizes to the published
    ``awg_total_*`` detected rates instead.

    Dark current does not disperse: it is fixed per detector *bin*, so the per
    channel dark rate is the invariant and the band total grows with the
    channel count. One channel here is one resolution element, which is
    ``pixels_per_resolution_element`` AWG bins wide.
    """

    __slots__ = (
        "planet_rate_hz",
        "leak_rate_hz",
        "sky_rate_hz",
        "dark_rate_hz_per_channel",
        "observed_band_um",
        "source",
    )

    def __init__(
        self,
        *,
        planet_rate_hz: float,
        leak_rate_hz: float,
        sky_rate_hz: float,
        dark_rate_hz_per_channel: float,
        observed_band_um: tuple[float, float] | None,
        source: str,
    ) -> None:
        self.planet_rate_hz = planet_rate_hz
        self.leak_rate_hz = leak_rate_hz
        self.sky_rate_hz = sky_rate_hz
        self.dark_rate_hz_per_channel = dark_rate_hz_per_channel
        # Wavelength span the spectrograph actually disperses onto the
        # detector, in microns. None means "the whole detector band".
        self.observed_band_um = observed_band_um
        self.source = source

    @classmethod
    def from_spectro(
        cls, spectro: dict[str, Any], integration_time_s: float
    ) -> _DetectionBudget:
        # MKID payloads are rejected upstream of here by
        # _reject_unsupported_spectrograph; only the AWG branch is supported
        # in phase 1.
        return cls._from_awg(spectro, integration_time_s)

    @classmethod
    def _from_awg(
        cls, spectro: dict[str, Any], integration_time_s: float
    ) -> _DetectionBudget:
        awg = spectro.get("awg")
        awg = awg if isinstance(awg, dict) else {}
        missing = [
            key
            for key in (
                "awg_total_planet_rate_hz",
                "awg_total_leakage_rate_hz",
                "awg_total_sky_rate_hz",
            )
            if spectro.get(key) is None
        ]
        if missing or "dark_rate_hz_per_bin_total" not in awg:
            raise ValueError(
                "characterization.hdc_ccf needs the AWG detection budget from "
                "the upstream characterization.spectro payload "
                "(awg_total_planet_rate_hz, awg_total_leakage_rate_hz, "
                "awg_total_sky_rate_hz, awg['dark_rate_hz_per_bin_total']); "
                f"missing {missing or ['awg.dark_rate_hz_per_bin_total']}. "
                "Without them the cross-correlation would silently ignore the "
                "AWG throughput and free-spectral-range losses."
            )
        pixels_per_resolution_element = max(
            int(awg.get("pixels_per_resolution_element", 1) or 1), 1
        )
        dark_per_bin_hz = max(float(awg["dark_rate_hz_per_bin_total"]), 0.0)
        observed_band_um = _awg_observed_band_um(awg)
        return cls(
            planet_rate_hz=max(float(spectro["awg_total_planet_rate_hz"]), 0.0),
            leak_rate_hz=max(float(spectro["awg_total_leakage_rate_hz"]), 0.0),
            sky_rate_hz=max(float(spectro["awg_total_sky_rate_hz"]), 0.0),
            dark_rate_hz_per_channel=(
                dark_per_bin_hz * pixels_per_resolution_element
            ),
            observed_band_um=observed_band_um,
            source=(
                "AWG-detected band totals from characterization.spectro "
                "(awg_total_* keys already carry the AWG throughput and "
                "free-spectral-range fraction); dark = "
                f"{pixels_per_resolution_element} AWG bins per resolution "
                "element x awg['dark_rate_hz_per_bin_total'], fixed per "
                "channel. Channels are built over the AWG's dispersed span "
                + (
                    f"[{observed_band_um[0]:.5g}, {observed_band_um[1]:.5g}] um "
                    if observed_band_um is not None
                    else "(unavailable; the whole detector band is used) "
                )
                + "from awg['bin_edges_m'], so a free-spectral-range fraction "
                "below 1 removes the blocked wavelengths from the statistic "
                "instead of leaving their lines in it."
            ),
        )


def _dispersed_fraction(spectro: dict[str, Any]) -> float:
    """Share of the spectro band the AWG disperses (its window), as it scaled
    the published ``awg_total_*`` rates."""

    awg = spectro.get("awg")
    fraction = float(awg.get("free_spectral_range_fraction", 1.0)) if isinstance(awg, dict) else 1.0
    if not 0.0 < fraction <= 1.0:
        raise ValueError(
            f"characterization.hdc_ccf: AWG free_spectral_range_fraction {fraction} "
            "is outside (0, 1]."
        )
    return fraction


def _awg_observed_band_um(awg: dict[str, Any]) -> tuple[float, float] | None:
    """Wavelength span the AWG disperses onto the detector, in microns.

    ``awg_wavelength_grid`` centres a span of ``band_bandwidth_m x
    free_spectral_range_fraction`` on the design wavelength, so with a partial
    free spectral range the detector never sees the rest of the band.
    """

    edges_m = awg.get("bin_edges_m")
    if edges_m is None:
        return None
    edges = np.asarray(edges_m, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2:
        return None
    lo = float(np.min(edges)) * 1.0e6
    hi = float(np.max(edges)) * 1.0e6
    if not (hi > lo > 0.0):
        return None
    return (lo, hi)


def _reject_unsupported_spectrograph(
    spectro: dict[str, Any], spectro_name: str
) -> None:
    """Refuse the MKID branch: phase 1 has no energy-response-matrix path.

    Everything downstream of the analysis grid here assumes a Gaussian
    line-spread function of *constant resolving power* -- that is what
    ``convolve_to_resolving_power`` applies and what a constant-R channel grid
    tiles. An MKID does not work that way: its resolving power runs as
    ``R(lambda) = R_ref * lambda_ref / lambda`` (``physics/mkid.py``), i.e.
    constant energy resolution, so its channels are uniform in photon energy
    rather than in ``ln lambda`` and its line-spread function broadens toward
    the red across a single band. Running the constant-R machinery on an MKID
    payload would silently mis-state both the channel grid and the smoothing.

    The design spec's MKID path is ``physics/mkid.energy_response_matrix`` used
    as the line-spread operator; that is phase 2 work. Until then this is an
    explicit refusal rather than a quiet approximation.
    """

    spectrograph = str(spectro.get("spectrograph", "awg")).lower()
    if spectrograph != "mkid":
        return
    raise ValueError(
        "characterization.hdc_ccf does not support MKID-native spectroscopy "
        f"(upstream component {spectro_name!r} has spectrograph='mkid'). The "
        "stage applies a constant-resolving-power Gaussian line-spread "
        "function on a constant-R channel grid, but an MKID has constant "
        "energy resolution: R(lambda) = R_ref * lambda_ref / lambda. Handling "
        "it correctly needs the energy-response-matrix line-spread operator "
        "from nullsim.physics.mkid, which is deferred to phase 2 of the HDC "
        "module. Use an AWG spectro configuration "
        "(characterization.spectro spectrograph=\"awg\") for HDC "
        "cross-correlation in the meantime."
    )

def _resolve_fringe_tracking(
    spectro: dict[str, Any],
    *,
    eps_systematic: float,
    leakage_rate_hz: float,
    integration_time_s: float,
) -> tuple[bool, str]:
    """Which systematic branch ``characterization.spectro`` used.

    Modern spectro payloads state ``with_fringe_tracking`` outright; take it.
    Older ones do not, but they do publish ``systematic_var``, and the two
    branches of ``performance.standard._systematic_variance`` differ by a
    factor of ``2 f_servo t``, so the variance can be matched against both
    closed forms. That inference has a crossover where the two forms coincide
    (``2 f_servo t == 1``) and is only a fallback.
    """

    declared = spectro.get("with_fringe_tracking")
    if declared is not None:
        return bool(declared), (
            "characterization.spectro with_fringe_tracking payload key"
        )

    published = spectro.get("systematic_var")
    servo_bw_hz = float(spectro.get("servo_bw_hz", 0.0) or 0.0)
    if (
        published is None
        or eps_systematic <= 0.0
        or leakage_rate_hz <= 0.0
        or servo_bw_hz <= 0.0
        or float(published) <= 0.0
    ):
        return True, (
            "assumed fringe-tracked: the upstream characterization.spectro "
            "payload carries no non-zero systematic_var to discriminate the "
            "branch"
        )

    tracked = (
        eps_systematic**2
        * leakage_rate_hz**2
        * integration_time_s
        / (2.0 * servo_bw_hz)
    )
    untracked = (eps_systematic * leakage_rate_hz * integration_time_s) ** 2
    value = float(published)
    if abs(math.log(value / tracked)) <= abs(math.log(value / untracked)):
        return True, (
            "fallback inference (payload has no with_fringe_tracking key): "
            "fringe-tracked, from characterization.spectro systematic_var = "
            "eps^2 B^2 t / (2 f_servo)"
        )
    return False, (
        "fallback inference (payload has no with_fringe_tracking key): not "
        "fringe-tracked, from characterization.spectro systematic_var = "
        "(eps B t)^2"
    )


def _planet_contrast(state: SimulationState) -> float:
    contrast = state.scene.planet_contrast
    if contrast is None:
        raise ValueError(
            "characterization.hdc_ccf requires scene.planet_contrast so the "
            "planet spectrum keeps its band-integrated contrast meaning."
        )
    return float(contrast)


def _planet_radial_velocity_kms(state: SimulationState) -> float:
    value = state.scene.planet_radial_velocity_kms
    if value is None:
        return _DEFAULT_PLANET_RV_KMS
    return float(value)


def _star_template_name(spectral_type: str | None) -> str:
    if spectral_type:
        for character in str(spectral_type):
            key = character.upper()
            if key in _STELLAR_TEMPLATE_BY_TYPE:
                return _STELLAR_TEMPLATE_BY_TYPE[key]
    raise ValueError(
        "characterization.hdc_ccf could not pick a stellar template from "
        f"scene.star_spectral_type={spectral_type!r}. Packaged snapshots cover "
        f"{sorted(_STELLAR_TEMPLATE_BY_TYPE)} spectral types; set the stage's "
        "star_template param to a packaged name or a CSV path."
    )


def _normalized_optional_template(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    return text


def _looks_like_path(spec: str) -> bool:
    return "/" in spec or spec.lower().endswith(".csv")


def _resolve_template_path(spec: str, config_dir: Path | None) -> Path:
    """Resolve a packaged template name or a (possibly relative) CSV path.

    Bare names go through ``packaged_spectrum_path`` so an unknown name raises
    a ``KeyError`` listing the valid ones instead of a confusing missing-file
    error. Paths resolve against the config directory first, then the working
    directory, then the package root -- the ``calibration.floor_lookup``
    convention.
    """

    text = str(spec).strip()
    if not _looks_like_path(text):
        return packaged_spectrum_path(text)
    candidate = Path(text).expanduser()
    if candidate.is_absolute():
        return candidate
    if config_dir is not None:
        config_relative = (config_dir / candidate).resolve()
        if config_relative.exists():
            return config_relative
    if candidate.exists():
        return candidate
    import nullsim

    package_root = Path(nullsim.__file__).resolve().parent.parent
    bundled = package_root / candidate
    if bundled.exists():
        return bundled
    return candidate


def _config_dir_from_context(context: Any) -> Path | None:
    source_path = getattr(context, "source_path", None)
    if source_path is None:
        return None
    return Path(source_path).expanduser().resolve().parent


def _load_cropped(
    spec: str,
    kind: str,
    config_dir: Path | None,
    lambda_min_um: float,
    lambda_max_um: float,
    role: str,
) -> _Template:
    path = _resolve_template_path(spec, config_dir)
    spectrum = load_template_csv(path, kind=kind)
    if (
        spectrum.wavelength_um[0] > lambda_min_um
        or spectrum.wavelength_um[-1] < lambda_max_um
    ):
        raise ValueError(
            f"characterization.hdc_ccf {role} template {path} covers "
            f"[{spectrum.wavelength_um[0]:.4g}, {spectrum.wavelength_um[-1]:.4g}] "
            f"um but the analysis band needs [{lambda_min_um:.4g}, "
            f"{lambda_max_um:.4g}] um including the Doppler-shift margin."
        )
    start = max(
        int(np.searchsorted(spectrum.wavelength_um, lambda_min_um, "left")) - 1, 0
    )
    stop = min(
        int(np.searchsorted(spectrum.wavelength_um, lambda_max_um, "right")) + 1,
        spectrum.wavelength_um.size,
    )
    if stop - start < 3:
        raise ValueError(
            f"characterization.hdc_ccf {role} template {path} has fewer than "
            "three samples inside the analysis band."
        )
    wavelength = spectrum.wavelength_um[start:stop]
    values = spectrum.values[start:stop]

    grid_resolving_power = 1.0 / float(np.median(np.diff(np.log(wavelength))))
    exact_grid = constant_r_grid(
        float(wavelength[0]), float(wavelength[-1]), grid_resolving_power
    )
    return _Template(
        spectrum=TemplateSpectrum(
            wavelength_um=exact_grid,
            values=np.interp(exact_grid, wavelength, values),
            kind=spectrum.kind,
            provenance=spectrum.provenance,
        ),
        spectral_resolving_power=_template_resolving_power(spectrum),
        grid_resolving_power=grid_resolving_power,
        path=path,
    )


def _template_resolving_power(spectrum: TemplateSpectrum) -> float:
    """Read the snapshot's *content* resolving power from its header.

    ``lsf_resolving_power`` is the width of the line-spread function the
    samples carry, which is what every content decision downstream needs: how
    far the R scan may run, and whether the template has to be degraded before
    it is laid on the analysis grid. It is deliberately not the sampling
    density -- that is a property of the grid and is measured from the grid.

    Snapshots written before the two were separated carry a single
    ``resolving_power`` key that meant both at once; those are read as content
    resolution, which is what the key was documented to be.
    """

    provenance = spectrum.provenance
    value = provenance_number(provenance, "lsf_resolving_power")
    if value is None:
        value = provenance_number(provenance, "resolving_power")
    if value is None or not (value > 0.0):
        return math.inf
    return value


def _shape_on_grid(
    template: _Template,
    grid_um: NDArray[np.float64],
    r_content: float,
    rv_kms: float,
) -> NDArray[np.float64]:
    """Doppler shift, degrade to the common content R, and sample onto the grid.

    ``r_content`` is `_Templates.content_resolving_power`: the lowest content
    resolving power among the templates and the analysis grid. Degrading every
    template to it before the caller multiplies them gives the product a single
    line-spread function, and since it never exceeds the grid's own resolving
    power it also keeps unresolvable structure from aliasing into the point
    samples. The shift happens first, on the template's native (finer) grid, so
    a sub-resolution-element radial velocity survives. Every template is a
    dimensionless shape and the crop edge is arbitrary, so the curve is
    continued at its edge values rather than zero padded.
    """

    spectrum = template.spectrum
    shifted = spectrum if rv_kms == 0.0 else doppler_shift(spectrum, rv_kms)
    if template.content_resolving_power > r_content:
        values = convolve_to_resolving_power(
            shifted.wavelength_um,
            shifted.values,
            r_content,
            r_in=template.spectral_resolving_power,
            outside="edge",
        )
    else:
        values = shifted.values
    return np.interp(grid_um, shifted.wavelength_um, values)


def _weighted_mean(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    grid_um: NDArray[np.float64],
) -> float:
    """Band mean of ``values`` weighted by ``weights``, integrated over dlambda.

    The analysis grid is log-uniform, so its cells are *not* equal in
    wavelength; summing samples instead of integrating would tilt every shape
    normalization toward the blue and leave the published normalization
    factors a poor audit of the band integrals they are supposed to certify.
    """

    total = float(np.trapezoid(weights, grid_um))
    if total <= 0.0:
        raise ValueError(
            "characterization.hdc_ccf cannot normalize a spectral shape: the "
            "weighting photon-rate density sums to zero over the band."
        )
    mean = float(np.trapezoid(weights * values, grid_um)) / total
    if not (mean > 0.0) or not math.isfinite(mean):
        raise ValueError(
            "characterization.hdc_ccf spectral shape has a non-positive "
            f"band-weighted mean ({mean!r}); check the template values."
        )
    return mean


def _normalization(
    target_rate_hz: float, density: NDArray[np.float64], grid_um: NDArray[np.float64]
) -> float:
    """Factor that makes the density's band integral match a published rate."""

    integral = float(np.trapezoid(density, grid_um))
    if integral <= 0.0:
        if target_rate_hz <= 0.0:
            return 1.0
        raise ValueError(
            "characterization.hdc_ccf built a non-positive band integral for a "
            f"positive published rate ({target_rate_hz!r} Hz); the spectral "
            "shapes or the coarse budgets are inconsistent."
        )
    if target_rate_hz <= 0.0:
        return 0.0
    return target_rate_hz / integral


def _channel_centers(edges: NDArray[np.float64]) -> NDArray[np.float64]:
    # Geometric mean: the channel grid is log-uniform, so this is the centre in
    # the coordinate the channels are actually uniform in.
    return np.sqrt(edges[:-1] * edges[1:])


def _clip_tiny_negatives(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Zero rounding-level negatives; anything larger is a real bug."""

    array = np.asarray(values, dtype=np.float64)
    if not np.any(array < 0.0):
        return array
    scale = float(np.max(np.abs(array)))
    tolerance = 1.0e-9 * scale if scale > 0.0 else 0.0
    worst = float(np.min(array))
    if worst < -tolerance:
        raise ValueError(
            "characterization.hdc_ccf produced a physically negative channel "
            f"rate ({worst!r} Hz); this is not an interpolation rounding "
            "artifact."
        )
    return np.clip(array, 0.0, None)


def _r_scan_values(
    n_points: int, content_resolving_power: float, r_ceiling: float = _R_SCAN_MAX
) -> NDArray[np.float64]:
    """Log-spaced scan axis, capped at what the templates and grid carry.

    The endpoint is reachable exactly: at ``r_out == content_resolving_power``
    ``_ChannelBuilder._channelize`` bin-averages without a further convolution,
    which is the correct zero-broadening limit.
    """

    if n_points <= 1:
        return np.empty(0, dtype=np.float64)
    r_max = min(r_ceiling, content_resolving_power)
    if r_max <= _R_SCAN_MIN:
        return np.empty(0, dtype=np.float64)
    return np.logspace(
        math.log10(_R_SCAN_MIN), math.log10(r_max), int(n_points)
    ).astype(np.float64)


def _template_sha256(path: Path) -> str | None:
    """SHA-256 of a template file, or None when it cannot be read."""

    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _ccf_systematic_rejection(budget: Any, channels: ChannelSpectra) -> float:
    """Fraction of the leak the matched filter still sees after filtering.

    ``|sum_i w_i Ltilde_i| / sum_i |w_i| L_i``: filtered leak projection over
    the total unfiltered leak the same weights touch. The weights appear
    linearly in both sums, so the arbitrary scale of the matched-filter
    template cancels; the result is non-negative and in practice well below 1.
    Small means the leak's spectral structure is nearly orthogonal to the
    planet template, which is where the HDC systematic gain lives.

    Two rejected alternatives, both for concrete reasons:

    * ``systematic_ccf_leakage / leak_rate_hz`` (the original) is not scale
      invariant -- it scales with the weight normalization -- and is signed.
    * ``sum_i w_i L_i`` as the denominator, keeping the signed weights, looks
      like the natural "unfiltered projection" but degenerates: continuum
      filtering leaves the template with a near-zero mean, so its projection
      onto a smooth positive leak is a small residual of either sign. In the
      reference fixture it is -7.4e-3 against a +1.1e-3 numerator, i.e.
      negative, and a ratio built on it is meaningless. Taking ``|w_i|``
      keeps the same weights while making the denominator a genuine
      non-degenerate scale.
    """

    weights = np.asarray(budget.template_weights, dtype=np.float64)
    unfiltered = float(np.sum(np.abs(weights) * channels.leak_rate_hz))
    if unfiltered <= 0.0:
        return 0.0
    return abs(float(budget.systematic_ccf_leakage)) / unfiltered

def _telluric_masked_fraction(
    telluric_per_channel: NDArray[np.float64] | None, threshold: float
) -> float:
    if telluric_per_channel is None or telluric_per_channel.size == 0:
        return 0.0
    return float(np.mean(telluric_per_channel < threshold))


def _integration_time_for_target_snr_s(
    *,
    budget: Any,
    integration_time_s: float,
    target_snr: float,
    with_fringe_tracking: bool,
    static_variance_fraction: float = 0.0,
    fast_servo_bw_hz: float | None = None,
    drift_fraction: float = 0.0,
    drift_tau_s: float = math.inf,
) -> float:
    """Solve the CCF SNR for the time that reaches ``target_snr``.

    With fringe tracking both variances grow like ``t`` while the signal grows
    like ``t``, so ``SNR ~ sqrt(t)`` and the scaling is exact. Without it the
    systematic variance grows like ``t**2`` and the SNR saturates, so the
    quadratic is solved the same way as
    ``performance.standard._integration_time_for_snr``. A mixed budget splits
    ``budget.systematic_var_counts`` into its exact static (``t**2``) and fast
    (``t``) shares. A slow drift has no closed form and is solved by root
    finding with the drift amplitude ``drift_fraction * |B_w|``.
    """

    snr = float(budget.ccf_snr)
    if snr <= 0.0 or integration_time_s <= 0.0:
        return math.inf
    systematic = float(budget.systematic_var_counts)
    s_frac = min(max(float(static_variance_fraction), 0.0), 1.0)
    f_fast = 0.0 if fast_servo_bw_hz is None else float(fast_servo_bw_hz)
    if not with_fringe_tracking:
        static_var = systematic
        fast_var = 0.0
    elif 0.0 < s_frac < 1.0 and f_fast > 0.0:
        denom_w = s_frac * integration_time_s + (1.0 - s_frac) / (2.0 * f_fast)
        s_share = (s_frac * integration_time_s) / denom_w if denom_w > 0.0 else 1.0
        static_var = s_share * systematic
        fast_var = (1.0 - s_share) * systematic
    elif (s_frac >= 1.0 and f_fast <= 0.0) or (
        fast_servo_bw_hz is not None and f_fast <= 0.0
    ):
        static_var = systematic
        fast_var = 0.0
    else:
        static_var = 0.0
        fast_var = systematic

    signal_rate = float(budget.signal_counts) / integration_time_s
    white_var_rate = (float(budget.photon_var_counts) + fast_var) / integration_time_s
    static_amp = math.sqrt(max(static_var, 0.0)) / integration_time_s

    if drift_fraction > 0.0:
        return integration_time_for_snr_with_drift(
            target_snr=target_snr,
            signal_rate_hz=signal_rate,
            white_variance_rate_hz=white_var_rate,
            static_amplitude_hz=static_amp,
            drift_amplitude_hz=drift_fraction
            * abs(float(budget.systematic_ccf_leakage)),
            correlation_time_s=drift_tau_s,
        )
    if static_amp <= 0.0:
        return integration_time_s * (target_snr / snr) ** 2

    denominator = signal_rate**2 - target_snr**2 * static_amp**2
    if denominator <= 0.0:
        return math.inf
    return target_snr**2 * white_var_rate / denominator
