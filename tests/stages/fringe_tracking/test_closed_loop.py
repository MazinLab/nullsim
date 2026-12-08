"""Tests for the ClosedLoopFringeTracker stage (SPEC §15.3 Pass 4b).

Reference invariants come from KILO ``fringe_tracking.py`` (Shao-Colavita
1992 shot noise primitive, Conan 1995 piston-specific Greenwood
frequency, and ``FringeTrackingConfig`` defaults). See
``tests/stages/notes/fringe_tracking.md`` for the source survey.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from nullsim.pipeline import (
    Field,
    Geometry,
    OPDBudget,
    OPDComponent,
    PhotonRates,
    RunContext,
    Scene,
    SimulationState,
    Wavefront,
)
from nullsim.stages.fringe_tracking import ClosedLoopFringeTracker


_DEFAULT_WAVELENGTH_GRID_UM: tuple[float, ...] = (1.20, 1.25, 1.30)
_DEFAULT_WAVELENGTH_CENTER_M: float = 1.25e-6


def _context(tmp_path: Path, *, seed: int = 0) -> RunContext:
    return RunContext(
        rng=np.random.default_rng(seed),
        config_hash="fringe-tracking-closed-loop",
        sweep_coord_tuple=(),
        instance_id="fringe_tracker",
        run_dir=tmp_path,
    )


def _stage(
    context: RunContext, **overrides: object
) -> ClosedLoopFringeTracker:
    # Phase 2: the production default is servo_bw_hz=None (auto-derive
    # from KILO's photon-limited optimum), which requires an upstream
    # ao.pyramid_wfs publishing 'ao_residual'. The unit tests in this
    # file build minimal states with no upstream AO stage, so we pin
    # the bandwidth to the pre-Phase-2 default here.
    overrides.setdefault("servo_bw_hz", 2000.0)
    # The piston servo residual needs the chip mode count for its sensing
    # efficiency; these minimal states carry no field.
    overrides.setdefault("n_modes", 24)
    return ClosedLoopFringeTracker(dict(overrides), context)


def _fringe_tracking_payload(result: SimulationState) -> dict[str, object]:
    for name, value in result.results.components.items():
        if name.startswith("fringe_tracking.closed_loop"):
            return dict(value)
    raise AssertionError("missing fringe tracking result component")


def _state(
    *,
    wavelength_grid_um: tuple[float, ...] = _DEFAULT_WAVELENGTH_GRID_UM,
    atmos_piston_rms_opd_nm: float | None = 100.0,
    upstream_name: str = "atmos_piston",
    extra_components: dict[str, OPDComponent] | None = None,
    diameter_m: float | None = 10.0,
    bright_port_rate_hz: float = 1.0e8,
    n_ports: int = 4,
    rates_hz: np.ndarray | None = None,
) -> SimulationState:
    state = SimulationState.empty({"wavelength_grid_um": wavelength_grid_um})

    if diameter_m is None:
        geometry = Geometry()
    else:
        geometry = Geometry(
            diameter_m=diameter_m,
            area_m2=math.pi * (diameter_m / 2.0) ** 2,
        )
    wavefront = Wavefront(
        wavelength_grid_um=wavelength_grid_um,
        r0_at_500nm_m=0.15,
    )

    components: dict[str, OPDComponent] = {}
    if atmos_piston_rms_opd_nm is not None:
        components[upstream_name] = OPDComponent(
            rms_opd_nm=atmos_piston_rms_opd_nm,
            reduction_stage="kolmogorov_screens",
        )
    if extra_components is not None:
        components.update(extra_components)

    total = (
        math.sqrt(
            sum(
                component.rms_opd_nm * component.rms_opd_nm
                for component in components.values()
                if not component.superseded
            )
        )
        if components
        else None
    )
    opd_budget = OPDBudget(components=components, total_rms_opd_nm=total)

    if rates_hz is None:
        rates_hz = np.full(
            (n_ports, len(wavelength_grid_um)),
            bright_port_rate_hz / (n_ports * len(wavelength_grid_um)),
            dtype=np.float64,
        )
    # Use the canonical bright_*/dark_* label convention emitted by the
    # detector stages (mkid._port_labels, snspd._port_labels). The FT stage
    # masks on these labels to extract bright-port shot-noise photons.
    # Default partition: one bright fringe-port, rest dark.
    n_p = rates_hz.shape[0]
    photon_rates = PhotonRates(
        wavelength_grid_um=wavelength_grid_um,
        port_labels=("bright_0",)
        + tuple(f"dark_{idx}" for idx in range(n_p - 1)),
        rates_hz=rates_hz,
    )

    return replace(
        state,
        geometry=geometry,
        wavefront=wavefront,
        opd_budget=opd_budget,
        photon_rates=photon_rates,
    )


def _with_ao_residual(
    state: SimulationState,
    *,
    temporal_nm: float,
    fitting_nm: float,
    wfs_noise_nm: float,
    subaperture_diameter_m: float = 1.93,
    wind_speed_m_s: float = 16.643,
    r0_500nm_m: float = 0.15,
) -> SimulationState:
    ao_payload = {
        "piston_opd_nm": {
            "temporal": temporal_nm,
            "fitting": fitting_nm,
            "wfs_noise": wfs_noise_nm,
            "total": math.sqrt(temporal_nm**2 + fitting_nm**2 + wfs_noise_nm**2),
        },
        "piston_subaperture_diameter_m": subaperture_diameter_m,
        "effective_wind_speed_m_s": wind_speed_m_s,
        "r0_500nm_m": r0_500nm_m,
    }
    return replace(
        state,
        wavefront=replace(state.wavefront).add_component("ao_residual", ao_payload),
    )


def _with_small_ao(state: SimulationState) -> SimulationState:
    return _with_ao_residual(state, temporal_nm=10.0, fitting_nm=3.0, wfs_noise_nm=2.0)


def test_closed_loop_supersedes_upstream_and_adds_residual_component(
    tmp_path: Path,
) -> None:
    stage = _stage(_context(tmp_path))
    state = _with_small_ao(_state())

    result = stage.apply(state)

    components = result.opd_budget.components
    assert "atmos_piston" in components
    assert components["atmos_piston"].superseded is True
    assert "fringe_tracking.closed_loop_residual" in components
    residual = components["fringe_tracking.closed_loop_residual"]
    assert residual.reduction_stage == "fringe_tracking.closed_loop"
    assert math.isfinite(residual.rms_opd_nm)
    assert residual.rms_opd_nm > 0.0


def test_closed_loop_total_rms_excludes_superseded_atmos_piston(
    tmp_path: Path,
) -> None:
    stage = _stage(_context(tmp_path))
    state = _with_small_ao(_state(atmos_piston_rms_opd_nm=200.0))

    result = stage.apply(state)

    residual_nm = result.opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm
    expected_total = residual_nm  # only the new residual contributes
    assert result.opd_budget.total_rms_opd_nm == pytest.approx(expected_total)
    assert result.opd_budget.total_rms_opd_nm < 200.0


def test_closed_loop_respects_explicit_superseded_component(
    tmp_path: Path,
) -> None:
    """When AO already superseded atmos_piston, FT corrects the AO residual."""

    extra = {
        "ao_temporal": OPDComponent(
            rms_opd_nm=10.6,
            reduction_stage="pyramid_wfs",
        ),
    }
    state = _state(
        atmos_piston_rms_opd_nm=100.0,
        extra_components=extra,
    )
    # Mark atmos_piston superseded as pyramid_wfs would
    components = dict(state.opd_budget.components)
    components["atmos_piston"] = replace(components["atmos_piston"], superseded=True)
    state = _with_small_ao(
        replace(
            state,
            opd_budget=replace(state.opd_budget, components=components),
        )
    )

    stage = _stage(
        _context(tmp_path),
        superseded_components=("ao_temporal",),
    )
    result = stage.apply(state)

    assert result.opd_budget.components["ao_temporal"].superseded is True
    # atmos_piston stays superseded from upstream stage
    assert result.opd_budget.components["atmos_piston"].superseded is True
    assert (
        result.opd_budget.components[
            "fringe_tracking.closed_loop_residual"
        ].rms_opd_nm
        > 0.0
    )


def test_closed_loop_supersedes_all_replaced_ao_piston_components(
    tmp_path: Path,
) -> None:
    extra = {
        "ao_temporal": OPDComponent(rms_opd_nm=10.0, reduction_stage="pyramid_wfs"),
        "ao_fitting": OPDComponent(rms_opd_nm=2.0, reduction_stage="pyramid_wfs"),
        "ao_wfs_noise": OPDComponent(rms_opd_nm=3.0, reduction_stage="pyramid_wfs"),
        "fiber_chromatic_dispersion": OPDComponent(
            rms_opd_nm=4.0,
            reduction_stage="transport.smf28",
        ),
    }
    state = _with_small_ao(
        _state(
            atmos_piston_rms_opd_nm=100.0,
            extra_components=extra,
        )
    )
    stage = _stage(_context(tmp_path))

    result = stage.apply(state)
    components = result.opd_budget.components

    for name in ("atmos_piston", "ao_temporal", "ao_fitting", "ao_wfs_noise"):
        assert components[name].superseded is True
    residual_nm = components["fringe_tracking.closed_loop_residual"].rms_opd_nm
    expected_total = math.sqrt(
        residual_nm**2 + components["fiber_chromatic_dispersion"].rms_opd_nm**2
    )
    assert result.opd_budget.total_rms_opd_nm == pytest.approx(expected_total)


@pytest.mark.stats
def test_closed_loop_high_bandwidth_drives_residual_to_shot_noise_floor(
    tmp_path: Path,
) -> None:
    """In the photon-rich limit, raising servo_bw cuts the lag-dominated total."""

    base_state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=500.0,
            bright_port_rate_hz=1.0e18,  # photon-rich so shot noise is negligible
        ),
        temporal_nm=500.0,
        fitting_nm=0.0,
        wfs_noise_nm=0.0,
    )

    stage_high_bw = _stage(
        _context(tmp_path),
        servo_bw_hz=1.0e6,
        predictive_lag_reduction=1.0,
    )
    stage_baseline = _stage(
        _context(tmp_path),
        servo_bw_hz=2.0e3,
        predictive_lag_reduction=1.0,
    )

    residual_high_bw = stage_high_bw.apply(base_state).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm
    residual_baseline = stage_baseline.apply(base_state).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm

    assert residual_high_bw < residual_baseline
    assert residual_high_bw > 0.0  # shot-noise floor remains positive


@pytest.mark.stats
def test_closed_loop_shot_noise_vanishes_in_photon_rich_limit(
    tmp_path: Path,
) -> None:
    """Very high photon rate should leave only the servo-lag floor."""

    state_rich = _with_small_ao(
        _state(
            atmos_piston_rms_opd_nm=500.0,
            bright_port_rate_hz=1.0e18,  # photon-rich regime
        )
    )
    state_starved = _with_small_ao(
        _state(
            atmos_piston_rms_opd_nm=500.0,
            bright_port_rate_hz=1.0e2,  # photon-starved regime
        )
    )

    stage = _stage(_context(tmp_path))

    residual_rich = stage.apply(state_rich).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm
    residual_starved = stage.apply(state_starved).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm

    assert residual_rich < residual_starved
    assert residual_rich > 0.0  # servo lag still binds


@pytest.mark.stats
def test_closed_loop_predictive_kalman_reduces_residual_in_lag_regime(
    tmp_path: Path,
) -> None:
    """predictive_lag_reduction=0.05 cuts residual sqrt(20)~4.47x in lag regime."""

    # Lag-only regime: photon-rich, no irreducible AO piston, and n_modes=2
    # so the sensing efficiency is 1 and no temporal piston is uncorrectable.
    state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=500.0,
            bright_port_rate_hz=1.0e18,
        ),
        temporal_nm=500.0,
        fitting_nm=0.0,
        wfs_noise_nm=0.0,
    )

    stage_leaky = _stage(
        _context(tmp_path),
        n_modes=2,
        predictive_lag_reduction=1.0,
    )
    stage_kalman = _stage(
        _context(tmp_path),
        n_modes=2,
        predictive_lag_reduction=0.05,
    )

    residual_leaky = stage_leaky.apply(state).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm
    residual_kalman = stage_kalman.apply(state).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm

    # Variance ratio = 0.05 => sigma ratio = sqrt(20) ~= 4.472.
    ratio = residual_leaky / residual_kalman
    assert ratio == pytest.approx(math.sqrt(20.0), rel=1.0e-6)


@pytest.mark.stats
def test_closed_loop_shot_variance_halves_when_photon_rate_doubles(
    tmp_path: Path,
) -> None:
    """Doubling the photon rate halves sigma^2_shot (Shao-Colavita)."""

    # Zero AO piston breakdown: the residual is pure shot noise.
    state_low = _with_ao_residual(
        _state(atmos_piston_rms_opd_nm=0.0, bright_port_rate_hz=1.0e6),
        temporal_nm=0.0,
        fitting_nm=0.0,
        wfs_noise_nm=0.0,
    )
    state_high = _with_ao_residual(
        _state(atmos_piston_rms_opd_nm=0.0, bright_port_rate_hz=2.0e6),
        temporal_nm=0.0,
        fitting_nm=0.0,
        wfs_noise_nm=0.0,
    )

    stage = _stage(_context(tmp_path))

    residual_low = stage.apply(state_low).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm
    residual_high = stage.apply(state_high).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm

    # sigma^2_shot halves -> sigma_shot reduces by sqrt(2).
    ratio = residual_low / residual_high
    assert ratio == pytest.approx(math.sqrt(2.0), rel=1.0e-9)


@pytest.mark.stats
def test_closed_loop_lag_variance_drops_by_2_pow_5over3_when_servo_doubles(
    tmp_path: Path,
) -> None:
    """Doubling f_servo reduces sigma^2_lag by 2^(5/3) ~= 3.175x (Conan)."""

    # Lag-dominated regime: photon-rich, large piston, modest baseline servo.
    # bright_port_rate_hz is spread across 4 ports in _state but only the
    # `bright_0` port now contributes to FT shot noise (after the bright-port
    # masking fix), so bump the rate enough that shot-noise contribution stays
    # negligible vs the lag-dominated 2^(5/3) variance ratio.
    state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=500.0,
            bright_port_rate_hz=1.0e18,
        ),
        temporal_nm=500.0,
        fitting_nm=0.0,
        wfs_noise_nm=0.0,
    )

    stage_baseline = _stage(
        _context(tmp_path),
        servo_bw_hz=1.0e3,
        n_modes=2,
        predictive_lag_reduction=1.0,
    )
    stage_doubled = _stage(
        _context(tmp_path),
        servo_bw_hz=2.0e3,
        n_modes=2,
        predictive_lag_reduction=1.0,
    )

    residual_baseline = stage_baseline.apply(state).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm
    residual_doubled = stage_doubled.apply(state).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm

    # variance ratio = 2^(5/3), sigma ratio = 2^(5/6)
    sigma_ratio = residual_baseline / residual_doubled
    assert sigma_ratio == pytest.approx(2.0 ** (5.0 / 6.0), rel=1.0e-6)



def test_closed_loop_rejects_legacy_servo_lag_model(tmp_path: Path) -> None:
    """use_full_piston_servo_residual=false selected a lag model with no r0.

    Its (f_piston/f_servo)^(5/3) rad^2 lag variance ignored r0 and the
    upstream piston, so the OPD residual scaled with wavelength. The flag now
    defaults to true and false is refused with the reason.
    """

    assert _stage(_context(tmp_path)).params_model.use_full_piston_servo_residual
    with pytest.raises(ValidationError, match="ignores r0"):
        _stage(_context(tmp_path), use_full_piston_servo_residual=False)


def test_closed_loop_shao_colavita_matches_kilo_formula(tmp_path: Path) -> None:
    """Regression test for Tier 2.2 Shao-Colavita fix.

    KILO ``shot_noise_phase_variance_per_frame`` (kilo/fringe_tracking.py:67-95)
    gives ``(N_s + N_d) / (V² × N_s²)`` per channel and ``/n_spectral_channels``
    for cross-channel averaging. Pre-fix nullsim used
    ``1 / (V² × n_spectral_eff × N_s × 2π²)`` which is off by ~158× from
    KILO for typical KILO Keck params.
    """
    # ``_state`` spreads ``bright_port_rate_hz`` uniformly across n_ports;
    # one port (``bright_0``) feeds the FT shot-noise budget so the actual
    # bright-rate seen by the stage is ``bright_port_rate_hz / n_ports``.
    total_rate_hz = 1.0e7
    n_ports = 4
    bright_rate_hz = total_rate_hz / n_ports
    visibility = 0.9
    n_spectral_channels = 10
    servo_bw = 2000.0
    state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=0.0,
            bright_port_rate_hz=total_rate_hz,
            n_ports=n_ports,
        ),
        temporal_nm=0.0,  # zero AO piston: the residual is pure shot noise
        fitting_nm=0.0,
        wfs_noise_nm=0.0,
    )
    stage = _stage(
        _context(tmp_path),
        servo_bw_hz=servo_bw,
        fringe_visibility=visibility,
        n_spectral_channels=n_spectral_channels,
        predictive_lag_reduction=1.0,
    )
    residual_nm = stage.apply(state).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm

    # KILO analytic: N_s = rate_per_channel × tau
    tau = 1.0 / (2.0 * servo_bw)
    n_signal = (bright_rate_hz / n_spectral_channels) * tau
    sigma2_per_channel = n_signal / (visibility ** 2 * n_signal ** 2)
    # KILO_PARITY_PLAN §2.5: the closed_loop stage now multiplies the
    # per-channel-averaged shot variance by π/2 (KILO
    # ``piston_servo_residual`` noise-equivalent gain integral,
    # ``kilo/fringe_tracking.py:439-443``).
    sigma2_shot_rad2 = (math.pi / 2.0) * sigma2_per_channel / n_spectral_channels

    expected_rms_nm = math.sqrt(sigma2_shot_rad2) * (
        _representative_wavelength_m_default() * 1.0e9 / (2.0 * math.pi)
    )
    assert residual_nm == pytest.approx(expected_rms_nm, rel=1.0e-6)


def test_closed_loop_fraction_half_reproduces_legacy_full_residual(
    tmp_path: Path,
) -> None:
    """With f_3dB=f_sample/2, the explicit-bandwidth path is pre-change exact."""

    servo_bw = 2000.0
    visibility = 0.9
    n_spectral_channels = 20
    n_spectral_eff = 2.5
    n_modes = 24
    predictive_lag_reduction = 1.0
    state = _state(
        atmos_piston_rms_opd_nm=200.0,
        diameter_m=10.0,
        bright_port_rate_hz=1.0e8,
        n_ports=4,
    )
    ao_payload = {
        "piston_opd_nm": {
            "temporal": 100.0,
            "fitting": 30.0,
            "wfs_noise": 20.0,
            "total": math.sqrt(100.0**2 + 30.0**2 + 20.0**2),
        },
        "piston_subaperture_diameter_m": 1.93,
        "effective_wind_speed_m_s": 10.0,
        "r0_500nm_m": 0.15,
    }
    state = replace(
        state,
        wavefront=replace(state.wavefront).add_component("ao_residual", ao_payload),
    )
    stage = _stage(
        _context(tmp_path),
        servo_bw_hz=servo_bw,
        servo_bandwidth_fraction=0.5,
        use_full_piston_servo_residual=True,
        n_modes=n_modes,
        n_spectral_channels=n_spectral_channels,
        n_spectral_eff=n_spectral_eff,
        fringe_visibility=visibility,
        predictive_lag_reduction=predictive_lag_reduction,
    )

    result = stage.apply(state)
    residual_nm = result.opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm
    payload = _fringe_tracking_payload(result)

    bright_rate_hz = 1.0e8 / 4.0
    tau = 1.0 / (2.0 * servo_bw)
    n_signal = (bright_rate_hz / n_spectral_channels) * tau
    sigma2_per_channel = n_signal / (visibility**2 * n_signal**2)
    sigma2_photon = (math.pi / 2.0) * sigma2_per_channel / n_spectral_channels
    eta = min(2.0 * 1.0 * n_spectral_eff, float(n_modes - 1)) / float(n_modes - 1)
    sigma2_temporal = (2.0 * math.pi * 100.0e-9 / _DEFAULT_WAVELENGTH_CENTER_M) ** 2
    sigma2_fitting = (2.0 * math.pi * 30.0e-9 / _DEFAULT_WAVELENGTH_CENTER_M) ** 2
    sigma2_wfs = (2.0 * math.pi * 20.0e-9 / _DEFAULT_WAVELENGTH_CENTER_M) ** 2
    f_piston_hz = 0.134 * 10.0 / 1.93
    sigma2_lag = (
        predictive_lag_reduction
        * eta
        * sigma2_temporal
        * (f_piston_hz / servo_bw) ** (5.0 / 3.0)
    )
    sigma2_iid = (
        sigma2_lag
        + sigma2_photon
        + (1.0 - eta) * sigma2_temporal
        + sigma2_fitting
        + sigma2_wfs
    )
    sigma2_uncorrected = sigma2_temporal + sigma2_fitting + sigma2_wfs
    expected_nm = math.sqrt(min(sigma2_iid, sigma2_uncorrected)) * (
        _DEFAULT_WAVELENGTH_CENTER_M * 1.0e9 / (2.0 * math.pi)
    )

    assert residual_nm == pytest.approx(expected_nm, rel=1.0e-6)
    assert payload["f_sample_hz"] == pytest.approx(2.0 * servo_bw)
    assert payload["f_3db_hz"] == pytest.approx(servo_bw)
    assert payload["residual_common_differential_nm"] == pytest.approx(0.0)


def test_closed_loop_disturbances_publish_common_mode_split(
    tmp_path: Path,
) -> None:
    """Inter-telescope piston and vibrations are common differential terms.

    With a small intra-pupil AO piston residual, the published total is
    dominated by the common differential disturbances and the vibration
    lines outweigh the inter-telescope piston after the servo.
    """

    state = _state(
        atmos_piston_rms_opd_nm=200.0,
        diameter_m=10.0,
        bright_port_rate_hz=1.0e8,
        n_ports=4,
    )
    ao_payload = {
        "piston_opd_nm": {
            "temporal": 16.0,
            "fitting": 8.0,
            "wfs_noise": 6.0,
            "total": math.sqrt(16.0**2 + 8.0**2 + 6.0**2),
        },
        "piston_subaperture_diameter_m": 1.93,
        "effective_wind_speed_m_s": 16.643,
        "r0_500nm_m": 0.15,
    }
    state = replace(
        state,
        wavefront=replace(state.wavefront).add_component("ao_residual", ao_payload),
    )
    stage = ClosedLoopFringeTracker(
        {
            "servo_bw_hz": None,
            "use_full_piston_servo_residual": True,
            "n_modes": 24,
            "n_spectral_channels": 20,
            "fringe_visibility": 0.9,
            "predictive_lag_reduction": 0.33,
            "inter_telescope_piston": True,
            "outer_scale_m": 25.0,
            "vibration_line_frequencies_hz": (12.0, 29.0, 58.0, 88.0, 150.0, 200.0),
            "vibration_line_rms_nm": (30.0, 40.0, 25.0, 20.0, 10.0, 10.0),
            "vibration_broadband_rms_nm": 30.0,
        },
        _context(tmp_path),
    )

    result = stage.apply(state)
    payload = _fringe_tracking_payload(result)

    assert payload["servo_bandwidth_source"] == "auto"
    assert payload["f_3db_hz"] == pytest.approx(
        payload["f_sample_hz"] * payload["servo_bandwidth_fraction"]
    )
    assert 20.0 <= payload["f_sample_hz"] <= payload["sample_rate_max_hz"]
    assert 25.0 < payload["residual_rms_opd_nm"] < 60.0
    assert payload["residual_common_differential_nm"] > 0.0
    assert payload["sigma_vibration_residual_nm"] > payload[
        "sigma_inter_telescope_residual_nm"
    ]
    assert payload["residual_common_differential_nm"] > payload[
        "residual_iid_per_mode_nm"
    ]


def test_closed_loop_sample_rate_optimizer_lands_interior(tmp_path: Path) -> None:
    """The numeric sample-rate scan finds an interior photon/disturbance optimum.

    A faint bright-port budget makes the per-frame photon term grow with sample
    rate while the disturbance rejection improves, so the total residual
    variance has a true interior minimum (not pinned to either grid endpoint).
    """

    state = _state(
        atmos_piston_rms_opd_nm=200.0,
        diameter_m=10.0,
        bright_port_rate_hz=2.0e5,
        n_ports=4,
    )
    ao_payload = {
        "piston_opd_nm": {
            "temporal": 100.0,
            "fitting": 30.0,
            "wfs_noise": 20.0,
            "total": math.sqrt(100.0**2 + 30.0**2 + 20.0**2),
        },
        "piston_subaperture_diameter_m": 1.93,
        "effective_wind_speed_m_s": 16.643,
        "r0_500nm_m": 0.15,
    }
    state = replace(
        state,
        wavefront=replace(state.wavefront).add_component("ao_residual", ao_payload),
    )
    stage = ClosedLoopFringeTracker(
        {
            "servo_bw_hz": None,
            "use_full_piston_servo_residual": True,
            "n_modes": 24,
            "n_spectral_channels": 20,
            "fringe_visibility": 0.9,
            "predictive_lag_reduction": 0.33,
            "sample_rate_max_hz": 10000.0,
            "inter_telescope_piston": True,
            "outer_scale_m": 25.0,
            "vibration_line_frequencies_hz": (12.0, 29.0, 58.0, 88.0, 150.0, 200.0),
            "vibration_line_rms_nm": (30.0, 40.0, 25.0, 20.0, 10.0, 10.0),
            "vibration_broadband_rms_nm": 30.0,
        },
        _context(tmp_path),
    )

    result = stage.apply(state)
    payload = _fringe_tracking_payload(result)

    f_sample = payload["f_sample_hz"]
    f_sample_max = payload["sample_rate_max_hz"]
    assert payload["servo_bandwidth_source"] == "auto"
    assert 20.0 < f_sample < f_sample_max

    residual_opt_nm = payload["residual_rms_opd_nm"]

    low_payload = _fringe_tracking_payload(
        ClosedLoopFringeTracker(
            {
                "servo_bw_hz": 0.05 * 20.0,
                "use_full_piston_servo_residual": True,
                "n_modes": 24,
                "n_spectral_channels": 20,
                "fringe_visibility": 0.9,
                "predictive_lag_reduction": 0.33,
                "inter_telescope_piston": True,
                "outer_scale_m": 25.0,
                "vibration_line_frequencies_hz": (
                    12.0,
                    29.0,
                    58.0,
                    88.0,
                    150.0,
                    200.0,
                ),
                "vibration_line_rms_nm": (30.0, 40.0, 25.0, 20.0, 10.0, 10.0),
                "vibration_broadband_rms_nm": 30.0,
            },
            _context(tmp_path),
        ).apply(state)
    )
    high_payload = _fringe_tracking_payload(
        ClosedLoopFringeTracker(
            {
                "servo_bw_hz": 0.05 * f_sample_max,
                "use_full_piston_servo_residual": True,
                "n_modes": 24,
                "n_spectral_channels": 20,
                "fringe_visibility": 0.9,
                "predictive_lag_reduction": 0.33,
                "inter_telescope_piston": True,
                "outer_scale_m": 25.0,
                "vibration_line_frequencies_hz": (
                    12.0,
                    29.0,
                    58.0,
                    88.0,
                    150.0,
                    200.0,
                ),
                "vibration_line_rms_nm": (30.0, 40.0, 25.0, 20.0, 10.0, 10.0),
                "vibration_broadband_rms_nm": 30.0,
            },
            _context(tmp_path),
        ).apply(state)
    )

    assert residual_opt_nm <= low_payload["residual_rms_opd_nm"]
    assert residual_opt_nm <= high_payload["residual_rms_opd_nm"]


def test_closed_loop_control_model_classical_preserves_default_results(
    tmp_path: Path,
) -> None:
    state = _with_ao_residual(
        _state(atmos_piston_rms_opd_nm=200.0, bright_port_rate_hz=1.0e8),
        temporal_nm=16.0,
        fitting_nm=8.0,
        wfs_noise_nm=6.0,
    )
    common_params = {
        "servo_bw_hz": 1000.0,
        "use_full_piston_servo_residual": True,
        "n_modes": 24,
        "n_spectral_channels": 20,
        "fringe_visibility": 0.9,
        "predictive_lag_reduction": 0.33,
        "inter_telescope_piston": True,
        "outer_scale_m": 25.0,
        "vibration_line_frequencies_hz": (12.0, 29.0, 58.0, 88.0, 150.0, 200.0),
        "vibration_line_rms_nm": (30.0, 40.0, 25.0, 20.0, 10.0, 10.0),
        "vibration_broadband_rms_nm": 30.0,
    }

    default_payload = _fringe_tracking_payload(
        ClosedLoopFringeTracker(common_params, _context(tmp_path)).apply(state)
    )
    classical_payload = _fringe_tracking_payload(
        ClosedLoopFringeTracker(
            {**common_params, "control_model": "classical"},
            _context(tmp_path),
        ).apply(state)
    )

    for key in (
        "residual_rms_opd_nm",
        "residual_common_differential_nm",
        "residual_iid_per_mode_nm",
        "servo_bandwidth_hz",
        "sigma2_photon_rad2",
    ):
        assert classical_payload[key] == pytest.approx(default_payload[key], rel=1e-12)


def test_closed_loop_classical_accelerometer_fusion_reduces_vibration_variance(
    tmp_path: Path,
) -> None:
    state = _with_small_ao(
        _state(
            atmos_piston_rms_opd_nm=200.0,
            diameter_m=10.0,
            bright_port_rate_hz=1.0e8,
            n_ports=4,
        )
    )
    common_params = {
        "servo_bw_hz": 100.0,
        "control_model": "classical",
        "vibration_broadband_rms_nm": 30.0,
        "fusion_coherent_fraction": 0.7,
        "fusion_broadband_suppression": 10.0,
        "n_modes": 24,
    }

    raw_payload = _fringe_tracking_payload(
        ClosedLoopFringeTracker(common_params, _context(tmp_path)).apply(state)
    )
    fused_payload = _fringe_tracking_payload(
        ClosedLoopFringeTracker(
            {**common_params, "accelerometer_fusion": True},
            _context(tmp_path),
        ).apply(state)
    )

    expected_variance_fraction = 0.7 / 10.0**2 + 0.3
    assert fused_payload["sigma2_vibration_rad2"] < raw_payload[
        "sigma2_vibration_rad2"
    ]
    assert (
        fused_payload["sigma2_vibration_rad2"]
        / raw_payload["sigma2_vibration_rad2"]
    ) == pytest.approx(expected_variance_fraction, rel=1.0e-12)


def test_closed_loop_photon_kalman_j4_defaults_land_in_band(
    tmp_path: Path,
) -> None:
    per_port_rate_hz = (
        _DEFAULT_WAVELENGTH_CENTER_M / (2.0 * math.pi * 0.9 * 1.29e-10)
    ) ** 2
    state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=200.0,
            diameter_m=10.0,
            bright_port_rate_hz=4.0 * per_port_rate_hz,
            n_ports=4,
        ),
        temporal_nm=1.0,
        fitting_nm=1.0,
        wfs_noise_nm=1.0,
    )
    stage = ClosedLoopFringeTracker(
        {
            "control_model": "photon_kalman",
            "use_full_piston_servo_residual": True,
            "n_modes": 24,
            "n_spectral_channels": 20,
            "fringe_visibility": 0.9,
            "inter_telescope_piston": True,
            "outer_scale_m": 25.0,
            "vibration_line_frequencies_hz": (12.0, 29.0, 58.0, 88.0, 150.0, 200.0),
            "vibration_line_rms_nm": (30.0, 40.0, 25.0, 20.0, 10.0, 10.0),
            "vibration_broadband_rms_nm": 30.0,
            "accelerometer_fusion": True,
        },
        _context(tmp_path),
    )

    payload = _fringe_tracking_payload(stage.apply(state))

    assert payload["control_model"] == "photon_kalman"
    assert 10.0 < payload["residual_common_differential_nm"] < 16.0
    assert 5.0e-5 < payload["photon_kalman_window_s"] < 5.0e-4
    assert payload["servo_bandwidth_hz"] == pytest.approx(
        1.0 / (2.0 * (payload["photon_kalman_window_s"] + 5.0e-5)),
        rel=1.0e-9,
    )
    assert payload["photon_kalman_estimation_nm"] > 0.0
    assert payload["photon_kalman_prediction_nm"] > 0.0
    assert payload["photon_kalman_line_floor_nm"] == pytest.approx(
        math.sqrt(6.0) * 2.0,
        rel=1.0e-12,
    )
    assert payload["tracker_rate_clipped"] is False


def test_closed_loop_photon_kalman_starved_rate_slows_loop(
    tmp_path: Path,
) -> None:
    per_port_rate_hz = (
        _DEFAULT_WAVELENGTH_CENTER_M / (2.0 * math.pi * 0.9 * 1.29e-10)
    ) ** 2
    base_state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=200.0,
            diameter_m=10.0,
            bright_port_rate_hz=4.0 * per_port_rate_hz,
            n_ports=4,
        ),
        temporal_nm=1.0,
        fitting_nm=1.0,
        wfs_noise_nm=1.0,
    )
    starved_state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=200.0,
            diameter_m=10.0,
            bright_port_rate_hz=4.0 * per_port_rate_hz / 1000.0,
            n_ports=4,
        ),
        temporal_nm=1.0,
        fitting_nm=1.0,
        wfs_noise_nm=1.0,
    )
    params = {
        "control_model": "photon_kalman",
        "use_full_piston_servo_residual": True,
        "n_modes": 24,
        "n_spectral_channels": 20,
        "fringe_visibility": 0.9,
        "inter_telescope_piston": True,
        "outer_scale_m": 25.0,
        "vibration_line_frequencies_hz": (12.0, 29.0, 58.0, 88.0, 150.0, 200.0),
        "vibration_line_rms_nm": (30.0, 40.0, 25.0, 20.0, 10.0, 10.0),
        "vibration_broadband_rms_nm": 30.0,
        "accelerometer_fusion": True,
    }

    baseline_payload = _fringe_tracking_payload(
        ClosedLoopFringeTracker(params, _context(tmp_path)).apply(base_state)
    )
    starved_payload = _fringe_tracking_payload(
        ClosedLoopFringeTracker(params, _context(tmp_path)).apply(starved_state)
    )

    assert starved_payload["residual_common_differential_nm"] > baseline_payload[
        "residual_common_differential_nm"
    ]
    assert starved_payload["photon_kalman_window_s"] > baseline_payload[
        "photon_kalman_window_s"
    ]


def test_closed_loop_photon_kalman_snspd_rate_cap(
    tmp_path: Path,
) -> None:
    state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=200.0,
            diameter_m=10.0,
            bright_port_rate_hz=16.0 * 4.3e7,
            n_ports=4,
        ),
        temporal_nm=1.0,
        fitting_nm=1.0,
        wfs_noise_nm=1.0,
    )
    common_params = {
        "control_model": "photon_kalman",
        "use_full_piston_servo_residual": True,
        "n_modes": 24,
        "n_spectral_channels": 20,
        "fringe_visibility": 0.9,
        "inter_telescope_piston": True,
        "outer_scale_m": 25.0,
        "vibration_line_frequencies_hz": (12.0, 29.0, 58.0, 88.0, 150.0, 200.0),
        "vibration_line_rms_nm": (30.0, 40.0, 25.0, 20.0, 10.0, 10.0),
        "vibration_broadband_rms_nm": 30.0,
        "accelerometer_fusion": True,
    }

    clipped = _fringe_tracking_payload(
        ClosedLoopFringeTracker(
            {**common_params, "tracker_n_detectors_per_port": 1},
            _context(tmp_path),
        ).apply(state)
    )
    unclipped = _fringe_tracking_payload(
        ClosedLoopFringeTracker(
            {**common_params, "tracker_n_detectors_per_port": 4},
            _context(tmp_path),
        ).apply(state)
    )

    assert clipped["tracker_rate_clipped"] is True
    assert clipped["tracker_rate_per_port_hz"] == pytest.approx(1.72e8)
    assert clipped["tracker_usable_rate_per_port_hz"] == pytest.approx(1.0e8)
    assert unclipped["tracker_rate_clipped"] is False
    assert unclipped["tracker_usable_rate_per_port_hz"] == pytest.approx(1.72e8)
    assert clipped["residual_common_differential_nm"] > unclipped[
        "residual_common_differential_nm"
    ]


def _representative_wavelength_m_default() -> float:
    """Match the default ``_state`` wavelength grid centroid (1.25 µm)."""
    return 1.25e-6


def test_closed_loop_uses_effective_baseline_param_override(
    tmp_path: Path,
) -> None:
    """Effective baseline Param overrides geometry.diameter_m for f_piston."""

    state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=500.0,
            diameter_m=10.0,
            bright_port_rate_hz=1.0e18,
        ),
        temporal_nm=500.0,
        fitting_nm=0.0,
        wfs_noise_nm=0.0,
        subaperture_diameter_m=10.0,
    )

    stage_geom = _stage(_context(tmp_path), n_modes=2, predictive_lag_reduction=1.0)
    stage_override = _stage(
        _context(tmp_path),
        effective_baseline_m=20.0,  # 2x baseline => f_piston halved
        n_modes=2,
        predictive_lag_reduction=1.0,
    )

    residual_geom = stage_geom.apply(state).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm
    residual_override = stage_override.apply(state).opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm

    # f_piston halved => sigma^2_lag drops by 2^(5/3); sigma by 2^(5/6).
    assert residual_geom / residual_override == pytest.approx(
        2.0 ** (5.0 / 6.0), rel=1.0e-6
    )


def test_closed_loop_raises_when_upstream_component_missing(
    tmp_path: Path,
) -> None:
    state = _state(atmos_piston_rms_opd_nm=None)
    stage = _stage(_context(tmp_path))

    with pytest.raises(ValueError, match="atmos_piston"):
        stage.apply(state)


def test_closed_loop_raises_when_photon_rates_missing(tmp_path: Path) -> None:
    state = _state()
    state = replace(
        state,
        photon_rates=PhotonRates(
            wavelength_grid_um=_DEFAULT_WAVELENGTH_GRID_UM,
            port_labels=(),
            rates_hz=None,
        ),
    )
    stage = _stage(_context(tmp_path))

    with pytest.raises(ValueError, match="photon_rates"):
        stage.apply(state)


def test_closed_loop_raises_when_geometry_diameter_missing(tmp_path: Path) -> None:
    state = _state(diameter_m=None)
    state = replace(state, geometry=Geometry())
    stage = _stage(_context(tmp_path))

    with pytest.raises(ValueError, match="effective_baseline_m"):
        stage.apply(state)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"servo_bw_hz": -1.0}, "servo_bw_hz"),
        ({"fringe_visibility": 1.5}, "fringe_visibility"),
        ({"fringe_visibility": 0.0}, "fringe_visibility"),
        ({"n_spectral_channels": 0}, "n_spectral_channels"),
        ({"n_spectral_eff": -2.5}, "n_spectral_eff"),
        ({"predictive_lag_reduction": 0.0}, "predictive_lag_reduction"),
        ({"predictive_lag_reduction": 1.5}, "predictive_lag_reduction"),
        ({"wind_speed_m_s": -10.0}, "wind_speed_m_s"),
        ({"superseded_components": ()}, "superseded_components"),
        ({"fiber_opd_rms_nm": -1.0}, "fiber_opd_rms_nm"),
        ({"fiber_correlation_time_s": 0.0}, "fiber_correlation_time_s"),
        ({"fiber_opd_rms_nm": 50.0}, "photon_kalman"),
    ],
)
def test_closed_loop_params_validation(
    tmp_path: Path, overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        _stage(_context(tmp_path), **overrides)


def test_closed_loop_auto_bandwidth_uses_subaperture_f_char(tmp_path: Path) -> None:
    """Phase 2: servo_bw_hz=None auto-derives from KILO's photon-limited
    optimum and f_char uses the subaperture diameter published by
    upstream ao.pyramid_wfs."""

    # Build a state with an ao_residual component that mirrors what
    # pyramid_wfs publishes.
    state = _state(
        atmos_piston_rms_opd_nm=200.0,
        diameter_m=10.0,
        bright_port_rate_hz=1.0e8,
        n_ports=4,
    )
    ao_payload = {
        "piston_opd_nm": {
            "temporal": 100.0,
            "fitting": 30.0,
            "wfs_noise": 20.0,
            "total": math.sqrt(100.0**2 + 30.0**2 + 20.0**2),
        },
        "piston_subaperture_diameter_m": 1.93,
    }
    wavefront = replace(
        state.wavefront,
        strehl_ratio=tuple(0.9 for _ in state.field.wavelength_grid_um),
    ).add_component("ao_residual", ao_payload)
    state = replace(state, wavefront=wavefront)

    stage = ClosedLoopFringeTracker(
        {
            "servo_bw_hz": None,
            "use_full_piston_servo_residual": True,
            "n_modes": 24,
            "n_spectral_channels": 20,
            "fringe_visibility": 0.9,
            "wind_speed_m_s": 10.0,
            "predictive_lag_reduction": 1.0,
        },
        _context(tmp_path),
    )
    result = stage.apply(state)

    payload: dict[str, float] | None = None
    for name, value in result.results.components.items():
        if name.startswith("fringe_tracking.closed_loop"):
            payload = value
            break
    assert payload is not None
    assert payload["servo_bandwidth_source"] == "auto"
    # f_char = 0.134 * 10 / 1.93 ~ 0.694 (subaperture, not full aperture).
    assert payload["f_piston_hz"] == pytest.approx(0.134 * 10.0 / 1.93, rel=1e-12)
    # Auto-bandwidth in the J=4 Keck regime is ~10 Hz - 1 kHz.
    assert 5.0 < payload["servo_bandwidth_hz"] < 5000.0


def test_closed_loop_f_char_prefers_ao_effective_wind_payload(tmp_path: Path) -> None:
    state = _state(
        atmos_piston_rms_opd_nm=200.0,
        diameter_m=10.0,
        bright_port_rate_hz=1.0e8,
        n_ports=4,
    )
    ao_payload = {
        "piston_opd_nm": {
            "temporal": 100.0,
            "fitting": 30.0,
            "wfs_noise": 20.0,
            "total": math.sqrt(100.0**2 + 30.0**2 + 20.0**2),
        },
        "piston_subaperture_diameter_m": 2.0,
        "effective_wind_speed_m_s": 25.0,
    }
    wavefront = replace(state.wavefront).add_component("ao_residual", ao_payload)
    state = replace(state, wavefront=wavefront)

    stage = _stage(
        _context(tmp_path),
        use_full_piston_servo_residual=True,
        n_modes=24,
        n_spectral_channels=20,
        wind_speed_m_s=10.0,
        predictive_lag_reduction=1.0,
    )
    result = stage.apply(state)

    payload = next(
        value
        for name, value in result.results.components.items()
        if name.startswith("fringe_tracking.closed_loop")
    )
    assert payload["f_piston_hz"] == pytest.approx(0.134 * 25.0 / 2.0, rel=1e-12)


def test_closed_loop_auto_bandwidth_ignores_dark_port_rates(tmp_path: Path) -> None:
    """Only bright_* ports should enter the photon-limited bandwidth estimate."""

    bright_spectrum = np.full(3, 1.0e8 / 3.0, dtype=np.float64)
    no_dark_rates = np.vstack(
        [
            bright_spectrum,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        ],
    )
    bright_with_large_dark_rates = np.vstack(
        [
            bright_spectrum,
            np.full(3, 1.0e12, dtype=np.float64),
            np.full(3, 1.0e12, dtype=np.float64),
        ],
    )

    def _with_auto_ao(state: SimulationState) -> SimulationState:
        ao_payload = {
            "piston_opd_nm": {
                "temporal": 100.0,
                "fitting": 30.0,
                "wfs_noise": 20.0,
                "total": math.sqrt(100.0**2 + 30.0**2 + 20.0**2),
            },
            "piston_subaperture_diameter_m": 1.93,
        }
        wavefront = replace(
            state.wavefront,
            strehl_ratio=tuple(0.9 for _ in state.field.wavelength_grid_um),
        ).add_component("ao_residual", ao_payload)
        return replace(state, wavefront=wavefront)

    def _auto_bandwidth_hz(state: SimulationState) -> float:
        stage = ClosedLoopFringeTracker(
            {
                "servo_bw_hz": None,
                "use_full_piston_servo_residual": True,
                "n_modes": 24,
                "n_spectral_channels": 20,
                "fringe_visibility": 0.9,
                "wind_speed_m_s": 10.0,
                "predictive_lag_reduction": 1.0,
            },
            _context(tmp_path),
        )
        result = stage.apply(state)
        for name, value in result.results.components.items():
            if name.startswith("fringe_tracking.closed_loop"):
                return float(value["servo_bandwidth_hz"])
        raise AssertionError("missing fringe tracking result component")

    baseline = _auto_bandwidth_hz(_with_auto_ao(_state(rates_hz=no_dark_rates)))
    with_dark = _auto_bandwidth_hz(
        _with_auto_ao(_state(rates_hz=bright_with_large_dark_rates)),
    )

    assert with_dark == pytest.approx(baseline, rel=1e-12)


def test_closed_loop_pinned_bandwidth_marks_source_as_params(tmp_path: Path) -> None:
    """Pinning servo_bw_hz explicitly bypasses the sample-rate optimizer."""

    state = _state(
        atmos_piston_rms_opd_nm=200.0,
        diameter_m=10.0,
        bright_port_rate_hz=1.0e8,
        n_ports=4,
    )
    ao_payload = {
        "piston_opd_nm": {
            "temporal": 100.0,
            "fitting": 30.0,
            "wfs_noise": 20.0,
            "total": math.sqrt(100.0**2 + 30.0**2 + 20.0**2),
        },
        "piston_subaperture_diameter_m": 1.93,
        "effective_wind_speed_m_s": 10.0,
        "r0_500nm_m": 0.15,
    }
    state = replace(
        state,
        wavefront=replace(state.wavefront).add_component("ao_residual", ao_payload),
    )
    common_params = {
        "use_full_piston_servo_residual": True,
        "n_modes": 24,
        "n_spectral_channels": 20,
        "fringe_visibility": 0.9,
        "predictive_lag_reduction": 0.33,
    }
    pinned_stage = ClosedLoopFringeTracker(
        {
            **common_params,
            "servo_bw_hz": 1500.0,
        },
        _context(tmp_path),
    )
    auto_stage = ClosedLoopFringeTracker(
        {
            **common_params,
            "servo_bw_hz": None,
        },
        _context(tmp_path),
    )

    payload = _fringe_tracking_payload(pinned_stage.apply(state))
    auto_payload = _fringe_tracking_payload(auto_stage.apply(state))

    assert payload["servo_bandwidth_source"] == "params"
    assert payload["servo_bandwidth_hz"] == pytest.approx(1500.0)
    assert payload["f_3db_hz"] == pytest.approx(1500.0)
    assert payload["f_sample_hz"] == pytest.approx(
        1500.0 / payload["servo_bandwidth_fraction"]
    )
    assert auto_payload["servo_bandwidth_source"] == "auto"
    assert auto_payload["f_3db_hz"] != pytest.approx(payload["f_3db_hz"])


def test_closed_loop_simultaneous_bands_scale_ft_photon_budget(
    tmp_path: Path,
) -> None:
    """J/H/K simultaneous operation improves the FT shot-noise budget."""

    state = _with_ao_residual(
        _state(atmos_piston_rms_opd_nm=0.0, bright_port_rate_hz=1.0e6),
        temporal_nm=0.0,
        fitting_nm=0.0,
        wfs_noise_nm=0.0,
    )
    state = replace(state, scene=Scene(star_jmag=5.0))

    single = _stage(_context(tmp_path), servo_bw_hz=2000.0)
    multi = _stage(
        _context(tmp_path),
        servo_bw_hz=2000.0,
        simultaneous_science_bands=("J", "H", "K"),
        simultaneous_science_band_transmissions=(0.985, 0.97, 0.92),
    )

    single_result = single.apply(state)
    multi_result = multi.apply(state)
    single_residual = single_result.opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm
    multi_residual = multi_result.opd_budget.components[
        "fringe_tracking.closed_loop_residual"
    ].rms_opd_nm

    payload = next(
        value
        for name, value in multi_result.results.components.items()
        if name.startswith("fringe_tracking.closed_loop")
    )
    assert payload["simultaneous_science_bands"] == ("J", "H", "K")
    assert payload["simultaneous_science_band_rate_scale"] > 1.0
    assert multi_residual < single_residual

    # OPD information per photon scales as 1/lambda^2 (row 44): each band
    # counts N_b T_b (lambda_ref / lambda_b)^2 photons at the 1.25 um
    # reference, over the unweighted current-grid rate.
    from nullsim.physics.photometry import photon_rate_per_m2_per_bin
    from nullsim.stages._science_bands import grid_photon_rate_per_m2

    current = grid_photon_rate_per_m2(
        magnitude=5.0,
        wavelength_grid_um=_DEFAULT_WAVELENGTH_GRID_UM,
        band="J",
        stage_name="test",
    ) * 0.985
    information = sum(
        photon_rate_per_m2_per_bin(5.0, center_um, width_um, band=band)
        * transmission
        * (1.25 / center_um) ** 2
        for band, center_um, width_um, transmission in (
            ("J", 1.25, 0.16, 0.985),
            ("H", 1.65, 0.30, 0.97),
            ("K", 2.20, 0.40, 0.92),
        )
    )
    assert payload["simultaneous_science_band_information_scale"] == pytest.approx(
        information / current, rel=1e-12
    )
    # Pure shot noise: the residual variance ratio is the inverse scale.
    assert (single_residual / multi_residual) ** 2 == pytest.approx(
        payload["simultaneous_science_band_information_scale"], rel=1e-9
    )


def test_closed_loop_custom_bands_price_each_band_with_its_own_magnitude(
    tmp_path: Path,
) -> None:
    """NAYRA O2/J/H pooling: each custom band uses its zero-point band and the
    scene's magnitude there; a custom band equal to a letter reproduces it."""

    from nullsim.physics.photometry import photon_rate_per_m2_per_bin
    from nullsim.pipeline.state import STAR_BAND_MAGNITUDES_COMPONENT
    from nullsim.stages._science_bands import grid_photon_rate_per_m2

    def scale(state: SimulationState, **band_params: object) -> float:
        result = _stage(_context(tmp_path), servo_bw_hz=2000.0, **band_params).apply(
            state
        )
        payload = next(
            value
            for name, value in result.results.components.items()
            if name.startswith("fringe_tracking.closed_loop")
        )
        return payload["simultaneous_science_band_rate_scale"]

    base = _with_ao_residual(
        _state(atmos_piston_rms_opd_nm=0.0, bright_port_rate_hz=1.0e6),
        temporal_nm=0.0,
        fitting_nm=0.0,
        wfs_noise_nm=0.0,
    )
    legacy = replace(base, scene=Scene(star_jmag=5.0))
    assert scale(
        legacy,
        simultaneous_science_band_specs=(
            {"center_um": 1.25, "width_um": 0.16, "zero_point_band": "J"},
            {"center_um": 1.65, "width_um": 0.30, "zero_point_band": "H"},
        ),
    ) == pytest.approx(
        scale(legacy, simultaneous_science_bands=("J", "H")), rel=1e-12
    )

    mags = {"I": 7.41, "J": 5.357, "H": 4.835}
    proxima = replace(
        base,
        scene=Scene(star_jmag=5.357).add_component(
            STAR_BAND_MAGNITUDES_COMPONENT, mags
        ),
    )
    bands = (
        (0.7625, 0.035, "I", 0.8),
        (1.26, 0.12, "J", 0.9),
        (1.63, 0.16, "H", 0.95),
    )
    total = sum(
        photon_rate_per_m2_per_bin(mags[zp], center, width, band=zp) * t
        for center, width, zp, t in bands
    )
    # The 1.25 um grid sits inside the custom J band, whose transmission
    # normalizes the current-grid denominator.
    current = grid_photon_rate_per_m2(
        magnitude=5.357,
        wavelength_grid_um=_DEFAULT_WAVELENGTH_GRID_UM,
        band="J",
        stage_name="test",
    ) * 0.9
    assert scale(
        proxima,
        simultaneous_science_band_specs=tuple(
            {"center_um": c, "width_um": w, "zero_point_band": zp, "transmission": t}
            for c, w, zp, t in bands
        ),
    ) == pytest.approx(total / current, rel=1e-12)


def test_closed_loop_clips_each_pooled_band_on_its_own_detectors(
    tmp_path: Path,
) -> None:
    """Two bands each at 0.75 of the per-channel cap: each band has its own
    chips and SNSPDs, so the tracker keeps 1.5 caps, not one."""

    from nullsim.stages._science_bands import ScienceBandSpec, pooled_band_photon_ratios

    # One bright port at 0.75e8 Hz against one 1e8 Hz SNSPD per port.
    state = replace(
        _with_ao_residual(
            _state(atmos_piston_rms_opd_nm=200.0, bright_port_rate_hz=4 * 0.75e8),
            temporal_nm=1.0,
            fitting_nm=1.0,
            wfs_noise_nm=1.0,
        ),
        scene=Scene(star_jmag=5.0),
    )
    own = {"center_um": 1.25, "width_um": 0.15, "zero_point_band": "J"}  # spans the grid
    sibling = {"center_um": 1.65, "width_um": 0.20, "zero_point_band": "H"}
    ratio = pooled_band_photon_ratios(
        magnitude=5.0,
        current_wavelength_grid_um=_DEFAULT_WAVELENGTH_GRID_UM,
        stage_name="test",
        custom_bands=(ScienceBandSpec(**own), ScienceBandSpec(**sibling)),
    )[1][2]
    equal = {**sibling, "transmission": 1.0 / ratio}  # the same photons as own

    payload = _fringe_tracking_payload(
        ClosedLoopFringeTracker(
            {
                "control_model": "photon_kalman",
                "use_full_piston_servo_residual": True,
                "n_modes": 24,
                "n_spectral_channels": 20,
                "servo_bw_hz": 2000.0,
                "tracker_n_detectors_per_port": 1,
                "simultaneous_science_band_specs": (own, equal),
            },
            _context(tmp_path),
        ).apply(state)
    )

    assert payload["tracker_rate_clipped"] is False
    assert payload["tracker_rate_per_port_hz"] == pytest.approx(1.5e8, rel=1e-9)
    # Usable photons are OPD-information weighted, (1.25 / lambda_b)^2.
    assert payload["tracker_usable_rate_per_port_hz"] == pytest.approx(
        0.75e8 * (1.0 + (1.25 / 1.65) ** 2), rel=1e-9
    )


def test_closed_loop_classical_starved_photons_keep_shot_noise_in_residual(
    tmp_path: Path,
) -> None:
    """A photon-starved classical loop must not hide its shot noise.

    The pre-fix code capped the full residual at the open-loop AO total,
    which (a) dropped the sensor shot noise from the published residual at
    faint magnitudes and (b) made the iid term sample-rate-independent so
    the bandwidth optimizer always pinned at sample_rate_max (2026-06-10
    classical-ablation flux-scaling bug). The published residual must equal
    the raw lag + shot + uncorrectable + irreducible sum, the loop must
    slow down at low flux, and the residual must degrade with flux.
    """

    ao_payload = {
        "piston_opd_nm": {
            "temporal": 10.0,
            "fitting": 0.3,
            "wfs_noise": 1.5,
            "total": math.sqrt(10.0**2 + 0.3**2 + 1.5**2),
        },
        "piston_subaperture_diameter_m": 1.93,
        "effective_wind_speed_m_s": 16.643,
        "r0_500nm_m": 0.15,
    }
    params = {
        "servo_bw_hz": None,
        "use_full_piston_servo_residual": True,
        "control_model": "classical",
        "n_modes": 24,
        "n_spectral_channels": 20,
        "fringe_visibility": 0.9,
        "predictive_lag_reduction": 0.33,
        "inter_telescope_piston": True,
        "outer_scale_m": 25.0,
        "vibration_line_frequencies_hz": (12.0, 29.0, 58.0, 88.0, 150.0, 200.0),
        "vibration_line_rms_nm": (30.0, 40.0, 25.0, 20.0, 10.0, 10.0),
        "vibration_broadband_rms_nm": 30.0,
    }

    payloads = {}
    for label, rate_hz in (("rich", 1.0e8), ("starved", 2.0e4)):
        state = _state(
            atmos_piston_rms_opd_nm=200.0,
            diameter_m=10.0,
            bright_port_rate_hz=rate_hz,
            n_ports=4,
        )
        state = replace(
            state,
            wavefront=replace(state.wavefront).add_component(
                "ao_residual", ao_payload
            ),
        )
        stage = ClosedLoopFringeTracker(dict(params), _context(tmp_path))
        payloads[label] = _fringe_tracking_payload(stage.apply(state))

    starved = payloads["starved"]
    rich = payloads["rich"]

    # Published residual is the raw component sum — shot noise included,
    # no open-loop cap — plus the common differential disturbance term.
    assert starved["sigma2_residual_rad2"] == pytest.approx(
        starved["sigma2_lag_reduced_rad2"]
        + starved["sigma2_photon_rad2"]
        + starved["sigma2_uncorrectable_temporal_rad2"]
        + starved["sigma2_irreducible_rad2"]
        + starved["sigma2_common_differential_rad2"],
        rel=1e-9,
    )
    # The optimizer trades shot noise against disturbance rejection: a
    # starved loop runs slower than a photon-rich one instead of pinning
    # at sample_rate_max.
    assert starved["f_sample_hz"] < rich["f_sample_hz"]
    assert starved["f_sample_hz"] < 0.99 * starved["sample_rate_max_hz"]
    # And the residual honestly degrades with flux.
    assert (
        starved["residual_rms_opd_nm"] > 3.0 * rich["residual_rms_opd_nm"]
    )


def test_tracker_photon_budget_pools_dual_pol_arm_channels(tmp_path: Path) -> None:
    """Dual-pol arm channels of one tracker port pool into one estimator.

    The detector publishes each physical bright port as n_pol_arms
    channels carrying half the photons each. Both arms see the same
    piston fringe, so the per-port budget must equal the scalar
    single-channel case — dividing by detector channels instead would
    double the assumed shot variance.
    """

    from nullsim.stages.fringe_tracking.closed_loop import _tracker_photon_budget

    wavelengths = _DEFAULT_WAVELENGTH_GRID_UM
    total_bright_hz = 1.0e8
    params = ClosedLoopFringeTracker(
        params={"control_model": "photon_kalman"},
        context=_context(tmp_path),
    ).params_model

    scalar_state = _state(bright_port_rate_hz=total_bright_hz, n_ports=4)
    scalar_budget = _tracker_photon_budget(
        scalar_state,
        params,
        "fringe_tracking.closed_loop",
        sample_rate_hz=1000.0,
    )

    n_wl = len(wavelengths)
    dual_rates = np.zeros((8, n_wl), dtype=np.float64)
    # Port-major, arm-minor: rows 0/1 are bright_0's two arms, each with
    # half the scalar fixture's bright photons (which live in row 0 only).
    dual_rates[0, :] = total_bright_hz / (2.0 * n_wl * 4)
    dual_rates[1, :] = total_bright_hz / (2.0 * n_wl * 4)
    dual_labels = ("bright_0_A", "bright_0_B") + tuple(
        f"dark_{idx}_{arm}" for idx in range(3) for arm in ("A", "B")
    )
    dual_state = _state(bright_port_rate_hz=total_bright_hz, n_ports=4)
    dual_state = replace(
        dual_state,
        photon_rates=PhotonRates(
            wavelength_grid_um=wavelengths,
            port_labels=dual_labels,
            rates_hz=dual_rates,
        ),
        results=dual_state.results.add_component(
            "detector.mkid",
            {"n_pol_arms": 2},
        ),
    )
    dual_budget = _tracker_photon_budget(
        dual_state,
        params,
        "fringe_tracking.closed_loop",
        sample_rate_hz=1000.0,
    )

    assert dual_budget.rate_per_port_hz == pytest.approx(
        scalar_budget.rate_per_port_hz
    )
    # Two arm chips carry two tracker detector sets, so the per-port
    # capacity doubles.
    assert dual_budget.rate_cap_hz == pytest.approx(2.0 * scalar_budget.rate_cap_hz)


def test_inter_telescope_piston_uses_geometry_baseline_and_primary(
    tmp_path: Path,
) -> None:
    """Keck-Keck (85 m, 10 m primaries, r0 0.15 m, L0 25 m): 1.688 um RMS.

    The value is the independent Conan et al. (1995) quadrature of review
    2026-11-07 Issue 3; the old code returned 14.81 um. Without aperture
    positions the pair is treated as decorrelated (B -> inf).
    """

    from nullsim.stages.fringe_tracking.closed_loop import (
        _inter_telescope_piston_variance_m2,
    )

    params = _stage(_context(tmp_path), inter_telescope_piston=True).params_model
    state = _with_small_ao(_state(diameter_m=10.0))
    keck = replace(
        state,
        geometry=replace(
            state.geometry,
            aperture_positions_enu_m=np.array([[0.0, 0.0, 0.0], [85.0, 0.0, 1.0]]),
        ),
    )

    sigma_um = math.sqrt(
        _inter_telescope_piston_variance_m2(keck, params, "test")
    ) * 1.0e6
    assert sigma_um == pytest.approx(1.688, abs=1.5e-3)
    unknown_um = math.sqrt(
        _inter_telescope_piston_variance_m2(state, params, "test")
    ) * 1.0e6
    assert unknown_um == pytest.approx(sigma_um, rel=1e-3)

    # Line-of-sight r0 = r0 X^(-3/5) and variance ~ r0^(-5/3): sigma ~ X^(1/2).
    ao = dict(keck.wavefront.components["ao_residual"], airmass=2.0)
    tilted = replace(
        keck,
        wavefront=replace(
            keck.wavefront,
            components={**keck.wavefront.components, "ao_residual": ao},
        ),
    )
    tilted_um = math.sqrt(
        _inter_telescope_piston_variance_m2(tilted, params, "test")
    ) * 1.0e6
    assert tilted_um == pytest.approx(sigma_um * math.sqrt(2.0), rel=1e-9)

    # The stage publishes the same disturbance for the debug report.
    stage = _stage(_context(tmp_path), inter_telescope_piston=True)
    published = stage.apply(keck).results.components["fringe_tracking.closed_loop"]
    published_um = published["inter_telescope_uncorrected_piston_rms_m"] * 1.0e6
    assert published_um == pytest.approx(sigma_um, rel=1e-12)


def test_closed_loop_counts_logical_bright_ports_for_dual_pol_arms(
    tmp_path: Path,
) -> None:
    """Row 45: bright_0_A/bright_0_B are one logical port, not two."""

    n_wl = len(_DEFAULT_WAVELENGTH_GRID_UM)
    labels = ("bright_0_A", "bright_0_B", "bright_1_A", "bright_1_B") + tuple(
        f"dark_{idx}_{arm}" for idx in range(2) for arm in ("A", "B")
    )
    state = _with_small_ao(_state())
    state = replace(
        state,
        photon_rates=PhotonRates(
            wavelength_grid_um=_DEFAULT_WAVELENGTH_GRID_UM,
            port_labels=labels,
            rates_hz=np.full((len(labels), n_wl), 1.0e6),
        ),
        results=state.results.add_component("detector.mkid", {"n_pol_arms": 2}),
    )

    payload = _fringe_tracking_payload(
        _stage(_context(tmp_path), n_modes=24).apply(state)
    )

    assert payload["n_bright_ports"] == 2
    assert payload["piston_sensing_efficiency"] == pytest.approx(
        min(2.0 * 2 * 2.5, 23.0) / 23.0
    )


def _fiber_drift_payload(
    tmp_path: Path,
    *,
    n_apertures: int,
    n_subapertures: int | None = 6,
    geometry_components: dict[str, object] | None = None,
    dual_pol: bool = False,
    **overrides: object,
) -> dict[str, object]:
    """Photon-Kalman KILO-like state: 6 subapertures (fibers) per telescope."""

    per_port_rate_hz = (
        _DEFAULT_WAVELENGTH_CENTER_M / (2.0 * math.pi * 0.9 * 1.29e-10)
    ) ** 2
    state = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=200.0,
            diameter_m=10.0,
            bright_port_rate_hz=4.0 * per_port_rate_hz,
            n_ports=4,
        ),
        temporal_nm=1.0,
        fitting_nm=1.0,
        wfs_noise_nm=1.0,
    )
    ao = dict(
        state.wavefront.components["ao_residual"],
        n_subapertures_per_aperture=n_subapertures,
    )
    state = replace(
        state,
        geometry=replace(
            state.geometry,
            n_apertures=n_apertures,
            components=dict(geometry_components or {}),
        ),
        wavefront=replace(
            state.wavefront,
            components={**state.wavefront.components, "ao_residual": ao},
        ),
    )
    if dual_pol:
        # Same physical photons, published as two PBS-arm channels per port.
        rates = np.repeat(state.photon_rates.rates_hz / 2.0, 2, axis=0)
        labels = tuple(
            f"{label}_{arm}" for label in state.photon_rates.port_labels for arm in "AB"
        )
        state = replace(
            state,
            photon_rates=replace(state.photon_rates, port_labels=labels, rates_hz=rates),
            results=state.results.add_component("detector.mkid", {"n_pol_arms": 2}),
        )
    params = {
        "control_model": "photon_kalman",
        "n_modes": 24,
        "n_spectral_channels": 20,
        "fringe_visibility": 0.9,
        "inter_telescope_piston": True,
        "vibration_broadband_rms_nm": 30.0,
        **overrides,
    }
    return _fringe_tracking_payload(
        ClosedLoopFringeTracker(params, _context(tmp_path)).apply(state)
    )


def test_closed_loop_fiber_drift_splits_into_per_mode_and_inter_telescope_terms(
    tmp_path: Path,
) -> None:
    """Per-fiber OU drift: sigma^2 (1 - 1/N) per mode, 2 sigma^2 / N between means."""

    from nullsim.physics.fringe_tracking import fiber_drift_tracking_residual

    off = _fiber_drift_payload(tmp_path, n_apertures=2)
    on = _fiber_drift_payload(
        tmp_path, n_apertures=2, fiber_opd_rms_nm=50.0, fiber_correlation_time_s=1.0
    )

    assert not any(key.startswith("fiber_") for key in off)
    assert on["fibers_per_telescope"] == 6
    assert on["fiber_intra_telescope_rms_nm"] == pytest.approx(50.0 * math.sqrt(5 / 6))
    assert on["fiber_inter_telescope_differential_rms_nm"] == pytest.approx(
        50.0 * math.sqrt(2 / 6)
    )

    expected = fiber_drift_tracking_residual(
        sigma2_m2=(50.0e-9) ** 2 * 5 / 6,
        correlation_time_s=1.0,
        crlb_m_sqrt_s=on["crlb_m_sqrt_s"],
        latency_s=5.0e-5,
    )
    assert on["fiber_per_mode_residual_nm"] == pytest.approx(
        math.sqrt(expected.total_m2) * 1e9, rel=1e-12
    )
    # The tracked fiber residual lands in the per-mode IID budget on top of
    # the AO piston servo terms.
    assert on["sigma2_iid_per_mode_rad2"] == pytest.approx(
        on["sigma2_lag_reduced_rad2"]
        + on["sigma2_uncorrectable_temporal_rad2"]
        + on["sigma2_irreducible_rad2"]
        + on["sigma2_fiber_per_mode_rad2"],
        rel=1e-12,
    )
    assert on["residual_iid_per_mode_nm"] > off["residual_iid_per_mode_nm"]
    # The differential mean joins the inter-telescope window optimization.
    assert on["residual_common_differential_nm"] > off["residual_common_differential_nm"]
    assert 0.0 < on["fiber_common_prediction_nm"] < on["photon_kalman_prediction_nm"]


def test_closed_loop_fiber_drift_single_telescope_has_no_differential_term(
    tmp_path: Path,
) -> None:
    """One telescope's fiber mean is global piston: the common loop is untouched."""

    off = _fiber_drift_payload(tmp_path, n_apertures=1)
    on = _fiber_drift_payload(tmp_path, n_apertures=1, fiber_opd_rms_nm=50.0)

    assert on["fiber_inter_telescope_differential_rms_nm"] == 0.0
    assert on["residual_common_differential_nm"] == off["residual_common_differential_nm"]
    assert on["residual_iid_per_mode_nm"] > off["residual_iid_per_mode_nm"]


def test_closed_loop_fiber_drift_raises_when_fiber_count_unknown(tmp_path: Path) -> None:
    """Without a published fiber count the split would be a guess: raise."""

    with pytest.raises(ValueError, match="fiber count per telescope"):
        _fiber_drift_payload(
            tmp_path, n_apertures=2, n_subapertures=None, fiber_opd_rms_nm=50.0
        )
    # Off needs no count.
    _fiber_drift_payload(tmp_path, n_apertures=2, n_subapertures=None)


def test_closed_loop_fiber_count_from_mode_splitter_geometry(tmp_path: Path) -> None:
    """The splitter's pre-split n_input_modes gives the physical fibers."""

    payload = _fiber_drift_payload(
        tmp_path,
        n_apertures=2,
        n_subapertures=None,
        geometry_components={
            "quadrature_split": {"n_input_modes": 12, "n_output_modes": 24, "copies": 2}
        },
        fiber_opd_rms_nm=50.0,
    )

    assert payload["fibers_per_telescope"] == 6
    assert payload["fiber_inter_telescope_differential_rms_nm"] == pytest.approx(
        50.0 * math.sqrt(2 / 6)
    )


def test_closed_loop_fiber_drift_uses_one_pol_arm_photon_budget(tmp_path: Path) -> None:
    """Each arm's fiber is tracked with that arm's photons only, so with no dark
    counts its CRLB is sqrt(n_arms) times the pooled one; the common loop keeps
    the pooled budget."""

    scalar = _fiber_drift_payload(tmp_path, n_apertures=2, fiber_opd_rms_nm=50.0)
    dual = _fiber_drift_payload(
        tmp_path, n_apertures=2, dual_pol=True, fiber_opd_rms_nm=50.0
    )

    assert scalar["fiber_photon_budget"] == "all_bright_ports"
    assert scalar["fiber_crlb_m_sqrt_s"] == pytest.approx(scalar["crlb_m_sqrt_s"])
    assert dual["crlb_m_sqrt_s"] == pytest.approx(scalar["crlb_m_sqrt_s"])
    assert dual["fiber_photon_budget"] == "per_pol_arm (1 of 2 pooled arms)"
    assert dual["fiber_crlb_m_sqrt_s"] == pytest.approx(
        math.sqrt(2.0) * dual["crlb_m_sqrt_s"], rel=1e-12
    )
    assert dual["fiber_per_mode_residual_nm"] > scalar["fiber_per_mode_residual_nm"]


def test_chip_fisher_rank_deficient_joint_arms_and_visibility() -> None:
    """Deployed-chip Fisher must return inf on rank-deficient or joint-arm
    unobservable pistons, and scale Fisher information by fringe_visibility^2."""

    from nullsim.stages.fringe_tracking.closed_loop import _chip_fisher_from_jacobians

    # 1 bright port, 1 channel, 4 physical inputs (2 telescopes x 2 fibers):
    # rank 1 < 3 differential DOFs -> common and intra CRLBs must be infinite.
    j_single = np.array([[1.0, -1.0, 0.5, -0.5]], dtype=np.float64)
    res_under = _chip_fisher_from_jacobians(
        arm_jacobians=[j_single],
        arm_rates=[np.array([1.0e6], dtype=np.float64)],
        n_apertures=2,
        n_fibers=2,
    )
    assert math.isinf(res_under.common_crlb_m_sqrt_s)
    assert math.isinf(res_under.intra_rms_crlb_m_sqrt_s)

    # Joint 2-arm test: arm 0 measures q + x_A, arm 1 measures q - x_B where x_A
    # and x_B are independent intra-telescope offsets. Neither q nor x_A, x_B
    # is identifiable without summing arms as if x_A == x_B.
    # For n_apertures=2, n_fibers=2: common vector is [0.5, 0.5, -0.5, -0.5],
    # intra vectors are [1, -1, 0, 0]/sqrt(2) and [0, 0, 1, -1]/sqrt(2).
    # Construct arm 0 sensitive only to q + intra_0, arm 1 sensitive only to q - intra_0:
    q_vec = np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float64)
    x_vec = np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
    y_vec = np.array([0.0, 0.0, 1.0, -1.0], dtype=np.float64) / math.sqrt(2.0)
    j_arm0 = np.vstack([q_vec + x_vec, y_vec])
    j_arm1 = np.vstack([q_vec - x_vec, y_vec])
    rates2 = np.array([1.0e6, 1.0e6], dtype=np.float64)
    res_joint = _chip_fisher_from_jacobians(
        arm_jacobians=[j_arm0, j_arm1],
        arm_rates=[rates2, rates2],
        n_apertures=2,
        n_fibers=2,
    )
    assert math.isinf(res_joint.common_crlb_m_sqrt_s)

    # Observable full-rank 3-row Jacobian: scaling by visibility v scales CRLB by 1/v.
    j_full = np.vstack([q_vec, x_vec, y_vec])
    rates3 = np.array([1.0e6, 1.0e6, 1.0e6], dtype=np.float64)
    res_v1 = _chip_fisher_from_jacobians(
        arm_jacobians=[j_full], arm_rates=[rates3], n_apertures=2, n_fibers=2,
    )
    res_v05 = _chip_fisher_from_jacobians(
        arm_jacobians=[0.5 * j_full], arm_rates=[rates3], n_apertures=2, n_fibers=2,
    )
    assert res_v05.common_crlb_m_sqrt_s == pytest.approx(
        2.0 * res_v1.common_crlb_m_sqrt_s, rel=1.0e-12
    )
    assert res_v05.intra_rms_crlb_m_sqrt_s == pytest.approx(
        2.0 * res_v1.intra_rms_crlb_m_sqrt_s, rel=1.0e-12
    )
    # Inactive intra-telescope offsets (fiber_opd_rms_nm=0 => marginalize_intra_fiber=False)
    # must not render a direct inter-telescope response row unobservable (#48).
    j_direct = np.array([[1.0, 0.0, -1.0, 0.0]], dtype=np.float64)
    res_marg = _chip_fisher_from_jacobians(
        arm_jacobians=[j_direct], arm_rates=[np.array([1.0e6])],
        n_apertures=2, n_fibers=2, marginalize_intra_fiber=True,
    )
    res_fixed = _chip_fisher_from_jacobians(
        arm_jacobians=[j_direct], arm_rates=[np.array([1.0e6])],
        n_apertures=2, n_fibers=2, marginalize_intra_fiber=False,
    )
    assert math.isinf(res_marg.common_crlb_m_sqrt_s)
    assert math.isfinite(res_fixed.common_crlb_m_sqrt_s)


def test_closed_loop_metrology_keeps_post_pbs_fibers_arm_local(tmp_path: Path) -> None:
    """Laser metrology on post-PBS fibers puts full sigma_m^2 * I into
    arm_local_fiber_covariance_m2 and leaves shared atmospheric common piston untouched."""

    off = _fiber_drift_payload(tmp_path, n_apertures=2, n_subapertures=6)
    metro = _fiber_drift_payload(
        tmp_path,
        n_apertures=2,
        n_subapertures=6,
        fiber_opd_rms_nm=50.0,
        fiber_metrology_residual_nm=1.0,
        fiber_metrology_bandwidth_hz=10.0,
    )
    assert metro["sigma2_common_differential_rad2"] == pytest.approx(
        off["sigma2_common_differential_rad2"], rel=1.0e-12
    )
    assert metro["fiber_per_mode_bandwidth_hz"] == pytest.approx(10.0, rel=1.0e-12)
    cov = np.asarray(metro["arm_local_fiber_covariance_m2"], dtype=np.float64)
    np.testing.assert_allclose(cov, (1.0e-9) ** 2 * np.eye(12), rtol=1.0e-12, atol=0.0)


_METROLOGY_TRACKED = dict(
    n_apertures=2,
    n_subapertures=2,
    dual_pol=True,
    fiber_opd_rms_nm=50.0,
    fiber_metrology_residual_nm=3.0,
    fiber_metrology_bandwidth_hz=10.0,
    fiber_estimator_model="kalman_bucy",
    fiber_covariance_model="projected",
    fiber_crlb_model="chip_fisher",
)


def _metrology_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    arm_scales: tuple[float, float],
    tracked: bool,
    **overrides: object,
) -> dict[str, object]:
    """Two-arm, two-telescope, two-fiber state whose joint chip Fisher comes from
    fixed random bright-port Jacobians scaled per arm (0 = dark arm)."""

    from nullsim.stages.fringe_tracking import closed_loop as cl_mod

    rng = np.random.default_rng(7)
    jacobians = [s * rng.standard_normal((6, 4)) for s in arm_scales]
    rates = [np.full(6, 1.0e6), np.full(6, 1.0e6)]

    def _fisher(*, params, **_kwargs):
        return cl_mod._fisher_for_params(
            params, arm_jacobians=jacobians, arm_rates=rates, n_apertures=2, n_fibers=2
        )

    monkeypatch.setattr(cl_mod, "_chip_fisher_result", _fisher)
    return _fiber_drift_payload(
        tmp_path,
        **{**_METROLOGY_TRACKED, "fiber_metrology_starlight_tracking": tracked, **overrides},
    )


def test_closed_loop_starlight_tracks_metrology_residual_below_asserted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tracking the 3 nm residual lowers every arm's fiber covariance below the
    asserted sigma_m^2 I, ignores the raw drift, and leaves the common loop
    exactly as on the asserted path (no fiber share is counted there)."""

    sigma_m = 3.0e-9
    asserted = _metrology_payload(
        tmp_path, monkeypatch, arm_scales=(1.0e13, 1.0e13), tracked=False
    )
    tracked = _metrology_payload(
        tmp_path, monkeypatch, arm_scales=(1.0e13, 1.0e13), tracked=True
    )
    assert tracked["fiber_correlation_time_s"] == pytest.approx(0.025, rel=1.0e-12)
    # Every port-visible direction (all but each arm's global piston) tracks
    # well below the prior; nothing exceeds the asserted sigma_m^2 I.
    visible = np.eye(4) - np.full((4, 4), 0.25)
    for cov in tracked["arm_local_fiber_covariance_m2_per_arm"]:
        assert np.linalg.eigvalsh(sigma_m**2 * np.eye(4) - cov).min() >= -1.0e-30
        assert np.linalg.eigvalsh(visible @ cov @ visible).max() < 0.5 * sigma_m**2
    for key in ("residual_common_differential_nm", "f_3db_hz", "crlb_m_sqrt_s"):
        assert tracked[key] == asserted[key]
    raw_500 = _metrology_payload(
        tmp_path, monkeypatch, arm_scales=(1.0e13, 1.0e13), tracked=True,
        fiber_opd_rms_nm=500.0,
    )
    assert raw_500["fiber_per_mode_residual_nm"] == tracked["fiber_per_mode_residual_nm"]


def test_closed_loop_metrology_tracking_blind_limit_matches_asserted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a nearly blind tracker the full joint covariance is the asserted
    sigma_m^2 I, the scalar OPD budget is the asserted one, and every fiber
    mode averages like the 10 Hz prior (linear 10 Hz, quadratic 20 Hz)."""

    from nullsim.physics.fringe_tracking import delayed_ou_quadratic_bandwidth_matrix_hz

    asserted = _metrology_payload(
        tmp_path, monkeypatch, arm_scales=(1.0e5, 1.0e5), tracked=False
    )
    blind = _metrology_payload(
        tmp_path, monkeypatch, arm_scales=(1.0e5, 1.0e5), tracked=True
    )
    joint = np.asarray(blind["arm_local_fiber_covariance_m2_joint"])
    np.testing.assert_allclose(joint, (3.0e-9) ** 2 * np.eye(8), rtol=0.0, atol=1.0e-24)
    for key in ("sigma2_iid_per_mode_rad2", "residual_rms_opd_nm"):
        assert blind[key] == pytest.approx(asserted[key], rel=1.0e-6)
    modes = blind["arm_local_fiber_eigenmodes_joint"]
    np.testing.assert_allclose(modes["bandwidths_hz"], 10.0, rtol=1.0e-6)
    quadratic = delayed_ou_quadratic_bandwidth_matrix_hz(
        sigma2_m2=modes["sigma2_m2"],
        p0_m2=modes["p0_m2"],
        a_s_inv=modes["a_s_inv"],
        a_cl_s_inv=modes["a_cl_s_inv"],
        latency_s=modes["latency_s"],
    )
    np.testing.assert_allclose(np.diag(quadratic), 20.0, rtol=1.0e-4)
    for entry in asserted["arm_local_fiber_eigenmodes_per_arm"]:
        np.testing.assert_allclose(entry["bandwidths_hz"], 10.0, rtol=0.0)


def test_closed_loop_metrology_tracking_dark_arm_keeps_lit_arm_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dark PBS arm stays at the asserted residual; the lit arm still tracks
    every fiber mode, including its telescope-mean differential."""

    sigma2 = (3.0e-9) ** 2
    payload = _metrology_payload(
        tmp_path, monkeypatch, arm_scales=(1.0e13, 0.0), tracked=True
    )
    lit, dark = payload["arm_local_fiber_covariance_m2_per_arm"]
    u_diff = np.array([1.0, 1.0, -1.0, -1.0]) / 2.0
    u_mean = np.full(4, 0.5)
    tracked_dirs = np.eye(4) - np.outer(u_mean, u_mean)
    assert np.max(np.linalg.eigvalsh(tracked_dirs @ lit @ tracked_dirs)) < 0.5 * sigma2
    assert float(u_diff @ lit @ u_diff) < 0.5 * sigma2
    np.testing.assert_allclose(dark, sigma2 * np.eye(4), rtol=1.0e-12, atol=1.0e-30)
    assert math.isfinite(float(payload["residual_common_differential_nm"]))
    assert payload["f_3db_hz"] > 0.0


def test_closed_loop_metrology_starlight_tracking_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = {"control_model": "photon_kalman", "n_modes": 24}
    with pytest.raises(ValueError, match="fiber_metrology_residual_nm"):
        ClosedLoopFringeTracker(
            {**base, "fiber_metrology_starlight_tracking": True}, _context(tmp_path)
        )
    tracked = {
        "fiber_estimator_model": "kalman_bucy",
        "fiber_covariance_model": "projected",
        "fiber_crlb_model": "chip_fisher",
    }
    for model in (
        {**tracked, "fiber_estimator_model": "boxcar"},
        {**tracked, "fiber_covariance_model": "iid"},
        {**tracked, "fiber_crlb_model": "scalar"},
    ):
        with pytest.raises(ValueError, match="'projected'"):
            ClosedLoopFringeTracker(
                {
                    **base,
                    **model,
                    "fiber_metrology_residual_nm": 3.0,
                    "fiber_metrology_starlight_tracking": True,
                },
                _context(tmp_path),
            )
    with pytest.raises(ValueError, match="two telescopes"):
        _metrology_payload(
            tmp_path, monkeypatch, arm_scales=(1.0e13, 1.0e13), tracked=True,
            dual_pol=False,
        )
    zero = _metrology_payload(
        tmp_path, monkeypatch, arm_scales=(1.0e13, 1.0e13), tracked=True,
        fiber_metrology_residual_nm=0.0,
    )
    assert zero["fiber_metrology_starlight_tracking"] is True


def test_closed_loop_unobservable_common_piston_publishes_open_loop_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rank-deficient chip tracker (infinite common CRLB) must publish a
    finite open-loop budget with both zero and nonzero fiber drift."""

    from nullsim.physics.fringe_tracking import fiber_drift_kalman_bucy_residual
    from nullsim.stages.fringe_tracking import closed_loop as cl_mod

    # Rounding boundary of delayed OU solver preserves open-loop 1/(4*tau_c).
    res_tiny = fiber_drift_kalman_bucy_residual(
        sigma2_m2=(100.0e-9) ** 2,
        correlation_time_s=1.0,
        crlb_m_sqrt_s=1.0e3,
        latency_s=1.0e-3,
    )
    assert res_tiny.f_3db_equiv_hz == pytest.approx(0.25, rel=1.0e-6)

    def _blind_fisher(*_args, **_kwargs):
        b_intra = np.array(
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            dtype=np.float64,
        ) / math.sqrt(2.0)
        return cl_mod._ChipFisherResult(
            common_crlb_m_sqrt_s=math.inf,
            intra_rms_crlb_m_sqrt_s=math.inf,
            arm_intra_eigen_crlbs_m_sqrt_s=(np.full(2, math.inf, dtype=np.float64),),
            arm_intra_eigen_bases=(b_intra,),
        )

    monkeypatch.setattr(cl_mod, "_chip_fisher_result", _blind_fisher)
    for fiber_nm in (0.0, 50.0):
        payload = _fiber_drift_payload(
            tmp_path,
            n_apertures=2,
            n_subapertures=2,
            fiber_opd_rms_nm=fiber_nm,
            fiber_crlb_model="chip_fisher",
            use_full_piston_servo_residual=True,
        )
        assert math.isfinite(payload["residual_common_differential_nm"])
        assert payload["f_3db_hz"] == 0.0


def test_closed_loop_projected_chip_fisher_kalman_and_open_loop_bws(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Projected chip_fisher + kalman_bucy runs cleanly (#65), open-loop
    disturbance bandwidths match sigma^2/S(0) (#67), and zero post-metrology
    residual skips intra-offset marginalization (#69)."""

    from nullsim.stages.fringe_tracking import closed_loop as cl_mod

    # #65: projected covariance + chip_fisher + kalman_bucy must execute end-to-end.
    b_intra = np.array(
        [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
        dtype=np.float64,
    ) / math.sqrt(2.0)

    def _valid_fisher(*_args, **_kwargs):
        return cl_mod._ChipFisherResult(
            common_crlb_m_sqrt_s=1.0e-10,
            intra_rms_crlb_m_sqrt_s=2.0e-10,
            arm_intra_eigen_crlbs_m_sqrt_s=(np.array([2.0e-10, 4.0e-10], dtype=np.float64),),
            arm_intra_eigen_bases=(b_intra,),
        )

    monkeypatch.setattr(cl_mod, "_chip_fisher_result", _valid_fisher)
    payload_proj = _fiber_drift_payload(
        tmp_path,
        n_apertures=2,
        n_subapertures=2,
        fiber_opd_rms_nm=50.0,
        fiber_crlb_model="chip_fisher",
        fiber_covariance_model="projected",
        fiber_estimator_model="kalman_bucy",
        use_full_piston_servo_residual=True,
    )
    assert math.isfinite(float(payload_proj["fiber_per_mode_residual_nm"]))
    assert payload_proj["arm_local_fiber_eigenmodes_per_arm"] is not None

    # #67: open-loop broadband vibration bandwidth = VIBRATION_BROADBAND_CUTOFF_HZ (500 Hz)
    # and atmosphere bandwidth = (17/14) * atm_f_knee_hz.
    def _blind_fisher(*_args, **_kwargs):
        return cl_mod._ChipFisherResult(
            common_crlb_m_sqrt_s=math.inf,
            intra_rms_crlb_m_sqrt_s=math.inf,
            arm_intra_eigen_crlbs_m_sqrt_s=(np.full(2, math.inf, dtype=np.float64),),
            arm_intra_eigen_bases=(b_intra,),
        )

    monkeypatch.setattr(cl_mod, "_chip_fisher_result", _blind_fisher)
    # Atmosphere-only open-loop effective bandwidth = (17/14) * atm_f_knee_hz.
    payload_atm = _fiber_drift_payload(
        tmp_path,
        n_apertures=2,
        n_subapertures=2,
        fiber_opd_rms_nm=0.0,
        vibration_broadband_rms_nm=0.0,
        vibration_line_frequencies_hz=(),
        vibration_line_rms_nm=(),
        fiber_crlb_model="chip_fisher",
        use_full_piston_servo_residual=True,
    )
    from nullsim.physics.fringe_tracking import piston_psd_knee_hz

    expected_knee = piston_psd_knee_hz(
        wind_speed_m_s=16.643, outer_scale_m=25.0, aperture_diameter_m=10.0,
    )
    assert payload_atm["effective_common_bandwidth_hz"] == pytest.approx(
        (17.0 / 14.0) * expected_knee, rel=1.0e-6
    )

    # Broadband-vibration-only open-loop effective bandwidth = 500 Hz.
    state_vib = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=0.0,
            diameter_m=10.0,
            bright_port_rate_hz=1.0e8,
            n_ports=4,
        ),
        temporal_nm=1.0,
        fitting_nm=1.0,
        wfs_noise_nm=1.0,
    )
    ao_vib = dict(
        state_vib.wavefront.components["ao_residual"],
        n_subapertures_per_aperture=2,
    )
    state_vib = replace(
        state_vib,
        geometry=replace(state_vib.geometry, n_apertures=2),
        wavefront=replace(state_vib.wavefront, components={"ao_residual": ao_vib}),
    )
    out_vib = ClosedLoopFringeTracker(
        {
            "control_model": "photon_kalman",
            "n_modes": 4,
            "n_spectral_channels": 20,
            "fringe_visibility": 0.9,
            "fiber_opd_rms_nm": 0.0,
            "vibration_broadband_rms_nm": 30.0,
            "vibration_line_frequencies_hz": (),
            "vibration_line_rms_nm": (),
            "fiber_crlb_model": "chip_fisher",
            "use_full_piston_servo_residual": True,
        },
        _context(tmp_path),
    ).apply(state_vib)
    payload_vib = out_vib.results.components["fringe_tracking.closed_loop"]
    assert payload_vib["effective_common_bandwidth_hz"] == pytest.approx(500.0, rel=1.0e-9)

    # #87: adding a 30 nm narrowband line doubles variance with zero DC PSD -> 1000 Hz.
    out_vib_line = ClosedLoopFringeTracker(
        {
            "control_model": "photon_kalman",
            "n_modes": 4,
            "n_spectral_channels": 20,
            "fringe_visibility": 0.9,
            "fiber_opd_rms_nm": 0.0,
            "vibration_broadband_rms_nm": 30.0,
            "vibration_line_frequencies_hz": (29.0,),
            "vibration_line_rms_nm": (30.0,),
            "fiber_crlb_model": "chip_fisher",
            "use_full_piston_servo_residual": True,
        },
        _context(tmp_path),
    ).apply(state_vib)
    assert out_vib_line.results.components["fringe_tracking.closed_loop"][
        "effective_common_bandwidth_hz"
    ] == pytest.approx(1000.0, rel=1.0e-9)

    # #88: exact delayed-OU x exponential piston cross bandwidth benchmark.
    from nullsim.physics.fringe_tracking import delayed_ou_exponential_cross_bandwidth_hz

    sigma2_ou = (50.0e-9) ** 2
    p0_ou = sigma2_ou * 2.0 / 2001.0
    f_cross_ou = delayed_ou_exponential_cross_bandwidth_hz(
        sigma2_m2=np.array([sigma2_ou]),
        p0_m2=np.array([p0_ou]),
        a_s_inv=np.array([1.0]),
        a_cl_s_inv=np.array([2000.0]),
        latency_s=np.array([1.0e-3]),
        f_exp_hz=500.0,
    )
    assert float(f_cross_ou[0]) == pytest.approx(725.455, rel=1.0e-4)

    # #69: _chip_fisher_from_jacobians receives marginalize_intra_fiber=False
    # when fiber_metrology_residual_nm=0.0, keeping common piston finite even
    # when it would be collinear with unfixed intra-telescope offsets.
    j_single = np.array([[1.0, 0.0, -1.0, 0.0]], dtype=np.float64) * 1.0e12
    r_single = np.array([1.0e6], dtype=np.float64)
    res_marg = cl_mod._chip_fisher_from_jacobians(
        arm_jacobians=[j_single],
        arm_rates=[r_single],
        n_apertures=2,
        n_fibers=2,
        marginalize_intra_fiber=True,
    )
    res_fixed = cl_mod._chip_fisher_from_jacobians(
        arm_jacobians=[j_single],
        arm_rates=[r_single],
        n_apertures=2,
        n_fibers=2,
        marginalize_intra_fiber=False,
    )
    assert math.isinf(res_marg.common_crlb_m_sqrt_s)
    assert math.isfinite(res_fixed.common_crlb_m_sqrt_s)

    seen_marginalize: list[bool] = []
    monkeypatch.undo()

    def _spy_from_jac(*args, **kwargs):
        seen_marginalize.append(bool(kwargs.get("marginalize_intra_fiber", True)))
        return _valid_fisher()

    monkeypatch.setattr(cl_mod, "_chip_fisher_from_jacobians", _spy_from_jac)
    u_id = np.repeat(np.eye(4, dtype=np.complex128)[:, :, np.newaxis], 3, axis=2)
    state_chip = _with_ao_residual(
        _state(
            atmos_piston_rms_opd_nm=100.0,
            diameter_m=10.0,
            bright_port_rate_hz=1.0e8,
            n_ports=4,
        ),
        temporal_nm=1.0,
        fitting_nm=1.0,
        wfs_noise_nm=1.0,
    )
    ao_chip = dict(
        state_chip.wavefront.components["ao_residual"],
        n_subapertures_per_aperture=2,
    )
    state_chip = replace(
        state_chip,
        geometry=replace(state_chip.geometry, n_apertures=2),
        field=replace(
            state_chip.field,
            amplitudes=np.ones((4, 3, 1), dtype=np.complex128),
            wavelength_grid_um=(1.2, 1.25, 1.3),
        ),
        wavefront=replace(
            state_chip.wavefront,
            components={"ao_residual": ao_chip},
            wavelength_grid_um=(1.2, 1.25, 1.3),
        ),
        results=replace(
            state_chip.results,
            components={
                "chip.kernel_mzi_mesh": {"u_stack": u_id, "n_bright_ports": 1},
                "detector.mkid": {
                    "port_labels": ("bright_0", "dark_0", "dark_1", "dark_2"),
                    "port_rates": np.array([5.0e7, 1.0e2, 1.0e2, 1.0e2]),
                    "port_rates_by_wavelength": np.full((4, 3), 1.0e7),
                    "bright_port_rates_by_wavelength_uncapped": np.full((1, 3), 1.0e7),
                },
            },
        ),
    )
    ClosedLoopFringeTracker(
        {
            "control_model": "photon_kalman",
            "n_modes": 4,
            "n_spectral_channels": 1,
            "fringe_visibility": 0.9,
            "fiber_opd_rms_nm": 50.0,
            "fiber_metrology_residual_nm": 0.0,
            "fiber_crlb_model": "chip_fisher",
            "use_full_piston_servo_residual": True,
        },
        _context(tmp_path),
    ).apply(state_chip)
    assert seen_marginalize == [False]


def test_chip_fisher_four_telescope_common_mode_matches_half_split_signs() -> None:
    """For 4 telescopes, common_crlb measures [+, +, -, -] matching detection_curve."""

    from nullsim.stages.fringe_tracking.closed_loop import _chip_fisher_from_jacobians

    j_half = np.array([[1.0, 1.0, -1.0, -1.0]], dtype=np.float64) * 1.0e9
    j_pair01 = np.array([[1.0, -1.0, 0.0, 0.0]], dtype=np.float64) * 1.0e9
    res_half = _chip_fisher_from_jacobians(
        arm_jacobians=[j_half],
        arm_rates=[np.array([1.0])],
        n_apertures=4,
        n_fibers=1,
        marginalize_intra_fiber=False,
    )
    res_pair01 = _chip_fisher_from_jacobians(
        arm_jacobians=[j_pair01],
        arm_rates=[np.array([1.0])],
        n_apertures=4,
        n_fibers=1,
        marginalize_intra_fiber=False,
    )
    assert math.isfinite(res_half.common_crlb_m_sqrt_s)
    assert math.isinf(res_pair01.common_crlb_m_sqrt_s)



_DISK_WAVELENGTHS_UM = (1.20, 1.22, 1.24, 1.26, 1.28, 1.30)
_DISK_POSITIONS_M = np.array([[-41.0, 0.0], [-39.0, 0.0], [39.0, 0.0], [41.0, 0.0]])
_DISK_RATE_PER_POWER_HZ = 1.0e9


def _disk_fisher_state(u: np.ndarray, field: np.ndarray, diameter_mas: float, cap_hz: float):
    """Two telescopes of two fibers 80 m apart, an achromatic 4-mode chip
    ``u`` with every output bright, chip-input ``field`` ``(4,)`` in one arm,
    and unclipped rates of 1e9 Hz per unit output power (an output below 1e-20
    of the field's power reads exactly zero, as a detector would). ``cap_hz``
    is the per-output, per-AWG-group cap (0: none)."""

    from nullsim.stages.fringe_tracking.closed_loop import _TrackerPhotonBudget

    n_wl = len(_DISK_WAVELENGTHS_UM)
    u_stack = np.repeat(u[:, :, np.newaxis], n_wl, axis=2)
    field_in = np.repeat(field[:, np.newaxis], n_wl, axis=1)
    field_out = np.einsum("pmw,mw->pw", u_stack, field_in)[:, :, np.newaxis]
    state = SimulationState.empty({"wavelength_grid_um": _DISK_WAVELENGTHS_UM})
    state = replace(
        state,
        field=Field(amplitudes=field_out, wavelength_grid_um=_DISK_WAVELENGTHS_UM,
                    mode_labels=tuple(f"out_{i}" for i in range(4))),
        geometry=Geometry(
            n_apertures=2,
            aperture_positions_pupil_m=_DISK_POSITIONS_M,
            effective_collecting_area_m2=4.0,
        ),
        scene=Scene(star_angular_diameter_mas=diameter_mas),
        results=state.results.add_component(
            "chip.kernel_mzi_mesh", {"u_stack": u_stack, "n_bright_ports": 4}
        ),
    )
    power = np.abs(field_out[:, :, 0]) ** 2
    rates = _DISK_RATE_PER_POWER_HZ * np.where(power > 1e-20 * power.sum(axis=0), power, 0.0)
    # The on-axis path's group cap, as _tracker_photon_budget applies it.
    groups = np.array_split(np.arange(n_wl), min(4, n_wl))
    usable = rates.copy()
    for g in groups:
        total = rates[:, g].sum(axis=1)
        if cap_hz > 0.0:
            usable[:, g] *= np.where(total > cap_hz, cap_hz / np.maximum(total, 1e-30), 1.0)[:, None]
    budget = _TrackerPhotonBudget(
        photons_per_channel_per_frame=1.0, rate_per_port_hz=1.0,
        usable_rate_per_port_hz=1.0, rate_cap_hz=0.0, rate_clipped=False,
        bright_usable_rates_by_wl_hz=usable,
        bright_unclipped_phys_by_wl_hz=rates,
        per_channel_cap_hz=cap_hz,
        all_unclipped_phys_by_wl_hz=rates,
    )
    return state, budget


def _disk_fisher_inputs(
    u, field, diameter_mas, *, cap_hz: float = 0.0, monkeypatch=None, **params
):
    """``_chip_fisher_result`` CRLBs (common, intra), and with ``monkeypatch``
    the per-arm counts plus dark and Jacobians it hands the Fisher matrix."""

    from nullsim.stages.fringe_tracking import closed_loop as cl_mod

    captured: dict[str, object] = {}
    if monkeypatch is not None:
        real = cl_mod._fisher_for_params

        def capture(params, *, arm_jacobians, arm_rates, **kwargs):
            captured.update(jacobians=arm_jacobians, rates=arm_rates)
            return real(params, arm_jacobians=arm_jacobians, arm_rates=arm_rates, **kwargs)

        monkeypatch.setattr(cl_mod, "_fisher_for_params", capture)
    state, budget = _disk_fisher_state(u, field, diameter_mas, cap_hz)
    result = cl_mod._chip_fisher_result(
        state=state,
        params=ClosedLoopFringeTracker.Params(
            control_model="photon_kalman", fiber_crlb_model="chip_fisher",
            fiber_opd_rms_nm=50.0, **params,
        ),
        tracker_budget=budget,
        stage_name="fringe_tracking",
    )
    return (result.common_crlb_m_sqrt_s, result.intra_rms_crlb_m_sqrt_s), captured


def _disk_fisher_crlbs(u, field, diameter_mas, **params) -> tuple[float, float]:
    return _disk_fisher_inputs(u, field, diameter_mas, **params)[0]


def _chip_with_dark_output(field: np.ndarray, leak: float, seed: int) -> np.ndarray:
    """A random 4x4 unitary whose output 0 carries ``leak`` of the field's power."""

    rng = np.random.default_rng(seed)
    unit = field / np.linalg.norm(field)
    w = rng.normal(size=4) + 1j * rng.normal(size=4)
    w -= np.vdot(unit, w) * unit
    q0 = np.sqrt(1.0 - leak) * w / np.linalg.norm(w) + np.sqrt(leak) * unit
    raw = np.column_stack([q0, rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))])
    q, r = np.linalg.qr(raw)
    q[:, 0] *= r[0, 0] / abs(r[0, 0])  # undo QR's phase on the first column
    return q.conj().T


_DISK_FIELD = np.array([1.0, 0.9, 1.1, 1.0]) * np.exp(1j * np.array([0.0, 0.3, -0.2, 0.5]))


def _disk_counts_by_quadrature(u: np.ndarray, diameter_mas: float) -> np.ndarray:
    """Disk counts per (channel, output) from an independent quadrature: a
    Gauss-Legendre grid in (r/R)^2 by 64 azimuths, each point the chip-input
    field times its off-axis coupling and fringe phase, the summed power
    rescaled to the on-axis total, at 1e9 counts/s per unit power."""

    from nullsim.physics.ruilier_cassaing import angular_coupling_factor

    radius = 0.5 * diameter_mas * np.pi / (180.0 * 3600.0e3)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    r = radius * np.sqrt(0.5 * (nodes + 1.0))
    az = 2.0 * np.pi * np.arange(64) / 64
    rr, aa = (g.ravel() for g in np.meshgrid(r, az, indexing="ij"))
    ww = np.repeat(0.5 * weights, az.size) / az.size
    counts = []
    for wl in np.array(_DISK_WAVELENGTHS_UM) * 1e-6:
        coupling = np.sqrt(angular_coupling_factor(rr, np.sqrt(4.0 / np.pi), wl))
        opd = rr[:, None] * (np.sin(aa)[:, None] * _DISK_POSITIONS_M[:, 0]
                             + np.cos(aa)[:, None] * _DISK_POSITIONS_M[:, 1])
        points = _DISK_FIELD * coupling[:, None] * np.exp(2j * np.pi * opd / wl)
        power = ww @ np.abs(points @ u.T) ** 2
        counts.append(_DISK_RATE_PER_POWER_HZ * power * np.sum(np.abs(_DISK_FIELD) ** 2)
                      / np.sum(power))
    counts = np.array(counts).T  # (output, wl)
    groups = np.array_split(np.arange(len(_DISK_WAVELENGTHS_UM)), 4)
    return np.concatenate([counts[:, g].sum(axis=1) for g in groups])


def test_chip_fisher_disk_source_matches_on_axis_for_a_point_star() -> None:
    u = _chip_with_dark_output(_DISK_FIELD, leak=0.2, seed=1)
    on_axis = _disk_fisher_crlbs(u, _DISK_FIELD, 0.0)
    disk = _disk_fisher_crlbs(u, _DISK_FIELD, 0.0, fiber_crlb_source="disk")
    np.testing.assert_allclose(disk, on_axis, rtol=1e-10)
    # The default reads no scene: a resolved star leaves it unchanged.
    assert _disk_fisher_crlbs(u, _DISK_FIELD, 1.0) == on_axis


def test_chip_fisher_disk_source_charges_a_bright_output_dark_on_axis() -> None:
    """Output 0 at 1e-6 of the on-axis power keeps (dn)^2/n for a point star;
    the 1 mas disk on an 80 m baseline fills it and takes that information,
    while a chip without a dark bright output barely notices the disk."""

    ratios = {}
    for leak in (1.0e-6, 0.2):
        u = _chip_with_dark_output(_DISK_FIELD, leak=leak, seed=1)
        point = np.array(_disk_fisher_crlbs(u, _DISK_FIELD, 1.0))
        disk = np.array(_disk_fisher_crlbs(u, _DISK_FIELD, 1.0, fiber_crlb_source="disk"))
        assert np.all(np.isfinite(point)) and np.all(np.isfinite(disk))
        ratios[leak] = disk / point
    assert np.all(ratios[1.0e-6] > 1.5)
    assert np.all(ratios[0.2] < 1.1)


def test_chip_fisher_disk_counts_fill_an_output_exactly_dark_on_axis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Output 0 is exactly dark on axis (zero detector rate). The disk counts
    in every output, it included, match an independent disk quadrature at the
    detector's one counts-per-power, and the Fisher rows add the dark rate."""

    u = _chip_with_dark_output(_DISK_FIELD, leak=0.0, seed=1)
    dark_hz = 50.0
    _, inputs = _disk_fisher_inputs(
        u, _DISK_FIELD, 1.0, monkeypatch=monkeypatch, fiber_crlb_source="disk",
        dark_rate_hz_per_channel=dark_hz,
    )
    expected = _disk_counts_by_quadrature(u, 1.0)
    (rates,) = inputs["rates"]
    np.testing.assert_allclose(rates - dark_hz, expected, rtol=2e-3)
    dark_output = rates.reshape(4, 4)[:, 0] - dark_hz  # (channel, output)
    assert np.all(dark_output > 1.0e-3 * rates.max())


def test_chip_fisher_disk_counts_are_held_at_the_output_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Output 0, dark on axis, is brightened by the disk past the per-group
    cap and reads the cap; every output reads min(disk counts, cap), with its
    Jacobian rows scaled by the same factor."""

    u = _chip_with_dark_output(_DISK_FIELD, leak=0.0, seed=1)
    _, free = _disk_fisher_inputs(
        u, _DISK_FIELD, 1.0, monkeypatch=monkeypatch, fiber_crlb_source="disk"
    )
    free_rates, free_jacobian = free["rates"][0], free["jacobians"][0]
    cap = 0.5 * free_rates.reshape(4, 4)[:, 0].min()
    _, capped = _disk_fisher_inputs(
        u, _DISK_FIELD, 1.0, cap_hz=cap, monkeypatch=monkeypatch, fiber_crlb_source="disk"
    )
    capped_rates = capped["rates"][0]
    np.testing.assert_allclose(capped_rates.reshape(4, 4)[:, 0], cap, rtol=1e-12)
    np.testing.assert_allclose(capped_rates, np.minimum(free_rates, cap), rtol=1e-12)
    np.testing.assert_allclose(
        capped["jacobians"][0],
        free_jacobian * (capped_rates / free_rates)[:, None],
        rtol=1e-12,
    )


def test_chip_fisher_disk_source_needs_chip_fisher_and_reads_the_scene() -> None:
    with pytest.raises(ValidationError, match="fiber_crlb_source"):
        ClosedLoopFringeTracker.Params(control_model="photon_kalman", fiber_crlb_source="disk")
    stage = ClosedLoopFringeTracker(
        {"control_model": "photon_kalman", "fiber_crlb_model": "chip_fisher",
         "fiber_crlb_source": "disk"},
        _context(Path(".")),
    )
    assert {"scene", "throughput", "field", "results"} <= stage.required_consumes()
