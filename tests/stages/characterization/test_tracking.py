"""Tests for fringe tracking and the setpoint trim on the characterization mesh."""

from __future__ import annotations

import math
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

import nullsim.stages.characterization.detection_curve as detection_curve_module
import nullsim.stages.characterization.spectro as spectro_module
from nullsim.pipeline import RunContext, SimulationState
from nullsim.stages.characterization import (
    CharacterizationDetectionCurve,
    SpectroCharacterization,
)
from nullsim.stages.characterization.tracking import (
    TRACKER_SUMMARY_KEYS,
    deployed_state,
    mesh_tracking,
    spectro_trim,
)
from nullsim.stages.sensitivity.detection_curve import DetectionCurve as SensitivityDetectionCurve

_EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "test"
_PORTS = {"n_bright_ports": 2, "n_dark_ports": 1, "n_spectro_ports": 1}
_PORT_COUNTS = (2, 1, 1)
# KILO's tracker (kilo_keck.toml, kilo_keck_6_upgraded.toml) on two AWG channels.
_TRACKER = {
    "control_model": "photon_kalman",
    "inter_telescope_piston": True,
    "loop_latency_s": 5.0e-5,
    "use_full_piston_servo_residual": True,
    "fiber_opd_rms_nm": 50.0,
    "fiber_correlation_time_s": 1.0,
    "tracker_qe": 0.85,
    "fiber_estimator_model": "kalman_bucy",
    "fiber_covariance_model": "projected",
    "fiber_crlb_model": "chip_fisher",
    "fiber_crlb_n_spectral_channels": 2,
    "tracker_n_detectors_per_port": 1,
}
_SENSITIVITY = {
    "n_azimuths": 1,
    "n_pa_samples": 12,
    "n_realizations_per_azimuth": 32,
    "n_mc_realizations": 32,
    "auto_setpoint_trim": True,
    "ao_piston_residual_source": "opd_budget",
}
_COVARIANCE_KEYS = (
    "ao_piston_opd_rms_per_sub_m",
    "ao_piston_opd_covariance_m2",
    "shared_piston_opd_covariance_m2",
    "common_piston_opd_covariance_m2",
    "arm_local_fiber_opd_covariance_m2",
    "arm_local_fiber_opd_covariance_m2_per_arm",
    "arm_local_fiber_opd_covariance_m2_joint",
    "total_piston_opd_covariance_m2_joint",
)
# The chip-Fisher bounds amplify last-bit differences in the rebuilt field
# about 1e5 times (a 1e-15 field perturbation moves the CRLB by 2e-10).
_ROUNDOFF = 1.0e-8


def _context(tmp_path: Path) -> RunContext:
    return RunContext(
        rng=np.random.default_rng(0),
        config_hash="characterization-tracking",
        sweep_coord_tuple=(),
        instance_id="characterization",
        run_dir=tmp_path,
    )


def _with_component(state: SimulationState, name: str, payload: dict[str, Any]) -> SimulationState:
    components = dict(state.results.components)
    components[name] = payload
    return replace(state, results=replace(state.results, components=components))


@pytest.fixture(scope="module")
def _upstream(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[SimulationState, dict[str, Any], dict[str, Any], Path]:
    """examples/test/kilo_maunakea.toml cut to two telescopes with two
    sub-apertures each, split into two PBS arms on a per-arm chip with a
    spectro port, KILO's photon-Kalman chip-Fisher tracker, and the
    realized-null MC with the setpoint trim, up to its characterization stage.
    Two fibers per telescope and two arms give the arm-local and joint fiber
    covariances. Returns the state, characterization params from
    hdc_ccf_smoke.toml, sensitivity's params, and a run directory."""

    from nullsim.config import load_config
    from nullsim.config.hashes import canonical_toml_dumps
    from nullsim.pipeline import run

    tmp = tmp_path_factory.mktemp("tracking")
    base = tomllib.loads((_EXAMPLES / "kilo_maunakea.toml").read_text())
    stages: list[dict[str, Any]] = []
    for stage in base["pipeline"]["stages"]:
        if stage["id"] == "performance":
            break
        if stage["id"] == "injection":  # single-mode fiber: one mode per telescope
            continue
        stage = {
            **stage,
            **{
                "array": {"n_apertures": 2},
                "ao": {"n_subapertures_per_aperture": 2},
                "injection_seed": {"n_modes": 4},
                "chip_opt": _PORTS,
                "chip": {**_PORTS, "deployment_mode": "per_pol_arm"},
                "detector": _PORTS,
                "fringe_tracking": _TRACKER,
                "sensitivity": {**_PORTS, **_SENSITIVITY},
            }.get(stage["id"], {}),
        }
        stages.append(stage)
        if stage["id"] == "injection_seed":
            stages.append({"id": "hwp", "type": "polarization.hwp", "design_wavelength_um": 1.25})
            stages.append({"id": "pbs", "type": "polarization.pbs_split"})
    cfg = {key: base[key] for key in ("run", "grid", "scene", "observation")}
    cfg["cache"] = {"enabled": False}
    cfg["output"] = {"dir": str(tmp / "{timestamp}"), "plots": [], "tables": []}
    cfg["pipeline"] = {"stages": stages}
    path = tmp / "upstream.toml"
    path.write_text(canonical_toml_dumps(cfg))
    smoke = tomllib.loads((_EXAMPLES / "hdc_ccf_smoke.toml").read_text())
    char = next(s for s in smoke["pipeline"]["stages"] if s["id"] == "characterization")
    char = {k: v for k, v in char.items() if k not in ("id", "type")} | _PORTS
    char |= {"max_iter": 200, "n_restarts": 1}
    sensitivity = next(s for s in stages if s["id"] == "sensitivity")
    sensitivity = {k: v for k, v in sensitivity.items() if k not in ("id", "type")}
    return run(load_config(str(path))).state, char, sensitivity, tmp


def _tracking(state: SimulationState, u_stack: np.ndarray, tmp: Path, sensitivity=None):
    return mesh_tracking(
        state,
        state.results.components["sensitivity.detection_curve"] if sensitivity is None else sensitivity,
        u_stack,
        port_counts=_PORT_COUNTS,
        arms_share_chip=False,
        context=_context(tmp),
        stage_name="test",
    )


def _spectro(state: SimulationState, char: dict[str, Any], tmp: Path, **options: Any) -> dict[str, Any]:
    stage = SpectroCharacterization({**char, **options}, _context(tmp))
    return stage.apply(state).results.components["characterization.spectro"]


def test_mesh_tracking_on_the_detection_mesh_reproduces_tracker_and_sensitivity(_upstream) -> None:
    state, _, _, tmp = _upstream
    components = state.results.components
    tracking = _tracking(state, components["chip.kernel_mzi_mesh"]["u_stack"], tmp)

    tracker = components["fringe_tracking.closed_loop"]
    for key in TRACKER_SUMMARY_KEYS:
        if isinstance(tracker[key], (bool, str)):
            assert tracking.summary[key] == tracker[key]
        else:
            assert tracking.summary[key] == pytest.approx(tracker[key], rel=_ROUNDOFF), key
    sensitivity = components["sensitivity.detection_curve"]
    for key in _COVARIANCE_KEYS:
        expected = np.asarray(sensitivity[key], dtype=np.float64)
        np.testing.assert_allclose(
            tracking.sensitivity[key], expected, rtol=0.0, atol=_ROUNDOFF * np.max(np.abs(expected)),
        )
    bandwidths = tracking.sensitivity["effective_systematic_bandwidth_diagnostics"]
    assert bandwidths["f_piston_hz"] == pytest.approx(
        sensitivity["effective_systematic_bandwidth_diagnostics"]["f_piston_hz"], rel=_ROUNDOFF
    )
    # The fiber fallback bandwidth is the rerun tracker's, not the detection blend's.
    assert bandwidths["f_fiber_hz"] == tracking.summary["fiber_per_mode_bandwidth_hz"]


def test_mesh_tracking_on_a_mesh_starving_the_bright_ports_raises_the_common_residual(_upstream) -> None:
    state, _, _, tmp = _upstream
    u_stack = state.results.components["chip.kernel_mzi_mesh"]["u_stack"]
    good = _tracking(state, u_stack, tmp)
    # The null and spectro outputs on the tracker's bright ports.
    worse = _tracking(state, u_stack[[2, 3, 0, 1]], tmp)

    assert worse.summary["tracker_rate_per_port_hz"] < 1.0e-2 * good.summary["tracker_rate_per_port_hz"]
    assert worse.summary["crlb_m_sqrt_s"] > good.summary["crlb_m_sqrt_s"]
    assert worse.summary["residual_common_differential_nm"] > good.summary["residual_common_differential_nm"]
    # Near-null rows on the tracker's ports see the within-telescope (fiber)
    # pistons better per photon; the rebuilt fiber covariances follow the bound.
    fiber = (worse.summary["fiber_crlb_m_sqrt_s"], good.summary["fiber_crlb_m_sqrt_s"])
    joint = [np.trace(t.sensitivity["arm_local_fiber_opd_covariance_m2_joint"]) for t in (worse, good)]
    assert abs(fiber[0] / fiber[1] - 1.0) > 1.0e-3
    assert abs(joint[0] / joint[1] - 1.0) > 1.0e-3


def _trim_sensitivity(**updates: Any) -> dict[str, Any]:
    return {
        "n_trim_modes": 12,
        "trim_loop_bandwidth_hz": 1.0,
        "wavelengths_m": (1.2e-6, 1.25e-6, 1.3e-6),
        "trim_shared_arms": False,
        **updates,
    }


def _solve(**overrides: Any) -> tuple[float, ...]:
    kwargs = {
        "sensitivity": _trim_sensitivity(),
        "stellar_rate_hz": 2.0e9,
        "arm_weights": (0.55, 0.45),
        "floor_per_arm": (2.0e-5, 3.0e-5),
        "detection_share": 1.0e-6,
        "sky_rate_hz_per_spectro_arm": (3.0e4, 5.0e4),
        "dark_rate_hz_per_spectro_arm": 1.0e4,
        "n_spectro_ports": 1,
        "throughput": 0.7,
        "n_trim_modes": None,
        "loop_bandwidth_hz": None,
        "stage_name": "test",
    }
    return spectro_trim(**{**kwargs, **overrides}).leakage_per_arm


def test_spectro_trim_is_the_self_consistent_lock_in_leak_behind_the_spectrograph() -> None:
    # Each arm: L = n sqrt(2 f (N + B + L) / S) with S = rate x throughput x
    # arm share, N the leak without any trim, and B = (throughput x sky +
    # dark) / S the background at the sensed pixels, of the same order as N
    # here (photon_limited_setpoint_trim, sensitivity's fixed point).
    rate, throughput, share, f_hz = 2.0e9, 0.7, 1.0e-6, 1.0
    for n, leakage in ((12, _solve()), (1, _solve(n_trim_modes=1))):
        for weight, floor, sky, leak in zip((0.55, 0.45), (2.0e-5, 3.0e-5), (3.0e4, 5.0e4), leakage, strict=True):
            sensed = rate * throughput * weight
            base = floor - share + (throughput * sky + 1.0e4) / sensed
            a = 2.0 * f_hz * n * n / sensed
            assert leak == pytest.approx((a + math.sqrt(a * a + 4.0 * a * base)) / 2.0, rel=2.0e-3)
    # The sky and the dark counts both matter at this tolerance.
    assert _solve(sky_rate_hz_per_spectro_arm=(0.0, 0.0))[0] < 0.9 * _solve()[0]
    assert _solve(dark_rate_hz_per_spectro_arm=0.0)[0] < 0.95 * _solve()[0]


def test_spectro_trim_refuses_shared_arms_and_a_dark_lock_in() -> None:
    with pytest.raises(ValueError, match="trim_shared_arms"):
        _solve(sensitivity=_trim_sensitivity(trim_shared_arms=True))
    with pytest.raises(ValueError, match="sees no starlight"):
        _solve(throughput=0.0)
    with pytest.raises(ValueError, match="sees no starlight"):
        _solve(arm_weights=(1.0, 0.0))


def test_spectro_tracking_and_trim_replace_the_detection_terms(_upstream, monkeypatch) -> None:
    state, char, _, tmp = _upstream
    details: list[list[dict[str, Any]]] = []
    combine = spectro_module._arm_combined_with_index

    def recording(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = combine(*args, **kwargs)
        details.append(out["realized_floor_details"])
        return out

    monkeypatch.setattr(spectro_module, "_arm_combined_with_index", recording)
    default = _spectro(state, char, tmp)
    tracked = _spectro(state, char, tmp, tracking_mesh="characterization")
    trimmed = _spectro(state, char, tmp, tracking_mesh="characterization", spectro_setpoint_trim=True)

    # Defaults: the detection tracker, no trim; the options leave the retune alone.
    assert default["tracking_mesh"] == "detection"
    assert default["tracker_characterization_mesh"] is None
    assert default["spectro_leak_fraction_without_trim"] == default["spectro_leak_fraction"]
    np.testing.assert_array_equal(tracked["optimal_chip_params"], default["optimal_chip_params"])
    # The retuned mesh tracks with its own residuals, and its leak follows.
    assert tracked["tracker_characterization_mesh"]["fiber_crlb_m_sqrt_s"] != pytest.approx(
        tracked["tracker_detection_mesh"]["fiber_crlb_m_sqrt_s"], rel=1.0e-6
    )
    assert tracked["realized_spectro_floor"] != pytest.approx(default["realized_spectro_floor"], rel=1.0e-6)
    # The trim: the leak before it is the tracked one; it replaces the
    # detection trim's share in each arm's mean, weighted by photon share,
    # and its own bias in the cross variance.
    assert trimmed["spectro_leak_fraction_without_trim"] == pytest.approx(
        tracked["spectro_leak_fraction"], rel=1.0e-12
    )
    trims = trimmed["spectro_trim_leakage_per_arm"]
    share = trimmed["spectro_detection_trim_share"]
    assert trims.shape == (2,) and share > 0.0
    assert trimmed["spectro_trim_throughput"] == char["awg_throughput"]
    assert trimmed["realized_spectro_floor"] - trimmed["realized_spectro_floor_without_trim"] == pytest.approx(
        trimmed["spectro_trim_leakage"] - share, rel=1.0e-9
    )
    first, second = details[-2], details[-1]  # the trimmed stage's two passes
    for arm, (before, after) in enumerate(zip(first, second, strict=True)):
        assert after["bias_leakage"] == trims[arm]
        assert after["cross_var"] == pytest.approx(
            4.0 * trims[arm] * after["bias_s"] / after["bias_d"], rel=1.0e-12
        )
        assert after["cross_var"] != pytest.approx(before["cross_var"], rel=1.0e-3)
        assert after["floor"] == pytest.approx(before["floor"] - share + trims[arm], rel=1.0e-12)
    assert trimmed["spectro_leak_rms_fraction"] != pytest.approx(tracked["spectro_leak_rms_fraction"], rel=1.0e-3)


def test_spectro_trim_counts_only_the_dispersed_light(_upstream) -> None:
    state, char, _, tmp = _upstream
    full = _spectro(state, char, tmp, spectro_setpoint_trim=True)
    grid = np.asarray(state.field.wavelength_grid_um)
    edges = np.concatenate([[1.5 * grid[0] - 0.5 * grid[1]], 0.5 * (grid[1:] + grid[:-1])])
    windowed = _spectro(
        state, char, tmp, spectro_setpoint_trim=True, awg_window_um=(float(edges[0]), float(edges[1])),
    )
    fraction = (edges[1] - edges[0]) / (grid[-1] - grid[0] + (grid[1] - grid[0]))
    assert windowed["spectro_trim_throughput"] == pytest.approx(char["awg_throughput"] * fraction, rel=1e-12)
    assert np.all(windowed["spectro_trim_leakage_per_arm"] > full["spectro_trim_leakage_per_arm"])


def test_curve_tracks_and_trims_each_anchor_on_its_own_mesh(_upstream, monkeypatch) -> None:
    state, char, _, tmp = _upstream
    stacks: list[np.ndarray] = []

    def recording(state: SimulationState, sensitivity: Any, u_stack: np.ndarray, **kwargs: Any):
        stacks.append(np.array(u_stack))
        return mesh_tracking(state, sensitivity, u_stack, **kwargs)

    monkeypatch.setattr(detection_curve_module, "mesh_tracking", recording)
    params = {
        k: v for k, v in char.items() if k in CharacterizationDetectionCurve.Params.model_fields
    } | {"n_anchors": 2, "separation_min_mas": 2.0, "separation_max_mas": 200.0, "awg_throughput": 0.7}

    def curve(**options: Any) -> dict[str, Any]:
        return CharacterizationDetectionCurve({**params, **options}, _context(tmp)).apply(
            state
        ).results.components["characterization.detection_curve"]

    results: list[Any] = []
    optimize = detection_curve_module.optimize_characterization

    def keep(**kwargs: Any) -> Any:
        results.append(optimize(**kwargs))
        return results[-1]

    monkeypatch.setattr(detection_curve_module, "optimize_characterization", keep)
    default = curve()
    tracked = curve(tracking_mesh="characterization")
    stacks_tracked = list(stacks)
    trimmed = curve(tracking_mesh="characterization", spectro_setpoint_trim=True)
    retunes = results[-2:]

    assert len(stacks_tracked) == 2 and not np.allclose(stacks_tracked[0], stacks_tracked[1])
    published = tracked["anchor_tracker_characterization_mesh"]
    for index, u_stack in enumerate(stacks_tracked):
        own = _tracking(state, u_stack, tmp).summary
        assert published["fiber_crlb_m_sqrt_s"][index] == own["fiber_crlb_m_sqrt_s"]
    assert all(
        np.asarray(v).dtype != object for v in published.values() if isinstance(v, np.ndarray)
    )
    # Each anchor's leak and SNR use its own tracking.
    for key in ("realized_spectro_floor_per_anchor", "snr_per_anchor"):
        assert np.all(np.abs(tracked[key] / default[key] - 1.0) > 1.0e-6), key
    # The trim per anchor: the leak before it is the tracked one, behind the
    # same AWG throughput as characterization.spectro.
    np.testing.assert_allclose(
        trimmed["anchor_leak_fraction_without_trim"], tracked["spectro_leak_fraction_per_anchor"], rtol=1e-12,
    )
    assert trimmed["spectro_trim_throughput"] == 0.7
    assert trimmed["anchor_spectro_trim_leakage_per_arm"].shape == (2, 2)
    np.testing.assert_allclose(
        trimmed["realized_spectro_floor_per_anchor"] - tracked["realized_spectro_floor_per_anchor"],
        trimmed["anchor_spectro_trim_leakage"] - trimmed["spectro_detection_trim_share"],
        rtol=1e-9,
    )
    # Each anchor alone, its retune frozen, gives the same science result: no
    # anchor's tracking or trim drives another's.
    for index, (separation, retune) in enumerate(zip(trimmed["separations_mas"], retunes, strict=True)):
        monkeypatch.setattr(detection_curve_module, "optimize_characterization", lambda retune=retune, **_: retune)
        alone = curve(
            tracking_mesh="characterization", spectro_setpoint_trim=True, n_anchors=1,
            separation_min_mas=float(separation), separation_max_mas=float(separation),
        )
        for key in ("spectro_leak_fraction_per_anchor", "snr_per_anchor", "anchor_spectro_trim_leakage"):
            assert alone[key][0] == pytest.approx(trimmed[key][index], rel=1e-12), key


def test_sensitivity_publishes_its_floor_without_the_trim_under_every_combine_rule(_upstream) -> None:
    state, _, sensitivity_params, tmp = _upstream
    detected = state.results.components["sensitivity.detection_curve"]
    trim = detected["null_setpoint_leakage"] + detected["setpoint_dither_leakage"]
    assert detected["effective_null_with_disk_without_setpoint_trim"] == pytest.approx(
        detected["effective_null_with_disk"] - trim, rel=1e-12
    )
    profile = {"residual_starlight_separations_mas": (1.0, 1.0e4), "residual_starlight_contrast": (0.5, 0.5)}
    for mode in ("replace", "max"):
        stage = SensitivityDetectionCurve(
            {**sensitivity_params, **profile, "residual_starlight_combine_mode": mode}, _context(tmp),
        )
        payload = stage.apply(state).results.components
        payload = payload[[k for k in payload if k.startswith("sensitivity.detection_curve")][-1]]
        # A profile above the detection floor hides (max) or replaces the trim.
        assert payload["effective_null_with_disk_without_setpoint_trim"] == payload["effective_null_with_disk"]
        assert spectro_module._detection_trim_spectro_share(payload, 1, 1) == 0.0


def test_options_refuse_planet_pointing_and_the_chromatic_piston(_upstream) -> None:
    _, char, _, _ = _upstream
    for options in (
        {"pointing": "planet", "tracking_mesh": "characterization"},
        {"chromatic_piston": True, "tracking_mesh": "characterization"},
    ):
        with pytest.raises(ValidationError, match="star-centered"):
            SpectroCharacterization.Params.model_validate({**char, **options})
    # spectro_setpoint_trim is supported under planet pointing and chromatic_piston.
    for options in (
        {"pointing": "planet", "spectro_setpoint_trim": True, "spectro_n_trim_modes": 2},
        {"chromatic_piston": True, "spectro_setpoint_trim": True, "spectro_n_trim_modes": 2},
        {
            "pointing": "planet",
            "chromatic_piston": True,
            "spectro_setpoint_trim": True,
            "spectro_n_trim_modes": 2,
        },
    ):
        validated = SpectroCharacterization.Params.model_validate({**char, **options})
        assert validated.spectro_setpoint_trim is True
    with pytest.raises(ValidationError, match="spectro_setpoint_trim"):
        SpectroCharacterization.Params.model_validate({**char, "spectro_n_trim_modes": 1})


def _analytic_trim_leakage(
    *,
    sensed_rate_hz: float,
    base_floor_null: float,
    bg_rate_hz: float,
    n_trim_modes: int,
    loop_bandwidth_hz: float,
) -> float:
    """Closed-form fixed point of L = n sqrt(2 f (N + B/S + L) / S)."""

    n_floor = base_floor_null + bg_rate_hz / sensed_rate_hz
    if n_floor <= 0.0:
        return 0.0
    a = 2.0 * loop_bandwidth_hz * float(n_trim_modes**2) / sensed_rate_hz
    return 0.5 * (a + math.sqrt(a * a + 4.0 * a * n_floor))


def test_spectro_trim_scale_invariance_and_zero_coupled_star(_upstream) -> None:
    state, _, _, _ = _upstream
    sensitivity = state.results.components["sensitivity.detection_curve"]
    stellar_hz = 1.0e8
    throughput = 0.25
    floor = 3.0e-6
    sky_hz = 50.0
    dark_hz = 10.0
    n_modes = 2
    f_hz = 1.0

    star_centered = spectro_trim(
        sensitivity=sensitivity,
        stellar_rate_hz=stellar_hz,
        arm_weights=(0.5, 0.5),
        floor_per_arm=(floor, floor),
        detection_share=0.0,
        sky_rate_hz_per_spectro_arm=(sky_hz, sky_hz),
        dark_rate_hz_per_spectro_arm=dark_hz,
        n_spectro_ports=1,
        throughput=throughput,
        n_trim_modes=n_modes,
        loop_bandwidth_hz=f_hz,
        stage_name="test",
        coupled_star_fraction=1.0,
    )
    # Independent closed-form fixed point in coupled-star units: S -> r*S,
    # floor -> floor/r, bg -> bg, then multiply the coupled-star leak by r.
    r_star = 5.0e-3
    sensed_coupled = 0.5 * stellar_hz * throughput * r_star
    expected = (
        _analytic_trim_leakage(
            sensed_rate_hz=sensed_coupled,
            base_floor_null=floor / r_star,
            bg_rate_hz=throughput * sky_hz + dark_hz,
            n_trim_modes=n_modes,
            loop_bandwidth_hz=f_hz,
        )
        * r_star
    )
    planet_pointed = spectro_trim(
        sensitivity=sensitivity,
        stellar_rate_hz=stellar_hz,
        arm_weights=(0.5, 0.5),
        floor_per_arm=(floor, floor),
        detection_share=0.0,
        sky_rate_hz_per_spectro_arm=(sky_hz, sky_hz),
        dark_rate_hz_per_spectro_arm=dark_hz,
        n_spectro_ports=1,
        throughput=throughput,
        n_trim_modes=n_modes,
        loop_bandwidth_hz=f_hz,
        stage_name="test",
        coupled_star_fraction=r_star,
    )
    assert planet_pointed.leakage_per_arm == pytest.approx(star_centered.leakage_per_arm, rel=1e-12)
    assert planet_pointed.leakage_per_arm[0] == pytest.approx(expected, rel=2.0e-3)

    zero_star = spectro_trim(
        sensitivity=sensitivity,
        stellar_rate_hz=stellar_hz,
        arm_weights=(0.5, 0.5),
        floor_per_arm=(floor, floor),
        detection_share=1.0e-6,
        sky_rate_hz_per_spectro_arm=(sky_hz, sky_hz),
        dark_rate_hz_per_spectro_arm=dark_hz,
        n_spectro_ports=1,
        throughput=throughput,
        n_trim_modes=n_modes,
        loop_bandwidth_hz=f_hz,
        stage_name="test",
        coupled_star_fraction=0.0,
    )
    assert zero_star.leakage_per_arm == (0.0, 0.0)

    # Reject trims where the analytic fixed point exceeds 1 rad dither even
    # when trim leakage stays below coupled_star_fraction (and even where the
    # finite-iteration solver stops just under 1 rad: 0.9998 vs 1.0006 rad).
    exact_boundary = _analytic_trim_leakage(
        sensed_rate_hz=1.0e5,
        base_floor_null=1.0e-5,
        bg_rate_hz=0.0,
        n_trim_modes=2,
        loop_bandwidth_hz=1.0,
    )
    r_boundary = 3.555e-4
    assert exact_boundary < r_boundary
    assert math.sqrt(4.0 * exact_boundary / r_boundary) > 1.0
    with pytest.raises(ValueError, match="infeasible"):
        spectro_trim(
            sensitivity=sensitivity,
            stellar_rate_hz=1.0e5,
            arm_weights=(1.0,),
            floor_per_arm=(1.0e-5,),
            detection_share=0.0,
            sky_rate_hz_per_spectro_arm=(0.0,),
            dark_rate_hz_per_spectro_arm=0.0,
            n_spectro_ports=1,
            throughput=1.0,
            n_trim_modes=2,
            loop_bandwidth_hz=1.0,
            stage_name="test",
            coupled_star_fraction=r_boundary,
        )


def test_spectro_trim_mkid_uses_unit_throughput_unless_broadband_through_awg(_upstream) -> None:
    state, char, _, tmp = _upstream
    mkid_det = {
        **state.results.components["detector.mkid"],
        "resolving_power_ref": 30.0,
        "lambda_ref_um": 1.0,
    }
    mkid_state = _with_component(state, "detector.mkid", mkid_det)
    mkid_off = _spectro(
        mkid_state,
        char,
        tmp,
        spectrograph="mkid",
        awg_throughput=0.7,
        broadband_through_awg=False,
        spectro_setpoint_trim=True,
        spectro_n_trim_modes=2,
    )
    mkid_on = _spectro(
        mkid_state,
        char,
        tmp,
        spectrograph="mkid",
        awg_throughput=0.7,
        broadband_through_awg=True,
        spectro_setpoint_trim=True,
        spectro_n_trim_modes=2,
    )
    assert mkid_off["spectro_trim_throughput"] == pytest.approx(1.0, rel=1e-12)
    assert mkid_on["spectro_trim_throughput"] == pytest.approx(0.7, rel=1e-12)
    assert mkid_on["spectro_trim_leakage"] > mkid_off["spectro_trim_leakage"]


def test_spectro_trim_splits_calibration_noise_by_arm_rate_share(_upstream, monkeypatch) -> None:
    state, char, _, tmp = _upstream
    seen: list[dict[str, Any]] = []
    solve = spectro_module.spectro_trim

    def recording(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return solve(**kwargs)

    monkeypatch.setattr(spectro_module, "spectro_trim", recording)
    # Build unequal 60/40 arm rates on the detector payload.
    detector = dict(state.results.components["detector.mkid"])
    rates = np.asarray(detector["uncapped_port_rates"], dtype=np.float64).reshape(-1, 2).copy()
    arm_totals = rates.sum(axis=0)
    total = float(arm_totals.sum())
    rates[:, 0] *= (0.6 * total) / arm_totals[0]
    rates[:, 1] *= (0.4 * total) / arm_totals[1]
    detector["uncapped_port_rates"] = rates.reshape(-1)
    unequal_state = _with_component(state, "detector.mkid", detector)
    sens = unequal_state.results.components["sensitivity.detection_curve"]
    cal = 1.0e-5
    spectro_module._spectro_trim(
        state=unequal_state,
        sensitivity=sens,
        metrics={"realized_floor_details": [{"floor": 2.0e-5}, {"floor": 2.0e-5}]},
        arm_static_leak={0: 1.0e-6, 1: 1.0e-6},
        detector=detector,
        u_stack=unequal_state.results.components["chip.kernel_mzi_mesh"]["u_stack"],
        spectro_idx=np.array([3], dtype=np.intp),
        params=SpectroCharacterization.Params.model_validate(
            {**char, "spectro_setpoint_trim": True, "spectro_n_trim_modes": 2}
        ),
        throughput=0.7,
        dark_rate_hz_per_arm_port=0.0,
        stage_name="test",
        calibration_noise_leak=cal,
        coupled_star_fraction=1.0,
    )
    floors = seen[-1]["floor_per_arm"]
    assert floors[0] == pytest.approx(1.0e-6 + 2.0e-5 + cal / (2.0 * 0.6), rel=1e-12)
    assert floors[1] == pytest.approx(1.0e-6 + 2.0e-5 + cal / (2.0 * 0.4), rel=1e-12)


def test_spectro_trim_planet_pointing_and_chromatic_piston(tmp_path: Path, monkeypatch) -> None:
    from nullsim.config import load_config
    from nullsim.config.hashes import canonical_toml_dumps
    from nullsim.pipeline import run

    base = tomllib.loads((_EXAMPLES / "hdc_ccf_smoke.toml").read_text())
    stages = base["pipeline"]["stages"]
    cut = [stage["id"] for stage in stages].index("characterization")
    patched: list[dict[str, Any]] = []
    for stage in stages[:cut]:
        if stage["id"] == "ao":
            stage = {**stage, "static_wfe_nm_rms": 30.0}
        elif stage["id"] == "sensitivity":
            stage = {
                **stage,
                "auto_setpoint_trim": True,
                "trim_loop_bandwidth_hz": 1.0,
                "n_azimuths": 1,
                "n_realizations_per_azimuth": 16,
                "n_mc_realizations": 16,
            }
        patched.append(stage)
    patched.append({
        "id": "fringe_observability",
        "type": "diagnostics.fringe_observability",
        "simultaneous_science_band_specs": [
            {"center_um": 1.25, "width_um": 0.15, "zero_point_band": "J", "transmission": 0.5},
            {"center_um": 1.63, "width_um": 0.16, "zero_point_band": "H", "transmission": 0.5},
        ],
    })
    cfg = {key: base[key] for key in ("run", "grid", "scene", "observation")}
    cfg["cache"] = {"enabled": False}
    cfg["output"] = {"dir": str(tmp_path / "{timestamp}"), "plots": [], "tables": []}
    cfg["pipeline"] = {"stages": patched}
    cfg_path = tmp_path / "planet_trim.toml"
    cfg_path.write_text(canonical_toml_dumps(cfg))
    state = run(load_config(str(cfg_path))).state
    char = {k: v for k, v in stages[cut].items() if k not in ("id", "type")}
    common = {
        "pointing": "planet",
        "chromatic_piston": True,
        "static_speckle_drift_fraction": 0.1,
        "awg_throughput": 0.7,
    }
    captured_details: list[list[dict[str, Any]]] = []
    combine = spectro_module._arm_combined_with_index

    def recording(*args: Any, **kwargs: Any) -> dict[str, Any]:
        out = combine(*args, **kwargs)
        captured_details.append(out["realized_floor_details"])
        return out

    monkeypatch.setattr(spectro_module, "_arm_combined_with_index", recording)
    untrimmed = _spectro(state, char, tmp_path, **common)
    untrimmed_mc = captured_details[-1][0]["mc_result"]
    trimmed2 = _spectro(
        state, char, tmp_path, **common, spectro_setpoint_trim=True, spectro_n_trim_modes=2
    )
    trimmed1 = _spectro(
        state, char, tmp_path, **common, spectro_setpoint_trim=True, spectro_n_trim_modes=1
    )

    assert trimmed2["spectro_leak_fraction_without_trim"] == pytest.approx(
        untrimmed["spectro_leak_fraction"], rel=1e-12
    )
    share = trimmed2["spectro_detection_trim_share"]
    assert share > 0.0
    assert trimmed2["realized_spectro_floor"] - trimmed2["realized_spectro_floor_without_trim"] == pytest.approx(
        trimmed2["spectro_trim_leakage"] - share, rel=1e-9
    )
    assert trimmed2["spectro_trim_leakage"] > trimmed1["spectro_trim_leakage"] > 0.0
    # Verify the lock-in floor included calibration noise, static speckle drift, and chromatic slope
    # on top of the retuned MC floor (and removed the detection trim share).
    det = state.results.components["detector.mkid"]
    sens = state.results.components["sensitivity.detection_curve"]
    total_star_hz = float(np.sum(det["uncapped_port_rates"]))
    pre_trim_leak = untrimmed["spectro_leak_fraction"] - share
    r_star = float(untrimmed["star_coupling_ratio"])
    assert r_star > 0.0
    expected = (
        _analytic_trim_leakage(
            sensed_rate_hz=total_star_hz * trimmed2["spectro_trim_throughput"] * r_star,
            base_floor_null=pre_trim_leak / r_star,
            bg_rate_hz=trimmed2["spectro_trim_throughput"] * float(untrimmed["sky_rate_hz_per_spectro_arm"]),
            n_trim_modes=2,
            loop_bandwidth_hz=float(sens["trim_loop_bandwidth_hz"]),
        )
        * r_star
    )
    assert trimmed2["spectro_trim_leakage"] == pytest.approx(expected, rel=2.0e-3)

    # Windowed AWG weights static, MC dynamic, speckle drift, chromatic slope,
    # and coupled star fraction strictly over the bins inside awg_window_um
    # while leaving full-band science weights and pre-trim leakage unchanged.
    grid = np.asarray(state.field.wavelength_grid_um, dtype=np.float64)
    dw = float(grid[1] - grid[0])
    mid = grid.size // 2
    win = (float(grid[mid] - 0.5 * dw), float(grid[mid] + 0.5 * dw))
    overlaps = spectro_module._awg_window_bin_overlaps(
        SpectroCharacterization.Params.model_validate({**char, **common, "awg_window_um": win}),
        grid * 1.0e-6,
    )
    assert overlaps[mid] == pytest.approx(1.0, abs=1e-12)
    assert float(np.sum(overlaps)) == pytest.approx(1.0, abs=1e-12)
    windowed = _spectro(
        state,
        char,
        tmp_path,
        **common,
        awg_window_um=win,
        spectro_setpoint_trim=True,
        spectro_n_trim_modes=2,
    )
    assert windowed["spectro_trim_throughput"] == pytest.approx(0.7 / grid.size, rel=1e-9)
    assert windowed["spectro_leak_fraction_without_trim"] == pytest.approx(
        untrimmed["spectro_leak_fraction"], rel=1e-12
    )
    samples = untrimmed_mc.samples_by_wavelength.reshape(
        grid.size, untrimmed_mc.n_azimuths, untrimmed_mc.n_realizations_per_azimuth
    )
    mid_static = float(untrimmed["spectro_nulled_static_leak_fraction_per_wavelength"][mid])
    mid_mc_dyn = max(
        float(np.mean(samples[mid])) - float(untrimmed["spectro_on_axis_null_depth_per_wavelength"][mid]),
        0.0,
    )
    mid_drift = 0.1 * float(untrimmed["spectro_static_speckle_leak_fraction_unnulled_per_wavelength"][mid])
    mid_slope = float(untrimmed["spectro_chromatic_piston_slope_leak_fraction_per_wavelength"][mid])
    mid_cal = float(untrimmed["spectro_calibration_noise_leak_fraction"])
    mid_floor = mid_static + mid_mc_dyn + mid_drift + mid_slope + mid_cal
    mid_r_star = float(untrimmed["star_coupling_ratio_per_wavelength"][mid])
    win_expected = (
        _analytic_trim_leakage(
            sensed_rate_hz=total_star_hz * windowed["spectro_trim_throughput"] * mid_r_star,
            base_floor_null=mid_floor / mid_r_star,
            bg_rate_hz=windowed["spectro_trim_throughput"] * float(untrimmed["sky_rate_hz_per_spectro_arm"]),
            n_trim_modes=2,
            loop_bandwidth_hz=float(sens["trim_loop_bandwidth_hz"]),
        )
        * mid_r_star
    )
    assert windowed["spectro_trim_leakage"] == pytest.approx(win_expected, rel=2.0e-3)
    # The central bin at the design wavelength has a much deeper static null than
    # the band edges, so consistent window weighting lowers the trim leakage here.
    assert windowed["spectro_trim_leakage"] < trimmed2["spectro_trim_leakage"]


def test_spectro_trim_rejects_windowed_coupling_zero(tmp_path: Path) -> None:
    from nullsim.config import load_config
    from nullsim.config.hashes import canonical_toml_dumps
    from nullsim.pipeline import run

    base = tomllib.loads((_EXAMPLES / "hdc_ccf_smoke.toml").read_text())
    stages = base["pipeline"]["stages"]
    cut = [stage["id"] for stage in stages].index("characterization")
    patched: list[dict[str, Any]] = []
    for stage in stages[:cut]:
        if stage["id"] == "ao":
            stage = {**stage, "static_wfe_nm_rms": 0.0}
        elif stage["id"] == "sensitivity":
            stage = {
                **stage,
                "auto_setpoint_trim": True,
                "trim_loop_bandwidth_hz": 1.0,
                "n_azimuths": 1,
                "n_realizations_per_azimuth": 16,
                "n_mc_realizations": 16,
            }
        patched.append(stage)
    patched.append({
        "id": "fringe_observability",
        "type": "diagnostics.fringe_observability",
        "simultaneous_science_band_specs": [
            {"center_um": 1.25, "width_um": 0.15, "zero_point_band": "J", "transmission": 0.5},
            {"center_um": 1.63, "width_um": 0.16, "zero_point_band": "H", "transmission": 0.5},
        ],
    })
    cfg = {key: base[key] for key in ("run", "grid", "scene", "observation")}
    cfg["scene"] = {**cfg["scene"], "planet": {**cfg["scene"]["planet"], "separation_mas": 93.0}}
    cfg["cache"] = {"enabled": False}
    cfg["output"] = {"dir": str(tmp_path / "{timestamp}"), "plots": [], "tables": []}
    cfg["pipeline"] = {"stages": patched}
    cfg_path = tmp_path / "window_zero.toml"
    cfg_path.write_text(canonical_toml_dumps(cfg))
    state = run(load_config(str(cfg_path))).state
    char = {k: v for k, v in stages[cut].items() if k not in ("id", "type")}
    common = {
        "pointing": "planet",
        "chromatic_piston": True,
        "awg_throughput": 0.7,
        "spectro_setpoint_trim": True,
        "spectro_n_trim_modes": 2,
    }
    # Full-band coupling ratio (~8.7e-5) stays inside the small-phase regime,
    # whereas the 1.235-1.265 um window straddles the coupling zero (~5.9e-8)
    # and must be rejected as infeasible.
    full = _spectro(state, char, tmp_path, **common)
    assert full["spectro_trim_leakage"] > 0.0
    with pytest.raises(ValueError, match="infeasible"):
        _spectro(state, char, tmp_path, **common, awg_window_um=(1.235, 1.265))


def test_options_refuse_a_run_without_the_realized_null_mc(_upstream) -> None:
    state, char, _, tmp = _upstream
    sensitivity = dict(state.results.components["sensitivity.detection_curve"])
    no_mc = _with_component(
        state, "sensitivity.detection_curve", {**sensitivity, "n_realizations_per_azimuth": 0}
    )
    for options in ({"spectro_setpoint_trim": True}, {"tracking_mesh": "characterization"}):
        with pytest.raises(ValueError, match="realized-null MC"):
            _spectro(no_mc, char, tmp, **options)


def test_tracking_refuses_a_capped_rate_tracker_and_another_piston_source(_upstream) -> None:
    state, _, _, tmp = _upstream
    components = state.results.components
    u_stack = components["chip.kernel_mzi_mesh"]["u_stack"]
    tracker = dict(components["fringe_tracking.closed_loop"])
    capped = _with_component(
        state,
        "fringe_tracking.closed_loop",
        {**tracker, "tracker_params": {**tracker["tracker_params"], "control_model": "classical", "tracker_qe": None,
                                       "fiber_opd_rms_nm": 0.0, "fiber_crlb_model": "scalar",
                                       "fiber_estimator_model": "boxcar", "fiber_covariance_model": "iid"}},
    )
    with pytest.raises(ValueError, match="true-wavelength rates"):
        _tracking(capped, u_stack, tmp)
    sensitivity = dict(components["sensitivity.detection_curve"])
    other = {**sensitivity, "ao_piston_residual": {**sensitivity["ao_piston_residual"], "source": "fringe_observability"}}
    with pytest.raises(ValueError, match="opd_budget"):
        _tracking(state, u_stack, tmp, sensitivity=other)


def test_tracking_refuses_another_port_partition_and_a_non_square_chip(_upstream) -> None:
    state, _, _, _ = _upstream
    components = state.results.components
    u_stack = components["chip.kernel_mzi_mesh"]["u_stack"]
    with pytest.raises(ValueError, match="port partition"):
        deployed_state(state, u_stack, (1, 2, 1), "test")
    chip = components["chip.kernel_mzi_mesh"]
    rectangular = _with_component(
        state, "chip.kernel_mzi_mesh", {**chip, "u_stack": np.concatenate([chip["u_stack"]] * 2)}
    )
    with pytest.raises(ValueError, match="square chip"):
        deployed_state(rectangular, u_stack, _PORT_COUNTS, "test")


def test_tracking_refuses_a_detector_without_a_count_model(_upstream) -> None:
    state, _, _, _ = _upstream
    detector = {
        k: v
        for k, v in state.results.components["detector.mkid"].items()
        if k != "port_rate_hz_per_unit_power"
    }
    with pytest.raises(ValueError, match="count model"):
        deployed_state(
            _with_component(state, "detector.mkid", detector),
            state.results.components["chip.kernel_mzi_mesh"]["u_stack"],
            _PORT_COUNTS,
            "test",
        )


def test_detection_summary_takes_a_piston_rms_per_mode_with_both_options_off(_upstream) -> None:
    state, char, _, tmp = _upstream
    sensitivity = dict(state.results.components["sensitivity.detection_curve"])
    vector = _with_component(
        state,
        "sensitivity.detection_curve",
        {**sensitivity, "ao_piston_opd_rms_per_sub_m": np.full(4, float(sensitivity["ao_piston_opd_rms_per_sub_m"]))},
    )
    spectro = _spectro(vector, char, tmp)
    assert spectro["tracker_detection_mesh"]["piston_rms_per_mode_m"].shape == (4,)
    params = {k: v for k, v in char.items() if k in CharacterizationDetectionCurve.Params.model_fields}
    CharacterizationDetectionCurve(
        params | {"n_anchors": 1, "separation_min_mas": 50.0, "separation_max_mas": 50.0}, _context(tmp)
    ).apply(vector)


def test_spectro_trim_is_wired_to_the_stage_detector_sky_and_readout(_upstream, monkeypatch) -> None:
    state, char, _, tmp = _upstream
    seen: list[dict[str, Any]] = []
    solve = spectro_module.spectro_trim

    def recording(**kwargs: Any) -> Any:
        seen.append(kwargs)
        return solve(**kwargs)

    monkeypatch.setattr(spectro_module, "spectro_trim", recording)
    options = {"spectro_setpoint_trim": True, "n_dark_count_hz": 1.0e3, "n_spectro_pixels": 4}
    out = _spectro(state, char, tmp, **options)
    wiring = seen[-1]
    detector = state.results.components["detector.mkid"]
    per_arm = np.asarray(detector["uncapped_port_rates"]).reshape(-1, 2).sum(axis=0)
    assert wiring["stellar_rate_hz"] == pytest.approx(per_arm.sum(), rel=1e-12)
    np.testing.assert_allclose(wiring["arm_weights"], per_arm / per_arm.sum(), rtol=1e-12)
    np.testing.assert_allclose(out["spectro_trim_arm_stellar_shares"], per_arm / per_arm.sum(), rtol=1e-12)
    # Every read pixel in every AWG bin, as the AWG payload charges it.
    assert wiring["dark_rate_hz_per_spectro_arm"] == 1.0e3 * 4 * out["awg_n_bins"]
    assert out["awg"]["total_dark_rate_hz_across_bins"] == pytest.approx(
        2 * wiring["dark_rate_hz_per_spectro_arm"], rel=1e-12
    )
    assert np.mean(wiring["sky_rate_hz_per_spectro_arm"]) == pytest.approx(
        out["sky_rate_hz_per_spectro_arm"], rel=1e-12
    )
    assert wiring["throughput"] == char["awg_throughput"]
    darker = _spectro(state, char, tmp, **{**options, "n_spectro_pixels": 16})
    assert np.all(darker["spectro_trim_leakage_per_arm"] > out["spectro_trim_leakage_per_arm"])


def test_spectro_trim_refuses_a_legacy_sensitivity_payload(_upstream) -> None:
    state, char, _, tmp = _upstream
    sensitivity = {
        k: v
        for k, v in state.results.components["sensitivity.detection_curve"].items()
        if k not in ("effective_null_with_disk_without_setpoint_trim", "realized_null_depth")
    }
    legacy = _with_component(state, "sensitivity.detection_curve", sensitivity)
    with pytest.raises(ValueError, match="effective_null_with_disk_without_setpoint_trim"):
        _spectro(legacy, char, tmp, spectro_setpoint_trim=True)


def test_curve_tracker_columns_hash_alike_without_a_fiber_crlb() -> None:
    from nullsim.pipeline._canonical import canonical_digest

    def anchor(crlb: float | None) -> dict[str, Any]:
        summary = {key: 1.0 for key in TRACKER_SUMMARY_KEYS} | {
            "fiber_crlb_m_sqrt_s": crlb, "tracker_rate_clipped": False,
            "tracker_rate_source": "on_axis", "piston_rms_per_mode_m": 1.0e-9,
        }
        return {
            "tracking_mesh": "characterization", "tracker_detection_mesh": None,
            "tracker_characterization_mesh": summary, "tracker_rate_clipped": False,
            "spectro_setpoint_trim": False, "spectro_n_trim_modes": None,
            "spectro_trim_loop_bandwidth_hz": None, "spectro_trim_throughput": None,
            "spectro_detection_trim_share": None, "spectro_trim_leakage": None,
            "spectro_trim_leakage_per_arm": None,
        }

    def build() -> dict[str, Any]:
        return detection_curve_module._anchor_mesh_tracking_payload(
            [anchor(None), anchor(2.0e-11)], np.zeros(2)
        )

    first, second = build(), build()
    column = first["anchor_tracker_characterization_mesh"]["fiber_crlb_m_sqrt_s"]
    assert column.dtype == np.float64 and np.isnan(column[0])
    assert first["anchor_tracker_characterization_mesh"]["tracker_rate_source"] == ("on_axis", "on_axis")
    assert canonical_digest(first) == canonical_digest(second)
