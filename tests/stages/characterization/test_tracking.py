"""Tests for fringe tracking and the setpoint trim on the characterization mesh."""

from __future__ import annotations

import math
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import nullsim.stages.characterization.detection_curve as detection_curve_module
from nullsim.pipeline import RunContext, SimulationState
from nullsim.stages.characterization import (
    CharacterizationDetectionCurve,
    SpectroCharacterization,
)
from nullsim.stages.characterization.tracking import (
    TRACKER_SUMMARY_KEYS,
    mesh_tracking,
    spectro_trim,
)

_EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "test"
_PORTS = {"n_bright_ports": 2, "n_dark_ports": 1, "n_spectro_ports": 1}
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
_COVARIANCE_KEYS = (
    "ao_piston_opd_rms_per_sub_m",
    "ao_piston_opd_covariance_m2",
    "shared_piston_opd_covariance_m2",
    "common_piston_opd_covariance_m2",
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


@pytest.fixture(scope="module")
def _upstream(tmp_path_factory: pytest.TempPathFactory) -> tuple[SimulationState, dict[str, Any], Path]:
    """examples/test/kilo_maunakea.toml (four telescopes, one mode each) with a
    spectro port, KILO's photon-Kalman chip-Fisher tracker, and the realized-null
    MC with the setpoint trim, up to its characterization stage. Returns the
    state, characterization params from hdc_ccf_smoke.toml, and a run directory."""

    from nullsim.config import load_config
    from nullsim.config.hashes import canonical_toml_dumps
    from nullsim.pipeline import run

    tmp = tmp_path_factory.mktemp("tracking")
    base = tomllib.loads((_EXAMPLES / "kilo_maunakea.toml").read_text())
    stages = []
    for stage in base["pipeline"]["stages"]:
        if stage["id"] == "performance":
            break
        if stage["id"] in ("chip_opt", "chip", "detector", "sensitivity"):
            stage = {**stage, **_PORTS}
        if stage["id"] == "fringe_tracking":
            stage = {**stage, **_TRACKER}
        if stage["id"] == "sensitivity":
            stage = {
                **stage,
                "n_azimuths": 1,
                "n_pa_samples": 12,
                "n_realizations_per_azimuth": 32,
                "n_mc_realizations": 32,
                "auto_setpoint_trim": True,
            }
        stages.append(stage)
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
    return run(load_config(str(path))).state, char, tmp


def _tracking(state: SimulationState, u_stack: np.ndarray, tmp: Path):
    sensitivity = state.results.components["sensitivity.detection_curve"]
    return mesh_tracking(
        state, sensitivity, u_stack, arms_share_chip=False,
        context=_context(tmp), stage_name="test",
    )


def test_mesh_tracking_on_the_detection_mesh_reproduces_tracker_and_sensitivity(
    _upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    state, _, tmp = _upstream
    components = state.results.components
    tracking = _tracking(state, components["chip.kernel_mzi_mesh"]["u_stack"], tmp)

    tracker = components["fringe_tracking.closed_loop"]
    for key in TRACKER_SUMMARY_KEYS:
        if isinstance(tracker[key], bool):
            assert tracking.summary[key] == tracker[key]
        else:
            assert tracking.summary[key] == pytest.approx(tracker[key], rel=_ROUNDOFF), key
    sensitivity = components["sensitivity.detection_curve"]
    for key in _COVARIANCE_KEYS:
        expected = np.asarray(sensitivity[key])
        np.testing.assert_allclose(
            tracking.sensitivity[key], expected, rtol=0.0, atol=_ROUNDOFF * np.max(np.abs(expected)),
        )
    bandwidths = sensitivity["effective_systematic_bandwidth_diagnostics"]
    assert tracking.sensitivity["effective_systematic_bandwidth_diagnostics"][
        "f_piston_hz"
    ] == pytest.approx(bandwidths["f_piston_hz"], rel=_ROUNDOFF)


def test_mesh_tracking_on_a_mesh_starving_the_bright_ports_raises_the_residuals(
    _upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    state, _, tmp = _upstream
    u_stack = state.results.components["chip.kernel_mzi_mesh"]["u_stack"]
    good = _tracking(state, u_stack, tmp).summary
    # The null and spectro outputs on the tracker's bright ports.
    worse = _tracking(state, u_stack[[2, 3, 0, 1]], tmp).summary

    assert worse["tracker_rate_per_port_hz"] < 1.0e-2 * good["tracker_rate_per_port_hz"]
    assert worse["crlb_m_sqrt_s"] > 2.0 * good["crlb_m_sqrt_s"]
    assert worse["residual_common_differential_nm"] > good["residual_common_differential_nm"]
    assert worse["piston_rms_per_mode_m"] > good["piston_rms_per_mode_m"]


def _trim_state(stellar_rate_hz: float) -> SimulationState:
    state = SimulationState.empty({"wavelength_grid_um": (1.2, 1.25, 1.3)})
    detector = {
        "port_rates": np.array([0.6, 0.4 - 1.0e-4, 1.0e-4]) * stellar_rate_hz,
        "port_labels": ("bright_0", "bright_1", "dark_0"),
    }
    return replace(state, results=state.results.add_component("detector.mkid", detector))


def test_spectro_trim_is_the_self_consistent_lock_in_leak_behind_the_spectrograph() -> None:
    # Each arm: L = n sqrt(2 f (N + sky/S + L) / S), S the arm's stellar rate
    # behind the spectrograph (photon_limited_setpoint_trim; the background
    # term's throughput cancels), N the leak without any trim.
    stellar_rate_hz, sky_hz, throughput, share, f_hz = 2.0e9, 40.0, 0.7, 1.0e-6, 1.0
    sensitivity = {
        "unitary_arm_weights": np.array([0.55, 0.45]),
        "n_trim_modes": 12,
        "trim_loop_bandwidth_hz": f_hz,
        "wavelengths_m": (1.2e-6, 1.25e-6, 1.3e-6),
        "trim_shared_arms": False,
    }
    floors = (2.0e-5, 3.0e-5)

    def solve(n: int) -> tuple[float, ...]:
        return spectro_trim(
            state=_trim_state(stellar_rate_hz),
            sensitivity=sensitivity,
            floor_per_arm=floors,
            detection_share=share,
            sky_rate_hz_per_spectro_arm=sky_hz,
            n_spectro_ports=1,
            throughput=throughput,
            n_trim_modes=n,
            loop_bandwidth_hz=None,
            stage_name="test",
        ).leakage_per_arm

    for n, leakage in ((12, solve(None)), (1, solve(1))):  # type: ignore[arg-type]
        for weight, floor, leak in zip((0.55, 0.45), floors, leakage, strict=True):
            rate = stellar_rate_hz * throughput * weight
            base = floor - share + sky_hz / (stellar_rate_hz * weight)
            a = 2.0 * f_hz * n * n / rate
            assert leak == pytest.approx((a + math.sqrt(a * a + 4.0 * a * base)) / 2.0, rel=2.0e-3)

    with pytest.raises(ValueError, match="trim_shared_arms"):
        spectro_trim(
            state=_trim_state(stellar_rate_hz),
            sensitivity={**sensitivity, "trim_shared_arms": True},
            floor_per_arm=floors, detection_share=share, sky_rate_hz_per_spectro_arm=sky_hz,
            n_spectro_ports=1, throughput=throughput, n_trim_modes=None,
            loop_bandwidth_hz=None, stage_name="test",
        )


def test_spectro_tracking_and_trim_replace_the_detection_terms(
    _upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    state, char, tmp = _upstream

    def spectro(**options: object) -> dict[str, Any]:
        stage = SpectroCharacterization({**char, **options}, _context(tmp))
        return stage.apply(state).results.components["characterization.spectro"]

    default = spectro()
    tracked = spectro(tracking_mesh="characterization")
    trimmed = spectro(tracking_mesh="characterization", spectro_setpoint_trim=True)

    # Defaults: the detection tracker, no trim; the options leave the retune alone.
    assert default["tracking_mesh"] == "detection"
    assert default["tracker_characterization_mesh"] is None
    assert default["spectro_leak_fraction_without_trim"] == default["spectro_leak_fraction"]
    np.testing.assert_array_equal(tracked["optimal_chip_params"], default["optimal_chip_params"])
    # The retuned mesh tracks with its own residuals.
    assert tracked["tracker_characterization_mesh"]["crlb_m_sqrt_s"] != pytest.approx(
        tracked["tracker_detection_mesh"]["crlb_m_sqrt_s"], rel=1.0e-6
    )
    assert tracked["realized_spectro_floor"] != pytest.approx(
        default["realized_spectro_floor"], rel=1.0e-6
    )
    # The trim: the leak before it is the tracked one, and it replaces the
    # detection trim's share in the mean (one arm, weight 1).
    assert trimmed["spectro_leak_fraction_without_trim"] == pytest.approx(
        tracked["spectro_leak_fraction"], rel=1.0e-12
    )
    assert trimmed["spectro_detection_trim_share"] > 0.0
    assert trimmed["spectro_trim_throughput"] == char["awg_throughput"]
    assert trimmed["realized_spectro_floor"] - trimmed[
        "realized_spectro_floor_without_trim"
    ] == pytest.approx(
        trimmed["spectro_trim_leakage"] - trimmed["spectro_detection_trim_share"], rel=1.0e-9
    )


def test_curve_tracks_each_anchor_on_its_own_mesh(
    _upstream: tuple[SimulationState, dict[str, Any], Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state, char, tmp = _upstream
    stacks: list[np.ndarray] = []

    def recording(state: SimulationState, sensitivity: Any, u_stack: np.ndarray, **kwargs: Any):
        stacks.append(np.array(u_stack))
        return mesh_tracking(state, sensitivity, u_stack, **kwargs)

    monkeypatch.setattr(detection_curve_module, "mesh_tracking", recording)
    params = {
        k: v
        for k, v in char.items()
        if k in CharacterizationDetectionCurve.Params.model_fields
    } | {"n_anchors": 2, "separation_min_mas": 15.0, "separation_max_mas": 60.0}
    curve = CharacterizationDetectionCurve(
        params | {"tracking_mesh": "characterization"}, _context(tmp)
    ).apply(state).results.components["characterization.detection_curve"]

    assert len(stacks) == 2 and not np.allclose(stacks[0], stacks[1])
    published = curve["anchor_tracker_characterization_mesh"]
    for index, u_stack in enumerate(stacks):
        own = _tracking(state, u_stack, tmp).summary
        assert published["crlb_m_sqrt_s"][index] == own["crlb_m_sqrt_s"]
        assert published["residual_common_differential_nm"][index] == (
            own["residual_common_differential_nm"]
        )
    assert published["crlb_m_sqrt_s"][0] != published["crlb_m_sqrt_s"][1]
