"""Tests for the characterization.spectro stage."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from nullsim.pipeline import (
    Field,
    Geometry,
    RunContext,
    Scene,
    SimulationState,
    Throughput,
)
from nullsim.pipeline.state import Results
from nullsim.stages.characterization import (
    CharacterizationDetectionCurve,
    SpectroCharacterization,
)
from nullsim.stages.characterization.spectro import (
    _band_evaluated_spectro_metrics,
    _characterization_wavelength_grid,
    _find_mkid_detector_component,
    _find_sensitivity_component,
    _mc_piston_opd_covariance_m2,
    _realized_spectro_floor_for_stack,
    _realized_spectro_floor,
    _spectro_sky_rate_hz,
    _static_spectro_leak_fraction,
)
import nullsim.stages.characterization.detection_curve as detection_curve_module


def _context(tmp_path: Path) -> RunContext:
    return RunContext(
        rng=np.random.default_rng(0),
        config_hash="characterization-spectro",
        sweep_coord_tuple=(),
        instance_id="characterization",
        run_dir=tmp_path,
    )


def _state() -> SimulationState:
    wavelengths_um = (1.20, 1.25, 1.30)
    state = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    n_modes = 2
    components = {
        "sensitivity.detection_curve": {
            "coupling_per_sub": np.ones(n_modes),
            "sub_areas_m2": np.ones(n_modes),
            "sub_diameters_m": np.ones(n_modes),
            "effective_null_with_disk": 1.0e-4,
            "null_instability": 0.0,
            "effective_systematic_bandwidth_hz": 1000.0,
            "wavelengths_m": tuple(w * 1.0e-6 for w in wavelengths_um),
        },
        "detector.mkid": {
            "port_rates": np.array([1000.0, 1.0]),
            "port_labels": ("bright_0", "dark_0"),
            "integration_time_s": 100.0,
            "detector_qe": 1.0,
        },
    }
    return replace(
        state,
        scene=Scene(
            star_jmag=4.0,
            star_angular_diameter_mas=0.0,
            planet_contrast=1.0e-6,
            planet_separation_mas=10.0,
            planet_position_angle_deg=90.0,
        ),
        geometry=Geometry(
            diameter_m=1.0,
            area_m2=math.pi / 4.0,
            collecting_area_m2=math.pi / 4.0,
            effective_collecting_area_m2=2.0,
            n_apertures=1,
            aperture_positions_pupil_m=np.array([[0.0, 0.0], [10.0, 0.0]]),
        ),
        field=Field(
            amplitudes=np.ones((n_modes, len(wavelengths_um), 1), dtype=np.complex128),
            wavelength_grid_um=wavelengths_um,
        ),
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=(1.0, 1.0, 1.0),
        ),
        results=Results(components=components),
    )


def test_spectro_characterization_writes_payload(tmp_path: Path) -> None:
    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_restarts": 1,
            "max_iter": 50,
            "seed": 0,
            "broadband_n_wavelengths": 1,
        },
        context=_context(tmp_path),
    )

    out = stage.apply(_state())
    payload = out.results.components["characterization.spectro"]

    assert payload["snr"] >= 0.0
    assert payload["max_spectral_resolution"] >= 0.0
    assert payload["spectro_throughput"] >= 0.0
    assert payload["leakage_rate_hz"] > 0.0
    assert payload["optimal_u_stack"].shape == (2, 2, 3)
    assert payload["detected_stellar_rate_by_wavelength_hz"].shape == (3,)
    assert payload["spectro_static_leak_fraction"] == pytest.approx(
        payload["spectro_band_static_leak_fraction"]
    )
    assert payload["spectro_leak_fraction"] == pytest.approx(
        payload["spectro_band_leak_fraction"]
    )
    assert payload["spectro_band_on_axis_null_depth"] >= 0.0
    assert payload["spectro_planet_throughput_per_wavelength"].shape == (3,)
    assert payload["spectro_planet_to_star_ratio_per_wavelength"].shape == (3,)
    assert isinstance(payload["optimization_success"], bool)
    assert np.isfinite(payload["optimization_constraint_margin"])
    assert payload["spectrograph"] == "awg"
    assert payload["awg_n_bins"] == payload["awg"]["n_bins"]
    assert payload["awg"]["bin_centers_m"].shape == (payload["awg_n_bins"],)


def test_spectro_characterization_writes_awg_spectrum(tmp_path: Path) -> None:
    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_restarts": 1,
            "max_iter": 50,
            "seed": 0,
            "broadband_n_wavelengths": 1,
            "awg_resolving_power": 100.0,
            "awg_throughput": 0.5,
            "awg_free_spectral_range_fraction": 0.5,
            "awg_pixels_per_resolution_element": 2,
            "n_dark_count_hz": 2.0,
            "n_sky_background_hz": 100.0,
            "n_spectro_pixels": 3,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(_state()).results.components["characterization.spectro"]
    awg = payload["awg"]

    assert payload["awg_resolving_power"] == pytest.approx(100.0)
    assert payload["awg_n_bins"] == 12
    assert awg["throughput"] == pytest.approx(0.5)
    assert awg["free_spectral_range_fraction"] == pytest.approx(0.5)
    assert np.sum(awg["planet_rate_hz_per_bin"]) == pytest.approx(
        payload["planet_signal_rate_hz"] * 0.25,
    )
    assert np.sum(awg["leakage_rate_hz_per_bin"]) == pytest.approx(
        payload["leakage_rate_hz"] * 0.25,
    )
    assert np.sum(awg["sky_rate_hz_per_bin"]) == pytest.approx(25.0)
    assert awg["dark_rate_hz_per_bin"][0] == pytest.approx(6.0)
    assert payload["awg_min_snr_per_bin"] == pytest.approx(
        np.min(awg["snr_per_bin"]),
    )


def test_awg_resolving_power_defaults_independently_of_resolving_power_cap(
    tmp_path: Path,
) -> None:
    """A deliberately uncapped ``resolving_power_cap`` (used to free the
    SNR-limited max-R search) must NOT drive the AWG channel count. Before the
    fix the unset ``awg_resolving_power`` fell back to ``resolving_power_cap``,
    so a 1e9 cap built a ~1e8-bin AWG grid and allocated tens of GB, OOM-killing
    CI runners."""

    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_restarts": 1,
            "max_iter": 50,
            "seed": 0,
            "broadband_n_wavelengths": 1,
            # Uncap the max-R search; leave awg_resolving_power unset.
            "resolving_power_cap": 1.0e9,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(_state()).results.components["characterization.spectro"]

    # AWG resolving power is the bounded hardware default, not the search cap.
    assert payload["awg_resolving_power"] == pytest.approx(10_000.0)
    assert payload["awg_n_bins"] == payload["awg"]["n_bins"]
    # Sanity: the bin grid is small, nowhere near the ~1e8 bins the bug built.
    assert payload["awg_n_bins"] < 100_000


def test_spectro_characterization_mkid_spectrograph_uses_detector_r(
    tmp_path: Path,
) -> None:
    state = _state()
    components = dict(state.results.components)
    detector = dict(components["detector.mkid"])
    detector["resolving_power_ref"] = 30.0
    detector["lambda_ref_um"] = 1.0
    components["detector.mkid"] = detector
    state = replace(state, results=Results(components=components))
    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_restarts": 1,
            "max_iter": 50,
            "seed": 0,
            "broadband_n_wavelengths": 1,
            "spectrograph": "mkid",
            "resolving_power_cap": 1000.0,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["characterization.spectro"]

    assert payload["spectrograph"] == "mkid"
    assert payload["upstream_detector_component"] == "detector.mkid"
    assert payload["mkid_resolving_power"] == pytest.approx(30.0 / 1.25)
    assert payload["mkid_lambda_ref_um"] == pytest.approx(1.0)
    assert payload["mkid_pixels_per_resolution_element"] == 1
    assert payload["mkid_min_snr_per_bin"] == pytest.approx(
        payload["mkid_snr_per_bin"]
    )
    assert payload["max_spectral_resolution"] <= payload["mkid_resolving_power"]
    assert "awg" not in payload


def test_spectro_characterization_mkid_requires_mkid_detector(
    tmp_path: Path,
) -> None:
    state = _state()
    components = dict(state.results.components)
    components["detector.snspd"] = components.pop("detector.mkid")
    state = replace(state, results=Results(components=components))
    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_restarts": 1,
            "max_iter": 50,
            "seed": 0,
            "broadband_n_wavelengths": 1,
            "spectrograph": "mkid",
        },
        context=_context(tmp_path),
    )

    with pytest.raises(ValueError, match="detector.mkid"):
        stage.apply(state)


def test_spectro_characterization_mkid_requires_enabled_resolution(
    tmp_path: Path,
) -> None:
    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_restarts": 1,
            "max_iter": 50,
            "seed": 0,
            "broadband_n_wavelengths": 1,
            "spectrograph": "mkid",
        },
        context=_context(tmp_path),
    )

    with pytest.raises(ValueError, match="R-enabled"):
        stage.apply(_state())


def test_spectro_characterization_mkid_rejects_multiple_spectro_ports() -> None:
    with pytest.raises(ValidationError, match="exactly one spectro port"):
        SpectroCharacterization.Params(
            n_modes=3,
            n_bright_ports=1,
            n_dark_ports=0,
            n_spectro_ports=2,
            spectrograph="mkid",
        )


def test_spectro_characterization_enforces_null_floor(tmp_path: Path) -> None:
    """A real null_floor must be honoured by the optimizer at design λ.

    The deployed chromatic stack can have larger off-design leakage; that
    is reported separately in the band-evaluated leakage fields.
    """

    null_floor = 1.0e-3
    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": null_floor,
            "n_restarts": 4,
            "max_iter": 400,
            "seed": 1,
            "broadband_n_wavelengths": 1,
        },
        context=_context(tmp_path),
    )
    payload = stage.apply(_state()).results.components["characterization.spectro"]
    assert payload["spectro_null_depth"] <= 1.01 * null_floor


def test_spectro_characterization_publishes_tracker_observability(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_restarts": 1,
            "max_iter": 80,
            "seed": 0,
            "backend": "torch",
            "tracker_observability_weight": 1.0e-3,
            "tracker_observability_crlb_weight": 1.0e-4,
            "tracker_observability_crlb_target_nm": 100.0,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(_state()).results.components["characterization.spectro"]

    singular = payload["tracker_observability_singular_values_per_nm"]
    assert singular.shape == (1,)
    assert singular[0] > 0.0
    assert payload["tracker_observability_crlb_rms_nm"] > 0.0
    assert payload["tracker_observability_basis_source"] == "chip_input_modes"


def test_characterization_curve_accepts_tracker_observability(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    stage = CharacterizationDetectionCurve(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_anchors": 2,
            "separation_min_mas": 1.0,
            "separation_max_mas": 2.0,
            "n_restarts": 1,
            "max_iter": 80,
            "seed": 0,
            "backend": "torch",
            "tracker_observability_weight": 1.0e-3,
            "tracker_observability_crlb_weight": 1.0e-4,
            "tracker_observability_crlb_target_nm": 100.0,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(_state()).results.components[
        "characterization.detection_curve"
    ]

    assert payload["contrast_5sigma"].shape == (2,)
    assert np.all(np.isfinite(payload["contrast_5sigma"]))


def test_characterization_curve_evaluates_full_wavelength_grid(
    tmp_path: Path,
) -> None:
    stage = CharacterizationDetectionCurve(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_anchors": 2,
            "separation_min_mas": 1.0,
            "separation_max_mas": 2.0,
            "n_restarts": 1,
            "max_iter": 80,
            "seed": 0,
            "backend": "scipy",
            "broadband_n_wavelengths": 2,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(_state()).results.components[
        "characterization.detection_curve"
    ]

    assert len(payload["broadband_wavelengths_m"]) == 2
    assert payload["spectro_on_axis_null_per_anchor_wavelength"].shape == (2, 3)
    assert payload["spectro_static_leak_fraction_per_anchor_wavelength"].shape == (
        2,
        3,
    )
    assert payload["detected_stellar_rate_by_wavelength_hz"].shape == (3,)
    assert "full detector wavelength grid" in payload["source_model"]


def test_characterization_curve_allows_single_anchor_equal_bounds() -> None:
    base_params = {
        "n_modes": 2,
        "n_bright_ports": 1,
        "n_dark_ports": 0,
        "n_spectro_ports": 1,
        "n_anchors": 1,
        "separation_min_mas": 5.0,
        "separation_max_mas": 5.0,
    }

    params = CharacterizationDetectionCurve.Params.model_validate(base_params)

    assert params.n_anchors == 1
    assert params.separation_min_mas == params.separation_max_mas
    with pytest.raises(ValidationError):
        CharacterizationDetectionCurve.Params.model_validate(
            base_params | {"n_anchors": 2},
        )


def test_characterization_wavelength_grid_uses_detector_bins() -> None:
    wavelengths_m = np.linspace(1.18e-6, 1.32e-6, 20)

    representatives = _characterization_wavelength_grid(
        wavelengths_m,
        5,
        center_wavelength_m=float(wavelengths_m[9]),
    )

    assert representatives.shape == (5,)
    assert set(representatives.tolist()).issubset(set(wavelengths_m.tolist()))
    assert float(wavelengths_m[9]) in set(representatives.tolist())
    np.testing.assert_allclose(
        _characterization_wavelength_grid(wavelengths_m, 20),
        wavelengths_m,
    )


def test_characterization_curve_reports_full_band_leak_margin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    optimizer_calls: list[dict[str, object]] = []

    def fake_optimize_characterization(**kwargs: object) -> SimpleNamespace:
        optimizer_calls.append(kwargs)
        wavelengths_m = np.asarray(kwargs["deployment_wavelengths_m"], dtype=np.float64)
        u_stack = np.repeat(
            np.eye(2, dtype=np.complex128)[:, :, np.newaxis],
            wavelengths_m.size,
            axis=2,
        )
        returned_params = np.full(4, float(len(optimizer_calls)), dtype=np.float64)
        return SimpleNamespace(
            params=returned_params,
            optimization_success=True,
            constraint_margin=1.0e-3,
            tracker_crlb_rms_nm=None,
            tracker_singular_values_per_nm_per_state=None,
            optimal_u_stack=u_stack,
            optimal_u_stack_wavelengths_m=wavelengths_m,
        )

    def fake_spectro_disk_leak_from_stack(**kwargs: object) -> tuple[float, np.ndarray]:
        wavelengths_m = np.asarray(kwargs["wavelengths_m"], dtype=np.float64)
        return 0.0, np.zeros(wavelengths_m.shape, dtype=np.float64)

    def fake_band_metrics(**kwargs: object) -> dict[str, object]:
        wavelengths_m = np.asarray(kwargs["wavelengths_m"], dtype=np.float64)
        return {
            "on_axis_null_depth": 0.0,
            "static_leak_fraction": 2.0e-3,
            "planet_signal_rate_hz": 10.0,
            "on_axis_null_per_wavelength": np.zeros_like(wavelengths_m),
            "static_leak_fraction_per_wavelength": np.full_like(
                wavelengths_m,
                2.0e-3,
            ),
            "planet_throughput_per_wavelength": np.ones_like(wavelengths_m),
            "planet_to_star_ratio_per_wavelength": np.ones_like(wavelengths_m),
        }

    floor_calls: list[object] = []

    def fake_realized_spectro_floor_detail_for_stack(
        **kwargs: object,
    ) -> dict[str, Any]:
        floor_calls.append(kwargs["u_stack"])
        return {
            "floor": 1.0e-6 * len(floor_calls),
            "model": "fake retuned floor",
            "var_mc": None,
            "cross_var": 0.0,
            "band_samples": None,
            "mc_result": None,
        }

    monkeypatch.setattr(
        detection_curve_module,
        "optimize_characterization",
        fake_optimize_characterization,
    )
    monkeypatch.setattr(
        detection_curve_module,
        "spectro_disk_leak_from_stack",
        fake_spectro_disk_leak_from_stack,
    )
    monkeypatch.setattr(
        detection_curve_module,
        "_band_evaluated_spectro_metrics",
        fake_band_metrics,
    )
    monkeypatch.setattr(
        detection_curve_module,
        "_realized_spectro_floor_detail_for_stack",
        fake_realized_spectro_floor_detail_for_stack,
    )
    stage = CharacterizationDetectionCurve(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0e-3,
            "n_anchors": 2,
            "separation_min_mas": 1.0,
            "separation_max_mas": 2.0,
            "n_restarts": 0,
            "max_iter": 1,
            "n_workers": 3,
            "seed": 0,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(_state()).results.components[
        "characterization.detection_curve"
    ]

    np.testing.assert_allclose(
        payload["optimization_constraint_margin_per_anchor"],
        [1.0e-3, 1.0e-3],
    )
    np.testing.assert_allclose(
        payload["full_band_constraint_margin_per_anchor"],
        [-1.0e-3, -1.0e-3],
    )
    assert np.all(payload["optimization_success_per_anchor"])
    assert payload["snr_per_anchor"].shape == (2,)
    np.testing.assert_allclose(
        payload["realized_spectro_floor_per_anchor"],
        [1.0e-6, 2.0e-6],
    )
    assert payload["realized_spectro_floor"] == pytest.approx(1.5e-6)
    assert payload["realized_spectro_floor_model"] == "fake retuned floor"
    assert len(floor_calls) == 2
    assert payload["n_workers"] == 3
    assert len(optimizer_calls) == 2
    first_call = optimizer_calls[0]
    assert first_call["n_workers"] == 3
    assert first_call["initial_params"] == ()
    second_initial_params = optimizer_calls[1]["initial_params"]
    assert len(second_initial_params) == 1
    np.testing.assert_allclose(
        np.asarray(second_initial_params[0], dtype=np.float64),
        np.ones(4, dtype=np.float64),
    )
    np.testing.assert_allclose(
        np.asarray(first_call["selection_wavelengths_m"], dtype=np.float64),
        np.asarray(payload["wavelengths_m"], dtype=np.float64),
    )
    assert len(first_call["selection_stellar_fields_per_wl"]) == len(
        payload["wavelengths_m"],
    )
    assert len(first_call["selection_planet_fields_per_wl"]) == len(
        payload["wavelengths_m"],
    )
    np.testing.assert_allclose(
        np.asarray(first_call["selection_stellar_weights_per_wl"], dtype=np.float64),
        np.asarray(payload["detected_stellar_rate_by_wavelength_hz"], dtype=np.float64),
    )


def test_static_spectro_leak_uses_disk_integral_for_resolved_star() -> None:
    """Resolved-disk leakage already includes static on-axis chip leakage."""

    assert _static_spectro_leak_fraction(
        on_axis_null=6.0e-5,
        disk_leak=5.0e-5,
        stellar_angular_diameter_mas=1.0,
    ) == pytest.approx(5.0e-5)


def test_static_spectro_leak_uses_on_axis_for_unresolved_star() -> None:
    assert _static_spectro_leak_fraction(
        on_axis_null=6.0e-5,
        disk_leak=0.0,
        stellar_angular_diameter_mas=0.0,
    ) == pytest.approx(6.0e-5)


def test_realized_spectro_floor_removes_detection_static_terms_and_shares_null_floor() -> None:
    sensitivity = {
        "ideal_chip_null_depth": 2.0e-5,
        "realized_null_depth": 7.0e-5,
        "disk_null_floor": 3.0e-5,
        "effective_null_with_disk": 1.0e-4,
    }

    assert _realized_spectro_floor(
        sensitivity=sensitivity,
        n_dark_ports=9,
        n_spectro_ports=1,
    ) == pytest.approx(5.0e-5 / 9.0)


def test_realized_spectro_floor_replays_retuned_unitary_mc() -> None:
    wavelengths_m = np.array([1.25e-6], dtype=np.float64)
    base = np.ones(2, dtype=np.float64)
    hadamard = np.array(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=np.complex128,
    ) / np.sqrt(2.0)
    identity = np.eye(2, dtype=np.complex128)
    sensitivity = {
        "ao_piston_opd_rms_per_sub_m": 20.0e-9,
        "scintillation_index_per_sub": 0.0,
        "n_realizations_per_azimuth": 128,
        "mc_seed": 3,
        "fiber_phase_noise_rms_rad": 0.0,
    }

    interferometric_floor, model, _ = _realized_spectro_floor_for_stack(
        sensitivity=sensitivity,
        u_stack=hadamard[:, :, np.newaxis],
        base_amplitudes=base,
        spectro_idx=np.array([1], dtype=np.intp),
        wavelengths_m=wavelengths_m,
        stellar_rate_weights=np.ones(1),
        n_dark_ports=1,
        n_spectro_ports=1,
    )
    identity_floor, _, _ = _realized_spectro_floor_for_stack(
        sensitivity=sensitivity,
        u_stack=identity[:, :, np.newaxis],
        base_amplitudes=base,
        spectro_idx=np.array([1], dtype=np.intp),
        wavelengths_m=wavelengths_m,
        stellar_rate_weights=np.ones(1),
        n_dark_ports=1,
        n_spectro_ports=1,
    )

    assert "retuned spectro unitary" in model
    assert interferometric_floor > 0.0
    assert identity_floor == pytest.approx(0.0)


def test_spectro_characterization_dac_metrics_match_quantized_chip(
    tmp_path: Path,
) -> None:
    """With DAC quantization on, the reported throughput must equal the
    throughput recomputed from the deployed quantized unitary at the
    design wavelength. Catches metric/u_stack mismatch."""

    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0e-3,
            "n_restarts": 2,
            "max_iter": 200,
            "seed": 2,
            "broadband_n_wavelengths": 1,
            "dac_bits": 6,
        },
        context=_context(tmp_path),
    )
    payload = stage.apply(_state()).results.components["characterization.spectro"]

    wavelengths_m = np.asarray(payload["wavelengths_m"], dtype=np.float64)
    design_index = int(np.argmin(np.abs(wavelengths_m - payload["band_lambda_m"])))
    u_design = payload["optimal_u_stack"][:, :, design_index]

    # planet field on-axis for a single-baseline 2-aperture array with
    # planet at separation_mas=10, PA=0 along east. East offset on the
    # second aperture only: phase = 2π * (x*alpha) / λ.
    positions = np.array([[0.0, 0.0], [10.0, 0.0]])
    planet_sep_rad = 10.0 / 206265e3
    wl = float(payload["band_lambda_m"])
    phase = 2.0 * np.pi * positions[:, 0] * planet_sep_rad / wl
    # base amplitudes from coupling*area = 1 (the test fixture)
    planet_input = np.exp(1j * phase)
    planet_total = float(np.sum(np.abs(planet_input) ** 2))
    planet_output = u_design @ planet_input
    spectro_idx = np.asarray(payload["spectro_indices"], dtype=np.intp)
    recomputed_throughput = (
        float(np.sum(np.abs(planet_output[spectro_idx]) ** 2)) / planet_total
    )
    assert recomputed_throughput == pytest.approx(
        payload["spectro_throughput"], rel=1.0e-9, abs=1.0e-12,
    )


def test_spectro_characterization_requires_band_bandwidth_for_single_bin(
    tmp_path: Path,
) -> None:
    """Single-wavelength grids cannot infer bin width from neighbours,
    so the stage must require an explicit ``band_bandwidth_um``."""

    wavelengths_um = (1.25,)
    state = replace(
        _state(),
        field=Field(
            amplitudes=np.ones((2, 1, 1), dtype=np.complex128),
            wavelength_grid_um=wavelengths_um,
        ),
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=(1.0,),
        ),
    )
    sensitivity = dict(state.results.components["sensitivity.detection_curve"])
    sensitivity["wavelengths_m"] = (1.25e-6,)
    components = dict(state.results.components)
    components["sensitivity.detection_curve"] = sensitivity
    state = replace(state, results=Results(components=components))

    stage_missing = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_restarts": 1,
            "max_iter": 50,
            "seed": 0,
            "broadband_n_wavelengths": 1,
        },
        context=_context(tmp_path),
    )
    with pytest.raises(ValueError, match="band_bandwidth_um"):
        stage_missing.apply(state)

    stage_with_bw = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0,
            "n_restarts": 1,
            "max_iter": 50,
            "seed": 0,
            "broadband_n_wavelengths": 1,
            "band_bandwidth_um": 0.16,
        },
        context=_context(tmp_path),
    )
    payload = stage_with_bw.apply(state).results.components[
        "characterization.spectro"
    ]
    assert payload["band_bandwidth_m"] == pytest.approx(0.16e-6)


def test_spectro_characterization_broadband_runs(tmp_path: Path) -> None:
    """Broadband mode (``broadband_n_wavelengths > 1``) must run and
    populate the per-wavelength disk-leak vector."""

    stage = SpectroCharacterization(
        params={
            "n_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 0,
            "n_spectro_ports": 1,
            "null_floor": 1.0e-3,
            "n_restarts": 1,
            "max_iter": 100,
            "seed": 3,
            "broadband_n_wavelengths": 3,
        },
        context=_context(tmp_path),
    )
    payload = stage.apply(_state()).results.components["characterization.spectro"]
    assert payload["spectro_disk_leak_per_wavelength"].shape == (3,)
    assert payload["spectro_on_axis_null_depth"] >= 0.0


def test_per_bin_metrics_share_headline_eps_convention(tmp_path: Path) -> None:
    """max_spectral_resolution must use the SAME NSC-reduced combined eps as
    the headline SNR. Pre-fix the spectrograph paths received the raw
    null_instability — a 100x larger systematic variance inside the same
    payload row (review 2026-06-10 Issue 3)."""

    def _payload(nsc: float) -> dict:
        state = _state()
        components = dict(state.results.components)
        sens = dict(components["sensitivity.detection_curve"])
        sens["null_instability"] = 0.5  # systematic-dominated regime
        components["sensitivity.detection_curve"] = sens
        det = dict(components["detector.mkid"])
        det["port_rates"] = np.array([1.0e7, 1.0e2])
        components["detector.mkid"] = det
        state = replace(
            state,
            results=replace(state.results, components=components),
        )
        # Bright planet so per-bin SNR is photon-capable and the max-R
        # solve binds on the systematic term.
        state = replace(
            state,
            scene=replace(state.scene, planet_contrast=1.0e-3),
        )
        stage = SpectroCharacterization(
            params={
                "n_modes": 2,
                "n_bright_ports": 1,
                "n_dark_ports": 0,
                "n_spectro_ports": 1,
                "null_floor": 1.0,
                "n_restarts": 1,
                "max_iter": 50,
                "seed": 0,
                "broadband_n_wavelengths": 1,
                "nsc_systematic_reduction": nsc,
                # Uncap so the SNR-limited solve binds on the systematic
                # term instead of saturating at the default cap.
                "resolving_power_cap": 1.0e9,
            },
            context=_context(tmp_path),
        )
        return stage.apply(state).results.components["characterization.spectro"]

    raw = _payload(1.0)
    reduced = _payload(100.0)
    # The headline SNR improves with NSC...
    assert reduced["snr"] > raw["snr"]
    # ...and the SNR-limited max resolving power must improve with it too
    # (same eps convention), instead of staying pinned at the raw value.
    assert reduced["max_spectral_resolution"] > raw["max_spectral_resolution"]


_HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)


def _spectro_stage(tmp_path: Path, **overrides: object) -> SpectroCharacterization:
    params: dict[str, object] = {
        "n_modes": 2,
        "n_bright_ports": 1,
        "n_dark_ports": 0,
        "n_spectro_ports": 1,
        "null_floor": 1.0,
        "n_restarts": 1,
        "max_iter": 50,
        "seed": 0,
        "broadband_n_wavelengths": 1,
    }
    params.update(overrides)
    return SpectroCharacterization(params=params, context=_context(tmp_path))


def _with_sensitivity(state: SimulationState, **updates: object) -> SimulationState:
    components = dict(state.results.components)
    sens = dict(components["sensitivity.detection_curve"])
    sens.update(updates)
    components["sensitivity.detection_curve"] = sens
    return replace(state, results=replace(state.results, components=components))


def test_retuned_spectro_floor_is_photon_weighted_band_leakage() -> None:
    """Hadamard pair with IID OPD sigma: the difference port leaks
    (1 - cos(k dOPD))/2 with dOPD ~ N(0, 2 sigma^2). The band leakage
    L = sum_k w_k (1 - cos(k_k dOPD))/2 is a function of one Gaussian, so
    its mean and RMS follow from Gauss-Hermite quadrature."""

    wavelengths_m = np.array([1.0e-6, 2.0e-6])
    rates = np.array([3.0, 1.0])
    sigma_opd_m = 60.0e-9
    floor, _, leak_rms = _realized_spectro_floor_for_stack(
        sensitivity={
            "ao_piston_opd_rms_per_sub_m": sigma_opd_m,
            "n_realizations_per_azimuth": 40_000,
            "mc_seed": 11,
        },
        u_stack=np.repeat(_HADAMARD[:, :, None], 2, axis=2),
        base_amplitudes=np.ones(2),
        spectro_idx=np.array([1], dtype=np.intp),
        wavelengths_m=wavelengths_m,
        stellar_rate_weights=rates,
        n_dark_ports=1,
        n_spectro_ports=1,
    )

    nodes, gh_weights = np.polynomial.hermite_e.hermegauss(60)
    gh_weights = gh_weights / gh_weights.sum()
    d_opd = np.sqrt(2.0) * sigma_opd_m * nodes
    k = 2.0 * np.pi / wavelengths_m
    band = (rates / rates.sum()) @ (0.5 * (1.0 - np.cos(k[:, None] * d_opd[None, :])))
    expected_mean = float(gh_weights @ band)
    expected_rms = float(np.sqrt(gh_weights @ (band - expected_mean) ** 2))
    unweighted_mean = float(np.mean(0.5 * (1.0 - np.exp(-(k * sigma_opd_m) ** 2))))

    assert floor == pytest.approx(expected_mean, rel=0.03)
    assert abs(floor - unweighted_mean) > 0.2 * expected_mean
    assert leak_rms == pytest.approx(expected_rms, rel=0.03)


def test_spectro_eps_is_retuned_port_cv_not_detection_null_instability(
    tmp_path: Path,
) -> None:
    state = _with_sensitivity(
        _state(),
        null_instability=0.5,
        ao_piston_opd_rms_per_sub_m=30.0e-9,
        n_realizations_per_azimuth=500,
        mc_seed=1,
    )
    payload = _spectro_stage(tmp_path).apply(state).results.components[
        "characterization.spectro"
    ]

    expected_cv = payload["spectro_leak_rms_fraction"] / payload["spectro_leak_fraction"]
    assert payload["spectro_leak_rms_fraction"] > 0.0
    assert payload["null_instability"] == pytest.approx(expected_cv)
    assert payload["eps_systematic"] == pytest.approx(expected_cv)
    assert payload["detection_null_instability"] == pytest.approx(0.5)


def test_band_metrics_planet_throughput_includes_piston_expectation() -> None:
    """Planet arms differ in phase by psi = 2 pi B theta / lambda; with IID
    phase sigma the difference port receives (1 - exp(-sigma^2) cos psi)/2."""

    wavelength_m = 1.25e-6
    baseline_m, separation_rad = 10.0, 30.0 / 206265e3
    sigma_opd_m = 80.0e-9
    sensitivity = {
        "ao_piston_opd_rms_per_sub_m": sigma_opd_m,
        "n_realizations_per_azimuth": 10,
    }
    covariance = _mc_piston_opd_covariance_m2(sensitivity, 2)
    metrics = _band_evaluated_spectro_metrics(
        u_stack=_HADAMARD[:, :, None],
        wavelengths_m=np.array([wavelength_m]),
        detected_stellar_rate_by_wavelength_hz=np.array([1.0e6]),
        positions_m=np.array([[0.0, 0.0], [baseline_m, 0.0]]),
        coupling_per_sub=np.ones(2),
        sub_areas_m2=np.ones(2),
        sub_diameters_m=np.ones(2),
        base_amplitudes=np.ones(2),
        spectro_idx=np.array([1], dtype=np.intp),
        separation_rad=separation_rad,
        position_angle_rad=math.pi / 2.0,
        planet_contrast=1.0,
        disk_leak_per_wavelength=np.zeros(1),
        stellar_angular_diameter_mas=0.0,
        piston_opd_covariance_m2=covariance,
    )

    psi = 2.0 * np.pi * baseline_m * separation_rad / wavelength_m
    sigma_rad = 2.0 * np.pi * sigma_opd_m / wavelength_m
    assert metrics["planet_throughput_per_wavelength"][0] == pytest.approx(
        0.5 * (1.0 - np.exp(-sigma_rad**2) * np.cos(psi))
    )
    assert _mc_piston_opd_covariance_m2(
        {**sensitivity, "n_realizations_per_azimuth": 0}, 2
    ) is None


def test_spectrograph_snr_uses_quasi_static_branch_without_fringe_tracking(
    tmp_path: Path,
) -> None:
    """Without fringe tracking a single AWG bin cannot beat the band SNR, and
    each bin's systematic is (eps * leakage counts)^2, not servo averaged."""

    state = _with_sensitivity(_state(), null_instability=0.2)
    payload = _spectro_stage(
        tmp_path, with_fringe_tracking=False, awg_resolving_power=100.0,
    ).apply(state).results.components["characterization.spectro"]
    awg = payload["awg"]
    t_s = 100.0
    signal = awg["planet_rate_hz_per_bin"] * t_s
    leak = awg["leakage_rate_hz_per_bin"] * t_s
    expected = signal / np.sqrt(signal + leak + (payload["eps_systematic"] * leak) ** 2)

    assert payload["servo_bw_hz"] == 0.0
    np.testing.assert_allclose(awg["snr_per_bin"], expected, rtol=1.0e-12)
    assert payload["awg_min_snr_per_bin"] < payload["snr"]


def test_max_spectral_resolution_applies_awg_throughput(tmp_path: Path) -> None:
    """At the returned R the per-bin SNR, with AWG throughput 0.5 on every
    optical rate and n_bins = 2 R dlambda / lambda, equals snr_min."""

    state = replace(_state(), scene=replace(_state().scene, planet_contrast=1.0e-4))
    payload = _spectro_stage(
        tmp_path,
        awg_throughput=0.5,
        resolving_power_cap=1.0e9,
        snr_min_per_bin=5.0,
    ).apply(state).results.components["characterization.spectro"]
    r_max = payload["max_spectral_resolution"]
    n_bins = 2.0 * r_max * payload["band_bandwidth_m"] / payload["band_lambda_m"]
    signal = payload["planet_signal_rate_hz"] * 0.5 * 100.0 / n_bins
    leak = payload["leakage_rate_hz"] * 0.5 * 100.0 / n_bins

    assert 1.0 < r_max < 1.0e9
    assert signal / math.sqrt(signal + leak) == pytest.approx(5.0, rel=1.0e-3)


def test_spectro_sky_charges_every_polarization_arm(tmp_path: Path) -> None:
    state = _state()
    components = dict(state.results.components)
    components["detector.mkid"] = {**components["detector.mkid"], "n_pol_arms": 2}
    state = replace(state, results=replace(state.results, components=components))
    payload = _spectro_stage(
        tmp_path, n_sky_background_hz=100.0, awg_throughput=0.5,
    ).apply(state).results.components["characterization.spectro"]

    assert payload["n_pol_arms"] == 2
    assert payload["sky_rate_hz_per_spectro_arm"] == pytest.approx(100.0)
    assert payload["Sky"] == pytest.approx(200.0 * 100.0)
    assert payload["awg_total_sky_rate_hz"] == pytest.approx(200.0 * 0.5)


def test_spectro_sky_is_routed_through_the_retuned_rows() -> None:
    """Two physical inputs split into four coherent copies (physical index
    [0, 1, 0, 1]). Spectro row 0 adds input 0's copies in phase in bin 0
    (share 1) and takes one copy in bin 1 (share 1/2). Per-input sky is
    [30, 70] Hz, recovered from the published dark sky [15, 17.5] Hz over a
    dark share [0.5, 0.25]. Per arm: 30 * 1 + 70 * 0.5 + 3 Hz additive = 68 Hz,
    where the published all-output mean is 50 + 3 Hz."""

    r = 1.0 / np.sqrt(2.0)
    bin0 = np.array(
        [[r, 0, r, 0], [r, 0, -r, 0], [0, r, 0, r], [0, r, 0, -r]],
        dtype=np.complex128,
    )
    u_stack = np.stack([bin0, np.eye(4, dtype=np.complex128)], axis=2)
    detection_routing = np.array(
        [[0.5, 0.75], [0.5, 0.25], [0.5, 0.5], [0.5, 0.5]]
    )
    state = replace(
        SimulationState.empty({"wavelength_grid_um": (1.2, 1.3)}),
        geometry=Geometry(
            components={
                "injection.mode_splitter": {
                    "n_input_modes": 2,
                    "n_output_modes": 4,
                    "copies": 2,
                    "physical_mode_indices": np.array([0, 1, 0, 1]),
                }
            }
        ),
        field=Field(
            amplitudes=np.ones((4, 2, 1), dtype=np.complex128),
            wavelength_grid_um=(1.2, 1.3),
        ),
        results=Results(
            components={
                "background.sky_surface_brightness": {
                    "sky_rate_hz_per_input_mode": 100.0,
                    "sky_rate_hz_per_bin": np.array([15.0, 17.5]),
                    "sky_routing_fraction_per_port": detection_routing,
                    "sky_routing_dark_port_indices": np.array([1]),
                    "sky_rate_hz_per_spectro_port": 50.0,
                    "background_rate_hz_per_spectro_port": 53.0,
                }
            }
        ),
    )

    n_arms, per_arm, per_port, source = _spectro_sky_rate_hz(
        state,
        {"n_pol_arms": 2},
        0.0,
        u_stack=u_stack,
        spectro_idx=np.array([0], dtype=np.intp),
    )

    assert per_arm == pytest.approx(68.0)
    assert per_port == pytest.approx(2 * 68.0)
    assert n_arms == 2
    assert "retuned" in source


def test_spectro_leak_rms_includes_setpoint_bias_cross_term() -> None:
    """Small-phase Bracewell null L = (D + beta)^2 / 4 with D ~ N(0, 2 s^2):
    Var L = s^4 / 2 + beta^2 s^2 / 2 exactly, and L_b = beta^2 / 4 is the
    setpoint leakage the stage reads."""

    wavelength_m = 1.25e-6
    sigma_rad, beta_rad = 0.02, 0.2
    sensitivity = {
        "ao_piston_opd_rms_per_sub_m": sigma_rad * wavelength_m / (2.0 * np.pi),
        "n_realizations_per_azimuth": 40_000,
        "mc_seed": 5,
        "null_setpoint_leakage": beta_rad**2 / 4.0,
        "setpoint_dither_leakage": 0.0,
    }
    kwargs = dict(
        u_stack=_HADAMARD[:, :, None],
        base_amplitudes=np.ones(2),
        spectro_idx=np.array([1], dtype=np.intp),
        wavelengths_m=np.array([wavelength_m]),
        stellar_rate_weights=np.ones(1),
        n_dark_ports=1,
        n_spectro_ports=1,
    )

    _, _, leak_rms = _realized_spectro_floor_for_stack(sensitivity=sensitivity, **kwargs)

    assert leak_rms**2 == pytest.approx(
        sigma_rad**4 / 2.0 + beta_rad**2 * sigma_rad**2 / 2.0, rel=0.04,
    )

    # In a real Bracewell row amplitude noise sits in the quadrature
    # orthogonal to the phase bias, so even 10% scintillation moves the cross
    # term only at second order (6e-5 here; same seed, shared phase draws).
    def cross(extra: dict) -> float:
        biased = _realized_spectro_floor_for_stack(
            sensitivity={**sensitivity, **extra}, **kwargs,
        )[2]
        unbiased = _realized_spectro_floor_for_stack(
            sensitivity={**sensitivity, **extra, "null_setpoint_leakage": 0.0},
            **kwargs,
        )[2]
        return biased**2 - unbiased**2

    assert cross({"scintillation_index_per_sub": 0.1}) == pytest.approx(
        cross({}), rel=1.0e-3,
    )


def test_find_sensitivity_component_prefers_newest() -> None:
    payload = {
        "coupling_per_sub": np.ones(2),
        "sub_areas_m2": np.ones(2),
        "sub_diameters_m": np.ones(2),
        "effective_null_with_disk": 1.0e-4,
        "wavelengths_m": (1.25e-6,),
    }
    state = replace(
        SimulationState.empty({}),
        results=Results(
            components={
                "sensitivity.detection_curve": payload,
                "sensitivity.detection_curve.late": {**payload, "effective_null_with_disk": 2.0e-4},
            }
        ),
    )

    name, _ = _find_sensitivity_component(state)

    assert name == "sensitivity.detection_curve.late"


def test_newest_mkid_without_resolving_power_raises_instead_of_older_fallback() -> None:
    """The newest MKID is the deployed detector; an older R-enabled one
    must not silently supply the characterization detector budget."""

    base = {"port_rates": (1.0,), "port_labels": ("dark_0",), "integration_time_s": 1.0}
    results = Results(
        components={
            "detector.mkid": {**base, "resolving_power_ref": 24.0, "lambda_ref_um": 1.25},
            "detector.mkid.broadband": dict(base),
        }
    )
    state = replace(SimulationState.empty({"wavelength_grid_um": (1.25,)}), results=results)

    with pytest.raises(ValueError, match="detector.mkid.broadband"):
        _find_mkid_detector_component(state)


def test_spectro_evaluates_retuned_chip_on_static_factor_field(tmp_path: Path) -> None:
    """Review 2026-11-07 F5: the band metrics see the fiber factors sensitivity applied."""

    phase = np.array([-0.3, 0.0, 0.4])
    factors = np.ones((1, 3, 2), dtype=np.complex128)
    factors[0, :, 1] = np.exp(1j * phase)
    state = _with_sensitivity(
        _state(), static_field_factors=factors, unitary_arm_weights=np.ones(1),
    )

    payload = _spectro_stage(tmp_path).apply(state).results.components[
        "characterization.spectro"
    ]

    u_stack = payload["optimal_u_stack"]
    field = factors[0].T  # (n_modes, n_wl), unit base amplitudes
    out = np.einsum("pmw,mw->pw", u_stack, field)
    expected = np.abs(out[1]) ** 2 / np.sum(np.abs(field) ** 2, axis=0)
    np.testing.assert_allclose(
        payload["spectro_on_axis_null_depth_per_wavelength"], expected, rtol=1e-9,
    )
    assert np.ptp(expected) > 1e-3


def test_uniform_fiber_transmission_rescales_no_characterization_power(
    tmp_path: Path,
) -> None:
    """A uniform |f| = c is already in the detected rate (c^2, once): fractions
    and rates must match the factor-free run in both characterization stages."""

    factors = np.full((1, 3, 2), 0.7, dtype=np.complex128)
    plain = _state()
    scaled = _with_sensitivity(plain, static_field_factors=factors)
    curve_params = {
        "n_modes": 2, "n_bright_ports": 1, "n_dark_ports": 0, "n_spectro_ports": 1,
        "null_floor": 1.0, "n_anchors": 2, "separation_min_mas": 5.0,
        "separation_max_mas": 10.0, "n_restarts": 1, "max_iter": 80, "seed": 0,
        "backend": "scipy", "broadband_n_wavelengths": 2,
    }

    def spectro(state: SimulationState) -> dict:
        return _spectro_stage(tmp_path).apply(state).results.components[
            "characterization.spectro"
        ]

    def curve(state: SimulationState) -> dict:
        stage = CharacterizationDetectionCurve(params=curve_params, context=_context(tmp_path))
        return stage.apply(state).results.components["characterization.detection_curve"]

    spectro_keys = (
        "spectro_band_on_axis_null_depth", "spectro_throughput",
        "planet_signal_rate_hz", "leakage_rate_hz",
    )
    curve_keys = ("spectro_on_axis_null_per_anchor_wavelength", "contrast_5sigma")
    for run, keys in ((spectro, spectro_keys), (curve, curve_keys)):
        reference, with_factor = run(plain), run(scaled)
        for key in keys:
            np.testing.assert_allclose(with_factor[key], reference[key], rtol=1e-9)


def test_spectro_combines_arm_leaks_instead_of_averaging_arm_fields(
    tmp_path: Path,
) -> None:
    """Arms [1, 0.8] and [0.8, 1] average to a balanced field a difference port
    nulls; each physical arm still leaks, and the arms' powers add."""

    factors = np.ones((2, 3, 2), dtype=np.complex128)
    factors[0, :, 1] = 0.8
    factors[1, :, 0] = 0.8
    state = _with_sensitivity(
        _state(), static_field_factors=factors, unitary_arm_weights=np.array([0.5, 0.5]),
    )

    payload = _spectro_stage(tmp_path).apply(state).results.components[
        "characterization.spectro"
    ]

    u_stack = payload["optimal_u_stack"]
    expected = np.zeros(3)
    for arm in factors:
        field = arm.T / np.sqrt(np.mean(np.abs(arm) ** 2, axis=1))  # power-normalized
        out = np.einsum("pmw,mw->pw", u_stack, field)
        expected += 0.5 * np.abs(out[1]) ** 2 / np.sum(np.abs(field) ** 2, axis=0)
    np.testing.assert_allclose(
        payload["spectro_on_axis_null_depth_per_wavelength"], expected, rtol=1e-9,
    )
    # No shared chip nulls both arms: (1 - 0.8)^2 / (2 (1 + 0.8^2)) = 0.0122 each.
    assert np.all(expected > 0.01)


def test_spectro_physical_mzi_null_is_chromatic_mesh_on_static_factor_field(
    tmp_path: Path,
) -> None:
    """physical_mzi composes with the static fiber factors: the reported null is
    |U_phys(l) diag(f(l)) a|^2 with U_phys rebuilt independently from the
    published params by the balanced-MZI primitive."""

    from nullsim.physics.clements import (
        ClementsDecomposition,
        reconstruct_clements,
        reconstruct_clements_physical_mzi,
    )

    slope = 0.5
    factors = np.ones((1, 3, 2), dtype=np.complex128)
    factors[0, :, 1] = np.exp(1j * np.array([-0.3, 0.0, 0.4]))
    state = _with_sensitivity(
        _state(), static_field_factors=factors, unitary_arm_weights=np.ones(1),
    )
    payload = _spectro_stage(
        tmp_path,
        backend="scipy",
        chip_chromaticity_model="physical_mzi",
        coupler_kappa_slope_rad_per_frac=slope,
    ).apply(state).results.components["characterization.spectro"]

    theta, phi, alpha = (np.asarray(v) for v in np.split(payload["optimal_chip_params"], [1, 2]))
    decomp = ClementsDecomposition(
        theta=theta, phi=phi, alpha=alpha, order=[(0, 1)], n_modes=2
    )
    wavelengths = np.asarray(payload["wavelengths_m"])
    wl_design = float(payload["band_lambda_m"])
    field = factors[0].T  # (n_modes, n_wl), unit base amplitudes

    def null(unitaries: list[np.ndarray]) -> np.ndarray:
        out = np.stack([u @ field[:, k] for k, u in enumerate(unitaries)], axis=1)
        return np.abs(out[1]) ** 2 / np.sum(np.abs(field) ** 2, axis=0)

    physical = null([
        reconstruct_clements_physical_mzi(
            decomp,
            phase_scale=wl_design / wl,
            kappa_rad=np.pi / 4 + slope * (wl / wl_design - 1.0),
        )
        for wl in wavelengths
    ])
    np.testing.assert_allclose(
        payload["spectro_on_axis_null_depth_per_wavelength"], physical, rtol=1e-9, atol=1e-15,
    )
    legacy = null([
        reconstruct_clements(replace(
            decomp, phi=phi * wl_design / wl, alpha=alpha * wl_design / wl,
        ))
        for wl in wavelengths
    ])
    assert np.max(np.abs(physical - legacy)) > 1e-4  # the model is in play


def test_band_metrics_applies_fiber_phase_noise_when_piston_mc_disabled() -> None:
    """With n_realizations_per_azimuth=0 (piston_opd_covariance_m2=None) and
    nonzero fiber_phase_noise_rms_rad, characterization matches detection (#30)."""

    wavelength_m = 1.25e-6
    baseline_m, separation_rad = 10.0, 30.0 / 206265e3
    sigma_f = 0.25
    metrics = _band_evaluated_spectro_metrics(
        u_stack=_HADAMARD[:, :, None],
        wavelengths_m=np.array([wavelength_m]),
        detected_stellar_rate_by_wavelength_hz=np.array([1.0e6]),
        positions_m=np.array([[0.0, 0.0], [baseline_m, 0.0]]),
        coupling_per_sub=np.ones(2),
        sub_areas_m2=np.ones(2),
        sub_diameters_m=np.ones(2),
        base_amplitudes=np.ones(2),
        spectro_idx=np.array([1], dtype=np.intp),
        separation_rad=separation_rad,
        position_angle_rad=math.pi / 2.0,
        planet_contrast=1.0,
        disk_leak_per_wavelength=np.zeros(1),
        stellar_angular_diameter_mas=0.0,
        piston_opd_covariance_m2=None,
        fiber_phase_noise_rms_rad=sigma_f,
    )
    psi = 2.0 * np.pi * baseline_m * separation_rad / wavelength_m
    assert metrics["planet_throughput_per_wavelength"][0] == pytest.approx(
        0.5 * (1.0 - np.exp(-sigma_f * sigma_f) * np.cos(psi))
    )


def test_retuned_servo_bw_tracks_spectro_port_fiber_eigenmode_coupling() -> None:
    """Retuning the spectro port from a fast fiber eigenmode to a slow one
    must change the retuned systematic bandwidth accordingly (#33)."""

    from nullsim.stages.characterization.spectro import (
        _realized_spectro_floor_detail_for_stack,
        _retuned_servo_bw_split,
    )

    # 3-mode unitary: row 1 couples to mode [1,-1,0]/sqrt(2) (fast 100 Hz),
    # row 2 couples to [1,1,-2]/sqrt(6) (slow 1 Hz).
    v_bright = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    v_fast = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    v_slow = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    u = np.vstack([v_bright, v_fast, v_slow]).astype(np.complex128)
    u_stack = u[:, :, np.newaxis]
    basis = np.column_stack([v_fast, v_slow])
    var_mode = (15.0e-9) ** 2
    fiber_cov = var_mode * (basis @ basis.T)
    state = replace(
        SimulationState.empty(),
        results=Results(
            components={
                "fringe_tracking.closed_loop": {
                    "arm_local_fiber_eigenmodes_per_arm": [
                        {
                            "variances_m2": np.array([var_mode, var_mode]),
                            "bandwidths_hz": np.array([100.0, 1.0]),
                            "basis": basis,
                        }
                    ]
                }
            }
        ),
    )
    sensitivity = {
        "n_realizations_per_azimuth": 64,
        "mc_seed": 7,
        "shared_piston_opd_covariance_m2": np.zeros((3, 3), dtype=np.float64),
        "arm_local_fiber_opd_covariance_m2": fiber_cov,
        "ao_piston_opd_rms_per_sub_m": 0.0,
        "scintillation_index_per_sub": 0.0,
        "effective_systematic_bandwidth_hz": 50.0,
        "effective_systematic_bandwidth_diagnostics": {
            "source": "leakage_variance_weighted_piston_scintillation_blend",
            "f_piston_hz": 500.0,
            "resolved_amp_servo_bandwidth_hz": 500.0,
            "fiber_leakage_variance": 1.0e-8,
            "f_fiber_hz": 50.0,
        },
    }
    params = SpectroCharacterization.Params(
        n_modes=3, n_bright_ports=1, n_dark_ports=1, n_spectro_ports=1,
    )
    wls = np.array([1.25e-6])
    rates = np.array([1.0e6])
    base = np.ones(3, dtype=np.float64)

    det_fast = _realized_spectro_floor_detail_for_stack(
        sensitivity=sensitivity,
        u_stack=u_stack,
        base_amplitudes=base,
        spectro_idx=np.array([1], dtype=np.intp),
        wavelengths_m=wls,
        stellar_rate_weights=rates,
        n_dark_ports=1,
        n_spectro_ports=1,
    )
    det_slow = _realized_spectro_floor_detail_for_stack(
        sensitivity=sensitivity,
        u_stack=u_stack,
        base_amplitudes=base,
        spectro_idx=np.array([2], dtype=np.intp),
        wavelengths_m=wls,
        stellar_rate_weights=rates,
        n_dark_ports=1,
        n_spectro_ports=1,
    )
    split_fast = _retuned_servo_bw_split(
        state=state,
        sensitivity=sensitivity,
        params=params,
        u_stack=u_stack,
        arms=None,
        base_amplitudes=base,
        spectro_idx=np.array([1], dtype=np.intp),
        wavelengths_m=wls,
        detected_stellar_rate_by_wavelength_hz=rates,
        realized_floor_details=[det_fast],
    )
    split_slow = _retuned_servo_bw_split(
        state=state,
        sensitivity=sensitivity,
        params=params,
        u_stack=u_stack,
        arms=None,
        base_amplitudes=base,
        spectro_idx=np.array([2], dtype=np.intp),
        wavelengths_m=wls,
        detected_stellar_rate_by_wavelength_hz=rates,
        realized_floor_details=[det_slow],
    )
    bw_fast = split_fast.effective_bandwidth_hz
    bw_slow = split_slow.effective_bandwidth_hz
    assert split_fast.fast_bandwidth_hz == pytest.approx(bw_fast, rel=1.0e-12)
    assert split_slow.fast_bandwidth_hz == pytest.approx(bw_slow, rel=1.0e-12)
    assert split_fast.static_variance_fraction == 0.0
    assert split_slow.static_variance_fraction == 0.0
    assert bw_fast == pytest.approx(200.0, rel=1.0e-6)
    assert bw_slow == pytest.approx(2.0, rel=1.0e-6)


def _dual_arm_disk_state(diameter_mas: float) -> SimulationState:
    """Two PBS arms with unequal chromatic fiber factors and a resolved star."""

    factors = np.ones((2, 3, 2), dtype=np.complex128)
    factors[0, :, 1] = 0.9 * np.exp(1j * np.array([-0.2, 0.0, 0.3]))
    factors[1, :, 0] = 0.8 * np.exp(1j * np.array([0.1, 0.0, -0.4]))
    state = _with_sensitivity(
        _state(), static_field_factors=factors, unitary_arm_weights=np.array([0.6, 0.4]),
    )
    return replace(
        state, scene=replace(state.scene, star_angular_diameter_mas=diameter_mas),
    )


def test_spectro_disk_leak_vs_diameter_reproduces_published_reductions(
    tmp_path: Path,
) -> None:
    """At the scene diameter the published array gives back the stage's band
    mean, optimizer-grid mean, and photon-weighted static leak; at zero it is
    the on-axis null, the limit of a vanishing disk."""

    scene_mas = 3.0
    payload = _spectro_stage(tmp_path, broadband_n_wavelengths=2).apply(
        _dual_arm_disk_state(scene_mas)
    ).results.components["characterization.spectro"]

    diameters = payload["disk_leak_diameters_mas"]
    leak = payload["spectro_disk_leak_per_wl_vs_diameter"]
    assert diameters[0] == 0.0 and np.all(np.diff(diameters) > 0.0)
    assert leak.shape == (diameters.size, 3)
    assert diameters.size == 26  # 0, the scene diameter, and 24 log-spaced
    row = leak[int(np.flatnonzero(diameters == scene_mas)[0])]
    indices = payload["spectro_disk_leak_wavelength_indices"]
    weights = payload["spectro_static_leak_wavelength_weights"]

    assert indices.size == 2
    assert np.mean(row) == pytest.approx(payload["spectro_band_disk_leak"], rel=1e-12)
    assert np.mean(row[indices]) == pytest.approx(payload["spectro_disk_leak"], rel=1e-12)
    assert float(weights @ row) == pytest.approx(
        payload["spectro_static_leak_fraction"], rel=1e-12,
    )
    np.testing.assert_allclose(
        leak[0], payload["spectro_on_axis_null_depth_per_wavelength"], rtol=1e-12,
    )
    # 0.1 mas is ~1e-3 rad of fringe phase on the 10 m baseline: the disk
    # leak there is the on-axis null to well under a percent.
    np.testing.assert_allclose(leak[1], leak[0], rtol=1e-2)


def test_spectro_disk_leak_vs_diameter_refines_quadrature_for_large_disks(
    tmp_path: Path,
) -> None:
    """Off the scene diameter the disk quadrature is refined until it
    converges, so on a 90 m baseline a 50 mas disk matches a finely sampled
    integral where the stage's own 16 angles would miss it; the scene keeps
    the stage's 21 x 16 grid so it reproduces the published number."""

    from nullsim.physics.characterization import spectro_disk_leak

    positions = np.array([[0.0, 0.0], [90.0, 0.0]])
    base = _state()
    state = replace(
        base,
        scene=replace(base.scene, star_angular_diameter_mas=1.0),
        geometry=replace(base.geometry, aperture_positions_pupil_m=positions),
    )
    payload = _spectro_stage(tmp_path).apply(state).results.components[
        "characterization.spectro"
    ]
    diameters = payload["disk_leak_diameters_mas"]
    scene = int(np.flatnonzero(diameters == 1.0)[0])
    assert payload["disk_leak_vs_diameter_n_radial"][scene] == 21
    assert payload["disk_leak_vs_diameter_n_pa"][scene] == 16
    assert payload["disk_leak_vs_diameter_n_pa"][-1] > 16

    u_stack = payload["optimal_u_stack"]

    def integral(index: int, wavelength_m: float, n_radial: int, n_pa: int) -> float:
        return spectro_disk_leak(
            unitary=u_stack[:, :, index],
            positions_m=positions,
            base_amplitudes=np.ones(2),
            spectro_port_indices=[1],
            wavelength_m=wavelength_m,
            sub_diameters_m=np.ones(2),
            stellar_radius_mas=25.0,
            n_radial=n_radial,
            n_pa=n_pa,
        )

    wavelengths = (1.20e-6, 1.25e-6, 1.30e-6)
    fine = np.array([integral(i, w, 161, 512) for i, w in enumerate(wavelengths)])
    coarse = np.array([integral(i, w, 21, 16) for i, w in enumerate(wavelengths)])
    published = payload["spectro_disk_leak_per_wl_vs_diameter"][-1]
    np.testing.assert_allclose(published, fine, rtol=0.05)
    assert np.max(np.abs(coarse / fine - 1.0)) > 0.05


def test_characterization_curve_disk_leak_vs_diameter_matches_each_anchor(
    tmp_path: Path,
) -> None:
    stage = CharacterizationDetectionCurve(
        params={
            "n_modes": 2, "n_bright_ports": 1, "n_dark_ports": 0, "n_spectro_ports": 1,
            "null_floor": 1.0, "n_anchors": 2, "separation_min_mas": 5.0,
            "separation_max_mas": 10.0, "n_restarts": 1, "max_iter": 80, "seed": 0,
            "backend": "scipy", "broadband_n_wavelengths": 2,
            "disk_leak_vs_diameter_n": 5,
        },
        context=_context(tmp_path),
    )
    payload = stage.apply(_dual_arm_disk_state(3.0)).results.components[
        "characterization.detection_curve"
    ]

    diameters = payload["disk_leak_diameters_mas"]
    leak = payload["anchor_disk_leak_per_wl_vs_diameter"]
    assert diameters.size == 7
    assert leak.shape == (2, 7, 3)
    scene = leak[:, int(np.flatnonzero(diameters == 3.0)[0])]
    rates = payload["detected_stellar_rate_by_wavelength_hz"]
    np.testing.assert_allclose(
        scene, payload["spectro_static_leak_fraction_per_anchor_wavelength"], rtol=1e-12,
    )
    np.testing.assert_allclose(
        scene @ (rates / rates.sum()),
        payload["spectro_static_leak_fraction_per_anchor"],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        scene @ (rates / rates.sum()), payload["spectro_disk_leak_per_anchor"], rtol=1e-12,
    )


def _two_arm_fiber_sensitivity(deployment: str, **extra: object) -> dict[str, object]:
    """Identical arms, fiber OPD noise only."""

    return {
        "n_realizations_per_azimuth": 4000,
        "mc_seed": 3,
        "shared_piston_opd_covariance_m2": np.zeros((2, 2)),
        "arm_local_fiber_opd_covariance_m2": (30.0e-9) ** 2 * np.eye(2),
        "chip_deployment_mode": deployment,
        **extra,
    }


def _arm_details(sensitivity: dict[str, object]) -> list[dict[str, Any]]:
    from nullsim.stages.characterization.spectro import (
        _realized_spectro_floor_detail_for_stack,
    )

    return [
        _realized_spectro_floor_detail_for_stack(
            sensitivity=sensitivity,
            u_stack=_HADAMARD[:, :, None],
            base_amplitudes=np.ones(2),
            spectro_idx=np.array([1], dtype=np.intp),
            wavelengths_m=np.array([1.25e-6]),
            stellar_rate_weights=np.ones(1),
            n_dark_ports=1,
            n_spectro_ports=1,
            arm_index=arm,
            n_arms=2,
        )
        for arm in range(2)
    ]


def test_shared_chip_arms_see_one_fiber_draw_and_per_arm_chips_two() -> None:
    """Codex #9: a shared chip carries both polarizations through one fiber
    set, so its arms leak together and their sum keeps the full variance;
    per_pol_arm chips have their own fibers and average it down by half."""

    from nullsim.stages.characterization.spectro import _combine_arm_realized_floors

    halves = np.array([0.5, 0.5])
    shared = _arm_details(_two_arm_fiber_sensitivity("shared"))
    per_arm = _arm_details(_two_arm_fiber_sensitivity("per_pol_arm"))

    np.testing.assert_array_equal(shared[0]["band_samples"], shared[1]["band_samples"])
    single_var = shared[0]["var_mc"]
    shared_rms = _combine_arm_realized_floors(shared, halves)[2]
    per_arm_rms = _combine_arm_realized_floors(per_arm, halves)[2]
    assert shared_rms**2 == pytest.approx(single_var, rel=1e-12)
    assert per_arm_rms**2 == pytest.approx(0.5 * single_var, rel=0.1)

    # Current payloads publish the resolved streams; those win.
    published_common = _arm_details(_two_arm_fiber_sensitivity(
        "per_pol_arm", arm_local_fibers_common=True, mc_arm_local_seeds=(9, 9),
    ))
    np.testing.assert_array_equal(
        published_common[0]["band_samples"], published_common[1]["band_samples"],
    )


def test_mc_uses_sensitivity_resolved_seed() -> None:
    """A Python-API run with mc_seed=None publishes the seed it drew; the
    characterization MC must replay that seed, not draw fresh entropy."""

    resolved = _arm_details(
        _two_arm_fiber_sensitivity("per_pol_arm", mc_seed=None, mc_seed_resolved=3)
    )
    explicit = _arm_details(_two_arm_fiber_sensitivity("per_pol_arm"))
    for got, want in zip(resolved, explicit, strict=True):
        np.testing.assert_array_equal(got["band_samples"], want["band_samples"])


def test_manual_amplitude_static_fraction_is_share_of_total_fluctuation() -> None:
    """Codex #31. The spectro row couples equally to a common piston mode p
    (half its OPD variance static) and an independent fast fiber mode q, so
    in the small-phase limit the leak is proportional to (a + b)^2 with
    a = a_s + a_f, b fast, all Gaussian, Var(a) = Var(b) = 1, Var(a_s) = 1/2.
    The static share of Var((a + b)^2) = 8 is 2 Var(a_s)^2 / 8 = 1/16; the
    piston-only share (a^2 alone) would be 1/4."""

    from nullsim.stages.characterization.spectro import (
        _realized_spectro_floor_detail_for_stack,
        _retuned_servo_bw_split,
    )

    v_bright = np.ones(3) / math.sqrt(3.0)
    p = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    q = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    r = (p + q) / math.sqrt(2.0)
    third = np.cross(v_bright, r)
    u_stack = np.vstack([v_bright, r, third]).astype(np.complex128)[:, :, None]
    sigma_m = 5.0e-9
    common = sigma_m**2 * np.outer(p, p)
    sensitivity = {
        "n_realizations_per_azimuth": 40_000,
        "mc_seed": 5,
        "shared_piston_opd_covariance_m2": common,
        "common_piston_opd_covariance_m2": common,
        "arm_local_fiber_opd_covariance_m2": sigma_m**2 * np.outer(q, q),
        "effective_systematic_bandwidth_hz": 0.0,
    }
    state = replace(
        SimulationState.empty(),
        results=Results(
            components={
                "fringe_tracking.closed_loop": {
                    "effective_common_fast_bandwidth_hz": 100.0,
                    "effective_common_opd_static_variance_fraction": 0.5,
                }
            }
        ),
    )
    params = SpectroCharacterization.Params(
        n_modes=3, n_bright_ports=1, n_dark_ports=1, n_spectro_ports=1,
    )
    common_kwargs: dict[str, Any] = {
        "base_amplitudes": np.ones(3),
        "spectro_idx": np.array([1], dtype=np.intp),
        "wavelengths_m": np.array([1.25e-6]),
    }
    detail = _realized_spectro_floor_detail_for_stack(
        sensitivity=sensitivity,
        u_stack=u_stack,
        stellar_rate_weights=np.ones(1),
        n_dark_ports=1,
        n_spectro_ports=1,
        **common_kwargs,
    )
    split = _retuned_servo_bw_split(
        state=state,
        sensitivity=sensitivity,
        params=params,
        u_stack=u_stack,
        arms=None,
        detected_stellar_rate_by_wavelength_hz=np.ones(1),
        realized_floor_details=[detail],
        **common_kwargs,
    )

    assert split.fast_bandwidth_hz == pytest.approx(100.0)
    assert split.effective_bandwidth_hz == 0.0
    assert split.static_variance_fraction == pytest.approx(1.0 / 16.0, rel=0.05)


def _null_verdict(payload: dict, margin: float, valid_key: str, tol_key: str) -> bool:
    return bool(payload[valid_key]) and (
        not payload["enforce_null_constraint"] or margin >= -payload[tol_key]
    )


@pytest.mark.parametrize("backend", ["scipy", "torch"])
@pytest.mark.parametrize(
    ("scene_mas", "overrides"),
    [
        (3.0, {"broadband_n_wavelengths": 2}),
        (3.0, {"wl_design_um": 1.23}),  # one optimizer wavelength off the grid
        (0.0, {"broadband_n_wavelengths": 2}),  # point source, several wavelengths
        (3.0, {"broadband_n_wavelengths": 2, "null_floor": 1.0}),  # null met
        (3.0, {"broadband_n_wavelengths": 2, "disk_n_rings": 0}),  # on-axis rows only
        (3.0, {"broadband_n_wavelengths": 2, "disk_weighting": "equalized"}),
    ],
)
def test_spectro_optimizer_disk_response_reproduces_null_verdict(
    tmp_path: Path, backend: str, scene_mas: float, overrides: dict,
) -> None:
    """Codex #1, #7, #8, #10: at the scene diameter the null-constraint array
    gives back the optimizer's margin whatever rows it constrained (physical
    disk, on-axis only, or the equalized proxy), the physical optimizer-bin
    array reduces by the published rule to the stage's design static leak,
    and, with spectro_candidate_valid, the margin gives the stage's own
    success verdict."""

    if backend == "torch":
        pytest.importorskip("torch")
    payload = _spectro_stage(
        tmp_path, backend=backend, **{"null_floor": 1.0e-3, **overrides},
    ).apply(_dual_arm_disk_state(scene_mas)).results.components[
        "characterization.spectro"
    ]

    diameters = payload["disk_leak_diameters_mas"]
    scene = int(np.flatnonzero(diameters == scene_mas)[0])
    physical = payload["spectro_optimizer_disk_leak_vs_diameter"]
    constraint = payload["spectro_null_constraint_leak_vs_diameter"]
    weights = payload["spectro_optimizer_null_weights"]
    wavelengths = payload["spectro_optimizer_wavelengths_m"]
    assert physical.shape == constraint.shape == (diameters.size, wavelengths.size)
    assert payload["spectro_optimizer_disk_leak_n_pa"].shape == diameters.shape
    if "wl_design_um" in overrides:
        np.testing.assert_allclose(wavelengths, [1.23e-6])
    if overrides.get("disk_n_rings") == 0:
        # The optimizer constrained the on-axis row: no diameter dependence.
        np.testing.assert_allclose(constraint, np.broadcast_to(constraint[0], constraint.shape))
        assert np.any(physical[-1] != physical[0])

    margin = payload["null_floor"] - float(weights @ constraint[scene])
    assert margin == pytest.approx(
        payload["optimization_constraint_margin"], abs=1e-9 * payload["null_floor"],
    )
    position = payload["spectro_optimizer_design_position"]
    design = payload["spectro_design_static_leak_vs_diameter"]
    np.testing.assert_array_equal(
        design,
        np.where(diameters > 0.0, physical.mean(axis=1), physical[:, position]),
    )
    assert design[scene] == pytest.approx(
        payload["spectro_design_static_leak_fraction"], rel=1e-12,
    )
    assert design[0] == pytest.approx(payload["spectro_on_axis_null_depth"], rel=1e-12)
    if scene_mas > 0.0:
        assert design[scene] == pytest.approx(payload["spectro_disk_leak"], rel=1e-12)
    assert payload["spectro_candidate_valid"] is not None
    assert _null_verdict(
        payload, margin, "spectro_candidate_valid", "spectro_null_feasibility_tolerance",
    ) == payload["optimization_success"]


def test_characterization_curve_reproduces_each_anchor_null_verdict(
    tmp_path: Path,
) -> None:
    stage = CharacterizationDetectionCurve(
        params={
            "n_modes": 2, "n_bright_ports": 1, "n_dark_ports": 0, "n_spectro_ports": 1,
            "null_floor": 1.0e-3, "n_anchors": 2, "separation_min_mas": 5.0,
            "separation_max_mas": 10.0, "n_restarts": 1, "max_iter": 80, "seed": 0,
            "backend": "scipy", "broadband_n_wavelengths": 2,
            "disk_leak_vs_diameter_n": 3,
        },
        context=_context(tmp_path),
    )
    payload = stage.apply(_dual_arm_disk_state(3.0)).results.components[
        "characterization.detection_curve"
    ]

    diameters = payload["disk_leak_diameters_mas"]
    leak = payload["anchor_null_constraint_leak_vs_diameter"]
    physical = payload["anchor_optimizer_disk_leak_vs_diameter"]
    position = payload["optimizer_design_position"]
    np.testing.assert_array_equal(
        payload["anchor_design_static_leak_vs_diameter"],
        np.where(diameters > 0.0, physical.mean(axis=2), physical[:, :, position]),
    )
    assert leak.shape == (2, diameters.size, payload["optimizer_wavelengths_m"].size)
    scene = int(np.flatnonzero(diameters == 3.0)[0])
    margins = payload["null_floor"] - leak[:, scene] @ payload["optimizer_null_weights"]
    np.testing.assert_allclose(
        margins,
        payload["optimization_constraint_margin_per_anchor"],
        atol=1e-9 * payload["null_floor"],
    )
    valid = payload["spectro_candidate_valid_per_anchor"]
    assert valid is not None
    verdict = valid & (margins >= -payload["null_feasibility_tolerance"])
    np.testing.assert_array_equal(verdict, payload["optimization_success_per_anchor"])


def test_manual_amplitude_static_fraction_ignores_detection_chip_fraction() -> None:
    """Codex #10: with a positive sensitivity bandwidth (so the old gate
    returned the detection chip's 0.3 unchanged) the retuned port still gets
    its own static share, 1/16 for the fixture of the test above, and the
    fast leg keeps sensitivity's 100 Hz."""

    from nullsim.stages.characterization.spectro import (
        _realized_spectro_floor_detail_for_stack,
        _retuned_servo_bw_split,
    )

    v_bright = np.ones(3) / math.sqrt(3.0)
    p = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    q = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    r = (p + q) / math.sqrt(2.0)
    u_stack = np.vstack([v_bright, r, np.cross(v_bright, r)]).astype(np.complex128)[
        :, :, None
    ]
    sigma_m = 5.0e-9
    common = sigma_m**2 * np.outer(p, p)
    sensitivity = {
        "n_realizations_per_azimuth": 40_000,
        "mc_seed": 5,
        "shared_piston_opd_covariance_m2": common,
        "common_piston_opd_covariance_m2": common,
        "arm_local_fiber_opd_covariance_m2": sigma_m**2 * np.outer(q, q),
        "effective_systematic_bandwidth_hz": 50.0,
        "systematic_fast_bandwidth_hz": 100.0,
        "systematic_static_variance_fraction": 0.3,
        "effective_systematic_bandwidth_diagnostics": {
            "source": "manual", "piston_opd_static_variance_fraction": 0.5,
        },
    }
    params = SpectroCharacterization.Params(
        n_modes=3, n_bright_ports=1, n_dark_ports=1, n_spectro_ports=1,
    )
    kwargs: dict[str, Any] = {
        "base_amplitudes": np.ones(3),
        "spectro_idx": np.array([1], dtype=np.intp),
        "wavelengths_m": np.array([1.25e-6]),
    }
    detail = _realized_spectro_floor_detail_for_stack(
        sensitivity=sensitivity, u_stack=u_stack, stellar_rate_weights=np.ones(1),
        n_dark_ports=1, n_spectro_ports=1, **kwargs,
    )
    split = _retuned_servo_bw_split(
        state=SimulationState.empty(),
        sensitivity=sensitivity,
        params=params,
        u_stack=u_stack,
        arms=None,
        detected_stellar_rate_by_wavelength_hz=np.ones(1),
        realized_floor_details=[detail],
        **kwargs,
    )

    assert split.static_variance_fraction == pytest.approx(1.0 / 16.0, rel=0.05)
    assert split.fast_bandwidth_hz == pytest.approx(100.0)
    assert split.effective_bandwidth_hz == 0.0


def test_single_arm_joint_fiber_draw_takes_no_arm_local_stream() -> None:
    """Codex #24: sensitivity decides the arm-local stream after a joint draw
    has replaced the local covariance, so a single arm drawn jointly uses
    none; with fiber phase noise the stream choice changes the samples."""

    from nullsim.physics.realized_null import (
        draw_correlated_opd_realizations,
        realized_null_depth_mc,
    )

    shared = (20.0e-9) ** 2 * np.eye(2)
    local = (30.0e-9) ** 2 * np.eye(2)
    total = shared + local + (5.0e-9) ** 2 * np.ones((2, 2))
    sensitivity = {
        "n_realizations_per_azimuth": 300,
        "mc_seed": 3,
        "shared_piston_opd_covariance_m2": shared,
        "arm_local_fiber_opd_covariance_m2": local,
        "total_piston_opd_covariance_m2_joint": total,
        "fiber_phase_noise_rms_rad": 0.05,
    }
    detail = _arm_details_single(sensitivity)
    draws = draw_correlated_opd_realizations(
        total, n_azimuths=1, n_per_az=300, seed=3 + 7_919_003,
    )
    expected = realized_null_depth_mc(
        return_dark_fields=True,
        u_stack=_HADAMARD[:, :, None],
        stellar_field=np.ones(2, dtype=np.complex128),
        dark_indices=np.array([1], dtype=np.intp),
        ao_piston_opd_rms_per_sub_m=0.0,
        ao_piston_opd_covariance_m2=None,
        arm_local_piston_draws_m=draws,
        arm_local_seed=None,
        wavelengths_m=np.array([1.25e-6]),
        n_realizations_per_azimuth=300,
        seed=3,
        fiber_phase_noise_rms_rad=0.05,
    )
    np.testing.assert_array_equal(
        detail["band_samples"][0], expected.samples_by_wavelength[0],
    )


def _arm_details_single(sensitivity: dict[str, object]) -> dict[str, Any]:
    from nullsim.stages.characterization.spectro import (
        _realized_spectro_floor_detail_for_stack,
    )

    return _realized_spectro_floor_detail_for_stack(
        sensitivity=sensitivity,
        u_stack=_HADAMARD[:, :, None],
        base_amplitudes=np.ones(2),
        spectro_idx=np.array([1], dtype=np.intp),
        wavelengths_m=np.array([1.25e-6]),
        stellar_rate_weights=np.ones(1),
        n_dark_ports=1,
        n_spectro_ports=1,
    )


def test_disk_leak_grid_without_knots_says_so(tmp_path: Path) -> None:
    """Codex #12: with the knots off only 0 and the scene diameter remain,
    and the payload says so rather than inviting interpolation."""

    payload = _spectro_stage(tmp_path, disk_leak_vs_diameter_n=0).apply(
        _dual_arm_disk_state(3.0)
    ).results.components["characterization.spectro"]

    np.testing.assert_array_equal(payload["disk_leak_diameters_mas"], [0.0, 3.0])
    assert payload["disk_leak_vs_diameter_n_knots"] == 0


def _manual_split(sensitivity: dict[str, Any], ft: dict[str, Any] | None = None) -> Any:
    """The retuned split for the three-mode fixture of the 1/16 tests."""

    from nullsim.stages.characterization.spectro import (
        _realized_spectro_floor_detail_for_stack,
        _retuned_servo_bw_split,
    )

    v_bright = np.ones(3) / math.sqrt(3.0)
    p = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    q = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    r = (p + q) / math.sqrt(2.0)
    u_stack = np.vstack([v_bright, r, np.cross(v_bright, r)]).astype(np.complex128)[
        :, :, None
    ]
    kwargs: dict[str, Any] = {
        "base_amplitudes": np.ones(3),
        "spectro_idx": np.array([1], dtype=np.intp),
        "wavelengths_m": np.array([1.25e-6]),
    }
    detail = _realized_spectro_floor_detail_for_stack(
        sensitivity=sensitivity, u_stack=u_stack, stellar_rate_weights=np.ones(1),
        n_dark_ports=1, n_spectro_ports=1, **kwargs,
    )
    state = SimulationState.empty()
    if ft is not None:
        state = replace(state, results=Results(components={"fringe_tracking.closed_loop": ft}))
    return _retuned_servo_bw_split(
        state=state,
        sensitivity=sensitivity,
        params=SpectroCharacterization.Params(
            n_modes=3, n_bright_ports=1, n_dark_ports=1, n_spectro_ports=1,
        ),
        u_stack=u_stack,
        arms=None,
        detected_stellar_rate_by_wavelength_hz=np.ones(1),
        realized_floor_details=[detail],
        **kwargs,
    )


def _piston_fiber_sensitivity(**extra: Any) -> dict[str, Any]:
    sigma_m = 5.0e-9
    p = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    q = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    common = sigma_m**2 * np.outer(p, p)
    return {
        "n_realizations_per_azimuth": 40_000,
        "mc_seed": 5,
        "shared_piston_opd_covariance_m2": common,
        "common_piston_opd_covariance_m2": common,
        "arm_local_fiber_opd_covariance_m2": sigma_m**2 * np.outer(q, q),
        "effective_systematic_bandwidth_hz": 0.0,
        **extra,
    }


def test_explicit_bandwidth_override_keeps_zero_static_share() -> None:
    """Codex #11: a positive sensitivity override is all fast, even with a
    tracker static share that the manual calculation would turn into 1/16."""

    split = _manual_split(
        _piston_fiber_sensitivity(
            effective_systematic_bandwidth_hz=50.0,
            systematic_fast_bandwidth_hz=50.0,
            systematic_static_variance_fraction=0.0,
            effective_systematic_bandwidth_diagnostics={
                "source": "params.effective_systematic_bandwidth_hz_override",
            },
        ),
        ft={
            "effective_common_fast_bandwidth_hz": 100.0,
            "effective_common_opd_static_variance_fraction": 0.5,
        },
    )

    assert (split.effective_bandwidth_hz, split.fast_bandwidth_hz) == (50.0, 50.0)
    assert split.static_variance_fraction == 0.0


def test_older_tracker_leakage_share_is_squared_opd_share() -> None:
    """Codex #11: a payload with only effective_common_static_variance_fraction
    (s_opd^2 = 0.25) describes the same tracker as s_opd = 0.5, so the
    retuned share is still 1/16, not the 1/64 of reading 0.25 as an OPD share."""

    split = _manual_split(
        _piston_fiber_sensitivity(),
        ft={
            "effective_common_fast_bandwidth_hz": 100.0,
            "effective_common_static_variance_fraction": 0.25,
        },
    )

    assert split.static_variance_fraction == pytest.approx(1.0 / 16.0, rel=0.05)


def test_scalar_piston_rms_static_share_uses_iid_model() -> None:
    """Codex #11: an MC driven by a scalar per-subaperture piston RMS (no
    covariance) with half its OPD variance static. The nulled row's leak is
    quadratic in the piston, so the static share of its variance is
    0.5^2 = 1/4, not the detection chip's 0.3."""

    split = _manual_split(
        {
            "n_realizations_per_azimuth": 40_000,
            "mc_seed": 5,
            "ao_piston_opd_rms_per_sub_m": 5.0e-9,
            "effective_systematic_bandwidth_hz": 50.0,
            "systematic_fast_bandwidth_hz": 100.0,
            "systematic_static_variance_fraction": 0.3,
        },
        ft={
            "effective_common_fast_bandwidth_hz": 100.0,
            "effective_common_opd_static_variance_fraction": 0.5,
        },
    )

    assert split.static_variance_fraction == pytest.approx(0.25, rel=0.05)
    assert split.fast_bandwidth_hz == pytest.approx(100.0)


def test_awg_window_disperses_only_its_span_and_its_share_of_the_band() -> None:
    from nullsim.stages.characterization.spectro import _awg_spectrograph_payload

    params = SpectroCharacterization.Params(
        n_modes=3, n_bright_ports=1, n_dark_ports=1, n_spectro_ports=1,
        awg_resolving_power=120_000.0, awg_throughput=0.5,
        awg_window_um=(0.7590, 0.7716),
    )
    _, payload = _awg_spectrograph_payload(
        params=params,
        planet_signal_rate_hz=10.0,
        leakage_rate_hz=1.0e3,
        wl_design_m=0.7625e-6,
        band_bandwidth_m=0.035e-6,
        integration_time_s=3600.0,
        null_instability=0.0,
        servo_bw_hz=100.0,
        sky_rate_hz_per_spectro_port=0.0,
        snr_limited_max_r=1.0e5,
    )
    edges = payload["awg"]["bin_edges_m"]
    assert edges[0] == pytest.approx(0.7590e-6) and edges[-1] == pytest.approx(0.7716e-6)
    share = 0.0126 / 0.035
    assert payload["awg_total_leakage_rate_hz"] == pytest.approx(1.0e3 * 0.5 * share)
    assert payload["awg_n_bins"] == math.ceil(2 * 120_000.0 * 0.0126 / 0.7653)
    with pytest.raises(ValidationError, match="free_spectral_range"):
        SpectroCharacterization.Params(
            n_modes=3, n_bright_ports=1, n_dark_ports=1, n_spectro_ports=1,
            awg_window_um=(0.759, 0.77), awg_free_spectral_range_fraction=0.5,
        )


def test_incoherent_port_leak_keeps_the_interference_of_duplicated_inputs() -> None:
    # Two physical inputs, each split into two chip inputs. A row
    # antisymmetric in one pair cancels that pair's shared halo draw; a
    # symmetric one doubles it. The analytic line must match the MC, which
    # shares each draw across a group's copies.
    from nullsim.physics.realized_null import realized_null_depth_mc
    from nullsim.stages.characterization.spectro import _incoherent_port_leak

    rows = np.array(
        [[1, 1, 1, 1], [1, -1, 0, 0], [0, 0, 1, -1], [1, 1, -1, -1]], dtype=np.complex128
    ) / np.array([[2.0], [math.sqrt(2.0)], [math.sqrt(2.0)], [2.0]])
    u = np.repeat(rows[:, :, np.newaxis], 2, axis=2)
    base = np.array([0.6, 0.5, 0.8, 0.7])
    groups = np.array([0, 0, 1, 1])
    variance = np.array([1.0e-4, 2.0e-4])
    ports = np.array([1, 3])
    analytic = _incoherent_port_leak(
        [u], base, groups, ports, variance, reference_power=float(np.sum(base**2))
    )
    mc = realized_null_depth_mc(
        u_stack=u,
        stellar_field=np.zeros(4, dtype=np.complex128),
        dark_indices=ports,
        ao_piston_opd_rms_per_sub_m=0.0,
        wavelengths_m=np.array([1.0e-6, 1.1e-6]),
        n_realizations_per_azimuth=40000,
        seed=7,
        mode_group_indices=groups,
        field_additive_rms=np.sqrt(variance)[:, np.newaxis] * base[np.newaxis, :],
        reference_power=float(np.sum(base**2)),
    )
    np.testing.assert_allclose(analytic, np.mean(mc.samples_by_wavelength, axis=1), rtol=0.03)
    # The per-input sum the analytic line used to take is off here.
    per_input = np.sum(np.abs(rows[ports]) ** 2 @ base**2) / np.sum(base**2) * variance
    assert not np.allclose(analytic, per_input, rtol=0.1)


def test_awg_window_is_checked_against_the_detector_grid_and_refused_for_mkid() -> None:
    # The NAYRA O2 grid: 20 bins on 0.745-0.780 um, design bin 0.765125 um.
    # A blue-edge window lies on the grid though outside a band centered on
    # the design bin; a red one past 0.780 um does not.
    from nullsim.stages.characterization.spectro import (
        SpectroCharacterization,
        _awg_spectrograph_payload,
    )

    grid_m = (0.745875 + 0.00175 * np.arange(20)) * 1e-6

    def payload(window: tuple[float, float]):
        params = SpectroCharacterization.Params(
            n_modes=4, n_bright_ports=2, n_dark_ports=1, awg_window_um=window
        )
        return _awg_spectrograph_payload(
            params=params, planet_signal_rate_hz=1.0, leakage_rate_hz=10.0,
            wl_design_m=0.765125e-6, band_bandwidth_m=0.035e-6, integration_time_s=1.0,
            null_instability=0.0, servo_bw_hz=0.0, sky_rate_hz_per_spectro_port=0.0,
            snr_limited_max_r=1.0, wavelengths_m=grid_m,
        )[1]

    assert "flat-density" in payload((0.7455, 0.7470))["awg_rate_model"]
    with pytest.raises(ValueError, match="outside the detector band"):
        payload((0.7790, 0.7815))
    with pytest.raises(ValidationError, match="AWG spectrograph only"):
        SpectroCharacterization.Params(
            n_modes=4, n_bright_ports=2, n_dark_ports=1, spectrograph="mkid",
            awg_window_um=(0.759, 0.7716),
        )


def test_awg_window_spanning_the_grid_or_a_single_bin_is_accepted() -> None:
    from nullsim.stages.characterization.spectro import _awg_spectrograph_payload

    def payload(window, wavelengths_m, wl_design_m, band_bandwidth_m):
        params = SpectroCharacterization.Params(
            n_modes=4, n_bright_ports=2, n_dark_ports=1, awg_window_um=window, awg_throughput=0.5,
        )
        return _awg_spectrograph_payload(
            params=params, planet_signal_rate_hz=1.0, leakage_rate_hz=10.0,
            wl_design_m=wl_design_m, band_bandwidth_m=band_bandwidth_m, integration_time_s=1.0,
            null_instability=0.0, servo_bw_hz=0.0, sky_rate_hz_per_spectro_port=0.0,
            snr_limited_max_r=1.0, wavelengths_m=wavelengths_m,
        )[1]

    # 20 bins on 1.19-1.32 um: window / summed bin widths is 1 + 4e-15 here.
    grid_m = (1.19 + 0.0065 * (0.5 + np.arange(20))) * 1e-6
    full = payload((1.19, 1.32), grid_m, 1.25e-6, 0.13e-6)
    assert full["awg_total_leakage_rate_hz"] == pytest.approx(10.0 * 0.5, rel=1e-12)
    # One detector bin at 1.25 um, design wavelength elsewhere: the window is
    # checked against the detector bin, not a band centered on the design.
    single = payload((1.21, 1.29), np.array([1.25e-6]), 1.30e-6, 0.10e-6)
    assert single["awg_total_leakage_rate_hz"] == pytest.approx(10.0 * 0.5 * 0.8, rel=1e-9)


def test_offset_tracker_with_no_information_left_raises() -> None:
    # One tracker band, pointed where the star does not couple at all.
    from nullsim.stages.characterization.spectro import _tracker_and_chromatic_terms

    obs = {
        "stage_type": "diagnostics.fringe_observability",
        "n_differential_piston_modes": 1,
        "pooled_band_information_share": (1.0,),
        "pooled_band_is_current": (True,),
    }
    state = replace(SimulationState.empty(), results=Results(components={"tracker": obs}))
    with pytest.raises(ValueError, match="no information"):
        _tracker_and_chromatic_terms(
            state, {}, SimpleNamespace(chromatic_piston=False),
            pointing=SimpleNamespace(star_power_ratio=np.zeros(2)),
            star_centered_rate_by_wavelength_hz=np.ones(2), coupled_stellar_rate_hz=0.0,
            positions_m=np.zeros((2, 2)), sub_diameters_m=np.ones(2),
            wavelengths_m=np.array([1.2e-6, 1.3e-6]), wl_design_m=1.25e-6, iris_fraction=1.0,
        )


def test_offset_tracker_floors_each_causal_wiener_solution_before_differencing(monkeypatch) -> None:
    # Review finding 40: base 1 nm, re-solved 2 nm, floor 3 nm. Both solutions
    # floor to 3 nm, so the offset adds nothing; scaling the raw difference by
    # the base floor scale (9) would have given 6 nm.
    import nullsim.stages.sensitivity.detection_curve as sensitivity_module
    from nullsim.stages.characterization.spectro import _tracker_and_chromatic_terms

    def fake_wiener(*, covariance_m2, **_):
        rms_m = 1.0e-9 if covariance_m2[0, 0] == 1.0 else 2.0e-9
        return np.eye(2) * rms_m**2, {"fringe_observability_causal_wiener_bandwidth_hz": 10.0}

    monkeypatch.setattr(sensitivity_module, "_causal_wiener_covariance_m2", fake_wiener)
    obs = {
        "stage_type": "diagnostics.fringe_observability",
        "n_differential_piston_modes": 2,
        "pooled_band_information_share": (1.0,),
        "pooled_band_is_current": (True,),
        "piston_crlb_covariance_m2": np.eye(2),
    }
    sensitivity = {
        "ao_piston_residual": {
            "fringe_observability_predictive_model": "causal_wiener",
            "fringe_observability_floor_nm": 3.0,
            "fringe_observability_covariance_floor_scale": 9.0,
            "ao_piston_scale": 1.0,
        }
    }
    state = replace(SimulationState.empty(), results=Results(components={"tracker": obs}))
    delta, _, diag = _tracker_and_chromatic_terms(
        state, sensitivity, SimpleNamespace(chromatic_piston=False),
        pointing=SimpleNamespace(star_power_ratio=np.full(2, 0.5)),
        star_centered_rate_by_wavelength_hz=np.ones(2), coupled_stellar_rate_hz=1.0,
        positions_m=np.zeros((2, 2)), sub_diameters_m=np.ones(2),
        wavelengths_m=np.array([1.2e-6, 1.3e-6]), wl_design_m=1.25e-6, iris_fraction=1.0,
    )
    assert diag["tracker_information_scale"] == pytest.approx(2.0)
    np.testing.assert_allclose(delta, 0.0, atol=1e-30)


def test_offset_terms_declare_their_wavefront_read_and_a_valid_seed(tmp_path: Path) -> None:
    from nullsim.pipeline import RunContext
    from nullsim.pipeline.stage import consumed_state_keys
    from nullsim.stages.characterization.spectro import SpectroCharacterization

    context = RunContext(
        rng=np.random.default_rng(0), config_hash="x", sweep_coord_tuple=(),
        instance_id="characterization", run_dir=tmp_path,
    )
    base = {"n_modes": 4, "n_bright_ports": 2, "n_dark_ports": 1}
    assert "wavefront" not in consumed_state_keys(SpectroCharacterization(base, context))
    for extra in ({"pointing": "planet"}, {"chromatic_piston": True}):
        stage = SpectroCharacterization({**base, **extra}, context)
        assert "wavefront" in consumed_state_keys(stage)
    with pytest.raises(ValidationError):
        SpectroCharacterization.Params(**base, static_speckle_seed=-1)


def _with_integration_time(state: SimulationState, integration_time_s: float) -> SimulationState:
    components = dict(state.results.components)
    components["detector.mkid"] = {
        **components["detector.mkid"], "integration_time_s": integration_time_s,
    }
    return replace(state, results=replace(state.results, components=components))


def _awg_charged_pair(
    tmp_path: Path, state: SimulationState, **overrides: object
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The spectro payload with the AWG (throughput 0.5) off and on the
    broadband path."""

    return tuple(  # type: ignore[return-value]
        _spectro_stage(
            tmp_path, awg_throughput=0.5, broadband_through_awg=on, **overrides,
        ).apply(state).results.components["characterization.spectro"]
        for on in (False, True)
    )


@pytest.fixture(scope="module")
def _planet_pointing_upstream(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[SimulationState, dict[str, Any], Path]:
    """examples/test/hdc_ccf_smoke.toml up to its characterization stage, with
    30 nm of static WFE on the AO and a fringe observability audit, so a
    planet-pointed retune carries a static speckle drift term. Returns the
    state, the config's characterization params, and a run directory."""

    import tomllib

    from nullsim.config import load_config
    from nullsim.config.hashes import canonical_toml_dumps
    from nullsim.pipeline import run

    tmp = tmp_path_factory.mktemp("pointing")
    smoke = Path(__file__).resolve().parents[3] / "examples" / "test" / "hdc_ccf_smoke.toml"
    base = tomllib.loads(smoke.read_text())
    stages = base["pipeline"]["stages"]
    cut = [stage["id"] for stage in stages].index("characterization")
    cfg = {key: base[key] for key in ("run", "grid", "scene", "observation")}
    cfg["cache"] = {"enabled": False}
    cfg["output"] = {"dir": str(tmp / "{timestamp}"), "plots": [], "tables": []}
    cfg["pipeline"] = {
        "stages": [
            {**stage, "static_wfe_nm_rms": 30.0} if stage["id"] == "ao" else stage
            for stage in stages[:cut]
        ]
        + [{"id": "fringe_observability", "type": "diagnostics.fringe_observability"}]
    }
    path = tmp / "upstream.toml"
    path.write_text(canonical_toml_dumps(cfg))
    char = {k: v for k, v in stages[cut].items() if k not in ("id", "type")}
    return run(load_config(str(path))).state, char, tmp


def _planet_pointing_spectro(
    upstream: tuple[SimulationState, dict[str, Any], Path], **overrides: object
) -> dict[str, Any]:
    state, char, tmp = upstream
    params = {
        **char,
        "pointing": "planet",
        "static_speckle_drift_fraction": 0.1,
        "resolving_power_cap": 1.0e9,
        **overrides,
    }
    return SpectroCharacterization(params, _context(tmp)).apply(state).results.components[
        "characterization.spectro"
    ]


def test_broadband_through_awg_charges_every_optical_term_but_dark(
    _planet_pointing_upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    """AWG accounting, planet pointing: signal, leak, and sky counts carry
    the AWG throughput, the systematic, drift, and static speckle drift
    variances its square; dark counts, the published rates, the retuned chip,
    the AWG spectrum, and the (interior) max R do not move. Off, the counts
    are the pre-spectrograph rates times the integration time."""

    off, on = (
        _planet_pointing_spectro(
            _planet_pointing_upstream,
            awg_throughput=0.5,
            broadband_through_awg=flag,
            n_sky_background_hz=50.0,
            n_dark_count_hz=3.0,
            residual_speckle_stability_factor=1.0e-3,
            leakage_drift_fraction=1.0e-4,
        )
        for flag in (False, True)
    )

    for key in ("planet_signal_rate_hz", "leakage_rate_hz", "sky_rate_hz_per_spectro_port",
                "eps_systematic", "servo_bw_hz", "max_spectral_resolution",
                "awg_total_planet_rate_hz", "awg_total_leakage_rate_hz", "D"):
        assert on[key] == off[key], key
    assert 1.0 < off["max_spectral_resolution"] < 1.0e9
    np.testing.assert_array_equal(on["optimal_chip_params"], off["optimal_chip_params"])
    for key in ("S", "B", "Sky"):
        assert on[key] == pytest.approx(0.5 * off[key], rel=1e-12), key
    for key in ("systematic_var", "leakage_drift_var", "static_speckle_drift_var"):
        assert off[key] > 0.0, key
        assert on[key] == pytest.approx(0.25 * off[key], rel=1e-12), key
    noise = sum(on[k] for k in ("S", "B", "D", "Sky", "systematic_var", "leakage_drift_var",
                                "static_speckle_drift_var"))
    assert on["snr"] == pytest.approx(on["S"] / math.sqrt(noise), rel=1e-12)
    # The drift-limited ceiling S / sqrt(drift variance) is a ratio of
    # optical terms: the throughput cancels.
    assert on["S"] / math.sqrt(on["leakage_drift_var"]) == pytest.approx(
        off["S"] / math.sqrt(off["leakage_drift_var"]), rel=1e-12
    )
    assert (off["broadband_through_awg"], off["broadband_optical_throughput"]) == (False, 1.0)
    assert (on["broadband_through_awg"], on["broadband_optical_throughput"]) == (True, 0.5)
    t = off["integration_time_s"]
    assert on["integration_time_s"] == t
    assert off["S"] == pytest.approx(off["planet_signal_rate_hz"] * t, rel=1e-12)


def test_closed_awg_port_reports_zero_broadband_snr(
    _planet_pointing_upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    """Throughput 0 with planet pointing and static speckle drift: every
    count and variance is zero, and the SNR is 0, not a division by zero."""

    payload = _planet_pointing_spectro(
        _planet_pointing_upstream, awg_throughput=0.0, broadband_through_awg=True,
    )

    assert payload["static_speckle_drift_var"] == 0.0
    assert payload["snr"] == 0.0


def test_partial_band_awg_rejects_broadband_through_awg() -> None:
    base = {"n_modes": 2, "n_bright_ports": 1, "n_dark_ports": 0, "broadband_through_awg": True}
    for partial in ({"awg_free_spectral_range_fraction": 0.5}, {"awg_window_um": (1.2, 1.25)}):
        with pytest.raises(ValidationError, match="disperses part of the band"):
            SpectroCharacterization.Params(**base, **partial)


def test_broadband_through_awg_scales_photon_limited_mkid_snr_by_sqrt_throughput(
    tmp_path: Path,
) -> None:
    """With only photon noise every SNR, broadband and per MKID bin, falls by
    sqrt(0.5); the SNR-limited resolving power falls with it."""

    state = _state()
    components = dict(state.results.components)
    components["detector.mkid"] = {
        **components["detector.mkid"], "resolving_power_ref": 30.0, "lambda_ref_um": 1.0,
    }
    state = replace(
        state,
        scene=replace(state.scene, planet_contrast=1.0e-4),
        results=Results(components=components),
    )
    off, on = _awg_charged_pair(tmp_path, state, spectrograph="mkid")

    assert on["snr"] == pytest.approx(math.sqrt(0.5) * off["snr"], rel=1e-12)
    assert on["mkid_snr_per_bin"] == pytest.approx(
        math.sqrt(0.5) * off["mkid_snr_per_bin"], rel=1e-12
    )
    assert on["max_spectral_resolution_snr_limited"] < off["max_spectral_resolution_snr_limited"]


def _curve_stage(tmp_path: Path, **overrides: object) -> CharacterizationDetectionCurve:
    params: dict[str, object] = {
        "n_modes": 2,
        "n_bright_ports": 1,
        "n_dark_ports": 0,
        "n_spectro_ports": 1,
        "null_floor": 1.0,
        "n_anchors": 2,
        "separation_min_mas": 1.0,
        "separation_max_mas": 2.0,
        "n_restarts": 1,
        "max_iter": 80,
        "seed": 0,
        "backend": "scipy",
    }
    params.update(overrides)
    return CharacterizationDetectionCurve(params=params, context=_context(tmp_path))


def test_curve_broadband_through_awg_charges_snr_and_contrast(tmp_path: Path) -> None:
    """Photon limited, each anchor's SNR falls by sqrt(0.5), and its 5 sigma
    contrast c solves S^2 = 25 (S + B) with S and B behind the AWG."""

    off, on = (
        _curve_stage(tmp_path, awg_throughput=0.5, broadband_through_awg=flag)
        .apply(_state()).results.components["characterization.detection_curve"]
        for flag in (False, True)
    )

    for key in ("spectro_throughput_per_anchor", "leakage_rate_hz_per_anchor"):
        np.testing.assert_array_equal(on[key], off[key])
    np.testing.assert_allclose(on["snr_per_anchor"], math.sqrt(0.5) * off["snr_per_anchor"], rtol=1e-12)
    t = on["integration_time_s"]
    signal = 0.5 * on["detected_stellar_rate_hz"] * on["contrast_5sigma"] * on["spectro_throughput_per_anchor"] * t
    leak = 0.5 * on["leakage_rate_hz_per_anchor"] * t
    np.testing.assert_allclose(signal**2 / (signal + leak), 25.0, rtol=1e-9)
    assert np.all(on["contrast_5sigma"] > off["contrast_5sigma"])
    assert (on["broadband_through_awg"], on["broadband_optical_throughput"]) == (True, 0.5)


def test_survey_writer_reproduces_stage_snr_behind_the_awg(tmp_path: Path) -> None:
    """outputs/paper.py reprices a planet from the published payloads at 4 h.
    At the cell's own conditions (its planet rate, 4 h) it must return the
    stage's SNR, AWG throughput included: from the spectro scalars with sky,
    dark, a systematic, and drift, and from the curve at an anchor. Leak
    photon noise leads the budget, so a throughput left out shows (a
    systematic-limited SNR would hide it)."""

    from nullsim.outputs.paper import _characterization_rates_for_planet

    state = _with_integration_time(_state(), 14_400.0)
    state = replace(state, scene=replace(state.scene, planet_contrast=1.0e-4))
    budget = {
        "awg_throughput": 0.7, "broadband_through_awg": True, "n_sky_background_hz": 50.0,
        "residual_speckle_stability_factor": 1.0e-3, "leakage_drift_fraction": 1.0e-5,
    }
    spectro = _spectro_stage(
        tmp_path, spectrograph="awg", n_dark_count_hz=3.0, resolving_power_cap=1.0e9, **budget,
    ).apply(state).results.components["characterization.spectro"]
    design = int(np.argmin(np.abs(np.asarray(spectro["wavelengths_m"]) - spectro["band_lambda_m"])))
    # The survey prices the planet with the design-bin throughput; pick the
    # contrast that gives the stage's band planet rate.
    contrast = spectro["planet_signal_rate_hz"] / (
        spectro["detected_stellar_rate_hz"] * spectro["spectro_throughput"]
        * spectro["spectro_planet_to_star_ratio_per_wavelength"][design]
    )
    common = {"record": None, "planet_separation_mas": 10.0,
              "fallback_planet_rate_hz": 0.0, "fallback_leakage_rate_hz": 0.0}
    planet, leak, snr, max_r = _characterization_rates_for_planet(
        char=spectro, planet_contrast=contrast, **common,
    )
    assert (planet, leak) == pytest.approx(
        (spectro["planet_signal_rate_hz"], spectro["leakage_rate_hz"]), rel=1e-12
    )
    assert snr == pytest.approx(spectro["snr"], rel=1e-9)
    assert 1.0 < spectro["max_spectral_resolution"] < 1.0e9
    assert max_r == pytest.approx(spectro["max_spectral_resolution"], rel=1e-6)

    assert spectro["B"] > max(spectro[k] for k in ("S", "D", "Sky", "systematic_var"))
    curve = _curve_stage(tmp_path, **budget).apply(state).results.components["characterization.detection_curve"]
    def curve_only(payload: dict[str, Any]) -> tuple[float, float]:
        _, _, snr, max_r = _characterization_rates_for_planet(
            char=None, char_curve=payload, planet_contrast=state.scene.planet_contrast,
            **{**common, "planet_separation_mas": float(curve["separations_mas"][0])},
        )
        return snr, max_r

    snr, max_r = curve_only(curve)
    assert snr == pytest.approx(curve["snr_per_anchor"][0], rel=1e-9)
    # Without a spectro payload the per-bin R takes the curve's throughput:
    # the same as a curve whose star and sky arrive already attenuated.
    attenuated = {
        key: value for key, value in curve.items() if key != "broadband_optical_throughput"
    }
    attenuated["detected_stellar_rate_hz"] = 0.7 * curve["detected_stellar_rate_hz"]
    for key in ("sky_rate_hz_per_spectro_port", "sky_rate_hz_per_spectro_port_per_anchor"):
        attenuated[key] = 0.7 * np.asarray(curve[key])
    assert 1.0 < max_r < 1.0e4
    assert curve_only(attenuated) == pytest.approx((snr, max_r), rel=1e-9)


def _smoke_upstream(
    tmp: Path, **chip_opt_overrides: object
) -> tuple[SimulationState, dict[str, Any]]:
    """examples/test/hdc_ccf_smoke.toml up to its characterization stage, with
    a 20 mas star and the torch chip optimizer tuning its tracker term on the
    star's disk (two grouped channels unless overridden). Returns the state
    and the config's characterization params."""

    pytest.importorskip("torch")
    import tomllib

    from nullsim.config import load_config
    from nullsim.config.hashes import canonical_toml_dumps
    from nullsim.pipeline import run

    smoke = Path(__file__).resolve().parents[3] / "examples" / "test" / "hdc_ccf_smoke.toml"
    base = tomllib.loads(smoke.read_text())
    base["scene"]["star"]["angular_diameter_mas"] = 20.0
    stages = base["pipeline"]["stages"]
    cut = [stage["id"] for stage in stages].index("characterization")
    chip_opt = {
        "id": "chip_opt", "type": "chip_optimization.torch", "n_modes": 4,
        "n_bright_ports": 2, "n_dark_ports": 1, "n_spectro_ports": 1,
        "wl_design_um": 1.25, "max_iter": 40, "n_restarts": 1, "seed": 0,
        "single_lambda_bootstrap": False, "target_null_depth": 1.0,
        "tracker_observability_weight": 1.0e-3,
        "tracker_observability_crlb_weight": 1.0e-4,
        "tracker_observability_n_spectral_channels": 2,
        "tracker_observability_grouped_channels": True,
        "observability_source": "disk",
    } | chip_opt_overrides
    cfg = {key: base[key] for key in ("run", "grid", "scene", "observation")}
    cfg["cache"] = {"enabled": False}
    cfg["output"] = {"dir": str(tmp / "{timestamp}"), "plots": [], "tables": []}
    cfg["pipeline"] = {
        "stages": [chip_opt if s["id"] == "chip_opt" else s for s in stages[:cut]]
    }
    path = tmp / "upstream.toml"
    path.write_text(canonical_toml_dumps(cfg))
    char = {k: v for k, v in stages[cut].items() if k not in ("id", "type")}
    char |= {"max_iter": 60, "n_restarts": 1, "backend": "torch"}
    return run(load_config(str(path))).state, char


@pytest.fixture(scope="module")
def _resolved_star_upstream(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[SimulationState, dict[str, Any], Path]:
    tmp = tmp_path_factory.mktemp("resolved")
    return (*_smoke_upstream(tmp), tmp)


_DETECTION_TRACKER = {
    "observability_source": "disk",
    "tracker_observability_n_spectral_channels": 2,
    "tracker_observability_grouped_channels": True,
    "tracker_observability_weight": 1.0e-2,
    "tracker_observability_crlb_weight": 1.0e-3,
}


def _tracker_values(state: SimulationState, params: Any, u_stack: np.ndarray) -> np.ndarray:
    """The characterization tracker term's per-state singular values for a chip."""

    from nullsim.physics.characterization_torch import tracker_singular_values_per_state
    from nullsim.stages.characterization.spectro import _tracker_source
    from nullsim.stages.chip_optimization import _tracker_piston_basis_from_state

    wavelengths_m = np.asarray(state.field.wavelength_grid_um) * 1.0e-6
    source = _tracker_source(state, params, wavelengths_m=wavelengths_m, stage="test")
    idx = [int(np.argmin(np.abs(wavelengths_m - w))) for w in source.wavelengths_m]
    return tracker_singular_values_per_state(
        np.asarray(u_stack)[:, :, idx],
        source,
        piston_basis=_tracker_piston_basis_from_state(state, 4).chip_basis,
        bright_indices=np.arange(params.n_bright_ports),
    )


def test_characterization_tracker_term_is_the_detection_optimizers(
    _resolved_star_upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    """Same chip, same star: the characterization tracker term on the disk in
    grouped channels has the detection optimizer's singular values, and the
    retune publishes that term for its own chip."""

    state, char, tmp = _resolved_star_upstream
    opt = next(v for k, v in state.results.components.items() if k.startswith("chip_optimization"))
    params = SpectroCharacterization.Params(**char, **_DETECTION_TRACKER)
    detection_chip = np.asarray(opt["optimal_u_stack"])
    np.testing.assert_allclose(
        _tracker_values(state, params, detection_chip),
        opt["tracker_observability_singular_values_per_nm_per_state_final"],
        rtol=1e-10,
    )
    # The 20 mas disk matters: the point source in the same channels differs.
    point = _tracker_values(state, params.model_copy(update={"observability_source": "on_axis"}), detection_chip)
    assert not np.allclose(point, opt["tracker_observability_singular_values_per_nm_per_state_final"], rtol=1e-2)

    payload = SpectroCharacterization(
        {**char, **_DETECTION_TRACKER}, _context(tmp)
    ).apply(state).results.components["characterization.spectro"]
    per_state = payload["tracker_observability_singular_values_per_nm_per_state"]
    np.testing.assert_allclose(
        per_state, _tracker_values(state, params, payload["optimal_u_stack"]), rtol=1e-12
    )
    np.testing.assert_array_equal(payload["tracker_observability_singular_values_per_nm"], per_state[0])
    assert payload["tracker_observability_crlb_rms_nm"] == pytest.approx(
        float(np.sqrt(np.mean(1.0 / per_state[0] ** 2))), rel=1e-12
    )
    assert payload["observability_source"] == "disk"
    assert payload["tracker_observability_field_source"] == "chip_optimization_star_input_fields"
    assert payload["tracker_validity_depends_on_diameter"] is False  # no hard bound


def test_characterization_disk_tracker_term_on_an_unresolved_star_is_the_point_term(
    _resolved_star_upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    state, char, _ = _resolved_star_upstream
    tiny = replace(state, scene=replace(state.scene, star_angular_diameter_mas=1.0e-6))
    opt = next(v for k, v in state.results.components.items() if k.startswith("chip_optimization"))
    params = SpectroCharacterization.Params(**char, **_DETECTION_TRACKER)
    chip = np.asarray(opt["optimal_u_stack"])
    np.testing.assert_allclose(
        _tracker_values(tiny, params, chip),
        _tracker_values(tiny, params.model_copy(update={"observability_source": "on_axis"}), chip),
        rtol=1e-9,
    )


def test_characterization_curve_accepts_the_detection_tracker_term(
    _resolved_star_upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    state, char, tmp = _resolved_star_upstream
    curve = {
        k: v for k, v in char.items()
        if k in CharacterizationDetectionCurve.Params.model_fields
    }
    payload = CharacterizationDetectionCurve(
        {**curve, **_DETECTION_TRACKER, "n_anchors": 2, "separation_min_mas": 30.0,
         "separation_max_mas": 60.0, "seed": 0,
         "tracker_observability_crlb_constraint_nm": 1.0e6},
        _context(tmp),
    ).apply(state).results.components["characterization.detection_curve"]
    assert payload["observability_source"] == "disk"
    assert payload["tracker_validity_depends_on_diameter"] is True
    assert np.all(payload["tracker_min_singular_per_nm_per_anchor"] > 0.0)
    assert np.all(np.isfinite(payload["tracker_crlb_rms_nm_per_anchor"]))


def test_detection_tracker_term_needs_the_torch_chip_optimizers_star_fields(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    stage = _spectro_stage(tmp_path, backend="torch", **_DETECTION_TRACKER)
    with pytest.raises(ValueError, match="optimization_star_input_fields"):
        stage.apply(_state())


def test_detection_tracker_term_refusals_follow_one_activation_rule() -> None:
    base = dict(n_modes=2, n_bright_ports=1, n_dark_ports=0, observability_source="disk")
    # An inactive term (no weight, no bound) refuses nothing.
    SpectroCharacterization.Params(**base, pointing="planet", backend="scipy")
    active = base | {"tracker_observability_weight": 1.0e-3}
    with pytest.raises(ValidationError, match="pointing = 'planet'"):
        SpectroCharacterization.Params(**active, pointing="planet")
    for stage in (SpectroCharacterization, CharacterizationDetectionCurve):
        # Explicit scipy is refused before any star field or disk row is built.
        with pytest.raises(ValidationError, match="needs backend = 'torch'"):
            stage.Params(**active, backend="scipy")
        # As in the detection optimizer, any active tracker term needs a bright port.
        with pytest.raises(ValidationError, match="needs a bright port"):
            stage.Params(**active | {"n_bright_ports": 0, "n_dark_ports": 1})


def _detection_payload(state: SimulationState) -> dict[str, Any]:
    return next(
        v for k, v in state.results.components.items() if k.startswith("chip_optimization")
    )


@pytest.mark.parametrize(
    "channels",
    [
        # Two representative bins of a three-bin optimizer grid: detector bins
        # 0 and 4, not the detector grid's own representatives 1 and 3.
        {"tracker_observability_n_spectral_channels": 2,
         "tracker_observability_grouped_channels": False},
        # Grouping one channel without broadband refinement falls back to the
        # optimizer grid's middle bin.
        {"tracker_observability_n_spectral_channels": 1,
         "tracker_observability_grouped_channels": True,
         "broadband_refine": False, "single_lambda_bootstrap": True},
    ],
)
def test_characterization_tracker_channels_are_the_detection_optimizers(
    tmp_path: Path, channels: dict[str, Any]
) -> None:
    state, char = _smoke_upstream(tmp_path, n_wl_optimize=3, **channels)
    opt = _detection_payload(state)
    params = SpectroCharacterization.Params(
        **char,
        **{**_DETECTION_TRACKER, **{k: v for k, v in channels.items() if k.startswith("tracker")}},
    )
    np.testing.assert_allclose(
        _tracker_values(state, params, opt["optimal_u_stack"]),
        opt["tracker_observability_singular_values_per_nm_per_state_final"],
        rtol=1e-10,
    )


def test_auto_optimization_source_refuses_two_chip_optimizers(
    _resolved_star_upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    """The warm start and the star fields come from one component."""

    state, char, tmp = _resolved_star_upstream
    components = dict(state.results.components)
    components["chip_optimization.other"] = dict(_detection_payload(state))
    two = replace(state, results=Results(components=components))
    stage = SpectroCharacterization({**char, **_DETECTION_TRACKER}, _context(tmp))
    with pytest.raises(ValueError, match="'auto' is ambiguous"):
        stage.apply(two)


def test_disk_tracker_bound_flags_the_verdict_whatever_the_scene_diameter() -> None:
    """A point-source scene is the disk at zero diameter: its hard bound
    cannot be carried to a resolved host either. Soft terms and on-axis
    channels do not depend on the diameter."""

    from nullsim.stages.characterization.spectro import _tracker_validity_depends_on_diameter

    base = dict(n_modes=2, n_bright_ports=1, n_dark_ports=0, tracker_observability_weight=1e-3)
    flag = lambda **kw: _tracker_validity_depends_on_diameter(  # noqa: E731
        SpectroCharacterization.Params(**base | kw)
    )
    assert flag(observability_source="disk", tracker_observability_crlb_constraint_nm=300.0)
    assert not flag(observability_source="disk")
    assert not flag(
        tracker_observability_n_spectral_channels=4, tracker_observability_crlb_constraint_nm=300.0
    )


def test_grouped_channels_do_not_need_the_broadband_refine_key(
    _resolved_star_upstream: tuple[SimulationState, dict[str, Any], Path],
) -> None:
    """Only one grouped channel depends on the optimizer's broadband
    refinement; several grouped channels read every bin either way."""

    from nullsim.stages.characterization.spectro import _tracker_source

    state, char, _ = _resolved_star_upstream
    components = {
        k: {kk: vv for kk, vv in v.items() if kk != "optimization_broadband_refine"}
        if k.startswith("chip_optimization") else v
        for k, v in state.results.components.items()
    }
    older = replace(state, results=Results(components=components))
    params = SpectroCharacterization.Params(**char, **_DETECTION_TRACKER)
    wavelengths_m = np.asarray(state.field.wavelength_grid_um) * 1.0e-6
    source = _tracker_source(older, params, wavelengths_m=wavelengths_m, stage="test")
    assert len(source.channel_groups) == 2
