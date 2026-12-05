"""Tests for the sensitivity.detection_curve stage."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from nullsim.pipeline import (
    Field,
    Geometry,
    RunContext,
    Scene,
    SimulationState,
    Throughput,
    Wavefront,
)
from nullsim.pipeline.state import OPDBudget, OPDComponent, Results
from nullsim.physics.realized_null import RealizedNullResult
from nullsim.physics.ruilier_cassaing import coupling_efficiency
from nullsim.stages.sensitivity import DetectionCurve
from nullsim.stages.sensitivity.detection_curve import (
    _angular_jitter_convolve_profile,
    _combine_realized_null_results,
    _ft_fiber_per_mode_leg,
    _ft_published_f_3db_hz,
    _resolve_amp_servo_photon_rate_hz,
    _per_azimuth_stellar_fields,
    _planet_input_transport_scales,
)


def _context(tmp_path: Path, *, source_path: Path | None = None) -> RunContext:
    return RunContext(
        rng=np.random.default_rng(0),
        config_hash="sensitivity-detection-curve",
        sweep_coord_tuple=(),
        instance_id="sensitivity",
        run_dir=tmp_path,
        source_path=source_path,
    )


def _identity_u_stack(n_modes: int, n_wl: int) -> np.ndarray:
    stack = np.zeros((n_modes, n_modes, n_wl), dtype=np.complex128)
    eye = np.eye(n_modes, dtype=np.complex128)
    for k in range(n_wl):
        stack[:, :, k] = eye
    return stack


def test_combine_realized_null_results_uses_paired_arm_samples() -> None:
    samples_a = np.array([[0.0, 2.0], [0.0, 2.0]], dtype=np.float64)
    samples_b = np.array([[2.0, 0.0], [2.0, 0.0]], dtype=np.float64)
    for samples in (samples_a, samples_b):
        samples.setflags(write=False)
    result_a = RealizedNullResult(
        mean_null_depth=1.0,
        median_null_depth=1.0,
        std_null_depth=1.0,
        null_instability=1.0,
        ideal_null_depth=0.1,
        ideal_null_depth_kilo=0.2,
        mean_null_depth_kilo=10.0,
        n_samples=4,
        n_azimuths=1,
        n_realizations_per_azimuth=2,
        samples_by_wavelength=samples_a,
        samples_by_wavelength_kilo=10.0 * samples_a,
    )
    result_b = RealizedNullResult(
        mean_null_depth=1.0,
        median_null_depth=1.0,
        std_null_depth=1.0,
        null_instability=1.0,
        ideal_null_depth=0.3,
        ideal_null_depth_kilo=0.4,
        mean_null_depth_kilo=10.0,
        n_samples=4,
        n_azimuths=1,
        n_realizations_per_azimuth=2,
        samples_by_wavelength=samples_b,
        samples_by_wavelength_kilo=10.0 * samples_b,
    )

    combined = _combine_realized_null_results(
        (result_a, result_b),
        np.array([0.5, 0.5], dtype=np.float64),
        np.array([0.5, 0.5], dtype=np.float64),
    )

    assert combined.mean_null_depth == pytest.approx(1.0)
    assert combined.median_null_depth == pytest.approx(1.0)
    assert combined.std_null_depth == pytest.approx(0.0)
    assert combined.null_instability == pytest.approx(0.0)
    assert combined.null_fluctuation_rms == pytest.approx(0.0)
    assert combined.mean_null_depth_kilo == pytest.approx(10.0)
    assert combined.ideal_null_depth == pytest.approx(0.2)


def test_angular_jitter_convolution_smooths_radial_profiles() -> None:
    separations = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    profile = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    smoothed = _angular_jitter_convolve_profile(
        profile,
        separations_mas=separations,
        sigma_mas=1.0,
    )
    unchanged = _angular_jitter_convolve_profile(
        profile,
        separations_mas=separations,
        sigma_mas=0.0,
    )

    np.testing.assert_allclose(unchanged, profile)
    assert smoothed[1] < profile[1]
    assert smoothed[0] > 0.0
    assert smoothed[2] > 0.0
    assert smoothed[0] == pytest.approx(smoothed[2])


def test_ft_published_bandwidth_reads_newest_fringe_tracking_component() -> None:
    """A later fringe-tracking stage supersedes an earlier one, as in the
    residual lookup."""

    state = SimulationState.empty({"wavelength_grid_um": (1.25,)})
    state = replace(state, results=Results(components={
        "fringe_tracking.closed_loop.early": {"f_3db_hz": 50.0},
        "detector.mkid": {},
        "fringe_tracking.closed_loop.late": {"f_3db_hz": 400.0},
    }))
    assert _ft_published_f_3db_hz(state) == 400.0


def test_angular_jitter_kernel_is_unbiased_on_nonuniform_grid() -> None:
    """Row 30: a log-spaced grid must not weight the dense side.

    A linear profile f(r) = r is reproduced exactly by a symmetric kernel
    away from the grid ends; row normalization on the bare nodes pulls it
    toward the densely sampled small-r side.
    """

    separations = np.geomspace(0.2, 300.0, 70)
    smoothed = _angular_jitter_convolve_profile(
        separations, separations_mas=separations, sigma_mas=0.5,
    )
    interior = (separations > 3.0) & (separations < 290.0)
    # Old row normalization biased this by 2.7%; the residual 3e-6 is the
    # trapezoid step error of the sigma/8 fine grid (it halves with the step).
    np.testing.assert_allclose(smoothed[interior], separations[interior], rtol=1e-5)


def test_amp_servo_rate_uses_physical_pickoff_mode_count() -> None:
    wavelengths_um = (1.20, 1.25, 1.30)
    base_params = SimpleNamespace(
        auto_amp_servo_photon_rate_per_sub_hz=None,
        amp_wfs_pickoff_fraction=0.30,
        simultaneous_science_bands=(),
        simultaneous_science_band_transmissions=(),
        n_bright_ports=12,
        n_dark_ports=11,
        n_spectro_ports=1,
    )
    state = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    state = replace(
        state,
        scene=Scene(star_jmag=4.0, star_spectral_type="M"),
        geometry=Geometry(area_m2=100.0),
        field=Field(
            amplitudes=np.ones((24, len(wavelengths_um), 1), dtype=np.complex128),
            wavelength_grid_um=wavelengths_um,
        ),
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=tuple(1.0 for _ in wavelengths_um),
            components={
                "transport.photometric_pickoff": {
                    "tap_fraction": 0.30,
                    "science_fraction": 0.70,
                    "n_input_modes": 12,
                }
            },
        ),
        results=Results(
            components={
                "chip.kernel_mzi_mesh.test": {
                    "n_modes": 24,
                }
            },
        ),
    )
    fallback_state = replace(
        state,
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=tuple(1.0 for _ in wavelengths_um),
        ),
    )

    physical_rate = _resolve_amp_servo_photon_rate_hz(state, base_params)
    fallback_rate = _resolve_amp_servo_photon_rate_hz(fallback_state, base_params)

    assert physical_rate == pytest.approx(2.0 * fallback_rate)


def test_amp_servo_rate_excludes_detector_qe_and_includes_pre_pickoff_field_loss() -> None:
    wavelengths_um = (1.25,)
    params = SimpleNamespace(
        auto_amp_servo_photon_rate_per_sub_hz=None,
        amp_wfs_pickoff_fraction=0.30,
        simultaneous_science_bands=(),
        simultaneous_science_band_transmissions=(),
        n_bright_ports=12,
        n_dark_ports=11,
        n_spectro_ports=1,
    )
    base = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    base = replace(
        base,
        scene=Scene(star_jmag=4.0, star_spectral_type="M"),
        geometry=Geometry(area_m2=100.0),
        field=Field(
            amplitudes=np.ones((24, 1, 1), dtype=np.complex128),
            wavelength_grid_um=wavelengths_um,
        ),
        results=Results(
            components={
                "chip.kernel_mzi_mesh.test": {
                    "n_modes": 24,
                }
            },
        ),
    )
    no_qe = replace(
        base,
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=(1.0,),
            components={
                "transport.photometric_pickoff": {
                    "tap_fraction": 0.30,
                    "science_fraction": 0.70,
                    "n_input_modes": 12,
                },
            },
        ),
    )
    with_qe = replace(
        base,
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=(0.7,),
            components={
                "transport.photometric_pickoff": {
                    "tap_fraction": 0.30,
                    "science_fraction": 0.70,
                    "n_input_modes": 12,
                },
                "detector.mkid_qe": {
                    "transmission_fraction": (0.7,),
                    "qe": 0.7,
                },
            },
        ),
    )
    with_delay = replace(
        base,
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=(0.7,),
            components={
                "delay_line_loss": {
                    "transmission_fraction": (0.5,),
                    "field_applied_loss": True,
                },
                "transport.photometric_pickoff": {
                    "tap_fraction": 0.30,
                    "science_fraction": 0.70,
                    "n_input_modes": 12,
                },
                "detector.mkid_qe": {
                    "transmission_fraction": (0.7,),
                    "qe": 0.7,
                },
            },
        ),
    )

    no_qe_rate = _resolve_amp_servo_photon_rate_hz(no_qe, params)
    qe_rate = _resolve_amp_servo_photon_rate_hz(with_qe, params)
    delay_rate = _resolve_amp_servo_photon_rate_hz(with_delay, params)

    assert qe_rate == pytest.approx(no_qe_rate)
    assert delay_rate == pytest.approx(0.5 * no_qe_rate)


def _keck_like_state(
    *,
    n_modes: int = 4,
    wavelengths_um: tuple[float, ...] = (1.20, 1.25, 1.30),
    star_diameter_mas: float = 1.0,
    n_apertures: int = 2,
    u_stack: np.ndarray | None = None,
    positions: np.ndarray | None = None,
    strehl: float = 0.93,
    piston_opd_nm_total: float = 1.35,  # corresponds to ~6.79 mrad at J band
) -> SimulationState:
    if u_stack is None:
        u_stack = _identity_u_stack(n_modes, len(wavelengths_um))
    if positions is None:
        # Two telescopes, two sub-apertures each, baseline 86 m east.
        positions = np.array(
            [
                [43.0, 0.0],
                [44.5, 0.0],
                [-43.0, 0.0],
                [-44.5, 0.0],
            ]
        )[:n_modes]

    state = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    state = replace(
        state,
        scene=Scene(
            star_jmag=4.0,
            star_angular_diameter_mas=star_diameter_mas,
        ),
        geometry=Geometry(
            diameter_m=10.0,
            area_m2=math.pi * 5.0 ** 2,
            n_apertures=n_apertures,
            aperture_positions_pupil_m=positions,
        ),
        field=Field(
            amplitudes=np.ones((n_modes, len(wavelengths_um), 1), dtype=np.complex128),
            wavelength_grid_um=wavelengths_um,
        ),
        wavefront=Wavefront(
            wavelength_grid_um=wavelengths_um,
            strehl_ratio=tuple(strehl for _ in wavelengths_um),
            amplitude_jitter_fraction=tuple(0.0 for _ in wavelengths_um),
            components={
                "ao_residual": {
                    "piston_opd_nm": {"total": float(piston_opd_nm_total)},
                    "piston_subaperture_diameter_m": 1.5,
                },
            },
        ),
    )
    # Inject a chip.kernel_mzi_mesh component carrying the unitary stack.
    components = dict(state.results.components)
    components["chip.kernel_mzi_mesh.test"] = {
        "u_stack": u_stack,
        "wavelength_grid_um": wavelengths_um,
        "wl_design_um": 1.25,
        "n_modes": n_modes,
    }
    state = replace(state, results=Results(components=components))
    return state


def test_detection_curve_requires_chip_unitary(tmp_path: Path) -> None:
    state = SimulationState.empty({"wavelength_grid_um": (1.25,)})
    state = replace(state, scene=Scene(star_jmag=4.0))
    stage = DetectionCurve(
        params={"n_bright_ports": 1, "n_dark_ports": 1, "separations_mas": (1.0,)},
        context=_context(tmp_path),
    )
    with pytest.raises(ValueError, match="chip.kernel_mzi_mesh"):
        stage.apply(state)


def test_detection_curve_identity_unitary_dark_throughput_one(tmp_path: Path) -> None:
    """U=I, dark=all -> per-separation throughput == 1 at every sep (no fringe rolloff)."""

    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=_identity_u_stack(n_modes, 1),
        wavelengths_um=(1.25,),
        # Place all sub-apertures at origin so OPD = 0 at every separation.
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    # Identity unitary with 1 bright + (n_modes-1) dark ports. With sub-aperture
    # positions at origin, OPD = 0 so every input mode carries equal phase;
    # for U=I dark-port total power equals sum_{k>=1} |E_k|^2 = (M-1)/M of the total.
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (0.5, 1.0, 5.0),
            "include_angular_coupling": False,
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )
    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]
    expected_throughput = (n_modes - 1) / n_modes
    np.testing.assert_allclose(
        payload["planet_throughputs"], expected_throughput, rtol=1e-12,
    )
    # T(r) is flat across the disk, so the resolved disk adds nothing beyond
    # the on-axis value already in the realized null (Issue 17).
    assert payload["disk_null_floor"] == pytest.approx(0.0, abs=1e-14)
    assert payload["effective_null_with_disk"] == pytest.approx(
        expected_throughput, rel=1e-12,
    )
    # U=I is not a real null: dark-port fraction of stellar power equals (M-1)/M.
    assert payload["realized_null_depth"] == pytest.approx(expected_throughput, rel=1e-12)
    assert payload["null_instability"] == 0.0  # MC disabled => no fluctuation


def test_detection_curve_accepts_rectangular_chip_transfer(tmp_path: Path) -> None:
    n_input_modes = 2
    tracker_rows = np.eye(n_input_modes, dtype=np.complex128)
    dark_row = np.array([[1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    spectro_row = np.array([[1.0, 1.0]], dtype=np.complex128) / math.sqrt(2.0)
    rectangular = np.vstack([tracker_rows, dark_row, spectro_row])[:, :, np.newaxis]
    state = _keck_like_state(
        n_modes=n_input_modes,
        u_stack=rectangular,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_input_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    components = dict(state.results.components)
    components["chip.kernel_mzi_mesh.test"] = {
        **components["chip.kernel_mzi_mesh.test"],
        "n_input_modes": n_input_modes,
        "n_output_ports": 4,
        "n_bright_ports": 2,
        "n_dark_ports": 1,
        "n_spectro_ports": 1,
    }
    state = replace(state, results=Results(components=components))
    stage = DetectionCurve(
        params={
            "n_bright_ports": 2,
            "n_dark_ports": 1,
            "n_spectro_ports": 1,
            "separations_mas": (0.5, 1.0),
            "include_angular_coupling": False,
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )

    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    assert payload["chip_n_input_modes"] == n_input_modes
    assert payload["chip_n_output_ports"] == 4
    np.testing.assert_allclose(payload["planet_throughputs"], 0.0, atol=1.0e-14)
    assert payload["realized_null_depth"] == pytest.approx(0.0, abs=1.0e-14)


def test_detection_curve_disk_floor_is_independent_of_separation_grid(
    tmp_path: Path,
) -> None:
    """Row 38: the disk integral uses its own nodes inside the stellar radius.

    A one-point grid that does not reach the 0.5 mas stellar radius and the
    default 70-point grid give the same disk floor.
    """

    n_modes = 4
    rng = np.random.default_rng(5)
    q, _ = np.linalg.qr(
        rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    )
    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=q[:, :, np.newaxis],
        wavelengths_um=(1.25,),
        star_diameter_mas=1.0,
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )

    def disk_floor(separations: dict[str, tuple[float, ...]]) -> float:
        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": n_modes - 1,
                "include_angular_coupling": False,
                "n_mc_realizations": 0,
                **separations,
            },
            context=_context(tmp_path),
        )
        payload = stage.apply(state).results.components["sensitivity.detection_curve"]
        return float(payload["disk_null_floor"])

    short = disk_floor({"separations_mas": (0.1,)})
    assert abs(short) > 1e-6  # this chip leaks less off axis: a negative excess
    assert short == pytest.approx(disk_floor({}), rel=1e-12)


def test_per_azimuth_fields_replay_chromatic_delay_line_phase() -> None:
    wavelengths_um = (1.50, 1.55, 1.60)
    aperture_positions_enu_m = np.array(
        [[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    delay_diag = {
        "fiber_lengths_m": (1.0, 1.0),
        "n_eff": 1.0003,
        "phase_index_ref": 1.0003,
        "group_index_ref": 1.0004,
        "dispersion_ps_nm_km": 1.0,
        "attenuation_db_per_m": 0.0,
        "altitude_deg": 0.0,
        "fixed_delay_line_loss_db_per_telescope": None,
        "chromatic_control": "multi_wavelength_group_delay",
        "reference_wavelength_um": 1.55,
    }
    state = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    state = replace(
        state,
        scene=Scene(star_jmag=4.0, altitude_deg=0.0, azimuth_deg=0.0),
        geometry=Geometry(
            n_apertures=2,
            aperture_positions_enu_m=aperture_positions_enu_m,
        ),
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=(1.0, 1.0, 1.0),
            components={
                "delay_line_loss": {
                    "wavelength_grid_um": wavelengths_um,
                    "transmission_fraction": (1.0, 1.0, 1.0),
                    "per_aperture": delay_diag,
                },
            },
        ),
    )

    fields = _per_azimuth_stellar_fields(
        state=state,
        base_field=np.ones(2, dtype=np.complex128),
        n_azimuths=1,
        n_apertures=2,
    )

    assert fields.shape == (1, 3, 2)
    np.testing.assert_allclose(fields[0, :, 0], 1.0 + 0.0j)
    assert fields[0, 1, 1] == pytest.approx(1.0 + 0.0j)
    assert abs(fields[0, 0, 1] - 1.0) > 1.0e-6
    assert abs(fields[0, 2, 1] - 1.0) > 1.0e-6


def test_planet_input_transport_scales_expand_delay_loss() -> None:
    wavelengths_um = (1.25, 1.30)
    aperture_positions_enu_m = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    delay_diag = {
        "fiber_lengths_m": (1.0, 1.0),
        "n_eff": 1.0,
        "phase_index_ref": 1.0,
        "group_index_ref": 1.0,
        "dispersion_ps_nm_km": 0.0,
        "attenuation_db_per_m": 0.0,
        "altitude_deg": 0.0,
        "fixed_delay_line_loss_db_per_telescope": (0.0, 6.0),
        "chromatic_control": "none",
        "reference_wavelength_um": 1.25,
    }
    state = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    state = replace(
        state,
        scene=Scene(star_jmag=4.0, altitude_deg=0.0, azimuth_deg=90.0),
        geometry=Geometry(
            n_apertures=2,
            aperture_positions_enu_m=aperture_positions_enu_m,
        ),
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=(1.0, 1.0),
            components={
                "delay_line_loss": {
                    "wavelength_grid_um": wavelengths_um,
                    "transmission_fraction": (1.0, 1.0),
                    "per_aperture": delay_diag,
                },
            },
        ),
    )

    scales = _planet_input_transport_scales(
        state=state,
        n_azimuths=1,
        n_modes=2,
        n_wl=2,
        n_apertures=2,
    )

    assert scales is not None
    assert scales.shape == (1, 2, 2)
    np.testing.assert_allclose(scales[0, :, 0], 1.0)
    np.testing.assert_allclose(scales[0, :, 1], np.sqrt(10.0 ** (-0.6)))


def test_planet_input_transport_scales_keep_attenuator_chromatic_phase() -> None:
    wavelengths_um = (1.50, 1.55, 1.60)
    aperture_positions_enu_m = np.array(
        [[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    delay_diag = {
        "fiber_lengths_m": (1.0, 1.0),
        "n_eff": 1.0003,
        "phase_index_ref": 1.0003,
        "group_index_ref": 1.0004,
        "dispersion_ps_nm_km": 1.0,
        "attenuation_db_per_m": 0.0,
        "altitude_deg": 0.0,
        "fixed_delay_line_loss_db_per_telescope": (2.0, 2.0),
        "fixed_delay_line_loss_mode": "attenuator",
        "chromatic_control": "multi_wavelength_group_delay",
        "reference_wavelength_um": 1.55,
    }
    state = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    state = replace(
        state,
        scene=Scene(star_jmag=4.0, altitude_deg=0.0, azimuth_deg=0.0),
        geometry=Geometry(
            n_apertures=2,
            aperture_positions_enu_m=aperture_positions_enu_m,
        ),
        throughput=Throughput(
            wavelength_grid_um=wavelengths_um,
            transmission_fraction=(1.0, 1.0, 1.0),
            components={
                "delay_line_loss": {
                    "wavelength_grid_um": wavelengths_um,
                    "transmission_fraction": (1.0, 1.0, 1.0),
                    "per_aperture": delay_diag,
                },
            },
        ),
    )

    scales = _planet_input_transport_scales(
        state=state,
        n_azimuths=2,
        n_modes=2,
        n_wl=3,
        n_apertures=2,
    )

    assert scales is not None
    expected_amp = np.sqrt(10.0 ** (-0.2))
    np.testing.assert_allclose(np.abs(scales), expected_amp)
    assert not np.allclose(scales[0], scales[1])
    assert abs(scales[0, 0, 1] - expected_amp) > 1.0e-6


def test_detection_curve_applies_delay_transport_to_planet_throughput(
    tmp_path: Path,
) -> None:
    n_modes = 2
    wavelengths_um = (1.25,)
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=wavelengths_um,
        star_diameter_mas=0.0,
        n_apertures=2,
        u_stack=_identity_u_stack(n_modes, 1),
        positions=np.zeros((n_modes, 2), dtype=np.float64),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    geometry = replace(
        state.geometry,
        aperture_positions_enu_m=np.array(
            [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
            dtype=np.float64,
        ),
    )
    throughput = Throughput(
        wavelength_grid_um=wavelengths_um,
        transmission_fraction=(1.0,),
        components={
            "delay_line_loss": {
                "wavelength_grid_um": wavelengths_um,
                "transmission_fraction": (1.0,),
                "per_aperture": {
                    "fiber_lengths_m": (1.0, 1.0),
                    "n_eff": 1.0,
                    "phase_index_ref": 1.0,
                    "group_index_ref": 1.0,
                    "dispersion_ps_nm_km": 0.0,
                    "attenuation_db_per_m": 0.0,
                    "altitude_deg": 0.0,
                    "fixed_delay_line_loss_db_per_telescope": (0.0, 6.0),
                    "chromatic_control": "none",
                    "reference_wavelength_um": 1.25,
                },
            },
        },
    )
    state = replace(state, geometry=geometry, throughput=throughput)
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (0.0,),
            "include_angular_coupling": False,
            "n_mc_realizations": 0,
            "n_azimuths": 1,
        },
        context=_context(tmp_path),
    )

    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    assert payload["planet_delay_transport_applied"] is True
    assert payload["planet_throughputs"][0] == pytest.approx(
        10.0 ** (-0.6) / (1.0 + 10.0 ** (-0.6)),
        rel=1.0e-12,
    )


def test_detection_curve_uses_per_pol_arm_deployed_unitaries(tmp_path: Path) -> None:
    n_modes = 2
    wavelengths_um = (1.25,)
    shared = np.eye(n_modes, dtype=np.complex128)[:, :, np.newaxis]
    hadamard = (
        np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
        / np.sqrt(2.0)
    )
    per_arm = np.stack([hadamard, hadamard], axis=0)[:, :, :, np.newaxis]
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=wavelengths_um,
        star_diameter_mas=0.0,
        n_apertures=1,
        u_stack=shared,
        positions=np.zeros((n_modes, 2), dtype=np.float64),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    components = dict(state.results.components)
    components["chip.kernel_mzi_mesh.test"] = {
        **components["chip.kernel_mzi_mesh.test"],
        "deployment_mode": "per_pol_arm",
        "chip_channel_labels": ("A", "B"),
        "u_stack_per_arm": per_arm,
    }
    state = replace(
        state,
        field=Field(
            amplitudes=np.ones((n_modes, len(wavelengths_um), 2), dtype=np.complex128),
            wavelength_grid_um=wavelengths_um,
        ),
        results=Results(components=components),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0,),
            "include_angular_coupling": False,
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )

    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    assert payload["chip_deployment_mode"] == "per_pol_arm"
    assert tuple(payload["chip_channel_labels"]) == ("A", "B")
    np.testing.assert_allclose(payload["unitary_arm_weights"], (0.5, 0.5))
    np.testing.assert_allclose(payload["planet_throughputs"], 0.0, atol=1e-12)
    assert payload["realized_null_depth"] == pytest.approx(0.0, abs=1e-12)
    assert tuple(payload["realized_null_depth_per_arm"]) == pytest.approx(
        (0.0, 0.0),
        abs=1e-12,
    )


def test_detection_curve_per_pol_arm_uses_geometry_phase_frame(
    tmp_path: Path,
) -> None:
    n_modes = 2
    wavelengths_um = (1.25,)
    shared = np.eye(n_modes, dtype=np.complex128)[:, :, np.newaxis]
    hadamard = (
        np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
        / np.sqrt(2.0)
    )
    correction = np.array(
        [
            [1.0, np.exp(-1j * np.pi / 3.0)],
            [np.exp(-1j * np.pi / 2.0), np.exp(1j * np.pi / 4.0)],
        ],
        dtype=np.complex128,
    )
    per_arm = (
        hadamard[np.newaxis, :, :, np.newaxis]
        * correction.T[:, np.newaxis, :, np.newaxis]
    )
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=wavelengths_um,
        star_diameter_mas=0.0,
        n_apertures=1,
        u_stack=shared,
        positions=np.zeros((n_modes, 2), dtype=np.float64),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    components = dict(state.results.components)
    components["chip.kernel_mzi_mesh.test"] = {
        **components["chip.kernel_mzi_mesh.test"],
        "deployment_mode": "per_pol_arm",
        "chip_channel_labels": ("A", "B"),
        "input_phase_correction": correction,
        "u_stack_per_arm": per_arm,
    }
    state = replace(
        state,
        field=Field(
            amplitudes=np.ones((n_modes, len(wavelengths_um), 2), dtype=np.complex128),
            wavelength_grid_um=wavelengths_um,
        ),
        results=Results(components=components),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0,),
            "include_angular_coupling": False,
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )

    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    assert payload["input_phase_correction_applied"] is True
    np.testing.assert_allclose(payload["planet_throughputs"], 0.0, atol=1e-12)
    assert payload["realized_null_depth"] == pytest.approx(0.0, abs=1e-12)


def test_detection_curve_uses_upstream_injection_coupling(
    tmp_path: Path,
) -> None:
    state = _keck_like_state(
        n_modes=4,
        wavelengths_um=(1.25,),
        positions=np.zeros((4, 2), dtype=np.float64),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    state = replace(
        state,
        throughput=Throughput(
            wavelength_grid_um=(1.25,),
            transmission_fraction=(1.0,),
            components={
                "injection_ideal": {
                    "transmission_fraction": (0.25,),
                },
            },
        ),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 3,
            "separations_mas": (1.0,),
            "include_angular_coupling": False,
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )

    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    np.testing.assert_allclose(payload["coupling_per_sub"], 0.25)
    assert (
        payload["coupling_source"]
        == "throughput:injection_ideal.transmission_fraction"
    )


def _state_with_detector_component(
    *,
    bright_rate_hz: float = 1.0e8,
    dark_rate_hz_per_port: float = 2.0e3,
    spectro_rate_hz: float = 5.0e2,
) -> SimulationState:
    """Keck-like state with a synthetic detector component for rate tests."""

    state = _keck_like_state()
    components = dict(state.results.components)
    port_rates = np.array(
        [bright_rate_hz, bright_rate_hz]
        + [dark_rate_hz_per_port, dark_rate_hz_per_port]
        + [spectro_rate_hz],
        dtype=np.float64,
    )
    port_labels = ("bright_0", "bright_1", "dark_0", "dark_1", "spectro_0")
    components["detector.mkid"] = {
        "port_rates": port_rates,
        "port_labels": port_labels,
        "integration_time_s": 3600.0,
    }
    return replace(state, results=Results(components=components))


def test_detection_curve_publishes_effective_leakage_rates(tmp_path: Path) -> None:
    """Effective leakage = effective_null * total stellar rate; static = dark total."""

    bright_rate_hz = 1.0e8
    dark_rate_hz_per_port = 2.0e3
    spectro_rate_hz = 5.0e2
    state = _state_with_detector_component(
        bright_rate_hz=bright_rate_hz,
        dark_rate_hz_per_port=dark_rate_hz_per_port,
        spectro_rate_hz=spectro_rate_hz,
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 2,
            "n_dark_ports": 2,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )
    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    effective_null = float(payload["effective_null_with_disk"])
    # total_stellar_rate_hz mirrors performance.standard: bright + dark + spectro.
    total_stellar_rate_hz = (
        2.0 * bright_rate_hz + 2.0 * dark_rate_hz_per_port + spectro_rate_hz
    )
    static_chip_leakage_hz = 2.0 * dark_rate_hz_per_port

    assert payload["leakage_rate_hz_effective"] == pytest.approx(
        effective_null * total_stellar_rate_hz
    )
    assert payload["leakage_rate_hz_static_chip"] == pytest.approx(
        static_chip_leakage_hz
    )
    assert payload["effective_to_static_leakage_ratio"] == pytest.approx(
        (effective_null * total_stellar_rate_hz) / static_chip_leakage_hz
    )


def test_detection_curve_off_zenith_pointing_foreshortens_fringe(
    tmp_path: Path,
) -> None:
    """Off-zenith pointing along a baseline shifts planet throughput vs sep."""

    n_modes = 2
    # Two apertures separated along North (y); pointing North at low altitude
    # foreshortens this baseline, widening the on-sky fringe.
    positions = np.array([[0.0, 40.0], [0.0, -40.0]], dtype=np.float64)
    # 2-mode 50/50 nuller: row 0 bright sum, row 1 differential dark port.
    u_stack = (
        np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)
        / math.sqrt(2.0)
    )[:, :, np.newaxis]

    def _throughputs(altitude_deg: float | None) -> np.ndarray:
        state = _keck_like_state(
            n_modes=n_modes,
            u_stack=u_stack,
            wavelengths_um=(1.25,),
            positions=positions,
            strehl=1.0,
            piston_opd_nm_total=0.0,
            star_diameter_mas=0.0,
        )
        state = replace(
            state,
            scene=replace(
                state.scene,
                altitude_deg=altitude_deg,
                azimuth_deg=None if altitude_deg is None else 0.0,
            ),
        )
        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": 1,
                "separations_mas": (5.0, 10.0, 20.0),
                "include_angular_coupling": False,
                "n_mc_realizations": 0,
            },
            context=_context(tmp_path),
        )
        out = stage.apply(state)
        return np.asarray(
            out.results.components["sensitivity.detection_curve"][
                "planet_throughputs"
            ],
            dtype=np.float64,
        )

    zenith = _throughputs(None)
    low_alt = _throughputs(30.0)
    # The N-S baseline foreshortens by sin(30deg) = 0.5, so the fringe pattern
    # changes: the throughput curve must differ from the zenith case.
    assert not np.allclose(zenith, low_alt, atol=1e-6)


def test_detection_curve_leakage_rates_none_without_detector(tmp_path: Path) -> None:
    """Without an upstream detector the effective leakage rates are absent."""

    state = _keck_like_state()
    stage = DetectionCurve(
        params={
            "n_bright_ports": 2,
            "n_dark_ports": 2,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )
    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    assert payload["leakage_rate_hz_effective"] is None
    assert payload["leakage_rate_hz_static_chip"] is None
    assert payload["effective_to_static_leakage_ratio"] is None


def test_detection_curve_uses_pupil_modes_mode_diameter(tmp_path: Path) -> None:
    mode_diameter_m = 1.75
    geometry = _keck_like_state(n_modes=4, n_apertures=1).geometry.add_component(
        "pupil_modes",
        {"mode_diameter_m": mode_diameter_m},
    )
    state = replace(_keck_like_state(n_modes=4, n_apertures=1), geometry=geometry)
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 3,
            "separations_mas": (10.0,),
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )

    out = stage.apply(state)

    payload = out.results.components["sensitivity.detection_curve"]
    np.testing.assert_allclose(
        payload["sub_diameters_m"],
        np.full(4, mode_diameter_m),
    )
    np.testing.assert_allclose(
        payload["sub_areas_m2"],
        np.full(4, math.pi * (mode_diameter_m / 2.0) ** 2),
    )


def test_detection_curve_uses_pupil_modes_mode_area_when_present(
    tmp_path: Path,
) -> None:
    mode_diameter_m = 1.75
    mode_area_m2 = 12.5
    geometry = _keck_like_state(n_modes=4, n_apertures=1).geometry.add_component(
        "pupil_modes",
        {"mode_diameter_m": mode_diameter_m, "mode_area_m2": mode_area_m2},
    )
    state = replace(_keck_like_state(n_modes=4, n_apertures=1), geometry=geometry)
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 3,
            "separations_mas": (10.0,),
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )

    out = stage.apply(state)

    payload = out.results.components["sensitivity.detection_curve"]
    np.testing.assert_allclose(
        payload["sub_diameters_m"],
        np.full(4, mode_diameter_m),
    )
    np.testing.assert_allclose(
        payload["sub_areas_m2"],
        np.full(4, mode_area_m2),
    )


def test_detection_curve_excludes_spectro_port_from_dark_indices(
    tmp_path: Path,
) -> None:
    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=_identity_u_stack(n_modes, 1),
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 2,
            "n_spectro_ports": 1,
            "separations_mas": (1.0,),
            "include_angular_coupling": False,
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )

    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    np.testing.assert_array_equal(payload["dark_indices"], np.array([1, 2]))
    assert payload["n_spectro_ports"] == 1
    assert payload["planet_throughputs"][0] == pytest.approx(2.0 / n_modes)


def test_detection_curve_runs_mc_realized_null(tmp_path: Path) -> None:
    """With finite piston OPD and MC realizations, null depth is finite."""

    n_modes = 4
    # Build a unitary that routes in-phase inputs to bright port 0; this
    # gives a non-trivial null structure where piston jitter actually
    # contributes to leakage.
    rng = np.random.default_rng(0)
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    q, _ = np.linalg.qr(A)
    # Put the (1,1,1,1)/2 vector in the first column so it's routed to port 0.
    bright_col = np.ones(n_modes, dtype=np.complex128) / math.sqrt(n_modes)
    cols = q.copy()
    cols[:, 0] = bright_col
    cols, _ = np.linalg.qr(cols)
    u = cols.conj().T  # rows are outputs
    u_stack = u[:, :, np.newaxis]

    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=u_stack,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        strehl=0.93,
        piston_opd_nm_total=1.35,
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_mc_realizations": 500,
            "mc_seed": 0,
        },
        context=_context(tmp_path),
    )
    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]
    # MC realized null should be small (~ sigma_phi^2 ~ 7e-5 here) but nonzero.
    assert 1e-7 < payload["realized_null_depth"] < 1e-2
    assert payload["null_instability"] > 0.0
    # Phase 1: 500 back-compat realizations distributed across 6 default
    # azimuths gives floor(500/6) * 6 = 498 samples.
    assert payload["n_mc_samples"] == 498


def _ft_state_with_common_mode(
    *,
    n_modes: int,
    u_stack: np.ndarray,
    iid_per_mode_nm: float,
    common_differential_nm: float,
    opd_budget_scalar_nm: float,
) -> SimulationState:
    """Keck-like state carrying an injected fringe-tracking residual split.

    ``opd_budget`` holds the per-sub scalar piston (used by the scalar MC path)
    and ``results`` holds the IID / common differential split that the
    realized-null covariance handoff reads.
    """

    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=u_stack,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        strehl=0.93,
        piston_opd_nm_total=1.35,
    )
    opd_budget = OPDBudget(
        components={
            "fringe_tracking.closed_loop_residual": OPDComponent(
                rms_opd_nm=float(opd_budget_scalar_nm),
                reduction_stage="fringe_tracking.closed_loop",
            )
        },
        total_rms_opd_nm=float(opd_budget_scalar_nm),
    )
    components = dict(state.results.components)
    components["fringe_tracking.closed_loop"] = {
        "residual_rms_opd_nm": float(opd_budget_scalar_nm),
        "residual_iid_per_mode_nm": float(iid_per_mode_nm),
        "residual_common_differential_nm": float(common_differential_nm),
    }
    return replace(
        state,
        opd_budget=opd_budget,
        results=Results(components=components),
    )


def _two_telescope_nulling_unitary() -> np.ndarray:
    """4-mode, 2-telescope Hadamard nuller: bright sum + telescope-diff dark.

    Row 0 is the bright sum port; row 1 is the telescope-differential dark port
    that is maximally sensitive to inter-telescope (common-mode) piston; rows 2
    and 3 are within-telescope difference dark ports.
    """

    u = np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, -1.0, -1.0],
            [1.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
        ],
        dtype=np.complex128,
    )
    for row_index in range(u.shape[0]):
        u[row_index] /= np.linalg.norm(u[row_index])
    return u[:, :, np.newaxis]


def test_detection_curve_common_mode_exceeds_equal_rms_iid(tmp_path: Path) -> None:
    """A common differential FT residual must not average down across modes.

    For equal *per-sub* piston RMS, the rank-1 inter-telescope common mode
    leaves a deeper realized null floor than a purely independent per-mode
    piston (which partially averages away through the dark-port combination).
    This is the entire point of routing the common term through the covariance
    MC. The per-sub RMS of the rank-1 covariance diagonal is
    ``sqrt(iid^2 + common^2 / 4)`` (each telescope carries +/- common / 2), so
    the matched IID scalar uses the same per-sub value.
    """

    n_modes = 4
    u_stack = _two_telescope_nulling_unitary()

    common_nm = 30.0
    iid_nm = 5.0
    equal_per_sub_nm = math.sqrt(iid_nm**2 + common_nm**2 / 4.0)

    common_state = _ft_state_with_common_mode(
        n_modes=n_modes,
        u_stack=u_stack,
        iid_per_mode_nm=iid_nm,
        common_differential_nm=common_nm,
        opd_budget_scalar_nm=math.sqrt(iid_nm**2 + common_nm**2),
    )
    iid_state = _ft_state_with_common_mode(
        n_modes=n_modes,
        u_stack=u_stack,
        iid_per_mode_nm=equal_per_sub_nm,
        common_differential_nm=0.0,
        opd_budget_scalar_nm=equal_per_sub_nm,
    )

    def _run(state: SimulationState) -> dict[str, object]:
        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": n_modes - 1,
                "separations_mas": (1.0, 10.0),
                "n_mc_realizations": 40000,
                "mc_seed": 0,
            },
            context=_context(tmp_path),
        )
        return stage.apply(state).results.components["sensitivity.detection_curve"]

    common_payload = _run(common_state)
    iid_payload = _run(iid_state)

    assert common_payload["realized_null_depth"] > iid_payload["realized_null_depth"]
    # The common-mode case routes through the realized-null covariance MC; the
    # equal-RMS IID case stays on the scalar per-sub path.
    assert common_payload["effective_systematic_bandwidth_diagnostics"][
        "piston_covariance_used_in_realized_null_mc"
    ]
    assert not iid_payload["effective_systematic_bandwidth_diagnostics"][
        "piston_covariance_used_in_realized_null_mc"
    ]


def test_detection_curve_override_preserves_mc_null_instability(tmp_path: Path) -> None:
    """Regression test for Tier 1.3 fix.

    ``effective_null_override`` must replace the null *depth* only and
    must NOT zero ``null_instability``. The MC's CV of dark-port leakage
    is real physics; downstream f_eff handling decides whether it lights
    up the speckle term, but the value itself is always emitted.

    Pre-fix nullsim zeroed ``null_instability_out`` whenever the override
    was set without an accompanying ``effective_systematic_bandwidth_hz``
    override, silently dropping the dominant noise term in Keck-only.
    """

    n_modes = 4
    rng = np.random.default_rng(0)
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    q, _ = np.linalg.qr(A)
    bright_col = np.ones(n_modes, dtype=np.complex128) / math.sqrt(n_modes)
    cols = q.copy()
    cols[:, 0] = bright_col
    cols, _ = np.linalg.qr(cols)
    u_stack = cols.conj().T[:, :, np.newaxis]

    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=u_stack,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        strehl=0.93,
        piston_opd_nm_total=1.35,
    )

    override_null = 1.95e-5
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_mc_realizations": 500,
            "mc_seed": 0,
            "effective_null_override": override_null,
        },
        context=_context(tmp_path),
    )
    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    # The override REPLACES effective_null_with_disk with the floor.
    assert payload["effective_null_with_disk"] == pytest.approx(override_null)
    # The MC fluctuation MUST survive the override. With no trim bias the
    # RMS is the MC's, and null_instability is it over the effective null
    # in force, so effective null x null_instability is the RMS.
    assert payload["null_fluctuation_rms"] > 0.0
    assert payload["null_fluctuation_rms"] == pytest.approx(
        payload["null_fluctuation_rms_mc"], rel=1e-12,
    )
    assert payload["null_instability"] == pytest.approx(
        payload["null_fluctuation_rms"] / override_null, rel=1e-12,
    )
    assert payload["null_instability_mc"] == pytest.approx(
        payload["null_fluctuation_rms_mc"] / payload["realized_null_depth"], rel=1e-12,
    )
    # When the bandwidth override is unset, the payload field is None so
    # the performance stage falls back to its own default f_eff.
    assert payload["effective_systematic_bandwidth_hz"] is None


def test_detection_curve_applies_residual_starlight_after_null_override(
    tmp_path: Path,
) -> None:
    n_modes = 2
    nuller = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)
    state = _keck_like_state(
        n_modes=n_modes,
        n_apertures=1,
        u_stack=nuller[:, :, np.newaxis],
        wavelengths_um=(1.25,),
        star_diameter_mas=0.0,
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    state = replace(
        state,
        scene=replace(state.scene, planet_separation_mas=10.0),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_realizations_per_azimuth": 0,
            "include_angular_coupling": False,
            "effective_null_override": 1.0e-8,
            "residual_starlight_separations_mas": (1.0, 10.0, 100.0),
            "residual_starlight_contrast": (1.0e-9, 1.0e-7, 1.0e-9),
            "residual_starlight_combine_mode": "max",
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    assert payload["effective_null_before_residual_starlight"] == pytest.approx(
        1.0e-8
    )
    np.testing.assert_allclose(
        payload["effective_null_with_disk_by_separation"],
        [1.0e-8, 1.0e-7, 1.0e-8],
    )
    assert payload["effective_null_with_disk"] == pytest.approx(1.0e-7)


def test_setpoint_trim_terms_add_to_effective_null(tmp_path: Path) -> None:
    n_modes = 2
    nuller = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)
    state = _keck_like_state(
        n_modes=n_modes,
        n_apertures=1,
        u_stack=nuller[:, :, np.newaxis],
        wavelengths_um=(1.25,),
        star_diameter_mas=0.0,
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_realizations_per_azimuth": 0,
            "include_angular_coupling": False,
            "null_setpoint_residual_nm": 1.0,
            "setpoint_dither_rms_nm": 2.5,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]
    null_setpoint_leakage = (2.0 * math.pi * 1.0e-9 / 1.25e-6) ** 2 / 4.0
    setpoint_dither_leakage = (2.0 * math.pi * 2.5e-9 / 1.25e-6) ** 2 / 4.0

    assert payload["null_setpoint_leakage"] == pytest.approx(
        null_setpoint_leakage,
        rel=1.0e-2,
    )
    assert payload["setpoint_dither_leakage"] == pytest.approx(
        setpoint_dither_leakage,
        rel=1.0e-2,
    )
    assert payload["effective_null_with_disk"] == pytest.approx(
        payload["realized_null_depth"]
        + payload["disk_null_floor"]
        + null_setpoint_leakage
        + setpoint_dither_leakage,
        rel=1.0e-6,
    )
    np.testing.assert_allclose(
        payload["effective_null_with_disk_by_separation"],
        payload["effective_null_with_disk"],
        rtol=1.0e-12,
    )


def test_effective_null_override_preserves_setpoint_trim_terms(
    tmp_path: Path,
) -> None:
    n_modes = 2
    nuller = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)
    state = _keck_like_state(
        n_modes=n_modes,
        n_apertures=1,
        u_stack=nuller[:, :, np.newaxis],
        wavelengths_um=(1.25,),
        star_diameter_mas=0.0,
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    override_null = 1.0e-8
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_realizations_per_azimuth": 0,
            "include_angular_coupling": False,
            "effective_null_override": override_null,
            "null_setpoint_residual_nm": 1.0,
            "setpoint_dither_rms_nm": 2.5,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]
    null_setpoint_leakage = (2.0 * math.pi * 1.0e-9 / 1.25e-6) ** 2 / 4.0
    setpoint_dither_leakage = (2.0 * math.pi * 2.5e-9 / 1.25e-6) ** 2 / 4.0
    expected_null = (
        override_null
        + null_setpoint_leakage
        + setpoint_dither_leakage
    )

    assert payload["effective_null_scalar_source"] == "effective_null_override"
    assert payload["null_setpoint_leakage"] == pytest.approx(null_setpoint_leakage)
    assert payload["setpoint_dither_leakage"] == pytest.approx(setpoint_dither_leakage)
    assert payload["effective_null_before_residual_starlight"] == pytest.approx(
        expected_null,
        rel=1.0e-12,
    )
    assert payload["effective_null_with_disk"] == pytest.approx(
        expected_null,
        rel=1.0e-12,
    )
    np.testing.assert_allclose(
        payload["effective_null_with_disk_by_separation"],
        expected_null,
        rtol=1.0e-12,
    )


def test_detection_curve_applies_flat_residual_starlight_floor(
    tmp_path: Path,
) -> None:
    n_modes = 2
    nuller = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)
    state = _keck_like_state(
        n_modes=n_modes,
        n_apertures=1,
        u_stack=nuller[:, :, np.newaxis],
        wavelengths_um=(1.25,),
        star_diameter_mas=0.0,
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    state = replace(
        state,
        scene=replace(state.scene, planet_separation_mas=10.0),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_realizations_per_azimuth": 0,
            "include_angular_coupling": False,
            "residual_starlight_contrast": (1.0e-10,),
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    assert payload["effective_null_before_residual_starlight"] < 1.0e-20
    assert payload["effective_null_with_disk"] == pytest.approx(1.0e-10)
    np.testing.assert_allclose(payload["residual_starlight_contrast"], 1.0e-10)
    np.testing.assert_allclose(
        payload["effective_null_with_disk_by_separation"],
        1.0e-10,
    )
    assert payload["residual_starlight_applied"] is True
    assert payload["residual_starlight_combine_mode"] == "max"
    assert (
        payload["effective_null_scalar_source"]
        == "interpolated at scene.planet_separation_mas"
    )


def test_detection_curve_interpolates_residual_starlight_csv_and_declares_dependency(
    tmp_path: Path,
) -> None:
    table = tmp_path / "residual_starlight.csv"
    table.write_text(
        "separation_mas,contrast\n"
        "100,1e-11\n"
        "1,1e-9\n"
        "10,1e-10\n",
        encoding="utf-8",
    )
    n_modes = 2
    nuller = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)
    state = _keck_like_state(
        n_modes=n_modes,
        n_apertures=1,
        u_stack=nuller[:, :, np.newaxis],
        wavelengths_um=(1.25,),
        star_diameter_mas=0.0,
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    state = replace(
        state,
        scene=replace(state.scene, planet_separation_mas=10.0),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_realizations_per_azimuth": 0,
            "include_angular_coupling": False,
            "residual_starlight_table_path": str(table),
            "residual_starlight_combine_mode": "replace",
        },
        context=_context(tmp_path),
    )

    dependencies = stage.external_dependencies()
    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    assert len(dependencies) == 1
    assert dependencies[0].source == "sensitivity.residual_starlight_table"
    assert dependencies[0].path == table
    assert dependencies[0].content_hash is not None
    np.testing.assert_allclose(
        payload["residual_starlight_contrast"],
        [1.0e-9, 1.0e-10, 1.0e-11],
    )
    np.testing.assert_allclose(
        payload["effective_null_with_disk_by_separation"],
        [1.0e-9, 1.0e-10, 1.0e-11],
    )
    assert payload["effective_null_with_disk"] == pytest.approx(1.0e-10)
    assert payload["residual_starlight_table_path"] == str(table)


def test_detection_curve_resolves_residual_table_relative_to_config(
    tmp_path: Path,
) -> None:
    config_dir = tmp_path / "configs"
    table_dir = config_dir / "tables"
    table_dir.mkdir(parents=True)
    table = table_dir / "residual_starlight.csv"
    table.write_text(
        "separation_mas,contrast\n"
        "1,1e-9\n"
        "10,1e-10\n",
        encoding="utf-8",
    )
    n_modes = 2
    nuller = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)
    state = _keck_like_state(
        n_modes=n_modes,
        n_apertures=1,
        u_stack=nuller[:, :, np.newaxis],
        wavelengths_um=(1.25,),
        star_diameter_mas=0.0,
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    state = replace(
        state,
        scene=replace(state.scene, planet_separation_mas=10.0),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0, 10.0),
            "n_realizations_per_azimuth": 0,
            "include_angular_coupling": False,
            "residual_starlight_table_path": "tables/residual_starlight.csv",
        },
        context=_context(tmp_path, source_path=config_dir / "config.toml"),
    )

    dependencies = stage.external_dependencies()
    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    assert dependencies[0].path == table.resolve()
    assert payload["residual_starlight_table_path"] == str(table.resolve())
    assert payload["effective_null_with_disk"] == pytest.approx(1.0e-10)


def test_detection_curve_interpolates_wavelength_resolved_residual_starlight_csv(
    tmp_path: Path,
) -> None:
    table = tmp_path / "residual_starlight_surface.csv"
    table.write_text(
        "separation_mas,wavelength_um,contrast\n"
        "1,0.7,1e-9\n"
        "1,0.9,3e-9\n"
        "10,0.7,1e-10\n"
        "10,0.9,3e-10\n",
        encoding="utf-8",
    )
    n_modes = 2
    nuller = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)
    u_stack = np.repeat(nuller[:, :, np.newaxis], 3, axis=2)
    state = _keck_like_state(
        n_modes=n_modes,
        n_apertures=1,
        u_stack=u_stack,
        wavelengths_um=(0.75, 0.80, 0.85),
        star_diameter_mas=0.0,
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    state = replace(
        state,
        scene=replace(state.scene, planet_separation_mas=1.0),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0, 10.0),
            "n_realizations_per_azimuth": 0,
            "include_angular_coupling": False,
            "residual_starlight_table_path": str(table),
            "residual_starlight_combine_mode": "replace",
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    expected_surface = np.array(
        [
            [1.5e-9, 2.0e-9, 2.5e-9],
            [1.5e-10, 2.0e-10, 2.5e-10],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        payload["residual_starlight_contrast_by_wavelength"],
        expected_surface,
    )
    np.testing.assert_allclose(payload["residual_starlight_contrast"], [2e-9, 2e-10])
    np.testing.assert_allclose(payload["residual_starlight_wavelengths_um"], [0.75, 0.8, 0.85])
    np.testing.assert_allclose(payload["residual_starlight_wavelength_weights"], [1 / 3] * 3)
    assert payload["residual_starlight_interpolation"].startswith("bilinear")
    assert payload["effective_null_with_disk"] == pytest.approx(2.0e-9)


def test_detection_curve_pointing_jitter_smooths_residual_starlight_profile(
    tmp_path: Path,
) -> None:
    n_modes = 2
    nuller = np.array(
        [
            [1.0, 1.0],
            [1.0, -1.0],
        ],
        dtype=np.complex128,
    ) / math.sqrt(2.0)
    state = _keck_like_state(
        n_modes=n_modes,
        n_apertures=1,
        u_stack=nuller[:, :, np.newaxis],
        wavelengths_um=(1.25,),
        star_diameter_mas=0.0,
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    state = replace(
        state,
        scene=replace(state.scene, planet_separation_mas=1.0),
        wavefront=state.wavefront.add_component(
            "wavefront.space_residual",
            {"pointing_jitter_rms_mas": 1.0},
        ),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (0.0, 1.0, 2.0),
            "n_realizations_per_azimuth": 0,
            "include_angular_coupling": False,
            "residual_starlight_separations_mas": (0.0, 1.0, 2.0),
            "residual_starlight_contrast": (0.0, 1.0e-10, 0.0),
            "residual_starlight_combine_mode": "replace",
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    assert payload["pointing_jitter_applied"] is True
    assert payload["pointing_jitter_rms_mas"] == pytest.approx(1.0)
    assert (
        payload["pointing_jitter_source"]
        == "wavefront:wavefront.space_residual.pointing_jitter_rms_mas"
    )
    np.testing.assert_allclose(
        payload["residual_starlight_contrast_before_pointing_jitter"],
        [0.0, 1.0e-10, 0.0],
    )
    smoothed = np.asarray(payload["residual_starlight_contrast"], dtype=np.float64)
    assert smoothed[1] < 1.0e-10
    assert smoothed[0] > 0.0
    assert smoothed[2] > 0.0
    np.testing.assert_allclose(
        payload["effective_null_with_disk_by_separation"],
        smoothed,
    )



def test_detection_curve_auto_amplitude_servo_derives_sigma_i_and_f_eff(
    tmp_path: Path,
) -> None:
    """Regression test for Tier 2.3b/2.5b wiring.

    With ``auto_amplitude_servo_residual=True``, σ_I is derived from
    physics (``amplitude_servo_residual_sigma_i``) and the effective
    f_eff is the variance-weighted blend
    (``effective_systematic_bandwidth_hz``) — both should appear in
    the payload.
    """
    from nullsim.physics.scintillation import amplitude_servo_residual_sigma_i
    from nullsim.physics.systematic_bandwidth import (
        effective_systematic_bandwidth_hz,
    )

    n_modes = 4
    rng = np.random.default_rng(0)
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    q, _ = np.linalg.qr(A)
    bright_col = np.ones(n_modes, dtype=np.complex128) / math.sqrt(n_modes)
    cols = q.copy()
    cols[:, 0] = bright_col
    cols, _ = np.linalg.qr(cols)
    u_stack = cols.conj().T[:, :, np.newaxis]

    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=u_stack,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        strehl=0.93,
        piston_opd_nm_total=1.35,
    )
    state = replace(state, scene=replace(state.scene, altitude_deg=60.0))

    photon_rate_per_sub_hz = 1.0e6
    amp_bw_hz = 5.0e3
    anchor = 0.041
    f_piston_hz = 100.0

    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_mc_realizations": 200,
            "mc_seed": 0,
            "auto_amplitude_servo_residual": True,
            "auto_amp_servo_bandwidth_hz": amp_bw_hz,
            "auto_amp_servo_photon_rate_per_sub_hz": photon_rate_per_sub_hz,
            "auto_scintillation_anchor_h5m_zenith": anchor,
            "auto_f_piston_hz": f_piston_hz,
            "null_setpoint_residual_nm": 2.0,
        },
        context=_context(tmp_path),
    )
    out = stage.apply(state)
    payload = out.results.components["sensitivity.detection_curve"]

    # σ_I in payload must match a direct call to the physics function.
    expected_residual = amplitude_servo_residual_sigma_i(
        wavelength_m=1.25e-6,
        sub_diameter_m=float(payload["sub_diameters_m"][0]),
        servo_bandwidth_hz=amp_bw_hz,
        photon_rate_per_sub_hz=photon_rate_per_sub_hz,
        scintillation_index_h5m_zenith=anchor,
        airmass=1.0 / math.sin(math.radians(60.0)),
    )
    assert payload["scintillation_index_per_sub"] == pytest.approx(
        expected_residual.sigma_I_residual, rel=1.0e-12
    )
    assert payload["amplitude_servo_residual"] is not None
    assert payload["amplitude_servo_residual"]["sigma_I_open"] == pytest.approx(
        expected_residual.sigma_I_open, rel=1.0e-12
    )
    assert payload["amplitude_servo_residual"]["airmass"] == pytest.approx(
        1.0 / math.sin(math.radians(60.0)),
        rel=1.0e-12,
    )

    # f_eff weights the legs by their band leakage variance (row 27):
    # rerun the MC independently with one perturbation each.
    from nullsim.physics.realized_null import realized_null_depth_mc

    field = np.sqrt(payload["coupling_per_sub"] * payload["sub_areas_m2"]).astype(
        np.complex128
    )
    leg_common = dict(
        u_stack=u_stack,
        stellar_field=np.broadcast_to(field, (payload["n_azimuths"], n_modes)),
        dark_indices=payload["dark_indices"],
        wavelengths_m=np.array([1.25e-6]),
        n_realizations_per_azimuth=payload["n_realizations_per_azimuth"],
        seed=0,
    )
    from nullsim.physics.realized_null import bias_cross_variance

    leg_common["return_dark_fields"] = True
    piston_leg = realized_null_depth_mc(
        ao_piston_opd_rms_per_sub_m=payload["ao_piston_opd_rms_per_sub_m"],
        **leg_common,
    )
    amplitude_leg = realized_null_depth_mc(
        ao_piston_opd_rms_per_sub_m=0.0,
        scintillation_index_per_sub=expected_residual.sigma_I_residual,
        **leg_common,
    )
    full = realized_null_depth_mc(
        ao_piston_opd_rms_per_sub_m=payload["ao_piston_opd_rms_per_sub_m"],
        scintillation_index_per_sub=expected_residual.sigma_I_residual,
        **leg_common,
    )
    # The setpoint bias beats with each draw's dark field (pinned against a
    # direct biased MC in tests/physics); in the blend each leg carries the
    # cross term computed from its own draws.
    bias_leakage = payload["null_fluctuation_bias_leakage"]
    assert bias_leakage > 0.0
    weights = np.ones(1)
    cross = bias_cross_variance(full, weights, bias_leakage)
    assert cross > 0.0
    assert payload["null_fluctuation_bias_cross_variance"] == pytest.approx(
        cross, rel=1e-10,
    )
    assert payload["null_fluctuation_rms"] == pytest.approx(
        math.sqrt(payload["null_fluctuation_rms_mc"] ** 2 + cross), rel=1e-10,
    )
    v_phi = piston_leg.null_fluctuation_rms ** 2 + bias_cross_variance(
        piston_leg, weights, bias_leakage,
    )
    v_I = amplitude_leg.null_fluctuation_rms ** 2 + bias_cross_variance(
        amplitude_leg, weights, bias_leakage,
    )
    diagnostics = payload["effective_systematic_bandwidth_diagnostics"]
    assert diagnostics["piston_leakage_variance"] == pytest.approx(v_phi, rel=1e-10)
    assert diagnostics["amplitude_leakage_variance"] == pytest.approx(v_I, rel=1e-10)
    # At 1e6 photons/s the 5 kHz servo is photon-noise limited, so the
    # residual is capped at open loop and carries the open-loop bandwidth
    # 0.5/tau_scint, not the servo's (review 2026-11-07 Issue 5).
    assert expected_residual.sigma_I_residual == expected_residual.sigma_I_open
    expected_f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=v_phi,
        amplitude_leakage_variance=v_I,
        f_piston_hz=f_piston_hz,
        f_amp_hz=0.5 / expected_residual.tau_scint_s,
    )
    assert payload["effective_systematic_bandwidth_hz"] == pytest.approx(
        expected_f_eff, rel=1.0e-10
    )
    assert (
        payload["effective_systematic_bandwidth_diagnostics"]["piston_rms_model"]
        == "scalar_rms"
    )


def test_detection_curve_injects_wavefront_amplitude_jitter(
    tmp_path: Path,
) -> None:
    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=(1.20, 1.30),
        positions=np.zeros((n_modes, 2)),
        piston_opd_nm_total=0.0,
    )
    state = replace(
        state,
        wavefront=replace(
            state.wavefront,
            amplitude_jitter_fraction=(0.03, 0.04),
        ),
    )
    manual_sigma_i = 0.02

    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_realizations_per_azimuth": 0,
            "scintillation_index_per_sub": manual_sigma_i,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]
    wavefront_rms = math.sqrt((0.03**2 + 0.04**2) / 2.0)
    expected_sigma_i = math.hypot(manual_sigma_i, wavefront_rms)

    assert payload["scintillation_index_per_sub"] == pytest.approx(expected_sigma_i)
    diagnostics = payload["amplitude_servo_residual"]
    assert diagnostics["mode"] == "manual"
    assert diagnostics["sigma_I_manual"] == pytest.approx(manual_sigma_i)
    assert diagnostics["wavefront_amplitude_jitter_fraction_rms"] == pytest.approx(
        wavefront_rms
    )
    assert diagnostics["sigma_I_injected"] == pytest.approx(expected_sigma_i)


def test_detection_curve_can_use_fringe_observability_piston_residual(
    tmp_path: Path,
) -> None:
    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        piston_opd_nm_total=10.0,
    )
    components = dict(state.results.components)
    components["fringe_observability.pre_sensitivity"] = {
        "n_differential_piston_modes": n_modes - 1,
        "monte_carlo": {"median_residual_rms_nm": 1.85},
        "crlb_truncated_piston_rms_nm": 2.5,
    }
    state = replace(state, results=Results(components=components))

    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_realizations_per_azimuth": 0,
            "ao_piston_residual_source": "fringe_observability",
            "fringe_observability_piston_metric": "linear_monte_carlo_median",
            "fringe_observability_predictive_gain_variance": 4.0,
            "fringe_observability_piston_floor_nm": 0.5,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    assert payload["ao_piston_opd_rms_per_sub_m"] == pytest.approx(0.925e-9)
    diagnostics = payload["ao_piston_residual"]
    assert diagnostics["source"] == "fringe_observability"
    assert diagnostics["fringe_observability_component"] == (
        "fringe_observability.pre_sensitivity"
    )
    assert diagnostics["fringe_observability_metric"] == (
        "monte_carlo.median_residual_rms_nm"
    )
    assert diagnostics["fringe_observability_raw_rms_nm"] == pytest.approx(1.85)
    assert diagnostics["fringe_observability_filtered_rms_nm"] == pytest.approx(0.925)
    assert diagnostics["fringe_observability_resolved_rms_nm"] == pytest.approx(0.925)


def test_detection_curve_can_use_fringe_observability_piston_covariance(
    tmp_path: Path,
) -> None:
    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        piston_opd_nm_total=10.0,
    )
    raw_covariance = np.eye(n_modes, dtype=np.float64) * (2.0e-9) ** 2
    components = dict(state.results.components)
    components["fringe_observability.pre_sensitivity"] = {
        "n_differential_piston_modes": n_modes - 1,
        "monte_carlo": {"median_residual_rms_nm": 8.0},
        "piston_crlb_covariance_m2": raw_covariance,
        "piston_crlb_covariance_finite": True,
    }
    state = replace(state, results=Results(components=components))

    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_realizations_per_azimuth": 0,
            "ao_piston_residual_source": "fringe_observability",
            "fringe_observability_piston_metric": "linear_monte_carlo_median",
            "fringe_observability_piston_covariance": "crlb",
            "fringe_observability_predictive_gain_variance": 4.0,
            "fringe_observability_piston_floor_nm": 0.5,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    assert payload["ao_piston_opd_rms_per_sub_m"] == pytest.approx(1.0e-9)
    np.testing.assert_allclose(
        payload["ao_piston_opd_covariance_m2"],
        np.eye(n_modes, dtype=np.float64) * 1.0e-18,
    )
    diagnostics = payload["ao_piston_residual"]
    assert diagnostics["fringe_observability_filtered_rms_nm"] == pytest.approx(4.0)
    assert diagnostics["fringe_observability_piston_covariance"] == "crlb"
    assert diagnostics["fringe_observability_covariance_raw_rms_nm"] == pytest.approx(
        2.0
    )
    assert diagnostics["fringe_observability_covariance_resolved_rms_nm"] == (
        pytest.approx(1.0)
    )
    assert (
        diagnostics["fringe_observability_covariance_magnitude_model"].startswith(
            "full-rank bright-port CRLB covariance"
        )
    )
    f_eff = payload["effective_systematic_bandwidth_diagnostics"]
    assert f_eff["piston_rms_model"] == "covariance_trace_rms_scalarized"
    assert f_eff["piston_covariance_used_in_realized_null_mc"] is True
    assert f_eff["piston_covariance_directionality_used_in_f_eff"] is False


def test_detection_curve_can_use_temporal_kalman_piston_covariance(
    tmp_path: Path,
) -> None:
    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=(1.25,),
        piston_opd_nm_total=10.0,
    )
    raw_covariance = np.eye(n_modes, dtype=np.float64) * (2.0e-9) ** 2
    raw_covariance[0, :] = 0.0
    raw_covariance[:, 0] = 0.0
    components = dict(state.results.components)
    components["fringe_observability.pre_sensitivity"] = {
        "n_differential_piston_modes": n_modes - 1,
        "monte_carlo": {"median_residual_rms_nm": 8.0},
        "piston_crlb_covariance_m2": raw_covariance,
        "piston_crlb_covariance_finite": True,
        "positions_pupil_m": state.geometry.aperture_positions_pupil_m,
        "frame_time_s": 0.04,
    }
    state = replace(state, results=Results(components=components))

    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_realizations_per_azimuth": 0,
            "ao_piston_residual_source": "fringe_observability",
            "fringe_observability_piston_metric": "linear_monte_carlo_median",
            "fringe_observability_piston_covariance": "crlb",
            "fringe_observability_predictive_model": "temporal_kalman",
            "fringe_observability_temporal_residual_kind": "posterior",
            "fringe_observability_temporal_wind_speed_m_s": 10.0,
            "fringe_observability_piston_floor_nm": 0.0,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]
    covariance = payload["ao_piston_opd_covariance_m2"]
    diagnostics = payload["ao_piston_residual"]

    assert covariance.shape == (n_modes, n_modes)
    assert diagnostics["fringe_observability_predictive_model"] == "temporal_kalman"
    assert diagnostics["fringe_observability_temporal_prior_rms_nm"] == pytest.approx(
        10.0
    )
    assert diagnostics["fringe_observability_temporal_prior_source"] == (
        "wavefront.ao_residual.piston_opd_nm.total"
    )
    assert diagnostics["fringe_observability_temporal_sample_time_s"] == pytest.approx(
        0.04
    )
    assert diagnostics[
        "fringe_observability_temporal_subaperture_diameter_m"
    ] == pytest.approx(1.5)
    assert diagnostics[
        "fringe_observability_temporal_subaperture_diameter_source"
    ] == "wavefront.ao_residual.piston_subaperture_diameter_m"
    assert diagnostics["fringe_observability_covariance_resolved_rms_nm"] < 2.0
    assert "Conan" in diagnostics["fringe_observability_temporal_literature"]


def test_detection_curve_requires_fringe_observability_when_selected(
    tmp_path: Path,
) -> None:
    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_realizations_per_azimuth": 0,
            "ao_piston_residual_source": "fringe_observability",
        },
        context=_context(tmp_path),
    )

    with pytest.raises(ValueError, match="requires an upstream"):
        stage.apply(state)


def test_detection_curve_auto_amplitude_servo_can_inject_open_loop_scintillation(
    tmp_path: Path,
) -> None:
    """Open-loop mode injects uncontrolled scintillation, not servo residuals."""

    from nullsim.physics.scintillation import amplitude_servo_residual_sigma_i
    from nullsim.physics.systematic_bandwidth import (
        effective_systematic_bandwidth_hz,
    )

    n_modes = 4
    u_stack = np.eye(n_modes, dtype=np.complex128)[:, :, np.newaxis]
    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=u_stack,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        strehl=0.93,
        piston_opd_nm_total=1.35,
    )

    photon_rate_per_sub_hz = 1.0e6
    amp_bw_hz = 5.0e3
    f_piston_hz = 100.0
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_realizations_per_azimuth": 0,
            "auto_amplitude_servo_residual": True,
            "auto_amplitude_servo_mode": "open_loop",
            "auto_amp_servo_bandwidth_hz": amp_bw_hz,
            "auto_amp_servo_photon_rate_per_sub_hz": photon_rate_per_sub_hz,
            "auto_f_piston_hz": f_piston_hz,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]
    expected_residual = amplitude_servo_residual_sigma_i(
        wavelength_m=1.25e-6,
        sub_diameter_m=float(payload["sub_diameters_m"][0]),
        servo_bandwidth_hz=amp_bw_hz,
        photon_rate_per_sub_hz=photon_rate_per_sub_hz,
    )
    expected_amp_bandwidth_hz = 0.5 / expected_residual.tau_scint_s

    assert payload["scintillation_index_per_sub"] == pytest.approx(
        expected_residual.sigma_I_open, rel=1.0e-12
    )
    diagnostics = payload["amplitude_servo_residual"]
    assert diagnostics["mode"] == "open_loop"
    assert diagnostics["sigma_I_injected_source"] == "open_loop_scintillation"
    assert diagnostics["sigma_I_injected"] == pytest.approx(
        expected_residual.sigma_I_open, rel=1.0e-12
    )
    assert diagnostics["injected_amplitude_bandwidth_hz"] == pytest.approx(
        expected_amp_bandwidth_hz, rel=1.0e-12
    )

    # The MC is off, so neither leg has leakage variance and the blend takes
    # its widest-bandwidth fallback.
    expected_f_eff = effective_systematic_bandwidth_hz(
        piston_leakage_variance=0.0,
        amplitude_leakage_variance=0.0,
        f_piston_hz=f_piston_hz,
        f_amp_hz=expected_amp_bandwidth_hz,
    )
    assert payload["effective_systematic_bandwidth_hz"] == pytest.approx(
        expected_f_eff, rel=1.0e-12
    )


def test_detection_curve_auto_amp_servo_requires_photon_rate(
    tmp_path: Path,
) -> None:
    """Phase 3: auto-amp-servo without an explicit photon rate now derives
    from chip-input rate / n_modes (KILO natural_design.py L897). The
    error fires only when scene.star_jmag is also missing."""

    n_modes = 4
    rng = np.random.default_rng(0)
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    q, _ = np.linalg.qr(A)
    bright_col = np.ones(n_modes, dtype=np.complex128) / math.sqrt(n_modes)
    cols = q.copy()
    cols[:, 0] = bright_col
    cols, _ = np.linalg.qr(cols)
    u_stack = cols.conj().T[:, :, np.newaxis]

    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=u_stack,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        strehl=0.93,
        piston_opd_nm_total=1.35,
    )
    # Strip scene.star_jmag so the chip-input fallback also fails.
    state = replace(state, scene=Scene())

    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "auto_amplitude_servo_residual": True,
            # auto_amp_servo_photon_rate_per_sub_hz intentionally unset
        },
        context=_context(tmp_path),
    )
    with pytest.raises(ValueError, match="scene.star_jmag"):
        stage.apply(state)


def test_detection_curve_amp_servo_uses_chip_input_rate(
    tmp_path: Path,
) -> None:
    """Phase 3: when auto_amp_servo_photon_rate_per_sub_hz is unset, the
    amplitude-servo photon rate is derived from chip-input rate /
    n_modes (KILO natural_design.py L897), not the AO WFS payload."""

    n_modes = 4
    wavelengths_um = (1.20, 1.25, 1.30)
    # u_stack with 3 wavelengths: identity matrix at each.
    u_stack = np.zeros((n_modes, n_modes, len(wavelengths_um)), dtype=np.complex128)
    for k in range(len(wavelengths_um)):
        u_stack[:, :, k] = np.eye(n_modes)

    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=u_stack,
        wavelengths_um=wavelengths_um,
        positions=np.zeros((n_modes, 2)),
        strehl=0.93,
        piston_opd_nm_total=1.35,
    )

    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "auto_amplitude_servo_residual": True,
            # auto_amp_servo_photon_rate_per_sub_hz intentionally unset:
            # chip-input fallback should take over.
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )
    result = stage.apply(state)

    payload = result.results.components["sensitivity.detection_curve"]
    diag = payload.get("amp_servo_diagnostics") or payload.get(
        "amplitude_servo_residual"
    )
    assert diag is not None
    # Chip-input rate for J=4, area = pi * 25 m^2, 3 narrow wavelength bins
    # is ~10^9 ph/s. Per-sub rate (n_modes=4) ~ 2.5e8 ph/s.
    photon_rate_per_sub_hz = diag.get("photon_rate_per_sub_hz")
    assert photon_rate_per_sub_hz is not None
    assert 1e7 < photon_rate_per_sub_hz < 1e10, (
        f"chip-input amp-servo rate {photon_rate_per_sub_hz} not in "
        "expected J=4 Keck range."
    )


def test_detection_curve_amp_pickoff_scales_photon_rate(
    tmp_path: Path,
) -> None:
    """Phase 3: amp_wfs_pickoff_fraction linearly scales the per-sub
    rate driving the amplitude servo (KILO KILO_AMP_WFS_PICKOFF_FRAC)."""

    n_modes = 4
    wavelengths_um = (1.20, 1.25, 1.30)
    u_stack = np.zeros((n_modes, n_modes, len(wavelengths_um)), dtype=np.complex128)
    for k in range(len(wavelengths_um)):
        u_stack[:, :, k] = np.eye(n_modes)

    def _run(pickoff: float) -> float:
        state = _keck_like_state(
            n_modes=n_modes,
            u_stack=u_stack,
            wavelengths_um=wavelengths_um,
            positions=np.zeros((n_modes, 2)),
            strehl=0.93,
            piston_opd_nm_total=1.35,
        )
        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": n_modes - 1,
                "separations_mas": (1.0, 10.0),
                "auto_amplitude_servo_residual": True,
                "amp_wfs_pickoff_fraction": pickoff,
                "n_mc_realizations": 0,
            },
            context=_context(tmp_path),
        )
        result = stage.apply(state)
        payload = result.results.components["sensitivity.detection_curve"]
        diag = payload.get("amp_servo_diagnostics") or payload.get(
            "amplitude_servo_residual"
        )
        return float(diag["photon_rate_per_sub_hz"])

    full = _run(1.0)
    half = _run(0.5)
    assert half / full == pytest.approx(0.5, rel=1.0e-6)


def test_detection_curve_amp_servo_uses_simultaneous_science_bands(
    tmp_path: Path,
) -> None:
    """The amplitude servo can use summed J/H/K science-band photons."""

    n_modes = 4
    wavelengths_um = (1.20, 1.25, 1.30)
    u_stack = np.zeros((n_modes, n_modes, len(wavelengths_um)), dtype=np.complex128)
    for k in range(len(wavelengths_um)):
        u_stack[:, :, k] = np.eye(n_modes)

    def _run(bands: tuple[str, ...] = ()) -> float:
        state = _keck_like_state(
            n_modes=n_modes,
            u_stack=u_stack,
            wavelengths_um=wavelengths_um,
            positions=np.zeros((n_modes, 2)),
            strehl=0.93,
            piston_opd_nm_total=1.35,
        )
        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": n_modes - 1,
                "separations_mas": (1.0, 10.0),
                "auto_amplitude_servo_residual": True,
                "simultaneous_science_bands": bands,
                "simultaneous_science_band_transmissions": (
                    (0.985, 0.97, 0.92) if bands else ()
                ),
                "n_mc_realizations": 0,
            },
            context=_context(tmp_path),
        )
        result = stage.apply(state)
        payload = result.results.components["sensitivity.detection_curve"]
        diag = payload.get("amplitude_servo_residual")
        return float(diag["photon_rate_per_sub_hz"])

    single = _run()
    simultaneous = _run(("J", "H", "K"))

    assert simultaneous > single


def test_chip_input_rate_prices_the_active_band_with_its_custom_zero_point() -> None:
    """A custom I band on a 0.70 um grid (nearest letter R) prices the
    amplitude-servo photons with the star's I magnitude, not its R one."""

    from nullsim.physics.photometry import (
        i_band_zero_point_flux_density,
        r_band_zero_point_flux_density,
    )
    from nullsim.pipeline.state import STAR_BAND_MAGNITUDES_COMPONENT
    from nullsim.stages.sensitivity.detection_curve import _chip_input_stellar_rate_hz

    mags = {"R": 9.45, "I": 7.41, "J": 5.357}
    state = _keck_like_state(wavelengths_um=tuple(np.linspace(0.665, 0.735, 8)))
    state = replace(
        state,
        scene=state.scene.add_component(STAR_BAND_MAGNITUDES_COMPONENT, mags),
    )
    own_i = {"center_um": 0.70, "width_um": 0.08, "zero_point_band": "I"}  # spans the grid

    as_i = _chip_input_stellar_rate_hz(
        state,
        DetectionCurve.Params(
            n_bright_ports=1, n_dark_ports=3, simultaneous_science_band_specs=(own_i,)
        ),
    )
    as_r = _chip_input_stellar_rate_hz(
        state, DetectionCurve.Params(n_bright_ports=1, n_dark_ports=3)
    )
    expected = (
        i_band_zero_point_flux_density() * 10 ** (-0.4 * mags["I"])
    ) / (r_band_zero_point_flux_density() * 10 ** (-0.4 * mags["R"]))
    assert as_i / as_r == pytest.approx(expected, rel=1e-9)


def test_detection_curve_planet_coupling_picks_up_obstruction(
    tmp_path: Path,
) -> None:
    """Phase 4: planet coupling reads central_obstruction_ratio from the
    upstream telescope diagnostic, matching the stellar-injection
    convention. The pre-Phase-4 code hardcoded 0.0."""

    n_modes = 4
    wavelengths_um = (1.25,)
    u_stack = np.eye(n_modes, dtype=np.complex128)[:, :, np.newaxis]

    def _run_with_obstruction(epsilon: float) -> float:
        state = _keck_like_state(
            n_modes=n_modes,
            u_stack=u_stack,
            wavelengths_um=wavelengths_um,
            positions=np.zeros((n_modes, 2)),
            strehl=0.93,
            piston_opd_nm_total=1.35,
        )
        geometry = state.geometry.add_component(
            "fixed_aperture",
            {"central_obstruction_ratio": float(epsilon)},
        )
        state = replace(state, geometry=geometry)

        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": n_modes - 1,
                "separations_mas": (1.0, 10.0),
                "apply_strehl_coupling": True,
                "apply_fresnel_injection_loss": False,
                "n_mc_realizations": 0,
            },
            context=_context(tmp_path),
        )
        result = stage.apply(state)
        payload = result.results.components["sensitivity.detection_curve"]
        coupling = float(payload["coupling_per_sub"][0])
        return coupling

    eta_unobstructed = _run_with_obstruction(0.0)
    eta_keck = _run_with_obstruction(0.24)
    # A 24% linear obstruction reduces the Ruilier-Cassaing geometric
    # coupling. At Strehl=0.93 the ratio eta(eps=0.24) / eta(eps=0)
    # comes out to ~0.864 (verified against the physics primitive).
    assert eta_keck < eta_unobstructed
    expected = coupling_efficiency(0.93, 0.24) / coupling_efficiency(0.93, 0.0)
    assert eta_keck / eta_unobstructed == pytest.approx(expected, rel=1e-6)


def test_auto_setpoint_trim_derives_photon_limited_budget(tmp_path: Path) -> None:
    """auto_setpoint_trim sizes dither and held setpoint from the photon budget.

    The stage must reproduce physics.fringe_tracking.photon_limited_setpoint_trim
    evaluated at its own base null (realized + disk) and the detector stellar
    rate, with the equal dither/bias partition of the optimum, and publish the
    derived equivalent OPD terms.
    """
    from nullsim.physics.fringe_tracking import photon_limited_setpoint_trim

    bright_rate_hz = 1.0e8
    state = _state_with_detector_component(bright_rate_hz=bright_rate_hz)
    stage = DetectionCurve(
        params={
            "n_bright_ports": 2,
            "n_dark_ports": 2,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_mc_realizations": 0,
            "auto_setpoint_trim": True,
            "trim_loop_bandwidth_hz": 1.0,
        },
        context=_context(tmp_path),
    )
    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    total_stellar_rate_hz = 2.0 * bright_rate_hz + 2.0 * 2.0e3 + 5.0e2
    base_null = payload["realized_null_depth"] + payload["disk_null_floor"]
    # The stage iterates the trim to a fixed point: its own added leakage
    # feeds back into the 1f lock-in shot-noise floor (review 2026-06-10
    # Issue 27e). Replicate the fixed point here (no staged background in
    # this fixture, so background_null_equiv = 0).
    expected = photon_limited_setpoint_trim(
        stellar_rate_hz=total_stellar_rate_hz,
        dark_floor_null=base_null,
        trim_loop_bandwidth_hz=1.0,
        n_trim_modes=2,  # default: n_dark_ports + n_spectro_ports
        wavelength_m=1.25e-6,
    )
    for _ in range(8):
        next_budget = photon_limited_setpoint_trim(
            stellar_rate_hz=total_stellar_rate_hz,
            dark_floor_null=base_null + expected.total_leakage,
            trim_loop_bandwidth_hz=1.0,
            n_trim_modes=2,
            wavelength_m=1.25e-6,
        )
        delta = abs(next_budget.total_leakage - expected.total_leakage)
        expected = next_budget
        if delta <= 1.0e-3 * max(expected.total_leakage, 1e-30):
            break
    assert payload["auto_setpoint_trim"] is True
    assert payload["n_trim_modes"] == 2
    assert payload["setpoint_dither_leakage"] == pytest.approx(
        expected.dither_leakage, rel=1.0e-9
    )
    assert payload["null_setpoint_leakage"] == pytest.approx(
        expected.bias_leakage, rel=1.0e-9
    )
    assert payload["setpoint_dither_leakage"] == pytest.approx(
        payload["null_setpoint_leakage"], rel=1.0e-9
    )
    assert payload["setpoint_dither_rms_nm"] == pytest.approx(
        expected.dither_rms_nm, rel=1.0e-9
    )
    assert payload["null_setpoint_residual_nm"] == pytest.approx(
        math.sqrt(2.0) * expected.setpoint_residual_nm_per_mode, rel=1.0e-9
    )
    assert payload["effective_null_with_disk"] == pytest.approx(
        base_null + expected.total_leakage, rel=1.0e-6
    )


def test_auto_setpoint_trim_budget_grows_for_fainter_star(tmp_path: Path) -> None:
    """The derived trim budget scales as 1/sqrt(flux): fainter -> bigger leakage."""
    payloads = {}
    for label, rate in (("bright", 1.0e8), ("faint", 1.0e8 / 40.0)):
        state = _state_with_detector_component(bright_rate_hz=rate)
        stage = DetectionCurve(
            params={
                "n_bright_ports": 2,
                "n_dark_ports": 2,
                "separations_mas": (1.0, 10.0, 100.0),
                "n_mc_realizations": 0,
                "auto_setpoint_trim": True,
            },
            context=_context(tmp_path),
        )
        payloads[label] = stage.apply(state).results.components[
            "sensitivity.detection_curve"
        ]
    bright_total = (
        payloads["bright"]["setpoint_dither_leakage"]
        + payloads["bright"]["null_setpoint_leakage"]
    )
    faint_total = (
        payloads["faint"]["setpoint_dither_leakage"]
        + payloads["faint"]["null_setpoint_leakage"]
    )
    assert faint_total > 4.0 * bright_total


def test_auto_setpoint_trim_requires_detector_component(tmp_path: Path) -> None:
    state = _keck_like_state()
    stage = DetectionCurve(
        params={
            "n_bright_ports": 2,
            "n_dark_ports": 2,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_mc_realizations": 0,
            "auto_setpoint_trim": True,
        },
        context=_context(tmp_path),
    )
    with pytest.raises(ValueError, match="auto_setpoint_trim"):
        stage.apply(state)


# --- review 2026-11-07 package B: geometry fallbacks, amplitude bandwidth,
# --- physical stellar rate, newest FT residual, static field factors.


def _primary_then_pupil_modes_state(
    *, mode_diameters_m: np.ndarray | None,
) -> tuple[SimulationState, float, float]:
    """8 m primary component followed by a pupil_modes component (HWO)."""

    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=(1.25,),
        n_apertures=1,
        positions=np.zeros((n_modes, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    primary_area_m2 = math.pi * 4.0 ** 2
    mode_diameter_m = 1.12
    mode_area_m2 = math.pi * (mode_diameter_m / 2.0) ** 2
    pupil_modes: dict[str, object] = {
        "mode_diameter_m": mode_diameter_m,
        "mode_area_m2": mode_area_m2,
    }
    if mode_diameters_m is not None:
        pupil_modes["mode_diameters_m"] = mode_diameters_m
        pupil_modes["mode_areas_m2"] = math.pi * (mode_diameters_m / 2.0) ** 2
    geometry = replace(
        state.geometry,
        diameter_m=8.0,
        area_m2=primary_area_m2,
        components={
            "fixed_aperture": {
                "mode_diameter_m": 8.0,
                "mode_area_m2": primary_area_m2,
                "mode_diameters_m": np.array([8.0]),
                "mode_areas_m2": np.array([primary_area_m2]),
            },
            "pupil_modes": pupil_modes,
        },
    )
    return replace(state, geometry=geometry), mode_diameter_m, mode_area_m2


@pytest.mark.parametrize("with_vectors", [True, False])
def test_detection_curve_takes_pupil_mode_size_not_primary(
    tmp_path: Path, with_vectors: bool,
) -> None:
    """Issue 1: the 8 m primary published first must never size the modes."""

    from nullsim.outputs.plots._chip_field_inputs import mode_areas_m2, mode_diameters_m

    vector = np.array([1.10, 1.12, 1.14, 1.16]) if with_vectors else None
    state, mode_diameter_m, mode_area_m2 = _primary_then_pupil_modes_state(
        mode_diameters_m=vector,
    )
    expected_d = vector if with_vectors else np.full(4, mode_diameter_m)
    expected_a = (
        math.pi * (vector / 2.0) ** 2 if with_vectors else np.full(4, mode_area_m2)
    )
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 3,
            "separations_mas": (1.0,),
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    np.testing.assert_allclose(payload["sub_diameters_m"], expected_d, rtol=1e-15)
    np.testing.assert_allclose(payload["sub_areas_m2"], expected_a, rtol=1e-15)
    # The plot helpers fall back to the same sizes without a sensitivity payload.
    np.testing.assert_allclose(mode_diameters_m(state, 4, None), expected_d, rtol=1e-15)
    if with_vectors:
        np.testing.assert_allclose(mode_areas_m2(state, 4, None), expected_a, rtol=1e-15)


@pytest.mark.parametrize("photon_rate_per_sub_hz", [1.0e6, 1.0e10])
def test_detection_curve_capped_amplitude_residual_carries_open_loop_bandwidth(
    tmp_path: Path, photon_rate_per_sub_hz: float,
) -> None:
    """Issue 5: a residual capped at open loop is open-loop scintillation."""

    from nullsim.physics.scintillation import amplitude_servo_residual_sigma_i

    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        u_stack=np.eye(n_modes, dtype=np.complex128)[:, :, np.newaxis],
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        strehl=0.93,
        piston_opd_nm_total=1.35,
    )
    servo_bandwidth_hz = 5.0e3
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0,),
            "n_realizations_per_azimuth": 0,
            "auto_amplitude_servo_residual": True,
            "auto_amp_servo_bandwidth_hz": servo_bandwidth_hz,
            "auto_amp_servo_photon_rate_per_sub_hz": photon_rate_per_sub_hz,
            "auto_f_piston_hz": 100.0,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    expected = amplitude_servo_residual_sigma_i(
        wavelength_m=1.25e-6,
        sub_diameter_m=float(payload["sub_diameters_m"][0]),
        servo_bandwidth_hz=servo_bandwidth_hz,
        photon_rate_per_sub_hz=photon_rate_per_sub_hz,
    )
    capped = expected.sigma_I_residual >= expected.sigma_I_open
    # 1e6 photons/s leaves the 5 kHz servo photon limited; 1e10 does not.
    assert capped == (photon_rate_per_sub_hz < 1.0e8)
    diagnostics = payload["amplitude_servo_residual"]
    assert diagnostics["injected_amplitude_bandwidth_hz"] == pytest.approx(
        0.5 / expected.tau_scint_s if capped else servo_bandwidth_hz, rel=1e-12,
    )
    assert diagnostics["sigma_I_injected_source"] == (
        "closed_loop_capped_at_open_loop" if capped else "closed_loop_residual"
    )


def test_detection_curve_normalizes_leakage_to_uncapped_stellar_rate(
    tmp_path: Path,
) -> None:
    """Issue 9: saturation is a readout limit; the star sends uncapped photons."""

    state = _state_with_detector_component(
        bright_rate_hz=5.0e4, dark_rate_hz_per_port=2.0e3, spectro_rate_hz=5.0e2,
    )
    components = dict(state.results.components)
    uncapped = np.array([1.0e8, 1.0e8, 2.0e3, 2.0e3, 5.0e2])
    components["detector.mkid"] = {
        **components["detector.mkid"],
        "uncapped_port_rates": uncapped,
    }
    state = replace(state, results=Results(components=components))
    stage = DetectionCurve(
        params={
            "n_bright_ports": 2,
            "n_dark_ports": 2,
            "separations_mas": (1.0, 10.0, 100.0),
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    assert payload["leakage_rate_hz_effective"] == pytest.approx(
        float(payload["effective_null_with_disk"]) * float(np.sum(uncapped))
    )


def test_find_ao_piston_takes_newest_fringe_tracking_residual() -> None:
    """Issue 25: newest wins, as in _find_fringe_tracking_common_split_nm."""

    from nullsim.stages.sensitivity.detection_curve import (
        _find_ao_piston_rms_per_sub_m,
    )

    state = SimulationState.empty({"wavelength_grid_um": (1.25,)})
    budget = OPDBudget(
        components={
            "fringe_tracking.closed_loop_residual": OPDComponent(
                rms_opd_nm=10.0, reduction_stage="ft",
            ),
            "fringe_tracking.closed_loop_residual.second": OPDComponent(
                rms_opd_nm=3.0, reduction_stage="ft",
            ),
        },
    )
    state = replace(state, opd_budget=budget)

    assert _find_ao_piston_rms_per_sub_m(state) == pytest.approx(3.0e-9)


def _hadamard_state_with_static_factor(
    factor: np.ndarray, *, per_pol_arm: bool,
) -> SimulationState:
    """Two modes, bright = sum and dark = difference, at zero baseline."""

    wavelengths_um = (1.20, 1.25, 1.30)
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    u_stack = np.repeat(hadamard[:, :, np.newaxis], len(wavelengths_um), axis=2)
    state = _keck_like_state(
        n_modes=2,
        wavelengths_um=wavelengths_um,
        star_diameter_mas=0.0,
        n_apertures=1,
        u_stack=u_stack,
        positions=np.zeros((2, 2)),
        strehl=1.0,
        piston_opd_nm_total=0.0,
    )
    n_pol = 2 if per_pol_arm else 1
    field = Field(
        amplitudes=np.ones((2, len(wavelengths_um), n_pol), dtype=np.complex128),
        wavelength_grid_um=wavelengths_um,
        components={"upstream": {"static_field_factor": factor}},
    )
    components = dict(state.results.components)
    if per_pol_arm:
        components["chip.kernel_mzi_mesh.test"] = {
            **components["chip.kernel_mzi_mesh.test"],
            "deployment_mode": "per_pol_arm",
            "chip_channel_labels": ("A", "B"),
            "input_phase_correction": np.ones((2, 2), dtype=np.complex128),
            "u_stack_per_arm": np.stack([u_stack, u_stack]),
        }
    return replace(state, field=field, results=Results(components=components))


def _static_factor_payload(tmp_path: Path, state: SimulationState) -> dict:
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0,),
            "include_angular_coupling": False,
            "n_mc_realizations": 0,
        },
        context=_context(tmp_path),
    )
    return stage.apply(state).results.components["sensitivity.detection_curve"]


def test_detection_curve_applies_transport_phase_to_star_and_planet(
    tmp_path: Path,
) -> None:
    """Issue 10: a static phase phi on one input leaks sin^2(phi/2) to the dark port.

    With zero baseline the planet field is the star field, so the planet
    throughput equals the null. A shared chip has no input trim.
    """

    phi_rad = 0.3
    factor = np.ones((2, 3, 1), dtype=np.complex128)
    factor[1] = np.exp(1j * phi_rad)
    payload = _static_factor_payload(
        tmp_path, _hadamard_state_with_static_factor(factor, per_pol_arm=False),
    )

    expected = math.sin(phi_rad / 2.0) ** 2
    assert payload["realized_null_depth"] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(payload["planet_throughputs"], expected, rtol=1e-12)
    assert payload["static_field_factor_sources"] == ("field.upstream",)


def test_detection_curve_per_arm_trim_removes_design_bin_phase_keeps_imbalance(
    tmp_path: Path,
) -> None:
    """Issue 10 / row 47 with a per-arm chip trim.

    The trim cancels each mode's phase at the design bin, so a wavelength-flat
    phase leaks nothing. An amplitude imbalance a on arm A and b on arm B is
    not trimmed: the Hadamard dark port gets (1 - a)^2 / (2 (1 + a^2)) per arm,
    and equal arm powers average the two.
    """

    a, b = 0.9, 0.97
    factor = np.ones((2, 3, 2), dtype=np.complex128)
    factor[1, :, 0] = a * np.exp(0.4j)
    factor[1, :, 1] = b * np.exp(-0.7j)
    payload = _static_factor_payload(
        tmp_path, _hadamard_state_with_static_factor(factor, per_pol_arm=True),
    )

    def null(x: float) -> float:
        return (1.0 - x) ** 2 / (2.0 * (1.0 + x * x))

    expected = 0.5 * (null(a) + null(b))
    assert payload["realized_null_depth"] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(payload["planet_throughputs"], expected, rtol=1e-12)


def test_static_field_factors_map_pre_split_modes_and_reject_mismatch() -> None:
    from nullsim.stages._static_field import static_field_factors as _static_field_factors

    pre_split = np.array([1.0, 1j], dtype=np.complex128)[:, np.newaxis, np.newaxis]
    state = replace(
        SimulationState.empty({"wavelength_grid_um": (1.25,)}),
        field=Field(components={"transport": {"static_field_factor": pre_split}}),
    )
    kwargs = dict(state=state, n_arms=2, n_wl=1, n_chip_modes=4, design_index=None)

    factors, _ = _static_field_factors(
        mode_group_indices=np.array([0, 1, 0, 1], dtype=np.intp), **kwargs,
    )

    assert factors.shape == (2, 1, 4)
    np.testing.assert_allclose(factors[1, 0], [1.0, 1j, 1.0, 1j])
    with pytest.raises(ValueError, match="mode_splitter"):
        _static_field_factors(mode_group_indices=None, **kwargs)


def test_ft_fiber_leg_reads_newest_fringe_tracking_fiber_term() -> None:
    """The per-mode fiber residual and its own loop bandwidth reach the f_eff
    blend; without a fiber term there is no third leg."""

    state = SimulationState.empty({"wavelength_grid_um": (1.25,)})
    off = replace(state, results=Results(components={
        "fringe_tracking.closed_loop": {"f_3db_hz": 2313.0},
    }))
    on = replace(state, results=Results(components={
        "fringe_tracking.closed_loop": {
            "f_3db_hz": 2313.0,
            "fiber_per_mode_residual_nm": 1.73,
            "fiber_per_mode_bandwidth_hz": 174.0,
        },
    }))

    assert _ft_fiber_per_mode_leg(off) is None
    assert _ft_fiber_per_mode_leg(on) == pytest.approx((1.73e-9, 174.0))


def test_fringe_observability_covariance_has_no_ft_fiber_leg(tmp_path: Path) -> None:
    """Review repro: with the observability CRLB covariance (1e-18 I) and a
    published FT fiber residual of 1.73 nm, the fiber variance was subtracted
    from a covariance that never held it, which failed the MC's PSD check.
    That covariance carries no FT fiber term, so there is no fiber leg."""

    n_modes = 4
    state = _keck_like_state(
        n_modes=n_modes,
        wavelengths_um=(1.25,),
        positions=np.zeros((n_modes, 2)),
        piston_opd_nm_total=10.0,
    )
    components = dict(state.results.components)
    components["fringe_tracking.closed_loop"] = {
        "f_3db_hz": 2313.0,
        "fiber_per_mode_residual_nm": 1.73,
        "fiber_per_mode_bandwidth_hz": 174.0,
    }
    components["fringe_observability.pre_sensitivity"] = {
        "n_differential_piston_modes": n_modes - 1,
        "monte_carlo": {"median_residual_rms_nm": 8.0},
        "piston_crlb_covariance_m2": np.eye(n_modes) * (2.0e-9) ** 2,
        "piston_crlb_covariance_finite": True,
    }
    state = replace(state, results=Results(components=components))

    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "separations_mas": (1.0, 10.0),
            "n_azimuths": 2,
            "n_realizations_per_azimuth": 8,
            "ao_piston_residual_source": "fringe_observability",
            "fringe_observability_piston_metric": "linear_monte_carlo_median",
            "fringe_observability_piston_covariance": "crlb",
            "fringe_observability_predictive_gain_variance": 4.0,
            "fringe_observability_piston_floor_nm": 0.5,
            "auto_amplitude_servo_residual": True,
            "auto_amplitude_servo_mode": "open_loop",
            "auto_amp_servo_bandwidth_hz": 5.0e3,
            "auto_amp_servo_photon_rate_per_sub_hz": 1.0e6,
        },
        context=_context(tmp_path),
    )

    payload = stage.apply(state).results.components["sensitivity.detection_curve"]

    np.testing.assert_allclose(
        payload["ao_piston_opd_covariance_m2"], np.eye(n_modes) * 1.0e-18
    )
    diagnostics = payload["effective_systematic_bandwidth_diagnostics"]
    assert "fiber_leakage_variance" not in diagnostics
    assert diagnostics["fiber_leg_model"].startswith("none")


def test_chip_fiber_bandwidth_doubles_for_pure_quadratic_exact_null() -> None:
    """At an exact dark port (d0 == 0, no bias), single-mode Gaussian OU
    leakage ~ x^2 decorrelates at 2 * f_k (#6)."""

    from nullsim.physics.realized_null import RealizedNullResult
    from nullsim.stages.sensitivity.detection_curve import (
        _fiber_effective_bandwidths_from_chip,
    )

    u = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    u_stacks = u[np.newaxis, :, :, np.newaxis]
    f_mode = 7.5
    state = replace(
        SimulationState.empty(),
        results=Results(
            components={
                "fringe_tracking.closed_loop": {
                    "arm_local_fiber_eigenmodes_per_arm": [
                        {
                            "variances_m2": np.array([(20.0e-9) ** 2]),
                            "bandwidths_hz": np.array([f_mode]),
                            "basis": np.array([[1.0], [-1.0]]) / math.sqrt(2.0),
                        }
                    ]
                }
            }
        ),
    )
    dummy_mc = RealizedNullResult(
        mean_null_depth=0.0,
        median_null_depth=0.0,
        std_null_depth=0.0,
        ideal_null_depth=0.0,
        mean_null_depth_kilo=0.0,
        ideal_null_depth_kilo=0.0,
        null_fluctuation_rms=0.0,
        null_instability=0.0,
        n_samples=0,
        n_azimuths=1,
        n_realizations_per_azimuth=0,
    )
    f_eff, f_cross = _fiber_effective_bandwidths_from_chip(
        state=state,
        unitary_stacks=u_stacks,
        unitary_arm_weights=np.array([1.0]),
        stellar_fields_per_arm=[np.array([1.0, 1.0], dtype=np.complex128)],
        dark_indices=np.array([1], dtype=np.intp),
        wavelengths_m=np.array([1.25e-6]),
        wavelength_weights=np.array([1.0]),
        mode_group_indices=None,
        bias_leakage_per_arm=[0.0],
        mc_per_arm=[dummy_mc],
    )
    assert f_eff == pytest.approx(2.0 * f_mode, rel=1.0e-12)
    assert f_cross == pytest.approx(f_mode, rel=1.0e-12)
    # Phase-invariant identity output has zero quadratic/linear leakage variance (#44).
    u_id = np.eye(2, dtype=np.complex128)[np.newaxis, :, :, np.newaxis]
    f_eff_id, f_cross_id = _fiber_effective_bandwidths_from_chip(
        state=state,
        unitary_stacks=u_id,
        unitary_arm_weights=np.array([1.0]),
        stellar_fields_per_arm=[np.array([1.0, 1.0], dtype=np.complex128)],
        dark_indices=np.array([0], dtype=np.intp),
        wavelengths_m=np.array([1.25e-6]),
        wavelength_weights=np.array([1.0]),
        mode_group_indices=None,
        bias_leakage_per_arm=[0.0],
        mc_per_arm=[dummy_mc],
    )
    assert f_eff_id is None
    assert f_cross_id is None


def test_2d_pointing_jitter_matches_between_known_pa_and_pa_averaged_at_origin() -> None:
    """At sep = 0 with 2-D isotropic pointing jitter, known_pa0 and pa_averaged
    matched-filter templates draw from the same 2-D Gaussian and agree (#20)."""

    from nullsim.physics.realized_null import RealizedNullResult
    from nullsim.stages.sensitivity.detection_curve import _matched_filter_diagnostics

    v_b = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    v_d1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    v_d2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    u = np.vstack([v_b, v_d1, v_d2]).astype(np.complex128)
    u_stacks = u[np.newaxis, :, :, np.newaxis]
    angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0])
    positions = 5.0 * np.column_stack([np.cos(angles), np.sin(angles)])
    dummy_mc = RealizedNullResult(
        mean_null_depth=5.0e-4,
        median_null_depth=5.0e-4,
        std_null_depth=0.0,
        ideal_null_depth=0.0,
        mean_null_depth_kilo=5.0e-4,
        ideal_null_depth_kilo=0.0,
        null_fluctuation_rms=0.0,
        null_instability=0.0,
        n_samples=1,
        n_azimuths=1,
        n_realizations_per_azimuth=1,
        mean_dark_power_by_port_wl=np.array([[1.0e-2], [1.0e-1]], dtype=np.float64),
    )
    diag = _matched_filter_diagnostics(
        state=SimulationState.empty(),
        unitary_stacks=u_stacks,
        unitary_arm_weights=np.array([1.0]),
        planet_scales_per_arm=[None],
        piston_covariances_per_arm=[None],
        pointing_jitter_rms_mas=0.5,
        positions_m=positions,
        dark_indices=np.array([1, 2], dtype=np.intp),
        coupling_per_sub=np.ones(3),
        sub_areas_m2=np.ones(3),
        sub_diameters_m=None,
        subaperture_shape="circle",
        sector_bisector_angles_rad=None,
        wavelengths_m=np.array([1.25e-6]),
        wavelength_weights=np.array([1.0]),
        mc_per_arm=[dummy_mc],
        stellar_diameter_rad=0.0,
        disk_floor=0.0,
        bias_leakage_per_arm=[0.0],
        total_stellar_rate_hz=1.0e8,
        n_pa_samples=36,
        separations_mas=(0.0,),
    )
    pa0_gain = float(diag["matched_filter_gain_known_pa0"][0])
    pa_avg_gain = float(diag["matched_filter_gain_pa_averaged"][0])
    assert pa0_gain > 1.05
    assert pa0_gain == pytest.approx(pa_avg_gain, rel=1.0e-4)


def test_chip_fiber_cross_bandwidth_uses_opd_not_doubled_leakage_bw() -> None:
    """At exact null with equal piston/fiber OPD bandwidth f, fiber leakage
    averages at 2f and the mixed piston-fiber cross term averages at f+f=2f,
    not f+2f=3f (#66)."""

    from nullsim.stages.sensitivity.detection_curve import (
        _fiber_effective_bandwidths_from_chip,
    )

    f_bw = 2.0
    u = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    v_diff = np.array([[1.0], [-1.0]], dtype=np.float64) / math.sqrt(2.0)
    state = replace(
        SimulationState.empty(),
        results=SimulationState.empty().results.add_component(
            "fringe_tracking.closed_loop",
            {
                "arm_local_fiber_eigenmodes_per_arm": [
                    {
                        "variances_m2": np.array([(50.0e-9) ** 2], dtype=np.float64),
                        "bandwidths_hz": np.array([f_bw], dtype=np.float64),
                        "basis": v_diff,
                    }
                ]
            },
        ),
    )
    dummy_mc = RealizedNullResult(
        mean_null_depth=1.0e-4,
        median_null_depth=1.0e-4,
        std_null_depth=0.0,
        ideal_null_depth=0.0,
        mean_null_depth_kilo=1.0e-4,
        ideal_null_depth_kilo=0.0,
        null_fluctuation_rms=0.0,
        null_instability=0.0,
        n_samples=1,
        n_azimuths=1,
        n_realizations_per_azimuth=1,
    )
    f_leak, f_cross = _fiber_effective_bandwidths_from_chip(
        state=state,
        unitary_stacks=u[np.newaxis, :, :, np.newaxis],
        unitary_arm_weights=np.array([1.0]),
        stellar_fields_per_arm=[np.ones(2, dtype=np.complex128)],
        dark_indices=np.array([1], dtype=np.intp),
        wavelengths_m=np.array([1.25e-6]),
        wavelength_weights=np.array([1.0]),
        mode_group_indices=None,
        bias_leakage_per_arm=[0.0],
        mc_per_arm=[dummy_mc],
        f_piston_hz=f_bw,
        shared_piston_covariance_m2=(50.0e-9) ** 2 * (v_diff @ v_diff.T),
    )
    assert f_leak == pytest.approx(2.0 * f_bw, rel=1.0e-12)
    assert f_cross == pytest.approx(2.0 * f_bw, rel=1.0e-12)


def test_matched_filter_residual_max_replace_and_downstream_background() -> None:
    """Band-level max matches scalar total (#73), replace is continuous when
    residual equals base (#74), and downstream background recomputation
    matches upstream background (#75)."""

    from nullsim.stages.sensitivity.detection_curve import (
        _matched_filter_diagnostics,
        _recompute_matched_filter_with_background,
    )

    v_b = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    v_d1 = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    v_d2 = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    u = np.vstack([v_b, v_d1, v_d2]).astype(np.complex128)
    u_stacks = np.repeat(u[np.newaxis, :, :, np.newaxis], 2, axis=3)
    angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0])
    positions = 5.0 * np.column_stack([np.cos(angles), np.sin(angles)])
    # Unequal dark ports, bin 0 = 2e-4 total, bin 1 = 0 total -> band avg = 1e-4.
    mc_pw = np.array([[0.2e-4, 0.0], [1.8e-4, 0.0]], dtype=np.float64)
    dummy_mc = RealizedNullResult(
        mean_null_depth=1.0e-4,
        median_null_depth=1.0e-4,
        std_null_depth=0.0,
        ideal_null_depth=0.0,
        mean_null_depth_kilo=1.0e-4,
        ideal_null_depth_kilo=0.0,
        null_fluctuation_rms=0.0,
        null_instability=0.0,
        n_samples=1,
        n_azimuths=1,
        n_realizations_per_azimuth=1,
        mean_dark_power_by_port_wl=mc_pw,
    )
    # #73: residual surface (0, 2e-4) has same band sum 1e-4 -> max must leave base unchanged.
    common_kw = dict(
        unitary_stacks=u_stacks,
        unitary_arm_weights=np.array([1.0]),
        planet_scales_per_arm=[None],
        piston_covariances_per_arm=[None],
        positions_m=positions,
        dark_indices=np.array([1, 2], dtype=np.intp),
        coupling_per_sub=np.ones(3),
        sub_areas_m2=np.ones(3),
        sub_diameters_m=None,
        subaperture_shape="circle",
        sector_bisector_angles_rad=None,
        wavelengths_m=np.array([1.15e-6, 1.35e-6]),
        wavelength_weights=np.array([0.5, 0.5]),
        mc_per_arm=[dummy_mc],
        stellar_diameter_rad=0.0,
        disk_floor=0.0,
        bias_leakage_per_arm=[0.0],
        total_stellar_rate_hz=1.0e8,
        n_pa_samples=36,
        separations_mas=(20.0,),
    )
    bg_state = replace(
        SimulationState.empty(),
        results=SimulationState.empty().results.add_component(
            "background.space_zodi",
            {"background_rate_hz_per_dark_port": 5000.0},
        ),
    )
    base_diag = _matched_filter_diagnostics(state=bg_state, **common_kw)
    max_diag = _matched_filter_diagnostics(
        state=bg_state,
        residual_starlight_applied=True,
        residual_starlight_combine_mode="max",
        residual_starlight_separations_mas=np.array([20.0]),
        residual_starlight_surface=np.array([[0.0, 2.0e-4]]),
        **common_kw,
    )
    assert max_diag["matched_filter_gain_known_pa0"] == pytest.approx(
        base_diag["matched_filter_gain_known_pa0"], rel=1.0e-12
    )

    # #74: replace with residual == base must be continuous with base * (1 + 1e-6).
    rep_eq = _matched_filter_diagnostics(
        state=bg_state,
        residual_starlight_applied=True,
        residual_starlight_combine_mode="replace",
        residual_starlight_separations_mas=np.array([20.0]),
        residual_starlight_profile=np.array([1.0e-4]),
        **common_kw,
    )
    rep_hi = _matched_filter_diagnostics(
        state=bg_state,
        residual_starlight_applied=True,
        residual_starlight_combine_mode="replace",
        residual_starlight_separations_mas=np.array([20.0]),
        residual_starlight_profile=np.array([1.0e-4 * (1.0 + 1.0e-6)]),
        **common_kw,
    )
    assert rep_eq["matched_filter_gain_known_pa0"][0] == pytest.approx(
        rep_hi["matched_filter_gain_known_pa0"][0], rel=1.0e-5
    )

    # #75: running without upstream background warns and downstream recompute matches upstream.
    with pytest.warns(UserWarning, match="no upstream background"):
        no_bg_diag = _matched_filter_diagnostics(state=SimulationState.empty(), **common_kw)
    assert no_bg_diag["matched_filter_background_source"] == "none (no upstream background stage)"
    recomp = _recompute_matched_filter_with_background(
        bg_state, no_bg_diag["_matched_filter_recompute_inputs"],
    )
    assert recomp is not None
    assert recomp["matched_filter_background_source"] == "background.space_zodi"
    assert recomp["matched_filter_gain_known_pa0"] == pytest.approx(
        base_diag["matched_filter_gain_known_pa0"], rel=1.0e-12
    )
    assert recomp["matched_filter_rank1dc_gain_known_pa0"] == pytest.approx(
        base_diag["matched_filter_rank1dc_gain_known_pa0"], rel=1.0e-12
    )

    # Downstream MKID detector recomputation must match upstream MKID detector
    # with active energy redistribution, per-port saturation, chromatic weights,
    # and detector dark counts (#1, #2, #3, #8).
    mkid_payload = {
        "resolving_power_ref": 15.0,
        "lambda_ref_um": 1.25,
        "port_labels": ("bright_0", "dark_0", "dark_1"),
        "uncapped_port_rates": np.array([1.0e8, 200.0, 400.0]),
        "port_rates": np.array([1.0e8, 100.0, 120.0]),
        "pre_energy_response_port_rate_hz_per_wavelength": np.array(
            [[3.0e7, 7.0e7], [60.0, 140.0], [120.0, 280.0]]
        ),
        "dark_rate_hz_per_port": 20.0,
    }
    mkid_state = replace(
        bg_state,
        results=bg_state.results.add_component("detector.mkid", mkid_payload),
    )
    mkid_up = _matched_filter_diagnostics(
        state=mkid_state,
        **(common_kw | {"wavelength_weights": np.array([0.3, 0.7])}),
    )
    with pytest.warns(UserWarning, match="without a positive upstream detector"):
        no_det_diag = _matched_filter_diagnostics(
            state=SimulationState.empty(),
            **(common_kw | {"total_stellar_rate_hz": None}),
        )
    mkid_recomp = _recompute_matched_filter_with_background(
        mkid_state,
        no_det_diag["_matched_filter_recompute_inputs"],
        total_stellar_rate_hz=1.0e8,
    )
    assert mkid_up["matched_filter_mkid_binned"] is True
    assert mkid_recomp is not None
    assert mkid_recomp["matched_filter_mkid_binned"] is True
    assert mkid_recomp["matched_filter_gain_known_pa0"] != pytest.approx(
        base_diag["matched_filter_gain_known_pa0"], rel=1.0e-3
    )
    assert mkid_recomp["matched_filter_gain_known_pa0"] == pytest.approx(
        mkid_up["matched_filter_gain_known_pa0"], rel=1.0e-12
    )
    assert mkid_recomp["matched_filter_rank1dc_gain_known_pa0"] == pytest.approx(
        mkid_up["matched_filter_rank1dc_gain_known_pa0"], rel=1.0e-12
    )


def _dual_arm_trim_state(*, n_pol: int, per_pol_arm: bool = False) -> SimulationState:
    """Detector-rate fixture with the same total photons over ``n_pol`` arms."""

    state = _state_with_detector_component()
    wavelengths_um = tuple(state.field.wavelength_grid_um)
    amplitudes = np.ones((4, len(wavelengths_um), n_pol), dtype=np.complex128)
    state = replace(
        state,
        field=Field(
            amplitudes=amplitudes / math.sqrt(n_pol),
            wavelength_grid_um=wavelengths_um,
        ),
    )
    components = dict(state.results.components)
    detector = dict(components["detector.mkid"])
    if n_pol == 2:
        # Mode-major, arm-fastest port axis, as detector.mkid publishes it.
        detector["port_rates"] = np.repeat(detector["port_rates"] / 2.0, 2)
        detector["port_labels"] = tuple(
            f"{label}_{arm}" for label in detector["port_labels"] for arm in ("A", "B")
        )
        detector["n_pol_arms"] = 2
    components["detector.mkid"] = detector
    if per_pol_arm:
        chip = components["chip.kernel_mzi_mesh.test"]
        components["chip.kernel_mzi_mesh.test"] = {
            **chip,
            "deployment_mode": "per_pol_arm",
            "chip_channel_labels": ("A", "B"),
            "input_phase_correction": np.ones((4, 2), dtype=np.complex128),
            "u_stack_per_arm": np.stack([chip["u_stack"], chip["u_stack"]]),
        }
    return replace(state, results=Results(components=components))


def _trim_payload(tmp_path: Path, state: SimulationState, **params: object) -> dict:
    stage = DetectionCurve(
        params={
            "n_bright_ports": 2,
            "n_dark_ports": 2,
            "separations_mas": (1.0, 10.0),
            "n_mc_realizations": 0,
            "auto_setpoint_trim": True,
            "trim_loop_bandwidth_hz": 1.0,
            **params,
        },
        context=_context(tmp_path),
    )
    return stage.apply(state).results.components["sensitivity.detection_curve"]


def _trim_leakage(payload: dict) -> float:
    return payload["null_setpoint_leakage"] + payload["setpoint_dither_leakage"]


def test_shared_chip_dual_pol_trim_pools_photons_like_single_pol(tmp_path: Path) -> None:
    """One shared chip carrying both polarizations has one trim lock-in that
    sees all the photons, so its trim leakage matches the single-polarization
    chip with the same total flux. Splitting it into two independent half-rate
    trims costs about sqrt(2) (G1 review, 2026-12-03)."""

    single = _trim_payload(tmp_path, _dual_arm_trim_state(n_pol=1))
    shared = _trim_payload(tmp_path, _dual_arm_trim_state(n_pol=2))
    split = _trim_payload(
        tmp_path, _dual_arm_trim_state(n_pol=2), trim_shared_arms=False,
    )

    assert _trim_leakage(single) == pytest.approx(1.4143e-4, rel=1.0e-3)
    assert shared["trim_shared_arms"] is True
    assert _trim_leakage(shared) == pytest.approx(_trim_leakage(single), rel=1.0e-12)
    assert _trim_leakage(split) == pytest.approx(2.0002e-4, rel=1.0e-3)


def test_per_pol_arm_chips_keep_independent_trims(tmp_path: Path) -> None:
    """KILO deploys one chip per PBS arm, each with its own trim: the default
    must stay the per-arm (half-rate) lock-in."""

    payload = _trim_payload(
        tmp_path, _dual_arm_trim_state(n_pol=2, per_pol_arm=True),
    )
    assert payload["trim_shared_arms"] is False
    assert _trim_leakage(payload) == pytest.approx(2.0002e-4, rel=1.0e-3)


def _identical_two_arm_state(
    *, per_pol_arm: bool, piston_opd_nm: float,
) -> SimulationState:
    """Two identical polarization arms on a zero-baseline 2-mode nuller."""

    wavelengths_um = (1.20, 1.25, 1.30)
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    u_stack = np.repeat(hadamard[:, :, np.newaxis], len(wavelengths_um), axis=2)
    state = _keck_like_state(
        n_modes=2,
        wavelengths_um=wavelengths_um,
        star_diameter_mas=0.0,
        n_apertures=1,
        u_stack=u_stack,
        positions=np.zeros((2, 2)),
        strehl=1.0,
        piston_opd_nm_total=piston_opd_nm,
    )
    field = Field(
        amplitudes=np.ones((2, len(wavelengths_um), 2), dtype=np.complex128) / math.sqrt(2.0),
        wavelength_grid_um=wavelengths_um,
    )
    components = dict(state.results.components)
    if per_pol_arm:
        components["chip.kernel_mzi_mesh.test"] = {
            **components["chip.kernel_mzi_mesh.test"],
            "deployment_mode": "per_pol_arm",
            "chip_channel_labels": ("A", "B"),
            "input_phase_correction": np.ones((2, 2), dtype=np.complex128),
            "u_stack_per_arm": np.stack([u_stack, u_stack]),
        }
    return replace(state, field=field, results=Results(components=components))


def _arm_leakage_correlation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    state: SimulationState,
    **params: object,
) -> float:
    """Correlation of the two arms' leakage draws in the main realized-null MC."""

    from nullsim.stages.sensitivity import detection_curve as dc_module

    calls: list[RealizedNullResult] = []
    real_mc = dc_module.realized_null_depth_mc

    def spy(**kwargs: object) -> RealizedNullResult:
        result = real_mc(**kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(dc_module, "realized_null_depth_mc", spy)
    DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0,),
            "include_angular_coupling": False,
            "n_mc_realizations": 400,
            **params,
        },
        context=_context(tmp_path),
    ).apply(state)
    arm_a, arm_b = calls[0], calls[1]
    assert arm_a.samples_by_wavelength is not None
    assert arm_b.samples_by_wavelength is not None
    return float(np.corrcoef(
        arm_a.samples_by_wavelength.ravel(), arm_b.samples_by_wavelength.ravel(),
    )[0, 1])


@pytest.mark.parametrize("mc_seed", [0, None])
def test_shared_piston_is_common_to_both_arms_for_any_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mc_seed: int | None,
) -> None:
    """Atmospheric piston is upstream of the PBS: identical arms with only that
    noise must leak identically, including with mc_seed = None (G1 review)."""

    state = _identical_two_arm_state(per_pol_arm=True, piston_opd_nm=20.0)
    corr = _arm_leakage_correlation(monkeypatch, tmp_path, state, mc_seed=mc_seed)
    assert corr == pytest.approx(1.0, abs=1.0e-12)


@pytest.mark.parametrize(("per_pol_arm", "common"), [(False, True), (True, False)])
def test_arm_local_fiber_draws_follow_chip_deployment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, per_pol_arm: bool, common: bool,
) -> None:
    """A shared chip rides one fiber set (common arm-local draws); per-PBS-arm
    chips have their own fibers (independent draws)."""

    state = _identical_two_arm_state(per_pol_arm=per_pol_arm, piston_opd_nm=0.0)
    corr = _arm_leakage_correlation(
        monkeypatch, tmp_path, state, fiber_phase_noise_rms_rad=0.05,
    )
    if common:
        assert corr == pytest.approx(1.0, abs=1.0e-12)
    else:
        assert abs(corr) < 0.3


def test_static_fraction_is_share_of_total_systematic_variance(tmp_path: Path) -> None:
    """Without the leg split (auto_amplitude_servo_residual = false) the
    published static fraction must be the static share of the whole null
    fluctuation variance: adding independent fast noise leaves the static
    variance (fraction x null_fluctuation_rms^2) unchanged (G1 review: the
    piston-only share was applied to the total)."""

    state = _ft_state_with_common_mode(
        n_modes=4,
        u_stack=_two_telescope_nulling_unitary(),
        iid_per_mode_nm=5.0,
        common_differential_nm=30.0,
        opd_budget_scalar_nm=math.sqrt(5.0**2 + 30.0**2),
    )
    components = dict(state.results.components)
    components["fringe_tracking.closed_loop"] = {
        **components["fringe_tracking.closed_loop"],
        # Open-loop tracker with a 0 Hz vibration line: half the common OPD
        # variance is static, the rest averages at 50 Hz.
        "effective_common_bandwidth_hz": 0.0,
        "effective_common_fast_bandwidth_hz": 50.0,
        "effective_common_opd_static_variance_fraction": 0.5,
    }
    state = replace(state, results=Results(components=components))

    def payload(fiber_phase_noise_rms_rad: float) -> dict:
        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": 3,
                "separations_mas": (1.0, 10.0),
                "n_mc_realizations": 4000,
                "mc_seed": 0,
                "auto_amplitude_servo_residual": False,
                "fiber_phase_noise_rms_rad": fiber_phase_noise_rms_rad,
            },
            context=_context(tmp_path),
        )
        return stage.apply(state).results.components["sensitivity.detection_curve"]

    piston_only = payload(0.0)
    with_fast = payload(0.2)
    frac_p = piston_only["systematic_static_variance_fraction"]
    frac_f = with_fast["systematic_static_variance_fraction"]
    assert 0.0 < frac_f < frac_p < 1.0
    assert with_fast["null_fluctuation_rms"] > 2.0 * piston_only["null_fluctuation_rms"]
    assert frac_f * with_fast["null_fluctuation_rms"] ** 2 == pytest.approx(
        frac_p * piston_only["null_fluctuation_rms"] ** 2, rel=1.0e-9,
    )


def _disk_floor_state(*, star_diameter_mas: float) -> SimulationState:
    """Two Keck-like telescopes on a telescope-differential nuller."""

    return _keck_like_state(
        n_modes=4,
        u_stack=_two_telescope_nulling_unitary(),
        wavelengths_um=(1.25,),
        star_diameter_mas=star_diameter_mas,
        piston_opd_nm_total=0.0,
    )


def _disk_floor_payload(
    tmp_path: Path, star_diameter_mas: float, **params: object,
) -> dict:
    stage = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 3,
            "separations_mas": (1.0, 10.0),
            "include_angular_coupling": False,
            "n_mc_realizations": 0,
            "disk_floor_diameter_min_mas": 0.5,
            "disk_floor_diameter_max_mas": 8.0,
            "n_disk_floor_diameters": 5,
            **params,
        },
        context=_context(tmp_path),
    )
    state = _disk_floor_state(star_diameter_mas=star_diameter_mas)
    return stage.apply(state).results.components["sensitivity.detection_curve"]


@pytest.mark.parametrize("jitter_mas", [0.0, 0.3])
def test_disk_floor_vs_diameter_matches_the_stage_floor_for_each_diameter(
    tmp_path: Path, jitter_mas: float,
) -> None:
    """The published curve is the stage's disk_null_floor for a star of each
    diameter: exact at the scene diameter, and equal to a fresh run whose
    scene star has another grid diameter (including the point source)."""

    scene_mas = 1.7
    payload = _disk_floor_payload(tmp_path, scene_mas, pointing_jitter_rms_mas=jitter_mas)
    diameters = np.asarray(payload["disk_floor_diameters_mas"])
    floors = np.asarray(payload["disk_null_floor_vs_diameter"])

    assert diameters.shape == floors.shape == (7,)
    assert diameters[0] == 0.0
    assert np.all(np.diff(diameters) > 0.0)
    scene_index = int(np.flatnonzero(diameters == scene_mas)[0])
    assert floors[scene_index] == payload["disk_null_floor"]
    assert floors[-1] > floors[scene_index] > 0.0

    for index in (0, len(diameters) - 1):
        other = _disk_floor_payload(
            tmp_path, float(diameters[index]), pointing_jitter_rms_mas=jitter_mas,
        )
        assert floors[index] == pytest.approx(other["disk_null_floor"], rel=1.0e-12, abs=0.0)
    if jitter_mas == 0.0:
        assert floors[0] == 0.0
    else:
        # An unresolved star still leaks through pointing jitter.
        assert floors[0] > 0.0


def _shared_trim_static_state(n_pol: int) -> SimulationState:
    state = _ft_state_with_common_mode(
        n_modes=4,
        u_stack=_two_telescope_nulling_unitary(),
        iid_per_mode_nm=5.0,
        common_differential_nm=30.0,
        opd_budget_scalar_nm=math.sqrt(5.0**2 + 30.0**2),
    )
    components = dict(state.results.components)
    components["fringe_tracking.closed_loop"] = {
        **components["fringe_tracking.closed_loop"],
        "effective_common_bandwidth_hz": 0.0,
        "effective_common_fast_bandwidth_hz": 50.0,
        "effective_common_opd_static_variance_fraction": 0.5,
    }
    field = Field(
        amplitudes=np.ones((4, 1, n_pol), dtype=np.complex128) / math.sqrt(n_pol),
        wavelength_grid_um=(1.25,),
    )
    return replace(state, field=field, results=Results(components=components))


def test_shared_trim_static_fraction_matches_single_arm(tmp_path: Path) -> None:
    """Two identical half-power arms on one shared chip with one trim actuator
    are the single-arm instrument: same fluctuation and same static fraction
    (Codex round 2 item 8: the helper summed squared arm weights)."""

    def payload(n_pol: int) -> dict:
        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": 3,
                "separations_mas": (1.0, 10.0),
                "n_mc_realizations": 2000,
                "mc_seed": 0,
                "null_setpoint_residual_nm": 15.0,
            },
            context=_context(tmp_path),
        )
        state = _shared_trim_static_state(n_pol)
        return stage.apply(state).results.components["sensitivity.detection_curve"]

    one, two = payload(1), payload(2)
    assert two["trim_shared_arms"] is True
    assert two["null_fluctuation_rms"] == pytest.approx(one["null_fluctuation_rms"], rel=1.0e-9)
    frac_one = one["systematic_static_variance_fraction"]
    assert 0.0 < frac_one < 1.0
    assert two["systematic_static_variance_fraction"] == pytest.approx(frac_one, rel=1.0e-9)


def test_shared_trim_fiber_bandwidth_matches_single_arm() -> None:
    """Fiber bandwidth with a common fiber set and one trim actuator: two
    identical half-weight arms equal one arm (Codex round 2 item 8)."""

    from nullsim.stages.sensitivity.detection_curve import (
        _fiber_effective_bandwidths_from_chip,
        _ideal_realized_null_for_stack,
    )

    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
    u = hadamard[:, :, np.newaxis]
    # A static phase error leaves a linear leak, so the trim bias term is live.
    field = np.array([1.0, np.exp(0.05j)], dtype=np.complex128)
    arm = _ideal_realized_null_for_stack(
        u_stack=u,
        stellar_field=field,
        dark_indices=np.array([1], dtype=np.intp),
        wavelength_weights=np.array([1.0]),
        return_per_port_power=True,
    )
    eigenmodes = {
        "variances_m2": np.array([(20.0e-9) ** 2, (10.0e-9) ** 2]),
        "bandwidths_hz": np.array([5.0, 40.0]),
        "basis": np.eye(2),
    }

    def f_leak(n_arms: int) -> float | None:
        state = replace(
            SimulationState.empty(),
            results=SimulationState.empty().results.add_component(
                "fringe_tracking.closed_loop",
                {"arm_local_fiber_eigenmodes_per_arm": [eigenmodes] * n_arms},
            ),
        )
        result, _ = _fiber_effective_bandwidths_from_chip(
            state=state,
            unitary_stacks=np.repeat(u[np.newaxis], n_arms, axis=0),
            unitary_arm_weights=np.full(n_arms, 1.0 / n_arms),
            stellar_fields_per_arm=[field] * n_arms,
            dark_indices=np.array([1], dtype=np.intp),
            wavelengths_m=np.array([1.25e-6]),
            wavelength_weights=np.array([1.0]),
            mode_group_indices=None,
            bias_leakage_per_arm=[1.0e-4] * n_arms,
            mc_per_arm=[arm] * n_arms,
            fibers_common_across_arms=True,
            trim_shared_arms=True,
        )
        return result

    one, two = f_leak(1), f_leak(2)
    assert one is not None and 5.0 < one < 80.0
    assert two == pytest.approx(one, rel=1.0e-12)


def _shared_chip_fiber_state(*, per_arm_covariances: tuple[float, float]) -> SimulationState:
    state = _shared_trim_static_state(2)
    components = dict(state.results.components)
    components["fringe_tracking.closed_loop"] = {
        **components["fringe_tracking.closed_loop"],
        "fiber_per_mode_residual_nm": 3.0,
        "fiber_per_mode_bandwidth_hz": 20.0,
        "arm_local_fiber_covariance_m2": np.eye(4) * (3.0e-9) ** 2,
        "arm_local_fiber_covariance_m2_per_arm": np.stack([
            np.eye(4) * (scale * 3.0e-9) ** 2 for scale in per_arm_covariances
        ]),
    }
    return replace(state, results=Results(components=components))


def test_shared_chip_rejects_per_arm_fiber_covariances(tmp_path: Path) -> None:
    """A shared chip rides one fiber set; unequal per-arm fiber covariances
    from the tracker have no single shared-fiber reading (Codex item 10)."""

    def run(per_arm: tuple[float, float]) -> dict:
        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": 3,
                "separations_mas": (1.0, 10.0),
                "n_mc_realizations": 200,
                "mc_seed": 0,
                "ao_piston_residual_source": "opd_budget",
            },
            context=_context(tmp_path),
        )
        state = _shared_chip_fiber_state(per_arm_covariances=per_arm)
        return stage.apply(state).results.components["sensitivity.detection_curve"]

    payload = run((1.0, 1.0))
    assert payload["arm_local_fibers_common"] is True
    with pytest.raises(ValueError, match="one fiber set"):
        run((1.0, 1.2))


def test_none_seed_is_drawn_from_the_stage_rng(tmp_path: Path) -> None:
    """mc_seed = None draws its seed from context.rng: reproducible for a given
    RNG identity, and the instance's cache key includes that identity."""

    def run(rng_seed: int) -> tuple[DetectionCurve, dict]:
        context = replace(_context(tmp_path), rng=np.random.default_rng(rng_seed))
        stage = DetectionCurve(
            params={
                "n_bright_ports": 1,
                "n_dark_ports": 1,
                "separations_mas": (1.0,),
                "include_angular_coupling": False,
                "n_mc_realizations": 100,
                "mc_seed": None,
            },
            context=context,
        )
        state = _identical_two_arm_state(per_pol_arm=True, piston_opd_nm=20.0)
        return stage, stage.apply(state).results.components["sensitivity.detection_curve"]

    stage_a, first = run(7)
    _, again = run(7)
    _, other = run(8)
    assert stage_a.uses_rng is True
    assert first["mc_seed"] is None
    assert first["mc_seed_resolved"] == again["mc_seed_resolved"]
    assert first["null_fluctuation_rms"] == again["null_fluctuation_rms"]
    assert other["mc_seed_resolved"] != first["mc_seed_resolved"]


@pytest.mark.parametrize("per_pol_arm", [False, True])
def test_mc_draw_identity_keys_follow_deployment(tmp_path: Path, per_pol_arm: bool) -> None:
    """Downstream stages reproduce the arm draws from these keys."""

    payload = DetectionCurve(
        params={
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "separations_mas": (1.0,),
            "include_angular_coupling": False,
            "n_mc_realizations": 10,
            "mc_seed": 5,
        },
        context=_context(tmp_path),
    ).apply(
        _identical_two_arm_state(per_pol_arm=per_pol_arm, piston_opd_nm=10.0)
    ).results.components["sensitivity.detection_curve"]
    assert payload["mc_seed_resolved"] == 5
    assert payload["arm_local_fibers_common"] is (not per_pol_arm)
    seeds = payload["mc_arm_local_seeds"]
    assert len(seeds) == 2
    assert (seeds[0] == seeds[1]) is (not per_pol_arm)


def test_disk_floor_quadrature_converges_for_large_diameters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A 50 mas disk spans many fringe periods of an 87 m baseline; the radial
    quadrature must still match a dense one there."""

    from nullsim.physics.stellar_disk import disk_radial_quadrature
    from nullsim.stages.sensitivity import detection_curve as dc_module

    grid = {"disk_floor_diameter_min_mas": 1.0, "disk_floor_diameter_max_mas": 50.0}
    adaptive = _disk_floor_payload(tmp_path, 1.0, **grid)
    monkeypatch.setattr(
        dc_module,
        "disk_radial_quadrature",
        lambda diameter_rad, n_nodes=16: disk_radial_quadrature(diameter_rad, 128),
    )
    dense = _disk_floor_payload(tmp_path, 1.0, **grid)
    np.testing.assert_allclose(
        adaptive["disk_null_floor_vs_diameter"],
        dense["disk_null_floor_vs_diameter"],
        rtol=1.0e-8,
        atol=0.0,
    )


def test_legacy_leakage_static_share_converts_to_opd_share() -> None:
    """closed_loop publishes the leakage static share as the square of the OPD
    share; a payload with only the legacy key must give its square root, and
    the OPD key wins when both are present."""

    from nullsim.stages.sensitivity.detection_curve import _ft_published_common_bw_split

    def split(payload: dict) -> tuple[float | None, float | None, float]:
        state = replace(
            SimulationState.empty(),
            results=SimulationState.empty().results.add_component(
                "fringe_tracking.closed_loop",
                {
                    "effective_common_bandwidth_hz": 0.0,
                    "effective_common_fast_bandwidth_hz": 50.0,
                    **payload,
                },
            ),
        )
        return _ft_published_common_bw_split(state)

    assert split({"effective_common_static_variance_fraction": 0.25}) == (0.0, 50.0, 0.5)
    assert split({
        "effective_common_static_variance_fraction": 0.25,
        "effective_common_opd_static_variance_fraction": 0.3,
    })[2] == 0.3


def test_causal_wiener_rejects_a_temporal_sample_time_override() -> None:
    """Only the exposure that produced the CRLB belongs in N = 2 C T."""

    from nullsim.stages.sensitivity.detection_curve import _causal_wiener_covariance_m2

    with pytest.raises(ValueError, match="does not apply to causal_wiener"):
        _causal_wiener_covariance_m2(
            state=None,
            payload={"frame_time_s": 0.05},
            covariance_m2=np.eye(3),
            temporal_sample_time_s=5.0e-5,
            stage_name="test",
        )
