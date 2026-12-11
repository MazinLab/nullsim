"""Tests for known-position characterization physics helpers."""

from __future__ import annotations

import numpy as np
import pytest

from nullsim.physics.characterization import (
    _candidate_selection_key,
    _snr_proxy,
    build_unitary_from_params,
    build_unitary_stack_from_params,
    disk_sample_stellar_stack,
    mode_piston_opd_covariance_m2,
    optimize_characterization,
    piston_averaged_port_power,
    spectro_disk_leak,
    spectro_disk_leak_from_stack,
)
from nullsim.physics.characterization_torch import (
    _quantize_native_params,
    _spectro_row_space_canonical_start,
    _systematic_snr_proxy_numpy,
)
from nullsim.physics.fringe_observability import differential_piston_basis


def test_candidate_selection_key_prioritizes_feasibility_then_null_margin() -> None:
    feasible = _candidate_selection_key(
        objective_value=10.0,
        constraint_margin=0.0,
        feasibility_tol=1.0e-8,
    )
    infeasible_high_snr = _candidate_selection_key(
        objective_value=-100.0,
        constraint_margin=-1.0e-3,
        feasibility_tol=1.0e-8,
    )
    infeasible_lower_snr = _candidate_selection_key(
        objective_value=100.0,
        constraint_margin=-1.0e-6,
        feasibility_tol=1.0e-8,
    )

    assert feasible < infeasible_lower_snr
    assert infeasible_lower_snr < infeasible_high_snr


def test_disk_sample_stellar_stack_adds_real_imag_disk_rows() -> None:
    positions = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    base = np.ones(3, dtype=np.float64)
    diameters = np.ones(3, dtype=np.float64)

    stack = disk_sample_stellar_stack(
        positions_m=positions,
        base_amplitudes=base,
        wavelength_m=1.25e-6,
        sub_diameters_m=diameters,
        stellar_radius_rad=0.5 / 206265e3,
        n_rings=2,
        n_azimuths=3,
        kernel_order=0,
    )

    assert stack.shape[0] > 1
    assert stack.shape[1] == 3
    norms = np.linalg.norm(stack, axis=1)
    np.testing.assert_allclose(norms, norms[0], rtol=1e-12)


def test_spectro_disk_leak_zero_for_unresolved_star() -> None:
    unitary = np.eye(2, dtype=np.complex128)
    leak = spectro_disk_leak(
        unitary=unitary,
        positions_m=np.zeros((2, 2)),
        base_amplitudes=np.ones(2),
        spectro_port_indices=np.array([1], dtype=np.intp),
        wavelength_m=1.25e-6,
        sub_diameters_m=np.ones(2),
        stellar_radius_mas=0.0,
    )
    assert leak == 0.0


def test_spectro_disk_leak_from_stack_uses_deployed_wavelength_slices() -> None:
    identity = np.eye(2, dtype=np.complex128)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    stack = np.stack((identity, swap), axis=2)
    positions = np.array([[0.0, 0.0], [6.0, 0.0]], dtype=np.float64)
    base = np.ones(2, dtype=np.float64)
    diameters = np.ones(2, dtype=np.float64)
    wavelengths = np.array([1.2e-6, 1.3e-6], dtype=np.float64)

    _, per_wl = spectro_disk_leak_from_stack(
        u_stack=stack,
        positions_m=positions,
        base_amplitudes=base,
        spectro_port_indices=np.array([1], dtype=np.intp),
        wavelengths_m=wavelengths,
        sub_diameters_m=diameters,
        stellar_radius_mas=0.5,
        n_radial=21,
        n_pa=6,
    )

    expected = [
        spectro_disk_leak(
            unitary=stack[:, :, index],
            positions_m=positions,
            base_amplitudes=base,
            spectro_port_indices=np.array([1], dtype=np.intp),
            wavelength_m=float(wavelength),
            sub_diameters_m=diameters,
            stellar_radius_mas=0.5,
            n_radial=21,
            n_pa=6,
        )
        for index, wavelength in enumerate(wavelengths)
    ]
    np.testing.assert_allclose(per_wl, expected, rtol=0.0, atol=0.0)


def test_snr_proxy_saturates_at_null_floor() -> None:
    # Leak below the configured floor is worthless at deployment (the
    # realized piston floor dominates), so the optimizer reward must
    # saturate there: an unbounded sqrt reward traded planet throughput
    # for un-cashable null depth (2026-06-10 follow-up).
    floor_proxy = _snr_proxy(
        planet_throughput=0.1,
        stellar_leak=1.0e-6,
        null_floor=1.0e-6,
    )
    deeper_proxy = _snr_proxy(
        planet_throughput=0.1,
        stellar_leak=1.0e-8,
        null_floor=1.0e-6,
    )
    leaky_proxy = _snr_proxy(
        planet_throughput=0.1,
        stellar_leak=1.0e-4,
        null_floor=1.0e-6,
    )

    assert floor_proxy == pytest.approx(0.1)
    assert deeper_proxy == pytest.approx(floor_proxy)
    assert leaky_proxy < floor_proxy


def test_torch_snr_proxy_matches_numpy_saturation() -> None:
    torch = pytest.importorskip("torch")
    from nullsim.physics.characterization_torch import _t_snr_proxy

    for leak in (1.0e-8, 1.0e-6, 1.0e-4):
        torch_value = float(
            _t_snr_proxy(
                torch.tensor(0.1, dtype=torch.float64),
                torch.tensor(leak, dtype=torch.float64),
                1.0e-6,
                torch_mod=torch,
            )
        )
        numpy_value = _snr_proxy(
            planet_throughput=0.1,
            stellar_leak=leak,
            null_floor=1.0e-6,
        )
        assert torch_value == pytest.approx(numpy_value)


def test_systematic_snr_proxy_clamps_at_null_floor() -> None:
    at_floor = _systematic_snr_proxy_numpy(
        planet_throughput=0.1,
        stellar_leak=1.0e-6,
        null_floor=1.0e-6,
    )
    deeper = _systematic_snr_proxy_numpy(
        planet_throughput=0.1,
        stellar_leak=1.0e-8,
        null_floor=1.0e-6,
    )
    leaky = _systematic_snr_proxy_numpy(
        planet_throughput=0.1,
        stellar_leak=1.0e-4,
        null_floor=1.0e-6,
    )

    assert deeper == pytest.approx(at_floor)
    assert leaky < at_floor


def test_torch_native_quantization_preserves_fixed_path_phase_wraps() -> None:
    raw = np.array([-0.1, 0.0, 2.0 * np.pi + 0.1, 17.0 * np.pi], dtype=np.float64)

    quantized = _quantize_native_params(raw, dac_bits=20)

    assert quantized[0] < 0.0
    assert quantized[2] > 2.0 * np.pi
    assert quantized[3] > 2.0 * np.pi
    np.testing.assert_allclose(quantized, raw, atol=2.0 * np.pi / (1 << 20))


def test_spectro_row_space_start_nulls_star_and_routes_planet() -> None:
    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)

    params = _spectro_row_space_canonical_start(
        n_modes=2,
        spectro_idx=np.array([1], dtype=np.intp),
        bright_idx=np.array([], dtype=np.intp),
        stellar_fields=(star,),
        planet_fields=(planet,),
        stellar_weights=None,
        planet_weights=None,
        initial_params=None,
        build_unitary_from_params=build_unitary_from_params,
    )

    assert params is not None
    unitary = build_unitary_from_params(params, 2)
    star_out = unitary @ star
    planet_out = unitary @ planet
    assert float(np.abs(star_out[1]) ** 2) < 1.0e-12
    assert float(np.abs(planet_out[1]) ** 2) > 0.99


def test_optimize_characterization_returns_feasible_two_mode_solution() -> None:
    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)

    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=2,
        dark_port_indices=np.array([], dtype=np.intp),
        spectro_port_indices=np.array([1], dtype=np.intp),
        bright_port_indices=np.array([0], dtype=np.intp),
        null_floor=1.0e-4,
        n_restarts=4,
        seed=3,
        max_iter=300,
        backend="scipy",
    )

    assert result.spectro_null_depth < 1.01e-4
    assert result.spectro_throughput > 0.5
    assert result.n_restarts_completed >= 1


def test_optimize_characterization_torch_parallel_restarts_complete() -> None:
    pytest.importorskip("torch")

    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)

    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=2,
        dark_port_indices=np.array([], dtype=np.intp),
        spectro_port_indices=np.array([1], dtype=np.intp),
        bright_port_indices=np.array([0], dtype=np.intp),
        null_floor=1.0e-4,
        n_restarts=2,
        seed=3,
        max_iter=2,
        backend="torch",
        enforce_null_constraint=False,
        n_workers=2,
        wl_design_m=1.0e-6,
    )

    assert result.n_restarts_completed >= 2
    assert np.all(np.isfinite(result.params))


def test_optimize_characterization_uses_selection_grid_for_restart_choice() -> None:
    design_star = np.array([1.0, 0.0], dtype=np.complex128)
    design_planet = np.array([0.0, 1.0], dtype=np.complex128)
    full_band_star = np.array([0.0, 1.0], dtype=np.complex128)
    full_band_planet = np.array([1.0, 0.0], dtype=np.complex128)
    identity_params = np.zeros(4, dtype=np.float64)
    swap_params = np.array([np.pi / 2.0, 0.0, 0.0, 0.0], dtype=np.float64)

    result = optimize_characterization(
        stellar_field=design_star,
        planet_field=design_planet,
        n_modes=2,
        dark_port_indices=np.array([], dtype=np.intp),
        spectro_port_indices=np.array([1], dtype=np.intp),
        bright_port_indices=np.array([0], dtype=np.intp),
        null_floor=1.0e-4,
        n_restarts=0,
        seed=3,
        max_iter=1,
        backend="scipy",
        initial_params=(identity_params, swap_params),
        throughput_weight=0.0,
        bright_weight=0.0,
        snr_proxy_weight=0.0,
        enforce_null_constraint=False,
        wl_design_m=1.0e-6,
        selection_wavelengths_m=np.array([1.0e-6], dtype=np.float64),
        selection_stellar_fields_per_wl=(full_band_star,),
        selection_planet_fields_per_wl=(full_band_planet,),
        selection_stellar_weights_per_wl=np.array([1.0], dtype=np.float64),
        selection_planet_weights_per_wl=np.array([1.0], dtype=np.float64),
    )

    assert result.n_restarts_completed == 2
    np.testing.assert_allclose(result.params, swap_params, atol=1.0e-9)


def test_optimize_characterization_can_regularize_tracker_observability() -> None:
    pytest.importorskip("torch")

    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)

    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=2,
        dark_port_indices=np.array([], dtype=np.intp),
        spectro_port_indices=np.array([1], dtype=np.intp),
        bright_port_indices=np.array([0], dtype=np.intp),
        null_floor=1.0e-4,
        n_restarts=3,
        seed=3,
        max_iter=300,
        backend="torch",
        tracker_piston_basis=differential_piston_basis(2),
        tracker_field=star,
        tracker_wavelength_m=1.25e-6,
        tracker_observability_weight=1.0e-3,
        tracker_observability_crlb_weight=1.0e-4,
    )

    assert result.spectro_null_depth < 1.01e-4
    assert result.tracker_singular_values_per_nm is not None
    assert result.tracker_singular_values_per_nm.shape == (1,)
    assert np.all(np.isfinite(result.tracker_singular_values_per_nm))
    assert result.tracker_crlb_rms_nm is not None
    assert np.isfinite(result.tracker_crlb_rms_nm)


def test_torch_broadband_characterization_accepts_canonical_warm_start() -> None:
    pytest.importorskip("torch")

    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
    warm_start = np.array([np.pi / 4.0, np.pi, 0.0, 0.0], dtype=np.float64)
    wavelengths_m = np.array([1.25e-6, 1.25e-6], dtype=np.float64)

    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=2,
        dark_port_indices=np.array([], dtype=np.intp),
        spectro_port_indices=np.array([1], dtype=np.intp),
        bright_port_indices=np.array([0], dtype=np.intp),
        null_floor=1.0e-4,
        n_restarts=0,
        seed=3,
        max_iter=30,
        backend="torch",
        initial_params=(warm_start,),
        wl_design_m=1.25e-6,
        wavelengths_m=wavelengths_m,
        stellar_fields_per_wl=(star, star),
        planet_fields_per_wl=(planet, planet),
        tracker_piston_basis=differential_piston_basis(2),
        tracker_field=star,
        tracker_wavelength_m=1.25e-6,
        tracker_observability_weight=1.0e-3,
        tracker_observability_crlb_weight=1.0e-4,
        tracker_observability_crlb_target_nm=1.0e6,
        tracker_observability_crlb_constraint_nm=2.0e6,
    )

    assert result.optimization_success
    assert result.n_restarts_completed == 1
    assert result.spectro_null_depth < 1.01e-4
    assert result.spectro_throughput > 0.5
    assert result.tracker_singular_values_per_nm is not None


def test_torch_broadband_characterization_margin_matches_deployed_stack() -> None:
    pytest.importorskip("torch")

    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
    warm_start = np.array([np.pi / 4.0, np.pi, 0.0, 0.0], dtype=np.float64)
    wl_design_m = 1.25e-6
    wavelengths_m = np.array([1.18e-6, 1.25e-6, 1.32e-6], dtype=np.float64)
    weights = np.array([0.2, 0.5, 0.3], dtype=np.float64)
    null_floor = 1.0e-3

    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=2,
        dark_port_indices=np.array([], dtype=np.intp),
        spectro_port_indices=np.array([1], dtype=np.intp),
        bright_port_indices=np.array([0], dtype=np.intp),
        null_floor=null_floor,
        n_restarts=0,
        seed=3,
        max_iter=80,
        backend="torch",
        initial_params=(warm_start,),
        wl_design_m=wl_design_m,
        wavelengths_m=wavelengths_m,
        stellar_fields_per_wl=(star, star, star),
        planet_fields_per_wl=(planet, planet, planet),
        stellar_weights_per_wl=weights,
        planet_weights_per_wl=weights,
    )

    assert result.optimal_u_stack is not None
    stack = result.optimal_u_stack
    deployed_leak = 0.0
    total_star = float(np.sum(np.abs(star) ** 2))
    for index, weight in enumerate(weights / np.sum(weights)):
        output = stack[:, :, index] @ star
        deployed_leak += float(weight) * (
            float(np.sum(np.abs(output[[1]]) ** 2)) / total_star
        )

    assert result.constraint_margin == pytest.approx(
        null_floor - deployed_leak,
        rel=1.0e-9,
        abs=1.0e-12,
    )


def test_preserve_bright_rows_keeps_inherited_tracker_outputs() -> None:
    rng = np.random.default_rng(12)
    n_modes = 4
    n_mzi = n_modes * (n_modes - 1) // 2
    warm_start = rng.uniform(0.0, 2.0 * np.pi, 2 * n_mzi + n_modes)
    inherited = build_unitary_from_params(warm_start, n_modes)
    star = np.ones(n_modes, dtype=np.complex128)
    planet = np.exp(1j * np.linspace(0.0, 1.0, n_modes))

    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=n_modes,
        dark_port_indices=np.array([2], dtype=np.intp),
        spectro_port_indices=np.array([3], dtype=np.intp),
        bright_port_indices=np.array([0, 1], dtype=np.intp),
        null_floor=1.0e-3,
        n_restarts=1,
        seed=4,
        max_iter=80,
        backend="scipy",
        initial_params=(warm_start,),
        preserve_bright_rows=True,
        deployment_wavelengths_m=np.array(
            [1.2e-6, 1.25e-6, 1.3e-6],
            dtype=np.float64,
        ),
        wl_design_m=1.25e-6,
    )

    retuned = build_unitary_from_params(result.params, n_modes)
    np.testing.assert_allclose(retuned[:2], inherited[:2], atol=1.0e-10)
    assert result.optimal_u_stack is not None
    deployed_stack = build_unitary_stack_from_params(
        params=result.params,
        n_modes=n_modes,
        wavelengths_m=np.array([1.2e-6, 1.25e-6, 1.3e-6], dtype=np.float64),
        wl_design_m=1.25e-6,
    )
    np.testing.assert_allclose(
        result.optimal_u_stack,
        deployed_stack,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(
        result.optimal_u_stack[:2, :, 1],
        inherited[:2],
        atol=1.0e-10,
    )
    assert result.n_restarts_completed == 2


def test_preserve_bright_rows_stack_matches_quantized_physical_mesh() -> None:
    rng = np.random.default_rng(14)
    n_modes = 4
    n_mzi = n_modes * (n_modes - 1) // 2
    warm_start = rng.uniform(0.0, 2.0 * np.pi, 2 * n_mzi + n_modes)
    star = np.ones(n_modes, dtype=np.complex128)
    planet = np.exp(1j * np.linspace(0.0, 1.0, n_modes))
    wavelengths_m = np.array([1.2e-6, 1.25e-6, 1.3e-6], dtype=np.float64)

    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=n_modes,
        dark_port_indices=np.array([2], dtype=np.intp),
        spectro_port_indices=np.array([3], dtype=np.intp),
        bright_port_indices=np.array([0, 1], dtype=np.intp),
        null_floor=1.0e-3,
        n_restarts=0,
        seed=4,
        max_iter=50,
        backend="scipy",
        initial_params=(warm_start,),
        preserve_bright_rows=True,
        deployment_wavelengths_m=wavelengths_m,
        wl_design_m=1.25e-6,
        dac_bits=6,
    )

    assert result.optimal_u_stack is not None
    deployed_stack = build_unitary_stack_from_params(
        params=result.params,
        n_modes=n_modes,
        wavelengths_m=wavelengths_m,
        wl_design_m=1.25e-6,
        dac_bits=None,
    )
    np.testing.assert_allclose(result.optimal_u_stack, deployed_stack, atol=1.0e-10)


def test_preserve_bright_rows_uses_physical_torch_optimizer_when_requested() -> None:
    pytest.importorskip("torch")

    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
    warm_start = np.array([np.pi / 4.0, np.pi, 0.0, 0.0], dtype=np.float64)
    wavelengths_m = np.array([1.24e-6, 1.25e-6, 1.26e-6], dtype=np.float64)

    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=2,
        dark_port_indices=np.array([], dtype=np.intp),
        spectro_port_indices=np.array([1], dtype=np.intp),
        bright_port_indices=np.array([0], dtype=np.intp),
        null_floor=1.0e-3,
        n_restarts=0,
        seed=3,
        max_iter=40,
        backend="torch",
        initial_params=(warm_start,),
        preserve_bright_rows=True,
        wl_design_m=1.25e-6,
        wavelengths_m=wavelengths_m,
        stellar_fields_per_wl=(star, star, star),
        planet_fields_per_wl=(planet, planet, planet),
        deployment_wavelengths_m=wavelengths_m,
        tracker_piston_basis=differential_piston_basis(2),
        tracker_field=star,
        tracker_wavelength_m=1.25e-6,
        tracker_observability_crlb_constraint_nm=2.0e6,
    )

    assert result.optimization_success
    assert result.optimal_u_stack is not None
    assert result.optimal_u_stack.shape == (2, 2, 3)
    assert result.tracker_crlb_rms_nm is not None
    assert np.isfinite(result.tracker_crlb_rms_nm)


def test_torch_preserve_bright_rows_can_start_fresh() -> None:
    pytest.importorskip("torch")

    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)

    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=2,
        dark_port_indices=np.array([], dtype=np.intp),
        spectro_port_indices=np.array([1], dtype=np.intp),
        bright_port_indices=np.array([0], dtype=np.intp),
        null_floor=1.0e-3,
        n_restarts=1,
        seed=7,
        max_iter=30,
        backend="torch",
        initial_params=(),
        preserve_bright_rows=True,
        wl_design_m=1.25e-6,
        wavelengths_m=np.array([1.25e-6], dtype=np.float64),
        stellar_fields_per_wl=(star,),
        planet_fields_per_wl=(planet,),
        deployment_wavelengths_m=np.array([1.25e-6], dtype=np.float64),
        tracker_piston_basis=differential_piston_basis(2),
        tracker_field=star,
        tracker_wavelength_m=1.25e-6,
        tracker_observability_crlb_constraint_nm=2.0e6,
    )

    assert result.n_restarts_completed >= 1
    assert result.optimal_u_stack is not None
    assert result.tracker_crlb_rms_nm is not None


def test_piston_averaged_port_power_matches_bracewell_closed_form() -> None:
    """Hadamard pair, IID phase sigma per arm: Var(dphi) = 2 sigma^2, so the
    difference port sees (1 - exp(-sigma^2) cos psi)/2 of a unit-power field
    whose arms differ in phase by psi."""

    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    sigma_rad, psi = 0.4, 2.1
    field = np.array([1.0, np.exp(1j * psi)]) / np.sqrt(2.0)
    covariance = sigma_rad**2 * np.eye(2)

    dark = piston_averaged_port_power(
        unitary=hadamard, field=field, port_indices=[1], phase_covariance_rad2=covariance,
    )
    bright = piston_averaged_port_power(
        unitary=hadamard, field=field, port_indices=[0], phase_covariance_rad2=covariance,
    )

    assert dark == pytest.approx(0.5 * (1.0 - np.exp(-sigma_rad**2) * np.cos(psi)))
    assert dark + bright == pytest.approx(1.0)


def test_piston_averaged_port_power_matches_monte_carlo_with_correlated_phase() -> None:
    rng = np.random.default_rng(7)
    n_modes = 4
    q, _ = np.linalg.qr(rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes)))
    field = rng.normal(size=n_modes) + 1j * rng.normal(size=n_modes)
    a = rng.normal(size=(n_modes, n_modes)) * 0.3
    covariance = a @ a.T
    ports = [1, 3]

    phases = rng.multivariate_normal(np.zeros(n_modes), covariance, size=200_000)
    outputs = (field[None, :] * np.exp(1j * phases)) @ q.T
    mc_power = float(np.mean(np.sum(np.abs(outputs[:, ports]) ** 2, axis=1)))

    assert piston_averaged_port_power(
        unitary=q, field=field, port_indices=ports, phase_covariance_rad2=covariance,
    ) == pytest.approx(mc_power, rel=5.0e-3)


def test_mode_piston_covariance_expands_groups_like_realized_null_mc() -> None:
    groups = np.array([0, 0, 1], dtype=np.intp)

    from_rms = mode_piston_opd_covariance_m2(
        n_modes=3, opd_rms_per_sub_m=np.array([2.0, 3.0]), mode_group_indices=groups,
    )
    np.testing.assert_allclose(
        from_rms, [[4.0, 4.0, 0.0], [4.0, 4.0, 0.0], [0.0, 0.0, 9.0]],
    )

    group_cov = np.array([[4.0, 1.0], [1.0, 9.0]])
    from_cov = mode_piston_opd_covariance_m2(
        n_modes=3, opd_covariance_m2=group_cov, mode_group_indices=groups,
    )
    np.testing.assert_allclose(
        from_cov, [[4.0, 4.0, 1.0], [4.0, 4.0, 1.0], [1.0, 1.0, 9.0]],
    )
    np.testing.assert_allclose(
        mode_piston_opd_covariance_m2(n_modes=2, opd_rms_per_sub_m=2.0), 4.0 * np.eye(2),
    )


def test_physical_disk_constraint_equals_disk_integral_for_quadrupole_null() -> None:
    """A 4-mode square with the Hadamard row (1, -1, -1, 1)/2 nulls the on-axis
    star and both tilts; its leak is the x*y quadrupole, which vanishes on
    every sample at 0, 90, 180, and 270 deg. The old 4-azimuth sampling saw
    zero leak while the true disk leak is above a 1e-6 floor. The physical
    constraint must equal the disk integral instead of sampling it."""

    half_side_m = 8.0
    positions = half_side_m * np.array(
        [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]], dtype=np.float64
    )
    base_amp = np.ones(4, dtype=np.float64)
    diameters = np.full(4, 3.14, dtype=np.float64)
    wl = 1.25e-6
    radius_mas = 0.5
    row = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.complex128) / 2.0
    unitary = np.eye(4, dtype=np.complex128)
    unitary[3] = row
    common = dict(
        positions_m=positions,
        base_amplitudes=base_amp,
        wavelength_m=wl,
        sub_diameters_m=diameters,
        stellar_radius_rad=radius_mas / 206265e3,
    )

    def stacked_leak(stack: np.ndarray, reference_power: float) -> float:
        return float(np.sum(np.abs(stack @ row) ** 2) / reference_power)

    old = disk_sample_stellar_stack(
        n_rings=3, n_azimuths=4, disk_weighting="equalized", **common
    )
    physical = disk_sample_stellar_stack(
        n_rings=3, n_azimuths=4, disk_weighting="physical", **common
    )
    leak_args = dict(
        unitary=unitary,
        positions_m=positions,
        base_amplitudes=base_amp,
        wavelength_m=wl,
        sub_diameters_m=diameters,
        spectro_port_indices=np.array([3], dtype=np.intp),
        stellar_radius_mas=radius_mas,
    )
    dense = spectro_disk_leak(n_radial=401, n_pa=128, **leak_args)

    assert stacked_leak(old, float(np.sum(np.abs(old) ** 2))) < 1.0e-20
    assert dense > 1.0e-6
    # The constraint is the stage's reported leak by construction ...
    physical_leak = stacked_leak(physical, float(np.sum(base_amp**2)))
    assert physical_leak == pytest.approx(spectro_disk_leak(**leak_args), abs=1.0e-13)
    # ... which converges to the dense disk integral.
    assert physical_leak == pytest.approx(dense, rel=2.0e-2)
    # At most one row per mode, and the sample counts play no part.
    assert physical.shape[0] <= 4
    np.testing.assert_array_equal(
        physical,
        disk_sample_stellar_stack(
            n_rings=1, n_azimuths=9, disk_weighting="physical", **common
        ),
    )
    row_power = np.sum(np.abs(physical) ** 2, axis=1)
    assert np.all(np.diff(row_power) <= 0.0)
    # Exact on its grid, but four angles alias the quadrupole away: the grid
    # reports no leak, and the coherence builder warns.
    with pytest.warns(UserWarning, match="4 position angles"):
        aliased = spectro_disk_leak(n_pa=4, **leak_args)
    assert aliased < 1.0e-20


def test_disk_pa_aliasing_bound_tracks_the_bessel_tail() -> None:
    """Default 16 angles are safe for a 1 mas star on the 85 m Keck-Keck
    baseline at J and unsafe for a 20 mas giant, where x = 2 pi B r / lambda
    exceeds the harmonic count."""

    from nullsim.physics.characterization import disk_pa_aliasing_bound

    common = dict(max_baseline_m=92.0, wavelength_m=1.175e-6, n_modes=12)
    rad_per_mas = 1.0 / 206265e3
    assert disk_pa_aliasing_bound(n_pa=16, stellar_radius_rad=0.5 * rad_per_mas, **common) < 1.0e-10
    assert disk_pa_aliasing_bound(n_pa=16, stellar_radius_rad=10.0 * rad_per_mas, **common) > 1.0
    assert disk_pa_aliasing_bound(n_pa=128, stellar_radius_rad=10.0 * rad_per_mas, **common) < 1.0e-10
    assert disk_pa_aliasing_bound(
        n_pa=16, stellar_radius_rad=10.0 * rad_per_mas, max_baseline_m=np.inf,
        wavelength_m=1.175e-6, n_modes=12,
    ) == np.inf


def test_disk_quadrature_check_sees_sector_harmonics_and_radial_undersampling() -> None:
    """Six co-located Keck sectors have no baseline, so the fringe-only bound
    is zero, yet their coupling amplitudes vary with position angle: the
    convergence check asks for more angles. A two-node radial trapezoid puts
    all the weight on the disk edge (a quadratic leak reads its edge value,
    twice the disk mean), and the check flags the radial axis."""

    from nullsim.physics.characterization import (
        disk_pa_aliasing_bound,
        disk_quadrature_for_tolerance,
    )
    from nullsim.physics.pupil_geometry import keck_sector_smf_geometry

    bisectors = np.asarray(keck_sector_smf_geometry().bisector_angles_rad, dtype=np.float64)
    radius_mas = 10.0
    assert disk_pa_aliasing_bound(
        n_pa=2, max_baseline_m=0.0, stellar_radius_rad=radius_mas / 206265e3,
        wavelength_m=1.175e-6, n_modes=6,
    ) == 0.0
    _, n_pa = disk_quadrature_for_tolerance(
        positions_m=np.zeros((6, 2)),
        base_amplitudes=np.ones(6),
        wavelength_m=1.175e-6,
        sub_diameters_m=np.full(6, 4.0),
        stellar_radius_mas=radius_mas,
        n_pa=2,
        subaperture_shape="sector",
        sector_bisector_angles_rad=bisectors,
    )
    assert n_pa >= 8
    # The last allowed refinement is evaluated before giving up.
    sector_args = dict(
        positions_m=np.zeros((6, 2)),
        base_amplitudes=np.ones(6),
        wavelength_m=1.175e-6,
        sub_diameters_m=np.full(6, 4.0),
        stellar_radius_mas=radius_mas,
        n_pa=2,
        subaperture_shape="sector",
        sector_bisector_angles_rad=bisectors,
    )
    assert disk_quadrature_for_tolerance(max_refinements=2, **sector_args) == (21, 8)
    with pytest.raises(ValueError, match="did not converge"):
        disk_quadrature_for_tolerance(max_refinements=1, **sector_args)

    positions = np.array([[0.0, 0.0], [20.0, 0.0]])
    with pytest.warns(UserWarning, match="radial"):
        spectro_disk_leak(
            unitary=np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0),
            positions_m=positions,
            base_amplitudes=np.ones(2),
            spectro_port_indices=[1],
            wavelength_m=1.25e-6,
            sub_diameters_m=np.full(2, 3.14),
            stellar_radius_mas=0.5,
            n_radial=2,
        )


def test_disk_quadrature_warning_catches_a_falsely_passing_refinement() -> None:
    """A 38 mas disk on a 90 m Hadamard pair at 1.2 um: 16 and 32 angles are
    both aliased and differ by under the 5% step tolerance, so the
    refinement check alone passes while 16 angles are 10% low. The fringe
    bound catches it, and the disk integral warns."""

    from nullsim.physics.characterization import (
        _disk_cache_key,
        _disk_leak_coherence_matrix_cached,
        disk_quadrature_excess,
    )

    positions = np.array([[-45.0, 0.0], [45.0, 0.0]])
    common = dict(
        unitary=np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0),
        positions_m=positions,
        base_amplitudes=np.ones(2),
        spectro_port_indices=[1],
        wavelength_m=1.2e-6,
        sub_diameters_m=np.ones(2),
        stellar_radius_mas=19.0,
    )
    key = _disk_cache_key(
        positions=positions, base=np.ones(2), diameters=np.ones(2),
        wavelength_m=1.2e-6, stellar_radius_mas=19.0, subaperture_shape="circle",
        sector_bisectors=None, sector_design_wavelength_m=None,
    )
    assert disk_quadrature_excess(
        _disk_leak_coherence_matrix_cached(*key(21, 16)),
        _disk_leak_coherence_matrix_cached(*key(21, 32)),
    ) < 1.0
    with pytest.warns(UserWarning, match="fringe aliasing bound"):
        coarse = spectro_disk_leak(n_pa=16, **common)
    converged = spectro_disk_leak(n_pa=256, **common)
    assert coarse == pytest.approx(0.4505, abs=1.0e-3)
    assert converged == pytest.approx(0.4989, abs=1.0e-3)


def test_disk_factor_keeps_the_nullspace_of_coherent_copies() -> None:
    """Two inputs each split 1:2 into coherent copies (as KILO's mode
    splitter does) span two modes, not four: roundoff eigenvalues must not
    become field rows, and the factor still reproduces the disk integral."""

    positions = np.repeat(
        np.array([[5.029208843735732, -5.2841945316520755], [25.61690601773128, 4.196004686121588]]),
        2,
        axis=0,
    )
    base_amp = np.repeat([0.9989690488521926, 0.7825096613486084], 2)
    radius_mas = 2.4771566697607628
    common = dict(
        positions_m=positions,
        base_amplitudes=base_amp,
        wavelength_m=1.25e-6,
        sub_diameters_m=np.full(4, 3.14),
    )
    # Without the eigenvalue tolerance this disk factors into three rows, the
    # third a 2e-8 field built from roundoff.
    stack = disk_sample_stellar_stack(
        stellar_radius_rad=radius_mas / 206265e3, disk_weighting="physical", **common
    )
    assert stack.shape[0] == 2
    rng = np.random.default_rng(3)
    rows = rng.normal(size=(5, 4)) + 1j * rng.normal(size=(5, 4))
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    for row in rows:
        unitary = np.eye(4, dtype=np.complex128)
        unitary[0] = row
        exact = spectro_disk_leak(
            unitary=unitary, spectro_port_indices=[0], stellar_radius_mas=radius_mas, **common
        )
        stacked = float(np.sum(np.abs(stack @ row) ** 2) / np.sum(base_amp**2))
        assert stacked == pytest.approx(exact, abs=1.0e-13)
    # The copy-difference direction is dark for the whole disk.
    copy_difference = np.array([1.0, -1.0, 0.0, 0.0]) / np.sqrt(2.0)
    assert np.max(np.abs(stack @ copy_difference)) < 1.0e-14


def test_scipy_warm_start_enters_as_its_deployed_chip() -> None:
    """A phase 0.1 DAC step below 2 pi deploys at code 0. Wrapping and
    clipping it into the branch bounds put it on the top code instead, a
    different chip off design; the start must be the deployed chip."""

    from nullsim.physics.characterization import _deployed_start, _phase_branch_bounds

    step = 2.0 * np.pi / 2**16
    warm = np.array([0.7, 2.0 * np.pi - 0.1 * step, 1.0, 2.0])
    upper = _phase_branch_bounds(4, 16)[0][1]
    start = _deployed_start(warm, 16, upper)
    assert start[1] == 0.0 and np.all(start <= upper)
    wavelengths = np.array([1.175e-6, 1.25e-6, 1.325e-6])
    stack_args = dict(n_modes=2, wavelengths_m=wavelengths, wl_design_m=1.25e-6)
    np.testing.assert_allclose(
        build_unitary_stack_from_params(params=start, **stack_args),
        build_unitary_stack_from_params(params=warm, dac_bits=16, **stack_args),
        atol=1.0e-14,
    )


def test_physical_disk_stack_of_a_dark_field_is_one_zero_row() -> None:
    stack = disk_sample_stellar_stack(
        positions_m=np.array([[0.0, 0.0], [10.0, 0.0]]),
        base_amplitudes=np.zeros(2),
        wavelength_m=1.25e-6,
        sub_diameters_m=np.full(2, 3.14),
        stellar_radius_rad=1.0 / 206265e3,
        disk_weighting="physical",
    )
    np.testing.assert_array_equal(stack, np.zeros((1, 2)))


def test_tracker_regularization_requires_an_explicit_field_for_a_disk_stack() -> None:
    """No row of a stellar stack is reliably the on-axis star (a factored disk
    holds coherence eigenmodes, even when it has one row), so the tracker
    field must be explicit."""

    one_row_disk = np.array([[1.0, 0.9j]], dtype=np.complex128)
    with pytest.raises(ValueError, match="tracker_field is required"):
        optimize_characterization(
            stellar_field=one_row_disk,
            planet_field=np.array([1.0, -1.0], dtype=np.complex128),
            n_modes=2,
            dark_port_indices=[],
            spectro_port_indices=[1],
            tracker_piston_basis=differential_piston_basis(2),
            tracker_wavelength_m=1.25e-6,
            tracker_observability_weight=1.0e-3,
            backend="scipy",
        )


def test_scipy_dac_deployment_stays_on_the_optimized_phase_branch() -> None:
    """From this start the unbounded scipy search reached a 4e-15 broadband
    null on a branch outside [0, 2*pi); the 16-bit DAC wrap then deployed a
    chip leaking 1.8e-2 at the band edges. The search is now bounded to the
    deployed branch, so the deployed chip keeps the optimized null."""

    wl_design = 1.25e-6
    wavelengths = np.linspace(1.175e-6, 1.325e-6, 5)
    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
    start = np.array([2.48975089632114, 0.03659701040273597, 1.6493029223637636, 2.6464073691117638])
    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=2,
        dark_port_indices=[],
        spectro_port_indices=[1],
        bright_port_indices=[0],
        null_floor=1.0e-6,
        n_restarts=0,
        initial_params=(start,),
        max_iter=500,
        wl_design_m=wl_design,
        wavelengths_m=wavelengths,
        stellar_fields_per_wl=[star] * wavelengths.size,
        planet_fields_per_wl=[planet] * wavelengths.size,
        dac_bits=16,
        backend="scipy",
    )
    deployed = build_unitary_stack_from_params(
        params=result.params,
        n_modes=2,
        wavelengths_m=wavelengths,
        wl_design_m=wl_design,
    )
    leak = np.mean(np.abs(np.einsum("m,mk->k", star, deployed[1])) ** 2)
    assert np.all((result.params >= 0.0) & (result.params < 2.0 * np.pi))
    assert result.optimization_success
    assert leak < 1.0e-10


def test_preserve_bright_rows_scores_the_decomposed_deployment() -> None:
    """The bright-row-preserving search rotates null rows of a broadband stack,
    then deploys a re-decomposed chip on the [0, 2*pi) branch. Given the
    starting chip with phi[0] one branch up, the search used the unwrapped
    stack as its model and picked a rotation whose deployment leaked 7.7e-4
    against a 1e-6 floor. Candidates are now scored as deployed chips."""

    wl_design = 1.25e-6
    wavelengths = np.array([1.175e-6, 1.25e-6, 1.325e-6])
    chip = np.array([
        1.1101719393600387, 0.3820347126947157, 0.3493207049725274,
        1.7055807331938575, 2.385418674151472, 0.40347120902876343,
        4.267423429187547, 5.46692729377006, 1.428284417340751,
    ])
    stack = build_unitary_stack_from_params(
        params=chip, n_modes=3, wavelengths_m=wavelengths, wl_design_m=wl_design
    )
    # Stars dark in both null ports of the deployed chip at every wavelength.
    stars = [np.conj(stack[0, :, k]) for k in range(wavelengths.size)]
    planet = np.array([1.0, np.exp(1.0j), np.exp(2.5j)]) / np.sqrt(3.0)
    start = chip.copy()
    start[3] += 2.0 * np.pi
    result = optimize_characterization(
        stellar_field=stars[1],
        planet_field=planet,
        n_modes=3,
        dark_port_indices=[1],
        spectro_port_indices=[2],
        bright_port_indices=[0],
        null_floor=1.0e-6,
        n_restarts=2,
        seed=0,
        initial_params=(start,),
        max_iter=300,
        wl_design_m=wl_design,
        wavelengths_m=wavelengths,
        stellar_fields_per_wl=stars,
        planet_fields_per_wl=[planet] * wavelengths.size,
        dac_bits=16,
        backend="scipy",
        preserve_bright_rows=True,
    )
    deployed = build_unitary_stack_from_params(
        params=result.params, n_modes=3, wavelengths_m=wavelengths, wl_design_m=wl_design
    )
    leak = np.mean([abs(deployed[2, :, k] @ stars[k]) ** 2 for k in range(wavelengths.size)])
    assert result.optimization_success
    assert leak < 1.0e-6
    assert result.constraint_margin == pytest.approx(1.0e-6 - leak, abs=1.0e-15)


def test_tracker_observability_pads_rank_deficient_compact_svd() -> None:
    """When fewer bright rows exist than piston DOFs, compact SVD must be
    padded with zeros so unobservable directions return infinite CRLB."""

    import math
    from nullsim.physics.characterization import _tracker_observability_metrics_numpy

    # 1 bright port, 3 modes -> 2 differential piston DOFs, only 1 measurement row.
    n_modes = 3
    params = np.zeros(n_modes * (n_modes - 1) + n_modes, dtype=np.float64)
    basis = np.array([[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0]], dtype=np.float64)
    field = np.ones(3, dtype=np.complex128)
    svals, crlb_nm, _, _, _ = _tracker_observability_metrics_numpy(
        params,
        n_modes=n_modes,
        bright_idx=np.array([0], dtype=np.intp),
        tracker_active=True,
        tracker_piston_basis=basis,
        tracker_field=field,
        fallback_tracker_field=field,
        tracker_wavelength_m=1.25e-6,
        tracker_observability_min_singular_per_nm=1.0e-3,
        tracker_observability_crlb_target_nm=10.0,
        tracker_observability_eps=0.0,
    )
    assert svals is not None and svals.shape == (2,)
    assert svals[-1] == 0.0
    assert crlb_nm is not None and math.isinf(crlb_nm)
    # Strictly positive eps must still report inf when a structural zero is present.
    from nullsim.physics.characterization import _tracker_crlb_rms_nm_from_singular_values

    assert math.isinf(
        _tracker_crlb_rms_nm_from_singular_values(
            np.array([0.01, 0.0], dtype=np.float64), eps=0.01
        )
    )


def test_disk_sample_stellar_stack_physical_rejects_higher_kernel_order() -> None:
    """disk_weighting='physical' rejects kernel_order>=2; equalized keeps Taylor rows."""

    import math

    positions = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float64)
    base_amp = np.ones(3, dtype=np.float64)
    r_star = 0.5 * (math.pi / (180.0 * 3600.0 * 1000.0))
    order1 = disk_sample_stellar_stack(
        positions_m=positions,
        base_amplitudes=base_amp,
        wavelength_m=1.25e-6,
        sub_diameters_m=np.full(3, 3.14),
        stellar_radius_rad=r_star,
        n_rings=2,
        n_azimuths=4,
        kernel_order=1,
        disk_weighting="physical",
    )
    assert order1.shape[0] <= 3
    with pytest.raises(ValueError, match="disk_weighting='physical'"):
        disk_sample_stellar_stack(
            positions_m=positions,
            base_amplitudes=base_amp,
            wavelength_m=1.25e-6,
            sub_diameters_m=np.full(3, 3.14),
            stellar_radius_rad=r_star,
            n_rings=2,
            n_azimuths=4,
            kernel_order=2,
            disk_weighting="physical",
        )
    eq1 = disk_sample_stellar_stack(
        positions_m=positions,
        base_amplitudes=base_amp,
        wavelength_m=1.25e-6,
        sub_diameters_m=np.full(3, 3.14),
        stellar_radius_rad=r_star,
        n_rings=2,
        n_azimuths=4,
        kernel_order=1,
        disk_weighting="equalized",
    )
    eq2 = disk_sample_stellar_stack(
        positions_m=positions,
        base_amplitudes=base_amp,
        wavelength_m=1.25e-6,
        sub_diameters_m=np.full(3, 3.14),
        stellar_radius_rad=r_star,
        n_rings=2,
        n_azimuths=4,
        kernel_order=2,
        disk_weighting="equalized",
    )
    assert eq2.shape[0] > eq1.shape[0]


def test_build_unitary_stack_dac_wrapping_matches_kernel_off_design() -> None:
    """16-bit DAC rebuild in characterization matches kernel_mzi_mesh off design."""

    from nullsim.stages.chip_optimization import _build_unitary_stack_numpy

    params = np.array([0.4, -0.5, 0.2, 0.1], dtype=np.float64)
    wls_um = (1.18, 1.25, 1.32)
    char_stack = build_unitary_stack_from_params(
        params=params,
        n_modes=2,
        wavelengths_m=np.asarray(wls_um) * 1.0e-6,
        wl_design_m=1.25e-6,
        dac_bits=16,
    )
    opt_stack = _build_unitary_stack_numpy(
        params_vec=params,
        n_modes=2,
        wavelength_grid_um=wls_um,
        wl_design_um=1.25,
        dac_bits=16,
    )
    np.testing.assert_allclose(char_stack, opt_stack, atol=1.0e-13)


def test_tracker_crlb_hard_metric_does_not_floor_weak_singular_values() -> None:
    """Hard CRLB metric must not clip positive singular values up to eps."""

    from nullsim.physics.characterization import _tracker_crlb_rms_nm_from_singular_values

    sv = np.array([1.0e-2, 1.0e-6], dtype=np.float64)
    expected = float(np.sqrt(np.mean(1.0 / (sv * sv))))
    got = _tracker_crlb_rms_nm_from_singular_values(sv, eps=1.0e-2)
    assert got == pytest.approx(expected, rel=1.0e-12)
    assert got > 7.0e5


def _tracker_source_problem() -> dict:
    """A four-mode, two-arm broadband retune with every tracker term on."""

    from nullsim.physics.clements import PhysicalMZIChromaticity

    rng = np.random.default_rng(21)
    star = rng.uniform(0.5, 1.0, 4).astype(np.complex128)
    planet = star * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, 4))
    wavelengths_m = np.array([1.20e-6, 1.25e-6, 1.30e-6])
    return dict(
        stellar_field=star,
        planet_field=planet,
        n_modes=4,
        dark_port_indices=np.array([2]),
        spectro_port_indices=np.array([3]),
        bright_port_indices=np.array([0, 1]),
        null_floor=1.0e-4,
        n_restarts=1,
        seed=5,
        max_iter=40,
        backend="torch",
        wl_design_m=1.25e-6,
        wavelengths_m=wavelengths_m,
        stellar_fields_per_wl=(star,) * 3,
        planet_fields_per_wl=(planet,) * 3,
        chromaticity=PhysicalMZIChromaticity(coupler_kappa_slope_rad_per_frac=0.3),
        tracker_piston_basis=differential_piston_basis(4),
        tracker_observability_weight=1.0e-2,
        tracker_observability_min_singular_per_nm=1.0e-2,
        tracker_observability_crlb_weight=1.0e-3,
        tracker_observability_crlb_constraint_nm=1.0e4,
    )


def test_tracker_source_at_the_design_bin_is_the_legacy_tracker_term(monkeypatch) -> None:
    """One delay state, one channel at the design wavelength, the same field:
    the detection-optimizer term is the legacy design-bin term. SLSQP is held
    at its start (it amplifies roundoff from the two terms' row order into
    endpoint differences near 1e-8), so both runs deploy the same chip, and
    the objective, gradient, and constraints it would see are compared at
    random points."""

    pytest.importorskip("torch")
    import nullsim.physics.characterization_torch as backend
    from scipy.optimize import OptimizeResult

    from nullsim.physics.characterization import TrackerSource

    real_minimize = backend.minimize

    def run(**tracker: object) -> tuple:
        calls = []

        def held(fun, x0, *, jac=None, method=None, constraints=(), options=None):
            if method != "SLSQP":
                return real_minimize(fun, x0, jac=jac, method=method, options=options)
            calls.append((fun, jac, constraints))
            return OptimizeResult(x=np.asarray(x0, dtype=np.float64).copy())

        monkeypatch.setattr(backend, "minimize", held)
        return optimize_characterization(**_tracker_source_problem(), **tracker), calls

    arms = np.array([[1.0, 0.6], [0.8, 1.0], [0.7, 0.9], [1.0, 0.5]]) * np.exp(
        1j * np.array([[0.0, 0.3], [0.2, -0.1], [-0.4, 0.5], [0.1, 0.0]])
    )  # (M, P)
    legacy, legacy_calls = run(tracker_field=arms.T[np.newaxis], tracker_wavelength_m=1.25e-6)
    source, source_calls = run(
        tracker_source=TrackerSource(arms[np.newaxis, np.newaxis], np.array([1.25e-6]))
    )

    np.testing.assert_array_equal(source.params, legacy.params)
    np.testing.assert_allclose(
        source.tracker_singular_values_per_nm,
        legacy.tracker_singular_values_per_nm,
        rtol=1e-12,
    )
    np.testing.assert_array_equal(
        source.tracker_singular_values_per_nm_per_state[0],
        source.tracker_singular_values_per_nm,
    )
    for key in ("tracker_crlb_rms_nm", "tracker_loss", "tracker_crlb_loss", "constraint_margin"):
        assert getattr(source, key) == pytest.approx(getattr(legacy, key), rel=1e-12)

    rng = np.random.default_rng(3)
    assert len(source_calls) == len(legacy_calls) == 4
    for (f_a, g_a, c_a), (f_b, g_b, c_b) in zip(legacy_calls, source_calls, strict=True):
        assert len(c_a) == len(c_b) == 2  # the null floor and the tracker CRLB
        for x in rng.uniform(0.0, 2.0 * np.pi, (3, 16)):
            assert f_b(x) == pytest.approx(f_a(x), rel=1e-11)
            np.testing.assert_allclose(g_b(x), g_a(x), rtol=0.0, atol=1e-11 * np.abs(g_a(x)).max())
            for a, b in zip(c_a, c_b, strict=True):
                assert b["fun"](x) == pytest.approx(a["fun"](x), rel=1e-11)
                np.testing.assert_allclose(b["jac"](x), a["jac"](x), rtol=1e-9, atol=1e-14)


def test_tracker_source_needs_the_torch_backend() -> None:
    from nullsim.physics.characterization import TrackerSource

    problem = _tracker_source_problem() | {"backend": "scipy"}
    with pytest.raises(ValueError, match="torch backend only"):
        optimize_characterization(
            **problem,
            tracker_source=TrackerSource(np.ones((1, 1, 4, 1)), np.array([1.25e-6])),
        )


def test_tracker_singular_values_refuse_a_stack_on_other_wavelengths() -> None:
    """torch.einsum broadcasts a one-wavelength source over a longer stack
    without complaint; the helper must not."""

    pytest.importorskip("torch")
    from nullsim.physics.characterization import TrackerSource
    from nullsim.physics.characterization_torch import tracker_singular_values_per_state

    source = TrackerSource(np.ones((1, 1, 4, 1), dtype=np.complex128), np.array([1.25e-6]))
    stack = np.repeat(np.eye(4, dtype=np.complex128)[:, :, np.newaxis], 3, axis=2)
    with pytest.raises(ValueError, match="3 wavelengths"):
        tracker_singular_values_per_state(
            stack, source, piston_basis=differential_piston_basis(4), bright_indices=[0, 1]
        )


def test_tracker_source_terms_enter_the_objective_and_constraints(monkeypatch) -> None:
    """The source term is in what SLSQP optimizes, not only in the report.

    Two unequal delay states, grouped channels, and incoherent rows, on a
    chromatic mesh away from the design wavelength. With SLSQP held at its
    start, the objective with tracker weights minus the objective without
    them is the weighted worst-state hinge and CRLB penalties, computed state
    by state with the detection optimizer's helper on the deployed stack; its
    gradient matches finite differences; and each state's hard bound is
    ``1 - (CRLB / bound)^2`` of that state.
    """

    torch = pytest.importorskip("torch")
    import nullsim.physics.characterization_torch as backend
    from scipy.optimize import OptimizeResult

    from nullsim.physics.characterization import TrackerSource
    from nullsim.physics.clements import PhysicalMZIChromaticity
    from nullsim.stages.chip_optimization.torch import _tracker_observability_losses_torch

    rng = np.random.default_rng(31)
    wavelengths_m = np.array([1.18e-6, 1.22e-6, 1.26e-6, 1.30e-6])
    fields = rng.normal(size=(2, 4, 4, 2, 3)) + 1j * rng.normal(size=(2, 4, 4, 2, 3))
    fields[1] *= np.array([1.0, 0.3, 1.7, 0.6])[np.newaxis, :, np.newaxis, np.newaxis]
    groups = (np.array([0, 1]), np.array([2, 3]))
    source = TrackerSource(fields, wavelengths_m, groups)
    chromaticity = PhysicalMZIChromaticity(coupler_kappa_slope_rad_per_frac=0.3)
    floor, target, bound, w_hinge, w_crlb = 3.0e-2, 30.0, 300.0, 1.0e-2, 1.0e-3
    basis = differential_piston_basis(4)
    real_minimize = backend.minimize

    def calls(**weights: float) -> list:
        captured = []

        def held(fun, x0, *, jac=None, method=None, constraints=(), options=None):
            if method != "SLSQP":
                return real_minimize(fun, x0, jac=jac, method=method, options=options)
            captured.append((fun, jac, constraints))
            return OptimizeResult(x=np.asarray(x0, dtype=np.float64).copy())

        monkeypatch.setattr(backend, "minimize", held)
        optimize_characterization(
            **_tracker_source_problem()
            | {
                "wavelengths_m": wavelengths_m[[0, 1, 3]],
                "stellar_fields_per_wl": (_tracker_source_problem()["stellar_field"],) * 3,
                "planet_fields_per_wl": (_tracker_source_problem()["planet_field"],) * 3,
                "chromaticity": chromaticity,
                "tracker_observability_min_singular_per_nm": floor,
                "tracker_observability_crlb_target_nm": target,
                "tracker_observability_crlb_constraint_nm": bound,
                **weights,
            },
            tracker_source=source,
        )
        return captured

    def per_state(x: np.ndarray, target_nm: float) -> list[tuple[float, float]]:
        u = np.moveaxis(
            backend._native_u_stack_numpy(
                x, 4, wavelengths_m, wl_design_m=1.25e-6, torch_mod=torch,
                chromaticity=chromaticity,
            ),
            2, 0,
        )
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a))  # noqa: E731
        out = []
        for state in fields:
            hinge, crlb = _tracker_observability_losses_torch(
                u_r=t(u.real), u_i=t(u.imag), field_r_by_wl=t(state.real),
                field_i_by_wl=t(state.imag), wavelengths_m=t(wavelengths_m),
                bright_indices=torch.tensor([0, 1]), piston_basis=t(basis),
                min_singular_per_nm=floor, target_rms_nm=target_nm, compute_crlb=True,
                eps=1.0e-12, channel_groups=tuple(t(g) for g in groups), torch_mod=torch,
            )
            out.append((float(hinge), float(crlb)))
        return out

    def science_leak(x: np.ndarray, science_m: np.ndarray) -> float:
        """Spectro-port star power over input power, mean over science bins."""
        star = _tracker_source_problem()["stellar_field"]
        u = backend._native_u_stack_numpy(
            x, 4, science_m, wl_design_m=1.25e-6, torch_mod=torch, chromaticity=chromaticity
        )
        return float(
            np.mean([abs(u[3, :, w] @ star) ** 2 for w in range(science_m.size)])
            / np.sum(abs(star) ** 2)
        )

    with_terms = calls(tracker_observability_weight=w_hinge, tracker_observability_crlb_weight=w_crlb)
    without = calls(tracker_observability_weight=0.0, tracker_observability_crlb_weight=0.0)
    assert len(with_terms) == len(without) == 4
    step = 1.0e-6
    # Each start runs the design-wavelength warm start, then the broadband
    # objective on science bins 0, 1, 3 of the four-bin union.
    science = [np.array([1.25e-6]), wavelengths_m[[0, 1, 3]]] * 2
    for (f_a, g_a, c_a), (f_b, g_b, _), science_m in zip(with_terms, without, science, strict=True):
        assert len(c_a) == 3  # the null floor and one bound per delay state
        for x in rng.uniform(0.0, 2.0 * np.pi, (2, 16)):
            # The science terms read the right bins of the shared stack.
            assert 1.0e-4 - c_a[0]["fun"](x) == pytest.approx(science_leak(x, science_m), rel=1e-10)
            d0 = rng.normal(size=16)
            fd = (c_a[0]["fun"](x + step * d0) - c_a[0]["fun"](x - step * d0)) / (2.0 * step)
            assert c_a[0]["jac"](x) @ d0 == pytest.approx(fd, rel=1e-5)
            terms = per_state(x, target)
            assert terms[0] != pytest.approx(terms[1])  # the states differ
            expected = w_hinge * max(h for h, _ in terms) + w_crlb * max(c for _, c in terms)
            assert expected > 1.0e-3 * abs(f_b(x))  # a term SLSQP would notice
            assert f_a(x) - f_b(x) == pytest.approx(expected, rel=1e-9)
            d = rng.normal(size=16)
            fd = (
                (f_a(x + step * d) - f_b(x + step * d)) - (f_a(x - step * d) - f_b(x - step * d))
            ) / (2.0 * step)
            assert (g_a(x) - g_b(x)) @ d == pytest.approx(fd, rel=1e-5)
            for (_, crlb), constraint in zip(per_state(x, bound), c_a[1:], strict=True):
                assert constraint["fun"](x) == pytest.approx(1.0 - crlb, rel=1e-10)
                fd = (constraint["fun"](x + step * d) - constraint["fun"](x - step * d)) / (2.0 * step)
                assert constraint["jac"](x) @ d == pytest.approx(fd, rel=1e-5)


def test_tracker_source_refuses_malformed_channels() -> None:
    pytest.importorskip("torch")
    from nullsim.physics.characterization import TrackerSource
    from nullsim.physics.characterization_torch import tracker_singular_values_per_state

    stack = np.repeat(np.eye(4, dtype=np.complex128)[:, :, np.newaxis], 3, axis=2)
    wavelengths = np.array([1.2e-6, 1.25e-6, 1.3e-6])
    kwargs = dict(piston_basis=differential_piston_basis(4), bright_indices=[0, 1])
    for bad in (
        TrackerSource(np.ones((0, 3, 4, 1)), wavelengths),
        TrackerSource(np.ones((1, 3, 4, 1)), wavelengths, (np.array([0, 1]), np.array([1, 2]))),
        TrackerSource(np.ones((1, 3, 4, 1)), wavelengths, (np.array([0, 3]),)),
    ):
        with pytest.raises(ValueError):
            tracker_singular_values_per_state(stack, bad, **kwargs)
    with pytest.raises(ValueError, match="M, M, W"):
        tracker_singular_values_per_state(
            stack[:3], TrackerSource(np.ones((1, 3, 4, 1)), wavelengths), **kwargs
        )


def test_tracker_source_in_any_wavelength_order_is_the_same_term(monkeypatch) -> None:
    """A design-only retune on a source listed out of wavelength order gives
    the term of the same source sorted: each wavelength keeps its own
    chromatic chip."""

    torch = pytest.importorskip("torch")
    import nullsim.physics.characterization_torch as backend
    from scipy.optimize import OptimizeResult

    from nullsim.physics.characterization import TrackerSource

    rng = np.random.default_rng(41)
    fields = rng.normal(size=(1, 3, 4, 1)) + 1j * rng.normal(size=(1, 3, 4, 1))
    wavelengths = np.array([1.30e-6, 1.20e-6, 1.25e-6])
    order = np.argsort(wavelengths)
    real_minimize = backend.minimize

    def run(source: TrackerSource) -> tuple:
        captured = []

        def held(fun, x0, *, jac=None, method=None, constraints=(), options=None):
            if method != "SLSQP":
                return real_minimize(fun, x0, jac=jac, method=method, options=options)
            captured.append(fun)
            return OptimizeResult(x=np.asarray(x0, dtype=np.float64).copy())

        monkeypatch.setattr(backend, "minimize", held)
        problem = {
            k: v for k, v in _tracker_source_problem().items()
            if k not in ("wavelengths_m", "stellar_fields_per_wl", "planet_fields_per_wl")
        }
        return optimize_characterization(**problem, tracker_source=source), captured

    unsorted, f_unsorted = run(TrackerSource(fields, wavelengths))
    ordered, f_ordered = run(TrackerSource(fields[:, order], wavelengths[order]))
    np.testing.assert_allclose(
        unsorted.tracker_singular_values_per_nm_per_state,
        ordered.tracker_singular_values_per_nm_per_state,
        rtol=1e-12,
    )
    for x in rng.uniform(0.0, 2.0 * np.pi, (3, 16)):
        assert f_unsorted[0](x) == pytest.approx(f_ordered[0](x), rel=1e-12)
    del torch


def test_tracker_source_boundary_refuses_bad_wavelengths_and_groups() -> None:
    pytest.importorskip("torch")
    from nullsim.physics.characterization import TrackerSource
    from nullsim.physics.characterization_torch import tracker_singular_values_per_state

    stack = np.repeat(np.eye(4, dtype=np.complex128)[:, :, np.newaxis], 3, axis=2)
    fields = np.ones((1, 3, 4, 1))
    good = np.array([1.2e-6, 1.25e-6, 1.3e-6])
    kwargs = dict(piston_basis=differential_piston_basis(4), bright_indices=[0, 1])
    for bad in (
        TrackerSource(fields, np.array([1.2e-6, -1.25e-6, 1.3e-6])),
        TrackerSource(fields, np.array([1.2e-6, np.nan, 1.3e-6])),
        TrackerSource(fields, good, (np.array([0.9, 1.9]), np.array([2]))),  # fractional
        TrackerSource(fields, good, (np.array([0, 1]),)),  # omits bin 2
    ):
        with pytest.raises(ValueError):
            tracker_singular_values_per_state(stack, bad, **kwargs)


def test_tracker_term_needs_a_bright_port_at_the_physics_entry_point() -> None:
    problem = _tracker_source_problem() | {"bright_port_indices": np.array([], dtype=np.intp)}
    with pytest.raises(ValueError, match="bright port"):
        optimize_characterization(
            **problem, tracker_field=np.ones(4), tracker_wavelength_m=1.25e-6
        )


def test_scipy_characterization_publishes_every_tracker_state() -> None:
    """The curve's weakest-mode key reads the per-state spectra, so the scipy
    path must publish them too."""

    star = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    planet = np.array([1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0)
    result = optimize_characterization(
        stellar_field=star,
        planet_field=planet,
        n_modes=2,
        dark_port_indices=np.array([], dtype=np.intp),
        spectro_port_indices=np.array([1], dtype=np.intp),
        bright_port_indices=np.array([0], dtype=np.intp),
        null_floor=1.0e-4,
        n_restarts=1,
        seed=3,
        max_iter=30,
        backend="scipy",
        tracker_piston_basis=differential_piston_basis(2),
        tracker_field=np.stack([star, 0.5 * star])[np.newaxis].transpose(0, 1, 2),
        tracker_wavelength_m=1.25e-6,
        tracker_observability_weight=1.0e-3,
    )
    per_state = result.tracker_singular_values_per_nm_per_state
    assert per_state is not None and per_state.shape[1] == 1
    assert any(np.array_equal(row, result.tracker_singular_values_per_nm) for row in per_state)
