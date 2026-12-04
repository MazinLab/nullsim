"""Tests for the kernel-null field stack (KILO injection.py L226-330 port)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nullsim.pipeline import RunContext
from nullsim.pipeline.state import (
    Field,
    Geometry,
    Scene,
    SimulationState,
    Throughput,
)
from nullsim.stages.chip_optimization import (
    ChipOptimizationParams,
    _build_unitary_stack_numpy,
    _kernel_null_field_stack,
    _delay_state_current_transport_scale_from_state,
    _delay_state_fields_from_state,
    _delay_state_transport_scales_from_state,
    _loss_meets_target,
    _loss_numpy,
    _normalization_field_array,
    _normalized_loss_for_target,
    _null_indices,
    _optimizer_null_field_stack,
    _quantize_phases,
    _reduce_spectral_leakage_numpy,
    _reported_null_depth_for_target,
    _tracker_piston_basis_from_state,
)
from nullsim.stages.chip_optimization.ideal_kernel import (
    _decompose_real_clements,
    _stellar_subspace_basis,
)
from nullsim.stages.chip_optimization.scipy import ChipOptimizationScipy


def test_kernel_order_0_returns_one_row() -> None:
    on_axis = np.array([1.0 + 1.0j, 2.0 + 0.5j, 0.5 + 1.5j], dtype=np.complex128)
    positions = np.array([[1.0, 0.0], [2.0, 1.0], [-1.0, 1.0]])
    stack = _kernel_null_field_stack(on_axis, positions, order=0)
    assert stack.shape == (1, 3)
    np.testing.assert_array_equal(stack[0], on_axis)


def test_kernel_order_2_returns_three_rows_l2_equalized() -> None:
    on_axis = np.array([1.0 + 1.0j, 2.0 + 0.5j, 0.5 + 1.5j], dtype=np.complex128)
    positions = np.array([[1.0, 0.5], [2.0, 1.0], [-1.0, 1.0]])
    stack = _kernel_null_field_stack(on_axis, positions, order=2)
    assert stack.shape == (3, 3)
    # All rows must share the same L2 norm (KILO L2-equalization).
    norms = np.linalg.norm(stack, axis=1)
    np.testing.assert_allclose(norms, norms[0], rtol=1e-12)


def test_kernel_order_3_returns_six_rows() -> None:
    """All 6 derivative rows are kept when no weight vector vanishes."""

    on_axis = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.complex128)
    # Positions with non-zero x*y, x^2, y^2, x, y for every row.
    positions = np.array([[1.0, 1.0], [-1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
    stack = _kernel_null_field_stack(on_axis, positions, order=3)
    assert stack.shape == (6, 4)


def test_kernel_order_3_drops_zero_weight_rows() -> None:
    """Cross-axis positions drop the xy row since each position has x=0 or y=0."""

    on_axis = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.complex128)
    positions = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    stack = _kernel_null_field_stack(on_axis, positions, order=3)
    # on-axis + x + y + x^2 + y^2 = 5 (xy drops because every position has x*y=0).
    assert stack.shape == (5, 4)


def test_kernel_order_4_returns_ten_rows() -> None:
    on_axis = np.array([1.0 + 0.1j] * 5, dtype=np.complex128)
    rng = np.random.default_rng(0)
    positions = rng.normal(size=(5, 2))
    stack = _kernel_null_field_stack(on_axis, positions, order=4)
    assert stack.shape == (10, 5)


def test_kernel_skips_zero_weight_rows() -> None:
    """A row whose weight vector is all-zero should be silently dropped."""

    on_axis = np.array([1.0 + 0j, 1.0 + 0j, 1.0 + 0j], dtype=np.complex128)
    # All sub-apertures on the y-axis only — x weights all zero.
    positions = np.array([[0.0, 1.0], [0.0, -1.0], [0.0, 0.5]])
    stack = _kernel_null_field_stack(on_axis, positions, order=2)
    # order=2: on-axis + x-weighted (zero norm, dropped) + y-weighted = 2 rows
    assert stack.shape == (2, 3)


def test_kernel_invalid_order_rejected() -> None:
    on_axis = np.array([1.0 + 0j], dtype=np.complex128)
    positions = np.zeros((1, 2))
    with pytest.raises(ValueError, match="kernel_order must be 0, 2, 3, or 4"):
        _kernel_null_field_stack(on_axis, positions, order=1)


def test_real_clements_decomposition_uses_zero_internal_phase() -> None:
    theta = 0.37
    c = np.cos(theta)
    s = np.sin(theta)
    target = np.array(
        [
            [c, s, 0.0],
            [-s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.complex128,
    )

    decomp = _decompose_real_clements(target, atol=1.0e-12)

    np.testing.assert_allclose(decomp.phi, 0.0, atol=0.0)
    reconstructed = _build_unitary_stack_numpy(
        params_vec=np.concatenate([decomp.theta, decomp.phi, decomp.alpha]),
        n_modes=3,
        wavelength_grid_um=(0.95, 1.0, 1.05),
        wl_design_um=1.0,
        dac_bits=None,
        chromaticity_params=ChipOptimizationParams(
            n_modes=3,
            n_bright_ports=1,
            n_dark_ports=2,
            wl_design_um=1.0,
            chip_chromaticity_model="parametric",
            phase_chromaticity_model="fixed_opd_neff",
        ),
    )
    for wavelength_index in range(reconstructed.shape[2]):
        np.testing.assert_allclose(
            np.abs(reconstructed[:, :, wavelength_index]),
            np.abs(target),
            atol=1.0e-12,
        )


def test_ideal_kernel_basis_uses_svd_principal_components() -> None:
    design_field = np.array([1.0, 0.7, 1.3, 0.5], dtype=np.complex128)[:, np.newaxis]
    positions = np.array(
        [[-1.0, -0.4], [-0.2, 0.7], [0.8, -0.1], [1.5, 0.9]],
        dtype=np.float64,
    )
    stack = _kernel_null_field_stack(design_field, positions, order=2)
    vectors = stack.reshape(stack.shape[0], stack.shape[1], -1)
    matrix = np.moveaxis(vectors, 1, 0).reshape(stack.shape[1], -1)
    expected_u, expected_singular_values, _vh = np.linalg.svd(
        matrix,
        full_matrices=True,
    )

    basis, singular_values, rank = _stellar_subspace_basis(
        design_field=design_field,
        positions=positions,
        kernel_order=2,
        rank_rtol=1.0e-12,
    )

    assert rank == 3
    np.testing.assert_allclose(singular_values, expected_singular_values)
    expected_projector = expected_u[:, :rank] @ expected_u[:, :rank].conj().T
    actual_projector = basis[:, :rank] @ basis[:, :rank].conj().T
    np.testing.assert_allclose(actual_projector, expected_projector, atol=1.0e-12)
    assert abs(np.vdot(expected_u[:, 0], basis[:, 0])) == pytest.approx(1.0)


def test_real_clements_decomposition_rejects_complex_target() -> None:
    target = np.eye(3, dtype=np.complex128)
    target[0, 0] = 1.0j

    with pytest.raises(ValueError, match="real-valued target unitary"):
        _decompose_real_clements(target, atol=1.0e-12)


def test_kernel_multi_wavelength_pol_preserved() -> None:
    """Stack broadcasts over (n_wl, n_pol) trailing axes correctly."""

    on_axis = np.ones((4, 3, 2), dtype=np.complex128)
    positions = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    stack = _kernel_null_field_stack(on_axis, positions, order=2)
    assert stack.shape == (3, 4, 3, 2)
    # Row 0 should be the unmodified on-axis field.
    np.testing.assert_array_equal(stack[0], on_axis)


def test_tracker_piston_basis_expands_mode_splitter_physical_modes() -> None:
    state = replace(
        SimulationState.empty({"wavelength_grid_um": (1.25,)}),
        geometry=Geometry(
            n_apertures=2,
            components={
                "quadrature_split": {
                    "n_input_modes": 4,
                    "n_output_modes": 8,
                    "copies": 2,
                }
            },
        ),
    )

    basis = _tracker_piston_basis_from_state(state, n_chip_modes=8)

    assert basis.source == "geometry.quadrature_split"
    assert basis.n_physical_modes == 4
    assert basis.physical_basis.shape == (4, 3)
    assert basis.chip_basis.shape == (8, 3)
    np.testing.assert_allclose(basis.chip_basis[0], basis.chip_basis[2])
    np.testing.assert_allclose(basis.chip_basis[1], basis.chip_basis[3])
    np.testing.assert_allclose(basis.chip_basis[4], basis.chip_basis[6])
    np.testing.assert_allclose(basis.chip_basis[5], basis.chip_basis[7])


def test_tracker_piston_basis_uses_partial_splitter_physical_indices() -> None:
    state = replace(
        SimulationState.empty({"wavelength_grid_um": (1.25,)}),
        geometry=Geometry(
            n_apertures=2,
            components={
                "partial_split": {
                    "n_input_modes": 4,
                    "n_output_modes": 6,
                    "copies": 2,
                    "physical_mode_indices": np.array([0, 0, 1, 2, 2, 3]),
                }
            },
        ),
    )

    basis = _tracker_piston_basis_from_state(state, n_chip_modes=6)

    assert basis.source == "geometry.partial_split"
    assert basis.n_physical_modes == 4
    assert basis.physical_basis.shape == (4, 3)
    assert basis.chip_basis.shape == (6, 3)
    np.testing.assert_allclose(basis.chip_basis[0], basis.chip_basis[1])
    np.testing.assert_allclose(basis.chip_basis[3], basis.chip_basis[4])


def test_optimizer_stack_adds_weighted_disk_sample_rows() -> None:
    on_axis = np.ones((4, 2, 1), dtype=np.complex128) / 2.0
    positions = np.array(
        [[0.0, 0.0], [1.0, 0.5], [-0.7, 1.2], [0.2, -1.1]],
        dtype=np.float64,
    )
    params = ChipOptimizationParams(
        n_modes=4,
        n_bright_ports=2,
        n_dark_ports=2,
        wl_design_um=1.25,
        kernel_order=2,
        disk_n_rings=1,
        disk_n_azimuths=2,
        disk_weight=0.25,
    )

    stack = _optimizer_null_field_stack(
        on_axis_field=on_axis,
        params=params,
        aperture_positions_pupil_m=positions,
        wavelength_grid_um=(1.20, 1.30),
        sub_diameters_m=np.ones(4, dtype=np.float64),
        stellar_radius_rad=1.0e-7,
    )

    assert stack.shape == (7, 4, 2, 1)
    on_axis_norm = np.linalg.norm(stack[0])
    # The three kernel rows stay unit-weighted; four disk rows are scaled
    # by sqrt(disk_weight).
    kernel_norms = np.sqrt(np.sum(np.abs(stack[:3]) ** 2, axis=(1, 2, 3)))
    disk_norms = np.sqrt(np.sum(np.abs(stack[3:]) ** 2, axis=(1, 2, 3)))
    np.testing.assert_allclose(kernel_norms, on_axis_norm)
    np.testing.assert_allclose(
        disk_norms,
        0.5 * on_axis_norm,
        rtol=1.0e-12,
    )


def test_delay_state_fields_replay_geometric_delay_phase() -> None:
    wavelengths_um = (1.50, 1.55, 1.60)
    field = np.ones((2, 3, 1), dtype=np.complex128)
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
        "azimuth_deg": 0.0,
        "fixed_delay_line_loss_db_per_telescope": None,
        "chromatic_control": "multi_wavelength_group_delay",
        "reference_wavelength_um": 1.55,
        "per_mode_field_amplitude_applied": True,
    }
    state = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    state = replace(
        state,
        scene=Scene(star_jmag=4.0, altitude_deg=0.0, azimuth_deg=0.0),
        geometry=Geometry(
            n_apertures=2,
            aperture_positions_enu_m=aperture_positions_enu_m,
        ),
        field=Field(amplitudes=field, wavelength_grid_um=wavelengths_um),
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
    params = ChipOptimizationParams(
        n_modes=2,
        n_bright_ports=1,
        n_dark_ports=1,
        wl_design_um=1.55,
        delay_state_n_azimuths=2,
    )

    states = _delay_state_fields_from_state(
        state=state,
        field_array=field,
        params=params,
        wavelength_grid_um=wavelengths_um,
    )

    assert states is not None
    assert states.shape == (2, 2, 3, 1)
    scales = _delay_state_transport_scales_from_state(
        state=state,
        field_shape=field.shape,
        params=params,
        wavelength_grid_um=wavelengths_um,
    )
    assert scales is not None
    np.testing.assert_allclose(states[0, :, :, 0], scales[0].T, atol=1.0e-12)
    assert not np.allclose(states[0], field)
    assert not np.allclose(states[1], field)


def test_delay_state_transport_scales_are_absolute() -> None:
    wavelengths_um = (1.50, 1.55)
    aperture_positions_enu_m = np.array(
        [[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    delay_diag = {
        "fiber_lengths_m": (1.0, 1.0),
        "n_eff": 1.0003,
        "phase_index_ref": 1.0003,
        "group_index_ref": 1.0004,
        "dispersion_ps_nm_km": 0.0,
        "attenuation_db_per_m": 0.0,
        "altitude_deg": 0.0,
        "azimuth_deg": 0.0,
        "fixed_delay_line_loss_db_per_telescope": (0.0, 6.0),
        "chromatic_control": "none",
        "reference_wavelength_um": 1.55,
        "per_mode_field_amplitude_applied": True,
    }
    state = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    state = replace(
        state,
        scene=Scene(star_jmag=4.0, altitude_deg=0.0, azimuth_deg=0.0),
        geometry=Geometry(
            n_apertures=2,
            aperture_positions_enu_m=aperture_positions_enu_m,
        ),
        field=Field(
            amplitudes=np.ones((2, 2, 1), dtype=np.complex128),
            wavelength_grid_um=wavelengths_um,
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
    params = ChipOptimizationParams(
        n_modes=2,
        n_bright_ports=1,
        n_dark_ports=1,
        wl_design_um=1.55,
        delay_state_n_azimuths=2,
    )

    scales = _delay_state_transport_scales_from_state(
        state=state,
        field_shape=(2, 2, 1),
        params=params,
        wavelength_grid_um=wavelengths_um,
    )
    current_scale = _delay_state_current_transport_scale_from_state(
        state=state,
        field_shape=(2, 2, 1),
        params=params,
        wavelength_grid_um=wavelengths_um,
    )

    assert scales is not None
    assert current_scale is not None
    assert scales.shape == (2, 2, 2)
    assert current_scale.shape == (2, 2)
    np.testing.assert_allclose(np.abs(scales[:, :, 1]), np.sqrt(10.0 ** (-0.6)))
    np.testing.assert_allclose(np.abs(current_scale[:, 1]), np.sqrt(10.0 ** (-0.6)))


def test_delay_state_transport_scales_keep_attenuator_chromatic_phase() -> None:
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
        "azimuth_deg": 0.0,
        "fixed_delay_line_loss_db_per_telescope": (2.0, 2.0),
        "fixed_delay_line_loss_mode": "attenuator",
        "chromatic_control": "multi_wavelength_group_delay",
        "reference_wavelength_um": 1.55,
        "per_mode_field_amplitude_applied": True,
    }
    state = SimulationState.empty({"wavelength_grid_um": wavelengths_um})
    state = replace(
        state,
        scene=Scene(star_jmag=4.0, altitude_deg=0.0, azimuth_deg=0.0),
        geometry=Geometry(
            n_apertures=2,
            aperture_positions_enu_m=aperture_positions_enu_m,
        ),
        field=Field(
            amplitudes=np.ones((2, 3, 1), dtype=np.complex128),
            wavelength_grid_um=wavelengths_um,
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
    params = ChipOptimizationParams(
        n_modes=2,
        n_bright_ports=1,
        n_dark_ports=1,
        wl_design_um=1.55,
        delay_state_n_azimuths=2,
    )

    scales = _delay_state_transport_scales_from_state(
        state=state,
        field_shape=(2, 3, 1),
        params=params,
        wavelength_grid_um=wavelengths_um,
    )

    assert scales is not None
    expected_amp = np.sqrt(10.0 ** (-0.2))
    np.testing.assert_allclose(np.abs(scales), expected_amp)
    assert not np.allclose(scales[0], scales[1])
    assert abs(scales[0, 0, 1] - expected_amp) > 1.0e-6


def test_optimizer_stack_averages_delay_states_by_field_amplitude() -> None:
    on_axis = np.ones((2, 2, 1), dtype=np.complex128)
    delay_states = np.stack(
        [
            on_axis,
            2.0 * on_axis,
        ],
        axis=0,
    )
    params = ChipOptimizationParams(
        n_modes=2,
        n_bright_ports=1,
        n_dark_ports=1,
        wl_design_um=1.25,
        delay_state_n_azimuths=2,
    )

    stack = _optimizer_null_field_stack(
        on_axis_field=on_axis,
        params=params,
        aperture_positions_pupil_m=None,
        wavelength_grid_um=(1.20, 1.30),
        sub_diameters_m=None,
        stellar_radius_rad=0.0,
        delay_state_fields=delay_states,
    )
    normalization_field = _normalization_field_array(on_axis, delay_states)

    assert stack.shape == (2, 2, 2, 1)
    np.testing.assert_allclose(stack[0], delay_states[0] / np.sqrt(2.0))
    np.testing.assert_allclose(stack[1], delay_states[1] / np.sqrt(2.0))
    assert np.sum(np.abs(normalization_field) ** 2) == pytest.approx(
        np.mean(np.sum(np.abs(delay_states) ** 2, axis=(1, 2, 3)))
    )


def test_loss_numpy_kernel_order_3_requires_positions() -> None:
    """kernel_order>0 with positions=None raises a clear error."""

    p = ChipOptimizationParams(
        n_modes=4, n_bright_ports=2, n_dark_ports=2,
        wl_design_um=1.25, kernel_order=3,
    )
    field = np.ones((4, 1, 1), dtype=np.complex128) / 2
    null_idx = _null_indices(p)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 2 * np.pi, 4 * 3 + 4)
    with pytest.raises(ValueError, match="aperture_positions_pupil_m"):
        _loss_numpy(x, field_array=field, wavelength_grid_um=(1.25,),
                    params=p, null_idx=null_idx)


def test_loss_numpy_disk_samples_require_positions_for_resolved_star() -> None:
    p = ChipOptimizationParams(
        n_modes=4,
        n_bright_ports=2,
        n_dark_ports=2,
        wl_design_um=1.25,
        disk_n_rings=1,
        disk_n_azimuths=2,
    )
    field = np.ones((4, 1, 1), dtype=np.complex128) / 2
    null_idx = _null_indices(p)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 2 * np.pi, 4 * 3 + 4)
    with pytest.raises(ValueError, match="aperture_positions_pupil_m"):
        _loss_numpy(
            x,
            field_array=field,
            wavelength_grid_um=(1.25,),
            params=p,
            null_idx=null_idx,
            sub_diameters_m=np.ones(4, dtype=np.float64),
            stellar_radius_rad=1.0e-7,
        )


def test_loss_numpy_kernel_order_sums_rows_over_wavelength_mean() -> None:
    p = ChipOptimizationParams(
        n_modes=4,
        n_bright_ports=2,
        n_dark_ports=2,
        wl_design_um=1.25,
        kernel_order=3,
    )
    rng = np.random.default_rng(5)
    field = rng.normal(size=(4, 3, 1)) + 1j * rng.normal(size=(4, 3, 1))
    field = field.astype(np.complex128)
    positions = rng.normal(size=(4, 2))
    null_idx = _null_indices(p)
    x = rng.uniform(0, 2 * np.pi, 4 * 3 + 4)

    loss = _loss_numpy(
        x,
        field_array=field,
        wavelength_grid_um=(1.20, 1.25, 1.30),
        params=p,
        null_idx=null_idx,
        aperture_positions_pupil_m=positions,
    )
    u_stack = _build_unitary_stack_numpy(
        params_vec=x,
        n_modes=p.n_modes,
        wavelength_grid_um=(1.20, 1.25, 1.30),
        wl_design_um=p.wl_design_um,
        dac_bits=p.dac_bits,
    )
    field_stack = _optimizer_null_field_stack(
        on_axis_field=field,
        params=p,
        aperture_positions_pupil_m=positions,
        wavelength_grid_um=(1.20, 1.25, 1.30),
        sub_diameters_m=None,
        stellar_radius_rad=0.0,
    )
    output = np.einsum("ijw,rjwp->riwp", u_stack, field_stack)
    leak_per_wl_per_row = np.sum(
        np.abs(output[:, null_idx, :, :]) ** 2,
        axis=(1, 3),
    )
    expected = float(np.sum(leak_per_wl_per_row, axis=0).mean())

    assert field_stack.shape[0] > 1
    assert loss == pytest.approx(expected, rel=1.0e-12)
    assert loss == pytest.approx(
        float(np.mean(leak_per_wl_per_row)) * field_stack.shape[0],
        rel=1.0e-12,
    )


def test_spectral_loss_p_norm_emphasizes_worst_wavelength() -> None:
    leakage = np.array([1.0e-6, 1.0e-6, 1.0e-3], dtype=np.float64)
    p_off = ChipOptimizationParams(
        n_modes=4,
        n_bright_ports=2,
        n_dark_ports=2,
        wl_design_um=1.25,
    )
    p_norm = ChipOptimizationParams(
        n_modes=4,
        n_bright_ports=2,
        n_dark_ports=2,
        wl_design_um=1.25,
        spectral_loss_mode="p_norm",
        spectral_loss_p=8.0,
    )

    mean_loss = _reduce_spectral_leakage_numpy(leakage, p_off)
    p_norm_loss = _reduce_spectral_leakage_numpy(leakage, p_norm)
    expected = float(
        np.max(leakage)
        * np.mean((leakage / np.max(leakage)) ** 8.0) ** (1.0 / 8.0)
    )

    assert mean_loss == pytest.approx(float(np.mean(leakage)))
    assert p_off.spectral_loss_mode == "off"
    assert p_norm_loss == pytest.approx(expected, rel=1.0e-12)
    assert p_norm_loss > mean_loss


def test_spectral_loss_edge_weighted_mean_emphasizes_band_edges() -> None:
    wavelength_grid_um = (1.20, 1.25, 1.30)
    leakage = np.array([1.0e-3, 1.0e-6, 1.0e-6], dtype=np.float64)
    params = ChipOptimizationParams(
        n_modes=4,
        n_bright_ports=2,
        n_dark_ports=2,
        wl_design_um=1.25,
        spectral_loss_mode="edge_weighted_mean",
        spectral_edge_weight_alpha=4.0,
        spectral_edge_weight_power=2.0,
    )

    weighted_loss = _reduce_spectral_leakage_numpy(
        leakage,
        params,
        wavelength_grid_um=wavelength_grid_um,
    )
    weights = np.array([5.0, 1.0, 5.0], dtype=np.float64)
    expected = float(np.sum(weights * leakage) / np.sum(weights))

    assert weighted_loss == pytest.approx(expected, rel=1.0e-12)
    assert weighted_loss > float(np.mean(leakage))


def test_target_null_depth_uses_reported_null_convention() -> None:
    field = np.full((4, 2, 1), 2.0 + 0.0j, dtype=np.complex128)
    loss = 8.0

    normalized = _normalized_loss_for_target(loss, field)
    reported = _reported_null_depth_for_target(loss, field)

    assert normalized == pytest.approx(loss / np.sum(np.abs(field) ** 2))
    assert reported == pytest.approx(loss / 16.0)
    assert _loss_meets_target(loss, field, target_null_depth=0.60)
    assert not _loss_meets_target(loss, field, target_null_depth=0.40)


def test_reported_null_depth_uses_per_wavelength_row_convention() -> None:
    field = np.full((4, 2, 1), 2.0 + 0.0j, dtype=np.complex128)
    loss = 8.0

    reported = _reported_null_depth_for_target(
        loss,
        field,
        n_objective_rows=3,
    )

    mean_input_power_per_wavelength = 4 * 4.0
    assert reported == pytest.approx(loss / (3.0 * mean_input_power_per_wavelength))


def test_loss_numpy_disk_samples_runs_when_positions_are_present() -> None:
    p = ChipOptimizationParams(
        n_modes=4,
        n_bright_ports=2,
        n_dark_ports=2,
        wl_design_um=1.25,
        disk_n_rings=1,
        disk_n_azimuths=2,
    )
    rng = np.random.default_rng(0)
    field = np.ones((4, 2, 1), dtype=np.complex128) / 2
    positions = rng.normal(size=(4, 2))
    null_idx = _null_indices(p)
    x = rng.uniform(0, 2 * np.pi, 4 * 3 + 4)
    loss = _loss_numpy(
        x,
        field_array=field,
        wavelength_grid_um=(1.20, 1.30),
        params=p,
        null_idx=null_idx,
        aperture_positions_pupil_m=positions,
        sub_diameters_m=np.ones(4, dtype=np.float64),
        stellar_radius_rad=1.0e-7,
    )
    assert np.isfinite(loss)
    assert loss > 0


def test_scipy_stage_with_kernel_order_3_runs_end_to_end(tmp_path: Path) -> None:
    """The scipy chip stage accepts kernel_order=3 and produces an optimum."""

    params = ChipOptimizationParams(
        n_modes=4, n_bright_ports=2, n_dark_ports=2,
        wl_design_um=1.25, target_null_depth=1e-12,
        max_iter=200, n_restarts=2, seed=0, kernel_order=3,
    )
    ctx = RunContext(
        rng=np.random.default_rng(0), config_hash="abc",
        sweep_coord_tuple=(), instance_id="chip_opt", run_dir=tmp_path,
    )
    stage = ChipOptimizationScipy(params=params.model_dump(), context=ctx)

    wl_grid = (1.20, 1.25, 1.30)
    state = SimulationState.empty(grid={"wavelength_grid_um": wl_grid})
    amps = np.ones((4, 3, 1), dtype=np.complex128) / 2
    positions = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    state = replace(state, field=Field(amplitudes=amps, wavelength_grid_um=wl_grid))
    state = replace(state, geometry=Geometry(aperture_positions_pupil_m=positions))

    out = stage.apply(state)
    payload = next(iter(out.results.components.values()))
    # The optimizer should at least produce a candidate; the value will be
    # higher than on-axis-only because we're enforcing 5 additional
    # derivative constraints on a 4-mode mesh (which has only 16 DOFs).
    assert payload["optimization_iterations"] > 0
    assert np.isfinite(payload["optimization_loss_final"])


def test_scipy_stage_with_disk_samples_runs_end_to_end(tmp_path: Path) -> None:
    params = ChipOptimizationParams(
        n_modes=4,
        n_bright_ports=2,
        n_dark_ports=2,
        wl_design_um=1.25,
        target_null_depth=1e-12,
        max_iter=40,
        n_restarts=1,
        seed=0,
        disk_n_rings=1,
        disk_n_azimuths=2,
    )
    ctx = RunContext(
        rng=np.random.default_rng(0), config_hash="abc",
        sweep_coord_tuple=(), instance_id="chip_opt", run_dir=tmp_path,
    )
    stage = ChipOptimizationScipy(params=params.model_dump(), context=ctx)

    wl_grid = (1.20, 1.25, 1.30)
    state = SimulationState.empty(grid={"wavelength_grid_um": wl_grid})
    amps = np.ones((4, 3, 1), dtype=np.complex128) / 2
    positions = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    state = replace(
        state,
        scene=Scene(star_angular_diameter_mas=1.0),
        field=Field(amplitudes=amps, wavelength_grid_um=wl_grid),
        geometry=Geometry(
            aperture_positions_pupil_m=positions,
            effective_collecting_area_m2=4.0,
        ),
    )

    out = stage.apply(state)
    payload = next(iter(out.results.components.values()))
    assert payload["optimization_iterations"] > 0
    assert np.isfinite(payload["optimization_loss_final"])


def test_chip_opt_quantize_no_wrap_only_dac_grid() -> None:
    """chip_optimization._quantize_phases ROUNDS to the DAC grid but does
    NOT wrap to ``[0, 2*pi)``.

    Wrapping happens at the call site that also applies the chromatic
    rescaling (``_build_unitary_stack_numpy`` for the scipy backend, the
    kernel's own ``_quantize_phases`` for the deployment side). The
    torch backend rounds its final iterate to the DAC grid via
    this helper without wrapping, because they publish an
    ``optimal_u_stack`` built from the same unwrapped phases the
    autograd objective minimized — wrapping here would shift the
    deployed chromatic chip away from the optimizer's operating point.
    """

    rng = np.random.default_rng(7)
    # BFGS-perturbed iterate that ranges outside [0, 2*pi).
    raw = rng.uniform(-2.0 * np.pi, 4.0 * np.pi, size=24)
    dac_bits = 8

    q_opt = _quantize_phases(raw, dac_bits)

    # On the DAC grid:
    step = 2.0 * np.pi / (1 << dac_bits)
    np.testing.assert_allclose(q_opt, step * np.round(raw / step), atol=0.0, rtol=0.0)
    # NOT wrapped: negative inputs stay negative, super-2pi stays super-2pi.
    assert q_opt.min() < 0.0
    assert q_opt.max() > 2.0 * np.pi


def test_chip_opt_numpy_stack_matches_kernel_offdesign() -> None:
    """The scipy backend's numpy reference unitary must match the kernel
    stack at off-design wavelengths once the optimizer chooses negative
    phases. The wrap that makes this true lives in
    ``_build_unitary_stack_numpy`` (after DAC quantization, before the
    per-wavelength rescaling), mirroring the kernel's own
    quantize-then-wrap-then-scale path."""

    from nullsim.stages.chip.kernel_mzi_mesh import (
        _build_unitary_stack as kernel_build_stack,
        _quantize_phases as kernel_quantize,
    )
    from nullsim.stages.chip_optimization import _clements_order

    rng = np.random.default_rng(11)
    n_modes = 4
    n_mzi = n_modes * (n_modes - 1) // 2
    params_vec = rng.uniform(-2.0 * np.pi, 4.0 * np.pi, size=2 * n_mzi + n_modes)
    wl_design_um = 1.25
    wl_grid_um = (1.10, 1.25, 1.40)
    dac_bits = 8

    stack_opt = _build_unitary_stack_numpy(
        params_vec=params_vec,
        n_modes=n_modes,
        wavelength_grid_um=wl_grid_um,
        wl_design_um=wl_design_um,
        dac_bits=dac_bits,
    )

    # Drive the kernel through its own quantize (which wraps), then build.
    kernel_quantized = kernel_quantize(params_vec, dac_bits)
    theta = kernel_quantized[0:n_mzi]
    phi = kernel_quantized[n_mzi : 2 * n_mzi]
    alpha = kernel_quantized[2 * n_mzi : 2 * n_mzi + n_modes]
    order = _clements_order(n_modes)
    stack_kernel = kernel_build_stack(
        theta=theta, phi=phi, alpha=alpha, order=order, n_modes=n_modes,
        wavelength_grid_um=wl_grid_um, wl_design_um=wl_design_um,
        rescale_per_wavelength=True,
    )

    # All wavelengths — including off-design — must agree to numerical
    # precision. Without the wrap inside _build_unitary_stack_numpy, the
    # off-design slices diverge by O(1).
    np.testing.assert_allclose(stack_opt, stack_kernel, atol=1e-12, rtol=1e-12)


def test_delay_state_replay_and_chained_splitters_preserve_aperture_map() -> None:
    """Selective and chained mode splitters must map each copy back to its
    originating physical aperture in both deployed delay stages and optimizer
    delay-state replay."""

    from pathlib import Path
    import tempfile

    from nullsim.pipeline import RunContext
    from nullsim.stages._mode_splitter import (
        aperture_indices_for_chip_modes,
        splitter_physical_indices,
    )
    from nullsim.stages.delay_lines.geometric import GeometricDelayLines
    from nullsim.stages.injection.mode_splitter import ModeSplitter

    def _ctx(name: str) -> RunContext:
        return RunContext(
            run_dir=Path(tempfile.gettempdir()),
            rng=np.random.default_rng(0),
            config_hash="test",
            sweep_coord_tuple=(),
            instance_id=name,
        )

    pos_enu = np.array([[0.0, 0.0, 0.0], [85.0, 0.0, 0.0]], dtype=np.float64)
    wl = (1.25,)
    base = replace(
        SimulationState.empty({"wavelength_grid_um": wl}),
        scene=Scene(altitude_deg=60.0, azimuth_deg=0.0),
        geometry=Geometry(
            n_apertures=2,
            aperture_positions_enu_m=pos_enu,
            aperture_positions_pupil_m=pos_enu,
        ),
        throughput=Throughput(wavelength_grid_um=wl, transmission_fraction=(1.0,)),
        field=Field(
            amplitudes=np.ones((2, 1, 1), dtype=np.complex128),
            wavelength_grid_um=wl,
        ),
    )

    split1 = ModeSplitter(
        {"copies": 3, "split_mode_indices": (0,)}, context=_ctx("split1")
    ).apply(base)
    delay_cfg = {
        "max_delay_m": 200.0,
        "fiber_lengths_m": (10.0, 10.0),
        "attenuation_db_per_m": 0.02,
        "n_eff": 1.4682,
        "dispersion_ps_nm_km": 0.0,
        "chromatic_control": "none",
    }
    split1_az90 = replace(split1, scene=Scene(altitude_deg=60.0, azimuth_deg=90.0))
    deployed = GeometricDelayLines(delay_cfg, context=_ctx("delay1")).apply(split1_az90)
    deployed_ratios = np.abs(deployed.field.amplitudes[:, 0, 0]) / np.abs(
        split1_az90.field.amplitudes[:, 0, 0]
    )

    split1_az0 = GeometricDelayLines(delay_cfg, context=_ctx("delay1")).apply(split1)
    scales = _delay_state_transport_scales_from_state(
        state=split1_az0,
        field_shape=split1_az0.field.amplitudes.shape,
        params=ChipOptimizationParams(
            n_modes=4,
            n_bright_ports=1,
            n_dark_ports=3,
            wl_design_um=1.25,
            delay_state_n_azimuths=4,
        ),
        wavelength_grid_um=wl,
    )
    assert scales is not None
    np.testing.assert_allclose(np.abs(scales[1, 0, :]), deployed_ratios, rtol=1e-12)

    split2 = ModeSplitter(
        {"copies": 3, "split_mode_indices": (3,)}, context=_ctx("split2")
    ).apply(split1)
    ap_idx = aperture_indices_for_chip_modes(split2, 6, 2)
    phys = splitter_physical_indices(split2, 6)
    assert ap_idx is not None and phys is not None
    np.testing.assert_array_equal(ap_idx, np.array([0, 0, 0, 1, 1, 1]))
    np.testing.assert_array_equal(phys[0], np.array([0, 0, 0, 1, 1, 1]))
    delayed2 = GeometricDelayLines(
        {
            "max_delay_m": 200.0,
            "fiber_lengths_m": (10.0, 10.0),
            "attenuation_db_per_m": 0.0,
            "fixed_delay_line_loss_db_per_telescope": (2.0, 0.0),
        },
        context=_ctx("delay2"),
    ).apply(split2)
    ratios2 = np.abs(delayed2.field.amplitudes[:, 0, 0]) / np.abs(
        split2.field.amplitudes[:, 0, 0]
    )
    expected = 10.0 ** (-2.0 / 20.0)
    np.testing.assert_allclose(
        ratios2, [expected, expected, expected, 1.0, 1.0, 1.0], rtol=1e-12
    )

    # Mid-chain static factor, unequal branch isometry, and closed-loop collapse.
    from nullsim.stages._static_field import chip_static_field_factors
    from nullsim.stages.background.nayra_sky import _splitter_isometry
    from nullsim.stages.fringe_tracking.closed_loop import (
        _fibers_per_telescope,
        _physical_mode_collapse_matrix,
    )

    split_asym = ModeSplitter(
        {"copies": 3, "split_mode_indices": (0,)}, context=_ctx("split_asym")
    ).apply(split1)
    assert _fibers_per_telescope(split_asym, "ft") == 1
    collapse = _physical_mode_collapse_matrix(split_asym, 6, 2)
    np.testing.assert_array_equal(np.argmax(collapse, axis=1), np.array([0, 0, 0, 0, 0, 1]))
    iso = _splitter_isometry(split_asym, 6)
    np.testing.assert_allclose(iso.T @ iso, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(
        np.sum(iso**2, axis=1), [1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 3.0, 1.0 / 3.0, 1.0], atol=1e-12
    )
    mid_factor = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.complex128)[:, None, None]
    state_mid = replace(
        split_asym,
        field=replace(split_asym.field, components={"mid": {"static_field_factor": mid_factor}}),
    )
    fac, _ = chip_static_field_factors(
        state_mid, n_arms=1, n_wl=1, n_chip_modes=6, design_index=None
    )
    assert fac is not None
    np.testing.assert_allclose(fac[0, 0, :], [1.0, 1.0, 1.0, 2.0, 3.0, 4.0])


def test_disk_coherence_rows_sum_to_the_disk_averaged_leak() -> None:
    """The disk-coherence rows' summed port power equals a brute-force
    Cartesian average over the stellar disk of |u . s(alpha)|^2, with static
    per-mode phases carried, for each wavelength and arm; a point source
    gives the on-axis row alone."""

    from nullsim.physics.ruilier_cassaing import angular_coupling_amplitude
    from nullsim.stages.chip_optimization import _disk_coherence_field_stack

    rng = np.random.default_rng(3)
    n_modes = 4
    positions = np.array([[-40.0, -1.0], [-38.0, 1.5], [41.0, 0.5], [39.0, -2.0]])
    diameters = np.full(n_modes, 3.0)
    wavelengths_um = (1.2, 1.3)
    field = (rng.uniform(0.5, 1.0, (n_modes, 2, 2)) * np.exp(1j * rng.uniform(0, 6, (n_modes, 2, 2))))
    radius_rad = 1.2e-3 / 206265.0
    stack = _disk_coherence_field_stack(
        field,
        positions,
        wavelength_grid_um=wavelengths_um,
        sub_diameters_m=diameters,
        stellar_radius_rad=radius_rad,
        n_radial=81,
        n_pa=64,
    )
    q, _ = np.linalg.qr(rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes)))
    port = q[1]

    grid = np.linspace(-1.0, 1.0, 301)
    gx, gy = np.meshgrid(grid, grid)
    inside = gx**2 + gy**2 <= 1.0
    ax, by = gx[inside] * radius_rad, gy[inside] * radius_rad
    for w, wl_um in enumerate(wavelengths_um):
        wl = wl_um * 1.0e-6
        envelope = np.asarray(
            angular_coupling_amplitude(np.hypot(ax, by)[:, None], diameters[None, :], wl)
        )
        phase = np.exp(2j * np.pi * (np.outer(ax, positions[:, 0]) + np.outer(by, positions[:, 1])) / wl)
        for p in range(2):
            samples = field[:, w, p][None, :] * envelope * phase
            brute = np.mean(np.abs(samples @ port) ** 2)
            rows = stack[:, :, w, p] @ port
            np.testing.assert_allclose(np.sum(np.abs(rows) ** 2), brute, rtol=2.0e-3)

    point = _disk_coherence_field_stack(
        field, positions, wavelength_grid_um=wavelengths_um, sub_diameters_m=diameters,
        stellar_radius_rad=0.0, n_radial=21, n_pa=16,
    )
    np.testing.assert_allclose(point, field[np.newaxis], rtol=0.0, atol=1.0e-15)


def test_deployed_null_matches_sensitivity_reduction_for_unequal_arms() -> None:
    """Static limit, two arms at 9:1 power with different static phases: the
    chip stage's deployed on-axis null equals sensitivity's ideal chip null,
    and its disk-integrated minus on-axis null equals sensitivity's disk
    floor. Equal arm votes or a disk denominator of the disk's own surviving
    power would both break the equalities."""

    from nullsim.physics.planet_throughput import compute_planet_throughput_vs_separation
    from nullsim.physics.stellar_disk import disk_radial_quadrature
    from nullsim.stages.chip_optimization import (
        _band_leak,
        _converged_disk_coherence_grid,
        _disk_coherence_field_stack,
        _source_leak_per_wavelength,
    )
    from nullsim.stages.sensitivity.detection_curve import (
        _combine_realized_null_results,
        _ideal_realized_null_for_stack,
    )

    rng = np.random.default_rng(11)
    n_modes, wavelengths_um = 4, (1.15, 1.25, 1.35)
    n_wl = len(wavelengths_um)
    wavelengths_m = np.asarray(wavelengths_um) * 1.0e-6
    positions = np.array([[-10.0, 0.0], [10.0, 0.0], [0.0, 7.0], [0.0, -7.0]])
    diameters = np.full(n_modes, 8.0)
    coupling = np.array([0.80, 0.78, 0.82, 0.79])
    areas = np.full(n_modes, 50.0)
    base = np.sqrt(coupling * areas)
    diameter_rad = 10.0 / 206264806.2
    dark = np.array([2, 3])
    # Static arm factors (n_wl, M): 9:1 power, phases 0.05 rad apart.
    factors = [
        np.sqrt(share) * rng.uniform(0.95, 1.05, (n_wl, n_modes))
        * np.exp(1j * (offset + 0.05 * rng.normal(size=(n_wl, n_modes))))
        for share, offset in ((0.9, 0.0), (0.1, 0.4))
    ]
    field = np.stack([base[None, :] * f for f in factors], axis=-1).transpose(1, 0, 2)
    # A chip that nulls arm 0 exactly at every bin; arm 1 leaks.
    u_stack = np.empty((n_modes, n_modes, n_wl), dtype=np.complex128)
    for w in range(n_wl):
        v = field[:, w, 0] / np.linalg.norm(field[:, w, 0])
        q, _ = np.linalg.qr(np.column_stack([v, rng.normal(size=(n_modes, 3))]))
        u_stack[:, :, w] = q.conj().T
    arm_wl_weights = np.array([[0.30, 0.32, 0.28], [0.03, 0.04, 0.03]])
    arm_wl_weights /= arm_wl_weights.sum()

    per_arm = tuple(
        _ideal_realized_null_for_stack(
            u_stack=u_stack,
            stellar_field=(base[None, :] * factors[a])[np.newaxis],
            dark_indices=dark,
            wavelength_weights=arm_wl_weights[a] / arm_wl_weights[a].sum(),
        )
        for a in range(2)
    )
    ideal = _combine_realized_null_results(
        per_arm, arm_wl_weights.sum(axis=1), arm_wl_weights.sum(axis=0),
        arm_wl_weights=arm_wl_weights,
    ).ideal_null_depth
    nodes, node_weights = disk_radial_quadrature(diameter_rad, 32)
    floor = 0.0
    for a in range(2):
        throughput = compute_planet_throughput_vs_separation(
            u_stack=u_stack, wavelengths_m=wavelengths_m, positions_m=positions,
            dark_indices=dark, coupling_per_sub=coupling, sub_areas_m2=areas,
            sub_diameters_m=diameters, separations_rad=np.concatenate([[0.0], nodes]),
            n_pa_samples=128, input_transport_scales=factors[a][np.newaxis],
            wavelength_weights=arm_wl_weights[a],
        )
        floor += arm_wl_weights[a].sum() * (node_weights @ throughput[1:] - throughput[0])

    grid = _converged_disk_coherence_grid(
        field[np.newaxis], positions, wavelength_grid_um=wavelengths_um,
        sub_diameters_m=diameters, stellar_radius_rad=0.5 * diameter_rad,
        n_radial=41, n_pa=16,
    )
    disk_rows = _disk_coherence_field_stack(
        field, positions, wavelength_grid_um=wavelengths_um, sub_diameters_m=diameters,
        stellar_radius_rad=0.5 * diameter_rad, n_radial=grid[0], n_pa=grid[1],
    )
    reference = np.sum(np.abs(field) ** 2, axis=0)[np.newaxis]
    (on_axis,) = _source_leak_per_wavelength(
        u_stack, field[np.newaxis, np.newaxis], reference, arm_wl_weights, (dark,)
    )
    (disk,) = _source_leak_per_wavelength(
        u_stack, disk_rows[np.newaxis], reference, arm_wl_weights, (dark,)
    )
    assert 1.0e-4 < ideal < 1.0e-2  # arm 1 leaks; arm 0 is nulled
    assert _band_leak(on_axis, arm_wl_weights) == pytest.approx(ideal, rel=1.0e-12)
    # The radial trapezoid and sensitivity's Gauss-Legendre nodes agree to
    # the trapezoid's O(n^-2) error.
    assert floor > 1.0e-2
    assert _band_leak(disk, arm_wl_weights) - _band_leak(on_axis, arm_wl_weights) == (
        pytest.approx(floor, rel=2.0e-3)
    )


def test_converged_disk_grid_refines_an_aliased_angle_count() -> None:
    """A 38 mas star on a 90 m pair at 1.2 um aliases at 16 angles (leak
    0.451 against a converged 0.4996). The run's grid refines it; keeping the
    grid fixed warns under the stage's parameter names."""

    from nullsim.stages.chip_optimization import (
        _converged_disk_coherence_grid,
        _disk_coherence_field_stack,
    )

    positions = np.array([[-45.0, 0.0], [45.0, 0.0]])
    field = np.ones((2, 1, 1), dtype=np.complex128)
    kwargs = dict(
        wavelength_grid_um=(1.2,), sub_diameters_m=np.full(2, 1.0),
        stellar_radius_rad=19.0 / 206264806.2,
    )
    port = np.array([1.0, -1.0]) / np.sqrt(2.0)

    def leak(n_radial: int, n_pa: int) -> float:
        rows = _disk_coherence_field_stack(
            field, positions, n_radial=n_radial, n_pa=n_pa, **kwargs
        )
        return float(np.sum(np.abs(rows[:, :, 0, 0] @ port) ** 2) / 2.0)

    n_radial, n_pa = _converged_disk_coherence_grid(
        field[np.newaxis], positions, n_radial=41, n_pa=16, **kwargs
    )
    assert leak(41, 16) == pytest.approx(0.451, abs=1.0e-3)
    assert n_pa > 16
    assert leak(n_radial, n_pa) == pytest.approx(0.4996, abs=1.0e-3)
    with pytest.warns(UserWarning, match="disk_coherence_n_pa=16"):
        assert _converged_disk_coherence_grid(
            field[np.newaxis], positions, n_radial=41, n_pa=16, fixed=True, **kwargs
        ) == (41, 16)


def test_zero_weight_bin_reports_its_physical_leak() -> None:
    """A bin with zero photon weight (a masked band edge) still publishes its
    physical leak per bin; only the band value drops it."""

    from nullsim.stages.chip_optimization import _band_leak, _source_leak_per_wavelength

    u = np.repeat(np.eye(2, dtype=np.complex128)[:, :, None], 2, axis=2)
    field = np.zeros((2, 2, 1), dtype=np.complex128)
    field[0, 0, 0] = 1.0  # bin 0: all power to the bright port
    field[1, 1, 0] = 1.0  # bin 1: all power to the dark port
    reference = np.sum(np.abs(field) ** 2, axis=0)[np.newaxis]
    weights = np.array([[1.0, 0.0]])
    (per_bin,) = _source_leak_per_wavelength(
        u, field[np.newaxis, np.newaxis], reference, weights, (np.array([1]),)
    )
    np.testing.assert_array_equal(per_bin, [0.0, 1.0])
    assert _band_leak(per_bin, weights) == 0.0


def test_zero_weight_bin_pools_power_across_states_and_arms() -> None:
    """A masked bin's leak is the summed port power over the summed reference
    power: here half the reference power leaks in each delay state, with
    unequal arms and states, so the bin reads 0.5 (a mean power times a mean
    fractional leak reads 0.5625)."""

    from nullsim.stages.chip_optimization import _source_leak_per_wavelength

    u = np.eye(2, dtype=np.complex128)[:, :, None]
    field = np.zeros((2, 1, 2, 1, 2), dtype=np.complex128)  # (S, R, M, W, P)
    field[0, 0, :, 0, 0] = (0.0, 1.0)  # state 0: arm 0 all dark, P = 1
    field[0, 0, :, 0, 1] = (1.0, 0.0)  #          arm 1 all bright, P = 1
    field[1, 0, :, 0, 0] = (np.sqrt(2.0), np.sqrt(2.0))  # state 1: P = 4, half dark
    field[1, 0, :, 0, 1] = (1.0, 1.0)  #                  P = 2, half dark
    reference = np.sum(np.abs(field[:, 0]) ** 2, axis=1)
    (per_bin,) = _source_leak_per_wavelength(
        u, field, reference, np.zeros((2, 1)), (np.array([1]),)
    )
    assert per_bin[0] == pytest.approx(0.5, rel=1.0e-14)
