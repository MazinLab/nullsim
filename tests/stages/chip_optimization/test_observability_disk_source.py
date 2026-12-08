"""Observability regularizers on a resolved star (observability_source = "disk")."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nullsim.physics.fringe_observability import (  # noqa: E402
    differential_piston_basis,
    partially_coherent_channel_count_response,
)
from nullsim.pipeline import Scene  # noqa: E402
from nullsim.stages.chip_optimization import (  # noqa: E402
    _disk_coherence_field_stack,
    _tracker_piston_basis_from_state,
)
from nullsim.stages.chip_optimization.torch import (  # noqa: E402
    ChipOptimizationTorch,
    _amplitude_observability_matrix_torch,
    _tracker_observability_losses_torch,
    _tracker_observability_matrix_torch,
    _tracker_observability_singular_values_torch,
)

sys.path.insert(0, str(Path(__file__).parent))
from test_backends_agree import _broadband_kernel_state, _context  # noqa: E402

_N_MODES = 4
_WAVELENGTHS_M = np.array([1.20e-6, 1.25e-6, 1.30e-6])
_BRIGHT = np.array([0, 1, 2])
_EPS = 1.0e-12


def _unitaries(seed: int) -> np.ndarray:
    """``(W, M, M)`` random unitaries."""

    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(3, _N_MODES, _N_MODES)) + 1j * rng.normal(
        size=(3, _N_MODES, _N_MODES)
    )
    return np.stack([np.linalg.qr(m)[0] for m in raw])


def _t(x: np.ndarray):
    return torch.from_numpy(np.ascontiguousarray(x))


def _matrix_kwargs(u: np.ndarray, field: np.ndarray) -> dict:
    """Torch helper kwargs for ``u`` ``(W, M, M)`` and a field ``(W, M, P[, K])``."""

    return dict(
        u_r=_t(u.real), u_i=_t(u.imag),
        field_r_by_wl=_t(field.real), field_i_by_wl=_t(field.imag),
        wavelengths_m=_t(_WAVELENGTHS_M),
        bright_indices=_t(_BRIGHT),
        piston_basis=_t(differential_piston_basis(_N_MODES)),
        eps=_EPS,
        torch_mod=torch,
    )


def test_disk_row_matrices_match_the_partially_coherent_primitive() -> None:
    """Rows on a trailing field axis add their powers and derivatives per arm
    before whitening, exactly as the physics primitive counts them."""

    rng = np.random.default_rng(3)
    u = _unitaries(seed=4)
    rows = rng.normal(size=(3, _N_MODES, 2, 5)) + 1j * rng.normal(size=(3, _N_MODES, 2, 5))
    kwargs = _matrix_kwargs(u, rows)
    basis = differential_piston_basis(_N_MODES)
    floor = 1.0e-3
    piston = _tracker_observability_matrix_torch(**kwargs).numpy()
    amplitude = _amplitude_observability_matrix_torch(
        **{k: v for k, v in kwargs.items() if k not in ("wavelengths_m", "bright_indices",
                                                         "piston_basis")},
        port_indices=kwargs["bright_indices"],
        amplitude_basis=kwargs["piston_basis"],
        power_floor_fraction=floor,
    ).numpy()

    for arm in range(2):
        response = partially_coherent_channel_count_response(
            u_stack=np.moveaxis(u, 0, 2),
            field_rows=np.transpose(rows[:, :, arm, :], (2, 1, 0)),
            wavelengths_m=_WAVELENGTHS_M,
            port_indices=_BRIGHT,
            wavelength_groups=tuple(np.array([w]) for w in range(3)),
            counts_per_power=np.ones((3, 3)),
        )
        power = response.expected_counts[:, np.newaxis]
        # Torch rows are (wavelength, port, arm); the primitive's (channel, port).
        np.testing.assert_allclose(
            piston.reshape(3, 3, 2, -1)[:, :, arm].reshape(9, -1),
            response.response_counts_per_m @ basis * 1.0e-9 / np.sqrt(power),
            rtol=1e-10,
        )
        arm_power = np.repeat(np.sum(np.abs(rows[:, :, arm, :]) ** 2, axis=(1, 2)), 3)
        np.testing.assert_allclose(
            amplitude.reshape(3, 3, 2, -1)[:, :, arm].reshape(9, -1),
            response.response_counts_per_fractional_intensity @ basis
            / np.sqrt(power + floor * arm_power[:, np.newaxis]),
            rtol=1e-10,
        )


def test_one_disk_row_is_the_point_source() -> None:
    rng = np.random.default_rng(8)
    u = _unitaries(seed=9)
    field = rng.normal(size=(3, _N_MODES, 2)) + 1j * rng.normal(size=(3, _N_MODES, 2))
    groups = (_t(np.array([0, 1])), _t(np.array([2])))
    for extra in ({}, {"channel_groups": groups}, {"power_floor_fraction": 1.0e-3}):
        point = _tracker_observability_matrix_torch(**_matrix_kwargs(u, field), **extra)
        row = _tracker_observability_matrix_torch(
            **_matrix_kwargs(u, field[..., np.newaxis]), **extra
        )
        np.testing.assert_allclose(row.numpy(), point.numpy(), rtol=1e-11, atol=1e-25)


def test_disk_row_tracker_penalty_gradient_matches_finite_difference() -> None:
    rng = np.random.default_rng(12)
    u = _unitaries(seed=13)
    rows = rng.normal(size=(3, _N_MODES, 1, 3)) + 1j * rng.normal(size=(3, _N_MODES, 1, 3))

    def loss(u_r):
        kwargs = _matrix_kwargs(u, rows)
        kwargs["u_r"] = u_r
        return _tracker_observability_losses_torch(
            **kwargs, min_singular_per_nm=1.0e-2, target_rms_nm=1.0e-3, compute_crlb=True,
        )[1]

    u_r = _t(u.real).clone().requires_grad_(True)
    loss(u_r).backward()
    step = 1.0e-7
    for index in ((0, 1, 2), (2, 0, 3)):
        plus, minus = _t(u.real).clone(), _t(u.real).clone()
        plus[index] += step
        minus[index] -= step
        fd = (loss(plus) - loss(minus)).item() / (2.0 * step)
        assert u_r.grad[index].item() == pytest.approx(fd, rel=1e-5)


def _resolved_star_state():
    # Two-meter baselines and a 40 mas star: the disk fringe phase is near one
    # radian at the limb, so the disk visibly fills a point source's nulls.
    return replace(_broadband_kernel_state(), scene=Scene(star_angular_diameter_mas=40.0))


def _optimize(tmp_path: Path, state, **extra) -> dict:
    params = dict(
        n_modes=4, n_bright_ports=3, n_dark_ports=1, wl_design_um=1.25,
        max_iter=300, n_restarts=2, single_lambda_bootstrap=False, target_null_depth=1.0,
        tracker_observability_weight=1.0e-3,
        tracker_observability_min_singular_per_nm=1.0e-3,
        tracker_observability_crlb_weight=1.0,
        tracker_observability_crlb_target_nm=1.0e-3,
    ) | extra
    result = ChipOptimizationTorch(params, _context(tmp_path, instance_id="chip_opt")).apply(state)
    return next(v for k, v in result.results.components.items() if k.startswith("chip_optimization"))


def _disk_crlb_nm(payload: dict, state) -> float:
    """Tracker CRLB of the published chip with the star's disk as the source."""

    u = np.moveaxis(np.asarray(payload["optimal_u_stack"]), 2, 0)
    rows = _disk_coherence_field_stack(
        np.asarray(state.field.amplitudes),
        np.asarray(state.geometry.aperture_positions_pupil_m),
        wavelength_grid_um=state.field.wavelength_grid_um,
        sub_diameters_m=np.full(_N_MODES, np.sqrt(4.0 / np.pi)),
        stellar_radius_rad=20.0 * np.pi / 180.0 / 3600.0e3,
        n_radial=41,
        n_pa=16,
    )
    kwargs = _matrix_kwargs(u, np.transpose(rows, (2, 1, 3, 0)))
    kwargs["piston_basis"] = _t(_tracker_piston_basis_from_state(state, _N_MODES).chip_basis)
    values = _tracker_observability_singular_values_torch(**kwargs).numpy()
    return float(np.sqrt(np.mean(1.0 / values**2)))


def test_disk_observability_source_tunes_the_tracker_for_the_resolved_star(
    tmp_path: Path,
) -> None:
    state = _resolved_star_state()
    default = _optimize(tmp_path, state)
    on_axis = _optimize(tmp_path, state, observability_source="on_axis")
    disk = _optimize(tmp_path, state, observability_source="disk")

    # The default is the on-axis source, and publishes nothing new.
    np.testing.assert_array_equal(default["optimal_chip_params"], on_axis["optimal_chip_params"])
    assert "observability_source" not in default
    assert disk["observability_source"] == "disk"

    # The disk run's published CRLB is the disk's, and its chip tracks the
    # disk far better than the chip tuned on a point source.
    assert disk["tracker_observability_crlb_rms_nm_final"] == pytest.approx(
        _disk_crlb_nm(disk, state), rel=1e-4
    )
    assert _disk_crlb_nm(disk, state) < 0.5 * _disk_crlb_nm(on_axis, state)


def test_disk_observability_source_is_the_on_axis_source_for_a_point_star(
    tmp_path: Path,
) -> None:
    state = _broadband_kernel_state()
    on_axis = _optimize(tmp_path, state, max_iter=20)
    disk = _optimize(tmp_path, state, max_iter=20, observability_source="disk")
    np.testing.assert_array_equal(disk["optimal_chip_params"], on_axis["optimal_chip_params"])
