"""BLAS rank-two BFGS driver against scipy, and the torch restart pool."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import rosen, rosen_der

from nullsim.stages.chip_optimization._bfgs import minimize_bfgs


def _rosen_fg(x: np.ndarray) -> tuple[float, np.ndarray]:
    return float(rosen(x)), rosen_der(x)


def _iterates(implementation: str, x0: np.ndarray, maxiter: int):
    path: list[np.ndarray] = []

    def callback(intermediate_result) -> None:
        path.append(np.array(intermediate_result.x))

    result = minimize_bfgs(
        _rosen_fg, x0, maxiter=maxiter, callback=callback, implementation=implementation
    )
    return result, path


def test_blas_bfgs_tracks_scipy_bfgs_iterates_and_termination() -> None:
    x0 = np.linspace(-1.2, 1.1, 12)
    ref, ref_path = _iterates("scipy", x0, 400)
    new, new_path = _iterates("blas", x0, 400)
    for a, b in zip(ref_path[:10], new_path[:10], strict=True):
        np.testing.assert_allclose(b, a, rtol=1.0e-10, atol=1.0e-12)
    assert new.message == ref.message
    assert new.success == ref.success
    assert new.nit == ref.nit
    np.testing.assert_allclose(new.x, ref.x, atol=1.0e-8)


def test_blas_bfgs_reports_the_iteration_cap_like_scipy() -> None:
    x0 = np.linspace(-1.2, 1.1, 12)
    ref, _ = _iterates("scipy", x0, 7)
    new, _ = _iterates("blas", x0, 7)
    assert new.nit == ref.nit == 7
    assert new.message == ref.message
    assert not new.success
    np.testing.assert_allclose(new.x, ref.x, rtol=1.0e-10, atol=1.0e-12)
    np.testing.assert_allclose(new.hess_inv, ref.hess_inv, rtol=1.0e-9, atol=1.0e-12)


def test_torch_restart_pool_selects_the_serial_chip(tmp_path: Path) -> None:
    """Bootstrap and broadband restarts in a two-process pool reproduce the
    serial chip: same starts, same in-order selection, deterministic BFGS."""

    pytest.importorskip("torch")

    from nullsim.pipeline import RunContext
    from nullsim.stages.chip_optimization.torch import ChipOptimizationTorch
    from tests.stages.chip_optimization.test_backends_agree import (
        _broadband_kernel_state,
    )

    base = _broadband_kernel_state()
    amp = np.asarray(base.field.amplitudes, dtype=np.complex128)
    arm_b = amp * np.array([1.0, 0.8, 1.1, 0.9])[:, None, None]
    state = replace(
        base, field=replace(base.field, amplitudes=np.concatenate([amp, arm_b], axis=2))
    )
    params = {
        "n_modes": 4,
        "n_bright_ports": 2,
        "n_dark_ports": 2,
        "wl_design_um": 1.25,
        "max_iter": 25,
        "n_restarts": 3,
        "bootstrap_n_restarts": 2,
        "bootstrap_max_iter": 25,
        "joint_observability_crlb_weight": 0.01,
        "joint_observability_port_set": "bright_dark",
        "joint_observability_n_spectral_channels": 1,
        "capture_convergence_history": True,
        "target_null_depth": 1.0e-30,
    }

    def run(n_workers: int) -> dict:
        context = RunContext(
            rng=np.random.default_rng(0),
            config_hash="restart-pool",
            sweep_coord_tuple=(),
            instance_id="chip_opt_pool",
            run_dir=tmp_path,
        )
        out = ChipOptimizationTorch({**params, "n_workers": n_workers}, context).apply(state)
        return next(
            p for k, p in out.results.components.items() if k.startswith("chip_optimization")
        )

    serial, pooled = run(1), run(2)
    np.testing.assert_array_equal(
        np.asarray(pooled["optimal_chip_params"]), np.asarray(serial["optimal_chip_params"])
    )
    for key in ("optimization_loss_final", "optimization_iterations"):
        assert pooled[key] == serial[key]


def test_blas_bfgs_reports_a_callback_stop_like_scipy() -> None:
    def stop(intermediate_result) -> None:
        raise StopIteration

    x0 = np.linspace(-1.2, 1.1, 12)
    results = [
        minimize_bfgs(_rosen_fg, x0, maxiter=50, callback=stop, implementation=impl)
        for impl in ("scipy", "blas")
    ]
    assert [r.status for r in results] == [99, 99]
    assert not any(r.success for r in results)
    assert results[1].message == results[0].message
    assert results[1].nit == results[0].nit == 1


def test_restart_pool_yields_in_order_and_skips_a_failing_later_start(
    tmp_path: Path,
) -> None:
    """An early exit after the first start must not surface a later start's
    error, as in the serial path; reaching that start does surface it."""

    pytest.importorskip("torch")

    from nullsim.pipeline import RunContext
    from nullsim.stages.chip_optimization import _n_params
    from nullsim.stages.chip_optimization.torch import ChipOptimizationTorch
    from tests.stages.chip_optimization.test_backends_agree import (
        _broadband_kernel_state,
    )

    state = _broadband_kernel_state()
    context = RunContext(
        rng=np.random.default_rng(0),
        config_hash="restart-pool-order",
        sweep_coord_tuple=(),
        instance_id="chip_opt_pool_order",
        run_dir=tmp_path,
    )
    stage = ChipOptimizationTorch(
        {
            "n_modes": 4,
            "n_bright_ports": 2,
            "n_dark_ports": 2,
            "wl_design_um": 1.25,
            "max_iter": 3,
            "n_restarts": 2,
            "single_lambda_bootstrap": False,
            "n_workers": 2,
        },
        context,
    )
    good = np.random.default_rng(1).uniform(0.0, 2.0 * np.pi, _n_params(4))
    bad = np.zeros(3)  # wrong length: the child's objective raises

    results = stage._restart_results("broadband", [good, bad], None, state)
    first = next(results)
    assert first["x"].shape == good.shape
    results.close()

    results = stage._restart_results("broadband", [good, bad], None, state)
    next(results)
    with pytest.raises(Exception):
        next(results)
    results.close()


def test_torch_joint_rank_check_accepts_nearly_proportional_arms(tmp_path: Path) -> None:
    """Ill-conditioned is not impossible: arms differing at 1e-10 still give
    full structural rank, so the check must not reject them."""

    pytest.importorskip("torch")

    from nullsim.pipeline import Field, Geometry, RunContext, SimulationState, Throughput
    from nullsim.stages.chip_optimization.torch import ChipOptimizationTorch

    wl = (1.25,)
    amp = np.full((3, 1, 1), 1.0 / np.sqrt(3.0), dtype=np.complex128)
    arm_b = amp * (1.0 + 1.0e-10 * np.array([1.0, -1.0, 0.5]))[:, None, None]
    state = replace(
        SimulationState.empty({"wavelength_grid_um": wl}),
        field=Field(amplitudes=np.concatenate([amp, arm_b], axis=2), wavelength_grid_um=wl),
        throughput=Throughput(wavelength_grid_um=wl, transmission_fraction=(1.0,)),
        geometry=Geometry(
            aperture_positions_pupil_m=np.array(
                [[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64
            ),
        ),
    )
    context = RunContext(
        rng=np.random.default_rng(0),
        config_hash="joint-rank-near",
        sweep_coord_tuple=(),
        instance_id="chip_opt_joint_rank_near",
        run_dir=tmp_path,
    )
    stage = ChipOptimizationTorch(
        {
            "n_modes": 3,
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "n_spectro_ports": 1,
            "wl_design_um": 1.25,
            "max_iter": 1,
            "n_restarts": 1,
            "single_lambda_bootstrap": False,
            "joint_observability_crlb_weight": 0.01,
            "joint_observability_port_set": "bright_dark",
            "joint_observability_n_spectral_channels": 1,
        },
        context,
    )
    payload = next(
        p for k, p in stage.apply(state).results.components.items()
        if k.startswith("chip_optimization")
    )
    assert payload["joint_observability_structural_rank_bound"] == 4


def test_joint_rank_counts_arms_beyond_floating_point_backward_error() -> None:
    """Arms differing at 4e-13 are distinct (ill-conditioned, reported by the
    separation); a rescaled copy of one arm is within rounding and is not."""

    pytest.importorskip("torch")
    from nullsim.stages.chip_optimization.torch import _min_independent_arm_rows

    rng = np.random.default_rng(5)
    arm = rng.normal(size=3) + 1j * rng.normal(size=3)
    for second, expected in (
        (arm * (0.3 + 0.1j), 1),
        (arm + 4.0e-13 * (rng.normal(size=3) + 1j * rng.normal(size=3)), 2),
    ):
        field = np.stack([arm, second], axis=-1)[np.newaxis]  # (1, M, P)
        count, separation = _min_independent_arm_rows(field.real, field.imag, n_states=1)
        assert count == expected
        if expected == 2:
            assert separation < 1.0e-12
        else:
            assert separation == np.inf


def test_restart_pool_setup_failure_restores_the_thread_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pool that fails to start leaves the caller's thread variables as
    they were and nothing running."""

    pytest.importorskip("torch")

    import os

    from nullsim.pipeline import RunContext
    from nullsim.stages.chip_optimization import torch as torch_backend

    def refuse(*args, **kwargs):
        raise OSError("no processes")

    monkeypatch.setattr(torch_backend, "ProcessPoolExecutor", refuse)
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    context = RunContext(
        rng=np.random.default_rng(0), config_hash="pool-setup", sweep_coord_tuple=(),
        instance_id="chip_opt_pool_setup", run_dir=tmp_path,
    )
    stage = torch_backend.ChipOptimizationTorch(
        {"n_modes": 4, "n_bright_ports": 2, "n_dark_ports": 2, "wl_design_um": 1.25,
         "n_workers": 2},
        context,
    )
    results = stage._restart_results("broadband", [np.zeros(3)] * 2, None, None)
    with pytest.raises(OSError, match="no processes"):
        next(results)
    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert "MKL_NUM_THREADS" not in os.environ
