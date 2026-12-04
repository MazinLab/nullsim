"""The torch characterization optimizer's fused callbacks and start pool.

The speed restructure must not change what SLSQP sees: one memoized forward
serves the objective, the null constraint, and both Jacobians, and pooled
starts must return what the serial loop returns.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pytest

from nullsim.physics import characterization_torch as ct
from nullsim.physics.characterization import (
    CharacterizationResult,
    _n_params,
    _null_depth,
    _throughput,
    _total_power,
    build_unitary_from_params,
)
from nullsim.physics.fringe_observability import differential_piston_basis

torch = pytest.importorskip("torch")

N_MODES = 4
WAVELENGTHS_M = np.array([1.20e-6, 1.25e-6, 1.30e-6])
SPECTRO_IDX = np.array([3])


def _problem(**overrides):
    rng = np.random.default_rng(11)

    def field(rows):
        z = rng.standard_normal((rows, N_MODES)) + 1j * rng.standard_normal((rows, N_MODES))
        return z / np.linalg.norm(z)

    stars = [field(2) for _ in WAVELENGTHS_M]
    planets = [field(1)[0] for _ in WAVELENGTHS_M]
    kwargs = dict(
        stellar_field=stars[1],
        planet_field=planets[1],
        n_modes=N_MODES,
        dark_idx=np.array([], dtype=np.intp),
        spectro_idx=SPECTRO_IDX,
        # Three bright ports for three differential piston modes keep the
        # tracker Fisher matrix full rank; a rank-deficient one puts roundoff
        # eigenvalues into the CRLB loss, where any two evaluation paths differ.
        bright_idx=np.array([0, 1, 2]),
        null_floor=1.0e-4,
        n_restarts=2,
        seed=5,
        max_iter=12,
        throughput_weight=2.0,
        bright_weight=0.05,
        snr_proxy_weight=4.0,
        initial_params=(),
        n_params=_n_params(N_MODES),
        build_unitary_from_params=build_unitary_from_params,
        throughput_fn=_throughput,
        null_depth_fn=_null_depth,
        total_power_fn=_total_power,
        result_cls=CharacterizationResult,
        dac_bits=16,
        wl_design_m=1.25e-6,
        wavelengths_m=WAVELENGTHS_M,
        stellar_fields_per_wl=stars,
        planet_fields_per_wl=planets,
        stellar_weights_per_wl=[1.0, 2.0, 1.5],
        planet_weights_per_wl=[1.0, 1.0, 1.0],
        deployment_wavelengths_m=WAVELENGTHS_M,
        tracker_piston_basis=differential_piston_basis(N_MODES),
        tracker_field=stars[1][0],
        tracker_wavelength_m=1.25e-6,
        tracker_observability_weight=1.0e-2,
        tracker_observability_crlb_weight=1.0e-3,
    )
    kwargs.update(overrides)
    return kwargs


def _separate_evaluations(fn, x):
    """The pre-fusion callbacks: a no-grad value pass and one fresh pass per Jacobian."""

    with torch.no_grad():
        objective, leak = fn(torch.from_numpy(x.copy()))
    grads = []
    for output in (0, 1):
        p = torch.from_numpy(x.copy()).requires_grad_(True)
        fn(p)[output].backward()
        grads.append(p.grad.numpy().copy())
    return float(objective), float(leak), grads[0], grads[1]


def _numpy_stellar_leak(problem, x):
    """Weighted spectro-port stellar leak rebuilt from the numpy unitary stack."""

    stack = ct._native_u_stack_numpy(
        x, N_MODES, WAVELENGTHS_M, wl_design_m=1.25e-6, torch_mod=torch
    )
    weights = np.asarray(problem["stellar_weights_per_wl"])
    weights = weights / weights.sum()
    leak = 0.0
    for w, (weight, star) in enumerate(zip(weights, problem["stellar_fields_per_wl"])):
        out = star @ stack[:, :, w].T
        leak += weight * np.sum(np.abs(out[:, SPECTRO_IDX]) ** 2) / np.sum(np.abs(star) ** 2)
    return leak


def test_fused_callbacks_match_separate_evaluations_at_several_points(monkeypatch):
    calls = []
    real_minimize = ct.minimize

    def capture(fun, x0, *args, **kwargs):
        calls.append(kwargs | {"fun": fun})
        return real_minimize(fun, x0, *args, **kwargs)

    monkeypatch.setattr(ct, "minimize", capture)
    problem = _problem(n_restarts=1)
    ct.optimize_torch(**problem, n_workers=1)

    slsqp = [c for c in calls if c.get("method") == "SLSQP"]
    assert len(slsqp) >= 2  # design-bin continuation, then the full band
    null_floor = problem["null_floor"]
    rng = np.random.default_rng(3)
    for call in slsqp[:2]:
        objective, objective_grad = call["fun"], call["jac"]
        constraint = call["constraints"][0]
        fn = objective_grad.__self__._fn
        for k in range(4):
            x = rng.uniform(0.0, 2.0 * np.pi, problem["n_params"])
            # Vary the call order so the memo serves some requests and not others.
            if k % 2:
                g_cons = constraint["jac"](x)
                g_obj = objective_grad(x)
                value, cons = objective(x), constraint["fun"](x)
            else:
                value, cons = objective(x), constraint["fun"](x)
                g_obj = objective_grad(x)
                g_cons = constraint["jac"](x)
            ref_value, ref_leak, ref_g_obj, ref_g_leak = _separate_evaluations(fn, x)
            np.testing.assert_allclose(value, ref_value, rtol=1e-12, atol=0.0)
            np.testing.assert_allclose(cons, null_floor - ref_leak, rtol=1e-12, atol=1e-18)
            np.testing.assert_allclose(g_obj, ref_g_obj, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(g_cons, -ref_g_leak, rtol=1e-12, atol=1e-14)
        # The full-band leak is the physical spectro leak, rebuilt independently.
        if call is slsqp[1]:
            x = rng.uniform(0.0, 2.0 * np.pi, problem["n_params"])
            np.testing.assert_allclose(
                null_floor - constraint["fun"](x), _numpy_stellar_leak(problem, x), rtol=1e-12
            )


@pytest.fixture
def fresh_pool():
    yield
    if ct._START_POOL is not None:
        ct._START_POOL[1].shutdown()
        ct._START_POOL = None


def test_pooled_starts_return_the_serial_result(fresh_pool):
    serial = ct.optimize_torch(**_problem(), n_workers=1)
    pooled = ct.optimize_torch(**_problem(), n_workers=2)
    assert ct._START_POOL is not None and ct._START_POOL[0] == 2

    np.testing.assert_allclose(pooled.params, serial.params, rtol=0.0, atol=1e-12)
    for name in ("spectro_null_depth", "spectro_throughput", "objective_value",
                 "constraint_margin", "optimizer_objective_value"):
        np.testing.assert_allclose(getattr(pooled, name), getattr(serial, name), rtol=1e-12)
    assert pooled.optimization_success == serial.optimization_success
    assert pooled.n_restarts_completed == serial.n_restarts_completed


@pytest.mark.parametrize("n_star_rows", [1, 2])
def test_tracker_regularization_requires_an_explicit_on_axis_field(n_star_rows):
    # Even a one-row stellar stack can be an off-axis disk mode.
    problem = _problem(tracker_field=None)
    problem["stellar_field"] = problem["stellar_field"][:n_star_rows]
    with pytest.raises(ValueError, match="tracker_field is required"):
        ct.optimize_torch(**problem, n_workers=1)


def _total_power_crashing_in_workers(fields, name):
    if multiprocessing.parent_process() is not None:
        os._exit(3)
    return _total_power(fields, name)


def _total_power_raising_in_workers(fields, name):
    if multiprocessing.parent_process() is not None:
        raise RuntimeError("start failed")
    return _total_power(fields, name)


@pytest.mark.parametrize(
    ("total_power_fn", "error"),
    [
        (_total_power_crashing_in_workers, BrokenProcessPool),
        (_total_power_raising_in_workers, RuntimeError),
    ],
)
def test_a_failed_start_pool_is_discarded_and_the_next_call_gets_a_fresh_one(
    fresh_pool, total_power_fn, error
):
    with pytest.raises(error):
        ct.optimize_torch(**_problem(total_power_fn=total_power_fn), n_workers=2)
    assert ct._START_POOL is None

    result = ct.optimize_torch(**_problem(), n_workers=2)
    assert np.all(np.isfinite(result.params))


def test_a_failed_forward_does_not_attach_its_key_to_the_previous_results():
    calls = []

    def fn(p):
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("transient")
        return (p**2).sum(), p.sum()

    memo = ct._ObjectiveAndLeak(fn, 1.0, torch)
    x1, x2 = np.zeros(3), np.ones(3)
    assert memo.objective(x1) == 0.0
    with pytest.raises(RuntimeError):
        memo.objective(x2)
    assert memo.objective(x2) == 3.0
    np.testing.assert_array_equal(memo.objective_grad(x2), 2.0 * x2)


def test_objective_jacobian_alone_does_not_differentiate_the_leak():
    backward_calls = []

    class Probe(torch.autograd.Function):
        @staticmethod
        def forward(ctx, p):
            return p.clone()

        @staticmethod
        def backward(ctx, g):
            backward_calls.append(None)
            return g

    memo = ct._ObjectiveAndLeak(lambda p: ((p**2).sum(), Probe.apply(p).sum()), 1.0, torch)
    x = np.arange(3.0)
    memo.objective(x), memo.constraint(x)
    np.testing.assert_array_equal(memo.objective_grad(x), 2.0 * x)
    assert not backward_calls
    np.testing.assert_array_equal(memo.constraint_grad(x), -np.ones(3))
    assert len(backward_calls) == 1


def test_analytic_start_keeps_the_nullspace_of_coherent_splitter_copies():
    # Two sub-apertures, each split into two coherent copies: modes (0, 2) and (1, 3).
    physical = np.stack([
        np.array([1.0, np.exp(1j * f), 1.0, np.exp(1j * f)]) / 2.0
        for f in np.linspace(-0.3, 0.3, 7)
    ])
    lam, vecs = np.linalg.eigh(physical.conj().T @ physical)
    factor = (vecs[:, lam > 1e-6] * np.sqrt(lam[lam > 1e-6])).T
    # A square-root factor also carries rows of relative amplitude ~1e-8 from
    # roundoff eigenvalues, outside the copies' span (Codex review 2, item 15).
    roundoff = 1e-8 * np.array([[1, 0, -1, 0], [0, 1j, 0, -1j]]) / np.sqrt(2.0)
    stellar = np.vstack([factor, roundoff])

    assert ct._right_nullspace(stellar).shape[1] == 2
    start = ct._spectro_row_space_canonical_start(
        n_modes=4,
        spectro_idx=np.array([3]),
        bright_idx=np.array([0, 1, 2]),
        stellar_fields=[stellar],
        planet_fields=[np.array([1.0, 1.0, -1.0, 1.0]) / 2.0],
        stellar_weights=None,
        planet_weights=None,
        initial_params=None,
        build_unitary_from_params=build_unitary_from_params,
    )
    assert start is not None
    spectro_row = build_unitary_from_params(start, 4)[3]
    assert np.max(np.abs(physical @ spectro_row)) < 1e-7


def test_candidate_validity_excludes_only_the_null_margin():
    # An unreachable null floor fails optimization_success but leaves the
    # candidate valid; an unreachable tracker bound invalidates it.
    no_null = ct.optimize_torch(**_problem(null_floor=1e-30, n_restarts=1), n_workers=1)
    assert not no_null.optimization_success
    assert no_null.candidate_valid

    no_tracker = ct.optimize_torch(
        **_problem(n_restarts=1, tracker_observability_crlb_constraint_nm=1e-9), n_workers=1
    )
    assert not no_tracker.optimization_success
    assert not no_tracker.candidate_valid
