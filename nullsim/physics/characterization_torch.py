"""Torch autograd Jacobian backend for ``optimize_characterization``.

The characterization optimizer runs scipy SLSQP with both objective and
constraint Jacobians supplied by torch autograd. It evaluates the same
native Clements mesh as the detection optimizer and returns the chromatic
unitary stack it optimized so downstream characterization rates use the
same deployed mesh model.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from nullsim.physics.characterization import TrackerSource
from nullsim.physics.clements import PhysicalMZIChromaticity, decompose_clements
from nullsim.stages.chip_optimization import _canonicalize_clements_params
from nullsim.stages.chip_optimization.torch import (
    _clements_unitary_ri,
    _clements_unitary_ri_batched,
    _per_delay_state_torch,
    _regularized_singular_values_torch,
    _tracker_crlb_loss_from_singular_torch,
    _tracker_crlb_rms_nm_from_singular_values,
    _tracker_hinge_loss_from_singular_torch,
    _tracker_observability_crlb_loss_torch,
    _tracker_observability_loss_torch,
    _tracker_observability_matrix_torch,
    _tracker_observability_singular_values_torch,
    _tracker_per_state_singular_values_torch,
    _lazy_import_torch,
    _torch_compile_enabled,
    _worst_state_singular_summary,
)

_TWO_PI = 2.0 * np.pi


class _ObjectiveAndLeak:
    """SLSQP objective, null constraint, and both Jacobians from one forward.

    ``fn(params_t)`` returns ``(objective, stellar_leak, *extra)`` and the
    constraint is ``null_floor - stellar_leak``; each extra output is itself
    an inequality constraint (``output``, ``output_grad``), the per-state
    tracker CRLB bounds on a ``TrackerSource``. SLSQP asks for these four quantities
    through separate callbacks, mostly at the same point, so the last forward
    is memoized on ``x``: values are read from it, and the first Jacobian
    request for each output runs one backward pass on its graph, so a solver
    that never asks for the constraint Jacobian never pays for it. Values come from
    the grad-mode forward even when no Jacobian follows because, compiled,
    the ``no_grad`` graph of this objective measured 3.7x slower than the
    forward half of the grad-mode graph (3.2 against 0.87 ms at 24 modes and
    20 wavelengths) and gives the same value.
    """

    def __init__(self, fn: Any, null_floor: float, torch_mod: Any) -> None:
        self._fn = fn
        self._null_floor = float(null_floor)
        self._torch = torch_mod
        self._x: NDArray[np.float64] | None = None

    def _forward(self, x: NDArray[np.float64]) -> None:
        x = np.asarray(x, dtype=np.float64)
        if self._x is not None and np.array_equal(x, self._x):
            return
        p = self._torch.from_numpy(x.copy()).requires_grad_(True)
        outputs = tuple(self._fn(p))
        # Publish the key only with a successful forward's tensors.
        self._x, self._p, self._outputs = x.copy(), p, outputs
        self._grads: list[NDArray[np.float64] | None] = [None] * len(outputs)

    def objective(self, x: NDArray[np.float64]) -> float:
        self._forward(x)
        return float(self._outputs[0].detach())

    def constraint(self, x: NDArray[np.float64]) -> float:
        self._forward(x)
        return self._null_floor - float(self._outputs[1].detach())

    def _gradient(self, x: NDArray[np.float64], output: int) -> NDArray[np.float64]:
        self._forward(x)
        if self._grads[output] is None:
            (g,) = self._torch.autograd.grad(
                self._outputs[output], self._p, retain_graph=True
            )
            self._grads[output] = g.numpy().copy()
        return self._grads[output].copy()

    def objective_grad(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._gradient(x, 0)

    def constraint_grad(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return -self._gradient(x, 1)

    def output(self, x: NDArray[np.float64], index: int) -> float:
        self._forward(x)
        return float(self._outputs[index].detach())

    def output_grad(self, x: NDArray[np.float64], index: int) -> NDArray[np.float64]:
        return self._gradient(x, index)


class _Candidate(NamedTuple):
    """A deployed (DAC-quantized) start and how the selection rule scores it."""

    x: NDArray[np.float64]
    objective: float
    null_margin: float
    tracker_margin: float
    science_score: float
    feasible: bool
    key: tuple[int, float, float, float, float]


class _TrackerSourceTensors(NamedTuple):
    """A ``TrackerSource`` in the detection optimizer's channel layout:
    wavelength-major with delay states innermost, ``(W * S, M, P[, K])``."""

    field_r: Any
    field_i: Any
    wavelengths_m: Any
    channel_groups: tuple[Any, ...] | None
    n_states: int


def _tracker_source_tensors(
    source: TrackerSource, n_modes: int, torch_mod: Any
) -> _TrackerSourceTensors:
    fields = np.asarray(source.fields, dtype=np.complex128)
    wavelengths = np.asarray(source.wavelengths_m, dtype=np.float64)
    if (
        fields.ndim not in (4, 5)
        or wavelengths.ndim != 1
        or min(fields.shape[:2]) < 1
        or fields.shape[1] != wavelengths.size
        or fields.shape[2] != n_modes
        or not np.all(np.isfinite(wavelengths) & (wavelengths > 0.0))
    ):
        raise ValueError(
            "tracker_source.fields must be (n_states, n_wavelengths, "
            f"{n_modes}, n_arms[, n_rows]) on tracker_source.wavelengths_m (finite, "
            f"positive), with at least one state and wavelength; got {fields.shape} "
            f"on {wavelengths.shape}."
        )
    if source.channel_groups is not None:
        # The reducer normalizes every channel by the total wavelength count,
        # so the groups must partition the source's wavelengths.
        groups = [np.asarray(g) for g in source.channel_groups]
        if not (
            all(g.ndim == 1 and g.size > 0 and g.dtype.kind in "iu" for g in groups)
            and np.array_equal(np.sort(np.concatenate(groups)), np.arange(wavelengths.size))
        ):
            raise ValueError(
                "tracker_source.channel_groups must be non-empty one-dimensional "
                f"integer groups that partition the {wavelengths.size} source "
                "wavelengths."
            )
    n_states = int(fields.shape[0])
    rows = np.swapaxes(fields, 0, 1).reshape(-1, *fields.shape[2:])

    def t(x: NDArray[Any]) -> Any:
        return torch_mod.from_numpy(np.ascontiguousarray(x))

    return _TrackerSourceTensors(
        field_r=t(rows.real),
        field_i=t(rows.imag),
        wavelengths_m=t(np.repeat(wavelengths, n_states)),
        channel_groups=(
            None
            if source.channel_groups is None
            else tuple(t(np.asarray(g, dtype=np.int64)) for g in source.channel_groups)
        ),
        n_states=n_states,
    )


def _tracker_source_kwargs(
    u_r: Any,
    u_i: Any,
    source: _TrackerSourceTensors,
    *,
    piston_basis: Any,
    bright_indices: Any,
    eps: float,
    torch_mod: Any,
) -> dict[str, Any]:
    """Arguments of the detection optimizer's per-state tracker helpers for a
    chip stack ``(W, M, M)`` on the source wavelengths.

    The same arguments give ``_tracker_observability_matrix_torch`` per state
    (``_per_delay_state_torch``): the whitened bright-output piston response
    on the source, which a later objective term can reuse.
    """

    n_states = source.n_states
    return {
        "n_states": n_states,
        "u_r": u_r.repeat_interleave(n_states, dim=0),
        "u_i": u_i.repeat_interleave(n_states, dim=0),
        "field_r_by_wl": source.field_r,
        "field_i_by_wl": source.field_i,
        "wavelengths_m": source.wavelengths_m,
        "bright_indices": bright_indices,
        "piston_basis": piston_basis,
        "eps": float(eps),
        "channel_groups": source.channel_groups,
        "torch_mod": torch_mod,
    }


def tracker_singular_values_per_state(
    u_stack: NDArray[np.complex128],
    source: TrackerSource,
    *,
    piston_basis: NDArray[np.float64],
    bright_indices: NDArray[np.integer] | Sequence[int],
    eps: float = 1.0e-12,
) -> NDArray[np.float64]:
    """Tracker singular values per nm of every source state, ``(S, n_dof)``,
    for a deployed chip ``u_stack`` ``(M, M, W)`` on the source wavelengths:
    the values ``optimize_torch`` publishes, and the detection optimizer's
    for the same chip and source."""

    torch = _lazy_import_torch()
    u = np.moveaxis(np.asarray(u_stack, dtype=np.complex128), 2, 0)
    if u.ndim != 3 or u.shape[1] != u.shape[2]:
        raise ValueError(f"u_stack must be (M, M, W); got {np.shape(u_stack)}.")
    if u.shape[0] != np.asarray(source.wavelengths_m).size:
        # torch.einsum would broadcast a one-wavelength source over the stack.
        raise ValueError(
            f"u_stack has {u.shape[0]} wavelengths; the tracker source has "
            f"{np.asarray(source.wavelengths_m).size}."
        )
    tensors = _tracker_source_tensors(source, int(u.shape[1]), torch)
    with torch.no_grad():
        values = _tracker_per_state_singular_values_torch(
            **_tracker_source_kwargs(
                torch.from_numpy(np.ascontiguousarray(u.real)),
                torch.from_numpy(np.ascontiguousarray(u.imag)),
                tensors,
                piston_basis=torch.from_numpy(
                    np.ascontiguousarray(piston_basis, dtype=np.float64)
                ),
                bright_indices=torch.from_numpy(
                    np.asarray(bright_indices, dtype=np.int64)
                ),
                eps=eps,
                torch_mod=torch,
            )
        )
    return values.numpy().astype(np.float64, copy=False)


_START_POOL: tuple[int, ProcessPoolExecutor] | None = None


def _start_pool(n_workers: int) -> ProcessPoolExecutor:
    """Persistent spawn pool for SLSQP starts, reused across calls.

    Reuse keeps each worker's torch import and compiled graphs warm from one
    detection-curve anchor to the next. Workers run one intra-op thread: the
    24-mode objective is far too small for threaded kernels, and the sweep
    already runs one process per cell, so five cells fanning out five starts
    each stay at 25 busy cores.
    """

    global _START_POOL
    if _START_POOL is None or _START_POOL[0] != n_workers:
        if _START_POOL is not None:
            _START_POOL[1].shutdown()
        _START_POOL = (
            n_workers,
            ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_start_worker,
            ),
        )
    return _START_POOL[1]


def _discard_start_pool() -> None:
    global _START_POOL
    if _START_POOL is not None:
        pool, _START_POOL = _START_POOL[1], None
        pool.shutdown(wait=False, cancel_futures=True)


def _map_starts(
    n_workers: int,
    call_kwargs: dict[str, Any],
    starts: Sequence[NDArray[np.float64]],
) -> list[Any]:
    """Run starts in the pool; on any failure drop the pool and re-raise.

    A crashed worker leaves the executor broken, and a start that raises would
    otherwise leave the rest of the batch running in a pool the next call
    reuses. Outstanding futures are cancelled and the pool is shut down; a
    start already running finishes in its worker, which then exits.
    """

    futures: list[Any] = []
    try:
        pool = _start_pool(n_workers)
        futures = [pool.submit(_run_single_start, call_kwargs, x0) for x0 in starts]
        return [future.result() for future in futures]
    except BaseException:
        for future in futures:
            future.cancel()
        _discard_start_pool()
        raise


def _init_start_worker() -> None:
    _lazy_import_torch().set_num_threads(1)


def _run_single_start(call_kwargs: dict[str, Any], x0: NDArray[np.float64]) -> Any:
    return optimize_torch(**{**call_kwargs, "_single_start": x0})


def optimize_torch(
    *,
    stellar_field: NDArray[np.complex128],
    planet_field: NDArray[np.complex128],
    n_modes: int,
    dark_idx: NDArray[np.intp],
    spectro_idx: NDArray[np.intp],
    bright_idx: NDArray[np.intp],
    null_floor: float,
    n_restarts: int,
    seed: int | None,
    max_iter: int,
    throughput_weight: float,
    bright_weight: float,
    snr_proxy_weight: float,
    initial_params: Sequence[NDArray[np.float64] | Sequence[float]],
    n_params: int,
    build_unitary_from_params: Any,
    throughput_fn: Any,
    null_depth_fn: Any,
    total_power_fn: Any,
    result_cls: Any,
    dac_bits: int | None,
    wl_design_m: float | None = None,
    wavelengths_m: Sequence[float] | None = None,
    stellar_fields_per_wl: Sequence[NDArray[np.complex128]] | None = None,
    planet_fields_per_wl: Sequence[NDArray[np.complex128]] | None = None,
    stellar_weights_per_wl: Sequence[float] | None = None,
    planet_weights_per_wl: Sequence[float] | None = None,
    deployment_wavelengths_m: Sequence[float] | None = None,
    selection_wavelengths_m: Sequence[float] | None = None,
    selection_stellar_fields_per_wl: Sequence[NDArray[np.complex128]] | None = None,
    selection_planet_fields_per_wl: Sequence[NDArray[np.complex128]] | None = None,
    selection_stellar_weights_per_wl: Sequence[float] | None = None,
    selection_planet_weights_per_wl: Sequence[float] | None = None,
    tracker_piston_basis: NDArray[np.float64] | None = None,
    tracker_field: NDArray[np.complex128] | None = None,
    tracker_wavelength_m: float | None = None,
    tracker_observability_weight: float = 0.0,
    tracker_observability_min_singular_per_nm: float = 1.0e-3,
    tracker_observability_crlb_weight: float = 0.0,
    tracker_observability_crlb_target_nm: float = 100.0,
    tracker_observability_crlb_constraint_nm: float | None = None,
    tracker_observability_eps: float = 1.0e-12,
    tracker_source: TrackerSource | None = None,
    enforce_null_constraint: bool = True,
    n_workers: int = 1,
    compile_objective: bool = False,
    chromaticity: PhysicalMZIChromaticity | None = None,
    stellar_reference_power: float | None = None,
    _single_start: NDArray[np.float64] | None = None,
) -> Any:
    """Drive scipy SLSQP with torch-autograd objective/constraint Jacobians.

    The optimizer runs in the fast native torch Clements ordering. The result
    includes an ``optimal_u_stack`` evaluated from those same native params;
    characterization stages use that stack for broadband rates instead of
    rebuilding chromatic behavior from canonical design-wavelength params.

    ``build_unitary_from_params``, ``throughput_fn``, ``null_depth_fn``,
    ``total_power_fn``, ``result_cls`` are injected so this module does not
    need to reach back into ``characterization.py`` and create a circular
    import.

    With ``n_workers > 1`` the independent SLSQP starts run in a pool of
    single-threaded spawned processes (``_start_pool``); each worker rebuilds
    this call with ``_single_start`` set and returns that start's deployed
    candidate, and the parent selects among them exactly as the serial loop
    does.

    With ``tracker_source`` the tracker terms are the detection optimizer's
    (``chip_optimization.torch``): its per-state hinge and CRLB penalties on
    the source's fields or disk rows and spectral channels, with the chip's
    chromatic unitary at every source wavelength, acting on the worst state.
    Without it they are the legacy design-wavelength terms on
    ``tracker_field``, averaged over its states.
    """
    call_kwargs = dict(locals())
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1.")

    torch = _lazy_import_torch()

    star_fields = np.atleast_2d(np.asarray(stellar_field, dtype=np.complex128))
    planet_fields = np.atleast_2d(np.asarray(planet_field, dtype=np.complex128))
    ref_stellar_power = (
        float(stellar_reference_power)
        if stellar_reference_power is not None and float(stellar_reference_power) > 0.0
        else None
    )
    total_stellar = (
        ref_stellar_power
        if ref_stellar_power is not None
        else total_power_fn(star_fields, "stellar_field")
    )
    total_planet = total_power_fn(planet_fields, "planet_field")
    broadband_mode = (
        wl_design_m is not None
        and wavelengths_m is not None
        and stellar_fields_per_wl is not None
        and planet_fields_per_wl is not None
    )

    star_r_t = torch.from_numpy(np.ascontiguousarray(star_fields.real)).to(torch.float64)
    star_i_t = torch.from_numpy(np.ascontiguousarray(star_fields.imag)).to(torch.float64)
    planet_r_t = torch.from_numpy(np.ascontiguousarray(planet_fields.real)).to(torch.float64)
    planet_i_t = torch.from_numpy(np.ascontiguousarray(planet_fields.imag)).to(torch.float64)
    spectro_t = torch.from_numpy(np.ascontiguousarray(spectro_idx)).to(torch.long)
    bright_t = torch.from_numpy(np.ascontiguousarray(bright_idx)).to(torch.long)
    total_stellar_t = torch.tensor(total_stellar, dtype=torch.float64)
    total_planet_t = torch.tensor(total_planet, dtype=torch.float64)
    if broadband_mode:
        wavelengths_np = np.asarray(wavelengths_m, dtype=np.float64)
        if np.any(~np.isfinite(wavelengths_np)) or np.any(wavelengths_np <= 0.0):
            raise ValueError("wavelengths_m must contain positive finite values.")
        wl_scales_np, wl_kappas_np = _chromatic_factors_np(
            wavelengths_np, float(wl_design_m), chromaticity
        )
        star_fields_bb = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in stellar_fields_per_wl or ()
        ]
        planet_fields_bb = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in planet_fields_per_wl or ()
        ]
        if len(star_fields_bb) != wavelengths_np.size:
            raise ValueError("stellar_fields_per_wl length must match wavelengths_m.")
        if len(planet_fields_bb) != wavelengths_np.size:
            raise ValueError("planet_fields_per_wl length must match wavelengths_m.")
        star_r_wl_t = [
            torch.from_numpy(np.ascontiguousarray(field.real)).to(torch.float64)
            for field in star_fields_bb
        ]
        star_i_wl_t = [
            torch.from_numpy(np.ascontiguousarray(field.imag)).to(torch.float64)
            for field in star_fields_bb
        ]
        planet_r_wl_t = [
            torch.from_numpy(np.ascontiguousarray(field.real)).to(torch.float64)
            for field in planet_fields_bb
        ]
        planet_i_wl_t = [
            torch.from_numpy(np.ascontiguousarray(field.imag)).to(torch.float64)
            for field in planet_fields_bb
        ]
        total_stellar_wl_t = torch.tensor(
            [
                ref_stellar_power
                if ref_stellar_power is not None
                else total_power_fn(field, "stellar_fields_per_wl")
                for field in star_fields_bb
            ],
            dtype=torch.float64,
        )
        total_planet_wl_t = torch.tensor(
            [total_power_fn(field, "planet_fields_per_wl") for field in planet_fields_bb],
            dtype=torch.float64,
        )
        stellar_weights_t = torch.from_numpy(
            _normalized_weights_torch_input(
                stellar_weights_per_wl,
                wavelengths_np.size,
                name="stellar_weights_per_wl",
            )
        ).to(torch.float64)
        planet_weights_t = torch.from_numpy(
            _normalized_weights_torch_input(
                planet_weights_per_wl,
                wavelengths_np.size,
                name="planet_weights_per_wl",
            )
        ).to(torch.float64)
        wl_scales_t = torch.from_numpy(wl_scales_np).to(torch.float64)
        wl_kappas_t = _optional_tensor(wl_kappas_np, torch)
    else:
        star_r_wl_t = []
        star_i_wl_t = []
        planet_r_wl_t = []
        planet_i_wl_t = []
        total_stellar_wl_t = torch.empty((0,), dtype=torch.float64)
        total_planet_wl_t = torch.empty((0,), dtype=torch.float64)
        stellar_weights_t = torch.empty((0,), dtype=torch.float64)
        planet_weights_t = torch.empty((0,), dtype=torch.float64)
        wl_scales_t = torch.empty((0,), dtype=torch.float64)
        wl_kappas_t = None

    selection_args = (
        selection_wavelengths_m,
        selection_stellar_fields_per_wl,
        selection_planet_fields_per_wl,
    )
    selection_mode = any(arg is not None for arg in selection_args)
    if selection_mode and not all(arg is not None for arg in selection_args):
        raise ValueError(
            "selection_wavelengths_m, selection_stellar_fields_per_wl, and "
            "selection_planet_fields_per_wl must be provided together."
        )
    if selection_mode and wl_design_m is None:
        raise ValueError("selection_wavelengths_m requires wl_design_m.")
    if selection_mode:
        selection_wavelengths_np = np.asarray(
            selection_wavelengths_m,
            dtype=np.float64,
        )
        if (
            selection_wavelengths_np.ndim != 1
            or selection_wavelengths_np.size < 1
            or np.any(~np.isfinite(selection_wavelengths_np))
            or np.any(selection_wavelengths_np <= 0.0)
        ):
            raise ValueError("selection_wavelengths_m must be a positive 1-D array.")
        selection_star_fields = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in selection_stellar_fields_per_wl or ()
        ]
        selection_planet_fields = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in selection_planet_fields_per_wl or ()
        ]
        if len(selection_star_fields) != selection_wavelengths_np.size:
            raise ValueError(
                "selection_stellar_fields_per_wl length must match "
                "selection_wavelengths_m."
            )
        if len(selection_planet_fields) != selection_wavelengths_np.size:
            raise ValueError(
                "selection_planet_fields_per_wl length must match "
                "selection_wavelengths_m."
            )
        selection_star_r_wl_t = [
            torch.from_numpy(np.ascontiguousarray(field.real)).to(torch.float64)
            for field in selection_star_fields
        ]
        selection_star_i_wl_t = [
            torch.from_numpy(np.ascontiguousarray(field.imag)).to(torch.float64)
            for field in selection_star_fields
        ]
        selection_planet_r_wl_t = [
            torch.from_numpy(np.ascontiguousarray(field.real)).to(torch.float64)
            for field in selection_planet_fields
        ]
        selection_planet_i_wl_t = [
            torch.from_numpy(np.ascontiguousarray(field.imag)).to(torch.float64)
            for field in selection_planet_fields
        ]
        selection_total_stellar_wl_t = torch.tensor(
            [
                ref_stellar_power
                if ref_stellar_power is not None
                else total_power_fn(field, "selection_stellar_fields_per_wl")
                for field in selection_star_fields
            ],
            dtype=torch.float64,
        )
        selection_total_planet_wl_t = torch.tensor(
            [
                total_power_fn(field, "selection_planet_fields_per_wl")
                for field in selection_planet_fields
            ],
            dtype=torch.float64,
        )
        selection_stellar_weights_t = torch.from_numpy(
            _normalized_weights_torch_input(
                selection_stellar_weights_per_wl,
                selection_wavelengths_np.size,
                name="selection_stellar_weights_per_wl",
            )
        ).to(torch.float64)
        selection_planet_weights_t = torch.from_numpy(
            _normalized_weights_torch_input(
                selection_planet_weights_per_wl,
                selection_wavelengths_np.size,
                name="selection_planet_weights_per_wl",
            )
        ).to(torch.float64)
        selection_scales_np, selection_kappas_np = _chromatic_factors_np(
            selection_wavelengths_np, float(wl_design_m), chromaticity
        )
        selection_wl_scales_t = torch.from_numpy(
            selection_scales_np.astype(np.float64),
        ).to(torch.float64)
        selection_wl_kappas_t = _optional_tensor(selection_kappas_np, torch)
    else:
        selection_star_r_wl_t = []
        selection_star_i_wl_t = []
        selection_planet_r_wl_t = []
        selection_planet_i_wl_t = []
        selection_total_stellar_wl_t = torch.empty((0,), dtype=torch.float64)
        selection_total_planet_wl_t = torch.empty((0,), dtype=torch.float64)
        selection_stellar_weights_t = torch.empty((0,), dtype=torch.float64)
        selection_planet_weights_t = torch.empty((0,), dtype=torch.float64)
        selection_wl_scales_t = torch.empty((0,), dtype=torch.float64)
        selection_wl_kappas_t = None
    tracker_active = (
        tracker_observability_weight > 0.0
        or tracker_observability_crlb_weight > 0.0
        or tracker_observability_crlb_constraint_nm is not None
    )
    source_mode = tracker_active and tracker_source is not None
    if source_mode:
        if tracker_piston_basis is None or wl_design_m is None:
            raise ValueError(
                "tracker_piston_basis and wl_design_m are required with "
                "tracker_source."
            )
        tracker_src = _tracker_source_tensors(tracker_source, n_modes, torch)
        src_wl_np = np.asarray(tracker_source.wavelengths_m, dtype=np.float64)
        # One chromatic stack per point serves the science terms and the
        # tracker: the union of their wavelengths (KILO's science bins are
        # detector bins, so the union is the detector grid).
        if broadband_mode:
            union_wl_np = np.unique(np.concatenate([src_wl_np, wavelengths_np]))  # sorted
            src_idx_t = torch.from_numpy(np.searchsorted(union_wl_np, src_wl_np))
            sci_idx_t = torch.from_numpy(np.searchsorted(union_wl_np, wavelengths_np))
        else:
            union_wl_np = src_wl_np  # in the source's own order
            src_idx_t = torch.arange(src_wl_np.size)
            sci_idx_t = None
        union_scales_np, union_kappas_np = _chromatic_factors_np(
            union_wl_np, float(wl_design_m), chromaticity
        )
        union_scales_t = torch.from_numpy(union_scales_np.astype(np.float64))
        union_kappas_t = _optional_tensor(union_kappas_np, torch)
        src_scales_t = union_scales_t.index_select(0, src_idx_t)
        src_kappas_t = (
            None if union_kappas_t is None else union_kappas_t.index_select(0, src_idx_t)
        )
        src_basis_t = torch.from_numpy(
            np.ascontiguousarray(tracker_piston_basis, dtype=np.float64)
        )
        if src_basis_t.ndim != 2 or src_basis_t.shape[0] != n_modes:
            raise ValueError(
                "tracker_piston_basis must have shape "
                f"({n_modes}, n_differential_modes)."
            )
    if tracker_active and not source_mode:
        if tracker_piston_basis is None or tracker_wavelength_m is None:
            raise ValueError(
                "tracker_piston_basis and tracker_wavelength_m are required "
                "when characterization tracker observability is enabled."
            )
        basis_np = np.asarray(tracker_piston_basis, dtype=np.float64)
        if basis_np.ndim != 2 or basis_np.shape[0] != n_modes:
            raise ValueError(
                "tracker_piston_basis must have shape "
                f"({n_modes}, n_differential_modes)."
            )
        if tracker_field is None:
            # Same rule as optimize_characterization: no row of the stellar
            # field is reliably the on-axis star, since a physical disk stack
            # holds coherence eigenmodes and even a one-row stack can be an
            # off-axis disk mode.
            raise ValueError(
                "tracker_field is required when tracker observability is enabled."
            )
        field_np = np.asarray(tracker_field, dtype=np.complex128)
        if field_np.ndim == 1 and field_np.shape[0] == n_modes:
            field_3d = field_np[np.newaxis, np.newaxis, :]
        elif field_np.ndim == 2 and field_np.shape[0] == n_modes:
            field_3d = field_np.T[np.newaxis, :, :]
        elif (
            field_np.ndim == 3
            and field_np.shape[2] == n_modes
            and field_np.shape[0] >= 1
            and field_np.shape[1] >= 1
        ):
            field_3d = field_np
        else:
            raise ValueError(
                "tracker_field must have shape (n_modes,), "
                f"({n_modes}, n_arms), or (n_az, n_arms, {n_modes})."
            )
        n_tracker_arms = int(field_3d.shape[1])
        tracker_field_r_by_az = [
            torch.from_numpy(
                np.ascontiguousarray(field_3d[az_idx].real[:, :, np.newaxis], dtype=np.float64)
            )
            for az_idx in range(field_3d.shape[0])
        ]
        tracker_field_i_by_az = [
            torch.from_numpy(
                np.ascontiguousarray(field_3d[az_idx].imag[:, :, np.newaxis], dtype=np.float64)
            )
            for az_idx in range(field_3d.shape[0])
        ]
        tracker_basis_t = torch.from_numpy(np.ascontiguousarray(basis_np)).to(
            torch.float64
        )
        tracker_wavelengths_m_t = torch.full(
            (n_tracker_arms,),
            float(tracker_wavelength_m),
            dtype=torch.float64,
        )
    else:
        n_tracker_arms = 0
        tracker_field_r_by_az = []
        tracker_field_i_by_az = []
        tracker_basis_t = None
        tracker_wavelengths_m_t = None
    n_tracker_states = (
        tracker_src.n_states if source_mode else len(tracker_field_r_by_az)
    )

    def _union_stack(params_t: Any) -> tuple[Any, Any]:
        """The chip at every science and source wavelength, as deployed."""
        return _native_clements_unitary_stack_ri(
            params_t, n_modes, union_scales_t, torch_mod=torch, kappa_t=union_kappas_t
        )

    def _source_stack(params_t: Any) -> tuple[Any, Any]:
        return _native_clements_unitary_stack_ri(
            params_t, n_modes, src_scales_t, torch_mod=torch, kappa_t=src_kappas_t
        )

    def _source_terms_t(u_r: Any, u_i: Any) -> tuple[Any, Any, list[Any]]:
        """Tracker terms on the source for the chip ``(W, M, M)`` at its
        wavelengths: the worst-state hinge and CRLB penalties, as
        ``_tracker_worst_state_losses_torch`` forms them, and each state's
        hard bound ``1 - (CRLB / bound)^2``, all from one set of per-state
        response matrices (the bright-output piston response on the source,
        whitened by its power, ``_tracker_observability_matrix_torch``)."""
        kwargs = _tracker_source_kwargs(
            u_r,
            u_i,
            tracker_src,
            piston_basis=src_basis_t,
            bright_indices=bright_t,
            eps=tracker_observability_eps,
            torch_mod=torch,
        )
        n_states = kwargs.pop("n_states")
        matrices = _per_delay_state_torch(
            _tracker_observability_matrix_torch, n_states, **kwargs
        )
        singular = [
            _regularized_singular_values_torch(
                m, eps=float(tracker_observability_eps), torch_mod=torch
            )
            for m in matrices
        ]
        n_dof = int(src_basis_t.shape[1])

        def crlb(values: Any, target_nm: float) -> Any:
            return _tracker_crlb_loss_from_singular_torch(
                values,
                n_modes=n_dof,
                target_rms_nm=float(target_nm),
                eps=float(tracker_observability_eps),
                torch_mod=torch,
            )

        hinge = torch.stack([
            _tracker_hinge_loss_from_singular_torch(
                values,
                n_modes=n_dof,
                min_singular_per_nm=float(tracker_observability_min_singular_per_nm),
                eps=float(tracker_observability_eps),
                torch_mod=torch,
            )
            for values in singular
        ]).max()
        crlb_loss = (
            torch.stack([
                crlb(values, tracker_observability_crlb_target_nm) for values in singular
            ]).max()
            if tracker_observability_crlb_weight > 0.0
            else torch.zeros((), dtype=torch.float64)
        )
        bounds = (
            []
            if tracker_observability_crlb_constraint_nm is None
            else [
                1.0 - crlb(values, tracker_observability_crlb_constraint_nm)
                for values in singular
            ]
        )
        return hinge, crlb_loss, bounds

    def _t_throughput(U_r, U_i, F_r, F_i, idx, total):
        # output = F @ U.T (rows of F dot rows of U); complex split:
        #   out_r = F_r @ U_r.T - F_i @ U_i.T
        #   out_i = F_r @ U_i.T + F_i @ U_r.T
        out_r = F_r @ U_r.T - F_i @ U_i.T
        out_i = F_r @ U_i.T + F_i @ U_r.T
        sel_r = out_r[:, idx]
        sel_i = out_i[:, idx]
        return (sel_r * sel_r + sel_i * sel_i).sum() / total

    def _objective_t(params_t):
        if source_mode:
            u_r_all, u_i_all = _union_stack(params_t)
        if broadband_mode:
            if source_mode:
                u_r_wl = u_r_all.index_select(0, sci_idx_t)
                u_i_wl = u_i_all.index_select(0, sci_idx_t)
            else:
                u_r_wl, u_i_wl = _native_clements_unitary_stack_ri(
                    params_t,
                    n_modes,
                    wl_scales_t,
                    torch_mod=torch,
                    kappa_t=wl_kappas_t,
                )
            t_planet = _t_weighted_throughput_stack(
                u_r_wl,
                u_i_wl,
                planet_r_wl_t,
                planet_i_wl_t,
                spectro_t,
                total_planet_wl_t,
                planet_weights_t,
            )
            f_bright = _t_weighted_throughput_stack(
                u_r_wl,
                u_i_wl,
                star_r_wl_t,
                star_i_wl_t,
                bright_t,
                total_stellar_wl_t,
                stellar_weights_t,
            )
            stellar_leak = _t_weighted_throughput_stack(
                u_r_wl,
                u_i_wl,
                star_r_wl_t,
                star_i_wl_t,
                spectro_t,
                total_stellar_wl_t,
                stellar_weights_t,
            )
        else:
            U_r, U_i = _clements_unitary_ri(
                params_t,
                n_modes,
                torch_mod=torch,
            )
            t_planet = _t_throughput(
                U_r, U_i, planet_r_t, planet_i_t, spectro_t, total_planet_t,
            )
            f_bright = _t_throughput(
                U_r, U_i, star_r_t, star_i_t, bright_t, total_stellar_t,
            )
            stellar_leak = _t_throughput(
                U_r, U_i, star_r_t, star_i_t, spectro_t, total_stellar_t,
            )
        tracker_loss = torch.zeros((), dtype=torch.float64)
        tracker_crlb_loss = torch.zeros((), dtype=torch.float64)
        bounds: list[Any] = []
        if source_mode:
            tracker_loss, tracker_crlb_loss, bounds = _source_terms_t(
                u_r_all.index_select(0, src_idx_t), u_i_all.index_select(0, src_idx_t)
            )
        elif tracker_active:
            u_r_design, u_i_design = _clements_unitary_ri(
                params_t,
                n_modes,
                torch_mod=torch,
            )
            u_r_tracker = u_r_design.unsqueeze(0).expand(n_tracker_arms, -1, -1)
            u_i_tracker = u_i_design.unsqueeze(0).expand(n_tracker_arms, -1, -1)
            n_az_tracker = float(len(tracker_field_r_by_az))
            for field_r_az, field_i_az in zip(
                tracker_field_r_by_az, tracker_field_i_by_az, strict=True
            ):
                tracker_loss = tracker_loss + _tracker_observability_loss_torch(
                    u_r=u_r_tracker,
                    u_i=u_i_tracker,
                    field_r_by_wl=field_r_az,
                    field_i_by_wl=field_i_az,
                    wavelengths_m=tracker_wavelengths_m_t,
                    bright_indices=bright_t,
                    piston_basis=tracker_basis_t,
                    min_singular_per_nm=float(
                        tracker_observability_min_singular_per_nm
                    ),
                    eps=float(tracker_observability_eps),
                    torch_mod=torch,
                ) / n_az_tracker
                if tracker_observability_crlb_weight > 0.0:
                    tracker_crlb_loss = (
                        tracker_crlb_loss
                        + _tracker_observability_crlb_loss_torch(
                            u_r=u_r_tracker,
                            u_i=u_i_tracker,
                            field_r_by_wl=field_r_az,
                            field_i_by_wl=field_i_az,
                            wavelengths_m=tracker_wavelengths_m_t,
                            bright_indices=bright_t,
                            piston_basis=tracker_basis_t,
                            target_rms_nm=float(tracker_observability_crlb_target_nm),
                            eps=float(tracker_observability_eps),
                            torch_mod=torch,
                        )
                        / n_az_tracker
                    )
        # The stellar leak is also the null constraint (null_floor - leak).
        objective = (
            -(throughput_weight * t_planet + bright_weight * f_bright)
            - float(snr_proxy_weight)
            * _t_snr_proxy(t_planet, stellar_leak, null_floor, torch_mod=torch)
            + float(tracker_observability_weight) * tracker_loss
            + float(tracker_observability_crlb_weight) * tracker_crlb_loss
        )
        return (objective, stellar_leak, *bounds)

    def _objective_design_t(params_t):
        U_r, U_i = _clements_unitary_ri(
            params_t,
            n_modes,
            torch_mod=torch,
        )
        t_planet = _t_throughput(
            U_r, U_i, planet_r_t, planet_i_t, spectro_t, total_planet_t,
        )
        f_bright = _t_throughput(
            U_r, U_i, star_r_t, star_i_t, bright_t, total_stellar_t,
        )
        stellar_leak = _t_throughput(
            U_r, U_i, star_r_t, star_i_t, spectro_t, total_stellar_t,
        )
        tracker_loss = torch.zeros((), dtype=torch.float64)
        tracker_crlb_loss = torch.zeros((), dtype=torch.float64)
        bounds: list[Any] = []
        if source_mode:
            tracker_loss, tracker_crlb_loss, bounds = _source_terms_t(
                *_source_stack(params_t)
            )
        elif tracker_active:
            u_r_tracker = U_r.unsqueeze(0).expand(n_tracker_arms, -1, -1)
            u_i_tracker = U_i.unsqueeze(0).expand(n_tracker_arms, -1, -1)
            n_az_tracker = float(len(tracker_field_r_by_az))
            for field_r_az, field_i_az in zip(
                tracker_field_r_by_az, tracker_field_i_by_az, strict=True
            ):
                tracker_loss = tracker_loss + _tracker_observability_loss_torch(
                    u_r=u_r_tracker,
                    u_i=u_i_tracker,
                    field_r_by_wl=field_r_az,
                    field_i_by_wl=field_i_az,
                    wavelengths_m=tracker_wavelengths_m_t,
                    bright_indices=bright_t,
                    piston_basis=tracker_basis_t,
                    min_singular_per_nm=float(
                        tracker_observability_min_singular_per_nm
                    ),
                    eps=float(tracker_observability_eps),
                    torch_mod=torch,
                ) / n_az_tracker
                if tracker_observability_crlb_weight > 0.0:
                    tracker_crlb_loss = (
                        tracker_crlb_loss
                        + _tracker_observability_crlb_loss_torch(
                            u_r=u_r_tracker,
                            u_i=u_i_tracker,
                            field_r_by_wl=field_r_az,
                            field_i_by_wl=field_i_az,
                            wavelengths_m=tracker_wavelengths_m_t,
                            bright_indices=bright_t,
                            piston_basis=tracker_basis_t,
                            target_rms_nm=float(tracker_observability_crlb_target_nm),
                            eps=float(tracker_observability_eps),
                            torch_mod=torch,
                        )
                        / n_az_tracker
                    )
        objective = (
            -(throughput_weight * t_planet + bright_weight * f_bright)
            - float(snr_proxy_weight)
            * _t_snr_proxy(t_planet, stellar_leak, null_floor, torch_mod=torch)
            + float(tracker_observability_weight) * tracker_loss
            + float(tracker_observability_crlb_weight) * tracker_crlb_loss
        )
        return (objective, stellar_leak, *bounds)

    def _tracker_constraint_state_t(params_t, az_idx: int):
        if tracker_observability_crlb_constraint_nm is None:
            return torch.tensor(1.0, dtype=torch.float64)
        if not tracker_active:
            raise ValueError(
                "tracker_observability_crlb_constraint_nm requires tracker "
                "observability inputs."
            )
        u_r, u_i = _clements_unitary_ri(
            params_t,
            n_modes,
            torch_mod=torch,
        )
        u_r_tracker = u_r.unsqueeze(0).expand(n_tracker_arms, -1, -1)
        u_i_tracker = u_i.unsqueeze(0).expand(n_tracker_arms, -1, -1)
        crlb_loss = _tracker_observability_crlb_loss_torch(
            u_r=u_r_tracker,
            u_i=u_i_tracker,
            field_r_by_wl=tracker_field_r_by_az[az_idx],
            field_i_by_wl=tracker_field_i_by_az[az_idx],
            wavelengths_m=tracker_wavelengths_m_t,
            bright_indices=bright_t,
            piston_basis=tracker_basis_t,
            target_rms_nm=float(tracker_observability_crlb_constraint_nm),
            eps=float(tracker_observability_eps),
            torch_mod=torch,
        )
        return torch.tensor(
            1.0,
            device=crlb_loss.device,
            dtype=crlb_loss.dtype,
        ) - crlb_loss

    # torch.compile fuses the per-column Clements loop and the per-wavelength
    # power sum into one graph (chip_optimization.torch does the same: ~15x
    # faster per grad-eval at M=24 on Mac CPU, one-time ~30-55s compile). Gated
    # by compile_objective or NULLSIM_TORCH_COMPILE; default off so small runs
    # and existing tests are unchanged. The two warm-start objectives are
    # compiled separately, mirroring chip_opt's bootstrap/broadband split.
    if compile_objective or _torch_compile_enabled():
        _obj_fn = torch.compile(_objective_t, mode="reduce-overhead", dynamic=False)
        _design_obj_fn = torch.compile(
            _objective_design_t, mode="reduce-overhead", dynamic=False
        )
    else:
        _obj_fn = _objective_t
        _design_obj_fn = _objective_design_t
    full_eval = _ObjectiveAndLeak(_obj_fn, null_floor, torch)
    design_eval = _ObjectiveAndLeak(_design_obj_fn, null_floor, torch)
    _obj_np = full_eval.objective
    _cons_np = full_eval.constraint

    def _make_tracker_state_constraint_pair(az_idx: int):
        def _fun(x: NDArray[np.float64]) -> float:
            with torch.no_grad():
                p_t = torch.from_numpy(np.asarray(x, dtype=np.float64))
                return float(_tracker_constraint_state_t(p_t, az_idx).item())

        def _jac(x: NDArray[np.float64]) -> NDArray[np.float64]:
            p_t = torch.from_numpy(np.asarray(x, dtype=np.float64)).requires_grad_(True)
            val = _tracker_constraint_state_t(p_t, az_idx)
            val.backward()
            return p_t.grad.detach().numpy().astype(np.float64)

        return _fun, _jac

    def _tracker_bound_constraints(evaluator: _ObjectiveAndLeak) -> list[dict[str, Any]]:
        """One SLSQP inequality per state for the hard CRLB bound. On a
        tracker source the bounds are extra outputs of the memoized objective
        forward, so every state's value and Jacobian share its evaluation."""
        if tracker_observability_crlb_constraint_nm is None:
            return []
        if source_mode:
            return [
                {
                    "type": "ineq",
                    "fun": lambda x, i=2 + s: evaluator.output(x, i),
                    "jac": lambda x, i=2 + s: evaluator.output_grad(x, i),
                }
                for s in range(n_tracker_states)
            ]
        constraints = []
        for az_idx in range(n_tracker_states):
            _t_fun, _t_jac = _make_tracker_state_constraint_pair(az_idx)
            constraints.append({"type": "ineq", "fun": _t_fun, "jac": _t_jac})
        return constraints

    def _tracker_cons_np(x: NDArray[np.float64]) -> float:
        if tracker_observability_crlb_constraint_nm is None:
            return 1.0
        _, worst_crlb_nm, _, _, _ = _tracker_metrics_np(x)
        if worst_crlb_nm is None or not np.isfinite(worst_crlb_nm):
            return -float("inf")
        bound = float(tracker_observability_crlb_constraint_nm)
        return float(1.0 - (float(worst_crlb_nm) / bound) ** 2)

    def _tracker_metrics_np(
        p_np: NDArray[np.float64],
    ) -> tuple[
        NDArray[np.float64] | None,
        float | None,
        float,
        float,
        NDArray[np.float64] | None,
    ]:
        if not tracker_active:
            return None, None, 0.0, 0.0, None
        if source_mode:
            # The detection optimizer's published values: per-state singular
            # values of the deployed chip, the worst state's (weakest mode),
            # and the largest CRLB over states.
            per_state = tracker_singular_values_per_state(
                _native_u_stack_numpy(
                    p_np,
                    n_modes,
                    np.asarray(tracker_source.wavelengths_m, dtype=np.float64),
                    wl_design_m=wl_design_m,
                    torch_mod=torch,
                    chromaticity=chromaticity,
                ),
                tracker_source,
                piston_basis=tracker_piston_basis,
                bright_indices=bright_idx,
                eps=tracker_observability_eps,
            )
            worst = _worst_state_singular_summary(
                per_state,
                float(tracker_observability_min_singular_per_nm),
                int(per_state.shape[1]),
            )
            with torch.no_grad():
                hinge_t, crlb_loss_t, _ = _source_terms_t(
                    *_source_stack(torch.from_numpy(np.asarray(p_np, dtype=np.float64)))
                )
            return (
                np.asarray(worst["singular_values"], dtype=np.float64),
                max(
                    _tracker_crlb_rms_nm_from_singular_values(
                        values, eps=float(tracker_observability_eps)
                    )
                    for values in per_state
                ),
                float(hinge_t),
                float(crlb_loss_t),
                per_state,
            )
        with torch.no_grad():
            p_t = torch.from_numpy(np.asarray(p_np, dtype=np.float64)).to(torch.float64)
            u_r, u_i = _clements_unitary_ri(
                p_t,
                n_modes,
                torch_mod=torch,
            )
            u_r_tracker = u_r.unsqueeze(0).expand(n_tracker_arms, -1, -1)
            u_i_tracker = u_i.unsqueeze(0).expand(n_tracker_arms, -1, -1)
            worst_singular: NDArray[np.float64] | None = None
            worst_crlb = -1.0
            worst_min_sv = float("inf")
            losses: list[float] = []
            crlb_losses: list[float] = []
            per_state: list[NDArray[np.float64]] = []
            for field_r_az, field_i_az in zip(
                tracker_field_r_by_az, tracker_field_i_by_az, strict=True
            ):
                singular_t = _tracker_observability_singular_values_torch(
                    u_r=u_r_tracker,
                    u_i=u_i_tracker,
                    field_r_by_wl=field_r_az,
                    field_i_by_wl=field_i_az,
                    wavelengths_m=tracker_wavelengths_m_t,
                    bright_indices=bright_t,
                    piston_basis=tracker_basis_t,
                    eps=float(tracker_observability_eps),
                    torch_mod=torch,
                )
                loss_t = _tracker_observability_loss_torch(
                    u_r=u_r_tracker,
                    u_i=u_i_tracker,
                    field_r_by_wl=field_r_az,
                    field_i_by_wl=field_i_az,
                    wavelengths_m=tracker_wavelengths_m_t,
                    bright_indices=bright_t,
                    piston_basis=tracker_basis_t,
                    min_singular_per_nm=float(
                        tracker_observability_min_singular_per_nm
                    ),
                    eps=float(tracker_observability_eps),
                    torch_mod=torch,
                )
                crlb_loss_t = torch.zeros((), dtype=torch.float64)
                if tracker_observability_crlb_weight > 0.0:
                    crlb_loss_t = _tracker_observability_crlb_loss_torch(
                        u_r=u_r_tracker,
                        u_i=u_i_tracker,
                        field_r_by_wl=field_r_az,
                        field_i_by_wl=field_i_az,
                        wavelengths_m=tracker_wavelengths_m_t,
                        bright_indices=bright_t,
                        piston_basis=tracker_basis_t,
                        target_rms_nm=float(tracker_observability_crlb_target_nm),
                        eps=float(tracker_observability_eps),
                        torch_mod=torch,
                    )
                singular = singular_t.detach().numpy().astype(np.float64, copy=False)
                per_state.append(singular)
                state_crlb = _tracker_crlb_rms_nm_from_singular_values(
                    singular,
                    eps=float(tracker_observability_eps),
                )
                state_min_sv = float(np.min(singular)) if singular.size else 0.0
                if worst_singular is None or state_crlb > worst_crlb or (
                    state_crlb == worst_crlb and state_min_sv < worst_min_sv
                ):
                    worst_singular = singular
                    worst_crlb = state_crlb
                    worst_min_sv = state_min_sv
                losses.append(float(loss_t.item()))
                crlb_losses.append(float(crlb_loss_t.item()))
        assert worst_singular is not None
        return (
            worst_singular,
            float(worst_crlb),
            float(np.mean(losses)),
            float(np.mean(crlb_losses)),
            np.array(per_state),
        )

    def _science_metrics_np(p_np: NDArray[np.float64]) -> tuple[float, float]:
        with torch.no_grad():
            p_t = torch.from_numpy(np.asarray(p_np, dtype=np.float64)).to(torch.float64)
            if selection_mode:
                u_r_wl, u_i_wl = _native_clements_unitary_stack_ri(
                    p_t,
                    n_modes,
                    selection_wl_scales_t,
                    torch_mod=torch,
                    kappa_t=selection_wl_kappas_t,
                )
                t_planet = _t_weighted_throughput_stack(
                    u_r_wl,
                    u_i_wl,
                    selection_planet_r_wl_t,
                    selection_planet_i_wl_t,
                    spectro_t,
                    selection_total_planet_wl_t,
                    selection_planet_weights_t,
                )
                stellar_leak = _t_weighted_throughput_stack(
                    u_r_wl,
                    u_i_wl,
                    selection_star_r_wl_t,
                    selection_star_i_wl_t,
                    spectro_t,
                    selection_total_stellar_wl_t,
                    selection_stellar_weights_t,
                )
            elif broadband_mode:
                u_r_wl, u_i_wl = _native_clements_unitary_stack_ri(
                    p_t,
                    n_modes,
                    wl_scales_t,
                    torch_mod=torch,
                    kappa_t=wl_kappas_t,
                )
                t_planet = _t_weighted_throughput_stack(
                    u_r_wl,
                    u_i_wl,
                    planet_r_wl_t,
                    planet_i_wl_t,
                    spectro_t,
                    total_planet_wl_t,
                    planet_weights_t,
                )
                stellar_leak = _t_weighted_throughput_stack(
                    u_r_wl,
                    u_i_wl,
                    star_r_wl_t,
                    star_i_wl_t,
                    spectro_t,
                    total_stellar_wl_t,
                    stellar_weights_t,
                )
            else:
                U_r, U_i = _clements_unitary_ri(
                    p_t,
                    n_modes,
                    torch_mod=torch,
                )
                t_planet = _t_throughput(
                    U_r, U_i, planet_r_t, planet_i_t, spectro_t, total_planet_t,
                )
                stellar_leak = _t_throughput(
                    U_r, U_i, star_r_t, star_i_t, spectro_t, total_stellar_t,
                )
        return float(t_planet.item()), float(stellar_leak.item())

    n_completed = 0
    feasibility_tol = 0.01 * null_floor
    tracker_feasibility_tol = 1.0e-6

    def _constraint_margins(
        p_np: NDArray[np.float64],
    ) -> tuple[float, float]:
        null_margin = float(_cons_np(p_np))
        tracker_margin = (
            float(_tracker_cons_np(p_np))
            if tracker_observability_crlb_constraint_nm is not None
            else float("inf")
        )
        return null_margin, tracker_margin

    def _is_feasible(null_margin: float, tracker_margin: float) -> bool:
        null_ok = (not enforce_null_constraint) or null_margin >= -feasibility_tol
        tracker_ok = (
            tracker_observability_crlb_constraint_nm is None
            or tracker_margin >= -tracker_feasibility_tol
        )
        return bool(null_ok and tracker_ok)

    def _candidate_science_score(p_np: NDArray[np.float64]) -> float:
        throughput, leak = _science_metrics_np(p_np)
        return _systematic_snr_proxy_numpy(throughput, leak, null_floor)

    def _selection_key(
        *,
        objective_value: float,
        null_margin: float,
        tracker_margin: float,
        science_score: float,
    ) -> tuple[int, float, float, float, float]:
        score = float(science_score) if np.isfinite(science_score) else 0.0
        if _is_feasible(null_margin, tracker_margin):
            if selection_mode:
                return (0, -score, float(objective_value), 0.0, 0.0)
            return (0, float(objective_value), -score, 0.0, 0.0)
        null_deficit = (
            max(0.0, -float(null_margin))
            if enforce_null_constraint
            else 0.0
        )
        tracker_deficit = (
            max(0.0, -float(tracker_margin))
            if tracker_observability_crlb_constraint_nm is not None
            else 0.0
        )
        # If the spectro null floor is not reachable, deploy the best
        # systematic-leak-aware science candidate among tracker-valid solutions.
        # The normal objective's sqrt(leak) proxy can over-reward very bright but
        # leaky rows when bright-star systematic leakage dominates the final SNR.
        # Tracker failure remains higher priority because piston sensing is a hard
        # requirement for the KILO quadrature mesh.
        return (
            1,
            float(tracker_deficit),
            -score,
            float(null_deficit),
            float(objective_value),
        )

    def _deployed_candidate(raw_x: NDArray[np.float64]) -> _Candidate:
        eval_x = (
            _quantize_native_params(raw_x, dac_bits)
            if dac_bits is not None
            else np.asarray(raw_x, dtype=np.float64).copy()
        )
        fun_val = float(_obj_np(eval_x))
        null_m, trk_m = _constraint_margins(eval_x)
        sci_val = _candidate_science_score(eval_x)
        is_feas = _is_feasible(null_m, trk_m)
        key = _selection_key(
            objective_value=fun_val,
            null_margin=null_m,
            tracker_margin=trk_m,
            science_score=sci_val,
        )
        return _Candidate(eval_x, fun_val, null_m, trk_m, sci_val, is_feas, key)

    constraints_list = []
    if enforce_null_constraint:
        constraints_list.append(
            {"type": "ineq", "fun": _cons_np, "jac": full_eval.constraint_grad}
        )
    constraints_list.extend(_tracker_bound_constraints(full_eval))
    design_constraints_list = []
    if enforce_null_constraint:
        design_constraints_list.append(
            {
                "type": "ineq",
                "fun": design_eval.constraint,
                "jac": design_eval.constraint_grad,
            }
        )
    design_constraints_list.extend(_tracker_bound_constraints(design_eval))
    continuation_max_iter = min(max_iter, max(40, max_iter // 2))

    def _run_start(x0: NDArray[np.float64]) -> _Candidate | None:
        candidate = np.asarray(x0, dtype=np.float64).copy()
        if broadband_mode:
            design_result = minimize(
                design_eval.objective,
                candidate,
                jac=design_eval.objective_grad,
                method="SLSQP",
                constraints=design_constraints_list,
                options={"maxiter": continuation_max_iter, "ftol": 1.0e-9},
            )
            design_x = np.asarray(design_result.x, dtype=np.float64)
            if np.all(np.isfinite(design_x)):
                candidate = design_x
        result = minimize(
            _obj_np,
            candidate,
            jac=full_eval.objective_grad,
            method="SLSQP",
            constraints=constraints_list,
            options={"maxiter": max_iter, "ftol": 1.0e-9},
        )
        candidate = _deployed_candidate(np.asarray(result.x, dtype=np.float64))
        if (
            not np.isfinite(candidate.objective)
            or not np.isfinite(candidate.null_margin)
            or not np.isfinite(candidate.science_score)
            or (
                tracker_observability_crlb_constraint_nm is not None
                and not np.isfinite(candidate.tracker_margin)
            )
        ):
            return None
        return candidate

    if _single_start is not None:
        return _run_start(_single_start)

    rng = np.random.default_rng(seed)
    provided_starts: list[NDArray[np.float64]] = [
        np.asarray(p, dtype=np.float64).copy() for p in initial_params
    ]
    for p in provided_starts:
        if p.shape != (n_params,):
            raise ValueError(
                f"initial_params entries must have shape ({n_params},), got {p.shape}."
            )
    analytic_start = _spectro_row_space_canonical_start(
        n_modes=n_modes,
        spectro_idx=spectro_idx,
        bright_idx=bright_idx,
        stellar_fields=star_fields_bb if broadband_mode else [star_fields],
        planet_fields=planet_fields_bb if broadband_mode else [planet_fields],
        stellar_weights=(
            stellar_weights_t.detach().numpy() if broadband_mode else None
        ),
        planet_weights=(
            planet_weights_t.detach().numpy() if broadband_mode else None
        ),
        initial_params=provided_starts[0] if provided_starts else None,
        build_unitary_from_params=build_unitary_from_params,
    )
    fitted_analytic: NDArray[np.float64] | None = (
        _fit_native_params_to_canonical_start(
            analytic_start,
            n_modes,
            torch_mod=torch,
            build_unitary_from_params=build_unitary_from_params,
            row_weights=_char_start_fit_row_weights(
                n_modes=n_modes,
                bright_idx=bright_idx,
                spectro_idx=spectro_idx,
            ),
        )
        if analytic_start is not None
        else None
    )
    fitted_provided: list[NDArray[np.float64]] = [
        _fit_native_params_to_canonical_start(
            p,
            n_modes,
            torch_mod=torch,
            build_unitary_from_params=build_unitary_from_params,
        )
        for p in provided_starts
    ]
    # Score every deterministic start (both analytic and provided warm starts)
    # in the deployed candidate set before SLSQP so an already-feasible warm
    # start is never discarded before ranking.
    initial_candidates: list[NDArray[np.float64]] = []
    if fitted_analytic is not None:
        initial_candidates.append(fitted_analytic)
    initial_candidates.extend(fitted_provided)

    starting_points: list[NDArray[np.float64]] = []
    if fitted_analytic is not None:
        starting_points.append(fitted_analytic)
        if n_restarts > 0:
            starting_points.extend(fitted_provided)
    else:
        starting_points.extend(fitted_provided)
    for _ in range(n_restarts):
        starting_points.append(rng.uniform(0.0, _TWO_PI, n_params))
    if not starting_points:
        starting_points.append(rng.uniform(0.0, _TWO_PI, n_params))
    if not initial_candidates:
        initial_candidates.append(starting_points[0])


    candidates = [_deployed_candidate(init_x) for init_x in initial_candidates]
    # Starts are independent, so with n_workers > 1 they run in single-threaded
    # spawned processes; each worker repeats this call with _single_start and
    # returns the same tuple _run_start returns here.
    restart_workers = min(int(n_workers), len(starting_points), os.cpu_count() or 1)
    if restart_workers > 1:
        restart_results = _map_starts(restart_workers, call_kwargs, starting_points)
    else:
        restart_results = [_run_start(x0) for x0 in starting_points]
    candidates.extend(r for r in restart_results if r is not None)

    n_completed = len(starting_points)
    n_feasible = sum(c.feasible for c in candidates)
    best = min(candidates, key=lambda c: c.key)  # first of equal keys, as before
    best_params = best.x

    native_unitary = _native_unitary_numpy(best_params, n_modes, torch_mod=torch)
    canonical_params = _canonicalize_clements_params(
        best_params,
        n_modes,
        build_unitary_complex=lambda p, n: _native_unitary_numpy(
            p,
            n,
            torch_mod=torch,
        ),
    )

    spectro_null = null_depth_fn(native_unitary, star_fields, spectro_idx, total_stellar)
    dark_null = null_depth_fn(native_unitary, star_fields, dark_idx, total_stellar)
    spectro_throughput = throughput_fn(native_unitary, planet_fields, spectro_idx)
    bright_fraction = throughput_fn(native_unitary, star_fields, bright_idx, total_stellar)
    final_objective = -(
        throughput_weight * spectro_throughput + bright_weight * bright_fraction
    )
    final_objective -= float(snr_proxy_weight) * _snr_proxy_numpy(
        spectro_throughput,
        spectro_null,
        null_floor,
    )
    (
        tracker_singular_values,
        tracker_crlb_rms_nm,
        tracker_loss,
        tracker_crlb_loss,
        tracker_per_state,
    ) = _tracker_metrics_np(best_params)
    if tracker_active:
        final_objective += (
            float(tracker_observability_weight) * tracker_loss
            + float(tracker_observability_crlb_weight) * tracker_crlb_loss
        )
    stack_wavelengths = _deployment_wavelengths(
        deployment_wavelengths_m=deployment_wavelengths_m,
        wavelengths_m=wavelengths_m,
        wl_design_m=wl_design_m if wl_design_m is not None else tracker_wavelength_m,
    )
    optimal_u_stack = _native_u_stack_numpy(
        best_params,
        n_modes,
        stack_wavelengths,
        wl_design_m=wl_design_m,
        torch_mod=torch,
        chromaticity=chromaticity,
    )

    has_active_constraints = (
        enforce_null_constraint
        or tracker_observability_crlb_constraint_nm is not None
    )
    # Everything optimization_success checks except the null margin, which a
    # caller may re-judge for another stellar diameter: finite deployed
    # candidate and stack, and the tracker constraint met when configured.
    candidate_valid = bool(
        np.all(np.isfinite(best.x))
        and np.isfinite(best.objective)
        and np.isfinite(best.science_score)
        and np.all(np.isfinite(optimal_u_stack))
        and (
            tracker_observability_crlb_constraint_nm is None
            or best.tracker_margin >= -tracker_feasibility_tol
        )
    )

    return result_cls(
        params=canonical_params,
        spectro_null_depth=float(spectro_null),
        dark_null_depth=float(dark_null),
        spectro_throughput=float(spectro_throughput),
        bright_stellar_fraction=float(bright_fraction),
        objective_value=float(final_objective),
        n_restarts_completed=n_completed,
        optimization_success=bool(
            not has_active_constraints or (n_feasible > 0 and best.feasible)
        ),
        constraint_margin=float(best.null_margin),
        candidate_valid=candidate_valid,
        tracker_singular_values_per_nm=tracker_singular_values,
        tracker_crlb_rms_nm=tracker_crlb_rms_nm,
        tracker_loss=tracker_loss,
        tracker_crlb_loss=tracker_crlb_loss,
        optimal_u_stack=optimal_u_stack,
        optimal_u_stack_wavelengths_m=stack_wavelengths,
        optimizer_objective_value=float(best.objective),
        tracker_singular_values_per_nm_per_state=tracker_per_state,
    )


def _native_clements_unitary_stack_ri(
    params_t: Any,
    n_modes: int,
    wl_scales_t: Any,
    *,
    torch_mod: Any,
    kappa_t: Any | None = None,
) -> tuple[Any, Any]:
    """Build native torch Clements unitaries after chromatic phase scaling.

    ``kappa_t`` selects the balanced-MZI cell model, whose internal phase
    also scales by ``wl_scales_t``.
    """

    n_mzi = n_modes * (n_modes - 1) // 2
    batch = params_t.unsqueeze(0).repeat(int(wl_scales_t.numel()), 1).clone()
    batch[:, n_mzi : 2 * n_mzi] *= wl_scales_t.unsqueeze(1)
    batch[:, 2 * n_mzi : 2 * n_mzi + n_modes] *= wl_scales_t.unsqueeze(1)
    return _clements_unitary_ri_batched(
        batch,
        n_modes,
        torch_mod=torch_mod,
        delta_scale=wl_scales_t if kappa_t is not None else None,
        kappa=kappa_t,
    )


def _chromatic_factors_np(
    wavelengths_m: NDArray[np.float64],
    wl_design_m: float,
    chromaticity: PhysicalMZIChromaticity | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Return per-wavelength ``(phase_scale, coupler_kappa or None)``."""

    if chromaticity is None:
        return wl_design_m / wavelengths_m, None
    return (
        chromaticity.phase_scale(wavelengths_m, wl_design_m),
        chromaticity.coupler_kappa(wavelengths_m, wl_design_m),
    )


def _optional_tensor(values: NDArray[np.float64] | None, torch_mod: Any) -> Any | None:
    if values is None:
        return None
    return torch_mod.from_numpy(np.ascontiguousarray(values, dtype=np.float64))


def _native_unitary_numpy(
    params: NDArray[np.float64],
    n_modes: int,
    *,
    torch_mod: Any,
) -> NDArray[np.complex128]:
    with torch_mod.no_grad():
        p_t = torch_mod.from_numpy(np.asarray(params, dtype=np.float64)).to(
            torch_mod.float64
        )
        u_r, u_i = _clements_unitary_ri(p_t, n_modes, torch_mod=torch_mod)
    return (u_r.numpy() + 1j * u_i.numpy()).astype(np.complex128, copy=False)


def _native_u_stack_numpy(
    params: NDArray[np.float64],
    n_modes: int,
    wavelengths_m: NDArray[np.float64],
    *,
    wl_design_m: float | None,
    torch_mod: Any,
    chromaticity: PhysicalMZIChromaticity | None = None,
) -> NDArray[np.complex128]:
    design_m = float(wl_design_m) if wl_design_m is not None else float(wavelengths_m[0])
    scales, kappas = _chromatic_factors_np(
        np.asarray(wavelengths_m, dtype=np.float64), design_m, chromaticity
    )
    with torch_mod.no_grad():
        p_t = torch_mod.from_numpy(np.asarray(params, dtype=np.float64)).to(
            torch_mod.float64
        )
        s_t = torch_mod.from_numpy(scales.astype(np.float64)).to(torch_mod.float64)
        u_r, u_i = _native_clements_unitary_stack_ri(
            p_t,
            n_modes,
            s_t,
            torch_mod=torch_mod,
            kappa_t=_optional_tensor(kappas, torch_mod),
        )
    return (u_r.numpy() + 1j * u_i.numpy()).transpose(1, 2, 0).astype(
        np.complex128,
        copy=False,
    )


def _quantize_native_params(
    raw_params: NDArray[np.float64],
    dac_bits: int,
) -> NDArray[np.float64]:
    """Round native torch phases to the DAC grid without wrapping."""

    if dac_bits <= 0:
        raise ValueError("dac_bits must be positive when set.")
    step = _TWO_PI / (1 << dac_bits)
    return step * np.round(np.asarray(raw_params, dtype=np.float64) / step)


def _fit_native_params_to_canonical_start(
    canonical_params: NDArray[np.float64],
    n_modes: int,
    *,
    torch_mod: Any,
    build_unitary_from_params: Any,
    row_weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Fit native torch params to a canonical Clements warm-start unitary."""

    target = build_unitary_from_params(canonical_params, n_modes)
    target_r = torch_mod.from_numpy(target.real.astype(np.float64))
    target_i = torch_mod.from_numpy(target.imag.astype(np.float64))
    if row_weights is None:
        weights_np = np.ones(n_modes, dtype=np.float64)
    else:
        weights_np = np.asarray(row_weights, dtype=np.float64)
        if weights_np.shape != (n_modes,):
            raise ValueError(
                f"row_weights must have shape ({n_modes},), got {weights_np.shape}."
            )
        weights_np = np.where(np.isfinite(weights_np), weights_np, 0.0)
        weights_np = np.maximum(weights_np, 0.0)
        if float(np.sum(weights_np)) <= 0.0:
            weights_np = np.ones(n_modes, dtype=np.float64)
    weights_t = torch_mod.from_numpy(weights_np[:, np.newaxis])
    norm_t = torch_mod.tensor(float(np.sum(weights_np) * n_modes), dtype=torch_mod.float64)

    def _fit_objective(params_t: Any) -> Any:
        u_r, u_i = _clements_unitary_ri(params_t, n_modes, torch_mod=torch_mod)
        row_error = (u_r - target_r) ** 2 + (u_i - target_i) ** 2
        return torch_mod.sum(weights_t * row_error) / norm_t

    def _fit_obj_and_grad_np(x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        p_t = torch_mod.from_numpy(np.asarray(x, dtype=np.float64)).requires_grad_(True)
        loss = _fit_objective(p_t)
        loss.backward()
        return float(loss.item()), p_t.grad.detach().numpy().astype(np.float64)

    result = minimize(
        _fit_obj_and_grad_np,
        np.asarray(canonical_params, dtype=np.float64),
        jac=True,
        method="BFGS",
        options={"maxiter": 500, "gtol": 1.0e-10},
    )
    if not np.isfinite(float(result.fun)):
        return np.asarray(canonical_params, dtype=np.float64).copy()
    fit = np.asarray(result.x, dtype=np.float64)
    if fit.shape != np.asarray(canonical_params, dtype=np.float64).shape:
        return np.asarray(canonical_params, dtype=np.float64).copy()
    return fit


def _char_start_fit_row_weights(
    *,
    n_modes: int,
    bright_idx: NDArray[np.intp],
    spectro_idx: NDArray[np.intp],
) -> NDArray[np.float64]:
    """Prioritize rows whose physical meaning survives the analytic start."""

    weights = np.zeros(n_modes, dtype=np.float64)
    bright = np.asarray(bright_idx, dtype=np.intp)
    spectro = np.asarray(spectro_idx, dtype=np.intp)
    if bright.size:
        weights[bright[(bright >= 0) & (bright < n_modes)]] = 1.0
    if spectro.size:
        weights[spectro[(spectro >= 0) & (spectro < n_modes)]] = 2.0
    if float(np.sum(weights)) <= 0.0:
        weights[:] = 1.0
    return weights


def _spectro_row_space_canonical_start(
    *,
    n_modes: int,
    spectro_idx: NDArray[np.intp],
    bright_idx: NDArray[np.intp],
    stellar_fields: Sequence[NDArray[np.complex128]],
    planet_fields: Sequence[NDArray[np.complex128]],
    stellar_weights: Sequence[float] | None,
    planet_weights: Sequence[float] | None,
    initial_params: NDArray[np.float64] | None,
    build_unitary_from_params: Any,
) -> NDArray[np.float64] | None:
    """Construct a canonical start by solving the ideal spectro-row problem.

    This is a warm start only. It keeps inherited bright rows fixed when an
    upstream detection mesh is available, chooses the spectro row inside the
    remaining row space to null the stellar samples and maximize weighted planet
    coupling, then decomposes the completed unitary into Clements parameters.
    The fixed-phase broadband optimizer still decides the deployed solution.
    """

    spectro = np.asarray(spectro_idx, dtype=np.intp)
    if spectro.shape != (1,):
        return None
    bright = np.asarray(bright_idx, dtype=np.intp)
    if np.any(bright < 0) or np.any(bright >= n_modes):
        return None
    if int(spectro[0]) < 0 or int(spectro[0]) >= n_modes:
        return None

    fixed_rows: list[tuple[int, NDArray[np.complex128]]] = []
    if initial_params is not None and bright.size:
        try:
            inherited = np.asarray(
                build_unitary_from_params(initial_params, n_modes),
                dtype=np.complex128,
            )
        except (TypeError, ValueError):
            return None
        if inherited.shape != (n_modes, n_modes):
            return None
        fixed_rows.extend(
            (int(index), inherited[int(index)].astype(np.complex128, copy=True))
            for index in bright
        )

    stellar_rows = _flatten_field_rows(stellar_fields, n_modes)
    planet_rows = _flatten_field_rows(planet_fields, n_modes)
    if not stellar_rows or not planet_rows:
        return None

    constraints: list[NDArray[np.complex128]] = [
        row.conjugate() for _, row in fixed_rows
    ]
    constraints.extend(stellar_rows)
    constraint_matrix = np.vstack(constraints).astype(np.complex128, copy=False)
    nullspace = _right_nullspace(constraint_matrix)
    if nullspace.shape[1] == 0:
        return None

    p_weights = _normalized_row_weights(planet_weights, len(planet_rows))
    gram = np.zeros((nullspace.shape[1], nullspace.shape[1]), dtype=np.complex128)
    for weight, planet in zip(p_weights, planet_rows, strict=True):
        projection = planet @ nullspace
        gram += float(weight) * np.outer(projection.conjugate(), projection)
    if np.all(np.isfinite(gram)):
        eigvals, eigvecs = np.linalg.eigh(gram)
        coeff = eigvecs[:, int(np.argmax(eigvals))]
    else:
        coeff = np.zeros(nullspace.shape[1], dtype=np.complex128)
        coeff[0] = 1.0
    spectro_row = (nullspace @ coeff).astype(np.complex128, copy=False)
    spectro_row = _orthonormalized_row(
        spectro_row,
        [row for _, row in fixed_rows],
    )
    if spectro_row is None:
        return None
    fixed_rows.append((int(spectro[0]), spectro_row))

    target = _complete_unitary_from_fixed_rows(n_modes, fixed_rows)
    if target is None:
        return None
    try:
        decomp = decompose_clements(target, atol=1.0e-8)
    except ValueError:
        return None
    return np.concatenate([decomp.theta, decomp.phi, decomp.alpha]).astype(
        np.float64,
        copy=False,
    )


def _flatten_field_rows(
    fields: Sequence[NDArray[np.complex128]],
    n_modes: int,
) -> list[NDArray[np.complex128]]:
    rows: list[NDArray[np.complex128]] = []
    for field in fields:
        arr = np.atleast_2d(np.asarray(field, dtype=np.complex128))
        if arr.shape[1] != n_modes:
            return []
        rows.extend(arr[index].copy() for index in range(arr.shape[0]))
    return rows


def _normalized_row_weights(
    weights: Sequence[float] | None,
    n_rows: int,
) -> NDArray[np.float64]:
    if weights is None:
        return np.full(n_rows, 1.0 / float(n_rows), dtype=np.float64)
    arr = np.asarray(weights, dtype=np.float64)
    if arr.shape == (n_rows,):
        row_weights = arr
    else:
        row_weights = np.repeat(arr, int(np.ceil(n_rows / max(arr.size, 1))))[:n_rows]
    if row_weights.shape != (n_rows,) or np.any(~np.isfinite(row_weights)):
        return np.full(n_rows, 1.0 / float(n_rows), dtype=np.float64)
    row_weights = np.maximum(row_weights, 0.0)
    total = float(np.sum(row_weights))
    if total <= 0.0:
        return np.full(n_rows, 1.0 / float(n_rows), dtype=np.float64)
    return (row_weights / total).astype(np.float64, copy=False)


def _right_nullspace(matrix: NDArray[np.complex128]) -> NDArray[np.complex128]:
    if matrix.size == 0:
        return np.eye(matrix.shape[1], dtype=np.complex128)
    _, singular, vh = np.linalg.svd(matrix, full_matrices=True)
    # Stellar rows can be a square-root factor of a disk coherence matrix,
    # whose eigenvalues carry roundoff of order n*eps of the largest; the
    # square root turns that into rows of relative amplitude ~sqrt(n*eps).
    # Counted as rank, they erase the exact nullspace that coherent splitter
    # copies leave (kilo_keck_6 at J = 4: physical modes down to 1.1e-5 of the
    # largest, roundoff at 5e-9), and this warm start silently disappears.
    tol = np.sqrt(matrix.shape[1] * np.finfo(np.float64).eps) * float(singular[0])
    rank = int(np.sum(singular > tol))
    return vh[rank:].conjugate().T.astype(np.complex128, copy=False)


def _orthonormalized_row(
    row: NDArray[np.complex128],
    previous_rows: Sequence[NDArray[np.complex128]],
) -> NDArray[np.complex128] | None:
    candidate = np.asarray(row, dtype=np.complex128).copy()
    for previous in previous_rows:
        candidate -= (candidate @ previous.conjugate()) * previous
    norm = float(np.linalg.norm(candidate))
    if not np.isfinite(norm) or norm <= 1.0e-12:
        return None
    return (candidate / norm).astype(np.complex128, copy=False)


def _complete_unitary_from_fixed_rows(
    n_modes: int,
    fixed_rows: Sequence[tuple[int, NDArray[np.complex128]]],
) -> NDArray[np.complex128] | None:
    used_indices = [index for index, _ in fixed_rows]
    if len(set(used_indices)) != len(used_indices):
        return None
    fixed_matrix = np.vstack([row for _, row in fixed_rows]).astype(
        np.complex128,
        copy=False,
    )
    if fixed_matrix.shape[0] > n_modes:
        return None
    if not np.allclose(
        fixed_matrix @ fixed_matrix.conjugate().T,
        np.eye(fixed_matrix.shape[0]),
        atol=1.0e-8,
        rtol=0.0,
    ):
        return None
    q, _ = np.linalg.qr(fixed_matrix.conjugate().T, mode="complete")
    complement_rows = q[:, fixed_matrix.shape[0] :].conjugate().T

    target = np.empty((n_modes, n_modes), dtype=np.complex128)
    occupied = set()
    for index, row in fixed_rows:
        target[index] = row
        occupied.add(index)
    remaining_indices = [index for index in range(n_modes) if index not in occupied]
    if len(remaining_indices) != complement_rows.shape[0]:
        return None
    for index, row in zip(remaining_indices, complement_rows, strict=True):
        target[index] = row
    if not np.allclose(
        target @ target.conjugate().T,
        np.eye(n_modes),
        atol=1.0e-8,
        rtol=0.0,
    ):
        return None
    return target


def _deployment_wavelengths(
    *,
    deployment_wavelengths_m: Sequence[float] | None,
    wavelengths_m: Sequence[float] | None,
    wl_design_m: float | None,
) -> NDArray[np.float64]:
    if deployment_wavelengths_m is not None:
        wavelengths = np.asarray(deployment_wavelengths_m, dtype=np.float64)
    elif wavelengths_m is not None:
        wavelengths = np.asarray(wavelengths_m, dtype=np.float64)
    elif wl_design_m is not None:
        wavelengths = np.asarray([float(wl_design_m)], dtype=np.float64)
    else:
        raise ValueError("wl_design_m or deployment_wavelengths_m is required.")
    if wavelengths.ndim != 1 or wavelengths.size < 1:
        raise ValueError("deployment wavelengths must be a non-empty vector.")
    if np.any(~np.isfinite(wavelengths)) or np.any(wavelengths <= 0.0):
        raise ValueError("deployment wavelengths must be positive finite values.")
    return wavelengths.astype(np.float64, copy=True)


def _canonical_clements_order(n_modes: int) -> list[tuple[int, int]]:
    return [
        (lower_row - 1, lower_row)
        for column_index in range(n_modes - 1)
        for lower_row in range(n_modes - 1, column_index, -1)
    ]


def _t_weighted_throughput_stack(
    u_r_wl,
    u_i_wl,
    fields_r_wl,
    fields_i_wl,
    idx,
    total_wl,
    weights_wl,
):
    total = u_r_wl.new_zeros(())
    for wl_index, (fields_r, fields_i) in enumerate(zip(fields_r_wl, fields_i_wl)):
        total = total + weights_wl[wl_index] * _t_throughput(
            u_r_wl[wl_index],
            u_i_wl[wl_index],
            fields_r,
            fields_i,
            idx,
            total_wl[wl_index],
        )
    return total


def _t_snr_proxy(planet_throughput, stellar_leak, null_floor: float, *, torch_mod):
    # Saturate the reward at the configured floor: static leak below
    # null_floor is worthless at deployment (the realized piston floor
    # dominates), and an unbounded sqrt reward trades planet throughput
    # for un-cashable null depth. Mirrors _snr_proxy in characterization.py.
    leak = torch_mod.clamp(stellar_leak, min=float(null_floor))
    scale = torch_mod.sqrt(
        torch_mod.tensor(float(null_floor), dtype=leak.dtype, device=leak.device) / leak
    )
    return planet_throughput * scale


def _snr_proxy_numpy(
    planet_throughput: float,
    stellar_leak: float,
    null_floor: float,
) -> float:
    leak = max(float(stellar_leak), float(null_floor))
    return float(planet_throughput) * float(np.sqrt(float(null_floor) / leak))


def _systematic_snr_proxy_numpy(
    planet_throughput: float,
    stellar_leak: float,
    null_floor: float,
) -> float:
    """Rank final candidates by throughput once they meet the leak floor."""

    leak = max(float(stellar_leak), float(null_floor))
    if not np.isfinite(leak) or leak <= 0.0:
        return 0.0
    throughput = float(planet_throughput)
    if not np.isfinite(throughput) or throughput <= 0.0:
        return 0.0
    return throughput / leak


def _t_throughput(U_r, U_i, F_r, F_i, idx, total):
    # output = F @ U.T (rows of F dot rows of U); complex split:
    #   out_r = F_r @ U_r.T - F_i @ U_i.T
    #   out_i = F_r @ U_i.T + F_i @ U_r.T
    out_r = F_r @ U_r.T - F_i @ U_i.T
    out_i = F_r @ U_i.T + F_i @ U_r.T
    sel_r = out_r[:, idx]
    sel_i = out_i[:, idx]
    return (sel_r * sel_r + sel_i * sel_i).sum() / total


def _normalized_weights_torch_input(
    weights: Sequence[float] | None,
    n_items: int,
    *,
    name: str,
) -> NDArray[np.float64]:
    if n_items <= 0:
        raise ValueError("weight length must be positive.")
    if weights is None:
        return np.full(n_items, 1.0 / float(n_items), dtype=np.float64)
    arr = np.asarray(weights, dtype=np.float64)
    if arr.shape != (n_items,):
        raise ValueError(f"{name} must have shape ({n_items},), got {arr.shape}.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must contain finite non-negative weights.")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError(f"{name} must contain at least one positive weight.")
    return (arr / total).astype(np.float64, copy=False)


def _candidate_selection_key(
    *,
    objective_value: float,
    constraint_margin: float,
    feasibility_tol: float,
) -> tuple[int, float, float]:
    if constraint_margin >= -feasibility_tol:
        return (0, float(objective_value), 0.0)
    return (1, float(-constraint_margin), float(objective_value))
