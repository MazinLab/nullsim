"""Chip optimization tuned against upstream static fiber factors (review 2026-11-07 F5)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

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
from nullsim.stages.chip.kernel_mzi_mesh import KernelMZIMesh
from nullsim.stages.chip_optimization import (
    _build_unitary_stack_numpy,
    _stellar_disk_field_stack,
)
from nullsim.stages.chip_optimization.scipy import ChipOptimizationScipy
from nullsim.stages.sensitivity import DetectionCurve

_WL_UM = (1.175, 1.2125, 1.25, 1.2875, 1.325)
_POSITIONS = np.array([[-1.0, -0.5], [0.5, -0.25], [1.25, 0.75], [2.0, 1.0]])
_PORTS = {"n_modes": 4, "n_bright_ports": 2, "n_dark_ports": 2, "wl_design_um": 1.25}


def _dispersion_factor() -> np.ndarray:
    """Quadratic per-mode GVD phase, zero at the design (center) bin."""

    x = (np.asarray(_WL_UM) - 1.25) / 0.075
    phase = np.array([0.0, 0.5, -0.4, 0.3])[:, np.newaxis] * x[np.newaxis, :] ** 2
    return np.exp(1j * phase)[:, :, np.newaxis]


def _context(tmp_path: Path, instance_id: str) -> RunContext:
    return RunContext(
        rng=np.random.default_rng(0),
        config_hash=f"static-factor-{instance_id}",
        sweep_coord_tuple=(),
        instance_id=instance_id,
        run_dir=tmp_path,
    )


def _state(*, publish_factor: bool) -> SimulationState:
    """The physical field carries the dispersion; only one state publishes it."""

    factor = _dispersion_factor()
    components = (
        {"transport.pm980.fiber": {"static_field_factor": factor}} if publish_factor else {}
    )
    state = SimulationState.empty({"wavelength_grid_um": _WL_UM})
    return replace(
        state,
        scene=Scene(star_jmag=4.0, star_angular_diameter_mas=0.0),
        field=Field(
            amplitudes=factor.copy(), wavelength_grid_um=_WL_UM, components=components,
        ),
        throughput=Throughput(
            wavelength_grid_um=_WL_UM, transmission_fraction=(1.0,) * len(_WL_UM),
        ),
        geometry=Geometry(
            diameter_m=1.0,
            area_m2=1.0,
            n_apertures=1,
            aperture_positions_pupil_m=_POSITIONS,
            effective_collecting_area_m2=4.0,
        ),
        wavefront=Wavefront(
            wavelength_grid_um=_WL_UM,
            strehl_ratio=(1.0,) * len(_WL_UM),
            amplitude_jitter_fraction=(0.0,) * len(_WL_UM),
            components={"ao_residual": {"piston_opd_nm": {"total": 0.0}}},
        ),
    )


def _optimize(tmp_path: Path, state: SimulationState) -> SimulationState:
    stage = ChipOptimizationScipy(
        {**_PORTS, "seed": 1, "max_iter": 400, "n_restarts": 4},
        _context(tmp_path, "opt"),
    )
    return stage.apply(state)


def _payload(state: SimulationState, prefix: str) -> dict:
    return next(
        payload for name, payload in state.results.components.items()
        if name.startswith(prefix)
    )


def _physical_null(params_vec: np.ndarray) -> float:
    """Band-mean dark-port fraction of the dispersed field through the chip."""

    u_stack = _build_unitary_stack_numpy(
        params_vec=params_vec, n_modes=4, wavelength_grid_um=_WL_UM,
        wl_design_um=1.25, dac_bits=None,
    )
    field = _dispersion_factor()[:, :, 0]
    out = np.einsum("ijw,jw->iw", u_stack, field)
    return float(np.mean(np.sum(np.abs(out[2:]) ** 2, axis=0) / np.sum(np.abs(field) ** 2, axis=0)))


def test_optimizer_that_sees_static_factor_nulls_the_physical_field_deeper(
    tmp_path: Path,
) -> None:
    seen = _payload(_optimize(tmp_path, _state(publish_factor=True)), "chip_optimization")
    blind = _payload(_optimize(tmp_path, _state(publish_factor=False)), "chip_optimization")

    seen_null = _physical_null(np.asarray(seen["optimal_chip_params"]))
    blind_null = _physical_null(np.asarray(blind["optimal_chip_params"]))

    # Measured 9.8e-3 against 4.5e-2: the tuned chip absorbs part of the GVD.
    assert seen_null < 0.5 * blind_null
    # The blind optimizer reports a null its chip never reaches.
    assert blind["optimization_normalized_null_final"] < 1e-3 * blind_null


def test_optimizer_null_matches_chip_output_and_sensitivity_on_physical_field(
    tmp_path: Path,
) -> None:
    state = _optimize(tmp_path, _state(publish_factor=True))
    reported = float(_payload(state, "chip_optimization")["optimization_normalized_null_final"])

    state = KernelMZIMesh(
        {**_PORTS, "optimization_source": "auto", "insertion_loss_db": 0.0},
        _context(tmp_path, "chip"),
    ).apply(state)
    out = np.asarray(state.field.amplitudes)[:, :, 0]
    total = np.sum(np.abs(_dispersion_factor()[:, :, 0]) ** 2, axis=0)
    chip_null = float(np.mean(np.sum(np.abs(out[2:]) ** 2, axis=0) / total))

    sensitivity = _payload(
        DetectionCurve(
            {
                "n_bright_ports": 2,
                "n_dark_ports": 2,
                "separations_mas": (10.0,),
                "include_angular_coupling": False,
                "n_mc_realizations": 0,
            },
            _context(tmp_path, "sens"),
        ).apply(state),
        "sensitivity.detection_curve",
    )

    assert chip_null == pytest.approx(reported, rel=1e-9)
    assert sensitivity["static_field_factor_sources"] == ("field.transport.pm980.fiber",)
    assert sensitivity["ideal_chip_null_depth"] == pytest.approx(reported, rel=1e-9)


def test_disk_rows_carry_a_complex_on_axis_factor() -> None:
    """Even/odd disk rows of f * E equal f times those of E, not Re/Im of f * E."""

    on_axis = np.ones((4, len(_WL_UM), 1), dtype=np.complex128)
    factor = _dispersion_factor()
    kwargs = dict(
        aperture_positions_pupil_m=_POSITIONS,
        wavelength_grid_um=_WL_UM,
        sub_diameters_m=np.full(4, 0.5),
        stellar_radius_rad=2.0e-8,
        n_rings=2,
        n_azimuths=3,
        disk_weight=1.0,
    )

    rows = _stellar_disk_field_stack(on_axis_field=on_axis, **kwargs)
    rows_with_factor = _stellar_disk_field_stack(on_axis_field=on_axis * factor, **kwargs)

    np.testing.assert_allclose(rows_with_factor, rows * factor[np.newaxis], rtol=1e-12)
