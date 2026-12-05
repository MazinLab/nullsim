"""Tests for the dichroic tree throughput stage."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nullsim.pipeline import Field, RunContext, SimulationState, Throughput, build_instance
from nullsim.stages.background.nayra_sky import _field_applied_throughput_or_unity

_WL_UM = (1.20, 1.26, 1.32)


def test_dichroic_tree_debits_field_and_diffuse_background_once(tmp_path: Path) -> None:
    state = SimulationState.empty({"wavelength_grid_um": _WL_UM})
    state = replace(
        state,
        field=Field(
            amplitudes=np.full((4, 3, 2), 0.5, dtype=np.complex128), wavelength_grid_um=_WL_UM
        ),
        throughput=Throughput(wavelength_grid_um=_WL_UM, transmission_fraction=(0.7,) * 3),
    )
    stage = build_instance(
        {
            "id": "dichroics",
            "type": "transport.dichroic_tree",
            "reflection_efficiency": 0.98,
            "transmission_efficiency": 0.95,
            "n_reflections": 2,
            "n_transmissions": 1,
        },
        RunContext(
            rng=np.random.default_rng(0),
            config_hash="dichroic",
            sweep_coord_tuple=(),
            instance_id="dichroics",
            run_dir=tmp_path,
        ),
    )

    result = stage.apply(state)

    transmission = 0.98**2 * 0.95
    np.testing.assert_allclose(result.field.amplitudes, 0.5 * np.sqrt(transmission))
    assert result.throughput.transmission_fraction == pytest.approx((0.7,) * 3)
    payload = result.throughput.components["transport.dichroic_tree"]
    assert payload["field_amplitude_applied"] is True
    assert payload["transmission_fraction"] == pytest.approx((transmission,) * 3)
    np.testing.assert_allclose(
        _field_applied_throughput_or_unity(result, 3), transmission, rtol=1e-12
    )
