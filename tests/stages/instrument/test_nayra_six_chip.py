"""Tests for the NAYRA six-chip architecture manifest stage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from nullsim.pipeline import RunContext, SimulationState
from nullsim.stages.instrument import NayraSixChipArchitecture


def _context(tmp_path: Path) -> RunContext:
    return RunContext(
        rng=np.random.default_rng(0),
        config_hash="nayra-six-chip",
        sweep_coord_tuple=(),
        instance_id="six_chip",
        run_dir=tmp_path,
    )


def test_nayra_six_chip_manifest_records_six_channels(tmp_path: Path) -> None:
    stage = NayraSixChipArchitecture({}, _context(tmp_path))

    result = stage.apply(SimulationState.empty({"wavelength_center_um": 1.25}))

    component = result.results.components["instrument.nayra_six_chip"]
    assert component["n_channels"] == 6
    assert component["n_band_designs"] == 3
    channels = component["channels"]
    assert {(ch["band"], ch["pol_arm"]) for ch in channels} == {
        ("Y", "A"),
        ("Y", "B"),
        ("J", "A"),
        ("J", "B"),
        ("H", "A"),
        ("H", "B"),
    }
    primary_channels = [ch for ch in channels if ch["is_primary_band"]]
    assert {(ch["band"], ch["pol_arm"]) for ch in primary_channels} == {
        ("J", "A"),
        ("J", "B"),
    }
    assert all(0.0 < ch["frontend_to_chip_transmission"] <= 1.0 for ch in channels)

    # The two PBS arms of a band share one chip design: A and B carry the same
    # band_design_id, so six channels resolve to three distinct designs.
    design_ids_by_band: dict[str, set[str]] = {}
    for channel in channels:
        design_ids_by_band.setdefault(channel["band"], set()).add(
            channel["band_design_id"]
        )
    assert all(len(ids) == 1 for ids in design_ids_by_band.values())
    assert len({ch["band_design_id"] for ch in channels}) == 3


def test_nayra_six_chip_rejects_port_count_mismatch() -> None:
    with pytest.raises(ValidationError):
        NayraSixChipArchitecture.Params(
            n_modes=18,
            n_bright_ports=4,
            n_dark_ports=12,
            n_spectro_ports=1,
        )


def test_nayra_six_chip_grating_frontend_replaces_fiber_and_edge_coupler(
    tmp_path: Path,
) -> None:
    from nullsim.physics.grating_coupler import (
        band_averaged_passband,
        passband_length_from_bandwidth_um,
    )

    stage = NayraSixChipArchitecture(
        {
            "frontend": "free_space_grating_coupler",
            "bands": ("I", "J", "H"),
            "wavelength_center_um": (0.7625, 1.26, 1.63),
            "wavelength_bandwidth_um": (0.035, 0.12, 0.16),
            "dichroic_transmission": (0.95, 0.96, 0.97),
            "grating_coupler_peak_efficiency": (0.6, 0.85, 0.85),
            "grating_coupler_one_db_bandwidth_um": (0.05, 0.15, 0.2),
        },
        _context(tmp_path),
    )

    channels = stage.apply(SimulationState.empty({})).results.components[
        "instrument.nayra_six_chip"
    ]["channels"]

    j_a = next(ch for ch in channels if ch["channel_id"] == "J_A")
    assert "pm_fiber_transmission" not in j_a
    coupler = 0.85 * band_averaged_passband(
        1.20, 1.32, 1.26, passband_length_from_bandwidth_um(0.15, 1.26)
    )
    assert j_a["grating_coupler_band_averaged_efficiency"] == pytest.approx(coupler)
    assert j_a["frontend_to_chip_transmission"] == pytest.approx(
        0.85 * 0.96 * 0.5 * 10.0 ** (-0.05) * coupler
    )


def test_nayra_six_chip_grating_frontend_requires_per_band_coupler_values() -> None:
    with pytest.raises(ValidationError, match="grating_coupler_peak_efficiency"):
        NayraSixChipArchitecture.Params(frontend="free_space_grating_coupler")
