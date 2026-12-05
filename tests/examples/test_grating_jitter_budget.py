"""Grating coupler sky tilt jitter carried through sensitivity and characterization.

Built from the HDC smoke config with the fiber swapped for a PBS and a grating
coupler, and the realized-null MC switched on. The jitter must raise the
realized null by its first-order analytic leak, leave every other draw
unchanged, and move the retuned spectro port the same way.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest

from nullsim.config import load_config
from nullsim.config.hashes import canonical_toml_dumps
from nullsim.physics.realized_null import field_jitter_first_order_leak
from nullsim.pipeline import run

SMOKE = Path(__file__).resolve().parents[2] / "examples" / "test" / "hdc_ccf_smoke.toml"


def _run(tmp_path: Path, sky_tilt: float) -> tuple[dict, dict]:
    cfg = tomllib.loads(SMOKE.read_text())
    cfg["cache"] = {"enabled": False}
    cfg["output"] = {"dir": str(tmp_path / "{timestamp}"), "plots": [], "tables": []}
    stages = []
    for stage in cfg["pipeline"]["stages"]:
        if stage["id"] in ("injection", "smf28", "hdc"):
            continue
        if stage["id"] == "injection_seed":
            stage.pop("apply_strehl_coupling")
            stages += [
                stage,
                {"id": "pbs", "type": "polarization.pbs_split", "insertion_loss_db": 0.0},
                {
                    "id": "grating",
                    "type": "injection.grating_coupler",
                    "peak_efficiency": 0.85,
                    "one_db_bandwidth_um": 0.15,
                    "sky_tilt_jitter_rms_lambda_over_d": sky_tilt,
                },
            ]
            continue
        if stage["id"] == "chip":
            stage["deployment_mode"] = "per_pol_arm"
        if stage["id"] == "sensitivity":
            stage["n_realizations_per_azimuth"] = 20_000
        stages.append(stage)
    cfg["pipeline"]["stages"] = stages
    path = tmp_path / f"jitter_{sky_tilt}.toml"
    path.write_text(canonical_toml_dumps(cfg))
    results = run(load_config(str(path))).state.results.components
    return results["sensitivity.detection_curve"], results["characterization.spectro"]


def test_sky_tilt_jitter_raises_the_realized_null_by_its_first_order_leak(
    tmp_path: Path,
) -> None:
    sens0, char0 = _run(tmp_path, 0.0)
    sens, char = _run(tmp_path, 0.05)

    assert "grating_jitter_null_first_order" not in sens0
    # The jitter has its own stream: the other draws are untouched.
    assert sens["realized_null_depth_without_grating_jitter"] == sens0["realized_null_depth"]
    rise = sens["realized_null_depth"] - sens0["realized_null_depth"]
    # sigma_xi^2 <u^2> / N for one dark row of four equal inputs: 8.6e-5.
    assert sens["grating_jitter_null_first_order"] == pytest.approx(8.64e-5, rel=0.02)
    # First order plus the sigma^4 amplitude term (+3.5% here) and MC noise.
    assert rise == pytest.approx(sens["grating_jitter_null_first_order"], rel=0.08)
    # The retuned spectro port replays the same draws; compare with its own row.
    basis = np.asarray(sens["grating_jitter_log_basis_per_arm"])[0]
    weights = np.asarray(sens["photon_wavelength_weights"])
    spectro_first_order = float(
        weights
        @ field_jitter_first_order_leak(
            u_stack=np.asarray(char["optimal_u_stack"]),
            stellar_field=np.ones(4, dtype=np.complex128),
            dark_indices=np.array([3]),
            field_jitter_log_basis=basis,
        )[0]
        / weights.sum()
    )
    assert spectro_first_order > 5.0e-5
    char_rise = char["realized_spectro_floor"] - char0["realized_spectro_floor"]
    # Its static leak (1.7e-3) adds a first-order cross term to each draw: ~6% noise.
    assert char_rise == pytest.approx(spectro_first_order, rel=0.15)
