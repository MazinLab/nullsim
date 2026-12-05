"""The sub-aperture iris on the four-mode HDC smoke config, with the
lenslet-style ideal injection carrying the Strehl coupling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nullsim.config import load_config
from nullsim.physics.ruilier_cassaing import iris_coupling_ratios
from nullsim.pipeline import run

CONFIG = Path(__file__).resolve().parents[2] / "examples" / "test" / "hdc_ccf_smoke.toml"


def _run(tmp_path: Path, iris: float) -> dict:
    text = CONFIG.read_text()
    smf = text[text.index('[[pipeline.stages]]\nid = "injection"\n'):text.index('[[pipeline.stages]]\nid = "smf28"')]
    text = text.replace(smf, "")
    for old, new in (
        ("apply_strehl_coupling = false", "apply_strehl_coupling = true"),
        ("v_wind_m_s = 10.0\n", f"v_wind_m_s = 10.0\niris_fraction = {iris}\n"),
    ):
        assert old in text
        text = text.replace(old, new, 1)
    path = tmp_path / f"iris_{iris}.toml"
    path.write_text(text)
    config = load_config(str(path))
    config = config.model_copy(update={"cache": config.cache.model_copy(update={"enabled": False})})
    state = run(config).state
    sensitivity = next(
        v for k, v in state.results.components.items() if k.startswith("sensitivity.")
    )
    return {
        "coupling": np.asarray(state.throughput.components["injection_ideal"]["transmission_fraction"]),
        "diffuse": np.asarray(state.throughput.components["injection_ideal"]["diffuse_transmission_fraction"]),
        "strehl": np.asarray(state.wavefront.components["ao_residual"]["subaperture_strehl_ratio"]),
        "seps": np.asarray(sensitivity["separations_mas"]),
        "throughput": np.asarray(sensitivity["planet_throughputs"]),
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[float, dict]:
    tmp = tmp_path_factory.mktemp("iris")
    return {iris: _run(tmp, iris) for iris in (1.0, 0.5)}


def test_iris_scales_point_and_diffuse_coupling_and_raises_the_strehl(runs) -> None:
    open_, half = runs[1.0], runs[0.5]
    point, diffuse = iris_coupling_ratios(0.5)
    # The stopped pupil sees less residual phase, so its Strehl is higher.
    assert np.all(half["strehl"] > open_["strehl"])
    np.testing.assert_allclose(
        half["coupling"] / open_["coupling"], point * half["strehl"] / open_["strehl"], rtol=1e-9
    )
    np.testing.assert_allclose(half["diffuse"] / open_["diffuse"], diffuse, rtol=1e-12)


def test_iris_widens_the_single_mode_field(runs) -> None:
    # Relative to its own on-axis star the stopped mode couples a wide planet
    # better: the outer working angle moves out.
    wide = runs[1.0]["seps"] >= 100.0
    assert np.any(wide)
    assert np.all(runs[0.5]["throughput"][wide] > runs[1.0]["throughput"][wide])
