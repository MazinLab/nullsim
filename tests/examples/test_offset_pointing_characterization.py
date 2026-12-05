"""Planet-centered characterization on the four-mode HDC smoke config.

The planet sits at 120 mas, about twice the single-mode field of a packed
sub-aperture at 1.25 um, so a star-centered mode barely couples it. Piston is
silenced so the spectro leak is the nulled star (coherent plus static
speckle), the AO halo, and the calibration noise alone.

The pooled-tracker chain adds diagnostics.fringe_observability under the
stage IDs of the NAYRA configs ("fringe_observability", "sensitivity",
"characterization") with three pooled bands, and turns on the chromatic
piston.
"""

from __future__ import annotations

import math

from pathlib import Path

import numpy as np
import pytest

from nullsim.config import load_config
from nullsim.pipeline import run

CONFIG = Path(__file__).resolve().parents[2] / "examples" / "test" / "hdc_ccf_smoke.toml"


_UNPOOLED_OBSERVABILITY = """[[pipeline.stages]]
id = "tracker_audit"
type = "diagnostics.fringe_observability"
n_spectral_channels = 1
n_monte_carlo = 8

[[pipeline.stages]]
id = "sensitivity"
"""


def _run(tmp_path: Path, pointing: str) -> tuple[dict, dict]:
    text = CONFIG.read_text()
    for old, new in (
        ("separation_mas = 30.0", "separation_mas = 120.0"),
        # Planet pointing needs the tracker's payload; the ID is deliberately
        # not a recognized prefix, so it is found by its stage-type marker.
        ('[[pipeline.stages]]\nid = "sensitivity"\n', _UNPOOLED_OBSERVABILITY),
        (
            "n_realizations_per_azimuth = 0\nn_mc_realizations = 0",
            "n_realizations_per_azimuth = 4000\nn_mc_realizations = 4000\nao_piston_scale = 1.0e-6",
        ),
        ("v_wind_m_s = 10.0\n", "v_wind_m_s = 10.0\nstatic_wfe_nm_rms = 35.0\n"),
        ('spectrograph = "awg"', f'spectrograph = "awg"\npointing = "{pointing}"'),
    ):
        assert old in text
        text = text.replace(old, new, 1)
    path = tmp_path / f"{pointing}.toml"
    path.write_text(text)
    config = load_config(str(path))
    config = config.model_copy(update={"cache": config.cache.model_copy(update={"enabled": False})})
    components = run(config).state.results.components
    spectro = next(v for k, v in components.items() if k.startswith("characterization.spectro"))
    hdc = next(v for k, v in components.items() if k.startswith("characterization.hdc_ccf"))
    return spectro, hdc


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[dict, dict]]:
    tmp = tmp_path_factory.mktemp("offset")
    return {p: _run(tmp, p) for p in ("star", "planet")}


def test_planet_centered_characterization_recovers_full_planet_coupling(runs) -> None:
    # Every field is referred to the star-centered coupled star, so the planet
    # on the mode's axis couples as the star does into a star-centered mode.
    spectro, _ = runs["planet"]
    np.testing.assert_allclose(spectro["spectro_planet_to_star_ratio_per_wavelength"], 1.0, rtol=1e-9)
    assert spectro["star_coupling_ratio"] < 0.01
    assert spectro["planet_signal_rate_hz"] > 100.0 * runs["star"][0]["planet_signal_rate_hz"]


def test_offset_spectro_leak_is_nulled_star_plus_halo_and_the_speckle_is_nulled(runs) -> None:
    spectro, _ = runs["planet"]
    # The MC carries the halo; with piston silenced its floor is the halo alone.
    assert spectro["realized_spectro_floor"] == pytest.approx(
        spectro["spectro_halo_leak_fraction_mc"], rel=1e-6
    )
    assert spectro["spectro_halo_leak_fraction_mc"] == pytest.approx(
        spectro["spectro_halo_leak_fraction"], rel=0.04
    )
    assert spectro["spectro_leak_fraction"] == pytest.approx(
        spectro["spectro_nulled_static_leak_fraction"]
        + spectro["spectro_halo_leak_fraction_mc"]
        + spectro["spectro_calibration_noise_leak_fraction"],
        rel=1e-6,
    )
    # The static speckle rides in the star's field and is retuned out with it.
    assert (
        spectro["spectro_nulled_static_leak_fraction"]
        < 0.1 * spectro["spectro_static_speckle_leak_fraction_unnulled"]
    )


def test_cross_correlation_planet_to_leak_follows_the_spectro_port(runs) -> None:
    for spectro, hdc in runs.values():
        assert hdc["detected_planet_rate_hz"] / hdc["detected_leak_rate_hz"] == pytest.approx(
            spectro["planet_signal_rate_hz"] / spectro["leakage_rate_hz"], rel=1e-9
        )
    assert runs["planet"][1]["ccf_snr"] > runs["star"][1]["ccf_snr"]


_OBSERVABILITY = """[[pipeline.stages]]
id = "fringe_observability"
type = "diagnostics.fringe_observability"
n_spectral_channels = 1
n_monte_carlo = 8
simultaneous_science_band_specs = [
    { center_um = 0.7625, width_um = 0.035, zero_point_band = "I", transmission = 0.4 },
    { center_um = 1.25, width_um = 0.15, zero_point_band = "J", transmission = 0.5 },
    { center_um = 1.63, width_um = 0.16, zero_point_band = "H", transmission = 0.5 },
]

[[pipeline.stages]]
id = "sensitivity"
"""


def _run_pooled(tmp_path: Path, separation_mas: float) -> tuple[dict, dict]:
    text = CONFIG.read_text()
    for old, new in (
        ("separation_mas = 30.0", f"separation_mas = {separation_mas!r}"),
        ('[[pipeline.stages]]\nid = "sensitivity"\n', _OBSERVABILITY),
        (
            "n_realizations_per_azimuth = 0\nn_mc_realizations = 0",
            "n_realizations_per_azimuth = 200\nn_mc_realizations = 200\n"
            'ao_piston_residual_source = "fringe_observability"\n'
            'fringe_observability_predictive_model = "causal_wiener"',
        ),
        ("v_wind_m_s = 10.0\n", "v_wind_m_s = 10.0\nstatic_wfe_nm_rms = 35.0\n"),
        ('spectrograph = "awg"', 'spectrograph = "awg"\npointing = "planet"\nchromatic_piston = true'),
    ):
        assert old in text
        text = text.replace(old, new, 1)
    path = tmp_path / f"pooled_{separation_mas:.6f}.toml"
    path.write_text(text)
    config = load_config(str(path))
    config = config.model_copy(update={"cache": config.cache.model_copy(update={"enabled": False})})
    components = run(config).state.results.components
    spectro = next(v for k, v in components.items() if k.startswith("characterization.spectro"))
    sensitivity = next(v for k, v in components.items() if k.startswith("sensitivity"))
    return spectro, sensitivity


def test_offset_characterization_finds_the_pooled_tracker_under_its_instance_id(tmp_path) -> None:
    spectro, _ = _run_pooled(tmp_path, 120.0)
    assert spectro["tracker_band_information_share_source"] == (
        "results.fringe_observability.pooled_band_information_share"
    )
    # J is one of three pooled bands, so it does not carry all the information.
    assert 0.0 < spectro["tracker_band_information_share"] < 1.0
    assert spectro["tracker_information_scale"] == pytest.approx(
        1.0 / (1.0 - spectro["tracker_band_information_share"] * (1.0 - spectro["star_coupling_ratio"])),
        rel=1e-9,
    )
    assert spectro["spectro_chromatic_piston_leak_fraction"] > 0.0
    assert spectro["spectro_chromatic_piston_slope_leak_fraction"] > 0.0


def test_planet_on_the_star_coupling_zero_runs_and_is_continuous(tmp_path) -> None:
    # The first zero of the star's offset coupling at the design wavelength
    # (1.495 lambda/d, mode size fixed there, no walk-off): the star's
    # coherent field vanishes in that bin and nothing divides by it.
    _, sensitivity = _run_pooled(tmp_path, 120.0)
    d = float(np.mean(sensitivity["sub_diameters_m"]))
    zero_mas = 1.494751435532616 * 1.25e-6 / d * 180.0 / math.pi * 3.6e6
    runs = [_run_pooled(tmp_path, zero_mas * f)[0] for f in (0.999, 1.0, 1.001)]
    design = 2  # the 1.25 um bin of the five
    coherent = [r["star_coherent_coupling_ratio_per_wavelength"][design] for r in runs]
    assert coherent[1] < 1e-3 * min(coherent[0], coherent[2])
    for key in ("spectro_leak_fraction", "spectro_halo_leak_fraction", "star_coupling_ratio", "snr"):
        below, at, above = (float(r[key]) for r in runs)
        assert all(math.isfinite(v) and v > 0.0 for v in (below, at, above)), key
        assert at == pytest.approx(0.5 * (below + above), rel=0.05), key


def test_planet_pointing_reads_the_unpooled_tracker_by_its_stage_type(runs) -> None:
    spectro, _ = runs["planet"]
    assert spectro["tracker_band_information_share"] == 1.0
    assert spectro["tracker_band_information_share_source"].startswith("results.tracker_audit")
    assert spectro["tracker_information_scale"] == pytest.approx(1.0 / spectro["star_coupling_ratio"], rel=1e-9)


def test_planet_pointing_without_an_observability_stage_raises(tmp_path) -> None:
    text = CONFIG.read_text().replace('spectrograph = "awg"', 'spectrograph = "awg"\npointing = "planet"', 1)
    path = tmp_path / "no_tracker.toml"
    path.write_text(text)
    config = load_config(str(path))
    config = config.model_copy(update={"cache": config.cache.model_copy(update={"enabled": False})})
    with pytest.raises(ValueError, match="pooled_band_information_share"):
        run(config)
