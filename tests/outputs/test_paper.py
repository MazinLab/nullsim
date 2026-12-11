from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

import nullsim  # noqa: F401  # stage registration side effects
from nullsim.config.loader import resolve_config
from nullsim.outputs import RunCollection, RunRecord, _autoload_outputs
from nullsim.outputs.paper import (
    _OutputProduct,
    _characterization_rates_for_planet,
    _copy_registered_product,
    _find_component,
    _latex_characterization_table,
    _latex_exoplanet_table,
    _pdi_snr,
    _stellar_rate_hz,
    write_paper_outputs,
)
from nullsim.pipeline import Field, Geometry, Results, RunResult, SimulationState
from nullsim.pipeline import registry


def test_write_paper_outputs_creates_bundle_manifest_and_core_figures(
    tmp_path: Path,
) -> None:
    _autoload_outputs()
    config = _config()
    collection = _collection(config, _state(), tmp_path)

    written = write_paper_outputs(collection, tmp_path)

    paper_dir = tmp_path / "paper"
    expected = {
        "signal_chain.pdf",
        "array_layout.pdf",
        "baseline_histogram.pdf",
        "cophasing_scheme.pdf",
        "performance_summary.json",
        "performance_summary.csv",
        "paper_manifest.json",
    }
    assert expected.issubset({path.name for path in written})
    for name in expected:
        path = paper_dir / name
        assert path.exists()
        assert path.stat().st_size > 100

    manifest = json.loads((paper_dir / "paper_manifest.json").read_text())
    generated = {entry["file"] for entry in manifest["generated"]}
    out_of_scope = {entry["file"] for entry in manifest["out_of_scope"]}
    assert "null_transmission_map.pdf" in generated
    assert "exoplanet_table.tex" in generated
    assert "characterization_table.tex" in generated
    assert "pdi_exoplanet_table.tex" in generated
    assert "natural_detection_space.pdf" in out_of_scope
    char_tex = (paper_dir / "characterization_table.tex").read_text(
        encoding="utf-8"
    )
    assert r"\label{tab:characterization_survey}" in char_tex
    assert r"$R_{\rm SNR \geq 3}$" in char_tex


def test_latex_tables_use_paper_prose_class_labels() -> None:
    rows = {
        "Neptune-like": [
            {
                "name": "GJ 338 B b",
                "category": "Neptune-like",
                "host_jmag": 4.78,
                "ang_sep_mas": 22.4,
                "reflected_contrast": 2.0e-8,
                "snr_det_4h": 13.5,
                "char_snr_4h": 41.5,
                "char_max_R": 797.0,
            }
        ],
        "Super-Earth": [
            {
                "name": "HD 219134 b",
                "category": "Super-Earth",
                "host_jmag": 4.0,
                "ang_sep_mas": 5.9,
                "reflected_contrast": 3.5e-7,
                "snr_det_4h": 4.6,
                "char_snr_4h": 13.3,
                "char_max_R": 82.0,
            }
        ],
    }

    for table in (_latex_exoplanet_table(rows), _latex_characterization_table(rows)):
        assert "Ice Giant" in table
        assert "Super Earth" in table
        assert "Neptune-like" not in table
        assert "Super-Earth" not in table


def test_find_component_returns_newest_matching_component(tmp_path: Path) -> None:
    config = _config()
    state = _state()
    full_payload = {"rank": 2}
    state = replace(
        state,
        results=Results(
            components={
                "fringe_observability_pre_sensitivity": {"rank": 0},
                "fringe_observability": full_payload,
            },
        ),
    )
    collection = _collection(config, state, tmp_path)
    record = collection.records[0]

    assert _find_component(record, "fringe_observability") == full_payload

    # Newest first with no exact-name preference: a later suffixed instance
    # supersedes an earlier exact-named one (review 2026-11-07 Codex item 5).
    state = replace(
        state,
        results=Results(
            components={
                "chip.kernel_mzi_mesh": {"rank": 0},
                "chip.kernel_mzi_mesh.deployed": {"rank": 1},
            },
        ),
    )
    record = _collection(config, state, tmp_path).records[0]
    assert _find_component(record, "chip.kernel_mzi_mesh") == {"rank": 1}


def test_paper_registered_product_regenerates_instead_of_copying_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale_dir = tmp_path / "tables"
    stale_dir.mkdir()
    (stale_dir / "fresh.json").write_text("stale", encoding="utf-8")

    def writer(
        _collection: RunCollection,
        output_dir: Path,
        formats: tuple[str, ...],
    ) -> tuple[Path, ...]:
        table_dir = output_dir / "tables"
        table_dir.mkdir(parents=True, exist_ok=True)
        path = table_dir / f"fresh.{formats[0]}"
        path.write_text("fresh", encoding="utf-8")
        return (path,)

    monkeypatch.setitem(registry._tables, "paper_stale_regression", writer)
    manifest: dict[str, object] = {"generated": [], "skipped": []}
    written: list[Path] = []
    paper_dir = tmp_path / "paper"
    paper_dir.mkdir()

    _copy_registered_product(
        product=_OutputProduct(
            "paper_stale_regression",
            "fresh",
            "fresh",
            ("json",),
        ),
        kind="table",
        collection=_collection(_config(), _state(), tmp_path),
        output_dir=tmp_path,
        paper_dir=paper_dir,
        manifest=manifest,
        written=written,
    )

    assert (paper_dir / "fresh.json").read_text(encoding="utf-8") == "fresh"
    assert written == [paper_dir / "fresh.json"]


def test_paper_stellar_rate_prefers_total_performance_rate(tmp_path: Path) -> None:
    state = _state()
    state = replace(
        state,
        results=state.results.add_component(
            "performance.standard",
            {"stellar_rate_hz_total": 123.0},
        ),
    )
    record = _collection(_config(), state, tmp_path).records[0]
    assert _stellar_rate_hz(record) == pytest.approx(123.0)


def test_paper_characterization_rates_are_recomputed_for_planet(
    tmp_path: Path,
) -> None:
    record = _collection(_config(), _state(), tmp_path).records[0]
    char = {
        "detected_stellar_rate_hz": 1.0e6,
        "spectro_throughput": 0.25,
        "spectro_planet_to_star_ratio_per_wavelength": np.array([0.5]),
        "wavelengths_m": (1.0e-6,),
        "band_lambda_m": 1.0e-6,
        "spectro_band_leak_fraction": 1.0e-5,
        "integration_time_s": 10.0,
        "D": 0.0,
        "null_instability": 0.0,
        "servo_bw_hz": 0.0,
        "spectro_indices": np.array([1], dtype=np.intp),
    }

    faint = _characterization_rates_for_planet(
        record=record,
        char=char,
        char_curve=None,
        planet_contrast=1.0e-7,
        planet_separation_mas=10.0,
        fallback_planet_rate_hz=0.0,
        fallback_leakage_rate_hz=0.0,
    )
    bright = _characterization_rates_for_planet(
        record=record,
        char=char,
        char_curve=None,
        planet_contrast=2.0e-7,
        planet_separation_mas=10.0,
        fallback_planet_rate_hz=0.0,
        fallback_leakage_rate_hz=0.0,
    )

    assert faint[0] == pytest.approx(0.0125)
    assert bright[0] == pytest.approx(0.025)
    assert bright[1] == pytest.approx(faint[1])
    assert bright[2] > faint[2]


def test_paper_characterization_rates_use_separation_curve_when_available(
    tmp_path: Path,
) -> None:
    record = _collection(_config(), _state(), tmp_path).records[0]
    char = {
        "detected_stellar_rate_hz": 1.0e6,
        "spectro_throughput": 99.0,
        "spectro_band_leak_fraction": 9.0e-2,
        "integration_time_s": 10.0,
        "D": 0.0,
        "null_instability": 0.0,
        "servo_bw_hz": 0.0,
        "spectro_indices": np.array([1], dtype=np.intp),
    }
    char_curve = {
        "detected_stellar_rate_hz": 1.0e6,
        "separations_mas": np.array([10.0, 20.0]),
        "spectro_throughput_per_anchor": np.array([0.10, 0.40]),
        "spectro_leak_fraction_per_anchor": np.array([1.0e-5, 2.0e-5]),
        "optimization_success_per_anchor": np.array([True, True]),
        "optimization_constraint_margin_per_anchor": np.array([1.0e-6, 1.0e-6]),
        "full_band_constraint_margin_per_anchor": np.array([1.0e-6, 1.0e-6]),
        "enforce_null_constraint": True,
        "null_floor": 1.0e-6,
        "integration_time_s": 10.0,
        "sky_rate_hz_per_spectro_port": 0.0,
        "null_instability": 0.0,
        "servo_bw_hz": 0.0,
    }

    planet, leakage, snr, _max_r = _characterization_rates_for_planet(
        record=record,
        char=char,
        char_curve=char_curve,
        planet_contrast=1.0e-7,
        planet_separation_mas=15.0,
        fallback_planet_rate_hz=0.0,
        fallback_leakage_rate_hz=0.0,
    )

    assert planet == pytest.approx(0.025)
    assert leakage == pytest.approx(15.0)
    assert snr > 0.0

    # A curve with separations but no throughput anchors cannot price the
    # planet, and the scene retune does not stand in for it.
    bare = {k: v for k, v in char_curve.items() if not k.endswith("_per_anchor")}
    priced = _characterization_rates_for_planet(
        record=record, char=char, char_curve=bare, planet_contrast=1.0e-7,
        planet_separation_mas=15.0, fallback_planet_rate_hz=0.0, fallback_leakage_rate_hz=0.0,
    )
    assert all(np.isnan(x) for x in priced)


def test_paper_characterization_rates_mask_infeasible_curve_anchor(
    tmp_path: Path,
) -> None:
    record = _collection(_config(), _state(), tmp_path).records[0]
    char_curve = {
        "detected_stellar_rate_hz": 1.0e6,
        "separations_mas": np.array([10.0, 20.0]),
        "spectro_throughput_per_anchor": np.array([0.10, 0.40]),
        "spectro_leak_fraction_per_anchor": np.array([1.0e-5, 2.0e-5]),
        "optimization_success_per_anchor": np.array([True, True]),
        "optimization_constraint_margin_per_anchor": np.array([1.0e-6, 1.0e-6]),
        "full_band_constraint_margin_per_anchor": np.array([-1.0e-4, -1.0e-4]),
        "enforce_null_constraint": True,
        "null_floor": 1.0e-6,
    }

    planet, leakage, snr, _max_r = _characterization_rates_for_planet(
        record=record,
        char=None,
        char_curve=char_curve,
        planet_contrast=1.0e-7,
        planet_separation_mas=15.0,
        fallback_planet_rate_hz=1.0,
        fallback_leakage_rate_hz=2.0,
    )

    assert np.isnan(planet)
    assert np.isnan(leakage)
    assert np.isnan(snr)


def test_pdi_snr_uses_inferred_dark_port_count(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_signal_to_noise_pdi(**kwargs: object) -> float:
        captured.update(kwargs)
        return 9.0

    import nullsim.physics.pdi as pdi

    monkeypatch.setattr(pdi, "signal_to_noise_pdi", fake_signal_to_noise_pdi)
    snr = _pdi_snr(
        {
            "planet_signal_rate_dark": 1.0,
            "leakage_rate_dark": 2.0,
            "pol_fraction_orbit_avg": 0.3,
            "sky_rate_per_dark_port": 2.0,
            "dark_rate_per_dark_port": 0.5,
        },
        10.0,
        modulation_period_s=60.0,
        n_dark_ports=11,
        rate_scale=1.0,
    )
    assert snr == pytest.approx(9.0)
    assert captured["n_dark_ports_per_arm"] == 11
    # Review 2026-11-07 row 58: the survey row's sky and dark reach the PDI.
    assert captured["sky_rate_hz_per_dark_port_per_arm"] == pytest.approx(2.0)
    assert captured["dark_rate_hz_per_port_per_arm"] == pytest.approx(0.5)


def test_pdi_dual_pol_factor_only_for_scalar_pipelines_and_only_once(
    tmp_path: Path,
) -> None:
    """Review 2026-11-07 Issue 15: the 0.87 scalar to dual polarization factor
    applies only without polarization stages, and the char fallback (no char
    rates) must not receive it a second time."""

    from nullsim.outputs.paper import _pdi_row

    row = {
        "name": "p",
        "radius_rearth": 10.0,
        "planet_signal_rate_dark": 4.0,
        "leakage_rate_dark": 100.0,
    }
    scalar = _collection(
        _config(), _state(), tmp_path
    )
    dual = _collection(
        _config(extra_stage_types=("polarization.pbs_split",)),
        _state(),
        tmp_path,
    )

    scalar_row = _pdi_row(row, scalar)
    dual_row = _pdi_row(row, dual)

    assert scalar_row["char_planet_signal_rate_pdi"] == pytest.approx(4.0 * 0.87)
    assert scalar_row["char_leakage_rate_pdi"] == pytest.approx(100.0 * 0.87)
    assert dual_row["char_planet_signal_rate_pdi"] == pytest.approx(4.0)
    assert dual_row["char_leakage_rate_pdi"] == pytest.approx(100.0)


def test_interp_gapped_never_bridges_or_clamps() -> None:
    """Review 2026-11-07 row 59: failed anchors are gaps, a lone anchor is
    valid only at its own separation, and outside the grid is NaN."""

    from nullsim.outputs.paper import _interp_gapped

    xs = np.array([30.0, 10.0, 20.0, 40.0])
    ys = np.array([3.0, 1.0, 2.0, 4.0])
    valid = np.array([False, True, True, True])

    assert _interp_gapped(xs, ys, valid, 15.0) == pytest.approx(1.5)
    assert _interp_gapped(xs, ys, valid, 20.0) == pytest.approx(2.0)
    assert np.isnan(_interp_gapped(xs, ys, valid, 25.0))  # touches failed 30
    assert np.isnan(_interp_gapped(xs, ys, valid, 30.0))
    assert np.isnan(_interp_gapped(xs, ys, valid, 5.0))
    assert np.isnan(_interp_gapped(xs, ys, valid, 45.0))

    lone = np.array([False, True, False, False])
    assert _interp_gapped(xs, ys, lone, 10.0) == pytest.approx(1.0)
    assert np.isnan(_interp_gapped(xs, ys, lone, 12.0))


def test_contrast_limit_treats_infinite_contrast_as_gap(tmp_path: Path) -> None:
    from nullsim.outputs.paper import _contrast_limit_at
    from nullsim.stages.detector.ideal_counter import CONTRAST_CURVE_DTYPE

    curve = np.empty(3, dtype=CONTRAST_CURVE_DTYPE)
    curve["separation_mas"] = (10.0, 20.0, 40.0)
    curve["contrast"] = (1.0e-6, np.inf, 1.0e-7)
    state = replace(_state(), results=replace(_state().results, contrast_curve=curve))
    record = _collection(_config(), state, tmp_path).records[0]

    assert np.isnan(_contrast_limit_at(record, 15.0))
    assert np.isnan(_contrast_limit_at(record, 50.0))
    assert _contrast_limit_at(record, 40.0) == pytest.approx(1.0e-7)


def test_char_curve_single_surviving_anchor_is_valid_only_at_its_separation(
    tmp_path: Path,
) -> None:
    record = _collection(_config(), _state(), tmp_path).records[0]
    char_curve = {
        "detected_stellar_rate_hz": 1.0e6,
        "separations_mas": np.array([10.0, 20.0, 40.0]),
        "spectro_throughput_per_anchor": np.array([0.1, 0.2, 0.4]),
        "spectro_leak_fraction_per_anchor": np.array([1.0e-5, 2.0e-5, 4.0e-5]),
        "optimization_success_per_anchor": np.array([False, True, False]),
    }
    kwargs = dict(
        record=record,
        char=None,
        char_curve=char_curve,
        planet_contrast=1.0e-7,
        fallback_planet_rate_hz=1.0,
        fallback_leakage_rate_hz=2.0,
    )

    at_anchor = _characterization_rates_for_planet(planet_separation_mas=20.0, **kwargs)
    off_anchor = _characterization_rates_for_planet(planet_separation_mas=30.0, **kwargs)

    assert at_anchor[0] == pytest.approx(1.0e6 * 1.0e-7 * 0.2)
    assert at_anchor[1] == pytest.approx(1.0e6 * 2.0e-5)
    assert np.isnan(off_anchor[0]) and np.isnan(off_anchor[1])


def test_char_curve_rescaled_to_cell_moves_floor_eps_and_bandwidth() -> None:
    """Review 2026-11-07 Issue 14: a borrowed curve keeps the donor chip's
    throughput and static leak but takes the floor, eps, and bandwidth from
    the host cell's retuned ``characterization.spectro``.

    Hand values: spectro floors 3e-6 (donor) and 1.2e-5 (host) scale the
    per-anchor floor 4x, so leak = static + 4 floor = [8.1e-6, 16.2e-6].
    Bandwidth comes from the host spectro. Without the leak RMS keys there is
    no anchor-wise decomposition, so the host's scalar eps replaces the
    curve's and the donor's per-anchor eps must not survive.
    """

    from nullsim.outputs.paper import _char_curve_rescaled_to_cell

    donor_curve = {
        "spectro_throughput_per_anchor": np.array([0.3, 0.5]),
        "spectro_static_leak_fraction_per_anchor": np.array([1.0e-7, 2.0e-7]),
        "realized_spectro_floor_per_anchor": np.array([2.0e-6, 4.0e-6]),
        "spectro_leak_fraction_per_anchor": np.array([2.1e-6, 4.2e-6]),
        "realized_spectro_floor": 3.0e-6,
        "eps_systematic": 0.05,
        "eps_systematic_per_anchor": np.array([0.04, 0.06]),
        "servo_bw_hz": 3784.0,
    }
    donor_spectro = {"realized_spectro_floor": 3.0e-6, "eps_systematic": 0.05}
    cell_spectro = {
        "realized_spectro_floor": 1.2e-5,
        "eps_systematic": 0.098,
        "servo_bw_hz": 0.0,
        "with_fringe_tracking": False,
    }

    curve = _char_curve_rescaled_to_cell(
        donor_curve, donor_spectro=donor_spectro, cell_spectro=cell_spectro
    )

    np.testing.assert_allclose(curve["spectro_throughput_per_anchor"], [0.3, 0.5])
    np.testing.assert_allclose(
        curve["spectro_leak_fraction_per_anchor"], [8.1e-6, 16.2e-6]
    )
    assert curve["realized_spectro_floor"] == pytest.approx(1.2e-5)
    assert curve["eps_systematic"] == pytest.approx(0.098)
    assert "eps_systematic_per_anchor" not in curve
    assert curve["servo_bw_hz"] == 0.0
    assert curve["with_fringe_tracking"] is False
    # The donor payload is left untouched.
    np.testing.assert_allclose(
        donor_curve["spectro_leak_fraction_per_anchor"], [2.1e-6, 4.2e-6]
    )


def _eps_probe_curve() -> dict:
    """Reviewer's probe: anchor leakages [1e-6, 1e-7], eps [0.01, 0.1].

    nsc = 2, null instability [0.016, 0.16] and speckle CV [0.006, 0.06]:
    hypot(0.008, 0.006) = 0.01 and hypot(0.08, 0.06) = 0.1, so
    eps x leakage = [1e-8, 1e-8].
    """

    return {
        "spectro_static_leak_fraction_per_anchor": np.array([5.0e-7, 5.0e-8]),
        "realized_spectro_floor_per_anchor": np.array([5.0e-7, 5.0e-8]),
        "spectro_leak_fraction_per_anchor": np.array([1.0e-6, 1.0e-7]),
        "null_instability_per_anchor": np.array([0.016, 0.16]),
        "eps_systematic_per_anchor": np.array([0.01, 0.1]),
        "eps_systematic": 0.055,
        "nsc_systematic_reduction": 2.0,
    }


def test_char_curve_rescale_keeps_eps_times_leakage_for_unchanged_budgets() -> None:
    """Review 2026-11-07 Codex item 1: eps is a CV against each anchor's own
    leakage. With donor and host budgets equal, eps x leakage must stay
    [1e-8, 1e-8]; copying one scene eps to every anchor made it
    [1e-7, 1e-8]."""

    from nullsim.outputs.paper import _char_curve_rescaled_to_cell

    spectro = {
        "realized_spectro_floor": 2.0e-6,
        "spectro_leak_rms_fraction": 3.0e-8,
        "eps_systematic": 0.03,
    }
    curve = _char_curve_rescaled_to_cell(
        _eps_probe_curve(), donor_spectro=spectro, cell_spectro=dict(spectro)
    )

    np.testing.assert_allclose(
        curve["eps_systematic_per_anchor"] * curve["spectro_leak_fraction_per_anchor"],
        [1.0e-8, 1.0e-8],
    )


def test_char_curve_rescale_scales_fluctuation_amplitude_not_cv() -> None:
    """Floor ratio 3 and leak RMS ratio 1, by hand: new leakage
    static + 3 floor = [2e-6, 2e-7]; dynamic RMS ni x old leak = [1.6e-8,
    1.6e-8] unchanged, so ni = [8e-3, 0.08] and eps = hypot(ni / 2, speckle)
    = hypot(0.004, 0.006) = 0.0072111 and hypot(0.04, 0.06) = 0.072111.
    A leak RMS ratio of 2 instead doubles the dynamic term at fixed floor:
    hypot(0.016, 0.006) = 0.017088 and hypot(0.16, 0.06) = 0.17088."""

    from nullsim.outputs.paper import _char_curve_rescaled_to_cell

    donor = {"realized_spectro_floor": 1.0e-6, "spectro_leak_rms_fraction": 1.0e-8}
    curve = _char_curve_rescaled_to_cell(
        _eps_probe_curve(),
        donor_spectro=donor,
        cell_spectro={"realized_spectro_floor": 3.0e-6, "spectro_leak_rms_fraction": 1.0e-8},
    )
    np.testing.assert_allclose(curve["spectro_leak_fraction_per_anchor"], [2.0e-6, 2.0e-7])
    np.testing.assert_allclose(
        curve["eps_systematic_per_anchor"], [0.0072111, 0.072111], rtol=1.0e-4
    )

    curve = _char_curve_rescaled_to_cell(
        _eps_probe_curve(),
        donor_spectro=donor,
        cell_spectro={"realized_spectro_floor": 1.0e-6, "spectro_leak_rms_fraction": 2.0e-8},
    )
    np.testing.assert_allclose(
        curve["eps_systematic_per_anchor"], [0.017088, 0.17088], rtol=1.0e-4
    )
    assert curve["eps_systematic"] == pytest.approx(
        float(np.median(curve["eps_systematic_per_anchor"]))
    )


def test_char_curve_rescale_survives_zero_donor_floor() -> None:
    """Review 2026-11-07 Codex item 2: a noiseless donor (floor 0) must not
    divide by zero. Both zero: unchanged. Host 4e-6: every anchor takes the
    host's scene floor and the curve is flagged."""

    from nullsim.outputs.paper import _char_curve_rescaled_to_cell

    zero = {"realized_spectro_floor": 0.0}
    curve = _char_curve_rescaled_to_cell(
        _eps_probe_curve(), donor_spectro=zero, cell_spectro=dict(zero)
    )
    np.testing.assert_allclose(curve["spectro_leak_fraction_per_anchor"], [1.0e-6, 1.0e-7])
    assert "floor_from_host_scene" not in curve

    curve = _char_curve_rescaled_to_cell(
        _eps_probe_curve(),
        donor_spectro=zero,
        cell_spectro={"realized_spectro_floor": 4.0e-6},
    )
    np.testing.assert_allclose(curve["realized_spectro_floor_per_anchor"], [4.0e-6, 4.0e-6])
    np.testing.assert_allclose(curve["spectro_leak_fraction_per_anchor"], [4.5e-6, 4.05e-6])
    assert curve["floor_from_host_scene"] is True


def test_sky_rate_prefers_background_total_over_sky(tmp_path: Path) -> None:
    """Review 2026-11-07 Codex item 4: the PDI background is sky plus thermal
    and exozodi: the rate performance.standard charged, else a background
    stage's background_rate_hz_per_dark_port before its sky."""

    from nullsim.outputs.paper import _sky_rate_per_dark_port

    background = {"sky_rate_hz_per_dark_port": 2.0, "background_rate_hz_per_dark_port": 5.0}
    state = replace(
        _state(),
        results=Results().add_component("background.space_zodi", background),
    )
    assert _sky_rate_per_dark_port(_collection(_config(), state, tmp_path).records[0]) == 5.0

    state = replace(
        state,
        results=state.results.add_component(
            "performance.standard", {"sky_rate_hz_per_port": 7.0}
        ),
    )
    assert _sky_rate_per_dark_port(_collection(_config(), state, tmp_path).records[0]) == 7.0


def test_char_curve_eps_is_interpolated_per_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The curve's per-anchor eps (each anchor's retuned-port leak CV) is used
    at the planet's separation: 0.02 and 0.06 at 10 and 20 mas give 0.04 at
    15 mas, not the 0.5 scalar median."""

    import nullsim.stages.performance.standard as standard

    captured: dict[str, float] = {}
    real = standard._compute_snr

    def spy(**kwargs: object) -> dict:
        captured["eps"] = float(kwargs["eps"])
        return real(**kwargs)

    monkeypatch.setattr(standard, "_compute_snr", spy)
    record = _collection(_config(), _state(), tmp_path).records[0]
    char_curve = {
        "detected_stellar_rate_hz": 1.0e6,
        "separations_mas": np.array([10.0, 20.0]),
        "spectro_throughput_per_anchor": np.array([0.5, 0.5]),
        "spectro_leak_fraction_per_anchor": np.array([1.0e-3, 1.0e-3]),
        "eps_systematic": 0.5,
        "eps_systematic_per_anchor": np.array([0.02, 0.06]),
        "servo_bw_hz": 0.0,
    }
    kwargs = dict(
        record=record,
        char=None,
        planet_contrast=1.0e-4,
        fallback_planet_rate_hz=0.0,
        fallback_leakage_rate_hz=0.0,
    )

    _characterization_rates_for_planet(
        char_curve=char_curve, planet_separation_mas=15.0, **kwargs
    )
    assert captured["eps"] == pytest.approx(0.04)

    scalar_only = {k: v for k, v in char_curve.items() if k != "eps_systematic_per_anchor"}
    _characterization_rates_for_planet(
        char_curve=scalar_only, planet_separation_mas=15.0, **kwargs
    )
    assert captured["eps"] == pytest.approx(0.5)


def test_char_curve_sky_is_the_planet_anchor_sky(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 2026-11-07 second Codex pass, item 1: each anchor's retuned row
    routes its own sky. Anchors at 10 and 20 mas carry 10 and 90 Hz (median
    50 Hz): a planet at 10 mas is charged 10 Hz in the SNR and 10 Hz x 1 port
    in max R, and one at 15 mas the interpolated 50 Hz. Without the
    per-anchor array the scalar is used."""

    import nullsim.physics.spectroscopy as spectroscopy
    import nullsim.stages.performance.standard as standard

    snr_sky: list[float] = []
    max_r_sky: list[float] = []
    real = standard._compute_snr

    def spy(**kwargs: object) -> dict:
        snr_sky.append(float(kwargs["sky_rate_hz_per_port"]))
        return real(**kwargs)

    def fake_max_r(**kwargs: object) -> float:
        max_r_sky.append(float(kwargs["sky_rate_hz_per_spectro_port"]))
        return 100.0

    monkeypatch.setattr(standard, "_compute_snr", spy)
    monkeypatch.setattr(spectroscopy, "max_spectral_resolution", fake_max_r)
    record = _collection(_config(), _state(), tmp_path).records[0]
    char_curve = {
        "detected_stellar_rate_hz": 1.0e6,
        "separations_mas": np.array([10.0, 20.0]),
        "spectro_throughput_per_anchor": np.array([0.5, 0.5]),
        "spectro_leak_fraction_per_anchor": np.array([1.0e-5, 1.0e-5]),
        "sky_rate_hz_per_spectro_port": 50.0,
        "sky_rate_hz_per_spectro_port_per_anchor": np.array([10.0, 90.0]),
        "servo_bw_hz": 0.0,
    }
    kwargs = dict(
        record=record,
        char=None,
        planet_contrast=1.0e-4,
        fallback_planet_rate_hz=0.0,
        fallback_leakage_rate_hz=0.0,
    )

    for separation in (10.0, 15.0):
        _characterization_rates_for_planet(
            char_curve=char_curve, planet_separation_mas=separation, **kwargs
        )
    scalar_only = {
        k: v for k, v in char_curve.items()
        if k != "sky_rate_hz_per_spectro_port_per_anchor"
    }
    _characterization_rates_for_planet(
        char_curve=scalar_only, planet_separation_mas=10.0, **kwargs
    )

    assert snr_sky == [pytest.approx(10.0), pytest.approx(50.0), pytest.approx(50.0)]
    assert max_r_sky == snr_sky


def test_char_max_r_uses_characterization_band_and_r_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 2026-11-07 second Codex pass, items 2 and 3: max R searches the
    characterization band and R interval the stage published (curve first,
    then spectro), and the global grid band only as a last resort."""

    import nullsim.physics.spectroscopy as spectroscopy
    from nullsim.outputs.paper import _char_max_resolving_power

    record = _collection(_config(), _state(), tmp_path).records[0]
    common = dict(
        planet_rate_hz=0.1,
        leakage_rate_hz=1.0,
        dark_rate_hz_per_port=0.0,
        sky_rate_hz_per_port=0.0,
        n_spectro_ports=1,
        integration_time_s=14400.0,
        eps_systematic=0.0,
        servo_bw_hz=0.0,
    )
    band = {"band_lambda_m": 1.25e-6, "band_bandwidth_m": 0.2e-6}

    # Item 3, real primitive: 0.1 Hz planet on 1 Hz leakage over 4 h reaches
    # exact R = 500/11 = 45.4545... with the default floor of 1 (direct
    # max_spectral_resolution call); with the stage's floor of 300 no R in
    # [300, cap] qualifies, so 0.
    assert _char_max_resolving_power(
        record, char={**band, "resolving_power_floor": 1.0}, **common
    ) == pytest.approx(500.0 / 11.0, rel=1.0e-6)
    assert _char_max_resolving_power(
        record, char={**band, "resolving_power_floor": 300.0}, **common
    ) == 0.0

    seen: list[dict] = []

    def fake_max_r(**kwargs: object) -> float:
        seen.append(kwargs)
        return 100.0

    monkeypatch.setattr(spectroscopy, "max_spectral_resolution", fake_max_r)
    curve_band = {"band_lambda_m": 1.1e-6, "band_bandwidth_m": 0.075e-6}
    _char_max_resolving_power(record, char=band, char_curve=curve_band, **common)
    _char_max_resolving_power(record, char=band, **common)
    _char_max_resolving_power(record, char=None, **common)

    curve_call, spectro_call, grid_call = seen
    assert curve_call["band_lambda_m"] == pytest.approx(1.1e-6)
    assert curve_call["band_bandwidth_m"] == pytest.approx(0.075e-6)
    assert spectro_call["band_lambda_m"] == pytest.approx(1.25e-6)
    assert spectro_call["band_bandwidth_m"] == pytest.approx(0.2e-6)
    # _config's grid: 1.0 um center, 0.1 um bandwidth.
    assert grid_call["band_lambda_m"] == pytest.approx(1.0e-6)
    assert grid_call["band_bandwidth_m"] == pytest.approx(0.1e-6)


def test_char_max_r_charges_awg_throughput(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 2026-11-07 row 31 and Codex item 3: the paper's max R repeats
    characterization.spectro's call. AWG: its throughput, detector pixels per
    port n_detector_pixels_per_bin / n_ports = 6 / 3 = 2, its pixels per
    resolution element, sky 2 Hz per port x 3 ports = 6 Hz, and the stage's
    snr_min and cap. MKID: throughput 1, mkid_n_spectro_pixels, 1 pixel per
    resolution element."""

    import nullsim.physics.spectroscopy as spectroscopy
    from nullsim.outputs.paper import _awg_throughput

    seen: list[dict] = []

    def fake_max_r(**kwargs: object) -> float:
        seen.append(kwargs)
        return 100.0

    monkeypatch.setattr(spectroscopy, "max_spectral_resolution", fake_max_r)
    record = _collection(_config(), _state(), tmp_path).records[0]
    base = {
        "detected_stellar_rate_hz": 1.0e6,
        "spectro_throughput": 0.25,
        "spectro_band_leak_fraction": 1.0e-5,
        "D": 0.0,
        "servo_bw_hz": 0.0,
        "spectro_indices": np.array([1, 2, 3], dtype=np.intp),
        "sky_rate_hz_per_spectro_port": 2.0,
        "snr_min_per_bin": 5.0,
        "resolving_power_cap": 5000.0,
    }
    awg = {"throughput": 0.7, "n_detector_pixels_per_bin": 6, "pixels_per_resolution_element": 3}
    for char in (
        {**base, "spectrograph": "awg", "awg": awg},
        {**base, "spectrograph": "mkid", "mkid_n_spectro_pixels": 4},
    ):
        _characterization_rates_for_planet(
            record=record,
            char=char,
            planet_contrast=1.0e-7,
            planet_separation_mas=10.0,
            fallback_planet_rate_hz=0.0,
            fallback_leakage_rate_hz=0.0,
        )

    awg_call, mkid_call = seen
    assert awg_call["spectro_throughput"] == pytest.approx(0.7)
    assert awg_call["n_spectro_pixels"] == 2
    assert awg_call["pixels_per_resolution_element"] == 3
    assert awg_call["sky_rate_hz_per_spectro_port"] == pytest.approx(6.0)
    assert awg_call["snr_min"] == pytest.approx(5.0)
    assert awg_call["resolving_power_cap"] == pytest.approx(5000.0)
    assert mkid_call["spectro_throughput"] == pytest.approx(1.0)
    assert mkid_call["n_spectro_pixels"] == 4
    assert mkid_call["pixels_per_resolution_element"] == 1
    assert _awg_throughput(None) == 1.0


def test_char_pdi_charges_spectro_port_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 2026-11-07 row 58: the characterization PDI charges the spectro
    ports' sky and dark with the spectro port count. The primitive sums
    per-arm rates over two arms, so the arm-total sky 4 Hz and dark 2 Hz per
    port enter as 2 and 1 Hz per arm on 3 ports (totals 12 and 6 Hz, the
    characterization stage's Sky and D budgets)."""

    import nullsim.physics.pdi as pdi
    from nullsim.outputs.paper import _pdi_row

    calls: list[dict[str, object]] = []

    def fake_signal_to_noise_pdi(**kwargs: object) -> float:
        calls.append(kwargs)
        return 1.0

    monkeypatch.setattr(pdi, "signal_to_noise_pdi", fake_signal_to_noise_pdi)
    row = {
        "name": "p",
        "radius_rearth": 10.0,
        "planet_signal_rate_dark": 4.0,
        "leakage_rate_dark": 100.0,
        "sky_rate_per_dark_port": 9.0,
        "char_planet_signal_rate": 1.0,
        "char_leakage_rate": 10.0,
        "char_n_spectro_ports": 3,
        "char_sky_rate_per_spectro_port": 4.0,
        "char_dark_rate_per_spectro_port": 2.0,
    }
    _pdi_row(row, _collection(_config(), _state(), tmp_path))

    detection, characterization = calls
    assert detection["sky_rate_hz_per_dark_port_per_arm"] == pytest.approx(9.0)
    assert characterization["n_dark_ports_per_arm"] == 3
    assert characterization["sky_rate_hz_per_dark_port_per_arm"] == pytest.approx(2.0)
    assert characterization["dark_rate_hz_per_port_per_arm"] == pytest.approx(1.0)


def test_char_pdi_charges_the_broadband_spectrograph_throughput(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The survey's characterization rates are before the spectrograph; the
    characterization PDI charges char_broadband_throughput (0.5) to the
    planet, the leak, and the sky, as the broadband SNR did, but not to dark,
    to detection mode, or to the rates it exports."""

    import nullsim.physics.pdi as pdi
    from nullsim.outputs.paper import _pdi_row

    calls: list[dict[str, object]] = []

    def fake_signal_to_noise_pdi(**kwargs: object) -> float:
        calls.append(kwargs)
        return 1.0

    monkeypatch.setattr(pdi, "signal_to_noise_pdi", fake_signal_to_noise_pdi)
    row = {
        "name": "p",
        "radius_rearth": 10.0,
        "planet_signal_rate_dark": 4.0,
        "leakage_rate_dark": 100.0,
        "sky_rate_per_dark_port": 9.0,
        "char_planet_signal_rate": 1.0,
        "char_leakage_rate": 10.0,
        "char_n_spectro_ports": 3,
        "char_sky_rate_per_spectro_port": 4.0,
        "char_dark_rate_per_spectro_port": 2.0,
    }
    collection = _collection(_config(), _state(), tmp_path)
    _pdi_row(row, collection)
    out = _pdi_row({**row, "char_broadband_throughput": 0.5}, collection)

    det_off, char_off, det_on, char_on = calls
    assert det_on == det_off
    for key in ("planet_rate_total_hz", "stellar_leakage_rate_total_hz",
                "sky_rate_hz_per_dark_port_per_arm"):
        assert char_on[key] == pytest.approx(0.5 * char_off[key]), key
    assert char_on["dark_rate_hz_per_port_per_arm"] == char_off["dark_rate_hz_per_port_per_arm"]
    # The exported rates stay before the spectrograph; the throughput is its
    # own column.
    assert out["char_planet_signal_rate_pdi"] == pytest.approx(char_off["planet_rate_total_hz"])
    assert out["char_leakage_rate_pdi"] == pytest.approx(
        char_off["stellar_leakage_rate_total_hz"]
    )
    assert out["char_broadband_throughput"] == 0.5


def test_survey_rows_rescale_borrowed_char_floor_and_flag_rows(
    tmp_path: Path,
) -> None:
    """End to end through ``_survey_rows``: hosts priced on the curveless J=6
    cell alone (at or beyond it) borrow the J=4 chip with the J=6 spectro
    floor, and are flagged."""

    from nullsim.outputs.paper import _survey_rows

    anchors = np.array([0.1, 1.0e7])

    def cell(jmag: float, *, spectro_floor: float, with_curve: bool) -> RunRecord:
        results = Results().add_component(
            "performance.standard", {"stellar_rate_hz_total": 1.0e6}
        )
        results = results.add_component(
            "characterization.spectro",
            {
                "realized_spectro_floor": spectro_floor,
                "eps_systematic": 0.0,
                "servo_bw_hz": 1000.0,
                "spectro_indices": np.array([1], dtype=np.intp),
                "D": 0.0,
            },
        )
        if with_curve:
            results = results.add_component(
                "characterization.detection_curve",
                {
                    "detected_stellar_rate_hz": 1.0e6,
                    "separations_mas": anchors,
                    "spectro_throughput_per_anchor": np.full(2, 0.5),
                    "spectro_static_leak_fraction_per_anchor": np.full(2, 1.0e-7),
                    "realized_spectro_floor_per_anchor": np.full(2, 2.0e-6),
                    "spectro_leak_fraction_per_anchor": np.full(2, 2.1e-6),
                    "eps_systematic": 0.0,
                },
            )
        return RunRecord(
            config=_config(),
            result=RunResult(
                state=replace(_state(), results=results),
                diagnostics={},
                timings=(),
                cache_hit_count=0,
                config_hash="cfg",
            ),
            run_dir=tmp_path,
            coord_tuple=(("scene.star.jmag", jmag),),
        )

    collection = RunCollection(
        config=_config(),
        records=(
            cell(4.0, spectro_floor=1.0e-5, with_curve=True),
            cell(6.0, spectro_floor=3.0e-5, with_curve=False),
        ),
        output_dir=tmp_path,
    )

    rows = _survey_rows(collection)
    borrowed = [r for r in rows if 6.0 <= float(r["host_jmag"] or 0.0) < 7.0]
    native = [r for r in rows if 3.0 < float(r["host_jmag"] or 99.0) < 4.0]
    # Between 4 and 6 the J = 6 level contributes a curve borrowed from J = 4,
    # and the row records that donor although the J = 4 level is nearer.
    blended = [r for r in rows if 4.0 < float(r["host_jmag"] or 0.0) < 5.0
               and 0.0 < r["char_jmag_weight_hi"] < 1.0]
    assert borrowed and native and blended
    for row in borrowed:
        stellar = 1.0e6 * 10.0 ** (-0.4 * (row["host_jmag"] - 4.0))
        # static 1e-7 + floor 2e-6 x (3e-5 / 1e-5)
        assert row["char_leakage_rate"] == pytest.approx(stellar * 6.1e-6)
        assert row["char_floor_scaled_from_jmag"] == 4.0
        assert row["host_jmag_outside_sweep"] == int(row["host_jmag"] > 6.0)
    for row in native:
        assert np.isnan(row["char_floor_scaled_from_jmag"])
    for row in blended:
        assert row["char_floor_scaled_from_jmag"] == 4.0
        assert "curve from J 4" in row["char_chip_choice"]

    caption = _latex_characterization_table({"Rocky": borrowed[:1]})
    assert "retuned spectro floors" in caption


def test_pdi_displayed_snr_sorts_finite_first_and_sinks_nan() -> None:
    """The PDI survey table sorts by its displayed SNR with NaN/missing last.

    Regression: the table displays ``snr_pdi_continuous_4h`` but was sorted by
    ``snr_char_pdi_continuous_4h``, and NaN sort keys disordered finite rows.
    """

    from nullsim.outputs.paper import _pdi_displayed_snr

    rows = [
        {"name": "a", "snr_pdi_continuous_4h": 0.9, "snr_char_pdi_continuous_4h": 9.0},
        {
            "name": "b",
            "snr_pdi_continuous_4h": float("nan"),
            "snr_char_pdi_continuous_4h": 5.0,
        },
        {"name": "c", "snr_pdi_continuous_4h": 2.1, "snr_char_pdi_continuous_4h": 0.5},
        {"name": "d"},  # missing the displayed metric entirely
    ]

    ordered = sorted(rows, key=_pdi_displayed_snr, reverse=True)
    assert [row["name"] for row in ordered] == ["c", "a", "b", "d"]
    assert _pdi_displayed_snr(rows[1]) == float("-inf")
    assert _pdi_displayed_snr(rows[3]) == float("-inf")


def test_characterization_rates_skipped_curve_cell_yields_nan_snr() -> None:
    """When separation-resolved curves are produced for the run but skipped for
    this cell, the scalar single-scene retune must not supply a per-planet
    characterization SNR (regression for skip_jmags cells)."""

    from nullsim.outputs.paper import _characterization_rates_for_planet

    planet_rate, leak_rate, snr, _max_r = _characterization_rates_for_planet(
        record=None,
        char={"snr": 5.0, "spectro_throughput": 0.3, "optimization_success": True},
        char_curve=None,
        planet_contrast=1.0e-9,
        planet_separation_mas=10.0,
        fallback_planet_rate_hz=2.0,
        fallback_leakage_rate_hz=3.0,
        curve_expected=True,
    )
    assert planet_rate == 2.0
    assert leak_rate == 3.0
    assert np.isnan(snr)

    # No curves anywhere in the run: char=None falls back with SNR 0.0.
    pr, lr, snr0, _max_r0 = _characterization_rates_for_planet(
        record=None,
        char=None,
        char_curve=None,
        planet_contrast=1.0e-9,
        planet_separation_mas=10.0,
        fallback_planet_rate_hz=2.0,
        fallback_leakage_rate_hz=3.0,
    )
    assert (pr, lr, snr0) == (2.0, 3.0, 0.0)


def _config(extra_stage_types: tuple[str, ...] = ()):
    stages = [{"id": "scene", "type": "scene.point_source"}]
    stages += [{"id": f"extra{i}", "type": kind} for i, kind in enumerate(extra_stage_types)]
    raw_config = {
        "run": {"name": "paper_test", "seed": 1},
        "grid": {
            "wavelength_center_um": 1.0,
            "wavelength_bandwidth_um": 0.1,
            "n_wavelength_bins": 3,
        },
        "scene": {
            "star": {
                "jmag": 5.0,
                "angular_diameter_mas": 1.0,
                "distance_pc": 5.0,
            },
            "planet": {
                "contrast": 1.0e-6,
                "separation_mas": 20.0,
                "position_angle_deg": 90.0,
            },
        },
        "observation": {"integration_time_s": 10.0},
        "pipeline": {"stages": stages},
        "output": {
            "paper": True,
            "plots": ["null_transmission_map"],
            "tables": ["performance_summary"],
            "formats": {"plots": ["pdf"], "tables": ["json"]},
            "null_transmission_map": {
                "n_pix": 17,
                "fov_mas": 40.0,
                "log_scale": True,
                "log_floor": 1.0e-12,
                "save_arrays": True,
            },
        },
    }
    return resolve_config(raw_config)


def _collection(config, state: SimulationState, tmp_path: Path) -> RunCollection:
    result = RunResult(
        state=state,
        diagnostics={},
        timings=(),
        cache_hit_count=0,
        config_hash="cfg",
    )
    return RunCollection(
        config=config,
        records=(
            RunRecord(
                config=config,
                result=result,
                run_dir=tmp_path / "cell",
                coord_tuple=(),
            ),
        ),
        output_dir=tmp_path,
    )


def _state() -> SimulationState:
    wavelength_grid_um = (0.95, 1.0, 1.05)
    state = SimulationState.empty({"wavelength_grid_um": wavelength_grid_um})
    positions_pupil_m = np.array([[-5.0, 0.0], [5.0, 0.0]], dtype=np.float64)
    positions_enu_m = np.array([[-42.0, 0.0, 0.0], [42.0, 0.0, 0.0]], dtype=np.float64)
    field = Field(
        amplitudes=np.ones((2, 3, 1), dtype=np.complex128),
        wavelength_grid_um=wavelength_grid_um,
    )
    unitary = np.array(
        [[1.0, 1.0], [1.0, -1.0]],
        dtype=np.complex128,
    ) / np.sqrt(2.0)
    u_stack = np.stack([unitary, unitary, unitary], axis=2)
    results = Results(null_depth=1.0e-5, snr=7.0, calibration_time_s=42.0)
    results = results.add_component(
        "chip.kernel_mzi_mesh",
        {
            "u_stack": u_stack,
            "wavelength_grid_um": wavelength_grid_um,
            "wl_design_um": 1.0,
            "n_modes": 2,
            "n_input_modes": 2,
            "n_bright_ports": 1,
            "n_dark_ports": 1,
            "n_spectro_ports": 0,
        },
    )
    results = results.add_component(
        "sensitivity.detection_curve",
        {
            "coupling_per_sub": np.ones(2, dtype=np.float64),
            "sub_areas_m2": np.ones(2, dtype=np.float64),
            "sub_diameters_m": np.ones(2, dtype=np.float64),
            "dark_indices": np.array([1], dtype=np.intp),
        },
    )
    results = results.add_component(
        "fringe_observability",
        {
            "n_bright_ports": 1,
            "n_physical_piston_modes": 2,
            "n_differential_piston_modes": 1,
            "rank": 1,
            "condition_number": 10.0,
            "crlb_piston_rms_nm": 1.2,
            "gauss_newton_monte_carlo": {"median_residual_rms_nm": 2.3},
            "cophasing_handoff_monte_carlo": {
                "median_science_residual_rms_nm": 3.4,
                "science_lock_fraction": 0.95,
                "edge_wrap_fraction": 0.01,
            },
        },
    )
    geometry = Geometry(
        diameter_m=1.0,
        area_m2=1.0,
        collecting_area_m2=2.0,
        effective_collecting_area_m2=2.0,
        n_apertures=2,
        aperture_positions_enu_m=positions_enu_m,
        aperture_positions_pupil_m=positions_pupil_m,
    ).add_component(
        "telescope.fixed_aperture",
        {"aperture_positions_enu_m": positions_enu_m},
    )
    return replace(
        state,
        geometry=geometry,
        field=field,
        results=results,
    )


def test_survey_rows_scale_snr_det_to_host_jmag_and_preserve_host_char(
    tmp_path: Path,
) -> None:
    """Host-flux-consistent snr_det_4h scales with host J mag while keeping
    sky/dark unscaled; borrowed curves keep host characterization metadata."""

    from nullsim.outputs.paper import _survey_rows

    seps = np.array([0.1, 1.0e7])
    cc = np.array(
        [(0.1, 1.0e-7), (1.0e7, 1.0e-7)],
        dtype=[("separation_mas", np.float64), ("contrast", np.float64)],
    )

    def cell(jmag: float, *, with_curve: bool, char_tp: float) -> RunRecord:
        results = Results(contrast_curve=cc).add_component(
            "performance.standard",
            {
                "stellar_rate_hz_total": 1.0e8,
                "dark_detected_fraction": 1.0,
                "n_dark_ports": 11,
                "integration_time_s": 14400.0,
                "eps_systematic_used": 0.0,
                "servo_bw_hz": 1000.0,
                "with_fringe_tracking": True,
                "sky_rate_hz_per_port": 0.0,
                "dark_rate_hz_per_port": 0.0,
            },
        )
        results = results.add_component(
            "sensitivity.detection_curve",
            {
                "separations_mas": seps,
                "planet_throughputs": np.full(2, 0.2),
                "effective_null_with_disk_by_separation": np.full(2, 1.0e-4),
                "realized_null_depth_kilo": 1.0e-4,
                "null_instability": 0.0,
            },
        )
        results = results.add_component(
            "characterization.spectro",
            {
                "spectro_throughput": char_tp,
                "realized_spectro_floor": 1.0e-5,
                "eps_systematic": 0.0,
                "servo_bw_hz": 1000.0,
                "spectro_indices": np.array([1], dtype=np.intp),
                "D": 0.0,
            },
        )
        if with_curve:
            results = results.add_component(
                "characterization.detection_curve",
                {
                    "detected_stellar_rate_hz": 1.0e8,
                    "separations_mas": seps,
                    "spectro_throughput_per_anchor": np.full(2, 0.5),
                    "spectro_static_leak_fraction_per_anchor": np.full(2, 1.0e-7),
                    "realized_spectro_floor_per_anchor": np.full(2, 1.0e-5),
                    "spectro_leak_fraction_per_anchor": np.full(2, 1.01e-5),
                    "eps_systematic": 0.0,
                },
            )
        return RunRecord(
            config=_config(),
            result=RunResult(
                state=replace(_state(), results=results),
                diagnostics={},
                timings=(),
                cache_hit_count=0,
                config_hash="cfg",
            ),
            run_dir=tmp_path,
            coord_tuple=(("scene.star.jmag", jmag),),
        )

    collection = RunCollection(
        config=_config(),
        records=(
            cell(4.0, with_curve=True, char_tp=0.40),
            cell(6.0, with_curve=False, char_tp=0.25),
        ),
        output_dir=tmp_path,
    )
    rows = _survey_rows(collection)
    by_name = {r["name"]: r for r in rows}
    # 51 Peg b (J=4.66) is fainter than cell J=4.0 -> snr_det_4h strictly below unscaled cell limit.
    peg = by_name["51 Peg b"]
    unscaled_snr = 5.0 * peg["reflected_contrast"] / 1.0e-7
    assert peg["snr_det_4h"] < unscaled_snr
    # Hosts near J=6 borrow the J=4 curve: the throughput column is the curve
    # anchors' at the planet (0.5), the one that priced the SNR, not either
    # cell's scalar retune (0.25, 0.40); the metadata stays the host cell's.
    borrowed = [r for r in rows if 5.2 < float(r["host_jmag"] or 0.0) < 6.8]
    assert borrowed
    assert borrowed[0]["char_spectro_throughput"] == pytest.approx(0.5)
    assert borrowed[0]["char_metadata_from_donor"] == 0


def test_characterization_curve_feasibility_uses_per_anchor_realized_floor() -> None:
    """Each anchor must be gated against its own realized_spectro_floor_per_anchor
    rather than the curve-wide median."""

    from nullsim.outputs.paper import _characterization_curve_feasible_mask

    payload = {
        "enforce_null_constraint": True,
        "null_floor": 1.0e-6,
        # Curve median is 5e-6, but anchor 0 has floor 1e-6 (no slack) and anchor 1 has 1e-5.
        "realized_spectro_floor": 5.0e-6,
        "realized_spectro_floor_per_anchor": np.array([1.0e-6, 1.0e-5]),
        "optimization_success_per_anchor": np.array([True, True]),
        "full_band_constraint_margin_per_anchor": np.array([-3.0e-6, -3.0e-6]),
    }
    mask = _characterization_curve_feasible_mask(payload, (2,))
    assert list(mask) == [False, True]


def test_pdi_row_honors_recover_both_qu_false(tmp_path: Path) -> None:
    """Single-Stokes Q_phi mode (recover_both_qu=False) increases PDI SNR by sqrt(2)
    when a performance.pdi stage sets recover_both_qu=False."""

    import math

    from nullsim.config.schema import PipelineConfig, StageSpec
    from nullsim.outputs.paper import _pdi_row

    row = {
        "name": "Test b",
        "radius_rearth": 1.5,
        "planet_signal_rate_dark": 10.0,
        "leakage_rate_dark": 1.0e5,
        "sky_rate_per_dark_port": 0.0,
        "dark_rate_per_dark_port": 0.0,
        "snr_det_4h": 5.0,
    }
    cfg_qu = _config()
    cfg_q = cfg_qu.model_copy(
        update={
            "pipeline": PipelineConfig(
                stages=(
                    *cfg_qu.pipeline.stages,
                    StageSpec(
                        id="pdi",
                        type="performance.pdi",
                        recover_both_qu=False,
                        modulation_period_s=1.0e-3,
                    ),
                )
            )
        }
    )
    out_qu = _pdi_row(row, _collection(cfg_qu, _state(), tmp_path))
    out_q = _pdi_row(row, _collection(cfg_q, _state(), tmp_path))
    assert out_qu is not None and out_q is not None
    assert out_qu["pdi_recover_both_qu"] is True
    assert out_q["pdi_recover_both_qu"] is False
    # Photon-noise-dominated PDI gains ~sqrt(2) (tiny 2e-5 HWP systematic shift).
    assert out_q["snr_pdi_continuous_4h"] / out_qu["snr_pdi_continuous_4h"] == pytest.approx(
        math.sqrt(2.0), rel=1.0e-4
    )


def test_contrast_limit_all_invalid_suppresses_detection_snr(tmp_path: Path) -> None:
    """An existing contrast curve with no valid entries must return NaN (SNR=0),
    not None (absent curve)."""

    from nullsim.outputs.paper import _contrast_limit_at, _detection_snr_for_planet

    bad_cc = np.array(
        [(10.0, float("nan")), (20.0, float("inf"))],
        dtype=[("separation_mas", np.float64), ("contrast", np.float64)],
    )
    results = Results(contrast_curve=bad_cc).add_component(
        "performance.standard",
        {
            "stellar_rate_hz_total": 1.0e8,
            "dark_detected_fraction": 1.0,
            "n_dark_ports": 11,
            "integration_time_s": 3600.0,
            "eps_systematic_used": 0.0,
            "servo_bw_hz": 1000.0,
            "with_fringe_tracking": True,
            "sky_rate_hz_per_port": 0.0,
            "dark_rate_hz_per_port": 0.0,
        },
    )
    rec = RunRecord(
        config=_config(),
        result=RunResult(
            state=replace(_state(), results=results),
            diagnostics={},
            timings=(),
            cache_hit_count=0,
            config_hash="cfg",
        ),
        run_dir=tmp_path,
        coord_tuple=(),
    )
    limit = _contrast_limit_at(rec, 15.0)
    assert limit is not None and not np.isfinite(limit)
    snr = _detection_snr_for_planet(
        record=rec,
        sensitivity=None,
        reflected_contrast=1.0e-6,
        separation_mas=15.0,
        throughput_dark=0.5,
        effective_null=1.0e-5,
        stellar_rate_hz=1.0e8,
        jmag_flux_scale=1.0,
        contrast_limit=limit,
    )
    assert snr == 0.0


def test_pdi_row_and_latex_table_label_quadrature_peak_polarization(
    tmp_path: Path,
) -> None:
    """Quadrature PDI outputs label peak |P| accurately and drop the stale
    Rp >= 1.5 R_earth caption claim (#79)."""

    from nullsim.outputs.paper import _latex_pdi_table, _pdi_row

    rec = RunRecord(
        config=_config(),
        result=RunResult(
            state=_state(),
            diagnostics={},
            timings=(),
            cache_hit_count=0,
            config_hash="cfg",
        ),
        run_dir=tmp_path,
        coord_tuple=(),
    )
    collection = RunCollection(
        config=_config(),
        records=(rec,),
        output_dir=tmp_path,
    )
    row_quad = _pdi_row(
        {
            "name": "GJ 411 b",
            "host_jmag": 4.2,
            "ang_sep_mas": 31.0,
            "radius_rearth": 1.3,
            "planet_signal_rate_dark": 10.0,
            "leakage_rate_dark": 1000.0,
            "sky_rate_per_dark_port": 100.0,
            "dark_rate_per_dark_port": 0.0,
            "snr_det_4h": 5.0,
            "lambert_phase_convention": "quadrature",
        },
        collection,
    )
    assert row_quad is not None
    assert row_quad["pol_phase_convention"] == "quadrature"
    assert row_quad["pol_fraction"] == pytest.approx(row_quad["pol_fraction_orbit_avg"])
    tex = _latex_pdi_table([row_quad])
    assert "quadrature peak" in tex
    assert "1.5\\,R_\\oplus" not in tex

    # #96/#97: CSV columns include pol_fraction & pol_phase_convention, and
    # invalid separations yield zero PDI SNR even with positive stored rates.
    from nullsim.outputs.paper import _pdi_table_columns

    cols = _pdi_table_columns()
    assert "pol_fraction" in cols
    assert "pol_phase_convention" in cols
    row_invalid = _pdi_row(
        {
            "name": "OutOfRange b",
            "host_jmag": 4.2,
            "ang_sep_mas": 5000.0,
            "radius_rearth": 1.3,
            "planet_signal_rate_dark": 10.0,
            "leakage_rate_dark": 1000.0,
            "sky_rate_per_dark_port": 100.0,
            "dark_rate_per_dark_port": 0.0,
            "snr_det_4h": 0.0,
            "separation_valid": False,
            "lambert_phase_convention": "quadrature",
        },
        collection,
    )
    assert row_invalid is not None
    assert row_invalid["snr_pdi_continuous_4h"] == 0.0
    assert row_invalid["snr_char_pdi_continuous_4h"] == 0.0
    assert row_invalid["pdi_advantage_4h"] == 0.0
    assert "separation_valid" in cols

    from nullsim.outputs.paper import _pdi_hwp_rotation_rate_hz

    base_state = _state()
    unmod_state = replace(
        base_state,
        results=base_state.results.add_component(
            "performance.pdi", {"imperfection_budget": {"modulation_period_s": 0.0}}
        ),
    )
    unmod_collection = RunCollection(
        config=_config(),
        records=(replace(rec, result=replace(rec.result, state=unmod_state)),),
        output_dir=tmp_path,
    )
    assert _pdi_hwp_rotation_rate_hz(unmod_collection) == 0.0
    unmod_row = _pdi_row(
        {
            "name": "Ceiled b",
            "host_jmag": 4.2,
            "ang_sep_mas": 31.0,
            "radius_rearth": 1.3,
            "planet_signal_rate_dark": 1.0,
            "leakage_rate_dark": 1000.0,
            "sky_rate_per_dark_port": 0.0,
            "dark_rate_per_dark_port": 0.0,
            "snr_det_4h": 1.0,
            "lambert_phase_convention": "quadrature",
        },
        unmod_collection,
    )
    assert unmod_row is not None
    assert np.isinf(unmod_row["t5sigma_pdi_continuous_h"])


def test_pdi_row_breaks_jmag_ties_by_saved_pdi_metadata(tmp_path: Path) -> None:
    """When multiple records share host J mag, saved PDI metadata selects the
    matching record's optical imperfection budget regardless of record order."""

    from nullsim.config.schema import PipelineConfig, StageSpec
    from nullsim.outputs.paper import _pdi_row

    base_cfg = _config()
    cfg_mod_30 = base_cfg.model_copy(
        update={
            "scene": base_cfg.scene.model_copy(
                update={"star": base_cfg.scene.star.model_copy(update={"jmag": 5.0})}
            ),
            "pipeline": PipelineConfig(
                stages=(
                    *base_cfg.pipeline.stages,
                    StageSpec(
                        id="pdi",
                        type="performance.pdi",
                        modulation_period_s=0.01,
                        cmrr_db=30.0,
                    ),
                )
            ),
        }
    )
    cfg_unmod_40 = base_cfg.model_copy(
        update={
            "scene": base_cfg.scene.model_copy(
                update={"star": base_cfg.scene.star.model_copy(update={"jmag": 5.0})}
            ),
            "pipeline": PipelineConfig(
                stages=(
                    *base_cfg.pipeline.stages,
                    StageSpec(
                        id="pdi",
                        type="performance.pdi",
                        modulation_period_s=0.0,
                        cmrr_db=40.0,
                    ),
                )
            ),
        }
    )
    rec_a = RunRecord(
        config=cfg_mod_30,
        result=RunResult(
            state=_state(), diagnostics={}, timings=(), cache_hit_count=0, config_hash="a"
        ),
        run_dir=tmp_path,
        coord_tuple=(("scene.star.jmag", 5.0), ("pdi_case", "a")),
    )
    rec_b = RunRecord(
        config=cfg_unmod_40,
        result=RunResult(
            state=_state(), diagnostics={}, timings=(), cache_hit_count=0, config_hash="b"
        ),
        run_dir=tmp_path,
        coord_tuple=(("scene.star.jmag", 5.0), ("pdi_case", "b")),
    )
    saved_row = {
        "name": "Tied b",
        "host_jmag": 5.0,
        "ang_sep_mas": 31.0,
        "radius_rearth": 1.3,
        "planet_signal_rate_dark": 10.0,
        "leakage_rate_dark": 1.0e7,
        "sky_rate_per_dark_port": 0.0,
        "dark_rate_per_dark_port": 0.0,
        "snr_det_4h": 5.0,
        "pdi_hwp_rotation_rate_hz": 0.0,
    }
    out_ab = _pdi_row(
        saved_row, RunCollection(config=cfg_mod_30, records=(rec_a, rec_b), output_dir=tmp_path)
    )
    out_ba = _pdi_row(
        saved_row, RunCollection(config=cfg_unmod_40, records=(rec_b, rec_a), output_dir=tmp_path)
    )
    assert out_ab is not None and out_ba is not None
    assert out_ab["pdi_imperfection_budget"]["cmrr_db"] == 40.0
    assert out_ba["pdi_imperfection_budget"]["cmrr_db"] == 40.0
    assert out_ab["snr_pdi_continuous_4h"] == pytest.approx(
        out_ba["snr_pdi_continuous_4h"], rel=1e-12
    )


def test_pdi_row_uses_matched_record_dark_port_count(tmp_path: Path) -> None:
    """In port-allocation sweeps, PDI background uses the matched record's
    n_dark_ports_per_arm rather than the first cell's."""

    from nullsim.outputs.paper import _pdi_row

    base_cfg = _config()
    cfg6 = base_cfg.model_copy(
        update={
            "scene": base_cfg.scene.model_copy(
                update={"star": base_cfg.scene.star.model_copy(update={"jmag": 4.0})}
            )
        }
    )
    cfg11 = base_cfg.model_copy(
        update={
            "scene": base_cfg.scene.model_copy(
                update={"star": base_cfg.scene.star.model_copy(update={"jmag": 6.0})}
            )
        }
    )
    s6 = replace(
        _state(),
        results=_state().results.add_component(
            "performance.pdi", {"n_dark_ports_per_arm": 6}
        ),
    )
    s11 = replace(
        _state(),
        results=_state().results.add_component(
            "performance.pdi", {"n_dark_ports_per_arm": 11}
        ),
    )
    r6 = RunRecord(
        config=cfg6,
        result=RunResult(
            state=s6, diagnostics={}, timings=(), cache_hit_count=0, config_hash="6"
        ),
        run_dir=tmp_path,
        coord_tuple=(("scene.star.jmag", 4.0),),
    )
    r11 = RunRecord(
        config=cfg11,
        result=RunResult(
            state=s11, diagnostics={}, timings=(), cache_hit_count=0, config_hash="11"
        ),
        run_dir=tmp_path,
        coord_tuple=(("scene.star.jmag", 6.0),),
    )
    col = RunCollection(config=cfg6, records=(r6, r11), output_dir=tmp_path)
    out = _pdi_row(
        {
            "name": "Port11 b",
            "host_jmag": 6.0,
            "ang_sep_mas": 31.0,
            "radius_rearth": 1.5,
            "planet_signal_rate_dark": 10.0,
            "leakage_rate_dark": 100.0,
            "sky_rate_per_dark_port": 1000.0,
            "dark_rate_per_dark_port": 10.0,
            "snr_det_4h": 5.0,
        },
        col,
    )
    assert out is not None
    assert out["pdi_n_dark_ports_per_arm"] == 11



_AMENDED_SNAPSHOT = (
    Path(__file__).resolve().parents[2]
    / "nullsim/data/exoplanet_catalogs/nasa_exoplanet_archive_paperv3_corrected.csv"
)
_RAD_PER_MAS = np.pi / 180.0 / 3600.0e3


def _host_diameter_mas(hostname: str) -> float:
    import pandas as pd

    from nullsim.catalogs.exoplanets import host_angular_diameter_mas, host_stars

    rows = pd.read_csv(_AMENDED_SNAPSHOT, comment="#").to_dict("records")
    return host_angular_diameter_mas(host_stars(rows)[hostname])[0]


def _disk_test_throughput(r_rad: np.ndarray) -> np.ndarray:
    """Dark throughput rising as r^4 off axis, like a third-order kernel null."""

    r_mas = np.asarray(r_rad) / _RAD_PER_MAS
    return 1.0e-5 + 0.3 * (1.0 - np.exp(-((r_mas / 6.0) ** 4)))


def _survey_record(tmp_path: Path, results: Results) -> tuple[RunRecord, RunCollection]:
    raw = _config().raw_config
    raw["catalog"] = {
        "exoplanets": {
            "snapshot_path": str(_AMENDED_SNAPSHOT),
            "retrieval_date": "2026-05-13",
            "classification_rule_version": "kilo_paperv3",
        }
    }
    config = resolve_config(raw)
    state = _state()
    record = RunRecord(
        config=config,
        result=RunResult(
            state=replace(
                state,
                scene=replace(state.scene, star_angular_diameter_mas=1.0),
                results=results,
            ),
            diagnostics={},
            timings=(),
            cache_hit_count=0,
            config_hash="cfg",
        ),
        run_dir=tmp_path,
        coord_tuple=(("scene.star.jmag", 4.0),),
    )
    return record, RunCollection(config=config, records=(record,), output_dir=tmp_path)


_PERFORMANCE_PAYLOAD = {
    "stellar_rate_hz_total": 1.0e8,
    "dark_detected_fraction": 1.0,
    "n_dark_ports": 11,
    "integration_time_s": 14400.0,
    "eps_systematic_used": 0.0,
    "servo_bw_hz": 1000.0,
    "with_fringe_tracking": True,
    "sky_rate_hz_per_port": 0.0,
    "dark_rate_hz_per_port": 0.0,
    "null_depth_residual_effective_fraction": 0.0,
}


def _sensitivity_with_disk_arrays() -> dict:
    from nullsim.physics.stellar_disk import stellar_disk_null_floor

    seps = np.geomspace(0.2, 400.0, 70)
    diameters = np.concatenate(([0.0], np.geomspace(0.1, 50.0, 24), [1.0]))
    diameters = np.unique(diameters)
    floors = np.array(
        [stellar_disk_null_floor(_disk_test_throughput, d * _RAD_PER_MAS) for d in diameters]
    )
    floor = float(floors[diameters == 1.0][0])
    return {
        "separations_mas": seps,
        "planet_throughputs": _disk_test_throughput(seps * _RAD_PER_MAS),
        "stellar_diameter_mas": 1.0,
        "disk_null_floor": floor,
        "disk_floor_diameters_mas": diameters,
        "disk_null_floor_vs_diameter": floors,
        "effective_null_before_residual_starlight": 2.0e-5 + floor,
        "effective_null_with_disk_by_separation": np.full(seps.shape, 2.0e-5 + floor),
        "realized_null_depth_kilo": 2.0e-5,
        "null_instability": 0.0,
    }


def test_survey_resolved_giant_host_loses_its_detection_ranking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """alf Tau (20.5 mas) ranks among the best gas giants only if its disk is
    priced at the scene star's 1 mas; at its own diameter it drops far down."""

    import nullsim.outputs.paper as paper

    results = Results().add_component(
        "performance.standard", dict(_PERFORMANCE_PAYLOAD)
    ).add_component("sensitivity.detection_curve", _sensitivity_with_disk_arrays())
    _, collection = _survey_record(tmp_path, results)

    def giant_rank(rows: list[dict]) -> int:
        giants = [r for r in rows if r["category"] == "Gas Giant"]
        return 1 + [r["name"] for r in giants].index("alf Tau b")

    per_host = paper._survey_rows(collection)
    tau = next(r for r in per_host if r["name"] == "alf Tau b")
    assert tau["star_disk_source"] == "archive_st_rad"
    assert tau["assumed_star_disk_mas"] == pytest.approx(20.5, abs=0.1)

    import nullsim.catalogs.exoplanets as catalog

    monkeypatch.setattr(catalog, "host_angular_diameter_mas", lambda host: None)
    assumed = paper._survey_rows(collection)
    assert next(r for r in assumed if r["name"] == "alf Tau b")["star_disk_source"] == (
        "scene_star: host radius unknown"
    )
    # 13th of 250 gas giants at 1 mas, far down at its own 20.5 mas.
    assert giant_rank(assumed) <= 15
    assert giant_rank(per_host) > 100
    assert "per host" in _latex_exoplanet_table({"Gas Giant": per_host[:3]})
    assert "Stellar disk" not in _latex_exoplanet_table({})


def test_survey_characterization_reads_host_disk_from_stage_arrays(tmp_path: Path) -> None:
    """tau Cet g's characterization leak, band and design disk columns, and
    feasibility come from the stages' disk-vs-diameter arrays at its own
    diameter, photon weighted per wavelength, with the realized floor kept."""

    import nullsim.outputs.paper as paper

    host = _host_diameter_mas("tau Cet")
    diameters = np.array([0.0, 0.5, 1.0, host, 5.0, 50.0])
    i_scene, i_host = 2, 3
    n_wl = 4
    rng = np.random.default_rng(3)
    spectro_vs_d = np.outer(diameters**2, [1.0, 2.0, 4.0, 8.0]) * 1.0e-6 + 1.0e-7
    rates = np.array([1.0, 3.0, 5.0, 1.0]) * 1.0e8
    weights = rates / rates.sum()
    anchor_seps = np.array([10.0, 30.0, 60.0, 100.0])
    anchor_vs_d = (
        np.einsum("a,d,l->adl", [1.0, 0.5, 0.25, 0.1], diameters**2, [1.0, 2.0, 4.0, 8.0])
        * 1.0e-6
        + rng.uniform(0.5, 1.5, (4, 1, n_wl)) * 1.0e-7
    )
    static = anchor_vs_d[:, i_scene, :] @ weights
    floor = np.full(4, 2.0e-6)
    curve = {
        "separations_mas": anchor_seps,
        "spectro_throughput_per_anchor": np.full(4, 0.4),
        "spectro_static_leak_fraction_per_anchor": static,
        "realized_spectro_floor_per_anchor": floor,
        "spectro_leak_fraction_per_anchor": static + floor,
        "optimization_success_per_anchor": np.ones(4, dtype=bool),
        "enforce_null_constraint": True,
        "null_floor": 1.0e-4,
        "full_band_constraint_margin_per_anchor": 1.0e-4 - static,
        "eps_systematic": 0.0,
        "detected_stellar_rate_hz": float(rates.sum()),
        "detected_stellar_rate_by_wavelength_hz": rates,
        "disk_leak_diameters_mas": diameters,
        "anchor_disk_leak_per_wl_vs_diameter": anchor_vs_d,
    }
    spectro_static = float(spectro_vs_d[i_scene] @ weights)
    spectro = {
        "spectro_throughput": 0.4,
        "realized_spectro_floor": 2.0e-6,
        "spectro_band_disk_leak": float(spectro_vs_d[i_scene].mean()),
        "spectro_disk_leak": float(spectro_vs_d[i_scene, [1, 2]].mean()),
        "spectro_band_static_leak_fraction": spectro_static,
        "spectro_band_leak_fraction": spectro_static + 2.0e-6,
        "eps_systematic": 0.0,
        "servo_bw_hz": 1000.0,
        "spectro_indices": np.array([1], dtype=np.intp),
        "D": 0.0,
        "disk_leak_diameters_mas": diameters,
        "spectro_disk_leak_per_wl_vs_diameter": spectro_vs_d,
        "spectro_disk_leak_wavelength_indices": np.array([1, 2]),
        "spectro_static_leak_wavelength_weights": weights,
    }
    results = (
        Results()
        .add_component("performance.standard", dict(_PERFORMANCE_PAYLOAD))
        .add_component("sensitivity.detection_curve", _sensitivity_with_disk_arrays())
        .add_component("characterization.spectro", spectro)
        .add_component("characterization.detection_curve", curve)
    )
    _, collection = _survey_record(tmp_path, results)
    row = next(r for r in paper._survey_rows(collection) if r["name"] == "tau Cet g")

    # Independent expectation: each anchor's static leak moves by its own
    # photon-weighted change; the realized floor stays; linear in separation.
    host_static = static + (anchor_vs_d[:, i_host, :] - anchor_vs_d[:, i_scene, :]) @ weights
    leak_at_sep = np.interp(row["ang_sep_mas"], anchor_seps, host_static + floor)
    scale = 10.0 ** (-0.4 * (row["host_jmag"] - 4.0))
    # A payload without candidate validity: the legacy verdict is labeled.
    assert row["char_star_disk_source"].startswith(
        "archive_st_rad; characterization curve legacy"
    )
    assert row["star_disk_source"] == "archive_st_rad"
    assert row["char_leakage_rate"] == pytest.approx(scale * rates.sum() * leak_at_sep, rel=1e-9)
    assert row["char_disk_leak"] == pytest.approx(spectro_vs_d[i_host].mean(), rel=1e-12)
    assert row["char_design_disk_leak"] == pytest.approx(
        spectro_vs_d[i_host, [1, 2]].mean(), rel=1e-12
    )
    # The curve priced the SNR, so the leak fraction is its anchors' at the planet.
    assert row["char_spectro_leak_fraction"] == pytest.approx(leak_at_sep, rel=1e-12)

    # A scalar retune without a static leak fraction cannot move its rate
    # leak with the disk: it is reported uncorrected and left unchanged.
    no_static = {k: v for k, v in spectro.items() if "static_leak_fraction" not in k}
    unchanged, status = paper._char_spectro_at_host(no_static, host, 1.0)
    assert not status.startswith("corrected")
    assert unchanged is no_static

    # Feasibility is judged at the host: an anchor whose host static leak
    # exceeds the null floor drops out although it passed for the scene star.
    tight = dict(curve, null_floor=float(host_static[0]) * 0.5,
                 full_band_constraint_margin_per_anchor=float(host_static[0]) * 0.5 - static)
    host_curve, status = paper._char_curve_at_host(tight, host, 1.0)
    assert status.startswith("corrected")
    scene_mask = paper._characterization_curve_feasible_mask(tight, (4,))
    host_mask = paper._characterization_curve_feasible_mask(host_curve, (4,))
    assert scene_mask[0] and not host_mask[0]


def test_interp_disk_vs_diameter_tracks_analytic_two_aperture_null() -> None:
    """On the stages' default diameter grid the interpolated disk leak of a
    two-aperture nuller (92 m, 1.25 um) matches the analytic uniform-disk
    leak between knots and in the unresolved limit, and a pure power law
    is reproduced exactly."""

    from scipy.special import j1

    from nullsim.outputs.paper import _interp_disk_vs_diameter

    def leak(theta_mas: np.ndarray) -> np.ndarray:
        x = np.pi * 92.0 * np.asarray(theta_mas) * _RAD_PER_MAS / 1.25e-6
        safe = np.where(x > 0.0, x, 1.0)
        return 0.5 * (1.0 - np.where(x > 0.0, 2.0 * j1(safe) / safe, 1.0))

    grid = np.unique(np.concatenate(([0.0, 1.0], np.geomspace(0.1, 50.0, 24))))
    values = leak(grid)
    assert _interp_disk_vs_diameter(grid, values, 1.0) == (values[grid == 1.0][0], False)
    # The old linear segment from 0 to 0.1 mas was 20x high at 0.0049 mas.
    for d in (0.0049, 0.05):
        assert _interp_disk_vs_diameter(grid, values, d)[0] == pytest.approx(leak(d), rel=1e-3)
    mids = np.sqrt(grid[1:-1] * grid[2:])
    for d in mids[mids < 3.0]:
        assert _interp_disk_vs_diameter(grid, values, d)[0] == pytest.approx(leak(d), rel=2e-2)
    quartic = 1.0e-7 * grid**4 + 3.0e-6
    for d in mids:
        assert _interp_disk_vs_diameter(grid, quartic, d)[0] == pytest.approx(
            1.0e-7 * d**4 + 3.0e-6, rel=1e-12
        )
    assert _interp_disk_vs_diameter(grid, values, 60.0) == (values[-1], True)


@pytest.mark.parametrize("optimizer_arrays", [False, True])
def test_host_feasibility_uses_candidate_validity_and_host_margin(
    optimizer_arrays: bool,
) -> None:
    """A retune that failed only the scene star's null margin passes for a
    smaller host that meets it, and a valid retune fails for a larger host
    that violates it, on the curve and the scalar paths: judged by the host
    full-band margin, or by the stage's own optimizer margin when the stage
    publishes its optimizer-grid disk leak against diameter."""

    import nullsim.outputs.paper as paper

    grid = np.array([0.0, 0.5, 1.0, 2.0])
    leak_vs_d = np.array([1.0e-7, 3.0e-7, 1.2e-6, 4.0e-6])
    weights = np.array([1.0])
    static = np.array([1.2e-6, 1.2e-6])
    curve = {
        "separations_mas": np.array([10.0, 30.0]),
        "spectro_static_leak_fraction_per_anchor": static,
        "realized_spectro_floor_per_anchor": np.zeros(2),
        "spectro_leak_fraction_per_anchor": static,
        "enforce_null_constraint": True,
        "null_floor": 1.0e-6,
        "full_band_constraint_margin_per_anchor": 1.0e-6 - static,
        # Scene star failed its null margin; the candidates are otherwise fine.
        "optimization_success_per_anchor": np.array([False, False]),
        "spectro_candidate_valid_per_anchor": np.array([True, False]),
        "detected_stellar_rate_by_wavelength_hz": weights,
        "disk_leak_diameters_mas": grid,
        "anchor_disk_leak_per_wl_vs_diameter": np.stack([leak_vs_d[:, None]] * 2),
    }
    if optimizer_arrays:
        curve |= {
            "anchor_optimizer_disk_leak_vs_diameter": curve["anchor_disk_leak_per_wl_vs_diameter"],
            "optimizer_null_weights": weights,
            "optimization_constraint_margin_per_anchor": 1.0e-6 - static,
            "null_feasibility_tolerance": 1.0e-8,
        }
    small, _ = paper._char_curve_at_host(curve, 0.5, 1.0)
    large, _ = paper._char_curve_at_host(curve, 2.0, 1.0)
    assert list(paper._characterization_curve_feasible_mask(curve, (2,))) == [False, False]
    assert list(paper._characterization_curve_feasible_mask(small, (2,))) == [True, False]
    assert list(paper._characterization_curve_feasible_mask(large, (2,))) == [False, False]

    spectro = {
        "spectro_band_static_leak_fraction": 0.9e-6,
        "spectro_band_leak_fraction": 0.9e-6,
        "realized_spectro_floor": 0.0,
        "full_band_constraint_margin": 0.1e-6,
        "optimization_constraint_margin": 0.1e-6,
        "optimization_success": True,
        "spectro_candidate_valid": True,
        "enforce_null_constraint": True,
        "null_floor": 1.0e-6,
        "disk_leak_diameters_mas": grid,
        "spectro_disk_leak_per_wl_vs_diameter": (leak_vs_d * 0.75)[:, None],
        "spectro_disk_leak_wavelength_indices": np.array([0]),
        "spectro_static_leak_wavelength_weights": weights,
    }
    if optimizer_arrays:
        spectro |= {
            "spectro_optimizer_disk_leak_vs_diameter": spectro["spectro_disk_leak_per_wl_vs_diameter"],
            "spectro_optimizer_null_weights": weights,
            "spectro_null_feasibility_tolerance": 1.0e-8,
        }
    assert paper._characterization_component_converged(spectro)
    large_spectro, _ = paper._char_spectro_at_host(spectro, 2.0, 1.0)
    assert not paper._characterization_component_converged(large_spectro)
    rescued = dict(spectro, optimization_success=False, optimization_constraint_margin=-0.5e-6)
    small_spectro, _ = paper._char_spectro_at_host(rescued, 0.5, 1.0)
    assert not paper._characterization_component_converged(rescued)
    assert paper._characterization_component_converged(small_spectro)


def _verdict_spectro(**overrides) -> dict:
    grid = np.array([0.0, 0.5, 1.0, 2.0])
    leak_vs_d = np.array([1.0e-7, 3.0e-7, 1.2e-6, 4.0e-6])[:, None]
    return {
        "spectro_band_static_leak_fraction": 1.2e-6,
        "spectro_band_leak_fraction": 1.2e-6,
        "realized_spectro_floor": 0.0,
        "full_band_constraint_margin": 1.0e-6 - 1.2e-6,
        "optimization_constraint_margin": 1.0e-6 - 1.2e-6,
        "optimization_success": False,
        "enforce_null_constraint": True,
        "null_floor": 1.0e-6,
        "disk_leak_diameters_mas": grid,
        "spectro_disk_leak_per_wl_vs_diameter": leak_vs_d,
        "spectro_disk_leak_wavelength_indices": np.array([0]),
        "spectro_static_leak_wavelength_weights": np.array([1.0]),
        "spectro_optimizer_disk_leak_vs_diameter": leak_vs_d,
        "spectro_optimizer_null_weights": np.array([1.0]),
        "spectro_null_feasibility_tolerance": 1.0e-8,
        **overrides,
    }


def test_host_null_verdict_follows_the_stage_rule() -> None:
    """The host verdict is the stage's: candidate valid and, only when the
    constraint is enforced, the host optimizer margin within tolerance; the
    margin moves only for a physical-disk constraint; an older payload keeps a
    scene failure rejected and judges a scene success on the host full-band
    margin."""

    import nullsim.outputs.paper as paper

    converged = paper._characterization_component_converged
    # Scene failed only its null test; the 0.5 mas host meets it.
    small, _ = paper._char_spectro_at_host(_verdict_spectro(spectro_candidate_valid=True), 0.5, 1.0)
    assert converged(small)
    # Not enforced: a violated host margin does not reject a valid candidate.
    free = _verdict_spectro(spectro_candidate_valid=True, enforce_null_constraint=False)
    large, _ = paper._char_spectro_at_host(free, 2.0, 1.0)
    assert large["optimization_success"] and large["optimization_constraint_margin"] < -1e-6
    # On-axis-only constraint: the margin does not move with the disk.
    onaxis, status = paper._char_spectro_at_host(
        _verdict_spectro(spectro_candidate_valid=True), 0.5, 1.0,
        constraint_is_physical_disk=False,
    )
    assert not converged(onaxis) and "not the physical disk" in status
    # The stage's published constraint response wins: flat in diameter for
    # on-axis rows, so the host margin equals the scene margin.
    flat, _ = paper._char_spectro_at_host(
        _verdict_spectro(
            spectro_candidate_valid=True,
            spectro_null_constraint_leak_vs_diameter=np.full((4, 1), 1.2e-6),
        ),
        0.5,
        1.0,
    )
    assert flat["optimization_constraint_margin"] == pytest.approx(-0.2e-6)
    assert not converged(flat)
    # Older payload: a scene failure stays rejected even for a smaller host...
    legacy_fail, status = paper._char_spectro_at_host(_verdict_spectro(), 0.5, 1.0)
    assert not converged(legacy_fail) and "validity unrecoverable" in status
    # ...and a scene success is judged on the host full-band margin.
    legacy_ok = _verdict_spectro(
        optimization_success=True,
        spectro_band_static_leak_fraction=0.9e-6,
        spectro_band_leak_fraction=0.9e-6,
        full_band_constraint_margin=0.1e-6,
        optimization_constraint_margin=0.1e-6,
    )
    assert converged(legacy_ok)
    assert not converged(paper._char_spectro_at_host(legacy_ok, 2.0, 1.0)[0])


def test_host_null_verdict_is_unavailable_off_diameter_for_a_disk_tracker_bound() -> None:
    """A hard tracker CRLB on the scene star's disk says nothing about a host
    of another diameter: the verdict holds on the scene diameter only."""

    import nullsim.outputs.paper as paper

    converged = paper._characterization_component_converged
    bound = _verdict_spectro(
        spectro_candidate_valid=True, tracker_validity_depends_on_diameter=True
    )
    passing = bound | {
        "spectro_band_static_leak_fraction": 0.9e-6,
        "spectro_band_leak_fraction": 0.9e-6,
        "full_band_constraint_margin": 0.1e-6,
        "optimization_constraint_margin": 0.1e-6,
    }
    assert converged(paper._char_spectro_at_host(passing, 1.0, 1.0)[0])
    smaller, status = paper._char_spectro_at_host(bound, 0.5, 1.0)
    assert not converged(smaller) and "tracker bound verdict unavailable" in status
    # Without the flag the same smaller host passes (first test above).
    assert converged(
        paper._char_spectro_at_host(_verdict_spectro(spectro_candidate_valid=True), 0.5, 1.0)[0]
    )
    # The gate does not depend on moving the disk leak: an endpoints-only
    # grid (disk_leak_vs_diameter_n = 0) or no disk arrays at all.
    scene_ok = passing | {"optimization_success": True}
    for payload in (
        scene_ok | {"disk_leak_diameters_mas": np.array([0.0, 1.0]),
                    "spectro_disk_leak_per_wl_vs_diameter": np.array([[1.0e-7], [1.2e-6]])},
        {k: v for k, v in scene_ok.items() if "vs_diameter" not in k},
    ):
        assert converged(paper._char_spectro_at_host(payload, 1.0, 1.0)[0])
        host, status = paper._char_spectro_at_host(payload, 0.5, 1.0)
        assert not converged(host) and "tracker bound verdict unavailable" in status
    # Per anchor, the same: every anchor of the curve loses its verdict.
    curve = {
        "tracker_validity_depends_on_diameter": True,
        "optimization_success_per_anchor": np.array([True, True, True]),
        "disk_leak_diameters_mas": np.array([0.0, 1.0]),
    }
    host, status = paper._char_curve_at_host(curve, 0.5, 1.0)
    assert not paper._characterization_curve_feasible_mask(host, (3,)).any()
    assert paper._characterization_curve_feasible_mask(
        paper._char_curve_at_host(curve, 1.0, 1.0)[0], (3,)
    ).all()


def test_design_static_leak_interpolates_each_optimizer_bin_first() -> None:
    """Two optimizer bins with point leaks 1e-6 and 9e-6: a 0.01 mas host's
    design static leak is their mean, not a pull toward the design bin's
    point-source entry."""

    import nullsim.outputs.paper as paper

    grid = np.array([0.0, 0.1, 1.0, 2.0])
    bins = np.array([1.0e-6, 9.0e-6]) + 1.0e-6 * grid[:, None] ** 2
    design = np.where(grid > 0.0, bins.mean(axis=1), bins[:, 0])
    spectro = _verdict_spectro(
        spectro_disk_leak_per_wl_vs_diameter=bins,
        spectro_disk_leak_wavelength_indices=np.array([0, 1]),
        spectro_static_leak_wavelength_weights=np.array([0.5, 0.5]),
        spectro_optimizer_disk_leak_vs_diameter=bins,
        spectro_optimizer_null_weights=np.array([0.5, 0.5]),
        spectro_design_static_leak_vs_diameter=design,
        spectro_design_static_leak_fraction=float(design[2]),
        disk_leak_diameters_mas=grid,
    )
    host, _ = paper._char_spectro_at_host(spectro, 0.01, 1.0)
    assert host["spectro_design_static_leak_fraction"] == pytest.approx(5.0e-6 + 1.0e-10, rel=1e-6)


def test_endpoint_only_disk_grid_is_not_interpolated() -> None:
    """A surface with only the point source and the scene star applies no
    correction between them and says so."""

    import nullsim.outputs.paper as paper

    spectro = _verdict_spectro(
        disk_leak_diameters_mas=np.array([0.0, 1.0]),
        spectro_disk_leak_per_wl_vs_diameter=np.array([[1.0e-7], [1.2e-6]]),
    )
    host, status = paper._char_spectro_at_host(spectro, 0.5, 1.0)
    assert host is spectro and status == paper._ENDPOINTS_ONLY


def test_unavailable_donor_noise_gives_no_characterization_snr() -> None:
    """A borrowed curve whose eps cannot be split keeps no finite SNR."""

    import nullsim.outputs.paper as paper

    grid = np.array([0.0, 0.5, 1.0, 2.0])
    curve = {
        "separations_mas": np.array([10.0, 30.0]),
        "spectro_throughput_per_anchor": np.full(2, 0.4),
        "spectro_static_leak_fraction_per_anchor": np.full(2, 1.0e-6),
        "realized_spectro_floor_per_anchor": np.full(2, 1.0e-6),
        "spectro_leak_fraction_per_anchor": np.full(2, 2.0e-6),
        "eps_systematic": 0.1,
        "servo_bw_hz": 1000.0,
        "detected_stellar_rate_hz": 1.0e8,
        "detected_stellar_rate_by_wavelength_hz": np.array([1.0e8]),
        "disk_leak_diameters_mas": grid,
        "anchor_disk_leak_per_wl_vs_diameter": np.stack([np.array([1e-7, 3e-7, 1e-6, 4e-6])[:, None]] * 2),
    }
    host, status = paper._char_curve_at_host(curve, 2.0, 1.0)
    assert "noise estimate unavailable" in status
    _, _, snr, _ = paper._characterization_rates_for_planet(
        record=None, char=None, char_curve=host, planet_contrast=1.0e-6,
        planet_separation_mas=20.0, fallback_planet_rate_hz=0.0, fallback_leakage_rate_hz=0.0,
    )
    assert np.isnan(snr)
    _, _, snr_scene, _ = paper._characterization_rates_for_planet(
        record=None, char=None, char_curve=curve, planet_contrast=1.0e-6,
        planet_separation_mas=20.0, fallback_planet_rate_hz=0.0, fallback_leakage_rate_hz=0.0,
    )
    assert np.isfinite(snr_scene)


def _cell(tmp_path: Path, config, jmag: float, disk_mas: float, results: Results) -> RunRecord:
    state = _state()
    return RunRecord(
        config=config,
        result=RunResult(
            state=replace(
                state,
                scene=replace(state.scene, star_angular_diameter_mas=disk_mas),
                results=results,
            ),
            diagnostics={},
            timings=(),
            cache_hit_count=0,
            config_hash="cfg",
        ),
        run_dir=tmp_path,
        coord_tuple=(("scene.star.jmag", jmag), ("scene.star.angular_diameter_mas", disk_mas)),
    )


def _graded_results(
    disk_mas: float,
    *,
    throughput: float = 1.0,
    null: float = 1.0,
    disk: float = 1.0,
    char_throughput: float | None = None,
    disk_arrays: bool = True,
    max_sep_mas: float = 400.0,
) -> Results:
    """Survey cell payloads: planet throughput, null, and disk response scaled.

    ``disk`` scales the chip's disk response, so each chip has its own;
    ``char_throughput`` adds a characterization curve with that anchor
    throughput and its own disk response; ``max_sep_mas`` truncates the
    sensitivity grid so planets beyond it are out of range.
    """

    sens = _sensitivity_with_disk_arrays()
    keep = np.asarray(sens["separations_mas"]) <= max_sep_mas
    floors = disk * np.asarray(sens["disk_null_floor_vs_diameter"])
    floor = disk * sens["disk_null_floor"]
    sens.update(
        stellar_diameter_mas=disk_mas,
        separations_mas=np.asarray(sens["separations_mas"])[keep],
        planet_throughputs=throughput * np.asarray(sens["planet_throughputs"])[keep],
        disk_null_floor=floor,
        disk_null_floor_vs_diameter=floors,
        effective_null_before_residual_starlight=null * 2.0e-5 + floor,
        effective_null_with_disk_by_separation=np.full(int(keep.sum()), null * 2.0e-5 + floor),
        realized_null_depth_kilo=null * 2.0e-5,
    )
    if not disk_arrays:
        for key in ("disk_floor_diameters_mas", "disk_null_floor_vs_diameter"):
            sens.pop(key)
    results = (
        Results()
        .add_component("performance.standard", dict(_PERFORMANCE_PAYLOAD))
        .add_component("sensitivity.detection_curve", sens)
    )
    if char_throughput is None:
        return results
    diameters = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 50.0])
    anchors = np.array([10.0, 30.0, 60.0, 100.0])
    rates = np.array([1.0, 2.0]) * 1.0e8
    leak_vs_d = disk * np.einsum("a,d,l->adl", np.ones(4), diameters**2, [1.0, 2.0]) * 1.0e-7
    static = np.interp(disk_mas, diameters, leak_vs_d[0] @ (rates / rates.sum())) * np.ones(4)
    curve = {
        "separations_mas": anchors,
        "spectro_throughput_per_anchor": np.full(4, char_throughput),
        "spectro_static_leak_fraction_per_anchor": static,
        "realized_spectro_floor_per_anchor": np.full(4, 2.0e-6),
        "spectro_leak_fraction_per_anchor": static + 2.0e-6,
        "optimization_success_per_anchor": np.ones(4, dtype=bool),
        "enforce_null_constraint": False,
        "eps_systematic": 0.0,
        "detected_stellar_rate_hz": float(rates.sum()),
        "detected_stellar_rate_by_wavelength_hz": rates,
        "disk_leak_diameters_mas": diameters,
        "anchor_disk_leak_per_wl_vs_diameter": leak_vs_d,
        "spectro_indices": np.array([1], dtype=np.intp),
    }
    return results.add_component("characterization.detection_curve", curve)


def _survey_by_name(
    tmp_path: Path, cells: list[tuple[float, float, Results]], config=None
) -> dict:
    import nullsim.outputs.paper as paper

    if config is None:
        _, collection = _survey_record(tmp_path, Results())
        config = collection.config
    records = tuple(_cell(tmp_path, config, j, d, res) for j, d, res in cells)
    two = RunCollection(config=config, records=records, output_dir=tmp_path)
    return {r["name"]: r for r in paper._survey_rows(two)}


@pytest.mark.parametrize("det_better, char_better", [(2.0, 4.0), (4.0, 2.0)])
def test_survey_modes_choose_their_bracketing_chips_independently(
    tmp_path: Path, det_better: float, char_better: float
) -> None:
    """tau Cet (2.14 mas) between chips tuned for 2 and 4 mas, each with its
    own disk response: detection and characterization each take the chip with
    the higher SNR, and each mode's price equals that chip priced alone (so
    the chosen chip's own response was used). GJ 581 (0.45 mas, below the
    grid) and alf Tau (20.5 mas, above it) keep the edge chip; only alf Tau is
    labeled beyond the grid."""

    def cell(d: float) -> tuple[float, float, Results]:
        return (4.0, d, _graded_results(
            d, throughput=2.0 if d == det_better else 1.0, disk=1.0 + d,
            char_throughput=0.6 if d == char_better else 0.3,
        ))

    rows = _survey_by_name(tmp_path, [cell(d) for d in (0.5, 2.0, 4.0)])
    tau = rows["tau Cet g"]
    det_alone = _survey_by_name(tmp_path, [cell(det_better)])["tau Cet g"]
    char_alone = _survey_by_name(tmp_path, [cell(char_better)])["tau Cet g"]
    assert tau["cell_disk_mas"] == det_better
    assert tau["char_chip_disk_mas"] == char_better
    assert tau["det_chip_choice"] == f"J 4: {det_better:g} mas chip of 4/2"
    assert tau["char_chip_choice"] == f"J 4: {char_better:g} mas chip of 4/2"
    for key in ("snr_det_4h", "leakage_rate_dark", "disk_null_floor"):
        assert tau[key] == det_alone[key]
    for key in ("char_snr_4h", "char_leakage_rate", "char_spectro_throughput"):
        assert tau[key] == char_alone[key]
    assert "beyond" not in tau["star_disk_source"] + tau["char_star_disk_source"]
    assert rows["GJ 581 b"]["det_chip_choice"] == "J 4: 0.5 mas chip of 0.5"
    assert rows["alf Tau b"]["cell_disk_mas"] == 4.0
    assert "beyond the retuned grid" in rows["alf Tau b"]["star_disk_source"]
    assert "just below and just above it" in _latex_exoplanet_table(
        {"Rocky": [tau], "Neptune-like": [rows["GJ 581 b"]]}
    )


def test_survey_chip_choice_respects_correction_and_validity(tmp_path: Path) -> None:
    """A chip whose disk response is missing (no correction to the host) loses
    to a corrected one despite twice the throughput; with no characterization
    stage, characterization follows detection's chip; a host whose separation
    neither chip covers names no chip."""

    rows = _survey_by_name(tmp_path, [
        (4.0, 2.0, _graded_results(2.0, throughput=2.0, disk_arrays=False)),
        (4.0, 4.0, _graded_results(4.0)),
    ])
    tau = rows["tau Cet g"]
    assert tau["det_chip_choice"] == "J 4: 4 mas chip of 4/2"
    assert tau["char_chip_disk_mas"] == tau["cell_disk_mas"] == 4.0

    # Neither corrected: equally eligible, so the higher SNR wins.
    uncorrected = _survey_by_name(tmp_path, [
        (4.0, 2.0, _graded_results(2.0, throughput=2.0, disk_arrays=False)),
        (4.0, 4.0, _graded_results(4.0, disk_arrays=False)),
    ])
    assert uncorrected["tau Cet g"]["det_chip_choice"] == "J 4: 2 mas chip of 4/2"

    narrow = _survey_by_name(tmp_path, [
        (4.0, d, _graded_results(d, max_sep_mas=10.0)) for d in (2.0, 4.0)
    ])
    tau = narrow["tau Cet g"]
    assert tau["ang_sep_mas"] > 10.0
    assert tau["snr_det_4h"] == 0.0
    assert tau["det_chip_choice"].startswith("none valid: ")


def test_survey_host_on_a_cell_reproduces_that_cell_alone(tmp_path: Path) -> None:
    """A host whose diameter is a cell's own diameter, at a J outside the grid,
    is priced on that one chip exactly as a survey of that cell alone."""

    tau_disk = _host_diameter_mas("tau Cet")
    on_cell = _graded_results(tau_disk, char_throughput=0.4)
    rows = _survey_by_name(tmp_path, [
        (4.0, 0.5, _graded_results(0.5, throughput=3.0, char_throughput=0.9)),
        (4.0, tau_disk, on_cell),
        (4.0, 4.0, _graded_results(4.0, throughput=3.0, char_throughput=0.9)),
    ])
    alone = _survey_by_name(tmp_path, [(4.0, tau_disk, on_cell)])["tau Cet g"]
    tau = rows["tau Cet g"]
    assert tau["host_jmag"] < 4.0
    assert tau["det_jmag_weight_hi"] == tau["char_jmag_weight_hi"] == 0.0
    assert tau["det_chip_choice"] == f"J 4: {tau_disk:g} mas chip of {tau_disk:g}"
    for key in ("snr_det_4h", "leakage_rate_dark", "char_snr_4h", "char_leakage_rate"):
        assert tau[key] == alone[key]


def test_survey_interpolates_log_snr_linearly_in_host_jmag(tmp_path: Path) -> None:
    """Between cells at J = 4 and 6, every column of a mode is built from both
    cells with w = (J - 4) / 2 on the upper: log-linear for positive values
    (SNR, leakage), linear for the signed disk floor; s4 and s6 price the host
    on each cell alone. Beyond J = 6 the edge cell stands."""

    j4 = (4.0, 1.0, _graded_results(1.0, char_throughput=0.4))
    j6 = (6.0, 1.0, _graded_results(1.0, null=4.0, disk=-0.5, char_throughput=0.4))
    both = _survey_by_name(tmp_path, [j4, j6])
    only4 = _survey_by_name(tmp_path, [j4])
    only6 = _survey_by_name(tmp_path, [j6])
    inside = [n for n, r in both.items() if 4.0 < r["host_jmag"] < 6.0
              and only4[n]["snr_det_4h"] > 0.0 and only6[n]["snr_det_4h"] > 0.0]
    assert inside
    for name in inside:
        row = both[name]
        w = (row["host_jmag"] - 4.0) / 2.0
        assert row["cell_jmag_lo"] == 4.0 and row["cell_jmag_hi"] == 6.0
        assert row["det_jmag_weight_hi"] == pytest.approx(w)
        for key in ("snr_det_4h", "leakage_rate_dark", "photon_rate_at_chip"):
            s4, s6 = only4[name][key], only6[name][key]
            assert row[key] == pytest.approx(math.exp((1 - w) * math.log(s4) + w * math.log(s6)))
        f4, f6 = only4[name]["disk_null_floor"], only6[name]["disk_null_floor"]
        assert f4 * f6 < 0.0
        assert row["disk_null_floor"] == pytest.approx((1 - w) * f4 + w * f6)
    assert "where both are valid" in _latex_exoplanet_table({"Rocky": [both[inside[0]]]})
    beyond = next(n for n, r in both.items() if r["host_jmag"] > 6.5 and r["snr_det_4h"] > 0.0)
    assert both[beyond]["snr_det_4h"] == only6[beyond]["snr_det_4h"]
    assert both[beyond]["det_jmag_weight_hi"] == 0.0


def test_survey_mode_built_only_from_its_valid_cells(tmp_path: Path) -> None:
    """When the upper J cell cannot price a planet (its grid ends at 10 mas),
    every detection column comes from the lower cell alone, the weight on the
    upper is 0, and the choice marks the upper level invalid."""

    j4 = (4.0, 1.0, _graded_results(1.0))
    j6 = (6.0, 1.0, _graded_results(1.0, null=16.0, max_sep_mas=10.0))
    both = _survey_by_name(tmp_path, [j4, j6])
    only4 = _survey_by_name(tmp_path, [j4])
    picked = [n for n, r in both.items() if 4.0 < r["host_jmag"] < 6.0
              and r["ang_sep_mas"] > 10.0 and only4[n]["snr_det_4h"] > 0.0]
    assert picked
    for name in picked:
        row = both[name]
        assert row["det_jmag_weight_hi"] == 0.0
        assert row["det_chip_choice"].endswith("(invalid)")
        # No characterization stage: characterization follows detection's
        # chips and its contributing level.
        assert row["char_jmag_weight_hi"] == 0.0
        assert row["char_cell_jmag"] == 4.0
        for key in ("snr_det_4h", "leakage_rate_dark", "effective_null", "disk_null_floor"):
            assert row[key] == only4[name][key]


def test_radius_free_hosts_are_priced_at_the_configured_star(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A diameter sweep's first cell carries its own scene star (0.5 mas). A
    host without a radius aims at the configured 1 mas star and both
    bracketing chips are corrected to that diameter."""

    import nullsim.catalogs.exoplanets as catalog
    from nullsim.config.sweeps import expand_sweeps
    from nullsim.outputs.paper import _scene_star_disk_config_mas

    _, collection = _survey_record(tmp_path, Results())
    raw = collection.config.raw_config
    raw["sweep"] = [
        {"param": "scene.star.angular_diameter_mas", "values": [0.5, 2.0], "mode": "grid"}
    ]
    first = expand_sweeps(resolve_config(raw))[0].config
    assert first.scene.star.angular_diameter_mas == 0.5
    assert _scene_star_disk_config_mas(RunCollection(first, (), tmp_path)) == 1.0
    monkeypatch.setattr(catalog, "host_angular_diameter_mas", lambda host: None)
    rows = _survey_by_name(
        tmp_path, [(4.0, d, _graded_results(d, disk=1.0 + d)) for d in (0.5, 2.0)], config=first
    )
    tau = rows["tau Cet g"]
    assert tau["star_disk_source"].startswith("scene_star: host radius unknown")
    assert tau["assumed_star_disk_mas"] == pytest.approx(1.0)
    assert tau["det_chip_choice"] in ("J 4: 2 mas chip of 2/0.5", "J 4: 0.5 mas chip of 2/0.5")


def test_blend_keeps_a_sole_contributor_exactly() -> None:
    """One contributing cell passes its value through untouched, so an SNR of
    exactly 5 stays at the detection threshold."""

    from nullsim.outputs.paper import _blend

    assert _blend([5.0], [1.0]) == 5.0
    assert _blend([4.0, 9.0], [0.5, 0.5]) == pytest.approx(6.0)
    assert _blend([-1.0, 3.0], [0.5, 0.5]) == pytest.approx(1.0)


def test_char_pdi_record_is_the_donor_when_metadata_came_from_it(tmp_path: Path) -> None:
    """Characterization PDI looks up the donor cell when the chip and spectro
    metadata came from it, and the requested cell otherwise."""

    from nullsim.outputs.paper import _record_for_pdi_row

    _, collection = _survey_record(tmp_path, Results())
    config = collection.config
    donor = _cell(tmp_path, config, 4.0, 2.0, _graded_results(2.0))
    cell = _cell(tmp_path, config, 6.0, 4.0, _graded_results(4.0))
    both = RunCollection(config=config, records=(donor, cell), output_dir=tmp_path)
    row = {
        "host_jmag": 5.8, "char_cell_jmag": 6.0, "char_chip_disk_mas": 4.0,
        "char_floor_scaled_from_jmag": 4.0, "char_cell_disk_mas": 2.0,
    }
    assert _record_for_pdi_row(both, row, "char") is cell
    assert _record_for_pdi_row(both, {**row, "char_metadata_from_donor": 1}, "char") is donor
