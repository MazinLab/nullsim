"""Tests for the free-space grating coupler injection stage."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nullsim.config.errors import NullsimConfigError
from nullsim.physics import grating_coupler as gc
from nullsim.pipeline import Field, RunContext, SimulationState, Throughput, build_instance
from nullsim.stages.background.nayra_sky import _field_applied_throughput_or_unity
from nullsim.stages.chip_optimization import _require_field

_WL_UM = (1.20, 1.23, 1.26, 1.29, 1.32)
_AMPLITUDES = np.array([0.9, 0.8, 0.85, 0.7])


def _context(tmp_path: Path, seed: int = 3) -> RunContext:
    return RunContext(
        rng=np.random.default_rng(seed),
        config_hash="grating-coupler",
        sweep_coord_tuple=(),
        instance_id="coupler",
        run_dir=tmp_path,
    )


def _state() -> SimulationState:
    """Four modes after a PBS: two arms, flat in wavelength, as injection.ideal seeds."""

    amplitudes = np.broadcast_to(
        _AMPLITUDES[:, np.newaxis, np.newaxis], (4, len(_WL_UM), 2)
    ).astype(np.complex128)
    state = SimulationState.empty({"wavelength_grid_um": _WL_UM})
    return replace(
        state,
        field=Field(amplitudes=amplitudes, wavelength_grid_um=_WL_UM),
        throughput=Throughput(
            wavelength_grid_um=_WL_UM, transmission_fraction=(0.6,) * len(_WL_UM)
        ),
    )


def _run(tmp_path: Path, seed: int = 3, **params: float) -> SimulationState:
    spec = {
        "id": "coupler",
        "type": "injection.grating_coupler",
        "peak_efficiency": 0.85,
        "one_db_bandwidth_um": 0.150,
        **params,
    }
    return build_instance(spec, _context(tmp_path, seed)).apply(_state())


def test_grating_coupler_applies_passband_once(tmp_path: Path) -> None:
    """The loss lives in the field; the top-level throughput is not debited again."""

    result = _run(tmp_path)

    length = gc.passband_length_from_bandwidth_um(0.150, 1.26)
    power = 0.85 * np.exp(-gc.mismatch(np.asarray(_WL_UM), 1.26, length) ** 2)
    expected = _AMPLITUDES[:, np.newaxis, np.newaxis] * np.sqrt(power)[np.newaxis, :, np.newaxis]
    np.testing.assert_allclose(result.field.amplitudes, np.broadcast_to(expected, (4, 5, 2)))
    assert result.throughput.transmission_fraction == pytest.approx((0.6,) * 5)

    payload = result.throughput.components["injection.grating_coupler"]
    assert payload["field_amplitude_applied"] is True
    np.testing.assert_allclose(payload["transmission_fraction"], power, rtol=1e-12)
    diffuse = 0.85 * gc.diffuse_acceptance_ratio(
        gc.mismatch(np.asarray(_WL_UM), 1.26, length)
    )
    np.testing.assert_allclose(payload["diffuse_transmission_fraction"], diffuse, rtol=1e-12)
    # Background stages charge the diffuse fraction, not the point-source passband.
    np.testing.assert_allclose(
        _field_applied_throughput_or_unity(result, len(_WL_UM)), diffuse, rtol=1e-12
    )
    band = result.field.components["injection.grating_coupler"]
    assert band["band_averaged_efficiency"] == pytest.approx(np.mean(power))
    assert band["one_db_bandwidth_um"] == pytest.approx(0.150)


def test_static_factor_is_the_applied_field_ratio_and_the_chip_sees_it(
    tmp_path: Path,
) -> None:
    result = _run(
        tmp_path,
        center_wavelength_scatter_rms_nm=8.0,
        static_tilt_rms_divergences=0.2,
        static_decenter_rms_mode_radii=0.2,
    )
    factor = result.field.components["injection.grating_coupler"]["static_field_factor"]
    np.testing.assert_allclose(result.field.amplitudes, _state().field.amplitudes * factor)
    # Couplers differ: chromatic amplitude and phase mismatch is nonzero.
    phases = np.angle(factor / factor[:, [2], :])
    assert np.ptp(phases[:, 0, 0]) > 1.0e-3

    rebuilt = _require_field(result, 4, wl_design_um=1.26, preserve_design_bin_phase=True)
    np.testing.assert_allclose(rebuilt, result.field.amplitudes, rtol=1e-12)


def test_static_draws_do_not_depend_on_other_error_rms(tmp_path: Path) -> None:
    a = _run(tmp_path, static_tilt_rms_divergences=0.1, center_wavelength_scatter_rms_nm=0.0)
    b = _run(tmp_path, static_tilt_rms_divergences=0.1, center_wavelength_scatter_rms_nm=5.0)
    key = "coupler_static_tilt_divergences"
    np.testing.assert_array_equal(
        a.field.components["injection.grating_coupler"][key],
        b.field.components["injection.grating_coupler"][key],
    )


def test_jitter_basis_and_hessian_reproduce_the_perturbed_coupler(tmp_path: Path) -> None:
    """exp(z.B + z.H.z / 2) times the static factor is the coupler at the drawn
    offsets, with every static error on, center scatter included."""

    sky, shear = 0.05, 0.02
    result = _run(
        tmp_path,
        center_wavelength_scatter_rms_nm=20.0,
        static_tilt_rms_divergences=0.2,
        static_decenter_rms_mode_radii=0.2,
        sky_tilt_jitter_rms_lambda_over_d=sky,
        pupil_shear_jitter_rms_d_sub=shear,
    )
    comp = result.field.components["injection.grating_coupler"]
    basis, hessian = comp["jitter_log_field_basis"], comp["jitter_log_field_hessian"]
    assert basis.shape == (2, 4, 5, 2) and hessian.shape == (2, 2, 4, 5, 2)
    assert comp["jitter_terms"] == ("sky_tilt_decenter", "pupil_shear_tilt")
    centers = comp["coupler_center_wavelength_um"]
    assert np.ptp(centers) > 0.01

    z = np.array([1.3, -0.7])  # one draw for mode 0, shared by both arms
    log_jitter = np.einsum("t,twp->wp", z, basis[:, 0]) + 0.5 * np.einsum(
        "t,tswp,s->wp", z, hessian[:, :, 0], z
    )
    length = comp["passband_length_um"]
    perturbed = gc.coupler_field_factor(
        np.asarray(_WL_UM)[:, np.newaxis],
        center_wavelength_um=centers[0],
        passband_length=length,
        peak_efficiency=0.85,
        tilt=comp["coupler_static_tilt_divergences"][0] + z[1] * gc.pupil_shear_to_tilt(shear),
        decenter=comp["coupler_static_decenter_mode_radii"][0]
        + z[0] * gc.sky_tilt_to_decenter(sky),
    )
    np.testing.assert_allclose(
        comp["static_field_factor"][0] * np.exp(log_jitter), perturbed, rtol=1e-12
    )


def test_physical_parameters_and_bandwidth_override_agree(tmp_path: Path) -> None:
    physical = _run(
        tmp_path,
        one_db_bandwidth_um=None,
        mode_field_radius_um=2.0,
        group_index=1.85,
        incidence_angle_deg=10.0,
    )
    width = physical.field.components["injection.grating_coupler"]["one_db_bandwidth_um"]
    override = _run(tmp_path, one_db_bandwidth_um=width)
    np.testing.assert_allclose(physical.field.amplitudes, override.field.amplitudes, rtol=1e-12)


def test_grating_coupler_requires_a_passband_source(tmp_path: Path) -> None:
    with pytest.raises(NullsimConfigError, match="one_db_bandwidth_um"):
        _run(tmp_path, one_db_bandwidth_um=None, mode_field_radius_um=2.0)


def test_sky_tilt_jitter_defaults_to_the_ao_tilt_residual(tmp_path: Path) -> None:
    from nullsim.pipeline import Wavefront

    def run_with(state: SimulationState, **params: float) -> dict:
        spec = {
            "id": "coupler",
            "type": "injection.grating_coupler",
            "peak_efficiency": 0.85,
            "one_db_bandwidth_um": 0.150,
            **params,
        }
        stage = build_instance(spec, _context(tmp_path))
        return stage.apply(state).field.components["injection.grating_coupler"]

    no_ao = run_with(_state())
    assert no_ao["sky_tilt_jitter_rms_lambda_over_d"] == 0.0
    ao_state = replace(
        _state(),
        wavefront=Wavefront(
            wavelength_grid_um=_WL_UM,
            components={"ao_residual": {"subaperture_tilt_rms_edge_opd_nm": (6.3,) * 5}},
        ),
    )
    derived = run_with(ao_state)
    assert derived["sky_tilt_jitter_rms_lambda_over_d"] == pytest.approx(6.3e-3 / 1.26)
    assert derived["jitter_decenter_rms_mode_radii"] == pytest.approx(
        float(gc.sky_tilt_to_decenter(6.3e-3 / 1.26))
    )
    explicit = run_with(ao_state, sky_tilt_jitter_rms_lambda_over_d=0.02)
    assert explicit["sky_tilt_jitter_rms_lambda_over_d"] == 0.02


def test_aligned_couplers_at_band_center_keep_the_quadratic_jitter_leak(
    tmp_path: Path,
) -> None:
    """One bin at the matched wavelength: B = 0, but the decenter amplitude
    term still unbalances a nuller. Mean dark fraction is E[(a1 - a2)^2 /
    (2 (a1^2 + a2^2))] with a = exp(-sigma_xi^2 z^2 / 2), about sigma_xi^4 / 4."""

    from nullsim.physics.realized_null import realized_null_depth_mc
    from nullsim.stages._static_field import field_jitter_basis

    state = SimulationState.empty({"wavelength_grid_um": (1.26,)})
    state = replace(
        state,
        field=Field(amplitudes=np.ones((2, 1, 1), dtype=np.complex128), wavelength_grid_um=(1.26,)),
        throughput=Throughput(wavelength_grid_um=(1.26,), transmission_fraction=(1.0,)),
    )
    spec = {
        "id": "coupler",
        "type": "injection.grating_coupler",
        "peak_efficiency": 0.85,
        "one_db_bandwidth_um": 0.150,
        "sky_tilt_jitter_rms_lambda_over_d": 0.05,
    }
    result = build_instance(spec, _context(tmp_path)).apply(state)
    jitter = field_jitter_basis(
        state=result, n_arms=1, n_wl=1, n_chip_modes=2, mode_group_indices=None
    )
    assert jitter is not None
    basis, hessian, _ = jitter
    assert not np.any(basis)
    nuller = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128)[:, :, None] / np.sqrt(2.0)
    mc = realized_null_depth_mc(
        u_stack=nuller,
        stellar_field=result.field.amplitudes[:, 0, 0],
        dark_indices=np.array([1]),
        ao_piston_opd_rms_per_sub_m=0.0,
        wavelengths_m=np.array([1.26e-6]),
        n_realizations_per_azimuth=200_000,
        seed=1,
        field_jitter_log_basis=basis[0],
        field_jitter_log_hessian=hessian[0],
    )
    sigma = float(gc.sky_tilt_to_decenter(0.05))
    x, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    a1, a2 = np.meshgrid(np.exp(-0.5 * sigma**2 * x**2), np.exp(-0.5 * sigma**2 * x**2))
    exact = float(np.sum(np.outer(w, w) * (a1 - a2) ** 2 / (2.0 * (a1**2 + a2**2))))
    assert exact == pytest.approx(6.03e-6, rel=2e-3)
    assert mc.mean_null_depth == pytest.approx(exact, rel=0.03)


def test_fabrication_seed_fixes_the_hardware_across_sweep_cells(tmp_path: Path) -> None:
    """Through the runner: sweep cells get different stage RNGs, so the static
    draws differ by cell unless fabrication_seed pins them."""

    import tomllib

    from nullsim.config import expand_sweeps, load_config
    from nullsim.config.hashes import canonical_toml_dumps
    from nullsim.pipeline import run

    smoke = Path(__file__).resolve().parents[3] / "examples" / "test" / "hdc_ccf_smoke.toml"
    base = tomllib.loads(smoke.read_text())

    def centers(**seed: int) -> list[np.ndarray]:
        cfg = {k: base[k] for k in ("run", "grid", "scene", "observation")}
        cfg["cache"] = {"enabled": False}
        cfg["output"] = {"dir": str(tmp_path / "{timestamp}"), "plots": [], "tables": []}
        keep = {"scene", "array", "pupil_modes", "injection_seed"}
        stages = [s for s in base["pipeline"]["stages"] if s["id"] in keep]
        stages.append(
            {
                "id": "grating",
                "type": "injection.grating_coupler",
                "peak_efficiency": 0.85,
                "one_db_bandwidth_um": 0.15,
                "center_wavelength_scatter_rms_nm": 5.0,
                **seed,
            }
        )
        cfg["pipeline"] = {"stages": stages}
        cfg["sweep"] = [{"param": "scene.star.jmag", "values": [3.0, 5.0]}]
        path = tmp_path / "fab.toml"
        path.write_text(canonical_toml_dumps(cfg))
        return [
            run(cell.config).state.field.components["injection.grating_coupler"][
                "coupler_center_wavelength_um"
            ]
            for cell in expand_sweeps(load_config(str(path)))
        ]

    unseeded = centers()
    assert not np.array_equal(unseeded[0], unseeded[1])
    seeded = centers(fabrication_seed=42)
    np.testing.assert_array_equal(seeded[0], seeded[1])
    np.testing.assert_array_equal(seeded[0], centers(fabrication_seed=42)[0])


def test_behind_an_iris_the_coupler_is_the_stopped_pupil_overlap(tmp_path: Path) -> None:
    """With an iris the factor, its jitter derivatives, and the diffuse share
    come from the joint stop and walk-off overlap, not the Gaussian product."""

    from nullsim.physics.ruilier_cassaing import pupil_mode_overlap

    x, sky, shear = 0.4525, 0.03, 0.01
    state = _state()
    state = replace(state, geometry=state.geometry.add_component("ao_iris", {"iris_fraction": x}))
    spec = {
        "id": "coupler",
        "type": "injection.grating_coupler",
        "peak_efficiency": 0.85,
        "one_db_bandwidth_um": 0.150,
        "center_wavelength_scatter_rms_nm": 20.0,
        "static_tilt_rms_divergences": 0.2,
        "static_decenter_rms_mode_radii": 0.2,
        "sky_tilt_jitter_rms_lambda_over_d": sky,
        "pupil_shear_jitter_rms_d_sub": shear,
    }
    result = build_instance(spec, _context(tmp_path)).apply(state)
    comp = result.field.components["injection.grating_coupler"]
    centers, length = comp["coupler_center_wavelength_um"], comp["passband_length_um"]
    k = float(gc.sky_tilt_to_decenter(1.0))
    wl = np.asarray(_WL_UM)[:, np.newaxis]
    c0 = complex(pupil_mode_overlap((0.0, 0.0), iris_fraction=x))

    def overlap(tilt, decenter):
        u = gc.mismatch(wl, centers[0], length, tilt)
        offset = np.stack(np.broadcast_arrays(decenter / k + 0.0 * u, 0.0 * u), axis=-1)
        return np.sqrt(0.85) * pupil_mode_overlap(offset, iris_fraction=x, grating_mismatch=u) / c0

    static = overlap(comp["coupler_static_tilt_divergences"][0], comp["coupler_static_decenter_mode_radii"][0])
    np.testing.assert_allclose(comp["static_field_factor"][0], static, rtol=1e-12)
    # The log expansion to second order reproduces a drawn offset.
    z = np.array([1.3, -0.7])
    basis, hessian = comp["jitter_log_field_basis"], comp["jitter_log_field_hessian"]
    log_jitter = np.einsum("t,twp->wp", z, basis[:, 0]) + 0.5 * np.einsum(
        "t,tswp,s->wp", z, hessian[:, :, 0], z
    )
    perturbed = overlap(
        comp["coupler_static_tilt_divergences"][0] + z[1] * gc.pupil_shear_to_tilt(shear),
        comp["coupler_static_decenter_mode_radii"][0] + z[0] * k * sky,
    )
    np.testing.assert_allclose(static * np.exp(log_jitter), perturbed, rtol=2e-4)
    # The stopped pupil's passband is not the open-pupil Gaussian.
    open_band = gc.coupler_field_factor(
        wl, center_wavelength_um=centers[0], passband_length=length, peak_efficiency=0.85,
        tilt=comp["coupler_static_tilt_divergences"][0],
        decenter=comp["coupler_static_decenter_mode_radii"][0],
    )
    assert np.max(np.abs(np.abs(static) / np.abs(open_band) - 1.0)) > 1e-3
    diffuse = result.throughput.components["injection.grating_coupler"]["diffuse_transmission_fraction"]
    u_all = gc.mismatch(
        np.asarray(_WL_UM)[np.newaxis, :, np.newaxis], centers[:, np.newaxis, :], length,
        comp["coupler_static_tilt_divergences"][:, np.newaxis, :],
    )
    np.testing.assert_allclose(
        diffuse, 0.85 * np.mean(gc.diffuse_acceptance_ratio(u_all, iris_fraction=x), axis=(0, 2)),
        rtol=1e-12,
    )
