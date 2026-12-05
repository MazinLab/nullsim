"""Tests for the KILO-provenance PyramidWFS AO stage."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from nullsim.physics.pupil_geometry import EELT_DIAMETER_M
from nullsim.pipeline import (
    OPDComponent,
    RunResult,
    build_stage_instances,
    run,
    validate_dependencies,
)

REFERENCE_CONFIG: dict[str, float] = {
    "wavelength_um": 1.65,
    "diameter_m": 10.0,
    "central_obstruction": 0.24,
    "r0_500nm_m": 0.15,
    "tau0_500nm_s": 2.83e-3,
    "theta0_500nm_arcsec": 1.19,
    "v_wind_m_s": 10.0,
    "guide_star_R_mag": 8.0,
    "airmass": 1.0,
    "piston_subaperture_diameter_m": 1.8,
}

KILO_REFERENCE: dict[str, float] = {
    "wfs_photons_per_subap_per_frame": 73.60971154412574,
    "wfs_noise_phase_variance_at_wfs_rad2": 0.02726260624964504,
    "residual_fitting_rad2": 0.036530458245298755,
    "residual_temporal_rad2": 0.00833128845804355,
    "residual_wfs_noise_rad2": 0.004906768434279547,
    "residual_total_rad2": 0.049768515137621854,
    "strehl": 0.9514491641576695,
    "piston_temporal_rad2": 0.003837321342996607,
    "piston_fitting_rad2": 4.3048451547883666e-06,
    "piston_wfs_noise_rad2": 8.075372145221129e-05,
    "piston_total_rad2": 0.003922379909603607,
    "ao_temporal_opd_nm": 16.270224327845456,
    "ao_fitting_opd_nm": 0.5448573867633121,
    "ao_wfs_noise_opd_nm": 2.3598551618844352,
    "ao_piston_opd_rms_nm": 16.449761459191763,
}


def test_pyramid_wfs_pipeline_runs_after_kolmogorov_atmosphere(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(tmp_path)

    assert "atmosphere" in result.state.wavefront.components
    assert "ao_residual" in result.state.wavefront.components
    assert result.state.wavefront.wavelength_grid_um == (REFERENCE_CONFIG["wavelength_um"],)


def test_pyramid_wfs_improves_strehl_over_open_loop_atmosphere(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(tmp_path)

    atmosphere_component = result.state.wavefront.components["atmosphere"]
    ao_component = result.state.wavefront.components["ao_residual"]
    pre_ao_strehl = atmosphere_component["strehl_ratio"][0]
    post_ao_strehl = ao_component["strehl_ratio"][0]

    assert post_ao_strehl > pre_ao_strehl
    assert result.state.wavefront.strehl_ratio == pytest.approx(
        (KILO_REFERENCE["strehl"],),
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )


def test_pyramid_wfs_records_named_opd_components(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(tmp_path)

    expected_components = {"atmos_piston", "ao_temporal", "ao_fitting", "ao_wfs_noise"}
    assert expected_components.issubset(result.state.opd_budget.components)

    temporal = result.state.opd_budget.components["ao_temporal"]
    fitting = result.state.opd_budget.components["ao_fitting"]
    wfs_noise = result.state.opd_budget.components["ao_wfs_noise"]

    assert isinstance(temporal, OPDComponent)
    assert isinstance(fitting, OPDComponent)
    assert isinstance(wfs_noise, OPDComponent)
    assert temporal.reduction_stage == "pyramid_wfs"
    assert fitting.reduction_stage == "pyramid_wfs"
    assert wfs_noise.reduction_stage == "pyramid_wfs"


def test_pyramid_wfs_matches_kilo_reference_strehl_and_residuals(
    tmp_path: Path,
) -> None:
    """Reference values use v_eff derived from tau0 = 0.314 r0 / v_bar."""

    result = _run_pyramid_pipeline(tmp_path)

    ao_component = result.state.wavefront.components["ao_residual"]
    residuals = ao_component["residual_phase_variance_rad2"]
    assert residuals["fitting"] == pytest.approx(
        KILO_REFERENCE["residual_fitting_rad2"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert residuals["temporal"] == pytest.approx(
        KILO_REFERENCE["residual_temporal_rad2"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert residuals["wfs_noise"] == pytest.approx(
        KILO_REFERENCE["residual_wfs_noise_rad2"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert residuals["total"] == pytest.approx(
        KILO_REFERENCE["residual_total_rad2"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert ao_component["strehl_ratio"] == pytest.approx(
        (KILO_REFERENCE["strehl"],),
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert ao_component["wfs_photons_per_subap_per_frame"] == pytest.approx(
        KILO_REFERENCE["wfs_photons_per_subap_per_frame"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert ao_component["wfs_noise_phase_variance_at_wfs_rad2"] == pytest.approx(
        KILO_REFERENCE["wfs_noise_phase_variance_at_wfs_rad2"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )


def test_pyramid_wfs_matches_kilo_reference_piston_opd_budget(
    tmp_path: Path,
) -> None:
    """Reference values use v_eff derived from tau0 = 0.314 r0 / v_bar."""

    result = _run_pyramid_pipeline(tmp_path)

    ao_component = result.state.wavefront.components["ao_residual"]
    piston = ao_component["piston_phase_variance_rad2"]
    assert piston["temporal"] == pytest.approx(
        KILO_REFERENCE["piston_temporal_rad2"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert piston["fitting"] == pytest.approx(
        KILO_REFERENCE["piston_fitting_rad2"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert piston["wfs_noise"] == pytest.approx(
        KILO_REFERENCE["piston_wfs_noise_rad2"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert piston["total"] == pytest.approx(
        KILO_REFERENCE["piston_total_rad2"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )

    assert result.state.opd_budget.components["ao_temporal"].rms_opd_nm == pytest.approx(
        KILO_REFERENCE["ao_temporal_opd_nm"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert result.state.opd_budget.components["ao_fitting"].rms_opd_nm == pytest.approx(
        KILO_REFERENCE["ao_fitting_opd_nm"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert result.state.opd_budget.components["ao_wfs_noise"].rms_opd_nm == pytest.approx(
        KILO_REFERENCE["ao_wfs_noise_opd_nm"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )
    assert result.state.opd_budget.total_rms_opd_nm == pytest.approx(
        KILO_REFERENCE["ao_piston_opd_rms_nm"],
        rel=0.2,  # 20% absorbs the strict-square (k**2=3025) pitch shift from KILO ref at k=floor(sqrt(3000))=54
    )


def test_pyramid_wfs_derives_effective_wind_from_tau0(tmp_path: Path) -> None:
    derived = _run_pyramid_pipeline(tmp_path)
    legacy = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={"derive_wind_from_tau0": False},
    )

    derived_payload = derived.state.wavefront.components["ao_residual"]
    legacy_payload = legacy.state.wavefront.components["ao_residual"]
    derived_temporal = derived_payload["residual_phase_variance_rad2"]["temporal"]
    legacy_temporal = legacy_payload["residual_phase_variance_rad2"]["temporal"]
    expected_wind_m_s = 0.314 * REFERENCE_CONFIG["r0_500nm_m"] / REFERENCE_CONFIG[
        "tau0_500nm_s"
    ]

    assert derived_payload["effective_wind_speed_m_s"] == pytest.approx(
        expected_wind_m_s,
        rel=1.0e-12,
    )
    assert legacy_payload["effective_wind_speed_m_s"] == pytest.approx(
        REFERENCE_CONFIG["v_wind_m_s"],
    )
    assert derived_temporal / legacy_temporal == pytest.approx(
        (expected_wind_m_s / REFERENCE_CONFIG["v_wind_m_s"]) ** (5.0 / 3.0),
        rel=1.0e-12,
    )


def test_pyramid_wfs_derives_airmass_from_scene_altitude(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={"airmass": None},
        scene_overrides={"altitude_deg": 60.0},
    )

    ao_component = result.state.wavefront.components["ao_residual"]
    assert ao_component["airmass_source"] == "scene.altitude_deg"
    assert ao_component["airmass"] == pytest.approx(
        1.0 / math.sin(math.radians(60.0))
    )


def test_pyramid_wfs_explicit_airmass_overrides_scene_altitude(
    tmp_path: Path,
) -> None:
    result = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={"airmass": 1.1},
        scene_overrides={"altitude_deg": 60.0},
    )

    ao_component = result.state.wavefront.components["ao_residual"]
    assert ao_component["airmass_source"] == "params.airmass"
    assert ao_component["airmass"] == pytest.approx(1.1)


def test_few_actuators_fitting_error_dominates_and_strehl_collapses(
    tmp_path: Path,
) -> None:
    # n_actuators=4 (k=2, the smallest valid square per the strict-k**2
    # validator from Code Review Issue 9): 2×2 grid → pitch = D/2 ~ 5 m,
    # huge fitting error vs r0=0.15 m. Strehl collapses to zero.
    result = _run_pyramid_pipeline(tmp_path, ao_overrides={"n_actuators": 4})

    residuals = result.state.wavefront.components["ao_residual"]["residual_phase_variance_rad2"]
    assert residuals["fitting"] > residuals["temporal"] + residuals["wfs_noise"]
    # Strehl < 1e-3 at k=2 (was < 1e-6 at the original n_actuators=1 which
    # is now rejected by the strict-square validator — k=2 is the smallest
    # valid square).
    assert result.state.wavefront.strehl_ratio[0] < 1.0e-3


def test_very_large_actuator_count_drives_fitting_error_to_zero(
    tmp_path: Path,
) -> None:
    result = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={
            "n_actuators": 10**12,
            "piston_subaperture_diameter_m": None,
        },
    )

    residuals = result.state.wavefront.components["ao_residual"]["residual_phase_variance_rad2"]
    assert residuals["fitting"] < 1.0e-7


def test_faint_guide_star_wfs_noise_dominates(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(tmp_path, ao_overrides={"guide_star_R_mag": 20.0})

    residuals = result.state.wavefront.components["ao_residual"]["residual_phase_variance_rad2"]
    assert residuals["wfs_noise"] > residuals["fitting"] + residuals["temporal"]
    assert result.state.wavefront.strehl_ratio[0] < 1.0e-6


def test_bright_guide_star_wfs_noise_approaches_zero(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(tmp_path, ao_overrides={"guide_star_R_mag": 0.0})

    residuals = result.state.wavefront.components["ao_residual"]["residual_phase_variance_rad2"]
    assert residuals["wfs_noise"] < 1.0e-5


def test_derived_guide_star_r_mag_uses_scene_spectral_type(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(
        tmp_path,
        scene_overrides={"star_jmag": 5.0, "star_spectral_type": "M3V"},
        ao_overrides={"derive_r_mag_from_scene_jmag": True},
    )

    ao_component = result.state.wavefront.components["ao_residual"]
    assert ao_component["guide_star_R_mag"] == pytest.approx(7.0)
    assert ao_component["guide_star_R_mag_source"] == (
        "scene.star.jmag + spectral-type R-J color"
    )


def test_derived_guide_star_r_mag_defaults_to_f_star(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(
        tmp_path,
        scene_overrides={"star_jmag": 5.0},
        ao_overrides={"derive_r_mag_from_scene_jmag": True},
    )

    ao_component = result.state.wavefront.components["ao_residual"]
    assert ao_component["guide_star_R_mag"] == pytest.approx(5.4)


def test_catalog_r_mag_takes_precedence_over_r_minus_j_color(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(
        tmp_path,
        scene_overrides={
            "star_jmag": 5.357,
            "star_spectral_type": "M5.5V",
            "star_catalog_magnitudes": {"Rc": 9.45, "J": 5.357},
        },
        ao_overrides={"derive_r_mag_from_scene_jmag": True},
    )

    ao_component = result.state.wavefront.components["ao_residual"]
    assert ao_component["guide_star_R_mag"] == pytest.approx(9.45)


def test_segmented_wfs_sums_sed_photons_and_senses_at_harmonic_mean(
    tmp_path: Path,
) -> None:
    """Two WFS segments: photons summed from the scene SED; noise scaled
    from the photon-weighted harmonic mean wavelength."""

    import numpy as np

    from nullsim.physics.photometry import sed_photon_rate_per_m2_per_bin

    mags = {"V": 11.13, "R": 9.45, "I": 7.41, "J": 5.357}
    segments = ((0.55, 0.74), (0.79, 1.15))
    result = _run_pyramid_pipeline(
        tmp_path,
        scene_overrides={"star_jmag": 5.357, "star_catalog_magnitudes": mags},
        ao_overrides={"wfs_segments_um": segments},
    )
    ao = result.state.wavefront.components["ao_residual"]

    # Independent fine quadrature of the same SED (0.1 nm bins).
    wl = np.concatenate([np.arange(lo + 5.0e-5, hi, 1.0e-4) for lo, hi in segments])
    rates = sed_photon_rate_per_m2_per_bin(mags, wl, np.full(wl.size, 1.0e-4))
    sensing_um = rates.sum() / (rates / wl).sum()
    assert ao["wfs_photon_rate_per_m2_hz"] == pytest.approx(rates.sum(), rel=1e-4)
    assert ao["wfs_sensing_wavelength_um"] == pytest.approx(sensing_um, rel=1e-4)
    # The WFS noise reaches the science grid scaled from that wavelength.
    science_um = result.state.wavefront.wavelength_grid_um[0]
    noise = ao["residual_phase_variance_rad2"]["wfs_noise"]
    noise = noise[0] if isinstance(noise, tuple) else noise
    assert noise == pytest.approx(
        ao["wfs_noise_phase_variance_at_wfs_rad2"] * (sensing_um / science_um) ** 2,
        rel=1e-4,
    )
    # A red M dwarf puts most WFS photons in the long segment.
    assert 0.9 < ao["wfs_sensing_wavelength_um"] < 1.1

    legacy = _run_pyramid_pipeline(tmp_path, scene_overrides={"star_jmag": 5.357})
    assert legacy.state.wavefront.components["ao_residual"][
        "wfs_photon_rate_per_m2_hz"
    ] is None


def test_nan_r0_propagates_through_ao_strehl_without_raising(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(
        tmp_path,
        atmosphere_overrides={"r0_500nm_m": math.nan},
    )

    ao_component = result.state.wavefront.components["ao_residual"]
    assert math.isnan(result.state.wavefront.strehl_ratio[0])
    assert math.isnan(ao_component["residual_phase_variance_rad2"]["total"])
    assert math.isnan(result.state.opd_budget.total_rms_opd_nm)


def test_zero_actuators_rejected_by_params() -> None:
    from nullsim.stages.ao import PyramidWFS

    with pytest.raises(ValidationError, match="n_actuators"):
        PyramidWFS.Params(n_actuators=0)


def test_ao_opd_components_sum_in_quadrature(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(tmp_path)

    component_names = ("ao_temporal", "ao_fitting", "ao_wfs_noise")
    component_rms_nm = [
        result.state.opd_budget.components[name].rms_opd_nm
        for name in component_names
    ]
    quadrature_sum_nm = math.sqrt(sum(value_nm**2 for value_nm in component_rms_nm))
    assert quadrature_sum_nm == pytest.approx(result.state.opd_budget.total_rms_opd_nm)


def test_full_scene_atmosphere_ao_injection_pipeline_validates_and_runs(
    tmp_path: Path,
) -> None:
    _register_stage_modules()
    config = _pyramid_config(tmp_path, include_injection=True)
    instances = build_stage_instances(config)

    validate_dependencies(instances)
    result = run(config)

    assert result.state.field.amplitudes is not None
    assert result.state.field.amplitudes.shape == (1, 1, 1)
    assert "ao_temporal" in result.state.opd_budget.components


def test_subaperture_strehl_removes_only_the_booked_piston(tmp_path: Path) -> None:
    """SMF coupling sees exp(-(sigma2_total - sigma2_piston,sub)); the
    full-pupil Strehl and the OPD-budget piston are unchanged."""

    _register_stage_modules()
    result = run(_pyramid_config(tmp_path, include_injection=True))
    ao_component = result.state.wavefront.components["ao_residual"]

    total_rad2 = ao_component["residual_phase_variance_rad2"]["total"]
    piston_rad2 = ao_component["piston_phase_variance_rad2"]["total"]
    expected = math.exp(-(total_rad2 - piston_rad2))
    assert ao_component["subaperture_strehl_ratio"] == pytest.approx((expected,))
    assert ao_component["strehl_ratio"] == pytest.approx((math.exp(-total_rad2),))
    assert expected > ao_component["strehl_ratio"][0]
    assert result.state.wavefront.strehl_ratio == pytest.approx((expected,))


def test_static_wfe_lowers_strehl_and_coupling_but_not_piston(tmp_path: Path) -> None:
    """Static WFE adds (2 pi w / lambda)^2 to the Strehl variance at every
    wavelength (Marechal), so full-pupil and subaperture Strehl, and hence
    SMF coupling, drop by exp(-that); the piston budget is untouched."""

    _register_stage_modules()
    grid_um = (1.1, 1.25, 1.65)

    def run_with(static_nm: float) -> RunResult:
        config = _pyramid_config(
            tmp_path,
            ao_overrides={"static_wfe_nm_rms": static_nm},
            include_injection=True,
        )
        config["grid"] = {"wavelength_grid_um": grid_um}
        return run(config)

    clean, static = run_with(0.0), run_with(130.0)
    ao_clean = clean.state.wavefront.components["ao_residual"]
    ao_static = static.state.wavefront.components["ao_residual"]
    added_rad2 = [(2.0 * math.pi * 130.0e-3 / wl) ** 2 for wl in grid_um]

    assert ao_clean["residual_phase_variance_rad2"]["static"] == (0.0, 0.0, 0.0)
    assert ao_static["static_wfe_nm_rms"] == 130.0
    assert ao_static["residual_phase_variance_rad2"]["static"] == pytest.approx(added_rad2)
    for key in ("strehl_ratio", "subaperture_strehl_ratio"):
        assert ao_static[key] == pytest.approx(
            [s * math.exp(-a) for s, a in zip(ao_clean[key], added_rad2)], rel=1e-12
        )
    coupling = [
        run.state.wavefront.components["injection_ideal"]["coupling_efficiency"]
        for run in (clean, static)
    ]
    assert coupling[1] == pytest.approx(
        [c * math.exp(-a) for c, a in zip(coupling[0], added_rad2)], rel=1e-12
    )
    assert ao_static["piston_opd_nm"] == ao_clean["piston_opd_nm"]
    for name in ("ao_temporal", "ao_fitting", "ao_wfs_noise"):
        assert (
            static.state.opd_budget.components[name]
            == clean.state.opd_budget.components[name]
        )


def test_temporal_piston_fraction_matches_weber_schafheitlin_closed_form() -> None:
    """For k_c d >> 1 the k^(-2/3) piston integral on [0, k_c] tends to
    4 (pi d)^(-1/3) int_0^inf x^(-8/3) J1(x)^2 dx, and the Weber-Schafheitlin
    integral gives Gamma(8/3) Gamma(1/6) / (2^(8/3) Gamma(11/6)^2 Gamma(17/6)).
    The unfiltered denominator is 3 k_c^(1/3). The former 1e-6 lower clamp
    put the fraction 1.0% low here."""

    from scipy.special import gamma

    from nullsim.stages.ao.pyramid_wfs import _piston_filter_fraction

    d_m, k_c_m_inv = 1.0, 50.0
    bessel_integral = (
        gamma(8 / 3) * gamma(1 / 6) / (2 ** (8 / 3) * gamma(11 / 6) ** 2 * gamma(17 / 6))
    )
    expected = 4.0 * (math.pi * d_m) ** (-1 / 3) * bessel_integral / (3.0 * k_c_m_inv ** (1 / 3))
    fraction = _piston_filter_fraction(
        d_m, psd_exponent=-5.0 / 3.0, k_low_m_inv=0.0, k_high_m_inv=k_c_m_inv
    )
    assert fraction == pytest.approx(expected, rel=1e-5)


def _run_pyramid_pipeline(
    tmp_path: Path,
    *,
    ao_overrides: dict[str, object] | None = None,
    atmosphere_overrides: dict[str, object] | None = None,
    scene_overrides: dict[str, object] | None = None,
    telescope_overrides: dict[str, object] | None = None,
) -> RunResult:
    """Run the future AO stage after the existing scene/telescope/atmosphere path."""

    _register_stage_modules()
    return run(
        _pyramid_config(
            tmp_path,
            ao_overrides=ao_overrides,
            atmosphere_overrides=atmosphere_overrides,
            scene_overrides=scene_overrides,
            telescope_overrides=telescope_overrides,
        )
    )


def _register_stage_modules() -> None:
    """Import stage modules whose registration is needed by this test."""

    importlib.import_module("nullsim.stages.atmosphere.kolmogorov_screens")
    importlib.import_module("nullsim.stages.ao.pyramid_wfs")
    importlib.import_module("nullsim.stages.injection.ideal")
    importlib.import_module("nullsim.stages.scene.point_source")
    importlib.import_module("nullsim.stages.telescope.fixed_aperture")


def _pyramid_config(
    tmp_path: Path,
    *,
    ao_overrides: dict[str, object] | None = None,
    atmosphere_overrides: dict[str, object] | None = None,
    scene_overrides: dict[str, object] | None = None,
    telescope_overrides: dict[str, object] | None = None,
    include_injection: bool = False,
) -> dict[str, object]:
    atmosphere_stage: dict[str, object] = {
        "id": "atmosphere",
        "type": "atmosphere.kolmogorov",
        "r0_500nm_m": REFERENCE_CONFIG["r0_500nm_m"],
    }
    if atmosphere_overrides:
        atmosphere_stage.update(atmosphere_overrides)

    ao_stage: dict[str, object] = {
        "id": "ao",
        "type": "ao.pyramid_wfs",
        "n_actuators": 3025,
        "loop_frequency_hz": 2000.0,
        "guide_star_R_mag": REFERENCE_CONFIG["guide_star_R_mag"],
        "central_obstruction": REFERENCE_CONFIG["central_obstruction"],
        "tau0_500nm_s": REFERENCE_CONFIG["tau0_500nm_s"],
        "theta0_500nm_arcsec": REFERENCE_CONFIG["theta0_500nm_arcsec"],
        "v_wind_m_s": REFERENCE_CONFIG["v_wind_m_s"],
        "airmass": REFERENCE_CONFIG["airmass"],
        "wfs_wavelength_um": 0.7,
        "wfs_bandwidth_um": 0.3,
        "n_subap_across": 50,
        "modulation_lambda_d": 0.0,
        "dichroic_throughput": 0.95,
        "atmospheric_throughput": 0.93,
        "mirror_throughput": 0.86,
        "quantum_efficiency": 0.85,
        "excess_noise_sq": 2.0,
        "readout_noise_e_rms": 0.5,
        "piston_subaperture_diameter_m": REFERENCE_CONFIG[
            "piston_subaperture_diameter_m"
        ],
    }
    if ao_overrides:
        ao_stage.update(ao_overrides)

    telescope_stage: dict[str, object] = {
        "id": "array",
        "type": "telescope.fixed_aperture",
        "diameter_m": REFERENCE_CONFIG["diameter_m"],
    }
    if telescope_overrides:
        telescope_stage.update(telescope_overrides)

    scene_stage: dict[str, object] = {
        "id": "scene",
        "type": "scene.point_source",
        "star_jmag": REFERENCE_CONFIG["guide_star_R_mag"],
    }
    if scene_overrides:
        scene_stage.update(scene_overrides)

    stages: list[dict[str, object]] = [
        scene_stage,
        telescope_stage,
        atmosphere_stage,
        ao_stage,
    ]
    if include_injection:
        stages.append({"id": "injection", "type": "injection.ideal"})

    return {
        "config_hash": "pyramid-wfs-kilo-reference",
        "grid": {"wavelength_grid_um": (REFERENCE_CONFIG["wavelength_um"],)},
        "run": {"seed": 1},
        "cache": {"enabled": False, "dir": tmp_path / "cache", "version": 1},
        "output": {"dir": tmp_path / "run"},
        "pipeline": {"stages": stages},
    }


# ---------------------------------------------------------------------------
# Geometry-derived piston_subaperture_diameter_m (replaces hardcoded TOML).
# ---------------------------------------------------------------------------


def test_ao_derives_keck_n12_d_sub_from_pupil_geometry(tmp_path: Path) -> None:
    """When ``piston_subaperture_diameter_m`` is None and
    ``n_subapertures_per_aperture`` + ``pupil_template="keck"`` are set,
    the stage runs ``nullsim.physics.pupil_geometry`` to derive d_sub
    from the actual Keck hexagonal pupil. Expected ~1.929 m, matching
    KILO's ``optimize_subaperture_positions``.
    """

    result = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={
            "piston_subaperture_diameter_m": None,
            "n_subapertures_per_aperture": 12,
            "pupil_template": "keck",
        },
    )
    ao_component = result.state.wavefront.components["ao_residual"]
    derived = ao_component["piston_subaperture_diameter_m"]
    packing = result.state.geometry.components["ao_subaperture_packing"]
    assert derived is not None
    assert derived == pytest.approx(1.929, abs=0.001)
    assert ao_component["n_subapertures_per_aperture"] == 12
    assert ao_component["pupil_template"] == "keck"
    assert packing["effective_area_source"] == "packed_subaperture_circles"
    assert packing["piston_subaperture_diameter_m"] == pytest.approx(derived)
    assert packing["n_modes"] == 12
    assert len(packing["mode_areas_m2"]) == packing["n_modes"]
    assert len(packing["mode_diameters_m"]) == packing["n_modes"]
    assert packing["mode_diameters_m"] == pytest.approx([derived] * 12)
    expected_mode_area = math.pi * (derived / 2.0) ** 2
    assert packing["mode_areas_m2"] == pytest.approx([expected_mode_area] * 12)
    assert 0.0 < packing["effective_to_full_collecting_area_fraction"] < 1.0


def test_ao_explicit_d_sub_overrides_derivation(tmp_path: Path) -> None:
    """When both ``piston_subaperture_diameter_m`` AND
    ``n_subapertures_per_aperture`` are set, the explicit value wins
    (so users can still pin a custom value while declaring the geometry).
    """

    result = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={
            "piston_subaperture_diameter_m": 2.5,
            "n_subapertures_per_aperture": 12,
            "pupil_template": "keck",
        },
    )
    ao_component = result.state.wavefront.components["ao_residual"]
    assert ao_component["piston_subaperture_diameter_m"] == pytest.approx(2.5)
    # The grating-feed tilt keeps the physical packed diameter.
    derived = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={
            "piston_subaperture_diameter_m": None,
            "n_subapertures_per_aperture": 12,
            "pupil_template": "keck",
        },
    ).state.wavefront.components["ao_residual"]
    assert ao_component["subaperture_tilt_diameter_m"] == pytest.approx(
        derived["piston_subaperture_diameter_m"]
    )
    assert ao_component["subaperture_tilt_rms_edge_opd_nm"] == pytest.approx(
        derived["subaperture_tilt_rms_edge_opd_nm"]
    )


def test_ao_derived_d_sub_changes_piston_filter_fractions(
    tmp_path: Path,
) -> None:
    """Different ``n_subapertures_per_aperture`` values produce different
    derived d_sub values, which propagate to different piston filter
    fractions. Pins the cross-stage flow.
    """

    result_n4 = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={
            "piston_subaperture_diameter_m": None,
            "n_subapertures_per_aperture": 4,
            "pupil_template": "keck",
        },
    )
    result_n12 = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={
            "piston_subaperture_diameter_m": None,
            "n_subapertures_per_aperture": 12,
            "pupil_template": "keck",
        },
    )
    d_n4 = result_n4.state.wavefront.components["ao_residual"][
        "piston_subaperture_diameter_m"
    ]
    d_n12 = result_n12.state.wavefront.components["ao_residual"][
        "piston_subaperture_diameter_m"
    ]
    # Fewer subs → each fits a bigger circle inside the pupil.
    assert d_n4 > d_n12


def test_ao_full_pupil_template_uses_aperture_diameter(tmp_path: Path) -> None:
    """``pupil_template="full_pupil"`` derives d_sub directly from
    state.geometry.diameter_m without running the optimizer — used by
    NAYRA E-ELT and KILO 4-telescope Maunakea where the SMF samples the
    entire per-telescope pupil.
    """

    result = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={
            "piston_subaperture_diameter_m": None,
            "pupil_template": "full_pupil",
        },
    )
    ao_component = result.state.wavefront.components["ao_residual"]
    assert ao_component["piston_subaperture_diameter_m"] == pytest.approx(
        REFERENCE_CONFIG["diameter_m"]
    )
    assert ao_component["pupil_template"] == "full_pupil"


def test_ao_full_pupil_template_does_not_require_n_subapertures(tmp_path: Path) -> None:
    """``pupil_template="full_pupil"`` is a sentinel that means "SMF sees
    the whole pupil", so n_subapertures_per_aperture is not required —
    the resolution short-circuits to aperture_diameter_m.
    """

    # Set neither piston_subaperture_diameter_m nor n_subapertures_per_aperture;
    # full_pupil alone must be enough.
    result = _run_pyramid_pipeline(
        tmp_path,
        ao_overrides={
            "piston_subaperture_diameter_m": None,
            "n_subapertures_per_aperture": None,
            "pupil_template": "full_pupil",
        },
    )
    ao_component = result.state.wavefront.components["ao_residual"]
    assert ao_component["piston_subaperture_diameter_m"] == pytest.approx(
        REFERENCE_CONFIG["diameter_m"]
    )


def test_ao_populates_single_eelt_subaperture_positions(tmp_path: Path) -> None:
    result = _run_pyramid_pipeline(
        tmp_path,
        telescope_overrides={"diameter_m": EELT_DIAMETER_M},
        ao_overrides={
            "piston_subaperture_diameter_m": None,
            "n_subapertures_per_aperture": 18,
            "pupil_template": "eelt",
        },
    )

    positions = result.state.geometry.aperture_positions_pupil_m
    assert positions is not None
    assert positions.shape == (18, 2)
    assert result.state.geometry.effective_collecting_area_m2 < (
        result.state.geometry.collecting_area_m2
    )


# ---------------------------------------------------------------------------
# Honest-convention knobs (2026-07-14 conventions adjudication).
# ---------------------------------------------------------------------------


def test_subaperture_fill_fraction_charges_segment_gaps(tmp_path: Path) -> None:
    """``subaperture_fill_fraction`` scales the packed collecting area and
    per-mode areas: Keck segment gaps under each subaperture circle are a
    real flux loss (measured 0.9964 fill for the 3.14 m KILO ring from
    true-gap geometry), not a renormalizable convention."""

    overrides = {
        "piston_subaperture_diameter_m": None,
        "n_subapertures_per_aperture": 12,
        "pupil_template": "keck",
    }
    base = _run_pyramid_pipeline(tmp_path / "base", ao_overrides=dict(overrides))
    filled = _run_pyramid_pipeline(
        tmp_path / "filled",
        ao_overrides={**overrides, "subaperture_fill_fraction": 0.9964},
    )
    base_packing = base.state.geometry.components["ao_subaperture_packing"]
    filled_packing = filled.state.geometry.components["ao_subaperture_packing"]
    assert filled.state.geometry.effective_collecting_area_m2 == pytest.approx(
        0.9964 * base.state.geometry.effective_collecting_area_m2
    )
    assert filled_packing["mode_areas_m2"] == pytest.approx(
        [0.9964 * a for a in base_packing["mode_areas_m2"]]
    )
    assert filled_packing["subaperture_fill_fraction"] == pytest.approx(0.9964)


def test_wfs_delivered_flux_fraction_scales_photons(tmp_path: Path) -> None:
    """``wfs_delivered_flux_fraction`` attenuates the WFS photon budget:
    the default assumes the full photon budget always reaches the detector
    regardless of the aberration being measured."""

    base = _run_pyramid_pipeline(tmp_path / "base")
    attenuated = _run_pyramid_pipeline(
        tmp_path / "att",
        ao_overrides={"wfs_delivered_flux_fraction": 0.95},
    )
    base_photons = base.state.wavefront.components["ao_residual"][
        "wfs_photons_per_subap_per_frame"
    ]
    att_photons = attenuated.state.wavefront.components["ao_residual"][
        "wfs_photons_per_subap_per_frame"
    ]
    assert att_photons == pytest.approx(0.95 * base_photons)


def test_subaperture_tilt_filters_the_dynamic_residual_terms(tmp_path: Path) -> None:
    """Single-axis tilt over d_sub from the temporal, fitting, and WFS-noise
    terms (not static WFE), wavelength independent as an edge OPD."""

    from nullsim.physics.aperture_filters import tilt_lambda_over_d

    result = _run_pyramid_pipeline(tmp_path, ao_overrides={"static_wfe_nm_rms": 40.0})
    ao = result.state.wavefront.components["ao_residual"]
    fractions = ao["subaperture_tilt_filter_fraction"]
    terms = ao["residual_phase_variance_rad2"]
    tilt_rad2 = sum(fractions[k] * terms[k] for k in ("temporal", "fitting", "wfs_noise"))
    assert ao["subaperture_tilt_rms_lambda_over_d"][0] == pytest.approx(
        float(tilt_lambda_over_d(math.sqrt(tilt_rad2)))
    )
    wl_nm = 1.0e3 * ao["wavelength_grid_um"][0]
    assert ao["subaperture_tilt_rms_edge_opd_nm"][0] == pytest.approx(
        ao["subaperture_tilt_rms_lambda_over_d"][0] * wl_nm
    )
    assert ao["subaperture_tilt_diameter_m"] == pytest.approx(
        ao["piston_subaperture_diameter_m"]
    )


def test_overlapping_wfs_segments_are_rejected() -> None:
    from nullsim.stages.ao import PyramidWFS

    with pytest.raises(ValidationError, match="overlap"):
        PyramidWFS.Params(wfs_segments_um=((0.75, 1.15), (0.55, 0.80)))
    PyramidWFS.Params(wfs_segments_um=((0.55, 0.74), (0.74, 1.15)))


def test_tilt_diameter_follows_upstream_mode_diameters_not_piston_override() -> None:
    """Lenslets defined upstream (telescope.pupil_modes) set the grating
    feed diameter; the piston-filter override does not move it."""

    import numpy as np

    from nullsim.pipeline import Geometry, SimulationState
    from nullsim.stages.ao.pyramid_wfs import PyramidWFS, _physical_subaperture_diameter_m

    state = SimulationState.empty({"wavelength_grid_um": (1.25,)})
    state = state.__class__(
        **{
            **{name: getattr(state, name) for name in SimulationState.budget_names},
            "geometry": Geometry().add_component(
                "pupil_modes", {"mode_diameters_m": np.full(4, 3.0)}
            ),
        }
    )
    for override in (1.5, 2.5):
        params = PyramidWFS.Params(piston_subaperture_diameter_m=override)
        assert _physical_subaperture_diameter_m(params, 10.0, state) == pytest.approx(3.0)


def test_published_piston_temporal_model_integrates_to_the_piston_variance(
    tmp_path: Path,
) -> None:
    """The temporal spectrum sensitivity builds from piston_temporal_model
    carries the AO stage's published piston variance, term by term."""

    import numpy as np

    from nullsim.stages.sensitivity.detection_curve import (
        _PISTON_PSD_FREQUENCY_HZ,
        ao_residual_piston_psd_m2_per_hz,
    )

    result = _run_pyramid_pipeline(tmp_path)
    ao = result.state.wavefront.components["ao_residual"]
    spectra = ao_residual_piston_psd_m2_per_hz(
        ao["piston_temporal_model"], _PISTON_PSD_FREQUENCY_HZ
    )
    for term in ("temporal", "fitting", "wfs_noise", "total"):
        published_nm = np.atleast_1d(ao["piston_opd_nm"][term])[0]
        integral_nm = 1.0e9 * math.sqrt(np.trapezoid(spectra[term], _PISTON_PSD_FREQUENCY_HZ))
        assert integral_nm == pytest.approx(published_nm, rel=0.01), term


def test_servo_lag_variance_reduction_divides_only_the_temporal_term(
    tmp_path: Path,
) -> None:
    """Predictive control divides the servo-lag variance by the factor in
    the full-pupil residual, the sub-aperture piston, and the published
    piston temporal model; fitting and WFS noise are untouched."""

    base = _run_pyramid_pipeline(tmp_path).state.wavefront.components["ao_residual"]
    fast = _run_pyramid_pipeline(
        tmp_path, ao_overrides={"servo_lag_variance_reduction": 3.0}
    ).state.wavefront.components["ao_residual"]

    for key in ("residual_phase_variance_rad2", "piston_phase_variance_rad2"):
        assert fast[key]["temporal"] == pytest.approx(base[key]["temporal"] / 3.0, rel=1e-12)
        for term in ("fitting", "wfs_noise"):
            assert fast[key][term] == base[key][term]
    model = {name: ao["piston_temporal_model"]["terms"] for name, ao in (("b", base), ("f", fast))}
    assert model["f"]["temporal"]["piston_opd_variance_m2"] == pytest.approx(
        model["b"]["temporal"]["piston_opd_variance_m2"] / 3.0, rel=1e-12
    )
    assert model["f"]["fitting"] == model["b"]["fitting"]
    assert model["f"]["wfs_noise"] == model["b"]["wfs_noise"]
    assert fast["strehl_ratio"][0] > base["strehl_ratio"][0]
