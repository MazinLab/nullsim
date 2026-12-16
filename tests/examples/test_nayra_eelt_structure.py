"""Cheap structural checks for the NAYRA E-ELT grating coupler configs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nullsim.config import expand_sweeps, load_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = PROJECT_ROOT / "examples"
CONFIG_PATH = EXAMPLES / "nayra_eelt.toml"

# Band config -> (six-chip band name, zero-point band, reflections, transmissions).
BAND_CONFIGS = {
    "nayra_eelt.toml": ("J", "J", 1, 1),
    "nayra_eelt_o2.toml": ("O2", "I", 2, 0),
    "nayra_eelt_h.toml": ("H", "H", 0, 2),
}


def _stages(path: Path) -> dict[str, dict[str, object]]:
    config = load_config(str(path))
    return {
        str(stage.id): stage.model_dump(mode="python")
        for stage in config.pipeline.stages
    }


def test_nayra_config_wires_grating_frontend_before_chip() -> None:
    config = load_config(str(CONFIG_PATH))
    stages = tuple(stage.model_dump(mode="python") for stage in config.pipeline.stages)
    types = [str(stage["type"]) for stage in stages]
    stage_ids = [str(stage["id"]) for stage in stages]

    assert "polarization.pm_fiber" not in types
    assert not any(t.startswith("transport.pm") or t == "transport.smf28" for t in types)
    chain = [
        "injection",
        "dichroics",
        "hwp",
        "pbs",
        "grating_coupler",
        "amplitude_pickoff",
        "quadrature_split",
        "chip_opt",
    ]
    assert [stage_ids.index(s) for s in chain] == sorted(stage_ids.index(s) for s in chain)
    by_id = {str(stage["id"]): stage for stage in stages}
    assert by_id["grating_coupler"]["type"] == "injection.grating_coupler"
    assert by_id["dichroics"]["type"] == "transport.dichroic_tree"
    assert by_id["injection"]["apply_fresnel_injection_loss"] is False
    assert by_id["chip"]["deployment_mode"] == "per_pol_arm"
    assert by_id["six_chip_architecture"]["frontend"] == "free_space_grating_coupler"
    assert by_id["sensitivity"]["fringe_observability_predictive_model"] == "causal_wiener"


@pytest.mark.parametrize("config_name", sorted(BAND_CONFIGS))
def test_nayra_band_configs_agree_with_their_grid(config_name: str) -> None:
    """Each band run prices its star, sky, and coupler for its own band."""

    band, zero_point, n_refl, n_trans = BAND_CONFIGS[config_name]
    config = load_config(str(EXAMPLES / config_name))
    stages = _stages(EXAMPLES / config_name)

    arch = stages["six_chip_architecture"]
    index = list(arch["bands"]).index(band)
    assert arch["primary_band"] == band
    assert config.grid.wavelength_center_um == pytest.approx(
        arch["wavelength_center_um"][index]
    )
    assert config.grid.wavelength_bandwidth_um == pytest.approx(
        arch["wavelength_bandwidth_um"][index]
    )
    assert stages["grating_coupler"]["peak_efficiency"] == pytest.approx(
        arch["grating_coupler_peak_efficiency"][index]
    )
    for stage_id in ("detector", "background", "characterization", "characterization_curve"):
        assert stages[stage_id]["band"] == zero_point
    assert (
        stages["dichroics"]["n_reflections"],
        stages["dichroics"]["n_transmissions"],
    ) == (n_refl, n_trans)
    # The chip and both characterization stages resolve to one design bin
    # (O2 takes the bin nearest its spectrograph window's center).
    grid = np.linspace(
        config.grid.wavelength_center_um - config.grid.wavelength_bandwidth_um / 2,
        config.grid.wavelength_center_um + config.grid.wavelength_bandwidth_um / 2,
        2 * config.grid.n_wavelength_bins + 1,
    )[1::2]
    design_bins = {
        int(np.argmin(np.abs(grid - stages[s]["wl_design_um"])))
        for s in ("chip_opt", "chip", "characterization", "characterization_curve")
    }
    assert len(design_bins) == 1


@pytest.mark.parametrize("config_name", sorted(BAND_CONFIGS))
def test_nayra_sky_is_the_skycalc_radiance_over_the_band(config_name: str) -> None:
    """sky_mag_arcsec2 is the packaged SkyCalc radiance averaged over the
    band (trapezoid integral over the span), in the band's Vega zero point."""

    from nullsim.physics.photometry import photon_rate_per_m2_per_bin
    from nullsim.physics.spectra import load_template_csv, packaged_spectrum_path

    config = load_config(str(EXAMPLES / config_name))
    background = _stages(EXAMPLES / config_name)["background"]
    center, width = config.grid.wavelength_center_um, config.grid.wavelength_bandwidth_um
    sky = load_template_csv(packaged_spectrum_path("armazones_radiance"))
    wl_um, radiance = sky.wavelength_um, sky.values
    window = (wl_um >= center - width / 2) & (wl_um <= center + width / 2)
    mean_radiance = np.trapezoid(radiance[window], wl_um[window]) / np.ptp(wl_um[window])
    zero_point = photon_rate_per_m2_per_bin(0.0, center, 1.0, band=background["band"])
    assert background["sky_mag_arcsec2"] == pytest.approx(
        -2.5 * np.log10(mean_radiance / zero_point), abs=0.005
    )


def test_nayra_fringe_tracking_uses_eelt_subaperture_crossing_scale() -> None:
    stages = _stages(CONFIG_PATH)

    ao_stage = stages["ao"]
    fringe_tracking = stages["fringe_tracking"]

    assert ao_stage["pupil_template"] == "eelt"
    assert ao_stage["n_subapertures_per_aperture"] == 18
    assert "effective_baseline_m" not in fringe_tracking
    assert fringe_tracking["use_full_piston_servo_residual"] is True
    assert fringe_tracking["control_model"] == "photon_kalman"
    assert fringe_tracking["inter_telescope_piston"] is False


# Pooled-band transmissions: the relative chain to the chip input per band
# (O2, J, H). The tracker stages count after the chip, so O2 also carries its
# chip's extra 0.5 dB; the amplitude servo taps before the chip.
PROJECTED = {"tracker": (0.387, 0.543, 0.575), "servo": (0.434, 0.543, 0.575)}
MEASURED = {"tracker": (0.265, 0.344, 0.391), "servo": (0.297, 0.344, 0.391)}
# Proxima b is observed at airmass 1.39, lowering atmosphere and Strehl.
PROXIMA = {"tracker": (0.342, 0.518, 0.560), "servo": (0.384, 0.518, 0.560)}
POOLED_CONFIGS = {
    "nayra_eelt.toml": PROJECTED,
    "nayra_eelt_o2.toml": PROJECTED,
    "nayra_eelt_h.toml": PROJECTED,
    "nayra_eelt_proxima.toml": PROXIMA,
    "nayra_eelt_o2_proxima.toml": PROXIMA,
    "nayra_eelt_h_proxima.toml": PROXIMA,
    "test/nayra_eelt_grating_today.toml": MEASURED,
    "test/nayra_eelt_o2_grating_today.toml": MEASURED,
    "test/nayra_eelt_h_grating_today.toml": MEASURED,
}


@pytest.mark.parametrize("config_name", sorted(POOLED_CONFIGS))
def test_nayra_pooled_bands_match_six_chip_manifest(config_name: str) -> None:
    stages = _stages(EXAMPLES / config_name)
    arch = stages["six_chip_architecture"]
    expected_bands = list(
        zip(arch["wavelength_center_um"], arch["wavelength_bandwidth_um"], strict=True)
    )
    expected = POOLED_CONFIGS[config_name]

    for stage_id, role in (
        ("fringe_tracking", "tracker"),
        ("fringe_observability", "tracker"),
        ("sensitivity", "servo"),
    ):
        specs = stages[stage_id]["simultaneous_science_band_specs"]
        assert [(s["center_um"], s["width_um"]) for s in specs] == expected_bands
        assert [s["zero_point_band"] for s in specs] == ["I", "J", "H"]
        assert tuple(s["transmission"] for s in specs) == expected[role]
        assert not stages[stage_id].get("simultaneous_science_bands")


def test_nayra_six_chip_manifest_matches_instrument_quadrature_split() -> None:
    """N=18 quadrature: [instrument] is the single port-topology source."""

    config = load_config(str(CONFIG_PATH))
    stages = _stages(CONFIG_PATH)

    instrument = config.instrument
    assert instrument is not None
    assert instrument.n_modes == 36
    assert instrument.n_input_modes == 18
    assert (instrument.n_bright_ports, instrument.n_dark_ports) == (18, 17)

    arch = stages["six_chip_architecture"]
    assert int(arch["n_modes"]) == 36
    assert (
        int(arch["n_bright_ports"]),
        int(arch["n_dark_ports"]),
        int(arch["n_spectro_ports"]),
    ) == (18, 17, 1)

    assert int(stages["quadrature_split"]["copies"]) == 2
    assert "calibration" not in stages

    # The J sweep is zipped with the AO loop rate for each magnitude and with
    # the F5V dwarf's distance and angular diameter at that magnitude.
    sweep_params = {axis.param for axis in config.sweep}
    assert sweep_params == {
        "scene.star.jmag",
        "scene.star.distance_pc",
        "scene.star.angular_diameter_mas",
        "pipeline.stages.ao.loop_frequency_hz",
    }
    cells = expand_sweeps(config)
    assert len(cells) == 5
    values = {axis.param: axis.values for axis in config.sweep}
    m_j, radius_rsun = 2.52, 1.473  # F5V, Pecaut & Mamajek (2013)
    for jmag, d_pc, theta_mas in zip(
        values["scene.star.jmag"],
        values["scene.star.distance_pc"],
        values["scene.star.angular_diameter_mas"],
        strict=True,
    ):
        assert d_pc == pytest.approx(10 ** ((jmag - m_j + 5) / 5), rel=2e-3)
        assert theta_mas == pytest.approx(
            2 * radius_rsun * 6.957e8 / (d_pc * 3.0857e16) * 2.0626e8, rel=2e-3
        )
    star = config.scene.star
    assert (star.jmag, star.distance_pc, star.angular_diameter_mas) == (5.0, 31.33, 0.437)


@pytest.mark.parametrize(
    "config_name",
    ["nayra_eelt_proxima.toml", "nayra_eelt_o2_proxima.toml", "nayra_eelt_h_proxima.toml"],
)
def test_nayra_proxima_configs_are_one_cell_with_catalog_magnitudes(
    config_name: str,
) -> None:
    config = load_config(str(EXAMPLES / config_name))
    stages = _stages(EXAMPLES / config_name)

    assert len(expand_sweeps(config)) == 1
    star = config.scene.star
    assert star.jmag == pytest.approx(star.magnitudes["J"])
    assert not star.derive_band_magnitudes
    assert stages["characterization"]["spectrograph"] == "awg"
    assert stages["characterization"]["spectro_setpoint_trim"] is True
    assert stages["characterization"]["spectro_n_trim_modes"] == 2
    assert stages["characterization_curve"]["spectro_setpoint_trim"] is True
    assert stages["characterization_curve"]["spectro_n_trim_modes"] == 2
    expected_bb_awg = config_name != "nayra_eelt_o2_proxima.toml"
    assert stages["characterization"].get("broadband_through_awg", False) is expected_bb_awg
    assert stages["hdc"]["type"] == "characterization.hdc_ccf"
    # The dark ports feed R ~ 30 MKIDs: no dark-port cross correlation, and
    # the unused characterization curve is skipped for this star.
    assert "hdc_detection" not in stages
    assert star.jmag in stages["characterization_curve"]["skip_jmags"]
