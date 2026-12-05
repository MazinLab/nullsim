from __future__ import annotations

import math

import numpy as np
import pytest

from nullsim.physics.chromatic_piston import (
    chromatic_piston_fractions,
    ciddor_refractivity,
    differential_piston_psd_m2_per_hz,
    dry_air_chromatic_fraction,
    mean_referenced_piston_psd_m2_per_hz,
    water_vapor_chromatic_fraction,
)
from nullsim.physics.fringe_tracking import von_karman_differential_piston_rms_m

# NIST Engineering Metrology Toolbox, "Refractive index of air" documentation,
# Table 1 (Ciddor equation, 450 ppm CO2): T (C), RH (%), p (kPa), vacuum
# wavelength (nm), n, and the IAPWS saturation vapor pressure (Pa) the page
# lists for that temperature.
NIST_CIDDOR = [
    (20, 0, 101.325, 633, 1.000271800, 0.0),
    (20, 0, 60, 633, 1.000160924, 0.0),
    (20, 0, 120, 633, 1.000321916, 0.0),
    (50, 0, 100, 633, 1.000243285, 0.0),
    (5, 0, 100, 633, 1.000282756, 0.0),
    (-40, 0, 100, 633, 1.000337580, 0.0),
    (50, 100, 120, 633, 1.000287924, 12351.0),
    (40, 75, 120, 633, 1.000299418, 7384.0),
    (20, 100, 100, 633, 1.000267394, 2339.0),
    (40, 100, 110, 1700, 1.000270247, 7384.0),
    (20, 0, 101.325, 1700, 1.000268479, 0.0),
    (40, 100, 110, 300, 1.000289000, 7384.0),
    (20, 0, 101.325, 300, 1.000286581, 0.0),
    (-40, 0, 120, 300, 1.000427233, 0.0),
]


@pytest.mark.parametrize(("t_c", "rh", "p_kpa", "wl_nm", "n", "p_sat"), NIST_CIDDOR)
def test_ciddor_refractivity_matches_nist_check_values(t_c, rh, p_kpa, wl_nm, n, p_sat) -> None:
    p = p_kpa * 1e3
    enhancement = 1.00062 + 3.14e-8 * p + 5.6e-7 * t_c**2  # Ciddor (1996) Eq. 4 note
    p_water = rh / 100.0 * enhancement * p_sat
    value = ciddor_refractivity(
        wl_nm * 1e-9, pressure_pa=p, temperature_k=t_c + 273.15, water_vapor_pressure_pa=p_water
    )
    assert value == pytest.approx(n - 1.0, abs=1.0e-9)


def test_dry_chromatic_fraction_holds_at_a_high_cold_site() -> None:
    # The dry dispersion is a fixed shape scaled by density, so the fraction
    # computed at standard conditions holds at Armazones (71 kPa, 280 K).
    site = ciddor_refractivity(
        np.array([0.7625e-6, 1.26e-6]), pressure_pa=71000.0, temperature_k=280.0
    )
    assert dry_air_chromatic_fraction(0.7625e-6, 1.26e-6) == pytest.approx(
        site[0] / site[1] - 1.0, rel=1e-12
    )
    assert dry_air_chromatic_fraction(0.7625e-6, 1.26e-6) == pytest.approx(0.00624, abs=1e-5)


def test_water_vapor_dispersion_differs_from_dry_air() -> None:
    # Humidity displacing dry air has its own spectral shape: at 0.7625 um
    # against J it moves the opposite way from dry air, by about twice as much.
    assert water_vapor_chromatic_fraction(0.7625e-6, 1.26e-6) == pytest.approx(-0.01358, abs=5e-5)


@pytest.mark.parametrize("baseline_m", [7.13, 30.0, math.inf])
def test_differential_piston_psd_integrates_to_the_conan_variance(baseline_m: float) -> None:
    kw = dict(r0_500nm_m=0.157, outer_scale_m=22.0, aperture_diameter_m=7.13)
    f = np.geomspace(1e-4, 200.0, 600)
    psd = differential_piston_psd_m2_per_hz(f, wind_speed_m_s=9.0, baseline_m=baseline_m, **kw)
    variance = np.trapezoid(psd, f) + f[0] * psd[0]
    rms = von_karman_differential_piston_rms_m(baseline_m=baseline_m, **kw)
    assert math.sqrt(variance) == pytest.approx(rms, rel=1e-3)


def test_mean_referenced_piston_of_two_apertures_is_a_quarter_of_the_pair() -> None:
    kw = dict(r0_500nm_m=0.157, outer_scale_m=22.0, wind_speed_m_s=9.0, aperture_diameter_m=7.13)
    f = np.geomspace(1e-3, 10.0, 50)
    pair = differential_piston_psd_m2_per_hz(f, baseline_m=10.0, **kw)
    referenced = mean_referenced_piston_psd_m2_per_hz(f, [[0.0, 0.0], [10.0, 0.0]], **kw)
    np.testing.assert_allclose(referenced, pair / 4.0, rtol=1e-12)


def test_feed_forward_leaves_its_calibration_error_and_the_dispersion_slope() -> None:
    # Proxima's J/H tracker weights; O2 design bin and the R = 120000 window edges.
    track, w = np.array([1.26e-6, 1.63e-6]), np.array([0.61, 0.39])
    design, edges = 0.765125e-6, np.array([0.7590e-6, 0.765125e-6, 0.7716e-6])
    dry = dry_air_chromatic_fraction(edges, track, w)
    np.testing.assert_allclose(dry, [0.006888, 0.006728, 0.006563], atol=2e-6)

    a, slope, b = chromatic_piston_fractions(
        edges, design, track, w, water_fraction=0.0, feed_forward=True, feed_forward_error=0.0
    )
    assert a == 0.0 and b == 0.0  # a perfect dry feed-forward on dry air
    # One scalar trim at the design bin leaves the slope: ~0.2 nm per 1.2 um.
    np.testing.assert_allclose(slope, dry - dry[1], rtol=1e-12)
    assert 1.2e3 * abs(slope[0]) == pytest.approx(0.19, abs=0.01)

    a, slope_w, b = chromatic_piston_fractions(
        edges, design, track, w, water_fraction=0.036, feed_forward=True, feed_forward_error=0.05
    )
    water = water_vapor_chromatic_fraction(design, track, w)
    assert b == pytest.approx(0.05 * dry[1], rel=1e-12)
    assert a == pytest.approx(math.hypot(0.036 * (water - dry[1]), b), rel=1e-9)
    a_off, slope_off, b_off = chromatic_piston_fractions(
        edges, design, track, w, water_fraction=0.036, feed_forward=False
    )
    assert b_off == 0.0 and a_off == pytest.approx(0.964 * dry[1] + 0.036 * water, rel=1e-9)
    np.testing.assert_array_equal(slope_off, slope_w)  # the trim is scalar either way
