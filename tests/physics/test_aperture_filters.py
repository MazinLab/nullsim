"""Zernike tilt filter pinned against Noll (1976)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nullsim.physics.aperture_filters import (
    tilt_edge_opd_m,
    tilt_filter_fraction,
    tilt_lambda_over_d,
)

# Kolmogorov phase PSD in cycles per meter: 0.02290 r0^(-5/3) k^(-11/3).
_KOLMOGOROV = 0.022896


@pytest.mark.parametrize("d_over_r0", [5.0, 40.0])
def test_uncorrected_kolmogorov_tilt_is_noll_per_axis(d_over_r0: float) -> None:
    """With no AO, one tilt axis carries 0.448 (d/r0)^(5/3) rad^2 (Noll Delta_1 - Delta_3, halved)."""

    d, p = 2.0, -11.0 / 3.0
    r0 = d / d_over_r0
    k_low, k_high = 1.0e-12, 1.0e3  # the k^(-2/3) low end converges as k_low^(1/3)
    fraction = tilt_filter_fraction(d, psd_exponent=p, k_low_m_inv=k_low, k_high_m_inv=k_high)
    radial = (k_high ** (p + 2.0) - k_low ** (p + 2.0)) / (p + 2.0)
    variance = _KOLMOGOROV * r0 ** (-5.0 / 3.0) * 2.0 * math.pi * fraction * radial
    assert variance == pytest.approx(0.448 * d_over_r0 ** (5.0 / 3.0), rel=2.0e-3)


def test_tilt_conversions_match_a_projected_wavefront_tilt() -> None:
    """A 1 lambda/d tilt projected onto the Noll mode 2 rho cos(theta) gives
    the coefficient the conversions invert, and its edge OPD is lambda."""

    rho, theta = np.meshgrid(np.linspace(0.0, 1.0, 801), np.linspace(0.0, 2 * math.pi, 801))
    weight = rho  # area element on the unit disk
    phase = 2.0 * math.pi * 0.5 * rho * np.cos(theta)  # 2 pi alpha R / lambda, alpha d/lambda = 1
    mode = 2.0 * rho * np.cos(theta)
    a = np.sum(weight * phase * mode) / np.sum(weight * mode * mode)
    assert float(tilt_lambda_over_d(a)) == pytest.approx(1.0, rel=1e-4)
    assert float(tilt_edge_opd_m(a, 1.26e-6)) == pytest.approx(1.26e-6, rel=1e-4)


def test_tilt_fraction_handles_the_k_minus_two_psd() -> None:
    assert 0.0 < tilt_filter_fraction(
        2.0, psd_exponent=-2.0, k_low_m_inv=0.1, k_high_m_inv=10.0
    ) < 1.0
    with pytest.raises(ValueError, match="infinite"):
        tilt_filter_fraction(2.0, psd_exponent=-2.0, k_low_m_inv=0.0, k_high_m_inv=10.0)


@pytest.mark.parametrize(
    "psd_exponent, k_low, k_high, rel",
    [
        (-11.0 / 3.0, 2.5, 200.0, 0.02),  # fitting: lobe-averaged tail beyond 40 lobes
        (-5.0 / 3.0, 0.0, 2.5, 0.005),  # servo lag
        (0.0, 0.0, 2.5, 0.005),  # WFS noise as a spatial screen
    ],
)
def test_frozen_flow_piston_psd_integrates_to_the_piston_filter_fraction(
    psd_exponent: float, k_low: float, k_high: float, rel: float
) -> None:
    """Frozen flow only relabels k_x as f / V: the temporal spectrum must
    carry exactly the piston-filtered share of a unit-variance term that
    ao.pyramid_wfs computes from the radial integral."""

    from scipy import integrate

    from nullsim.physics.aperture_filters import frozen_flow_piston_psd
    from nullsim.stages.ao.pyramid_wfs import _piston_filter_fraction

    f = np.geomspace(1.0e-7, 1.0e5, 3000)
    psd = frozen_flow_piston_psd(
        f, diameter_m=7.13, wind_speed_m_s=9.0, psd_exponent=psd_exponent,
        k_low_m_inv=k_low, k_high_m_inv=k_high,
    )
    expected = _piston_filter_fraction(
        7.13, psd_exponent=psd_exponent, k_low_m_inv=k_low, k_high_m_inv=k_high
    )
    assert integrate.trapezoid(psd, f) == pytest.approx(expected, rel=rel)
