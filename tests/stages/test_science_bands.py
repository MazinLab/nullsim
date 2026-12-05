"""Simultaneous-band photon budget helper."""

from __future__ import annotations

import numpy as np
import pytest

from nullsim.stages._science_bands import ScienceBandSpec, simultaneous_band_rate_scale

PROXIMA = {"V": 11.13, "R": 9.45, "I": 7.41, "J": 5.357, "H": 4.835}


def test_custom_band_matching_the_grid_prices_its_own_counts_at_unity() -> None:
    """The denominator takes the matching custom band's zero point, not the
    nearest letter's (review finding: a custom band priced with another zero
    point scaled its own counts by 0.30). At 0.70 um the nearest letter is
    R; the custom band says I."""

    grid = tuple(np.linspace(0.665, 0.735, 8))  # bins span exactly 0.66-0.74
    scale, _, current = simultaneous_band_rate_scale(
        magnitude=5.357,
        current_wavelength_grid_um=grid,
        science_bands=(),
        band_transmissions=(),
        stage_name="test",
        custom_bands=(ScienceBandSpec(center_um=0.70, width_um=0.08, zero_point_band="I"),),
        band_magnitudes=PROXIMA,
    )
    assert current == "I"
    assert scale == pytest.approx(1.0, rel=1e-3)


@pytest.mark.parametrize(
    "letters, custom",
    [
        (("J",), ((1.26, 0.12, "J"),)),
        ((), ((1.26, 0.12, "J"), (1.35, 0.10, "J"))),
        (("J", "J"), ()),
    ],
)
def test_overlapping_bands_are_rejected(
    letters: tuple[str, ...], custom: tuple[tuple[float, float, str], ...]
) -> None:
    with pytest.raises(ValueError, match="counted twice"):
        simultaneous_band_rate_scale(
            magnitude=5.0,
            current_wavelength_grid_um=(1.25,),
            science_bands=letters,
            band_transmissions=(),
            stage_name="test",
            custom_bands=tuple(
                ScienceBandSpec(center_um=c, width_um=w, zero_point_band=z)
                for c, w, z in custom
            ),
        )


def test_adjoining_custom_bands_are_not_overlap() -> None:
    """0.72-0.80 and 0.80-0.88 share an edge that rounds to 0.7999999999999999."""

    scale, labels, _ = simultaneous_band_rate_scale(
        magnitude=5.0,
        current_wavelength_grid_um=tuple(np.linspace(0.725, 0.795, 8)),  # spans 0.72-0.80
        science_bands=(),
        band_transmissions=(),
        stage_name="test",
        custom_bands=(
            ScienceBandSpec(center_um=0.76, width_um=0.08, zero_point_band="I"),
            ScienceBandSpec(center_um=0.84, width_um=0.08, zero_point_band="I"),
        ),
    )
    assert len(labels) == 2
    assert scale == pytest.approx(2.0, rel=0.1)  # the second band's photons


def test_band_edge_membership_survives_unit_round_trip() -> None:
    """0.76 um through meters is 0.7599999999999999; it is still in 0.76-0.78."""

    band = ScienceBandSpec(center_um=0.77, width_um=0.02, zero_point_band="I")
    assert band.contains(0.76e-6 * 1.0e6)
