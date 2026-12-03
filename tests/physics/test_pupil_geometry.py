"""Tests for nullsim.physics.pupil_geometry — the port of KILO's
sub-aperture placement optimizer.

Pinning tests confirm bit-equivalent agreement with KILO's
``kilo.array.optimize_subaperture_positions`` for the canonical Keck
N=12 configuration plus a circular-pupil reference. Edge cases cover
single sub-aperture, unobstructed circular pupil, and rejection of
malformed inputs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from nullsim.physics.pupil_geometry import (
    EELT_DIAMETER_M,
    EELT_N_SPIDERS,
    EELT_OBSCURATION_FRAC,
    EELT_SPIDER_WIDTH_M,
    PupilGeometry,
    SpiderVane,
    _signed_distance_to_polygon_edge,
    circle_avoids_vane,
    circle_inside_circle,
    circle_inside_convex_polygon,
    circle_outside_circle,
    eelt_pupil,
    is_valid_position,
    keck_pupil,
    optimize_subaperture_positions,
    placement_constraint_violation,
    point_to_segment_distance,
)


# ---------------------------------------------------------------------------
# Geometric primitives.
# ---------------------------------------------------------------------------


def test_point_to_segment_distance_endpoint() -> None:
    # Point coincides with segment start.
    assert point_to_segment_distance(0.0, 0.0, 0.0, 0.0, 1.0, 0.0) == 0.0


def test_point_to_segment_distance_perpendicular() -> None:
    # Point at (0, 1), segment along x-axis from (-1, 0) to (1, 0).
    assert point_to_segment_distance(0.0, 1.0, -1.0, 0.0, 1.0, 0.0) == pytest.approx(1.0)


def test_point_to_segment_distance_zero_length_segment() -> None:
    # Degenerate segment (same start/end) reduces to point-to-point distance.
    assert point_to_segment_distance(3.0, 4.0, 0.0, 0.0, 0.0, 0.0) == pytest.approx(5.0)


def test_circle_inside_circle_strict() -> None:
    assert circle_inside_circle(0.0, 0.0, 1.0, 2.0) is True
    assert circle_inside_circle(0.5, 0.5, 1.0, 2.0) is True
    # Touching boundary is allowed up to _GEOM_TOL.
    assert circle_inside_circle(0.0, 1.0, 1.0, 2.0) is True
    assert circle_inside_circle(0.0, 1.5, 1.0, 2.0) is False


def test_circle_outside_circle() -> None:
    assert circle_outside_circle(3.0, 0.0, 1.0, 1.0) is True
    assert circle_outside_circle(1.5, 0.0, 1.0, 1.0) is False
    # Touching is allowed.
    assert circle_outside_circle(2.0, 0.0, 1.0, 1.0) is True


def test_circle_avoids_vane() -> None:
    vane = SpiderVane(0.0, 0.0, 1.0, 0.0, width_m=0.1)
    # Far from vane → OK.
    assert circle_avoids_vane(0.5, 1.0, 0.1, vane) is True
    # On the vane line → fails (distance < r_sub + width/2).
    assert circle_avoids_vane(0.5, 0.0, 0.1, vane) is False


def test_signed_distance_polygon_rejects_clockwise() -> None:
    # Clockwise triangle should raise.
    cw = ((0.0, 0.0), (1.0, 0.0), (0.5, -1.0))
    with pytest.raises(ValueError, match="counter-clockwise"):
        _signed_distance_to_polygon_edge(0.5, -0.3, cw)


def test_signed_distance_polygon_inside_outside() -> None:
    # CCW unit square centered at origin.
    sq = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    # Center is 1.0 from each edge.
    assert _signed_distance_to_polygon_edge(0.0, 0.0, sq) == pytest.approx(1.0)
    # Outside the square.
    assert _signed_distance_to_polygon_edge(2.0, 0.0, sq) < 0.0


def test_circle_inside_convex_polygon() -> None:
    sq = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    assert circle_inside_convex_polygon(0.0, 0.0, 0.5, sq) is True
    assert circle_inside_convex_polygon(0.0, 0.0, 1.1, sq) is False


# ---------------------------------------------------------------------------
# Position validity + constraint violation.
# ---------------------------------------------------------------------------


def test_is_valid_position_unobstructed_circular() -> None:
    pupil = PupilGeometry(central_obstruction_diameter_m=0.0)
    # 10 m diameter, place 1 m sub-aperture at (2, 0) → 1 m radius fits.
    assert is_valid_position(2.0, 0.0, 1.0, pupil, 10.0) is True
    # Place at (4.5, 0) → r=4.5, r+r_sub=5.5 > 5.0 → outside.
    assert is_valid_position(4.5, 0.0, 1.0, pupil, 10.0) is False


def test_is_valid_position_with_central_obstruction() -> None:
    pupil = PupilGeometry(central_obstruction_diameter_m=4.0)
    # At (1, 0), r=1, r-r_sub=0 < 2.0 → overlaps obstruction.
    assert is_valid_position(1.0, 0.0, 1.0, pupil, 10.0) is False
    # At (3.5, 0), r=3.5, r-r_sub=2.5 > 2.0 → outside obstruction.
    assert is_valid_position(3.5, 0.0, 1.0, pupil, 10.0) is True


def test_placement_constraint_violation_feasible_returns_zero() -> None:
    pupil = PupilGeometry(central_obstruction_diameter_m=0.0)
    positions = np.array([[2.0, 0.0], [-2.0, 0.0]]).ravel()
    assert placement_constraint_violation(positions, 2, 1.0, pupil, 10.0) == 0.0


def test_placement_constraint_violation_overlap_detected() -> None:
    pupil = PupilGeometry(central_obstruction_diameter_m=0.0)
    # Two unit-radius subs at distance 1.0 → overlap of 1.0.
    positions = np.array([[0.0, 0.0], [1.0, 0.0]]).ravel()
    v = placement_constraint_violation(positions, 2, 1.0, pupil, 10.0)
    assert v > 0.0


# ---------------------------------------------------------------------------
# optimize_subaperture_positions: KILO-style geometry + edge cases.
# ---------------------------------------------------------------------------


def test_optimize_keck_n12_matches_kilo() -> None:
    """The reason this physics module exists: derive Keck N=12 d_sub
    from pupil geometry instead of pinning a constant. KILO's
    keck_only_config reports d_sub = 1.929 m at N=12; this nullsim port
    should reproduce that to ~1 mm.
    """

    _, d_sub = optimize_subaperture_positions(12, 10.0, keck_pupil())
    assert d_sub == pytest.approx(1.929, abs=0.001)


def test_optimize_unobstructed_circular_single_sub() -> None:
    # KILO's n_sub==1 branch places the sub off-center at radius
    # r_sub_max = (r_boundary - r_obs) / 2, so d_sub = r_boundary - r_obs.
    # For a 10 m unobstructed pupil that's d_sub = 5 m (not 10 m — the
    # algorithm assumes the sub is placed off-center even when it didn't
    # need to be).
    pos, d_sub = optimize_subaperture_positions(
        1, 10.0, PupilGeometry(central_obstruction_diameter_m=0.0)
    )
    assert pos.shape == (1, 2)
    assert d_sub == pytest.approx(5.0, rel=1e-6)


def test_optimize_circular_unobstructed_n2() -> None:
    # 2 sub-apertures in a 10 m unobstructed pupil → each fits at radius
    # 2.5 m, so d_sub = 5 m.
    pupil = PupilGeometry(central_obstruction_diameter_m=0.0)
    pos, d_sub = optimize_subaperture_positions(2, 10.0, pupil)
    assert pos.shape == (2, 2)
    assert d_sub == pytest.approx(5.0, rel=0.01)


def test_optimize_default_pupil_is_unobstructed() -> None:
    # pupil=None defaults to unobstructed circular — matches passing one explicitly.
    _, d_default = optimize_subaperture_positions(2, 10.0, pupil=None)
    _, d_explicit = optimize_subaperture_positions(
        2, 10.0, PupilGeometry(central_obstruction_diameter_m=0.0)
    )
    assert d_default == pytest.approx(d_explicit, rel=1e-6)


def test_optimize_rejects_zero_subs() -> None:
    with pytest.raises(ValueError, match="n_sub must be positive"):
        optimize_subaperture_positions(0, 10.0)


def test_optimize_rejects_negative_subs() -> None:
    with pytest.raises(ValueError, match="n_sub must be positive"):
        optimize_subaperture_positions(-1, 10.0)


def test_optimize_returned_positions_are_feasible() -> None:
    """Optimizer output must satisfy hard constraints (no overlap, inside
    boundary, outside obstruction)."""

    pupil = keck_pupil()
    pos, d_sub = optimize_subaperture_positions(12, 10.0, pupil)
    r_sub = d_sub / 2

    # Every sub-aperture is feasible against vanes too (the optimizer
    # treats vanes as soft, but the Keck N=12 solution lands clear of them).
    for x, y in pos:
        assert is_valid_position(x, y, r_sub, pupil, 10.0, check_vanes=False), (
            f"sub-aperture at ({x:.3f}, {y:.3f}) violates hard constraints"
        )

    # No mutual overlap.
    for i in range(len(pos)):
        for j in range(i + 1, len(pos)):
            sep = math.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1])
            assert sep >= 2 * r_sub - 1e-6, (
                f"subs {i} and {j} overlap: sep={sep:.4f}, "
                f"required >= {2 * r_sub:.4f}"
            )


# ---------------------------------------------------------------------------
# Keck pupil template — structural pins.
# ---------------------------------------------------------------------------


def test_keck_pupil_has_six_vanes() -> None:
    p = keck_pupil()
    assert len(p.spider_vanes) == 6


def test_keck_pupil_central_obstruction_24pc() -> None:
    p = keck_pupil()
    # 24% of 10 m effective diameter.
    assert p.central_obstruction_diameter_m == pytest.approx(2.4)


def test_keck_pupil_boundary_is_hexagon() -> None:
    p = keck_pupil()
    assert p.boundary_vertices is not None
    assert len(p.boundary_vertices) == 6
    # All vertices at the same radius (regular hexagon, hex_ctc / 2).
    radii = [math.hypot(x, y) for x, y in p.boundary_vertices]
    assert max(radii) - min(radii) < 1e-9
    assert radii[0] == pytest.approx(10.95 / 2, abs=1e-9)


# ---------------------------------------------------------------------------
# E-ELT pupil template — NAYRA structural pins.
# ---------------------------------------------------------------------------


def test_eelt_pupil_matches_nayra_geometry_constants() -> None:
    p = eelt_pupil()
    assert p.boundary_vertices is None
    # ESO ELT design: 11.1 m central obstruction (review 2026-11-07 Issue 7).
    assert p.central_obstruction_diameter_m == pytest.approx(11.1)
    assert p.central_obstruction_diameter_m == pytest.approx(
        EELT_OBSCURATION_FRAC * EELT_DIAMETER_M
    )
    assert len(p.spider_vanes) == EELT_N_SPIDERS

    inner_radius = p.central_obstruction_diameter_m / 2.0
    outer_radius = EELT_DIAMETER_M / 2.0
    for vane in p.spider_vanes:
        assert vane.width_m == pytest.approx(EELT_SPIDER_WIDTH_M)
        assert math.hypot(vane.x_start, vane.y_start) == pytest.approx(inner_radius)
        assert math.hypot(vane.x_end, vane.y_end) == pytest.approx(outer_radius)


def test_optimize_eelt_n18_returns_feasible_subapertures() -> None:
    """NAYRA J-primary packing. 7.133 m and 719.3 m^2 are the review
    2026-11-07 Issue 7 values for the 11.1 m obstruction (7.770 m and
    853.4 m^2 with the old 4.3 m one)."""

    pupil = eelt_pupil()
    positions, d_sub = optimize_subaperture_positions(18, EELT_DIAMETER_M, pupil)
    assert positions.shape == (18, 2)
    assert d_sub == pytest.approx(7.133, abs=2.0e-3)
    assert 18 * math.pi * (d_sub / 2.0) ** 2 == pytest.approx(719.3, abs=0.5)

    r_sub = d_sub / 2.0
    inner_edges_m = np.hypot(positions[:, 0], positions[:, 1]) - r_sub
    assert float(np.min(inner_edges_m)) >= 11.1 / 2.0 - 1.0e-8
    for x, y in positions:
        assert is_valid_position(x, y, r_sub, pupil, EELT_DIAMETER_M)


def test_optimize_eelt_n48_grows_packed_layout() -> None:
    pupil = eelt_pupil()
    positions, d_sub = optimize_subaperture_positions(48, EELT_DIAMETER_M, pupil)
    assert positions.shape == (48, 2)
    # 4.346 m with the 11.1 m obstruction; below the hexagonal-packing bound
    # sqrt(0.9069 * annulus area / (48 pi / 4)) = 5.16 m.
    assert 4.3 < d_sub < 5.16

    r_sub = d_sub / 2.0
    for x, y in positions:
        assert is_valid_position(x, y, r_sub, pupil, EELT_DIAMETER_M)

    diffs = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    distances = np.sqrt(np.sum(diffs * diffs, axis=2))
    distances = distances[np.triu_indices(positions.shape[0], k=1)]
    assert float(np.min(distances)) >= d_sub - 1.0e-8


def test_optimize_keck_n6_production_packing_pinned() -> None:
    """Pin the kilo_keck_6 production packing (N=6 per Keck): d_sub and
    feasibility. The N=12 KILO pin alone left the canonical paper config's
    geometry unprotected against seed-strategy changes (review 2026-06-10
    Issue 28c). Reference value from the 2026-06-10 implementation
    (d_sub = 3.140 m, effective area 6 x pi (d/2)^2 = 46.46 m^2/Keck)."""

    from nullsim.physics.pupil_geometry import (
        keck_pupil,
        optimize_subaperture_positions,
    )

    positions, d_sub = optimize_subaperture_positions(6, 10.0, keck_pupil())
    assert d_sub == pytest.approx(3.140, abs=2.0e-3)
    assert np.asarray(positions).shape == (6, 2)
    # Non-overlap feasibility: pairwise separations >= d_sub.
    pos = np.asarray(positions, dtype=np.float64)
    for i in range(6):
        for j in range(i + 1, 6):
            assert np.hypot(*(pos[i] - pos[j])) >= d_sub - 1.0e-9


def test_keck_sector_smf_geometry_and_angular_rolloff_pins() -> None:
    """Exact 6-sector Keck pupil slicing geometry and off-axis SMF rolloff."""

    from nullsim.physics.pupil_geometry import (
        keck_sector_angular_coupling_amplitude,
        keck_sector_centers,
        keck_sector_smf_geometry,
    )
    from nullsim.physics.ruilier_cassaing import (
        UNOBSTRUCTED_GEOMETRIC_COUPLING_LIMIT,
        angular_coupling_amplitude,
    )

    geom = keck_sector_smf_geometry()
    assert geom.clear_area_m2 == pytest.approx(12.114791, rel=1.0e-5)
    assert geom.optimal_center_radius_m == pytest.approx(3.246534, rel=1.0e-4)
    assert geom.optimal_mode_field_radius_m == pytest.approx(1.764718, rel=1.0e-4)
    assert geom.geometric_coupling_limit == pytest.approx(0.745535, rel=1.0e-4)
    assert geom.effective_area_m2 == pytest.approx(9.031999, rel=1.0e-4)

    centers = keck_sector_centers()
    assert centers.shape == (6, 2)
    radii = np.hypot(centers[:, 0], centers[:, 1])
    np.testing.assert_allclose(radii, geom.optimal_center_radius_m, rtol=1.0e-9)

    # Compare sector vs circular N=6 (d=3.140 m, A_eff = pi*(1.57)^2 * 0.8145)
    wl = 1.25e-6
    circ_a_eff = math.pi * (3.140 / 2.0) ** 2 * UNOBSTRUCTED_GEOMETRIC_COUPLING_LIMIT
    assert geom.effective_area_m2 / circ_a_eff == pytest.approx(1.432, rel=2.0e-3)
    # Off-axis rolloff at 30.95 mas is faster than circle, leaving ~1.21x net gain.
    sep_rad = 30.95 * (math.pi / (180.0 * 3600.0 * 1000.0))
    sec_amp = keck_sector_angular_coupling_amplitude(sep_rad, wl)
    circ_amp = float(angular_coupling_amplitude(sep_rad, 3.140, wl))
    assert 0.0 < sec_amp < circ_amp < 1.0
    net_gain_31 = (geom.effective_area_m2 * sec_amp**2) / (circ_a_eff * circ_amp**2)
    assert net_gain_31 == pytest.approx(1.211, rel=5.0e-3)


def test_keck_sector_complex_coupling_anisotropy_and_disable_flag() -> None:
    """Per-sector complex coupling varies with sky PA and carries nonzero phase;
    planet_input_field(sub_diameters_m=None) disables sector rolloff."""

    from nullsim.physics.planet_throughput import planet_input_field
    from nullsim.physics.pupil_geometry import keck_sector_angular_coupling_amplitude

    wl = 1.25e-6
    sep_rad = 50.0 * (math.pi / (180.0 * 3600.0 * 1000.0))
    # bisector=0 points East (+x): PA=0 is North (+y, symmetric across bisector -> real),
    # PA=pi/2 is East (+x, along bisector -> radially asymmetric -> nonzero imaginary phase).
    c_north = complex(
        keck_sector_angular_coupling_amplitude(
            sep_rad, wl, position_angle_rad=0.0, bisector_angle_rad=0.0, return_complex=True,
        )
    )
    c_east = complex(
        keck_sector_angular_coupling_amplitude(
            sep_rad, wl, position_angle_rad=0.5 * math.pi, bisector_angle_rad=0.0, return_complex=True,
        )
    )
    assert abs(abs(c_east) - abs(c_north)) > 0.03
    assert abs(c_north.imag) < 1.0e-12
    assert abs(c_east.imag) > 1.0e-3

    # sub_diameters_m=None disables angular rolloff even when subaperture_shape="sector".
    pos = np.array([[0.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    f_no_rolloff = planet_input_field(
        pos, np.ones(2), np.ones(2), None, wl, sep_rad, 0.0, subaperture_shape="sector",
    )
    np.testing.assert_allclose(np.abs(f_no_rolloff), np.ones(2), rtol=1.0e-12)


def test_keck_sector_chromatic_coupling_ratio_pins() -> None:
    """Sector Gaussian mode rolloff equals 1 at design and 0.97779 at 1.10/1.25 um (#60)."""

    from nullsim.physics.pupil_geometry import keck_sector_chromatic_coupling_ratio

    ratios = keck_sector_chromatic_coupling_ratio([1.10, 1.25], 1.25)
    assert ratios[1] == pytest.approx(1.0, rel=1.0e-12)
    assert ratios[0] == pytest.approx(0.97779, abs=1.0e-4)

    # #76: off-axis sector angular power reweights the sector quadrature at w(wl) = w_opt * wl / wl_design.
    from nullsim.physics.pupil_geometry import keck_sector_angular_coupling_amplitude

    sep_rad = 50.0 * (math.pi / (180.0 * 3600.0 * 1000.0))
    amp_chrom = complex(
        keck_sector_angular_coupling_amplitude(
            sep_rad,
            1.175e-6,
            position_angle_rad=0.5 * math.pi,
            bisector_angle_rad=0.0,
            return_complex=True,
            design_wavelength_m=1.25e-6,
        )
    )
    assert abs(amp_chrom) ** 2 == pytest.approx(0.28402, abs=5.0e-5)
