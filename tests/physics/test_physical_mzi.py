"""Tests for the balanced-MZI chromatic cell model in nullsim.physics.clements.

Derivation and pinning rationale: tests/physics/notes/physical_mzi.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from nullsim.physics.clements import (
    PhysicalMZIChromaticity,
    balanced_mzi_transfer,
    decompose_clements,
    physical_mzi_cell,
    reconstruct_clements,
    reconstruct_clements_physical_mzi,
)


def _coupler(kappa: float) -> np.ndarray:
    c, s = np.cos(kappa), np.sin(kappa)
    return np.array([[c, 1j * s], [1j * s, c]])


def _haar_unitary(n_modes: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_modes, n_modes)) + 1j * rng.standard_normal(
        (n_modes, n_modes)
    )
    q, r = np.linalg.qr(z)
    return q @ np.diag(np.diag(r) / np.abs(np.diag(r)))


def test_physical_mzi_cell_reduces_to_legacy_cell_at_design() -> None:
    rng = np.random.default_rng(7)
    for theta, phi in rng.uniform(-8.0, 8.0, size=(200, 2)):
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        expected = np.diag([np.exp(1j * phi), 1.0]) @ rotation
        np.testing.assert_allclose(physical_mzi_cell(theta, phi), expected, atol=1e-14)


def test_balanced_mzi_closed_form_matches_coupler_product() -> None:
    rng = np.random.default_rng(11)
    for delta, kappa in rng.uniform(-7.0, 7.0, size=(50, 2)):
        product = (
            -1j
            * _coupler(kappa)
            @ np.diag([np.exp(0.5j * delta), np.exp(-0.5j * delta)])
            @ _coupler(kappa)
        )
        np.testing.assert_allclose(
            balanced_mzi_transfer(delta, kappa), product, atol=1e-14
        )


def test_physical_mzi_cell_is_unitary_off_design() -> None:
    rng = np.random.default_rng(3)
    for theta, phi, scale, kappa in zip(
        rng.uniform(0, 2 * np.pi, 100),
        rng.uniform(0, 2 * np.pi, 100),
        rng.uniform(0.8, 1.25, 100),
        rng.uniform(0.3, 1.2, 100),
        strict=True,
    ):
        cell = physical_mzi_cell(theta, phi, phase_scale=scale, kappa_rad=kappa)
        np.testing.assert_allclose(cell @ cell.conj().T, np.eye(2), atol=1e-14)


@pytest.mark.parametrize("kappa", [0.2, np.pi / 4, 0.95, 1.4])
def test_bar_state_is_exact_for_any_coupler(kappa: float) -> None:
    np.testing.assert_allclose(
        balanced_mzi_transfer(np.pi, kappa), np.diag([1.0, -1.0]), atol=1e-15
    )


@pytest.mark.parametrize("kappa", [0.2, np.pi / 4, 0.95, 1.4])
def test_cross_state_leaks_coupler_error_into_bar_port(kappa: float) -> None:
    leak = abs(balanced_mzi_transfer(0.0, kappa)[0, 0]) ** 2
    assert leak == pytest.approx(np.sin(2.0 * (kappa - np.pi / 4)) ** 2, abs=1e-15)


def test_achromatic_couplers_disperse_only_the_internal_phase() -> None:
    chroma = PhysicalMZIChromaticity()
    wavelengths = np.linspace(1.15, 1.35, 7)
    np.testing.assert_allclose(chroma.coupler_kappa(wavelengths, 1.25), np.pi / 4)
    np.testing.assert_allclose(chroma.phase_scale(wavelengths, 1.25), 1.25 / wavelengths)
    theta0 = 0.3
    for scale in chroma.phase_scale(wavelengths, 1.25):
        cell = physical_mzi_cell(theta0, 0.0, phase_scale=scale)
        cross_power = np.cos(0.5 * (np.pi - 2.0 * theta0) * scale) ** 2
        assert abs(cell[1, 0]) ** 2 == pytest.approx(cross_power, abs=1e-15)


def test_internal_phase_branch_follows_stored_theta_like_phi() -> None:
    """theta and theta + 2 pi agree at design, differ off design (as phi does)."""
    design = physical_mzi_cell(0.4, 1.1)
    np.testing.assert_allclose(physical_mzi_cell(0.4 + 2.0 * np.pi, 1.1), design, atol=1e-13)
    off_a = physical_mzi_cell(0.4, 1.1, phase_scale=0.95)
    off_b = physical_mzi_cell(0.4 + 2.0 * np.pi, 1.1, phase_scale=0.95)
    # delta differs by 4 pi s = 4 pi - 0.2 pi: half-phase shift of 0.1 pi.
    expected = balanced_mzi_transfer((np.pi - 2.0 * (0.4 + 2.0 * np.pi)) * 0.95, np.pi / 4)
    expected[:, 1] *= -1.0
    expected[0, :] *= np.exp(1j * 1.1 * 0.95)
    np.testing.assert_allclose(off_b, expected, atol=1e-13)
    assert np.max(np.abs(off_a - off_b)) > 0.1


@pytest.mark.parametrize("n_modes", [2, 5, 8])
def test_physical_mesh_reduces_to_reconstruct_clements_at_design(n_modes: int) -> None:
    decomp = decompose_clements(_haar_unitary(n_modes, seed=90 + n_modes))
    np.testing.assert_allclose(
        reconstruct_clements_physical_mzi(decomp, phase_scale=1.0, kappa_rad=np.pi / 4),
        reconstruct_clements(decomp),
        atol=1e-13,
    )


def test_physical_mesh_is_unitary_off_design() -> None:
    decomp = decompose_clements(_haar_unitary(6, seed=5))
    u = reconstruct_clements_physical_mzi(decomp, phase_scale=0.94, kappa_rad=0.9)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(6), atol=1e-13)
