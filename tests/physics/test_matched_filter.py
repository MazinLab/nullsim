"""Tests for multi-port / MKID-response matched-filter detection primitives."""

from __future__ import annotations

import math

import numpy as np
import pytest

from nullsim.physics.matched_filter import (
    blind_search_local_threshold_sigma,
    matched_filter_snr_gain,
)
from nullsim.physics.mkid import energy_response_matrix


def test_matched_filter_proportional_signal_has_unit_gain_and_zero_dc_projection() -> None:
    """When signal matches background across channels, MF adds nothing and
    rank-1 proportional nuisance projection cancels the signal completely."""

    b = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
    s = 0.05 * b
    res = matched_filter_snr_gain(s, b)
    assert res.matched_filter_gain == pytest.approx(1.0, rel=1.0e-12)
    assert res.nuisance_projected_gain == pytest.approx(0.0, abs=1.0e-12)
    assert res.signal_retained_fraction == pytest.approx(0.0, abs=1.0e-12)


def test_matched_filter_exact_dc_projection_identity() -> None:
    """For diagonal white noise and default rank-1 L=[b], unconstrained
    nuisance projection satisfies g_DC == sqrt(g_MF^2 - 1) identically."""

    s = np.array(
        [
            [0.8, 0.2, 0.1, 0.0],
            [0.1, 0.5, 0.4, 0.2],
            [0.0, 0.1, 0.3, 0.9],
        ],
        dtype=np.float64,
    )
    b = np.array(
        [
            [1.0, 2.0, 1.5, 3.0],
            [2.0, 1.0, 2.5, 1.0],
            [3.0, 2.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    res = matched_filter_snr_gain(s, b)
    expected_dc = math.sqrt(res.matched_filter_gain**2 - 1.0)
    assert res.matched_filter_gain > 1.0
    assert res.nuisance_projected_gain == pytest.approx(expected_dc, rel=1.0e-12)
    assert res.nuisance_rank == 1


def test_matched_filter_mkid_response_reduces_chromatic_gain() -> None:
    """Convolving a rapidly oscillating chromatic fringe with finite MKID
    energy resolution (R=24) must strictly reduce spectral MF gain."""

    wl_um = np.linspace(1.175, 1.325, 20)
    b = np.ones((2, wl_um.size), dtype=np.float64)
    # Rapid spectral modulation across J band
    fringe = 0.5 * (1.0 + np.cos(2.0 * np.pi * 6.0 * (wl_um - 1.175) / 0.15))
    s = np.vstack([fringe, 1.0 - fringe])

    unbinned = matched_filter_snr_gain(s, b)
    resp = energy_response_matrix(wl_um, wl_um, 30.0, 1.0)
    binned = matched_filter_snr_gain(s, b, mkid_response_matrix=resp)

    assert unbinned.matched_filter_gain > binned.matched_filter_gain > 1.0


def test_matched_filter_bayesian_and_multi_column_nuisance_monotonic() -> None:
    """Finite prior variance sits between pure MF and infinite-variance
    projection; adding a second nuisance column cannot increase SNR."""

    s = np.array([[1.0, 0.2, 0.0], [0.1, 0.9, 0.3]], dtype=np.float64)
    b = np.ones_like(s)
    l1 = b.reshape(-1, 1)
    l2 = np.column_stack([b.reshape(-1), np.array([1.0, 0.0, -1.0, 1.0, 0.0, -1.0])])

    proj1 = matched_filter_snr_gain(s, b, nuisance_basis=l1)
    proj2 = matched_filter_snr_gain(s, b, nuisance_basis=l2)
    bayes = matched_filter_snr_gain(
        s, b, nuisance_basis=l1, nuisance_covariance=np.array([[0.25]])
    )

    assert proj1.matched_filter_snr > bayes.nuisance_projected_snr > proj1.nuisance_projected_snr
    assert proj2.nuisance_projected_snr <= proj1.nuisance_projected_snr + 1.0e-12
    assert proj2.nuisance_rank == 2


def test_blind_search_local_threshold_sigma_pins() -> None:
    """Global 5-sigma thresholds for N = 1, 10, 100, 1000 independent trials."""

    assert blind_search_local_threshold_sigma(1.0) == pytest.approx(5.0, abs=1.0e-9)
    assert blind_search_local_threshold_sigma(10.0) == pytest.approx(5.43, abs=0.01)
    assert blind_search_local_threshold_sigma(100.0) == pytest.approx(5.82, abs=0.01)
    assert blind_search_local_threshold_sigma(1000.0) == pytest.approx(6.20, abs=0.01)


def test_matched_filter_svd_rank_revealing_nuisance_projection() -> None:
    """A zero leading nuisance column followed by a nonzero column matching the
    signal must still yield rank 1 and zero projected SNR (rank-revealing SVD)."""

    s = np.array([[2.0, 0.0]], dtype=np.float64)
    b = np.array([[1.0, 1.0]], dtype=np.float64)
    basis = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
    res = matched_filter_snr_gain(s, b, nuisance_basis=basis)
    assert res.nuisance_rank == 1
    assert res.nuisance_projected_snr == pytest.approx(0.0, abs=1.0e-12)


def test_matched_filter_finite_nuisance_covariance_consistent_with_scalar_snr() -> None:
    """When nuisance_covariance is supplied, scalar_snr, matched_filter_snr,
    and nuisance_projected_snr all use C = diag(b) + L Sigma L^T."""

    s = np.array([[1.0, 0.2], [0.1, 0.9]], dtype=np.float64)
    b = np.ones_like(s)
    l_mat = np.array([[1.0], [1.0], [1.0], [1.0]], dtype=np.float64)
    sigma = np.array([[2.0]], dtype=np.float64)
    res = matched_filter_snr_gain(s, b, nuisance_basis=l_mat, nuisance_covariance=sigma)
    c_full = np.diag(b.ravel()) + l_mat @ sigma @ l_mat.T
    expected_scalar = float(np.sum(s) / math.sqrt(float(np.sum(c_full))))
    expected_mf = float(math.sqrt(float(s.ravel() @ np.linalg.solve(c_full, s.ravel()))))
    assert res.scalar_snr == pytest.approx(expected_scalar, rel=1.0e-12)
    assert res.matched_filter_snr == pytest.approx(expected_mf, rel=1.0e-12)
    assert res.nuisance_projected_snr == pytest.approx(expected_mf, rel=1.0e-12)
    assert res.nuisance_projected_gain == pytest.approx(res.matched_filter_gain, rel=1.0e-12)


def test_matched_filter_single_zero_background_channel_has_unit_gain() -> None:
    """With one channel and zero background, scalar and whitened denominators
    share background_floor so gain is 1 rather than 0."""

    res = matched_filter_snr_gain(np.array([[1.0]]), np.array([[0.0]]))
    assert res.matched_filter_gain == pytest.approx(1.0, rel=1.0e-12)
    assert res.scalar_snr == pytest.approx(res.matched_filter_snr, rel=1.0e-12)
