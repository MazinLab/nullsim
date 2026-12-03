"""Multi-port and energy-resolved matched-filter detection primitives.

Computes exact photon-limited and nuisance-projected SNR across dark output
ports and MKID energy-response bins:

- Scalar sum baseline: sums all dark ports and wavelengths equally.
- Whitened matched filter: weights each ``(port, measured_energy_bin)`` by
  ``C^{-1} s``, where ``C = diag(b) + C_fast + L Sigma L^T``.
- Unconstrained nuisance-subspace projection: projects the whitened signal
  orthogonal to ``D^{-1/2} L`` (exact cancellation of arbitrary drift
  amplitudes along the columns of ``L``, e.g., rank-1 proportional leakage
  drift ``L = [b]`` or multi-mode thermal/pointing/chromatic drift bases).

Because MKIDs at ``R ~ 24`` span only ~3 independent resolution elements across
J band, callers should pass the MKID energy-response matrix so true wavelength
bins are properly convolved before evaluating information.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri

__all__ = [
    "MatchedFilterResult",
    "blind_search_local_threshold_sigma",
    "matched_filter_snr_gain",
]


@dataclass(frozen=True)
class MatchedFilterResult:
    """Matched-filter and nuisance-projected SNR gains over scalar summation."""

    scalar_snr: float
    matched_filter_snr: float
    matched_filter_gain: float
    nuisance_projected_snr: float
    nuisance_projected_gain: float
    signal_retained_fraction: float
    n_channels: int
    nuisance_rank: int


def blind_search_local_threshold_sigma(
    n_independent_trials: float,
    *,
    global_sigma: float = 5.0,
) -> float:
    """One-sided local detection threshold for a global false-alarm rate.

    Solves ``1 - (1 - Phi(-z_local))^N = Phi(-z_global)`` stably using
    ``expm1`` / ``log1p`` so global ``5 sigma`` at ``N = 10, 100, 1000``
    returns ``5.43, 5.82, 6.20``.
    """

    n = float(n_independent_trials)
    if not (math.isfinite(n) and n >= 1.0):
        raise ValueError(f"n_independent_trials must be >= 1, got {n_independent_trials!r}")
    if not (math.isfinite(global_sigma) and global_sigma > 0.0):
        raise ValueError(f"global_sigma must be > 0, got {global_sigma!r}")
    p_global = 0.5 * math.erfc(float(global_sigma) / math.sqrt(2.0))
    # 1 - (1 - p_global)^(1/n) = -expm1(log1p(-p_global) / n)
    p_local = -math.expm1(math.log1p(-p_global) / n)
    return float(-ndtri(p_local))


def matched_filter_snr_gain(
    signal_port_wl: NDArray[np.floating],
    background_port_wl: NDArray[np.floating],
    *,
    mkid_response_matrix: NDArray[np.floating] | None = None,
    nuisance_basis: NDArray[np.floating] | None = None,
    nuisance_covariance: NDArray[np.floating] | None = None,
    fast_covariance: NDArray[np.floating] | None = None,
    background_floor: float = 1.0e-30,
) -> MatchedFilterResult:
    """Evaluate scalar, whitened MF, and nuisance-projected SNR on ``(n_port, n_wl)``.

    Args:
        signal_port_wl: Expected planet counts (or rate) per ``(dark_port, wl)``.
        background_port_wl: Expected total white variance (leakage + sky + dark
            + signal, or leakage in the background-dominated limit) per
            ``(dark_port, wl)``. Must match ``signal_port_wl`` shape.
        mkid_response_matrix: Optional ``(n_meas_wl, n_true_wl)`` column-stochastic
            MKID energy-redistribution matrix applied along the wavelength axis
            before forming the detection statistic.
        nuisance_basis: Optional ``(n_channels, k)`` matrix ``L`` whose columns
            span slow-drift signatures in flattened ``(port, meas_wl)`` space.
            Defaults to the rank-1 proportional leakage vector ``L = [b]``.
        nuisance_covariance: Optional ``(k, k)`` prior covariance ``Sigma`` for
            Bayesian covariance ``C = D + C_fast + L Sigma L^T``. When ``None``,
            ``nuisance_projected_snr`` uses the exact unconstrained subspace
            projection orthogonal to ``L`` (infinite-prior limit).
        fast_covariance: Optional ``(n_channels, n_channels)`` symmetric PSD
            matrix for correlated fast noise added to ``diag(b)``.
        background_floor: Numerical floor on diagonal variance entries.
    """

    s_pw = np.asarray(signal_port_wl, dtype=np.float64)
    b_pw = np.asarray(background_port_wl, dtype=np.float64)
    if s_pw.ndim != 2 or b_pw.shape != s_pw.shape:
        raise ValueError(
            "signal_port_wl and background_port_wl must be 2-D with identical shape; "
            f"got {s_pw.shape} and {b_pw.shape}."
        )
    if np.any(b_pw < 0.0):
        raise ValueError("background_port_wl must be non-negative.")

    if mkid_response_matrix is not None:
        resp = np.asarray(mkid_response_matrix, dtype=np.float64)
        if resp.ndim != 2 or resp.shape[1] != s_pw.shape[1]:
            raise ValueError(
                f"mkid_response_matrix shape {resp.shape} incompatible with n_wl={s_pw.shape[1]}."
            )
        s_meas = s_pw @ resp.T
        b_meas = b_pw @ resp.T
    else:
        s_meas = s_pw
        b_meas = b_pw

    s = s_meas.ravel()
    b = b_meas.ravel()
    n_ch = s.size
    if n_ch == 0:
        return MatchedFilterResult(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)

    diag_var = np.maximum(b, float(background_floor))
    b_sum = float(np.sum(diag_var))
    s_sum = float(np.sum(s))
    if fast_covariance is not None:
        c_fast = np.asarray(fast_covariance, dtype=np.float64)
        if c_fast.shape != (n_ch, n_ch):
            raise ValueError(
                f"fast_covariance shape {c_fast.shape} must equal ({n_ch}, {n_ch})."
            )
        scalar_var = b_sum + float(np.sum(c_fast))
    else:
        c_fast = None
        scalar_var = b_sum

    if nuisance_basis is None:
        # Default: rank-1 proportional leakage drift signature L = [b].
        L = b[:, np.newaxis]
    else:
        L = np.asarray(nuisance_basis, dtype=np.float64)
        if L.ndim == 1:
            L = L[:, np.newaxis]
        if L.ndim != 2 or L.shape[0] != n_ch:
            raise ValueError(
                f"nuisance_basis shape {L.shape} incompatible with n_channels={n_ch}."
            )

    sigma_n: NDArray[np.float64] | None = None
    if nuisance_covariance is not None:
        sigma_n = np.asarray(nuisance_covariance, dtype=np.float64)
        k = L.shape[1]
        if sigma_n.shape != (k, k):
            raise ValueError(
                f"nuisance_covariance shape {sigma_n.shape} must equal ({k}, {k})."
            )
        # Include L Sigma L^T in the scalar sum variance so scalar_snr,
        # matched_filter_snr, and nuisance_projected_snr share C_total.
        l_col_sum = np.sum(L, axis=0)
        scalar_var = scalar_var + float(l_col_sum @ sigma_n @ l_col_sum)

    scalar_snr = s_sum / math.sqrt(scalar_var) if scalar_var > 0.0 else 0.0

    if c_fast is None:
        inv_sqrt_d = 1.0 / np.sqrt(diag_var)
        u_sig = s * inv_sqrt_d
        base_mf_snr = float(np.linalg.norm(u_sig))

        def c_base_whiten(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return x * inv_sqrt_d
    else:
        c_base = np.diag(diag_var) + c_fast
        evals, evecs = np.linalg.eigh(c_base)
        evals = np.maximum(evals, float(background_floor))
        inv_sqrt_c = (evecs / np.sqrt(evals)) @ evecs.T
        u_sig = inv_sqrt_c @ s
        base_mf_snr = float(np.linalg.norm(u_sig))

        def c_base_whiten(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return inv_sqrt_c @ x

    nuisance_rank = 0
    if L.shape[1] == 0 or float(np.max(np.abs(L))) == 0.0:
        mf_snr = base_mf_snr
        proj_snr = base_mf_snr
    elif sigma_n is not None:
        # C_total = C_base + L Sigma L^T; factor Sigma = Q diag(lam) Q^T using
        # all positive eigenvalues (preserving coordinate-scale invariance
        # before multiplying w_L), then take the thin SVD of B = w_L Q sqrt(lam)
        # = U diag(sv) V^T so u^T (I + B B^T)^{-1} u = ||u_perp||^2 +
        # sum((U^T u)^2 / (1 + sv^2)) is a cancellation-free sum of squares in
        # O(n_ch k^2 + k^3) time with no n_ch x n_ch allocation.
        k = L.shape[1]
        w_L = np.column_stack([c_base_whiten(L[:, j]) for j in range(k)])
        s_evals, s_evecs = np.linalg.eigh(0.5 * (sigma_n + sigma_n.T))
        keep_s = s_evals > 0.0
        if np.any(keep_s):
            b_mat = (w_L @ s_evecs[:, keep_s]) * np.sqrt(s_evals[keep_s])[np.newaxis, :]
            u_svd, s_svd, _ = np.linalg.svd(b_mat, full_matrices=False)
            tol_b = 1.0e-12 * (float(s_svd[0]) if s_svd.size else 1.0)
            keep_b = s_svd > tol_b
            q_orth = u_svd[:, keep_b]
            sv_pos = s_svd[keep_b]
            proj = q_orth.T @ u_sig
            u_perp = u_sig - q_orth @ proj
            quad_val = float(u_perp @ u_perp) + float(
                np.sum((proj * proj) / (1.0 + sv_pos * sv_pos))
            )
            proj_snr = math.sqrt(max(0.0, quad_val))
        else:
            proj_snr = base_mf_snr
        mf_snr = proj_snr
        nuisance_rank = int(np.linalg.matrix_rank(w_L))
    else:
        # Unconstrained subspace projection using rank-revealing SVD on w_L.
        mf_snr = base_mf_snr
        w_L = np.column_stack([c_base_whiten(L[:, j]) for j in range(L.shape[1])])
        u_svd, s_svd, _ = np.linalg.svd(w_L, full_matrices=False)
        tol = 1.0e-12 * (float(s_svd[0]) if s_svd.size else 1.0)
        keep = s_svd > tol
        q_orth = u_svd[:, keep]
        nuisance_rank = int(q_orth.shape[1])
        u_perp = u_sig - q_orth @ (q_orth.T @ u_sig)
        proj_snr = float(np.linalg.norm(u_perp))

    mf_gain = mf_snr / scalar_snr if scalar_snr > 0.0 else 0.0
    proj_gain = proj_snr / scalar_snr if scalar_snr > 0.0 else 0.0
    retained = (proj_snr / base_mf_snr) ** 2 if base_mf_snr > 0.0 else 0.0

    return MatchedFilterResult(
        scalar_snr=float(scalar_snr),
        matched_filter_snr=float(mf_snr),
        matched_filter_gain=float(mf_gain),
        nuisance_projected_snr=float(proj_snr),
        nuisance_projected_gain=float(proj_gain),
        signal_retained_fraction=float(retained),
        n_channels=int(n_ch),
        nuisance_rank=nuisance_rank,
    )
