"""Known-position characterization chip optimization primitives.

Characterization mode retunes the photonic chip for a known planet
position: stellar light is constrained at one or more spectro ports while
planet light is routed to those same ports for high-resolution follow-up.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import jv

from nullsim.physics.clements import (
    ClementsDecomposition,
    PhysicalMZIChromaticity,
    decompose_clements,
    reconstruct_clements,
    reconstruct_clements_physical_mzi,
)
from nullsim.physics.fringe_observability import intensity_response_matrix
from nullsim.physics.pupil_geometry import (
    keck_sector_angular_coupling_amplitude,
    keck_sector_smf_geometry,
)
from nullsim.physics.realized_null import (
    _sigma_for_mode_or_group,
    _validate_mode_group_indices,
    _validate_piston_covariance,
)
from nullsim.physics.offset_pointing import ModeAcceptance
from nullsim.physics.ruilier_cassaing import angular_coupling_amplitude

__all__ = [
    "CharacterizationResult",
    "TrackerSource",
    "build_unitary_from_params",
    "build_unitary_stack_from_params",
    "disk_coherence_rows",
    "disk_pa_aliasing_bound",
    "disk_quadrature_for_tolerance",
    "disk_quadrature_excess",
    "disk_sample_stellar_stack",
    "mode_piston_opd_covariance_m2",
    "optimize_characterization",
    "piston_averaged_port_power",
    "spectro_disk_leak",
    "spectro_disk_leak_from_stack",
]

_TWO_PI = 2.0 * np.pi
_MAS_PER_RAD = 206265e3
# Largest PA-aliasing error tolerated in a disk leak fraction: two decades
# below the tightest null floor in the shipped configs (1e-8).
_DISK_PA_ALIAS_TOL = 1.0e-10
# Largest relative change in any port's disk leak that one refinement of the
# disk quadrature may make before the grid counts as unconverged. The radial
# trapezoid converges as n_radial**-2: at the stage default of 21 nodes one
# refinement moves the worst-case port by about 1.5% (KILO, 1 to 5 mas).
_DISK_QUAD_REL_TOL = 5.0e-2
# Disk coherence eigenmodes at or below this power fraction are dropped from
# the optimizer rows. It sits above the roundoff in C (about n_modes * eps,
# ~1e-14), so exact optical nullspaces such as coherent mode-splitter copies
# stay exact, and it shifts any port's leak by at most this much, five
# decades below the tightest shipped null floor (1e-8).
_DISK_EIGEN_TOL = 1.0e-13


@dataclass(frozen=True)
class CharacterizationResult:
    """Optimized known-position chip state and headline chip metrics."""

    params: NDArray[np.float64]
    spectro_null_depth: float
    dark_null_depth: float
    spectro_throughput: float
    bright_stellar_fraction: float
    objective_value: float
    n_restarts_completed: int
    optimization_success: bool = True
    constraint_margin: float = 0.0
    tracker_singular_values_per_nm: NDArray[np.float64] | None = None
    tracker_crlb_rms_nm: float | None = None
    tracker_loss: float = 0.0
    tracker_crlb_loss: float = 0.0
    optimal_u_stack: NDArray[np.complex128] | None = None
    optimal_u_stack_wavelengths_m: NDArray[np.float64] | None = None
    # The objective the optimizer actually minimized (the broadband
    # photon-weighted objective in broadband mode). ``objective_value``
    # is the deployed-design metric recomputed at the design wavelength;
    # the two differ in broadband mode (review 2026-06-10 Issue 22).
    optimizer_objective_value: float | None = None
    # Everything optimization_success checks except the null margin, which a
    # caller may re-judge for another stellar diameter: a finite deployed
    # candidate, and the tracker constraint met when configured. Last, so
    # positional construction of the fields above is unchanged.
    candidate_valid: bool = True
    # Tracker singular values of every source state, (n_states, n_dof), when
    # the tracker term reads a TrackerSource; tracker_singular_values_per_nm
    # is then its worst state's.
    tracker_singular_values_per_nm_per_state: NDArray[np.float64] | None = None


class TrackerSource(NamedTuple):
    """The star as the bright-output tracker terms see it, in the detection
    chip optimizer's layout (``chip_optimization.torch``).

    ``fields`` is ``(S, W, M, P)``, one coherent field per delay state,
    wavelength, mode, and polarization arm, or ``(S, W, M, P, K)``, ``K``
    incoherent rows per arm (a resolved star's disk-coherence rows, zero
    padded), whose powers and derivatives add before whitening. Delay states
    are separate pointings: each gets its own response matrix and the terms
    act on the worst. ``channel_groups`` lists the contiguous wavelength
    indices summed into each spectral channel before whitening, or ``None``
    for one channel per wavelength. Field units set the scale of the
    singular values, so a floor means the same in both optimizers only on
    the detection optimizer's own fields.
    """

    fields: NDArray[np.complex128]
    wavelengths_m: NDArray[np.float64]
    channel_groups: tuple[NDArray[np.int64], ...] | None = None


def build_unitary_from_params(
    params: NDArray[np.float64] | Sequence[float],
    n_modes: int,
) -> NDArray[np.complex128]:
    """Build a Clements unitary from nullsim canonical params."""

    params_arr = np.asarray(params, dtype=np.float64)
    theta, phi, alpha = _split_params(params_arr, n_modes)
    decomp = ClementsDecomposition(
        theta=theta,
        phi=phi,
        alpha=alpha,
        order=_clements_order(n_modes),
        n_modes=n_modes,
    )
    return reconstruct_clements(decomp)


def build_unitary_stack_from_params(
    *,
    params: NDArray[np.float64] | Sequence[float],
    n_modes: int,
    wavelengths_m: Sequence[float],
    wl_design_m: float,
    dac_bits: int | None = None,
    chromaticity: PhysicalMZIChromaticity | None = None,
) -> NDArray[np.complex128]:
    """Build ``(n_modes, n_modes, n_wl)`` with KILO phase rescaling.

    ``chromaticity`` switches to the balanced-MZI cell model
    (``physics.clements.reconstruct_clements_physical_mzi``).
    """

    raw = np.asarray(params, dtype=np.float64)
    if dac_bits is not None:
        raw = np.mod(_quantize_phases(raw, dac_bits), _TWO_PI)
    theta, phi, alpha = _split_params(raw, n_modes)
    order = _clements_order(n_modes)

    wavelengths = np.asarray(wavelengths_m, dtype=np.float64)
    stack = np.empty((n_modes, n_modes, wavelengths.size), dtype=np.complex128)
    if chromaticity is not None:
        for index, (scale, kappa) in enumerate(
            zip(*_chromatic_factors(wavelengths, wl_design_m, chromaticity), strict=True)
        ):
            stack[:, :, index] = _unitary_at_scale(raw, n_modes, scale, kappa)
        return stack
    for index, wavelength_m in enumerate(wavelengths):
        scale = float(wl_design_m) / float(wavelength_m)
        decomp = ClementsDecomposition(
            theta=theta,
            phi=phi * scale,
            alpha=alpha * scale,
            order=order,
            n_modes=n_modes,
        )
        stack[:, :, index] = reconstruct_clements(decomp)
    return stack


def _resolve_sector_bisectors(
    n_modes: int,
    sector_bisector_angles_rad: NDArray[np.float64] | Sequence[float] | None,
) -> NDArray[np.float64]:
    if sector_bisector_angles_rad is not None:
        arr = np.asarray(sector_bisector_angles_rad, dtype=np.float64)
        if arr.shape != (n_modes,):
            raise ValueError(
                f"sector_bisector_angles_rad must have shape ({n_modes},), got {arr.shape}."
            )
        return arr
    bis = np.asarray(keck_sector_smf_geometry().bisector_angles_rad, dtype=np.float64)
    return bis[np.arange(n_modes) % bis.size]


def _disk_taylor_rows(
    *,
    positions: NDArray[np.float64],
    on_axis: NDArray[np.complex128],
    on_axis_norm: float,
    kernel_order: int,
) -> list[NDArray[np.complex128]]:
    if kernel_order < 2:
        return []
    x_m = positions[:, 0]
    y_m = positions[:, 1]
    weights = [x_m, y_m]
    if kernel_order >= 3:
        weights += [x_m * x_m, y_m * y_m, x_m * y_m]
    if kernel_order >= 4:
        weights += [
            x_m * x_m * x_m,
            y_m * y_m * y_m,
            x_m * x_m * y_m,
            x_m * y_m * y_m,
        ]
    out: list[NDArray[np.complex128]] = []
    for weight in weights:
        row = weight * on_axis
        norm = float(np.linalg.norm(row))
        if norm > 0.0:
            out.append((row * (on_axis_norm / norm)).astype(np.complex128))
    return out


def disk_sample_stellar_stack(
    *,
    positions_m: NDArray[np.float64],
    base_amplitudes: NDArray[np.float64],
    wavelength_m: float,
    sub_diameters_m: NDArray[np.float64],
    stellar_radius_rad: float,
    n_rings: int = 3,
    n_azimuths: int = 4,
    kernel_order: int = 0,
    disk_weighting: Literal["equalized", "physical"] = "equalized",
    subaperture_shape: Literal["circle", "sector"] = "circle",
    sector_bisector_angles_rad: NDArray[np.float64] | Sequence[float] | None = None,
    sector_design_wavelength_m: float | None = None,
    n_radial: int = 21,
    n_pa: int = 16,
    acceptance: ModeAcceptance | None = None,
) -> NDArray[np.complex128]:
    """Return stellar field rows representing the resolved host disk.

    ``acceptance`` (circular sub-apertures) gives every disk point its own
    coupled field ``ModeAcceptance.star_amplitude`` relative to the
    star-centered coupled star (``base_amplitudes``), static star field
    included; the on-axis row is the disk center's field. Without it the
    on-axis row is ``base_amplitudes``.

    When ``disk_weighting == "physical"``, the rows are an exact factor of the
    uniform-disk coherence matrix ``C`` that ``spectro_disk_leak`` integrates
    on its ``n_radial x n_pa`` grid: ``sum_k |u . row_k|^2 / sum(base^2) ==
    u C u^H`` for every output row ``u``. Divided by ``sum(base^2)`` (the
    optimizers' ``stellar_reference_power``), the stacked leak therefore equals
    ``spectro_disk_leak`` on the same grid by construction. That makes the
    constraint exactly as good as the grid, no better: an ``n_pa``-angle
    trapezoid aliases every position-angle harmonic of the leak at or above
    ``n_pa`` (four angles see no leak at all from an x*y quadrupole null), and
    a chip can null such a grid while leaking between its angles.
    ``_disk_coherence_matrix`` warns when ``n_pa`` is too small for the
    baselines and disk at hand (``disk_pa_aliasing_bound``). Rows are ordered
    by decreasing power; none of them is the on-axis field, so optimizer
    callers must pass ``tracker_field`` explicitly. At most ``n_modes`` rows.
    The sample counts ``n_rings`` and ``n_azimuths`` play no part beyond the
    switch: either one equal to zero (or ``stellar_radius_rad <= 0``) disables
    the finite disk and returns only the on-axis row, as in the equalized
    mode, and an all-zero ``base_amplitudes`` returns that (zero) row too.
    Physical weighting cannot be combined with ``kernel_order >= 2`` because
    normalized Taylor derivative rows are not physical stellar flux.

    When ``disk_weighting == "equalized"`` (legacy proxy, the 80e529a
    behavior), row 0 is the on-axis field and ``n_rings x n_azimuths`` disk
    samples split real and imaginary parts L2-equalized to the on-axis norm;
    ``n_radial`` and ``n_pa`` are unused.
    """

    positions = np.asarray(positions_m, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] < 2:
        raise ValueError("positions_m must have shape (n_modes, >=2).")
    base = np.asarray(base_amplitudes, dtype=np.float64)
    diameters = np.asarray(sub_diameters_m, dtype=np.float64)
    if positions.shape[0] != base.size or diameters.shape != base.shape:
        raise ValueError("positions_m, base_amplitudes, and sub_diameters_m mismatch.")

    on_axis = (
        base.astype(np.complex128)
        if acceptance is None
        else base * acceptance.star_amplitude(0.0, 0.0, diameters, wavelength_m)
    )
    on_axis_norm = float(np.linalg.norm(on_axis))
    sector_bisectors = (
        _resolve_sector_bisectors(base.size, sector_bisector_angles_rad)
        if subaperture_shape == "sector"
        else None
    )

    if disk_weighting == "physical":
        if int(kernel_order) >= 2:
            raise ValueError(
                "disk_weighting='physical' cannot be combined with kernel_order >= 2; "
                "use disk_weighting='equalized' for Taylor derivative constraints."
            )
        total_power = float(np.sum(base * base))
        if (
            stellar_radius_rad <= 0.0
            or n_rings <= 0
            or n_azimuths <= 0
            or total_power <= 0.0
        ):
            return np.stack([on_axis], axis=0)
        coherence = _disk_coherence_matrix(
            positions=positions,
            base=base,
            diameters=diameters,
            wavelength_m=wavelength_m,
            stellar_radius_mas=float(stellar_radius_rad) * _MAS_PER_RAD,
            n_radial=n_radial,
            n_pa=n_pa,
            subaperture_shape=subaperture_shape,
            sector_bisectors=sector_bisectors,
            sector_design_wavelength_m=sector_design_wavelength_m,
            acceptance=acceptance,
        )
        return disk_coherence_rows(coherence, total_power=total_power)

    if disk_weighting != "equalized":
        raise ValueError(
            f"disk_weighting must be 'equalized' or 'physical', got {disk_weighting!r}."
        )

    taylor_rows = _disk_taylor_rows(
        positions=positions,
        on_axis=on_axis,
        on_axis_norm=on_axis_norm,
        kernel_order=kernel_order,
    )
    rows: list[NDArray[np.complex128]] = [on_axis, *taylor_rows]

    if stellar_radius_rad > 0.0 and n_rings > 0 and n_azimuths > 0:
        for ring_index in range(n_rings):
            radius = stellar_radius_rad * (ring_index + 1) / n_rings
            circ_amplitudes = (
                base
                * np.asarray(
                    angular_coupling_amplitude(radius, diameters, wavelength_m),
                    dtype=np.float64,
                )
                if subaperture_shape != "sector" and acceptance is None
                else None
            )
            for azimuth_index in range(n_azimuths):
                angle = _TWO_PI * azimuth_index / n_azimuths
                if subaperture_shape == "sector" and sector_bisectors is not None:
                    amplitudes = base * np.asarray(
                        keck_sector_angular_coupling_amplitude(
                            radius,
                            wavelength_m,
                            position_angle_rad=angle,
                            bisector_angle_rad=sector_bisectors,
                            return_complex=True,
                            design_wavelength_m=sector_design_wavelength_m,
                        ),
                        dtype=np.complex128,
                    )
                elif acceptance is not None:
                    amplitudes = base * acceptance.star_amplitude(
                        radius * np.sin(angle), radius * np.cos(angle), diameters, wavelength_m
                    )
                else:
                    amplitudes = circ_amplitudes
                alpha = radius * np.sin(angle)
                beta = radius * np.cos(angle)
                opd_m = positions[:, 0] * alpha + positions[:, 1] * beta
                phase = _TWO_PI * opd_m / wavelength_m
                sample = amplitudes * np.exp(1j * phase)
                for part in (sample.real, sample.imag):
                    norm = float(np.linalg.norm(part))
                    if norm > 0.0:
                        rows.append(
                            (part * (on_axis_norm / norm)).astype(np.complex128)
                        )

    return np.stack(rows, axis=0)


# One cell's characterization stages evaluate about 520 (diameter, wavelength)
# matrices each, plus refinements; 4096 entries of 24 x 24 complex128 (9 kB)
# hold them all in about 40 MB, so the spectro and curve stages share them.
@lru_cache(maxsize=4096)
def _disk_leak_coherence_matrix_cached(
    positions_bytes: bytes,
    positions_shape: tuple[int, int],
    base_bytes: bytes,
    diameters_bytes: bytes,
    wavelength_m: float,
    stellar_radius_mas: float,
    n_radial: int,
    n_pa: int,
    subaperture_shape: Literal["circle", "sector"],
    bisectors_bytes: bytes | None,
    sector_design_wavelength_m: float | None = None,
    acceptance: ModeAcceptance | None = None,
) -> NDArray[np.complex128]:
    """Cached ``(M, M)`` Hermitian coherence matrix for ``spectro_disk_leak``.

    Independent of the chip unitary and port selection, so repeated anchor,
    arm, and delay-state evaluations reuse the pupil coupling integral.
    """

    positions = np.frombuffer(positions_bytes, dtype=np.float64).reshape(positions_shape)
    base = np.frombuffer(base_bytes, dtype=np.float64)
    diameters = np.frombuffer(diameters_bytes, dtype=np.float64)
    total_power = float(np.sum(base * base))

    radius_rad = np.linspace(0.0, stellar_radius_mas, n_radial) / _MAS_PER_RAD
    trap_w = np.full(n_radial, 1.0 / (n_radial - 1), dtype=np.float64)
    trap_w[0] *= 0.5
    trap_w[-1] *= 0.5
    # Uniform disk: area weight 2 r dr / R^2 on the radial trapezoid.
    radial_weights = 2.0 * np.linspace(0.0, 1.0, n_radial) * trap_w
    pa_grid = np.linspace(0.0, _TWO_PI, n_pa, endpoint=False)

    # Coupling amplitudes, (n_radial, n_pa or 1, n_modes).
    if subaperture_shape == "sector" and bisectors_bytes is not None:
        # One batched overlap call per unique sector orientation set: the
        # sector routine vectorizes over radius, angle, and orientation.
        unique_bis, inverse = np.unique(
            np.frombuffer(bisectors_bytes, dtype=np.float64), return_inverse=True
        )
        sector = np.asarray(
            keck_sector_angular_coupling_amplitude(
                radius_rad[:, np.newaxis, np.newaxis],
                wavelength_m,
                position_angle_rad=pa_grid[np.newaxis, :, np.newaxis],
                bisector_angle_rad=unique_bis[np.newaxis, np.newaxis, :],
                return_complex=True,
                design_wavelength_m=sector_design_wavelength_m,
            ),
            dtype=np.complex128,
        )
        amplitudes = base * sector[:, :, inverse]
    elif acceptance is not None:
        amplitudes = base * acceptance.star_amplitude(
            radius_rad[:, np.newaxis] * np.sin(pa_grid)[np.newaxis, :],
            radius_rad[:, np.newaxis] * np.cos(pa_grid)[np.newaxis, :],
            diameters,
            wavelength_m,
        )
    else:
        amplitudes = (
            base
            * np.asarray(
                angular_coupling_amplitude(
                    radius_rad[:, np.newaxis], diameters[np.newaxis, :], wavelength_m
                ),
                dtype=np.float64,
            )
        )[:, np.newaxis, :]
    opd_m = radius_rad[:, np.newaxis, np.newaxis] * (
        np.sin(pa_grid)[np.newaxis, :, np.newaxis] * positions[np.newaxis, np.newaxis, :, 0]
        + np.cos(pa_grid)[np.newaxis, :, np.newaxis] * positions[np.newaxis, np.newaxis, :, 1]
    )
    fields = amplitudes * np.exp(1j * (_TWO_PI / wavelength_m) * opd_m)
    weights = radial_weights[:, np.newaxis, np.newaxis] / (float(n_pa) * total_power)
    coherence = np.einsum("rpm,rpn->mn", weights * fields, fields.conj())

    coherence.setflags(write=False)
    return coherence


def spectro_disk_leak(
    *,
    unitary: NDArray[np.complex128],
    positions_m: NDArray[np.float64],
    base_amplitudes: NDArray[np.float64],
    spectro_port_indices: NDArray[np.intp] | Sequence[int],
    wavelength_m: float,
    sub_diameters_m: NDArray[np.float64],
    stellar_radius_mas: float,
    n_radial: int = 21,
    n_pa: int = 16,
    subaperture_shape: Literal["circle", "sector"] = "circle",
    sector_bisector_angles_rad: NDArray[np.float64] | Sequence[float] | None = None,
    sector_design_wavelength_m: float | None = None,
    acceptance: ModeAcceptance | None = None,
) -> float:
    """Return PA-averaged disk leakage fraction into spectro ports."""

    if stellar_radius_mas <= 0.0:
        return 0.0
    positions = np.asarray(positions_m, dtype=np.float64)
    base = np.asarray(base_amplitudes, dtype=np.float64)
    diameters = np.asarray(sub_diameters_m, dtype=np.float64)
    spectro_idx = np.asarray(spectro_port_indices, dtype=np.intp)
    total_power = float(np.sum(base * base))
    if total_power <= 0.0:
        raise ValueError("base_amplitudes have zero total power.")

    coherence = _disk_coherence_matrix(
        positions=positions,
        base=base,
        diameters=diameters,
        wavelength_m=wavelength_m,
        stellar_radius_mas=stellar_radius_mas,
        n_radial=n_radial,
        n_pa=n_pa,
        subaperture_shape=subaperture_shape,
        sector_bisectors=(
            _resolve_sector_bisectors(base.size, sector_bisector_angles_rad)
            if subaperture_shape == "sector"
            else None
        ),
        sector_design_wavelength_m=sector_design_wavelength_m,
        acceptance=acceptance,
    )
    u_s = np.asarray(unitary, dtype=np.complex128)[spectro_idx, :]
    return float(np.einsum("sm,mn,sn->", u_s, coherence, u_s.conj()).real)


def _disk_coherence_matrix(
    *,
    positions: NDArray[np.float64],
    base: NDArray[np.float64],
    diameters: NDArray[np.float64],
    wavelength_m: float,
    stellar_radius_mas: float,
    n_radial: int,
    n_pa: int,
    subaperture_shape: Literal["circle", "sector"],
    sector_bisectors: NDArray[np.float64] | None,
    sector_design_wavelength_m: float | None,
    acceptance: ModeAcceptance | None = None,
) -> NDArray[np.complex128]:
    """Disk coherence ``C`` (normalized by ``sum(base^2)``) shared by the leak
    report and the physical optimizer rows, so both use one quadrature.

    Warns when either check fails. (1) The fringe-only aliasing bound
    (``disk_pa_aliasing_bound``) must be within ``_DISK_PA_ALIAS_TOL``; it
    is conservative and catches grids so coarse that both a grid and its
    refinement alias. (2) Refining either axis once (``2 n_radial - 1``
    nested radial nodes, ``2 n_pa`` angles) must change no port's leak by
    more than ``_DISK_QUAD_REL_TOL`` of that leak plus ``_DISK_PA_ALIAS_TOL``
    (``disk_quadrature_excess``); it measures the integrand, so it covers
    sector coupling harmonics and radial undersampling, which (1) misses.
    """

    if n_radial < 2 or n_pa < 1:
        raise ValueError("n_radial must be >= 2 and n_pa must be >= 1.")
    if float(np.sum(np.asarray(base, dtype=np.float64) ** 2)) <= 0.0:
        raise ValueError("base_amplitudes have zero total power.")
    key = _disk_cache_key(
        positions=positions,
        base=base,
        diameters=diameters,
        wavelength_m=wavelength_m,
        stellar_radius_mas=stellar_radius_mas,
        subaperture_shape=subaperture_shape,
        sector_bisectors=sector_bisectors,
        sector_design_wavelength_m=sector_design_wavelength_m,
        acceptance=acceptance,
    )
    args = key(int(n_radial), int(n_pa))
    coherence = _disk_leak_coherence_matrix_cached(*args)
    radial_excess, pa_excess, fringe_bound = _disk_quadrature_verdict(args)
    if radial_excess > 1.0 or pa_excess > 1.0 or fringe_bound > _DISK_PA_ALIAS_TOL:
        warnings.warn(
            f"Disk integral on {int(n_radial)} radial nodes x {int(n_pa)} position "
            "angles may not have converged: the fringe aliasing bound is "
            f"{fringe_bound:.2g} (limit {_DISK_PA_ALIAS_TOL:g}), and one refinement "
            f"changes a port's leak by {radial_excess:.2g}x (radial) and "
            f"{pa_excess:.2g}x (angles) the tolerance {_DISK_QUAD_REL_TOL:g} "
            f"relative + {_DISK_PA_ALIAS_TOL:g}. Raise disk_integral_n_radial / "
            "disk_integral_n_pa (disk_pa_aliasing_bound, then "
            "disk_quadrature_for_tolerance, at every wavelength).",
            UserWarning,
            stacklevel=3,
        )
    return coherence


def _disk_cache_key(
    *,
    positions: NDArray[np.float64],
    base: NDArray[np.float64],
    diameters: NDArray[np.float64],
    wavelength_m: float,
    stellar_radius_mas: float,
    subaperture_shape: Literal["circle", "sector"],
    sector_bisectors: NDArray[np.float64] | None,
    sector_design_wavelength_m: float | None,
    acceptance: ModeAcceptance | None = None,
):
    """Hashable arguments of ``_disk_leak_coherence_matrix_cached`` for a grid."""

    positions = np.ascontiguousarray(positions, dtype=np.float64)
    fixed = (
        positions.tobytes(),
        (int(positions.shape[0]), int(positions.shape[1])),
        np.ascontiguousarray(base, dtype=np.float64).tobytes(),
        np.ascontiguousarray(diameters, dtype=np.float64).tobytes(),
        float(wavelength_m),
        float(stellar_radius_mas),
    )
    tail = (
        subaperture_shape,
        None
        if sector_bisectors is None
        else np.ascontiguousarray(sector_bisectors, dtype=np.float64).tobytes(),
        None if sector_design_wavelength_m is None else float(sector_design_wavelength_m),
        acceptance,
    )
    return lambda n_radial, n_pa: (*fixed, int(n_radial), int(n_pa), *tail)


def _disk_quadrature_excesses(key, n_radial: int, n_pa: int) -> tuple[float, float]:
    radial_excess, pa_excess, _ = _disk_quadrature_verdict(key(n_radial, n_pa))
    return radial_excess, pa_excess


@lru_cache(maxsize=4096)
def _disk_quadrature_verdict(args: tuple) -> tuple[float, float, float]:
    """Radial and angle refinement excesses and the fringe aliasing bound for
    one ``_disk_leak_coherence_matrix_cached`` argument tuple, cached beside
    the matrices so warm lookups do not repeat the eigenvalue checks."""

    fixed, (n_radial, n_pa), tail = args[:6], args[6:8], args[8:]
    coarse = _disk_leak_coherence_matrix_cached(*args)
    positions_xy = np.frombuffer(fixed[0], dtype=np.float64).reshape(fixed[1])[:, :2]
    baselines = positions_xy[:, np.newaxis, :] - positions_xy[np.newaxis, :, :]
    return (
        disk_quadrature_excess(
            coarse, _disk_leak_coherence_matrix_cached(*fixed, 2 * n_radial - 1, n_pa, *tail)
        ),
        disk_quadrature_excess(
            coarse, _disk_leak_coherence_matrix_cached(*fixed, n_radial, 2 * n_pa, *tail)
        ),
        disk_pa_aliasing_bound(
            n_pa=n_pa,
            max_baseline_m=float(np.max(np.hypot(baselines[..., 0], baselines[..., 1]))),
            stellar_radius_rad=float(fixed[5]) / _MAS_PER_RAD,
            wavelength_m=float(fixed[4]),
            n_modes=int(positions_xy.shape[0]),
        ),
    )


def disk_quadrature_excess(
    coarse: NDArray[np.complex128],
    fine: NDArray[np.complex128],
    *,
    rel_tol: float | None = None,
    abs_tol: float | None = None,
) -> float:
    """How far a coarse disk coherence is from a refined one, in tolerance units.

    Returns the smallest ``s`` with ``|u (fine - coarse) u^H| <= s (rel_tol u
    fine u^H + abs_tol |u|^2)`` for every output row ``u``: the largest
    eigenvalue magnitude of ``W^-1/2 (fine - coarse) W^-1/2`` with ``W =
    rel_tol fine + abs_tol I``. ``s <= 1`` means no port's leak moves by more
    than the tolerance under the refinement, whatever the chip; a nulled port
    is held to the relative term, not to the bright ports' scale. Defaults:
    ``_DISK_QUAD_REL_TOL`` and ``_DISK_PA_ALIAS_TOL``.

    One refinement from an already aliased grid can pass falsely: both
    integrals miss the same harmonics and differ by little. A 38 mas disk on
    a 90 m Hadamard pair at 1.2 um reads 0.4505 at 16 angles and 0.4731 at
    32, a 4.8% step, against a converged 0.499. Use it after
    ``disk_pa_aliasing_bound`` has set the angle count, at every wavelength.
    """

    rel = _DISK_QUAD_REL_TOL if rel_tol is None else float(rel_tol)
    tol = _DISK_PA_ALIAS_TOL if abs_tol is None else float(abs_tol)
    f = np.asarray(fine, dtype=np.complex128)
    f = 0.5 * (f + f.conj().T)
    lam, vecs = np.linalg.eigh(rel * f + tol * np.eye(f.shape[0]))
    w_inv_sqrt = (vecs / np.sqrt(np.maximum(lam, tol))) @ vecs.conj().T
    d = f - np.asarray(coarse, dtype=np.complex128)
    d = 0.5 * (d + d.conj().T)
    return float(np.max(np.abs(np.linalg.eigvalsh(w_inv_sqrt @ d @ w_inv_sqrt))))


def disk_quadrature_for_tolerance(
    *,
    positions_m: NDArray[np.float64],
    base_amplitudes: NDArray[np.float64],
    wavelength_m: float,
    sub_diameters_m: NDArray[np.float64],
    stellar_radius_mas: float,
    n_radial: int = 21,
    n_pa: int = 16,
    subaperture_shape: Literal["circle", "sector"] = "circle",
    sector_bisector_angles_rad: NDArray[np.float64] | Sequence[float] | None = None,
    sector_design_wavelength_m: float | None = None,
    max_refinements: int = 8,
    acceptance: ModeAcceptance | None = None,
) -> tuple[int, int]:
    """Smallest ``(n_radial, n_pa)`` reached from the given grid, by refining
    the failing axis (``2 n_radial - 1`` or ``2 n_pa``), whose next refinement
    changes no port's disk leak by more than the tolerance
    (``disk_quadrature_excess``). Raises if ``max_refinements`` is not enough.

    Start from an angle count that already meets ``disk_pa_aliasing_bound``:
    from an aliased grid one refinement step can pass falsely (see
    ``disk_quadrature_excess``). Run it at every wavelength in use, not only
    the shortest: harmonic content does not shrink monotonically with
    wavelength (a 29 mas disk at 16 angles passed at 1.20 um and failed at
    1.25 um)."""

    base = np.asarray(base_amplitudes, dtype=np.float64)
    key = _disk_cache_key(
        positions=np.asarray(positions_m, dtype=np.float64),
        base=base,
        diameters=np.asarray(sub_diameters_m, dtype=np.float64),
        wavelength_m=wavelength_m,
        stellar_radius_mas=stellar_radius_mas,
        subaperture_shape=subaperture_shape,
        sector_bisectors=(
            _resolve_sector_bisectors(base.size, sector_bisector_angles_rad)
            if subaperture_shape == "sector"
            else None
        ),
        sector_design_wavelength_m=sector_design_wavelength_m,
        acceptance=acceptance,
    )
    n_r, n_p = int(n_radial), int(n_pa)
    if stellar_radius_mas <= 0.0:
        return n_r, n_p
    for refinement in range(int(max_refinements) + 1):
        radial_excess, pa_excess = _disk_quadrature_excesses(key, n_r, n_p)
        if radial_excess <= 1.0 and pa_excess <= 1.0:
            return n_r, n_p
        if refinement == int(max_refinements):
            break
        if radial_excess > 1.0:
            n_r = 2 * n_r - 1
        if pa_excess > 1.0:
            n_p = 2 * n_p
    raise ValueError(
        f"disk quadrature did not converge within {max_refinements} refinements "
        f"(reached {n_r} radial nodes x {n_p} angles)."
    )


def disk_pa_aliasing_bound(
    *,
    n_pa: int,
    max_baseline_m: float,
    stellar_radius_rad: float,
    wavelength_m: float,
    n_modes: int,
) -> float:
    """Upper bound on the PA-trapezoid aliasing error of a disk leak fraction.

    At radius ``r`` one output port's leak is ``sum_mn c_m conj(c_n)
    exp(i x_mn cos(theta - theta_mn))`` with ``x_mn = 2 pi r |b_mn| / lambda``
    and ``sum_m |c_m|^2 <= 1``. By Jacobi-Anger its position-angle harmonic
    ``q`` has amplitude ``<= sum_mn |c_m c_n| |J_q(x_mn)|``, and an
    ``n_pa``-angle trapezoid folds every harmonic ``q = j n_pa`` (``j >= 1``,
    both signs) onto the mean. With ``(sum |c_m|)^2 <= n_modes`` and
    ``|J_q(x)|`` increasing in ``x`` for ``x < q``, the error per port is at
    most ``2 n_modes sum_j B(j n_pa)``, where ``B(q) = J_q(x_max)`` for
    ``q > x_max`` and ``1`` otherwise, ``x_max`` from the longest baseline
    and the disk edge. This covers circular subapertures only: sector
    subapertures add position-angle harmonics through their coupling
    amplitude (co-located sector centers give a zero baseline yet an
    angle-dependent integrand), which this bound does not see. Use
    ``disk_quadrature_for_tolerance`` for sectors and for radial sampling.
    """

    n = int(n_pa)
    if n < 1:
        raise ValueError("n_pa must be >= 1.")
    x_max = _TWO_PI * float(max_baseline_m) * float(stellar_radius_rad) / float(wavelength_m)
    if not np.isfinite(x_max):
        return float("inf")
    total = 0.0
    q = n
    while True:
        term = 1.0 if q <= x_max else abs(float(jv(q, x_max)))
        total += term
        if q > x_max and term < 1.0e-30:
            break
        q += n
    return 2.0 * int(n_modes) * total


def disk_coherence_rows(
    coherence: NDArray[np.complex128],
    *,
    total_power: float,
) -> NDArray[np.complex128]:
    """Rows ``r_k`` with ``sum_k r_k[m] conj(r_k[n]) == total_power * C[m, n]``.

    From ``C = V diag(lam) V^H``, ``r_k = sqrt(total_power * lam_k) V[:, k]``,
    so the optimizer's stacked spectro leak ``sum_k |u . r_k|^2 / total_power``
    equals the quadratic form ``u C u^H``. Eigenmodes with ``lam_k <=
    _DISK_EIGEN_TOL`` are dropped: a square root would turn roundoff-scale
    power into field amplitude, and coherent copies of one input (a 1:2 mode
    splitter) would then look like independent modes and hide the exact
    nullspace. Dropping them changes ``u C u^H`` by at most
    ``_DISK_EIGEN_TOL`` for any unit row ``u``. Rows come in order of
    decreasing power.
    """

    c = np.asarray(coherence, dtype=np.complex128)
    lam, vecs = np.linalg.eigh(0.5 * (c + c.conj().T))
    lam, vecs = lam[::-1], vecs[:, ::-1]
    keep = lam > _DISK_EIGEN_TOL
    scale = np.sqrt(float(total_power) * lam[keep])
    return np.ascontiguousarray((vecs[:, keep] * scale[np.newaxis, :]).T)


def spectro_disk_leak_from_stack(
    *,
    u_stack: NDArray[np.complex128],
    positions_m: NDArray[np.float64],
    base_amplitudes: NDArray[np.float64],
    spectro_port_indices: NDArray[np.intp] | Sequence[int],
    wavelengths_m: Sequence[float],
    sub_diameters_m: NDArray[np.float64],
    stellar_radius_mas: float,
    n_radial: int = 21,
    n_pa: int = 16,
    subaperture_shape: Literal["circle", "sector"] = "circle",
    sector_bisector_angles_rad: NDArray[np.float64] | Sequence[float] | None = None,
    sector_design_wavelength_m: float | None = None,
    acceptance: ModeAcceptance | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """Return spectro disk leakage for an already deployed chromatic stack."""

    wavelengths = np.asarray(wavelengths_m, dtype=np.float64)
    stack = np.asarray(u_stack, dtype=np.complex128)
    if stack.shape != (base_amplitudes.size, base_amplitudes.size, wavelengths.size):
        raise ValueError("u_stack shape does not match wavelength grid.")
    leak_per_wl = np.empty(wavelengths.size, dtype=np.float64)
    for index, wavelength_m in enumerate(wavelengths):
        leak_per_wl[index] = spectro_disk_leak(
            unitary=stack[:, :, index],
            positions_m=positions_m,
            base_amplitudes=base_amplitudes,
            spectro_port_indices=spectro_port_indices,
            wavelength_m=float(wavelength_m),
            sub_diameters_m=sub_diameters_m,
            stellar_radius_mas=stellar_radius_mas,
            n_radial=n_radial,
            n_pa=n_pa,
            subaperture_shape=subaperture_shape,
            sector_bisector_angles_rad=sector_bisector_angles_rad,
            sector_design_wavelength_m=sector_design_wavelength_m,
            acceptance=acceptance,
        )
    return float(np.mean(leak_per_wl)), leak_per_wl


def mode_piston_opd_covariance_m2(
    *,
    n_modes: int,
    opd_rms_per_sub_m: float | NDArray[np.float64] = 0.0,
    opd_covariance_m2: NDArray[np.float64] | None = None,
    mode_group_indices: NDArray[np.intp] | None = None,
) -> NDArray[np.float64]:
    """Per-chip-mode piston OPD covariance drawn by :func:`realized_null_depth_mc`.

    Expands the realized-null MC's piston inputs to an ``(M, M)`` covariance
    in m^2: an explicit covariance wins (expanded from groups to modes when
    ``mode_group_indices`` is set); otherwise independent per-mode or
    per-group RMS values, with modes of one group fully correlated.
    """

    groups = _validate_mode_group_indices(mode_group_indices, n_modes=n_modes)
    covariance = _validate_piston_covariance(
        opd_covariance_m2, n_modes=n_modes, group_indices=groups,
    )
    if covariance is not None:
        matrix, cov_groups = covariance
        return matrix if cov_groups is None else matrix[np.ix_(cov_groups, cov_groups)]
    sigma, sigma_groups = _sigma_for_mode_or_group(
        opd_rms_per_sub_m,
        n_modes=n_modes,
        group_indices=groups,
        name="ao_piston_opd_rms_per_sub_m",
    )
    if sigma_groups is None:
        return np.diag(sigma**2)
    same_group = sigma_groups[:, None] == sigma_groups[None, :]
    return np.where(same_group, sigma[sigma_groups][:, None] ** 2, 0.0)


def piston_averaged_port_power(
    *,
    unitary: NDArray[np.complex128],
    field: NDArray[np.complex128],
    port_indices: NDArray[np.intp] | Sequence[int],
    phase_covariance_rad2: NDArray[np.float64],
) -> float:
    """Expected output power ``E sum_s |U_s (X * exp(i phi))|^2`` over Gaussian phase.

    For zero-mean jointly Gaussian input phases ``phi`` with covariance
    ``Sigma``, ``E exp(i(phi_m - phi_n)) = exp(-(Sigma_mm + Sigma_nn -
    2 Sigma_mn) / 2)`` (the Gaussian characteristic function), so the
    expectation is ``sum_s a_s^T G conj(a_s)`` with ``a_s = U_s * X``.
    Piston scatters a planet's coherent output between ports the same way
    it scatters starlight into the null.
    """

    rows = np.asarray(unitary, dtype=np.complex128)[np.asarray(port_indices, dtype=np.intp)]
    amplitudes = rows * np.asarray(field, dtype=np.complex128)[None, :]
    cov = np.asarray(phase_covariance_rad2, dtype=np.float64)
    var = np.diag(cov)
    coherence = np.exp(-0.5 * (var[:, None] + var[None, :] - 2.0 * cov))
    return float(np.real(np.einsum("sm,mn,sn->", amplitudes, coherence, amplitudes.conj())))


def optimize_characterization(
    *,
    stellar_field: NDArray[np.complex128],
    planet_field: NDArray[np.complex128],
    n_modes: int,
    dark_port_indices: NDArray[np.intp] | Sequence[int],
    spectro_port_indices: NDArray[np.intp] | Sequence[int],
    bright_port_indices: NDArray[np.intp] | Sequence[int] | None = None,
    null_floor: float = 1.0e-6,
    n_restarts: int = 5,
    seed: int | None = None,
    max_iter: int = 1000,
    throughput_weight: float = 1.0,
    bright_weight: float = 1.0,
    snr_proxy_weight: float = 0.0,
    initial_params: Sequence[NDArray[np.float64] | Sequence[float]] = (),
    wl_design_m: float | None = None,
    wavelengths_m: Sequence[float] | None = None,
    stellar_fields_per_wl: Sequence[NDArray[np.complex128]] | None = None,
    planet_fields_per_wl: Sequence[NDArray[np.complex128]] | None = None,
    stellar_weights_per_wl: Sequence[float] | None = None,
    planet_weights_per_wl: Sequence[float] | None = None,
    deployment_wavelengths_m: Sequence[float] | None = None,
    selection_wavelengths_m: Sequence[float] | None = None,
    selection_stellar_fields_per_wl: Sequence[NDArray[np.complex128]] | None = None,
    selection_planet_fields_per_wl: Sequence[NDArray[np.complex128]] | None = None,
    selection_stellar_weights_per_wl: Sequence[float] | None = None,
    selection_planet_weights_per_wl: Sequence[float] | None = None,
    dac_bits: int | None = None,
    backend: str = "auto",
    tracker_piston_basis: NDArray[np.float64] | None = None,
    tracker_field: NDArray[np.complex128] | None = None,
    tracker_wavelength_m: float | None = None,
    tracker_observability_weight: float = 0.0,
    tracker_observability_min_singular_per_nm: float = 1.0e-3,
    tracker_observability_crlb_weight: float = 0.0,
    tracker_observability_crlb_target_nm: float = 100.0,
    tracker_observability_crlb_constraint_nm: float | None = None,
    tracker_observability_eps: float = 1.0e-12,
    tracker_source: TrackerSource | None = None,
    preserve_bright_rows: bool = False,
    enforce_null_constraint: bool = True,
    n_workers: int = 1,
    compile_objective: bool = False,
    chromaticity: PhysicalMZIChromaticity | None = None,
    stellar_reference_power: float | None = None,
) -> CharacterizationResult:
    """Optimize a known-position spectro-port chip solution.

    When ``dac_bits`` is set, the best continuous solution is quantized
    onto the DAC grid before the returned ``params`` and metrics are
    computed, so the reported throughput/null depth correspond to the
    deployed quantized chip rather than the unconstrained optimizer
    output.

    ``backend`` selects the optimization driver:
      * ``"scipy"`` — SLSQP with 2-point finite-difference Jacobians
        (numpy only, no extras required).
      * ``"torch"`` — SLSQP with torch-autograd Jacobians.
        Upstream canonical detection-chip params are fitted into the
        torch-native mesh layout before retuning.
      * ``"auto"`` — use ``"torch"`` when torch is importable; otherwise
        ``"scipy"``.

    Broadband optimization uses photon-weighted mean leakage/throughput when
    ``*_weights_per_wl`` are provided. Tracker observability is evaluated as a
    design-wavelength regularizer or constraint on ``tracker_field``, or, when
    ``tracker_source`` is given (torch only), exactly as the detection chip
    optimizer evaluates it: on that source's fields or disk rows, in its
    spectral channels, with the chip's chromatic unitary at each wavelength,
    and on the worst delay state. ``tracker_field`` and
    ``tracker_wavelength_m`` are then unused.

    When ``preserve_bright_rows`` is true with the torch backend, the physical
    fixed-phase optimizer relies on the tracker-observability terms to keep the
    bright-port piston-sensing subspace usable while retuning the deployed mesh;
    it may use either supplied initial params or fresh random starts. The exact
    row-copying implementation is retained only for the scipy fallback path.

    ``chromaticity`` evaluates every off-design wavelength with the
    balanced-MZI cell model; ``None`` keeps the legacy achromatic splitter.
    """

    if null_floor <= 0.0:
        raise ValueError("null_floor must be positive.")
    if n_restarts < 1 and not initial_params:
        raise ValueError("n_restarts must be >= 1 when initial_params is empty.")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1.")
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1.")
    if backend not in ("auto", "scipy", "torch"):
        raise ValueError(f"backend must be 'auto', 'scipy', or 'torch'; got {backend!r}.")
    if tracker_observability_weight < 0.0:
        raise ValueError("tracker_observability_weight must be non-negative.")
    if snr_proxy_weight < 0.0:
        raise ValueError("snr_proxy_weight must be non-negative.")
    if tracker_observability_min_singular_per_nm <= 0.0:
        raise ValueError("tracker_observability_min_singular_per_nm must be positive.")
    if tracker_observability_crlb_weight < 0.0:
        raise ValueError("tracker_observability_crlb_weight must be non-negative.")
    if tracker_observability_crlb_target_nm <= 0.0:
        raise ValueError("tracker_observability_crlb_target_nm must be positive.")
    if (
        tracker_observability_crlb_constraint_nm is not None
        and tracker_observability_crlb_constraint_nm <= 0.0
    ):
        raise ValueError(
            "tracker_observability_crlb_constraint_nm must be positive when set."
        )
    if tracker_observability_eps <= 0.0:
        raise ValueError("tracker_observability_eps must be positive.")

    tracker_active = (
        tracker_observability_weight > 0.0
        or tracker_observability_crlb_weight > 0.0
        or tracker_observability_crlb_constraint_nm is not None
    )
    if tracker_active:
        if tracker_piston_basis is None:
            raise ValueError(
                "tracker_piston_basis is required when characterization tracker "
                "observability regularization is enabled."
            )
    if tracker_active and tracker_source is None:
        if tracker_wavelength_m is None:
            raise ValueError(
                "tracker_wavelength_m is required when characterization tracker "
                "observability regularization is enabled."
            )
        if tracker_wavelength_m <= 0.0:
            raise ValueError("tracker_wavelength_m must be positive.")
        if tracker_field is None:
            # No row of the stellar field is reliably the on-axis star: a
            # physical disk stack holds coherence eigenmodes, and even a
            # one-row stack can be an off-axis disk mode.
            raise ValueError(
                "tracker_field is required when tracker observability is enabled."
            )

    spectro_idx = np.asarray(spectro_port_indices, dtype=np.intp)
    dark_idx = np.asarray(dark_port_indices, dtype=np.intp)
    if bright_port_indices is None:
        null_ports = set(dark_idx.tolist()) | set(spectro_idx.tolist())
        bright_idx = np.array(
            [i for i in range(n_modes) if i not in null_ports],
            dtype=np.intp,
        )
    else:
        bright_idx = np.asarray(bright_port_indices, dtype=np.intp)
    if tracker_active and bright_idx.size == 0:
        raise ValueError("A tracker observability term needs at least one bright port.")

    broadband_mode = (
        wl_design_m is not None
        and wavelengths_m is not None
        and stellar_fields_per_wl is not None
        and planet_fields_per_wl is not None
    )

    use_torch = backend == "torch"
    if backend == "auto":
        try:
            import torch  # noqa: F401, PLC0415
            use_torch = True
        except ImportError:
            use_torch = False

    if tracker_active and tracker_source is not None and not use_torch:
        raise ValueError(
            "The tracker observability term on a resolved star or in several "
            "spectral channels (tracker_source) is implemented for the torch "
            "backend only; set backend = 'torch' or keep the on-axis, one "
            "channel term."
        )

    if preserve_bright_rows and not use_torch:
        if not initial_params:
            raise ValueError("preserve_bright_rows requires initial_params.")
        return _optimize_preserving_bright_rows(
            stellar_field=stellar_field,
            planet_field=planet_field,
            n_modes=n_modes,
            dark_idx=dark_idx,
            spectro_idx=spectro_idx,
            bright_idx=bright_idx,
            null_floor=null_floor,
            n_restarts=n_restarts,
            seed=seed,
            max_iter=max_iter,
            throughput_weight=throughput_weight,
            snr_proxy_weight=snr_proxy_weight,
            initial_params=np.asarray(initial_params[0], dtype=np.float64),
            wl_design_m=wl_design_m,
            wavelengths_m=wavelengths_m,
            stellar_fields_per_wl=stellar_fields_per_wl,
            planet_fields_per_wl=planet_fields_per_wl,
            stellar_weights_per_wl=stellar_weights_per_wl,
            planet_weights_per_wl=planet_weights_per_wl,
            deployment_wavelengths_m=deployment_wavelengths_m,
            dac_bits=dac_bits,
            tracker_active=tracker_active,
            tracker_piston_basis=tracker_piston_basis,
            tracker_field=tracker_field,
            fallback_tracker_field=np.atleast_2d(
                np.asarray(stellar_field, dtype=np.complex128)
            )[0],
            tracker_wavelength_m=tracker_wavelength_m,
            tracker_observability_min_singular_per_nm=(
                tracker_observability_min_singular_per_nm
            ),
            tracker_observability_crlb_target_nm=tracker_observability_crlb_target_nm,
            tracker_observability_crlb_constraint_nm=(
                tracker_observability_crlb_constraint_nm
            ),
            tracker_observability_eps=tracker_observability_eps,
            chromaticity=chromaticity,
            stellar_reference_power=stellar_reference_power,
        )

    if use_torch:
        from nullsim.physics.characterization_torch import optimize_torch
        return optimize_torch(
            stellar_field=stellar_field,
            planet_field=planet_field,
            n_modes=n_modes,
            dark_idx=dark_idx,
            spectro_idx=spectro_idx,
            bright_idx=bright_idx,
            null_floor=null_floor,
            n_restarts=n_restarts,
            seed=seed,
            max_iter=max_iter,
            throughput_weight=throughput_weight,
            bright_weight=bright_weight,
            snr_proxy_weight=snr_proxy_weight,
            initial_params=initial_params,
            n_params=_n_params(n_modes),
            build_unitary_from_params=build_unitary_from_params,
            throughput_fn=_throughput,
            null_depth_fn=_null_depth,
            total_power_fn=_total_power,
            result_cls=CharacterizationResult,
            dac_bits=dac_bits,
            wl_design_m=wl_design_m,
            wavelengths_m=wavelengths_m,
            stellar_fields_per_wl=stellar_fields_per_wl,
            planet_fields_per_wl=planet_fields_per_wl,
            stellar_weights_per_wl=stellar_weights_per_wl,
            planet_weights_per_wl=planet_weights_per_wl,
            deployment_wavelengths_m=deployment_wavelengths_m,
            selection_wavelengths_m=selection_wavelengths_m,
            selection_stellar_fields_per_wl=selection_stellar_fields_per_wl,
            selection_planet_fields_per_wl=selection_planet_fields_per_wl,
            selection_stellar_weights_per_wl=selection_stellar_weights_per_wl,
            selection_planet_weights_per_wl=selection_planet_weights_per_wl,
            tracker_piston_basis=tracker_piston_basis,
            tracker_field=tracker_field,
            tracker_wavelength_m=tracker_wavelength_m,
            tracker_observability_weight=tracker_observability_weight,
            tracker_observability_min_singular_per_nm=(
                tracker_observability_min_singular_per_nm
            ),
            tracker_observability_crlb_weight=tracker_observability_crlb_weight,
            tracker_observability_crlb_target_nm=tracker_observability_crlb_target_nm,
            tracker_observability_crlb_constraint_nm=(
                tracker_observability_crlb_constraint_nm
            ),
            tracker_observability_eps=tracker_observability_eps,
            tracker_source=tracker_source if tracker_active else None,
            enforce_null_constraint=enforce_null_constraint,
            n_workers=n_workers,
            compile_objective=compile_objective,
            chromaticity=chromaticity,
            stellar_reference_power=stellar_reference_power,
        )
    star_fields = np.atleast_2d(np.asarray(stellar_field, dtype=np.complex128))
    planet_fields = np.atleast_2d(np.asarray(planet_field, dtype=np.complex128))
    ref_stellar_power = (
        float(stellar_reference_power)
        if stellar_reference_power is not None and float(stellar_reference_power) > 0.0
        else None
    )
    total_stellar = (
        ref_stellar_power
        if ref_stellar_power is not None
        else _total_power(star_fields, "stellar_field")
    )
    total_planet = _total_power(planet_fields, "planet_field")

    rng = np.random.default_rng(seed)

    if broadband_mode:
        wavelengths = np.asarray(wavelengths_m, dtype=np.float64)
        wl_scales, wl_kappas = _chromatic_factors(
            wavelengths, wl_design_m, chromaticity
        )
        star_fields_bb = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in stellar_fields_per_wl or ()
        ]
        planet_fields_bb = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in planet_fields_per_wl or ()
        ]
        if len(star_fields_bb) != wavelengths.size:
            raise ValueError("stellar_fields_per_wl length must match wavelengths_m.")
        if len(planet_fields_bb) != wavelengths.size:
            raise ValueError("planet_fields_per_wl length must match wavelengths_m.")
        total_stellar_bb = np.asarray(
            [
                ref_stellar_power
                if ref_stellar_power is not None
                else _total_power(field, "stellar_fields_per_wl")
                for field in star_fields_bb
            ],
            dtype=np.float64,
        )
        total_planet_bb = np.asarray(
            [_total_power(field, "planet_fields_per_wl") for field in planet_fields_bb],
            dtype=np.float64,
        )
        stellar_weights = _normalized_weights(
            stellar_weights_per_wl,
            wavelengths.size,
            name="stellar_weights_per_wl",
        )
        planet_weights = _normalized_weights(
            planet_weights_per_wl,
            wavelengths.size,
            name="planet_weights_per_wl",
        )

        def objective(x: NDArray[np.float64]) -> float:
            base = _throughput_objective_broadband(
                x, n_modes, planet_fields_bb, star_fields_bb, wl_scales,
                spectro_idx, bright_idx, total_planet_bb, total_stellar_bb,
                throughput_weight, bright_weight, snr_proxy_weight, null_floor,
                planet_weights, stellar_weights, wl_kappas,
            )
            return base + _tracker_observability_penalty_numpy(
                x,
                n_modes=n_modes,
                bright_idx=bright_idx,
                tracker_active=tracker_active,
                tracker_piston_basis=tracker_piston_basis,
                tracker_field=tracker_field,
                fallback_tracker_field=star_fields[0],
                tracker_wavelength_m=tracker_wavelength_m,
                tracker_observability_weight=tracker_observability_weight,
                tracker_observability_min_singular_per_nm=(
                    tracker_observability_min_singular_per_nm
                ),
                tracker_observability_crlb_weight=tracker_observability_crlb_weight,
                tracker_observability_crlb_target_nm=(
                    tracker_observability_crlb_target_nm
                ),
                tracker_observability_eps=tracker_observability_eps,
            )

        def constraint(x: NDArray[np.float64]) -> float:
            return _null_constraint_broadband(
                x, n_modes, star_fields_bb, wl_scales, spectro_idx,
                total_stellar_bb, stellar_weights, null_floor, wl_kappas,
            )

    else:

        def objective(x: NDArray[np.float64]) -> float:
            base = _throughput_objective(
                x, n_modes, planet_fields, star_fields, spectro_idx, bright_idx,
                total_planet, total_stellar, throughput_weight, bright_weight,
                snr_proxy_weight, null_floor,
            )
            return base + _tracker_observability_penalty_numpy(
                x,
                n_modes=n_modes,
                bright_idx=bright_idx,
                tracker_active=tracker_active,
                tracker_piston_basis=tracker_piston_basis,
                tracker_field=tracker_field,
                fallback_tracker_field=star_fields[0],
                tracker_wavelength_m=tracker_wavelength_m,
                tracker_observability_weight=tracker_observability_weight,
                tracker_observability_min_singular_per_nm=(
                    tracker_observability_min_singular_per_nm
                ),
                tracker_observability_crlb_weight=tracker_observability_crlb_weight,
                tracker_observability_crlb_target_nm=(
                    tracker_observability_crlb_target_nm
                ),
                tracker_observability_eps=tracker_observability_eps,
            )

        def constraint(x: NDArray[np.float64]) -> float:
            return _null_constraint(
                x, n_modes, star_fields, spectro_idx, total_stellar, null_floor,
            )

    feasibility_tol = 0.01 * null_floor
    selection_args = (
        selection_wavelengths_m,
        selection_stellar_fields_per_wl,
        selection_planet_fields_per_wl,
    )
    selection_mode = any(arg is not None for arg in selection_args)
    if selection_mode and not all(arg is not None for arg in selection_args):
        raise ValueError(
            "selection_wavelengths_m, selection_stellar_fields_per_wl, and "
            "selection_planet_fields_per_wl must be provided together."
        )
    if selection_mode and wl_design_m is None:
        raise ValueError("selection_wavelengths_m requires wl_design_m.")
    if selection_mode:
        selection_wavelengths = np.asarray(selection_wavelengths_m, dtype=np.float64)
        if (
            selection_wavelengths.ndim != 1
            or selection_wavelengths.size < 1
            or np.any(~np.isfinite(selection_wavelengths))
            or np.any(selection_wavelengths <= 0.0)
        ):
            raise ValueError("selection_wavelengths_m must be a positive 1-D array.")
        selection_wl_scales, selection_wl_kappas = _chromatic_factors(
            selection_wavelengths, wl_design_m, chromaticity
        )
        selection_star_fields = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in selection_stellar_fields_per_wl or ()
        ]
        selection_planet_fields = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in selection_planet_fields_per_wl or ()
        ]
        if len(selection_star_fields) != selection_wavelengths.size:
            raise ValueError(
                "selection_stellar_fields_per_wl length must match "
                "selection_wavelengths_m."
            )
        if len(selection_planet_fields) != selection_wavelengths.size:
            raise ValueError(
                "selection_planet_fields_per_wl length must match "
                "selection_wavelengths_m."
            )
        selection_total_stellar = np.asarray(
            [
                ref_stellar_power
                if ref_stellar_power is not None
                else _total_power(field, "selection_stellar_fields_per_wl")
                for field in selection_star_fields
            ],
            dtype=np.float64,
        )
        selection_total_planet = np.asarray(
            [
                _total_power(field, "selection_planet_fields_per_wl")
                for field in selection_planet_fields
            ],
            dtype=np.float64,
        )
        selection_stellar_weights = _normalized_weights(
            selection_stellar_weights_per_wl,
            selection_wavelengths.size,
            name="selection_stellar_weights_per_wl",
        )
        selection_planet_weights = _normalized_weights(
            selection_planet_weights_per_wl,
            selection_wavelengths.size,
            name="selection_planet_weights_per_wl",
        )
    else:
        selection_wl_scales = np.empty(0, dtype=np.float64)
        selection_wl_kappas = None
        selection_star_fields = []
        selection_planet_fields = []
        selection_total_stellar = np.empty(0, dtype=np.float64)
        selection_total_planet = np.empty(0, dtype=np.float64)
        selection_stellar_weights = np.empty(0, dtype=np.float64)
        selection_planet_weights = np.empty(0, dtype=np.float64)

    def science_score(x: NDArray[np.float64]) -> float:
        if not selection_mode:
            return 0.0
        throughput, leak = _weighted_science_metrics_broadband(
            x,
            n_modes=n_modes,
            planet_fields_per_wl=selection_planet_fields,
            stellar_fields_per_wl=selection_star_fields,
            wl_scales=selection_wl_scales,
            wl_kappas=selection_wl_kappas,
            spectro_idx=spectro_idx,
            total_planet_per_wl=selection_total_planet,
            total_stellar_per_wl=selection_total_stellar,
            planet_weights=selection_planet_weights,
            stellar_weights=selection_stellar_weights,
        )
        return _systematic_snr_proxy(throughput, leak, null_floor)

    def candidate_key(
        *,
        objective_value: float,
        constraint_margin: float,
        tracker_margin: float,
        science_score_value: float,
    ) -> tuple[int, float, float, float, float]:
        score = float(science_score_value) if np.isfinite(science_score_value) else 0.0
        null_ok = (
            (not enforce_null_constraint) or constraint_margin >= -feasibility_tol
        )
        tracker_ok = (
            tracker_observability_crlb_constraint_nm is None
            or tracker_margin >= -feasibility_tol
        )
        if null_ok and tracker_ok:
            return (0, 0.0, -score, float(objective_value), 0.0)
        null_viol = 0.0 if null_ok else max(0.0, float(-constraint_margin))
        tracker_viol = (
            0.0
            if tracker_ok
            else max(
                0.0,
                float(-tracker_margin)
                / max(float(tracker_observability_crlb_constraint_nm or 1.0), 1.0e-12),
            )
        )
        return (1, null_viol + tracker_viol, -score, float(objective_value), float(-constraint_margin))

    def tracker_constraint_vector(x: NDArray[np.float64]) -> NDArray[np.float64]:
        if tracker_observability_crlb_constraint_nm is None:
            return np.array([1.0], dtype=np.float64)
        crlbs = _tracker_observability_crlbs_per_state_numpy(
            x,
            n_modes=n_modes,
            bright_idx=bright_idx,
            tracker_piston_basis=tracker_piston_basis,
            tracker_field=tracker_field,
            fallback_tracker_field=star_fields[0],
            tracker_wavelength_m=tracker_wavelength_m,
            tracker_observability_eps=tracker_observability_eps,
        )
        bound = float(tracker_observability_crlb_constraint_nm)
        return np.asarray(
            [bound - c if np.isfinite(c) else -np.inf for c in crlbs],
            dtype=np.float64,
        )

    def tracker_constraint(x: NDArray[np.float64]) -> float:
        if tracker_observability_crlb_constraint_nm is None:
            return 1.0
        margins = tracker_constraint_vector(x)
        return float(np.min(margins))

    def _deployed_candidate(
        raw_x: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], float, float, float, float, bool]:
        eval_x = (
            np.mod(_quantize_phases(raw_x, dac_bits), _TWO_PI)
            if dac_bits is not None
            else raw_x
        )
        fun_val = float(objective(eval_x))
        null_m = float(constraint(eval_x))
        trk_m = float(tracker_constraint(eval_x))
        sci_val = float(science_score(eval_x))
        null_ok = (not enforce_null_constraint) or null_m >= -feasibility_tol
        trk_ok = (
            tracker_observability_crlb_constraint_nm is None
            or trk_m >= -feasibility_tol
        )
        return eval_x, fun_val, null_m, trk_m, sci_val, bool(null_ok and trk_ok)

    n_params = _n_params(n_modes)
    # Phases are rescaled off design, so moving one by 2*pi changes the
    # broadband chip. The deployed chip lives on the [0, 2*pi) branch (the
    # DAC grid wraps, and the numpy builders wrap by convention), so search
    # that branch: the optimized point is then the deployed point.
    phase_bounds = _phase_branch_bounds(n_params, dac_bits)
    phase_upper = phase_bounds[0][1]
    starting_points: list[NDArray[np.float64]] = [
        np.asarray(p, dtype=np.float64).copy() for p in initial_params
    ]
    for p in starting_points:
        if p.shape != (n_params,):
            raise ValueError(
                f"initial_params entries must have shape ({n_params},), got {p.shape}."
            )
    starting_points = [
        _deployed_start(p, dac_bits, phase_upper) for p in starting_points
    ]
    for _ in range(n_restarts):
        starting_points.append(rng.uniform(0.0, phase_upper, n_params))

    (
        best_params,
        best_objective,
        best_margin,
        best_tracker_margin,
        best_science_score,
        best_is_feasible,
    ) = _deployed_candidate(starting_points[0].copy())
    n_completed = 0
    n_feasible = 1 if best_is_feasible else 0
    best_key = candidate_key(
        objective_value=best_objective,
        constraint_margin=best_margin,
        tracker_margin=best_tracker_margin,
        science_score_value=best_science_score,
    )
    def tracker_constraint_slsqp_vector(x: NDArray[np.float64]) -> NDArray[np.float64]:
        # Finite surrogate for SLSQP finite-difference gradients; exact feasibility
        # still uses tracker_constraint (which returns -inf on rank deficiency).
        margins = tracker_constraint_vector(x)
        cap = -1.0e12 * max(float(tracker_observability_crlb_constraint_nm or 1.0), 1.0)
        return np.where(np.isfinite(margins), margins, cap)

    def tracker_constraint_slsqp(x: NDArray[np.float64]) -> float:
        return float(np.min(tracker_constraint_slsqp_vector(x)))

    constraints = []
    if enforce_null_constraint:
        constraints.append({"type": "ineq", "fun": constraint})
    if tracker_observability_crlb_constraint_nm is not None:
        n_tracker_states = _normalize_tracker_fields_3d(
            tracker_field, star_fields[0], n_modes
        ).shape[0]
        if n_tracker_states == 1:
            constraints.append({"type": "ineq", "fun": tracker_constraint_slsqp})
        else:
            constraints.append({"type": "ineq", "fun": tracker_constraint_slsqp_vector})
    for x0 in starting_points:
        result = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=phase_bounds,
            constraints=constraints,
            options={"maxiter": max_iter, "ftol": 1.0e-9},
        )
        n_completed += 1
        result_x_raw = np.asarray(result.x, dtype=np.float64)
        (
            result_x,
            result_fun,
            result_margin,
            result_tracker_margin,
            result_science_score,
            result_is_feasible,
        ) = _deployed_candidate(result_x_raw)
        if (
            not np.isfinite(result_fun)
            or not np.isfinite(result_margin)
            or not np.isfinite(result_science_score)
        ):
            continue
        if result_is_feasible:
            n_feasible += 1
        result_key = candidate_key(
            objective_value=result_fun,
            constraint_margin=result_margin,
            tracker_margin=result_tracker_margin,
            science_score_value=result_science_score,
        )
        if result_key < best_key:
            best_key = result_key
            best_objective = result_fun
            best_margin = result_margin
            best_tracker_margin = result_tracker_margin
            best_science_score = result_science_score
            best_params = result_x
            best_is_feasible = result_is_feasible

    has_active_constraints = (
        enforce_null_constraint or tracker_observability_crlb_constraint_nm is not None
    )

    unitary = build_unitary_from_params(best_params, n_modes)
    spectro_null = _null_depth(unitary, star_fields, spectro_idx, total_stellar)
    dark_null = _null_depth(unitary, star_fields, dark_idx, total_stellar)
    spectro_throughput = _throughput(unitary, planet_fields, spectro_idx)
    bright_fraction = _throughput(unitary, star_fields, bright_idx, total_stellar)
    (
        tracker_singular,
        tracker_crlb_rms_nm,
        tracker_loss,
        tracker_crlb_loss,
        tracker_per_state,
    ) = _tracker_observability_metrics_numpy(
        best_params,
        n_modes=n_modes,
        bright_idx=bright_idx,
        tracker_active=tracker_active,
        tracker_piston_basis=tracker_piston_basis,
        tracker_field=tracker_field,
        fallback_tracker_field=star_fields[0],
        tracker_wavelength_m=tracker_wavelength_m,
        tracker_observability_min_singular_per_nm=(
            tracker_observability_min_singular_per_nm
        ),
        tracker_observability_crlb_target_nm=tracker_observability_crlb_target_nm,
        tracker_observability_eps=tracker_observability_eps,
    )

    return CharacterizationResult(
        params=best_params,
        spectro_null_depth=float(spectro_null),
        dark_null_depth=float(dark_null),
        spectro_throughput=float(spectro_throughput),
        bright_stellar_fraction=float(bright_fraction),
        objective_value=float(best_objective),
        n_restarts_completed=n_completed,
        optimization_success=bool(
            (not has_active_constraints or (n_feasible > 0 and best_is_feasible))
        ),
        constraint_margin=float(best_margin),
        candidate_valid=bool(
            np.all(np.isfinite(best_params))
            and np.isfinite(best_objective)
            and np.isfinite(best_science_score)
            and (
                tracker_observability_crlb_constraint_nm is None
                or best_tracker_margin >= -feasibility_tol
            )
        ),
        tracker_singular_values_per_nm=tracker_singular,
        tracker_crlb_rms_nm=tracker_crlb_rms_nm,
        tracker_loss=tracker_loss,
        tracker_crlb_loss=tracker_crlb_loss,
        tracker_singular_values_per_nm_per_state=tracker_per_state,
    )


def _optimize_preserving_bright_rows(
    *,
    stellar_field: NDArray[np.complex128],
    planet_field: NDArray[np.complex128],
    n_modes: int,
    dark_idx: NDArray[np.intp],
    spectro_idx: NDArray[np.intp],
    bright_idx: NDArray[np.intp],
    null_floor: float,
    n_restarts: int,
    seed: int | None,
    max_iter: int,
    throughput_weight: float,
    snr_proxy_weight: float,
    initial_params: NDArray[np.float64],
    wl_design_m: float | None,
    wavelengths_m: Sequence[float] | None,
    stellar_fields_per_wl: Sequence[NDArray[np.complex128]] | None,
    planet_fields_per_wl: Sequence[NDArray[np.complex128]] | None,
    stellar_weights_per_wl: Sequence[float] | None,
    planet_weights_per_wl: Sequence[float] | None,
    deployment_wavelengths_m: Sequence[float] | None,
    dac_bits: int | None,
    tracker_active: bool,
    tracker_piston_basis: NDArray[np.float64] | None,
    tracker_field: NDArray[np.complex128] | None,
    fallback_tracker_field: NDArray[np.complex128],
    tracker_wavelength_m: float | None,
    tracker_observability_min_singular_per_nm: float,
    tracker_observability_crlb_target_nm: float,
    tracker_observability_crlb_constraint_nm: float | None,
    tracker_observability_eps: float,
    chromaticity: PhysicalMZIChromaticity | None = None,
    stellar_reference_power: float | None = None,
) -> CharacterizationResult:
    if spectro_idx.size != 1:
        raise ValueError("preserve_bright_rows currently supports one spectro port.")
    if initial_params.shape != (_n_params(n_modes),):
        raise ValueError(
            "preserve_bright_rows initial_params must have shape "
            f"({_n_params(n_modes)},), got {initial_params.shape}."
        )

    u0 = build_unitary_from_params(initial_params, n_modes)
    null_idx = np.concatenate((dark_idx, spectro_idx)).astype(np.intp, copy=False)
    if np.intersect1d(bright_idx, null_idx).size:
        raise ValueError("bright and dark/spectro ports must be disjoint.")
    null_rows_design = u0[null_idx, :]
    n_null_rows = int(null_idx.size)

    star_fields = np.atleast_2d(np.asarray(stellar_field, dtype=np.complex128))
    planet_fields = np.atleast_2d(np.asarray(planet_field, dtype=np.complex128))
    ref_stellar_power = (
        float(stellar_reference_power)
        if stellar_reference_power is not None and float(stellar_reference_power) > 0.0
        else None
    )
    total_stellar = (
        ref_stellar_power
        if ref_stellar_power is not None
        else _total_power(star_fields, "stellar_field")
    )
    total_planet = _total_power(planet_fields, "planet_field")

    broadband_mode = (
        wl_design_m is not None
        and wavelengths_m is not None
        and stellar_fields_per_wl is not None
        and planet_fields_per_wl is not None
    )
    if broadband_mode:
        wavelengths = np.asarray(wavelengths_m, dtype=np.float64)
        star_fields_bb = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in stellar_fields_per_wl or ()
        ]
        planet_fields_bb = [
            np.atleast_2d(np.asarray(field, dtype=np.complex128))
            for field in planet_fields_per_wl or ()
        ]
        if len(star_fields_bb) != wavelengths.size:
            raise ValueError("stellar_fields_per_wl length must match wavelengths_m.")
        if len(planet_fields_bb) != wavelengths.size:
            raise ValueError("planet_fields_per_wl length must match wavelengths_m.")
        total_stellar_bb = np.asarray(
            [
                ref_stellar_power
                if ref_stellar_power is not None
                else _total_power(field, "stellar_fields_per_wl")
                for field in star_fields_bb
            ],
            dtype=np.float64,
        )
        total_planet_bb = np.asarray(
            [_total_power(field, "planet_fields_per_wl") for field in planet_fields_bb],
            dtype=np.float64,
        )
        stellar_weights = _normalized_weights(
            stellar_weights_per_wl,
            wavelengths.size,
            name="stellar_weights_per_wl",
        )
        planet_weights = _normalized_weights(
            planet_weights_per_wl,
            wavelengths.size,
            name="planet_weights_per_wl",
        )
    else:
        star_fields_bb = [star_fields]
        planet_fields_bb = [planet_fields]
        total_stellar_bb = np.asarray([total_stellar], dtype=np.float64)
        total_planet_bb = np.asarray([total_planet], dtype=np.float64)
        stellar_weights = np.ones(1, dtype=np.float64)
        planet_weights = np.ones(1, dtype=np.float64)

    stack_wavelengths = _resolve_deployment_wavelengths(
        deployment_wavelengths_m=deployment_wavelengths_m,
        wavelengths_m=wavelengths_m,
        wl_design_m=wl_design_m,
    )
    stack_design_m = (
        float(wl_design_m)
        if wl_design_m is not None
        else float(stack_wavelengths[stack_wavelengths.size // 2])
    )
    if broadband_mode:
        constraint_wavelengths = wavelengths
        constraint_star_fields = star_fields_bb
        constraint_planet_fields = planet_fields_bb
        constraint_star_totals = total_stellar_bb
        constraint_planet_totals = total_planet_bb
        constraint_star_weights = stellar_weights
        constraint_planet_weights = planet_weights
    else:
        constraint_wavelengths = np.asarray([stack_design_m], dtype=np.float64)
        constraint_star_fields = [star_fields]
        constraint_planet_fields = [planet_fields]
        constraint_star_totals = np.asarray([total_stellar], dtype=np.float64)
        constraint_planet_totals = np.asarray([total_planet], dtype=np.float64)
        constraint_star_weights = np.ones(1, dtype=np.float64)
        constraint_planet_weights = np.ones(1, dtype=np.float64)

    def coeffs_from_x(x: NDArray[np.float64]) -> NDArray[np.complex128]:
        raw = np.asarray(x[:n_null_rows] + 1j * x[n_null_rows:], dtype=np.complex128)
        norm = float(np.linalg.norm(raw))
        if norm <= 0.0 or not np.isfinite(norm):
            return np.full(n_null_rows, np.nan + 1j * np.nan, dtype=np.complex128)
        return raw / norm

    def row_power_fraction(
        row: NDArray[np.complex128],
        fields: NDArray[np.complex128],
        total_power: float,
    ) -> float:
        output = np.atleast_2d(fields) @ row.T
        return float(np.sum(np.abs(output) ** 2) / total_power)

    def stack_port_power_fraction(
        stack: NDArray[np.complex128],
        fields_per_wl: Sequence[NDArray[np.complex128]],
        total_power_per_wl: NDArray[np.float64],
        weights_per_wl: NDArray[np.float64],
    ) -> float:
        if stack.shape[2] != len(fields_per_wl):
            raise ValueError("stack wavelength count must match field count.")
        weighted = 0.0
        for i, fields in enumerate(fields_per_wl):
            output = np.atleast_2d(fields) @ stack[spectro_idx, :, i].T
            weighted += float(weights_per_wl[i]) * (
                float(np.sum(np.abs(output) ** 2)) / float(total_power_per_wl[i])
            )
        return float(weighted)

    def deployed_params(x: NDArray[np.float64]) -> NDArray[np.float64] | None:
        """Phases of the chip a candidate rotation actually deploys.

        The rotated design-bin unitary is re-decomposed, so its phases (and
        hence its off-design response) are not those of the initial chip;
        they are placed on the deployed ``[0, 2 pi)`` branch and quantized.
        """

        coeffs = coeffs_from_x(x)
        if np.any(~np.isfinite(coeffs)):
            return None
        target_u = u0.copy()
        target_u[null_idx, :] = _row_rotation_with_last_row(coeffs) @ null_rows_design
        decomp = decompose_clements(target_u, atol=1.0e-5)
        params = np.mod(
            np.concatenate((decomp.theta, decomp.phi, decomp.alpha)).astype(np.float64),
            _TWO_PI,
        )
        if dac_bits is not None:
            params = np.mod(_quantize_phases(params, dac_bits), _TWO_PI)
        return params

    def deployed_score(params: NDArray[np.float64]) -> tuple[float, float]:
        """Objective and null margin of the deployed chip on the constraint grid."""

        stack = build_unitary_stack_from_params(
            params=params,
            n_modes=n_modes,
            wavelengths_m=constraint_wavelengths,
            wl_design_m=stack_design_m,
            dac_bits=None,
            chromaticity=chromaticity,
        )
        leak = stack_port_power_fraction(
            stack, constraint_star_fields, constraint_star_totals, constraint_star_weights,
        )
        throughput = stack_port_power_fraction(
            stack,
            constraint_planet_fields,
            constraint_planet_totals,
            constraint_planet_weights,
        )
        value = -float(throughput_weight) * throughput - float(
            snr_proxy_weight
        ) * _snr_proxy(throughput, leak, null_floor)
        return float(value), float(null_floor - leak)

    # The search below rotates the null rows of the deployed starting chip
    # (the identity rotation's decomposition), a cheap proxy that is exact at
    # the start; every candidate is then scored as the chip it deploys.
    existing_spectro = np.zeros(n_null_rows, dtype=np.complex128)
    existing_spectro[-1] = 1.0
    identity_x = np.concatenate((existing_spectro.real, existing_spectro.imag))
    identity_params = deployed_params(identity_x)
    assert identity_params is not None
    if broadband_mode:
        stack0 = build_unitary_stack_from_params(
            params=identity_params,
            n_modes=n_modes,
            wavelengths_m=wavelengths,
            wl_design_m=float(wl_design_m),
            dac_bits=None,
            chromaticity=chromaticity,
        )
        null_rows_per_wl = [stack0[null_idx, :, i] for i in range(wavelengths.size)]
    else:
        null_rows_per_wl = [null_rows_design]

    def objective(x: NDArray[np.float64]) -> float:
        coeffs = coeffs_from_x(x)
        if np.any(~np.isfinite(coeffs)):
            return np.inf
        throughput_term = 0.0
        leak_term = 0.0
        for i, rows in enumerate(null_rows_per_wl):
            spectro_row = coeffs @ rows
            planet_throughput = row_power_fraction(
                spectro_row,
                planet_fields_bb[i],
                float(total_planet_bb[i]),
            )
            stellar_leak = row_power_fraction(
                spectro_row,
                star_fields_bb[i],
                float(total_stellar_bb[i]),
            )
            throughput_term += float(planet_weights[i]) * planet_throughput
            leak_term += float(stellar_weights[i]) * stellar_leak
        return float(
            -float(throughput_weight) * throughput_term
            - float(snr_proxy_weight)
            * _snr_proxy(throughput_term, leak_term, null_floor)
        )

    def constraint(x: NDArray[np.float64]) -> float:
        coeffs = coeffs_from_x(x)
        if np.any(~np.isfinite(coeffs)):
            return -np.inf
        null = 0.0
        for i, rows in enumerate(null_rows_per_wl):
            spectro_row = coeffs @ rows
            null += (
                float(stellar_weights[i])
                * row_power_fraction(
                    spectro_row,
                    star_fields_bb[i],
                    float(total_stellar_bb[i]),
                )
            )
        return float(null_floor - null)

    rng = np.random.default_rng(seed)
    starts: list[NDArray[np.float64]] = [identity_x]
    for _ in range(n_restarts):
        raw = rng.normal(size=n_null_rows) + 1j * rng.normal(size=n_null_rows)
        raw /= np.linalg.norm(raw)
        starts.append(np.concatenate((raw.real, raw.imag)).astype(np.float64))

    feasibility_tol = 0.01 * null_floor
    best_params = identity_params
    best_objective, best_margin = deployed_score(identity_params)
    best_key = _candidate_selection_key(
        objective_value=best_objective,
        constraint_margin=best_margin,
        feasibility_tol=feasibility_tol,
    )
    n_completed = 0
    n_feasible = 1 if best_margin >= -feasibility_tol else 0
    for x0 in starts:
        result = minimize(
            objective,
            x0,
            method="SLSQP",
            constraints=[{"type": "ineq", "fun": constraint}],
            options={"maxiter": max_iter, "ftol": 1.0e-10},
        )
        n_completed += 1
        params = deployed_params(np.asarray(result.x, dtype=np.float64))
        if params is None:
            continue
        value, margin = deployed_score(params)
        if not np.isfinite(value) or not np.isfinite(margin):
            continue
        if margin >= -feasibility_tol:
            n_feasible += 1
        key = _candidate_selection_key(
            objective_value=value,
            constraint_margin=margin,
            feasibility_tol=feasibility_tol,
        )
        if key < best_key:
            best_params = params
            best_objective = value
            best_margin = margin
            best_key = key

    unitary = build_unitary_from_params(best_params, n_modes)
    optimal_u_stack = build_unitary_stack_from_params(
        params=best_params,
        n_modes=n_modes,
        wavelengths_m=stack_wavelengths,
        wl_design_m=stack_design_m,
        dac_bits=None,
        chromaticity=chromaticity,
    )
    spectro_null = _null_depth(unitary, star_fields, spectro_idx, total_stellar)
    dark_null = _null_depth(unitary, star_fields, dark_idx, total_stellar)
    spectro_throughput = _throughput(unitary, planet_fields, spectro_idx)
    bright_fraction = _throughput(unitary, star_fields, bright_idx, total_stellar)
    (
        tracker_singular,
        tracker_crlb_rms_nm,
        tracker_loss,
        tracker_crlb_loss,
        tracker_per_state,
    ) = _tracker_observability_metrics_numpy(
        best_params,
        n_modes=n_modes,
        bright_idx=bright_idx,
        tracker_active=tracker_active,
        tracker_piston_basis=tracker_piston_basis,
        tracker_field=tracker_field,
        fallback_tracker_field=fallback_tracker_field,
        tracker_wavelength_m=tracker_wavelength_m,
        tracker_observability_min_singular_per_nm=(
            tracker_observability_min_singular_per_nm
        ),
        tracker_observability_crlb_target_nm=tracker_observability_crlb_target_nm,
        tracker_observability_eps=tracker_observability_eps,
    )
    tracker_constraint_met = True
    if tracker_observability_crlb_constraint_nm is not None:
        tracker_constraint_met = (
            tracker_crlb_rms_nm is not None
            and np.isfinite(tracker_crlb_rms_nm)
            and float(tracker_crlb_rms_nm)
            <= float(tracker_observability_crlb_constraint_nm) * (1.0 + 1.0e-9)
        )
    return CharacterizationResult(
        params=best_params,
        spectro_null_depth=float(spectro_null),
        dark_null_depth=float(dark_null),
        spectro_throughput=float(spectro_throughput),
        bright_stellar_fraction=float(bright_fraction),
        objective_value=float(best_objective),
        n_restarts_completed=n_completed,
        optimization_success=bool(
            n_feasible > 0
            and best_margin >= -feasibility_tol
            and tracker_constraint_met
        ),
        constraint_margin=float(best_margin),
        candidate_valid=bool(
            np.all(np.isfinite(best_params))
            and np.isfinite(best_objective)
            and tracker_constraint_met
        ),
        tracker_singular_values_per_nm=tracker_singular,
        tracker_crlb_rms_nm=tracker_crlb_rms_nm,
        tracker_loss=tracker_loss,
        tracker_crlb_loss=tracker_crlb_loss,
        optimal_u_stack=optimal_u_stack,
        optimal_u_stack_wavelengths_m=stack_wavelengths,
        tracker_singular_values_per_nm_per_state=tracker_per_state,
    )


def _resolve_deployment_wavelengths(
    *,
    deployment_wavelengths_m: Sequence[float] | None,
    wavelengths_m: Sequence[float] | None,
    wl_design_m: float | None,
) -> NDArray[np.float64]:
    if deployment_wavelengths_m is not None:
        raw = deployment_wavelengths_m
    elif wavelengths_m is not None:
        raw = wavelengths_m
    elif wl_design_m is not None:
        raw = (float(wl_design_m),)
    else:
        raw = (1.0,)
    wavelengths = np.asarray(raw, dtype=np.float64)
    if wavelengths.ndim != 1 or wavelengths.size < 1:
        raise ValueError("deployment wavelengths must be a non-empty 1-D array.")
    if np.any(~np.isfinite(wavelengths)) or np.any(wavelengths <= 0.0):
        raise ValueError("deployment wavelengths must be positive and finite.")
    return wavelengths


def _row_rotation_with_last_row(
    last_row: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    row = np.asarray(last_row, dtype=np.complex128).reshape(-1)
    norm = float(np.linalg.norm(row))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("last_row must have finite nonzero norm.")
    row = row / norm
    rows: list[NDArray[np.complex128]] = []
    for basis_index in range(row.size):
        candidate = np.zeros(row.size, dtype=np.complex128)
        candidate[basis_index] = 1.0
        for existing in (*rows, row):
            candidate = candidate - np.vdot(existing, candidate) * existing
        candidate_norm = float(np.linalg.norm(candidate))
        if candidate_norm > 1.0e-12:
            rows.append(candidate / candidate_norm)
        if len(rows) == row.size - 1:
            break
    if len(rows) != row.size - 1:
        raise ValueError("could not construct a unitary row completion.")
    rotation = np.vstack((*rows, row))
    if not np.allclose(rotation @ rotation.conj().T, np.eye(row.size), atol=1.0e-8):
        raise ValueError("row completion is not unitary.")
    return rotation


def _throughput_objective(
    params: NDArray[np.float64],
    n_modes: int,
    planet_fields: NDArray[np.complex128],
    stellar_fields: NDArray[np.complex128],
    spectro_idx: NDArray[np.intp],
    bright_idx: NDArray[np.intp],
    total_planet: float,
    total_stellar: float,
    throughput_weight: float,
    bright_weight: float,
    snr_proxy_weight: float,
    null_floor: float,
) -> float:
    unitary = build_unitary_from_params(params, n_modes)
    planet_throughput = _throughput(unitary, planet_fields, spectro_idx, total_planet)
    stellar_leak = _null_depth(unitary, stellar_fields, spectro_idx, total_stellar)
    snr_proxy = _snr_proxy(planet_throughput, stellar_leak, null_floor)
    return (
        -throughput_weight * planet_throughput
        - bright_weight * _throughput(unitary, stellar_fields, bright_idx, total_stellar)
        - snr_proxy_weight * snr_proxy
    )


def _null_constraint(
    params: NDArray[np.float64],
    n_modes: int,
    stellar_fields: NDArray[np.complex128],
    spectro_idx: NDArray[np.intp],
    total_stellar: float,
    threshold: float,
) -> float:
    unitary = build_unitary_from_params(params, n_modes)
    return float(threshold - _null_depth(unitary, stellar_fields, spectro_idx,
                                         total_stellar))


def _throughput_objective_broadband(
    params: NDArray[np.float64],
    n_modes: int,
    planet_fields_per_wl: Sequence[NDArray[np.complex128]],
    stellar_fields_per_wl: Sequence[NDArray[np.complex128]],
    wl_scales: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    bright_idx: NDArray[np.intp],
    total_planet_per_wl: NDArray[np.float64],
    total_stellar_per_wl: NDArray[np.float64],
    throughput_weight: float,
    bright_weight: float,
    snr_proxy_weight: float,
    null_floor: float,
    planet_weights: NDArray[np.float64],
    stellar_weights: NDArray[np.float64],
    wl_kappas: NDArray[np.float64] | None = None,
) -> float:
    total = 0.0
    weighted_planet = 0.0
    weighted_leak = 0.0
    for index, scale in enumerate(wl_scales):
        unitary = _unitary_at_scale(
            params, n_modes, scale, None if wl_kappas is None else wl_kappas[index]
        )
        planet_throughput = _throughput(
            unitary, planet_fields_per_wl[index], spectro_idx,
            total_planet_per_wl[index],
        )
        stellar_leak = _null_depth(
            unitary, stellar_fields_per_wl[index], spectro_idx,
            total_stellar_per_wl[index],
        )
        weighted_planet += float(planet_weights[index]) * planet_throughput
        weighted_leak += float(stellar_weights[index]) * stellar_leak
        total += (
            -throughput_weight
            * float(planet_weights[index])
            * planet_throughput
            - bright_weight
            * float(stellar_weights[index])
            * _throughput(
                unitary, stellar_fields_per_wl[index], bright_idx,
                total_stellar_per_wl[index],
            )
        )
    total -= snr_proxy_weight * _snr_proxy(weighted_planet, weighted_leak, null_floor)
    return float(total)


def _snr_proxy(planet_throughput: float, stellar_leak: float, null_floor: float) -> float:
    """Return a dimensionless characterization SNR proxy.

    Approaching the configured leak floor from above is rewarded as
    ``1 / sqrt(leak)`` because stellar leakage dominates characterization
    noise in the KILO Keck regime. The reward saturates AT the floor:
    static leak below ``null_floor`` is worthless at deployment (the
    realized piston/scintillation floor dominates there), and an unbounded
    reward made the optimizer trade away planet throughput for un-cashable
    null depth (review follow-up 2026-06-10).
    """

    leak = max(float(stellar_leak), float(null_floor))
    return float(planet_throughput) * float(np.sqrt(float(null_floor) / leak))


def _systematic_snr_proxy(
    planet_throughput: float,
    stellar_leak: float,
    null_floor: float,
) -> float:
    """Rank restart candidates by throughput after the requested leak floor."""

    leak = max(float(stellar_leak), float(null_floor))
    throughput = float(planet_throughput)
    if not np.isfinite(leak) or leak <= 0.0:
        return 0.0
    if not np.isfinite(throughput) or throughput <= 0.0:
        return 0.0
    return throughput / leak


def _weighted_science_metrics_broadband(
    params: NDArray[np.float64],
    *,
    n_modes: int,
    planet_fields_per_wl: Sequence[NDArray[np.complex128]],
    stellar_fields_per_wl: Sequence[NDArray[np.complex128]],
    wl_scales: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    total_planet_per_wl: NDArray[np.float64],
    total_stellar_per_wl: NDArray[np.float64],
    planet_weights: NDArray[np.float64],
    stellar_weights: NDArray[np.float64],
    wl_kappas: NDArray[np.float64] | None = None,
) -> tuple[float, float]:
    weighted_planet = 0.0
    weighted_leak = 0.0
    for index, scale in enumerate(wl_scales):
        unitary = _unitary_at_scale(
            params, n_modes, scale, None if wl_kappas is None else wl_kappas[index]
        )
        weighted_planet += float(planet_weights[index]) * _throughput(
            unitary,
            planet_fields_per_wl[index],
            spectro_idx,
            total_planet_per_wl[index],
        )
        weighted_leak += float(stellar_weights[index]) * _null_depth(
            unitary,
            stellar_fields_per_wl[index],
            spectro_idx,
            total_stellar_per_wl[index],
        )
    return float(weighted_planet), float(weighted_leak)


def _null_constraint_broadband(
    params: NDArray[np.float64],
    n_modes: int,
    stellar_fields_per_wl: Sequence[NDArray[np.complex128]],
    wl_scales: NDArray[np.float64],
    spectro_idx: NDArray[np.intp],
    total_stellar_per_wl: NDArray[np.float64],
    stellar_weights: NDArray[np.float64],
    threshold: float,
    wl_kappas: NDArray[np.float64] | None = None,
) -> float:
    mean_null = 0.0
    for index, scale in enumerate(wl_scales):
        unitary = _unitary_at_scale(
            params, n_modes, scale, None if wl_kappas is None else wl_kappas[index]
        )
        mean_null += float(stellar_weights[index]) * _null_depth(
            unitary, stellar_fields_per_wl[index], spectro_idx,
            total_stellar_per_wl[index],
        )
    return float(threshold - mean_null)


def _normalized_weights(
    weights: Sequence[float] | None,
    n_items: int,
    *,
    name: str,
) -> NDArray[np.float64]:
    if n_items <= 0:
        raise ValueError("weight length must be positive.")
    if weights is None:
        return np.full(n_items, 1.0 / float(n_items), dtype=np.float64)
    arr = np.asarray(weights, dtype=np.float64)
    if arr.shape != (n_items,):
        raise ValueError(f"{name} must have shape ({n_items},), got {arr.shape}.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"{name} must contain finite non-negative weights.")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError(f"{name} must contain at least one positive weight.")
    return (arr / total).astype(np.float64, copy=False)


def _candidate_selection_key(
    *,
    objective_value: float,
    constraint_margin: float,
    feasibility_tol: float,
) -> tuple[int, float, float]:
    if constraint_margin >= -feasibility_tol:
        return (0, float(objective_value), 0.0)
    # Failed characterization retunes must stay conservative: a high-throughput
    # spectro row with a large broadband stellar leak is worse than a lower-SNR
    # row that remains close to the requested null floor.
    return (1, float(-constraint_margin), float(objective_value))


def _tracker_observability_penalty_numpy(
    params: NDArray[np.float64],
    *,
    n_modes: int,
    bright_idx: NDArray[np.intp],
    tracker_active: bool,
    tracker_piston_basis: NDArray[np.float64] | None,
    tracker_field: NDArray[np.complex128] | None,
    fallback_tracker_field: NDArray[np.complex128],
    tracker_wavelength_m: float | None,
    tracker_observability_weight: float,
    tracker_observability_min_singular_per_nm: float,
    tracker_observability_crlb_weight: float,
    tracker_observability_crlb_target_nm: float,
    tracker_observability_eps: float,
) -> float:
    if not tracker_active:
        return 0.0
    _singular, _crlb_rms, tracker_loss, tracker_crlb_loss, _ = (
        _tracker_observability_metrics_numpy(
            params,
            n_modes=n_modes,
            bright_idx=bright_idx,
            tracker_active=tracker_active,
            tracker_piston_basis=tracker_piston_basis,
            tracker_field=tracker_field,
            fallback_tracker_field=fallback_tracker_field,
            tracker_wavelength_m=tracker_wavelength_m,
            tracker_observability_min_singular_per_nm=(
                tracker_observability_min_singular_per_nm
            ),
            tracker_observability_crlb_target_nm=tracker_observability_crlb_target_nm,
            tracker_observability_eps=tracker_observability_eps,
        )
    )
    return float(
        tracker_observability_weight * tracker_loss
        + tracker_observability_crlb_weight * tracker_crlb_loss
    )


def _normalize_tracker_fields_3d(
    tracker_field: NDArray[np.complex128] | None,
    fallback_tracker_field: NDArray[np.complex128],
    n_modes: int,
) -> NDArray[np.complex128]:
    """Normalize tracker field to ``(n_az, n_arms, n_modes)``."""

    field = (
        np.asarray(tracker_field, dtype=np.complex128)
        if tracker_field is not None
        else np.asarray(fallback_tracker_field, dtype=np.complex128)
    )
    if field.ndim == 1 and field.shape[0] == n_modes:
        return field[np.newaxis, np.newaxis, :]
    if field.ndim == 2 and field.shape[0] == n_modes:
        # Legacy (n_modes, n_arms) layout: columns are separately detected arms.
        return field.T[np.newaxis, :, :]
    if field.ndim == 3 and field.shape[2] == n_modes and field.shape[0] >= 1 and field.shape[1] >= 1:
        return field
    raise ValueError(
        "tracker_field must have shape (n_modes,), "
        f"({n_modes}, n_arms), or (n_az, n_arms, {n_modes})."
    )


def _tracker_observability_matrices_numpy(
    params: NDArray[np.float64],
    *,
    n_modes: int,
    bright_idx: NDArray[np.intp],
    tracker_piston_basis: NDArray[np.float64],
    tracker_field: NDArray[np.complex128] | None,
    fallback_tracker_field: NDArray[np.complex128],
    tracker_wavelength_m: float,
    eps: float,
) -> list[NDArray[np.float64]]:
    basis = np.asarray(tracker_piston_basis, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[0] != n_modes:
        raise ValueError(
            "tracker_piston_basis must have shape "
            f"({n_modes}, n_differential_modes)."
        )
    fields_3d = _normalize_tracker_fields_3d(
        tracker_field, fallback_tracker_field, n_modes
    )
    n_az, n_arms, _ = fields_3d.shape
    unitary = build_unitary_from_params(params, n_modes)
    u_arms = np.repeat(unitary[:, :, np.newaxis], n_arms, axis=2)
    wl_arms = np.full(n_arms, float(tracker_wavelength_m), dtype=np.float64)
    matrices: list[NDArray[np.float64]] = []
    for az_idx in range(n_az):
        # Stack arms along the wavelength axis of intensity_response_matrix so
        # each (arm, bright_port) detector channel is whitened independently.
        field_by_arm = fields_3d[az_idx].T[:, :, np.newaxis]
        response = intensity_response_matrix(
            u_stack=u_arms,
            input_fields=field_by_arm,
            wavelengths_m=wl_arms,
            port_indices=bright_idx,
        )
        denom = np.sqrt(np.maximum(response.reference_power, float(eps)))
        matrices.append(
            (response.response_power_per_m @ basis)
            / denom[:, np.newaxis]
            * 1.0e-9
        )
    return matrices


def _tracker_observability_crlbs_per_state_numpy(
    params: NDArray[np.float64],
    *,
    n_modes: int,
    bright_idx: NDArray[np.intp],
    tracker_piston_basis: NDArray[np.float64] | None,
    tracker_field: NDArray[np.complex128] | None,
    fallback_tracker_field: NDArray[np.complex128],
    tracker_wavelength_m: float | None,
    tracker_observability_eps: float,
) -> list[float]:
    if tracker_piston_basis is None or tracker_wavelength_m is None:
        raise ValueError(
            "tracker_piston_basis and tracker_wavelength_m are required "
            "when characterization tracker observability is enabled."
        )
    matrices = _tracker_observability_matrices_numpy(
        params,
        n_modes=n_modes,
        bright_idx=bright_idx,
        tracker_piston_basis=tracker_piston_basis,
        tracker_field=tracker_field,
        fallback_tracker_field=fallback_tracker_field,
        tracker_wavelength_m=tracker_wavelength_m,
        eps=tracker_observability_eps,
    )
    crlbs: list[float] = []
    for matrix in matrices:
        singular = np.linalg.svd(matrix, compute_uv=False)
        n_dof = int(matrix.shape[1])
        singular_full = np.zeros(n_dof, dtype=np.float64)
        singular_full[: singular.size] = singular
        crlbs.append(
            _tracker_crlb_rms_nm_from_singular_values(
                singular_full, eps=tracker_observability_eps
            )
        )
    return crlbs


def _tracker_observability_metrics_numpy(
    params: NDArray[np.float64],
    *,
    n_modes: int,
    bright_idx: NDArray[np.intp],
    tracker_active: bool,
    tracker_piston_basis: NDArray[np.float64] | None,
    tracker_field: NDArray[np.complex128] | None,
    fallback_tracker_field: NDArray[np.complex128],
    tracker_wavelength_m: float | None,
    tracker_observability_min_singular_per_nm: float,
    tracker_observability_crlb_target_nm: float,
    tracker_observability_eps: float,
) -> tuple[
    NDArray[np.float64] | None, float | None, float, float, NDArray[np.float64] | None
]:
    """Headline singular values (the state with the largest CRLB), that
    CRLB, the mean losses, and every state's singular values."""
    if not tracker_active:
        return None, None, 0.0, 0.0, None
    if tracker_piston_basis is None or tracker_wavelength_m is None:
        raise ValueError(
            "tracker_piston_basis and tracker_wavelength_m are required "
            "when characterization tracker observability is enabled."
        )
    matrices = _tracker_observability_matrices_numpy(
        params,
        n_modes=n_modes,
        bright_idx=bright_idx,
        tracker_piston_basis=tracker_piston_basis,
        tracker_field=tracker_field,
        fallback_tracker_field=fallback_tracker_field,
        tracker_wavelength_m=tracker_wavelength_m,
        eps=tracker_observability_eps,
    )
    target = float(tracker_observability_min_singular_per_nm)
    tiny = float(tracker_observability_eps)
    target_crlb = float(tracker_observability_crlb_target_nm)

    worst_singular: NDArray[np.float64] | None = None
    worst_crlb = -1.0
    worst_min_sv = float("inf")
    losses: list[float] = []
    crlb_losses: list[float] = []
    per_state: list[NDArray[np.float64]] = []
    for matrix in matrices:
        singular = np.linalg.svd(matrix, compute_uv=False)
        regularized = _regularized_singular_values_numpy(
            matrix,
            eps=tracker_observability_eps,
        )
        log_deficit = np.maximum(
            np.log(target) - np.log(regularized + tiny),
            0.0,
        )
        n_dof = int(matrix.shape[1])
        singular_full = np.zeros(n_dof, dtype=np.float64)
        singular_full[: singular.size] = singular
        per_state.append(singular_full)
        losses.append(float(np.sum(log_deficit**2) / float(n_dof)))
        std_nm = 1.0 / np.maximum(regularized, tiny)
        crlb_losses.append(float(np.mean((std_nm / target_crlb) ** 2)))
        state_crlb = _tracker_crlb_rms_nm_from_singular_values(
            singular_full,
            eps=tracker_observability_eps,
        )
        state_min_sv = float(np.min(singular_full)) if singular_full.size else 0.0
        if worst_singular is None or state_crlb > worst_crlb or (
            state_crlb == worst_crlb and state_min_sv < worst_min_sv
        ):
            worst_singular = singular_full
            worst_crlb = state_crlb
            worst_min_sv = state_min_sv
    assert worst_singular is not None
    return (
        worst_singular.astype(np.float64, copy=True),
        float(worst_crlb),
        float(np.mean(losses)),
        float(np.mean(crlb_losses)),
        np.array(per_state),
    )


def _tracker_observability_matrix_numpy(
    params: NDArray[np.float64],
    *,
    n_modes: int,
    bright_idx: NDArray[np.intp],
    tracker_piston_basis: NDArray[np.float64],
    tracker_field: NDArray[np.complex128] | None,
    fallback_tracker_field: NDArray[np.complex128],
    tracker_wavelength_m: float,
    eps: float,
) -> NDArray[np.float64]:
    matrices = _tracker_observability_matrices_numpy(
        params,
        n_modes=n_modes,
        bright_idx=bright_idx,
        tracker_piston_basis=tracker_piston_basis,
        tracker_field=tracker_field,
        fallback_tracker_field=fallback_tracker_field,
        tracker_wavelength_m=tracker_wavelength_m,
        eps=eps,
    )
    return matrices[0] if len(matrices) == 1 else np.vstack(matrices)


def _regularized_singular_values_numpy(
    matrix: NDArray[np.float64],
    *,
    eps: float,
) -> NDArray[np.float64]:
    gram = matrix.T @ matrix
    evals = np.linalg.eigvalsh(gram + (float(eps) ** 2) * np.eye(gram.shape[0]))
    return np.sqrt(np.maximum(evals, float(eps) ** 2))


def _tracker_crlb_rms_nm_from_singular_values(
    singular_values_per_nm: NDArray[np.float64],
    *,
    eps: float,
) -> float:
    del eps
    values = np.asarray(singular_values_per_nm, dtype=np.float64).reshape(-1)
    if values.size == 0 or bool(np.any(values <= 1.0e-15)):
        return float("inf")
    return float(np.sqrt(np.mean(1.0 / (values * values))))


def _throughput(
    unitary: NDArray[np.complex128],
    fields: NDArray[np.complex128],
    indices: NDArray[np.intp],
    total_power: float | None = None,
) -> float:
    fields_2d = np.atleast_2d(fields)
    denominator = _total_power(fields_2d, "fields") if total_power is None else total_power
    output = fields_2d @ unitary.T
    return float(np.sum(np.abs(output[:, indices]) ** 2) / denominator)


def _null_depth(
    unitary: NDArray[np.complex128],
    stellar_fields: NDArray[np.complex128],
    indices: NDArray[np.intp],
    total_stellar: float | None = None,
) -> float:
    return _throughput(unitary, stellar_fields, indices, total_stellar)


def _total_power(fields: NDArray[np.complex128], name: str) -> float:
    total = float(np.sum(np.abs(fields) ** 2))
    if total <= 0.0:
        raise ValueError(f"{name} has zero total power.")
    return total


def _n_params(n_modes: int) -> int:
    n_mzi = n_modes * (n_modes - 1) // 2
    return 2 * n_mzi + n_modes


def _split_params(
    params: NDArray[np.float64],
    n_modes: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    n_mzi = n_modes * (n_modes - 1) // 2
    expected = 2 * n_mzi + n_modes
    if params.shape != (expected,):
        raise ValueError(f"params must have shape ({expected},), got {params.shape}.")
    return (
        params[0:n_mzi],
        params[n_mzi : 2 * n_mzi],
        params[2 * n_mzi : 2 * n_mzi + n_modes],
    )


def _clements_order(n_modes: int) -> list[tuple[int, int]]:
    return [
        (lower_row - 1, lower_row)
        for column_index in range(n_modes - 1)
        for lower_row in range(n_modes - 1, column_index, -1)
    ]


def _chromatic_factors(
    wavelengths: NDArray[np.float64],
    wl_design_m: float,
    chromaticity: PhysicalMZIChromaticity | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Return per-wavelength ``(phase_scale, coupler_kappa or None)``."""

    if chromaticity is None:
        return float(wl_design_m) / wavelengths, None
    return (
        chromaticity.phase_scale(wavelengths, wl_design_m),
        chromaticity.coupler_kappa(wavelengths, wl_design_m),
    )


def _unitary_at_scale(
    params: NDArray[np.float64],
    n_modes: int,
    scale: float,
    kappa: float | None,
) -> NDArray[np.complex128]:
    """Mesh unitary at one wavelength; ``kappa`` selects the balanced-MZI model."""

    if kappa is None:
        return build_unitary_from_params(
            _apply_wavelength_scale(params, n_modes, float(scale)), n_modes
        )
    theta, phi, alpha = _split_params(np.asarray(params, dtype=np.float64), n_modes)
    return reconstruct_clements_physical_mzi(
        ClementsDecomposition(
            theta=theta,
            phi=phi,
            alpha=alpha,
            order=_clements_order(n_modes),
            n_modes=n_modes,
        ),
        phase_scale=float(scale),
        kappa_rad=float(kappa),
    )


def _apply_wavelength_scale(
    params: NDArray[np.float64],
    n_modes: int,
    scale: float,
) -> NDArray[np.float64]:
    n_mzi = n_modes * (n_modes - 1) // 2
    out = np.asarray(params, dtype=np.float64).copy()
    out[n_mzi : 2 * n_mzi] *= scale
    out[2 * n_mzi : 2 * n_mzi + n_modes] *= scale
    return out


def _phase_branch_bounds(
    n_params: int,
    dac_bits: int | None,
) -> list[tuple[float, float]]:
    """SLSQP bounds keeping every phase on the deployed ``[0, 2*pi)`` branch.

    The upper edge stops one DAC step short of ``2*pi`` so quantization never
    rounds a phase up to ``2*pi`` and wraps it to ``0`` (a different chip off
    design).
    """

    step = _TWO_PI / (1 << dac_bits) if dac_bits is not None else 1.0e-9
    return [(0.0, _TWO_PI - step)] * int(n_params)


def _deployed_start(
    params: NDArray[np.float64],
    dac_bits: int | None,
    phase_upper: float,
) -> NDArray[np.float64]:
    """A warm start as the chip it deploys, inside the branch bounds.

    With a DAC the start goes through the deployment quantizer and wrap,
    which lands on a code in ``[0, 2 pi - step]``: a phase just below
    ``2 pi`` rounds to code 0 as it does on the chip, not to the top code a
    wrap-then-clip would give. Without a DAC it is wrapped and clipped.
    """

    if dac_bits is not None:
        return np.mod(_quantize_phases(params, dac_bits), _TWO_PI)
    return np.clip(np.mod(params, _TWO_PI), 0.0, phase_upper)


def _quantize_phases(
    raw_params: NDArray[np.float64],
    dac_bits: int,
) -> NDArray[np.float64]:
    """Round phases onto the DAC grid. Deployment then wraps to ``[0, 2*pi)``;
    the scipy search is bounded to that branch (``_phase_branch_bounds``)."""

    if dac_bits <= 0:
        raise ValueError("dac_bits must be positive when set.")
    step = _TWO_PI / (1 << dac_bits)
    return step * np.round(np.asarray(raw_params, dtype=np.float64) / step)
