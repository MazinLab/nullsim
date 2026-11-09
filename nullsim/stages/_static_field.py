"""Upstream static field factors for stages that rebuild chip input fields."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from nullsim.pipeline import SimulationState
from nullsim.stages._mode_splitter import splitter_physical_indices


def static_field_factors(
    *,
    state: SimulationState,
    n_arms: int,
    n_wl: int,
    n_chip_modes: int,
    mode_group_indices: NDArray[np.intp] | None,
    design_index: int | None,
) -> tuple[NDArray[np.complex128] | None, tuple[str, ...]]:
    """Product of the upstream per-mode static field factors, per chip arm.

    Transport stages publish their per-mode GVD phase and
    ``polarization.pm_fiber`` its per-mode, per-arm Jones J00 as a field
    component ``static_field_factor`` of shape ``(n_modes, n_wl, n_pol)``
    (review 2026-11-07 Issue 10, row 47). The deployed chip sees them; fields
    rebuilt from coupling and area do not, so rebuilders multiply them in.
    Factors published before ``injection.mode_splitter`` are mapped to the
    chip inputs through the splitter's physical-mode indices; a length-one
    polarization axis applies to every arm.

    With ``design_index`` set (a per-arm input phase trim at the design
    wavelength), each factor is taken relative to its own phase in that bin.

    Returns ``(factors, sources)`` with ``factors`` of shape
    ``(n_arms, n_wl, n_chip_modes)``, or ``(None, ())`` without any factor.
    """

    total: NDArray[np.complex128] | None = None
    sources: list[str] = []
    for name, payload in state.field.components.items():
        if not isinstance(payload, Mapping) or "static_field_factor" not in payload:
            continue
        factor = np.asarray(payload["static_field_factor"], dtype=np.complex128)
        if factor.ndim != 3 or factor.shape[1] != n_wl:
            raise ValueError(
                f"field component {name!r} static_field_factor has shape "
                f"{factor.shape}; expected (n_modes, {n_wl}, n_pol)."
            )
        if factor.shape[0] != n_chip_modes:
            if mode_group_indices is None or factor.shape[0] <= int(
                np.max(mode_group_indices)
            ):
                raise ValueError(
                    f"field component {name!r} static_field_factor covers "
                    f"{factor.shape[0]} modes, which neither match the "
                    f"{n_chip_modes} chip inputs nor map through an "
                    "injection.mode_splitter."
                )
            factor = factor[mode_group_indices]
        n_pol = factor.shape[2]
        if n_pol != n_arms:
            if n_pol == 1:
                factor = np.broadcast_to(factor, (n_chip_modes, n_wl, n_arms))
            elif n_arms == 1 and np.allclose(factor, factor[:, :, :1]):
                factor = factor[:, :, :1]
            else:
                raise ValueError(
                    f"field component {name!r} carries {n_pol} "
                    f"polarization-dependent factors but the chip deploys "
                    f"{n_arms} arm(s); use deployment_mode = 'per_pol_arm'."
                )
        total = factor.copy() if total is None else total * factor
        sources.append(f"field.{name}")
    if total is None:
        return None, ()
    if design_index is not None:
        design_phase = total[:, design_index, :] / np.abs(total[:, design_index, :])
        total = total * np.conj(design_phase)[:, np.newaxis, :]
    return np.transpose(total, (2, 1, 0)).copy(), tuple(sources)


def chip_static_field_factors(
    state: SimulationState,
    *,
    n_arms: int,
    n_wl: int,
    n_chip_modes: int,
    design_index: int | None,
) -> tuple[NDArray[np.complex128] | None, tuple[str, ...]]:
    """``static_field_factors`` with the splitter mapping read from ``state``."""

    split = splitter_physical_indices(state, n_chip_modes)
    return static_field_factors(
        state=state,
        n_arms=n_arms,
        n_wl=n_wl,
        n_chip_modes=n_chip_modes,
        mode_group_indices=None if split is None else split[0],
        design_index=design_index,
    )


def power_normalized_factors(
    factors: NDArray[np.complex128],
    base_amplitudes: NDArray[np.floating],
) -> NDArray[np.complex128]:
    """Divide each arm's ``(n_arms, n_wl, n_modes)`` factors, per bin, by their RMS.

    The RMS is weighted by the base field power, ``sum_m |b_m f_m|^2 / sum_m
    |b_m|^2``, so the factored field carries the base field's power. Fields
    rebuilt from coupling and area use this when their normalization or the
    rates they multiply already include the fiber transmission; a uniform
    amplitude factor then drops out and only relative amplitudes and phases
    remain.
    """

    power = np.abs(np.asarray(base_amplitudes)) ** 2
    mean_square = np.einsum("awm,m->aw", np.abs(factors) ** 2, power) / np.sum(power)
    return factors / np.sqrt(mean_square)[:, :, np.newaxis]
