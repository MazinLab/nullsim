"""Upstream static field factors for stages that rebuild chip input fields."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from nullsim.pipeline import SimulationState
from nullsim.stages._mode_splitter import (
    splitter_indices_for_input_count,
    splitter_physical_indices,
)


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
            partial_indices = splitter_indices_for_input_count(
                state, n_chip_modes, int(factor.shape[0])
            )
            if partial_indices is not None:
                factor = factor[partial_indices]
            elif (
                splitter_physical_indices(state, n_chip_modes) is None
                and mode_group_indices is not None
                and factor.shape[0] > int(np.max(mode_group_indices))
            ):
                factor = factor[mode_group_indices]
            else:
                raise ValueError(
                    f"field component {name!r} static_field_factor covers "
                    f"{factor.shape[0]} modes, which neither match the "
                    f"{n_chip_modes} chip inputs nor map through an "
                    "injection.mode_splitter."
                )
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


def delay_line_complex_factors(
    state: SimulationState,
    *,
    n_modes: int,
    n_wl: int,
    design_index: int | None = None,
    require_field_applied: bool = True,
) -> NDArray[np.complex128] | None:
    """Return ``(1, n_wl, n_modes)`` field-applied delay-line amplitude and phase factors.

    Accumulates (multiplies) across all field-applied ``delay_line_loss*``
    components in ``state.throughput.components`` so chained coarse/fine delay
    stages preserve every upstream amplitude loss and chromatic phase
    (referenced to ``design_index`` when the caller removes input phase at that
    bin). Returns ``None`` when the combined factor has neither differential
    amplitude nor differential chromatic phase across modes.
    """

    from nullsim.stages._mode_splitter import aperture_indices_for_chip_modes

    total_factors: NDArray[np.complex128] | None = None
    for name, payload in state.throughput.components.items():
        if not name.startswith("delay_line_loss") or not isinstance(payload, Mapping):
            continue
        per_ap = payload.get("per_aperture")
        if not isinstance(per_ap, Mapping):
            continue
        nested_applied = per_ap.get("per_mode_field_amplitude_applied")
        if require_field_applied:
            field_applied = (
                payload.get("field_applied_loss") is True
                or payload.get("field_amplitude_applied") is True
                or payload.get("per_mode_field_amplitude_applied") is True
                or nested_applied is True
            )
            if not field_applied:
                source_model = str(payload.get("source_model", "")).lower()
                field_applied = (
                    "applied to field" in source_model or "field amplitudes" in source_model
                )
            if not field_applied:
                continue
        elif (
            payload.get("field_applied_loss") is False
            or payload.get("field_amplitude_applied") is False
            or payload.get("per_mode_field_amplitude_applied") is False
            or nested_applied is False
        ):
            continue
        raw_t = per_ap.get("per_aperture_transmission")
        raw_phase = per_ap.get("chromatic_phase_rad")
        t_ap: NDArray[np.float64] | None = None
        if raw_t is not None:
            t_cand = np.asarray(raw_t, dtype=np.float64).reshape(-1)
            if t_cand.size > 0 and np.all(np.isfinite(t_cand)) and np.all(t_cand >= 0.0):
                t_ap = t_cand
        phase_ap: NDArray[np.float64] | None = None
        if raw_phase is not None:
            p_cand = np.asarray(raw_phase, dtype=np.float64)
            if p_cand.ndim == 2 and p_cand.shape[1] == n_wl and np.all(np.isfinite(p_cand)):
                phase_ap = p_cand.copy()
        if t_ap is None and phase_ap is None:
            continue
        n_ap = int(t_ap.size) if t_ap is not None else int(phase_ap.shape[0])
        if t_ap is None:
            t_ap = np.ones(n_ap, dtype=np.float64)
        if phase_ap is None or phase_ap.shape[0] != n_ap:
            phase_ap = np.zeros((n_ap, n_wl), dtype=np.float64)
        t_mean = float(np.mean(t_ap))
        if t_mean <= 0.0:
            continue
        ap_idx = aperture_indices_for_chip_modes(state, n_modes, n_ap)
        if ap_idx is None:
            continue
        rel_amp = np.sqrt(np.maximum(t_ap, 0.0) / t_mean)
        ap_factors = rel_amp[:, np.newaxis] * np.exp(1j * phase_ap)  # (n_ap, n_wl)
        mode_factors = ap_factors[ap_idx, :].T[np.newaxis, :, :]  # (1, n_wl, n_modes)
        if total_factors is None:
            total_factors = mode_factors.astype(np.complex128, copy=True)
        else:
            total_factors = total_factors * mode_factors

    if total_factors is None:
        return None
    if design_index is not None and 0 <= int(design_index) < n_wl:
        ref = total_factors[:, int(design_index), :]
        ref_mag = np.abs(ref)
        ref_phase = np.where(ref_mag > 0.0, ref / np.where(ref_mag > 0.0, ref_mag, 1.0), 1.0 + 0.0j)
        total_factors = total_factors * np.conj(ref_phase)[:, np.newaxis, :]
    mags = np.abs(total_factors)
    mean_mag = np.mean(mags, axis=2, keepdims=True)
    has_amp_diff = not np.allclose(mags, mean_mag, rtol=1.0e-12, atol=1.0e-15)
    # Compare unit-phasors across modes at each wavelength for differential phase.
    unit = np.where(mags > 0.0, total_factors / np.where(mags > 0.0, mags, 1.0), 1.0 + 0.0j)
    has_phase_diff = not np.allclose(unit, unit[:, :, 0:1], rtol=0.0, atol=1.0e-12)
    if not has_amp_diff and not has_phase_diff:
        return None
    return total_factors.astype(np.complex128, copy=False)


def unitary_arm_weights_per_wavelength(
    state: SimulationState,
    n_arms: int,
    n_wl: int,
    *,
    fallback_weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return per-wavelength arm power fractions of shape ``(n_arms, n_wl)``.

    Lives in ``nullsim/stages/`` (not ``outputs/``) so the stage cache source
    digest tracks any edit to arm-weight resolution.
    """

    if fallback_weights is not None:
        base = np.asarray(fallback_weights, dtype=np.float64)
    else:
        base = np.full(n_arms, 1.0 / max(int(n_arms), 1), dtype=np.float64)
        amplitudes = state.field.amplitudes
        if amplitudes is not None:
            field = np.asarray(amplitudes)
            if field.ndim == 3 and field.shape[2] == n_arms:
                powers = np.sum(np.abs(field) ** 2, axis=(0, 1))
                total = float(np.sum(powers))
                if total > 0.0 and np.all(np.isfinite(powers)):
                    base = np.asarray(powers, dtype=np.float64) / total
    fallback = np.broadcast_to(base[:, np.newaxis], (n_arms, n_wl)).copy()
    if n_arms <= 1 or n_wl <= 0:
        return fallback
    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("detector.") or not isinstance(payload, Mapping):
            continue
        pre_rates = payload.get("pre_energy_response_port_rate_hz_per_wavelength")
        if pre_rates is None:
            pre_rates = payload.get("uncapped_port_rate_hz_per_wavelength")
        n_det_pol = max(int(payload.get("n_pol_arms") or 1), 1)
        if pre_rates is not None and n_det_pol == n_arms:
            arr = np.asarray(pre_rates, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == n_wl and arr.shape[0] % n_arms == 0:
                arm_wl = np.stack(
                    [
                        np.sum(np.maximum(arr[a::n_arms, :], 0.0), axis=0)
                        for a in range(n_arms)
                    ],
                    axis=0,
                )
                tot_w = np.sum(arm_wl, axis=0, keepdims=True)
                return np.where(
                    tot_w > 0.0,
                    arm_wl / np.where(tot_w > 0.0, tot_w, 1.0),
                    fallback,
                )
        break
    amplitudes = state.field.amplitudes
    if amplitudes is not None:
        field = np.asarray(amplitudes, dtype=np.complex128)
        if field.ndim == 3 and field.shape[1] == n_wl and field.shape[2] == n_arms:
            pol_p = np.sum(np.abs(field) ** 2, axis=0).T
            tot_w = np.sum(pol_p, axis=0, keepdims=True)
            if np.all(np.isfinite(pol_p)):
                return np.where(
                    tot_w > 0.0,
                    pol_p / np.where(tot_w > 0.0, tot_w, 1.0),
                    fallback,
                )
    return fallback
