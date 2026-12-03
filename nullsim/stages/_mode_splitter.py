"""Shared helpers for post-split chip input bookkeeping."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from nullsim.pipeline import SimulationState


def _splitter_step_indices(
    payload: object,
    n_expected_output: int,
    n_apertures: int,
) -> tuple[NDArray[np.intp], int] | None:
    """Return ``(indices, n_input_modes)`` for one matching splitter payload."""

    if not isinstance(payload, dict):
        return None
    n_input_raw = payload.get("n_input_modes")
    n_output_raw = payload.get("n_output_modes")
    copies_raw = payload.get("copies")
    if n_input_raw is None or n_output_raw is None or copies_raw is None:
        return None
    n_input = int(n_input_raw)
    n_output = int(n_output_raw)
    copies = int(copies_raw)
    if n_output != n_expected_output or n_input <= 0 or n_input >= n_output:
        return None
    explicit_indices = _payload_vector(payload, "physical_mode_indices")
    if explicit_indices is not None:
        indices = np.asarray(explicit_indices, dtype=np.intp)
        if indices.shape != (n_output,):
            return None
        if np.any(indices < 0) or np.any(indices >= n_input):
            return None
        return indices, n_input
    if n_input < 2 or copies < 2 or n_input * copies != n_output:
        return None
    if n_apertures <= 0 or n_input % n_apertures != 0:
        return None
    modes_per_aperture = n_input // n_apertures
    indices_list: list[int] = []
    for aperture_index in range(n_apertures):
        start = aperture_index * modes_per_aperture
        block = list(range(start, start + modes_per_aperture))
        for _copy_index in range(copies):
            indices_list.extend(block)
    if len(indices_list) != n_output:
        return None
    return np.asarray(indices_list, dtype=np.intp), n_input


def unwind_splitter_chain(
    state: SimulationState,
    n_chip_modes: int,
) -> tuple[NDArray[np.intp], int, NDArray[np.float64], str] | None:
    """Compose all upstream ``injection.mode_splitter`` stages back to physical modes.

    Returns ``(physical_indices, n_physical_modes, branch_power_fractions, source)``
    where ``branch_power_fractions[m]`` is the exact cumulative split fraction
    of the originating physical mode carried by chip row ``m`` (summing to 1
    over all descendants of each physical mode).
    """

    if n_chip_modes <= 0:
        return None
    n_apertures = int(state.geometry.n_apertures or 1)
    current_n = int(n_chip_modes)
    indices = np.arange(current_n, dtype=np.intp)
    power_fractions = np.ones(current_n, dtype=np.float64)
    matched_sources: list[str] = []
    for name, payload in reversed(tuple(state.geometry.components.items())):
        step = _splitter_step_indices(payload, current_n, n_apertures)
        if step is None:
            continue
        step_indices, n_input = step
        step_counts = np.bincount(step_indices, minlength=n_input)
        parent_indices = step_indices[indices]
        power_fractions = power_fractions / step_counts[parent_indices]
        indices = parent_indices
        current_n = n_input
        matched_sources.append(f"geometry.{name}")
    if not matched_sources:
        return None
    source = (
        matched_sources[0]
        if len(matched_sources) == 1
        else " -> ".join(reversed(matched_sources))
    )
    return indices, current_n, power_fractions, source


def splitter_indices_for_input_count(
    state: SimulationState,
    n_chip_modes: int,
    n_source_modes: int,
) -> NDArray[np.intp] | None:
    """Unwind ``injection.mode_splitter`` stages back until ``n_source_modes`` is reached.

    Allows factors or signals published either before all splitters or between
    two chained splitters to be mapped onto the final ``n_chip_modes`` rows.
    """

    if n_chip_modes <= 0 or n_source_modes <= 0:
        return None
    if n_chip_modes == n_source_modes:
        return np.arange(n_chip_modes, dtype=np.intp)
    n_apertures = int(state.geometry.n_apertures or 1)
    current_n = int(n_chip_modes)
    indices = np.arange(current_n, dtype=np.intp)
    for _name, payload in reversed(tuple(state.geometry.components.items())):
        step = _splitter_step_indices(payload, current_n, n_apertures)
        if step is None:
            continue
        step_indices, n_input = step
        indices = step_indices[indices]
        current_n = n_input
        if current_n == n_source_modes:
            return indices
    return None


def splitter_physical_indices(
    state: SimulationState,
    n_chip_modes: int,
) -> tuple[NDArray[np.intp], str] | None:
    """Map post-split chip inputs back to pre-split physical modes."""

    unwound = unwind_splitter_chain(state, n_chip_modes)
    if unwound is None:
        return None
    indices, _n_phys, _power_fractions, source = unwound
    return indices, source


def aperture_indices_for_chip_modes(
    state: SimulationState,
    n_chip_modes: int,
    n_apertures: int,
) -> NDArray[np.intp] | None:
    """Map each chip input row to its physical telescope/aperture index.

    Honors single or chained selective/asymmetric ``injection.mode_splitter``
    fanout when present; falls back to uniform contiguous repetition when no
    splitter ran.
    """

    if n_apertures <= 0 or n_chip_modes <= 0:
        return None
    unwound = unwind_splitter_chain(state, n_chip_modes)
    if unwound is not None:
        phys_idx, n_phys, _power_fractions, _source = unwound
        if n_phys == n_apertures:
            return phys_idx
        if n_phys % n_apertures == 0:
            return phys_idx // (n_phys // n_apertures)
        return None
    if n_chip_modes % n_apertures != 0:
        return None
    return np.repeat(np.arange(n_apertures, dtype=np.intp), n_chip_modes // n_apertures)


def component_mode_areas_m2(
    state: SimulationState,
    n_modes: int,
) -> tuple[NDArray[np.float64], str] | None:
    """Return per-chip-input collecting areas from geometry components."""

    return _component_vector(state, "mode_areas_m2", n_modes)


def component_mode_diameters_m(
    state: SimulationState,
    n_modes: int,
) -> tuple[NDArray[np.float64], str] | None:
    """Return per-chip-input physical diameters from geometry components."""

    return _component_vector(state, "mode_diameters_m", n_modes)


def _component_vector(
    state: SimulationState,
    key: str,
    n_modes: int,
) -> tuple[NDArray[np.float64], str] | None:
    for name, payload in reversed(tuple(state.geometry.components.items())):
        if not isinstance(payload, dict):
            continue
        vector = _payload_vector(payload, key)
        if vector is None:
            continue
        arr = np.asarray(vector, dtype=np.float64)
        if arr.shape != (n_modes,):
            continue
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            continue
        return arr, f"geometry.{name}.{key}"
    return None


def _payload_vector(
    payload: dict,
    key: str,
) -> NDArray[np.float64] | None:
    value = payload.get(key)
    if value is None:
        return None
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1:
        return None
    return arr
