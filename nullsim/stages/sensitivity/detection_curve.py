"""Compute planet throughput vs separation, disk null floor, and realized null.

This stage assembles the three physics ingredients needed to convert the
chip-only optimization result into a per-separation detection sensitivity
curve. It reads:

- The chip unitary stack persisted by ``chip.kernel_mzi_mesh``.
- Per-mode SMF coupling × Strehl and aperture areas (derived from
  ``state.geometry``, ``state.wavefront``, and the n_apertures partition).
- AO piston OPD RMS per sub-aperture (derived from
  ``state.opd_budget`` or the pyramid_wfs result component).
- The stellar disk angular diameter from ``state.scene``.

and writes:

- ``planet_throughputs`` shape (n_sep,) — PA- and band-averaged.
- ``separations_mas`` shape (n_sep,) — the evaluation grid.
- ``disk_null_floor`` scalar — resolved-disk leakage in excess of the
  on-axis value already in the realized null.
- ``realized_null_depth`` scalar — AO-piston-driven mean leakage.
- ``null_fluctuation_rms`` scalar — RMS of the leakage fluctuation in
  null-depth units; ``null_instability`` is it divided by the effective
  null, and ``null_instability_mc`` is the band CV of the Monte Carlo.
- ``residual_starlight_contrast`` shape (n_sep,) — optional external
  residual stellar-leakage profile.
- ``effective_null_with_disk_by_separation`` shape (n_sep,) — realized,
  disk, and residual-starlight leakage on the separation grid.
- ``effective_null_with_disk`` scalar — the scene-separation value for
  legacy consumers and headline SNR.

These are consumed by ``performance.standard`` to build the contrast
curve. Following the SPEC §6.2 component layout, all outputs live under
a single ``state.results.components`` entry; the headline scalars are
also surfaced in the typed ``Results`` channel where useful.

Reference: KILO ``natural_design._run_sensitivity`` (line 1652+) and
``performance.compute_planet_throughput_vs_separation`` (lines 1010-1128).
"""

from __future__ import annotations

import csv
import hashlib
import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    model_validator,
)
from pydantic import (
    Field as PydanticField,
)

from nullsim.physics.aperture_filters import frozen_flow_piston_psd
from nullsim.physics.fringe_observability import differential_piston_basis
from nullsim.physics.fringe_tracking import (
    causal_wiener_piston_covariance,
    half_variance_frequency_hz,
    spectrum_variance,
    photon_limited_setpoint_trim,
    temporal_kalman_piston_covariance,
)
from nullsim.physics.planet_throughput import (
    compute_planet_throughput_vs_separation,
    stellar_input_field,
)
from nullsim.physics.realized_null import (
    RealizedNullResult,
    band_leakage_statistics,
    bias_cross_moments,
    draw_correlated_opd_realizations,
    field_jitter_first_order_leak,
    piston_covariance_with_common_mode_m2,
    realized_null_depth_mc,
)
from nullsim.physics.ruilier_cassaing import coupling_efficiency
from nullsim.physics.scintillation import (
    AmplitudeServoResidual,
    amplitude_servo_residual_sigma_i,
    optimize_amplitude_servo_bandwidth,
)
from nullsim.physics.stellar_disk import (
    disk_radial_quadrature,
)
from nullsim.physics.systematic_bandwidth import (
    SystematicBandwidthSplit,
    split_systematic_bandwidth_hz,
)
from nullsim.pipeline import (
    BaseStage,
    ExternalDependency,
    SimulationState,
    register_stage,
)
from nullsim.stages._mode_splitter import (
    component_mode_areas_m2,
    component_mode_diameters_m,
    splitter_physical_indices,
)
from nullsim.stages._static_field import field_jitter_basis as _field_jitter_basis
from nullsim.stages._static_field import static_field_factors as _static_field_factors
from nullsim.stages._science_bands import (
    ScienceBandSpec,
    active_zero_point_band,
    band_magnitude,
    simultaneous_band_rate_scale,
)
from nullsim.stages._utils import (
    mode_acceptance_from_state,
    mode_origin_positions_m,
    project_aperture_positions_for_pointing,
    sector_bisector_angles_from_state,
    sector_coupling_design_wavelength_m,
    subaperture_shape_from_state,
    unique_component_name,
)

__all__ = ["DetectionCurve"]


_CHIP_PREFIX = "chip.kernel_mzi_mesh"
_AO_PREFIX = "ao."
_FRINGE_OBSERVABILITY_PREFIXES = (
    "fringe_observability",
    "diagnostics.fringe_observability",
)
_INJECTION_COMPONENT_PREFIXES = ("single_mode_fiber", "injection_ideal")
_RAD_PER_MAS = 1.0 / (206265.0 * 1000.0)
_RESIDUAL_SEPARATION_COLUMNS = (
    "separation_mas",
    "angular_separation_mas",
    "rho_mas",
)
_RESIDUAL_CONTRAST_COLUMNS = (
    "contrast",
    "raw_contrast",
    "core_contrast",
    "residual_starlight_contrast",
)
_RESIDUAL_WAVELENGTH_COLUMNS = (
    "wavelength_um",
    "lambda_um",
    "wl_um",
)
_FRINGE_OBSERVABILITY_PISTON_METRICS = {
    "linear_monte_carlo_median": (("monte_carlo", "median_residual_rms_nm"),),
    "linear_monte_carlo_p95": (("monte_carlo", "p95_residual_rms_nm"),),
    "crlb": (("crlb_piston_rms_nm",),),
    "crlb_truncated": (("crlb_truncated_piston_rms_nm",),),
    "cophasing_handoff_science_median": (
        ("cophasing_handoff_monte_carlo", "median_science_residual_rms_nm"),
    ),
    "cophasing_handoff_science_p95": (
        ("cophasing_handoff_monte_carlo", "p95_science_residual_rms_nm"),
    ),
}
_FRINGE_OBSERVABILITY_AUTO_PISTON_METRICS = (
    ("monte_carlo", "median_residual_rms_nm"),
    ("crlb_truncated_piston_rms_nm",),
    ("crlb_piston_rms_nm",),
    ("cophasing_handoff_monte_carlo", "median_science_residual_rms_nm"),
)


def _find_chip_unitary_component(state: SimulationState) -> tuple[str, dict[str, Any]]:
    """Return (component_name, payload) for the chip unitary stack."""

    candidates = [
        (name, payload)
        for name, payload in state.results.components.items()
        if name.startswith(_CHIP_PREFIX) and isinstance(payload, dict)
        and "u_stack" in payload
    ]
    if not candidates:
        raise ValueError(
            "sensitivity.detection_curve requires a 'chip.kernel_mzi_mesh' "
            "result component with 'u_stack'. Add the chip stage upstream."
        )
    if len(candidates) > 1:
        raise ValueError(
            "sensitivity.detection_curve: multiple chip.kernel_mzi_mesh "
            f"components found ({[name for name, _ in candidates]}); "
            "the multi-chip case is not yet supported."
        )
    return candidates[0]


def _unitary_stacks_for_detection(
    *,
    state: SimulationState,
    chip_payload: dict[str, Any],
    u_stack: NDArray[np.complex128],
) -> tuple[NDArray[np.complex128], tuple[str, ...], NDArray[np.float64], str, bool]:
    """Return unitary stacks in the phase frame used by geometry fields."""

    deployment_mode = str(chip_payload.get("deployment_mode", "shared"))
    if deployment_mode != "per_pol_arm":
        field_amp = state.field.amplitudes
        n_pol = (
            int(np.asarray(field_amp).shape[2])
            if field_amp is not None and np.asarray(field_amp).ndim == 3
            else 1
        )
        if n_pol > 1:
            arr = np.asarray(field_amp, dtype=np.complex128)
            pol_power = np.sum(np.abs(arr) ** 2, axis=(0, 1))
            total_p = float(np.sum(pol_power))
            weights = (
                pol_power / total_p
                if total_p > 0.0
                else np.full(n_pol, 1.0 / float(n_pol), dtype=np.float64)
            )
            labels = (
                ("shared_A", "shared_B")
                if n_pol == 2
                else tuple(f"shared_{idx}" for idx in range(n_pol))
            )
            return (
                np.repeat(u_stack[np.newaxis, :, :, :], n_pol, axis=0),
                labels,
                weights.astype(np.float64, copy=False),
                deployment_mode,
                False,
            )
        return (
            u_stack[np.newaxis, :, :, :],
            ("shared",),
            np.ones(1, dtype=np.float64),
            deployment_mode,
            False,
        )

    if "u_stack_per_arm" not in chip_payload:
        raise ValueError(
            "sensitivity.detection_curve: chip.kernel_mzi_mesh reports "
            "deployment_mode='per_pol_arm' but did not publish u_stack_per_arm."
        )
    stacks = np.asarray(chip_payload["u_stack_per_arm"], dtype=np.complex128)
    if stacks.ndim != 4:
        raise ValueError(
            "sensitivity.detection_curve: u_stack_per_arm must have shape "
            f"(n_arm, n_modes, n_modes, n_wl); got {stacks.shape}."
        )
    if stacks.shape[0] <= 0:
        raise ValueError(
            "sensitivity.detection_curve: u_stack_per_arm must contain at "
            "least one deployed arm."
        )
    labels_raw = chip_payload.get("chip_channel_labels")
    labels = tuple(labels_raw) if labels_raw is not None else tuple(
        f"arm_{index}" for index in range(stacks.shape[0])
    )
    if len(labels) != stacks.shape[0]:
        raise ValueError(
            "sensitivity.detection_curve: chip_channel_labels length "
            f"{len(labels)} does not match u_stack_per_arm arm count "
            f"{stacks.shape[0]}."
        )
    geometry_stacks, phase_compensated = _geometry_field_unitary_stacks(
        chip_payload=chip_payload,
        deployed_stacks=stacks,
    )
    return (
        geometry_stacks,
        labels,
        _unitary_arm_weights(state, stacks.shape[0]),
        deployment_mode,
        phase_compensated,
    )


def _geometry_field_unitary_stacks(
    *,
    chip_payload: dict[str, Any],
    deployed_stacks: NDArray[np.complex128],
) -> tuple[NDArray[np.complex128], bool]:
    """Map deployed per-arm stacks into the ideal-geometry input phase frame.

    ``chip.kernel_mzi_mesh`` publishes ``u_stack_per_arm`` as the physical
    deployed stack, including each arm's diagonal input phase trim:
    ``U @ diag(correction)``. The sensitivity stage's ideal star/planet
    fields do not carry the static PM-fiber phases that the trim cancels.
    Multiplying the stack columns by ``conj(correction)`` makes
    ``U @ diag(correction)`` acting on the physical phased input
    equivalent to this returned stack acting on the real geometry field.
    """

    raw_correction = chip_payload.get("input_phase_correction")
    if raw_correction is None:
        return deployed_stacks, False
    correction = np.asarray(raw_correction, dtype=np.complex128)
    expected_shape = (deployed_stacks.shape[1], deployed_stacks.shape[0])
    if correction.shape != expected_shape:
        raise ValueError(
            "sensitivity.detection_curve: input_phase_correction has shape "
            f"{correction.shape}; expected {expected_shape} for u_stack_per_arm "
            f"shape {deployed_stacks.shape}."
        )
    inverse_static_phase = np.conj(correction).T[:, np.newaxis, :, np.newaxis]
    return deployed_stacks * inverse_static_phase, True


def _unitary_arm_weights(
    state: SimulationState,
    n_arms: int,
) -> NDArray[np.float64]:
    """Flux weights for incoherently combining deployed polarization arms."""

    equal = np.full(n_arms, 1.0 / float(n_arms), dtype=np.float64)
    amplitudes = state.field.amplitudes
    if amplitudes is None or amplitudes.ndim != 3 or amplitudes.shape[2] != n_arms:
        return equal
    powers = np.sum(np.abs(np.asarray(amplitudes)) ** 2, axis=(0, 1))
    total = float(np.sum(powers))
    if total <= 0.0 or not np.all(np.isfinite(powers)):
        return equal
    return np.asarray(powers, dtype=np.float64) / total


def _delay_line_diagnostic_payloads(state: SimulationState) -> tuple[dict[str, Any], ...]:
    """Return all field-applied geometric-delay diagnostic payloads in pipeline order."""

    payloads: list[dict[str, Any]] = []
    for name, payload in state.throughput.components.items():
        if not name.startswith("delay_line_loss"):
            continue
        if not isinstance(payload, dict):
            continue
        if (
            payload.get("field_applied_loss") is False
            or payload.get("field_amplitude_applied") is False
        ):
            continue
        per_aperture = payload.get("per_aperture")
        if isinstance(per_aperture, dict):
            if per_aperture.get("per_mode_field_amplitude_applied") is False:
                continue
            payloads.append(per_aperture)
    return tuple(payloads)


def _delay_line_diagnostic_payload(state: SimulationState) -> dict[str, Any] | None:
    """Return the newest geometric-delay diagnostic payload, if present."""

    payloads = _delay_line_diagnostic_payloads(state)
    return payloads[-1] if payloads else None


def _has_residual_starlight_profile(params: Any) -> bool:
    """Return True when a residual-starlight profile is configured."""

    return (
        bool(params.residual_starlight_contrast)
        or params.residual_starlight_table_path is not None
    )


def _validate_residual_starlight_inline_params(params: Any) -> None:
    """Validate inline residual-starlight profile parameters."""

    has_table = params.residual_starlight_table_path is not None
    has_separations = bool(params.residual_starlight_separations_mas)
    has_contrasts = bool(params.residual_starlight_contrast)
    if has_table and (has_separations or has_contrasts):
        raise ValueError(
            "residual_starlight_table_path cannot be combined with inline "
            "residual_starlight_separations_mas/residual_starlight_contrast."
        )
    if has_separations and not has_contrasts:
        raise ValueError(
            "residual_starlight_separations_mas requires "
            "residual_starlight_contrast."
        )
    if not has_contrasts:
        return

    separations = np.asarray(params.residual_starlight_separations_mas, dtype=float)
    contrasts = np.asarray(params.residual_starlight_contrast, dtype=float)
    _validate_residual_starlight_samples(
        separations_mas=separations,
        contrast=contrasts,
        source="inline residual_starlight_* params",
        allow_constant_without_separation=True,
    )


def _validate_residual_starlight_samples(
    *,
    separations_mas: NDArray[np.float64],
    contrast: NDArray[np.float64],
    source: str,
    allow_constant_without_separation: bool,
) -> None:
    """Validate radial residual-starlight contrast samples."""

    if contrast.ndim != 1 or contrast.size == 0:
        raise ValueError(f"{source}: contrast samples must be a non-empty 1-D array.")
    if not np.all(np.isfinite(contrast)) or np.any(contrast < 0.0):
        raise ValueError(f"{source}: contrast samples must be finite and non-negative.")

    if separations_mas.size == 0:
        if allow_constant_without_separation and contrast.size == 1:
            return
        raise ValueError(
            f"{source}: multiple contrast samples require matching "
            "separation_mas samples."
        )
    if separations_mas.ndim != 1:
        raise ValueError(f"{source}: separation_mas samples must be a 1-D array.")
    if separations_mas.size != contrast.size:
        raise ValueError(
            f"{source}: separation_mas and contrast samples must have the same "
            f"length ({separations_mas.size} != {contrast.size})."
        )
    if not np.all(np.isfinite(separations_mas)) or np.any(separations_mas < 0.0):
        raise ValueError(
            f"{source}: separation_mas samples must be finite and non-negative."
        )
    if separations_mas.size > 1 and np.any(np.diff(separations_mas) <= 0.0):
        raise ValueError(
            f"{source}: separation_mas samples must be strictly increasing."
        )


def _residual_starlight_profile_for_grid(
    *,
    params: Any,
    separations_mas: NDArray[np.float64],
    wavelength_grid_um: NDArray[np.float64],
    wavelength_weights: NDArray[np.float64],
    config_dir: Path | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Return residual-starlight contrast sampled on the sensitivity grid."""

    if not _has_residual_starlight_profile(params):
        return np.zeros_like(separations_mas, dtype=np.float64), {
            "applied": False,
            "source": None,
            "table_path": None,
            "combine_mode": params.residual_starlight_combine_mode,
            "wavelengths_um": None,
            "wavelength_weights": None,
            "contrast_by_wavelength": None,
        }

    if params.residual_starlight_table_path is not None:
        table_path = _resolve_residual_starlight_table_path(
            params.residual_starlight_table_path,
            config_dir=config_dir,
        )
        (
            profile_separations,
            profile_wavelengths_um,
            profile_contrast,
        ) = _read_residual_starlight_table(table_path)
        source = f"table:{table_path}"
        table_path_out = str(table_path)
    else:
        profile_separations = np.asarray(
            params.residual_starlight_separations_mas,
            dtype=np.float64,
        )
        profile_wavelengths_um = np.array((), dtype=np.float64)
        profile_contrast = np.asarray(
            params.residual_starlight_contrast,
            dtype=np.float64,
        )
        source = "inline"
        table_path_out = None

    profile, contrast_by_wavelength = _interpolate_residual_starlight_profile(
        input_separations_mas=profile_separations,
        input_wavelengths_um=profile_wavelengths_um,
        input_contrast=profile_contrast,
        output_separations_mas=separations_mas,
        output_wavelengths_um=wavelength_grid_um,
        output_wavelength_weights=wavelength_weights,
    )
    return profile, {
        "applied": True,
        "source": source,
        "table_path": table_path_out,
        "combine_mode": params.residual_starlight_combine_mode,
        "interpolation": (
            "constant" if profile_contrast.size == 1
            else (
                "bilinear contrast vs separation_mas and wavelength_um "
                "with endpoint clamping"
                if profile_contrast.ndim == 2
                else "linear contrast vs separation_mas with endpoint clamping"
            )
        ),
        "wavelengths_um": (
            None if contrast_by_wavelength is None
            else tuple(float(v) for v in wavelength_grid_um)
        ),
        "wavelength_weights": (
            None if contrast_by_wavelength is None
            else tuple(float(v) for v in wavelength_weights)
        ),
        "contrast_by_wavelength": contrast_by_wavelength,
    }


def _angular_jitter_convolve_profile(
    profile: NDArray[np.float64],
    *,
    separations_mas: NDArray[np.float64],
    sigma_mas: float,
) -> NDArray[np.float64]:
    """Gaussian-smooth a radial profile by an RMS pointing jitter in mas."""

    values = np.asarray(profile, dtype=np.float64)
    if float(sigma_mas) <= 0.0:
        return values.astype(np.float64, copy=True)
    if values.shape[-1] != separations_mas.size:
        raise ValueError(
            "angular jitter convolution requires the last profile axis to "
            f"match separations_mas ({values.shape[-1]} != "
            f"{separations_mas.size})."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("angular jitter convolution profile values must be finite.")
    weights = _angular_jitter_kernel(
        separations_mas=separations_mas,
        sigma_mas=float(sigma_mas),
    )
    return np.tensordot(values, weights.T, axes=([-1], [0])).astype(
        np.float64,
        copy=False,
    )


def _angular_jitter_kernel(
    *,
    separations_mas: NDArray[np.float64],
    sigma_mas: float,
) -> NDArray[np.float64]:
    """Return the Gaussian smoothing matrix for a profile on a 1-D grid.

    The profile is linearly interpolated onto a fine grid (step sigma/8
    within 6 sigma of every node, plus the nodes), and the Gaussian is
    integrated there with trapezoid weights, so nonuniform node spacing
    does not bias the average toward the densely sampled side (review
    2026-11-07 row 30). Rows are normalized over the grid's own range.
    """

    separations = np.asarray(separations_mas, dtype=np.float64)
    if separations.ndim != 1 or separations.size == 0:
        raise ValueError("separations_mas must be a non-empty 1-D grid.")
    if not np.all(np.isfinite(separations)):
        raise ValueError("separations_mas must be finite.")
    if not math.isfinite(float(sigma_mas)) or sigma_mas <= 0.0:
        raise ValueError("sigma_mas must be finite and positive.")
    if separations.size == 1:
        return np.ones((1, 1), dtype=np.float64)
    sigma = float(sigma_mas)
    offsets = sigma * np.linspace(-6.0, 6.0, 97)
    fine = np.unique(np.concatenate([
        separations,
        np.clip(
            (separations[:, np.newaxis] + offsets[np.newaxis, :]).ravel(),
            separations[0],
            separations[-1],
        ),
    ]))
    spacing = np.diff(fine)
    trapezoid = 0.5 * (
        np.concatenate(([0.0], spacing)) + np.concatenate((spacing, [0.0]))
    )
    weights = (
        np.exp(-0.5 * ((separations[:, np.newaxis] - fine[np.newaxis, :]) / sigma) ** 2)
        * trapezoid[np.newaxis, :]
    )
    weights /= np.sum(weights, axis=1, keepdims=True)
    # Linear interpolation from the nodes onto the fine grid, column by node.
    interpolation = np.stack(
        [np.interp(fine, separations, column) for column in np.eye(separations.size)],
        axis=1,
    )
    return weights @ interpolation


def _resolve_pointing_jitter_rms_mas(
    *,
    state: SimulationState,
    params: Any,
) -> tuple[float, str]:
    """Resolve pointing jitter from params or upstream wavefront diagnostics."""

    configured = params.pointing_jitter_rms_mas
    if configured is not None:
        return float(configured), "params.pointing_jitter_rms_mas"
    for name, payload in reversed(tuple(state.wavefront.components.items())):
        if not isinstance(payload, dict) or "pointing_jitter_rms_mas" not in payload:
            continue
        value = float(payload["pointing_jitter_rms_mas"])
        if value < 0.0 or not math.isfinite(value):
            raise ValueError(
                "sensitivity.detection_curve: upstream wavefront component "
                f"{name!r} reported invalid pointing_jitter_rms_mas={value!r}."
            )
        return value, f"wavefront:{name}.pointing_jitter_rms_mas"
    return 0.0, "none"


def _interpolate_residual_starlight_profile(
    *,
    input_separations_mas: NDArray[np.float64],
    input_wavelengths_um: NDArray[np.float64],
    input_contrast: NDArray[np.float64],
    output_separations_mas: NDArray[np.float64],
    output_wavelengths_um: NDArray[np.float64],
    output_wavelength_weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Interpolate a radial residual-starlight profile onto a target grid."""

    if input_contrast.ndim == 1:
        _validate_residual_starlight_samples(
            separations_mas=input_separations_mas,
            contrast=input_contrast,
            source="residual starlight profile",
            allow_constant_without_separation=True,
        )
        if input_contrast.size == 1:
            return np.full_like(
                output_separations_mas,
                float(input_contrast[0]),
                dtype=np.float64,
            ), None
        return np.interp(
            output_separations_mas,
            input_separations_mas,
            input_contrast,
        ).astype(np.float64, copy=False), None

    _validate_residual_starlight_surface(
        separations_mas=input_separations_mas,
        wavelengths_um=input_wavelengths_um,
        contrast=input_contrast,
        source="residual starlight profile",
    )
    if output_wavelengths_um.ndim != 1 or output_wavelengths_um.size == 0:
        raise ValueError(
            "residual starlight wavelength interpolation requires a non-empty "
            "1-D output wavelength grid."
        )
    if output_wavelength_weights.shape != output_wavelengths_um.shape:
        raise ValueError(
            "residual starlight wavelength weights must match the output "
            "wavelength grid."
        )
    interp_by_input_wavelength = np.stack(
        [
            np.interp(
                output_separations_mas,
                input_separations_mas,
                input_contrast[:, wavelength_index],
            )
            for wavelength_index in range(input_wavelengths_um.size)
        ],
        axis=1,
    )
    contrast_by_wavelength = np.stack(
        [
            np.interp(
                output_wavelengths_um,
                input_wavelengths_um,
                interp_by_input_wavelength[sep_index, :],
            )
            for sep_index in range(output_separations_mas.size)
        ],
        axis=0,
    ).astype(np.float64, copy=False)
    band_profile = np.average(
        contrast_by_wavelength,
        axis=1,
        weights=output_wavelength_weights,
    ).astype(np.float64, copy=False)
    return band_profile, contrast_by_wavelength


def _validate_residual_starlight_surface(
    *,
    separations_mas: NDArray[np.float64],
    wavelengths_um: NDArray[np.float64],
    contrast: NDArray[np.float64],
    source: str,
) -> None:
    """Validate a wavelength-resolved residual-starlight contrast surface."""

    _validate_residual_starlight_samples(
        separations_mas=separations_mas,
        contrast=np.ones(separations_mas.size, dtype=np.float64),
        source=source,
        allow_constant_without_separation=False,
    )
    if wavelengths_um.ndim != 1 or wavelengths_um.size == 0:
        raise ValueError(
            f"{source}: wavelength_um samples must be a non-empty 1-D array."
        )
    if not np.all(np.isfinite(wavelengths_um)) or np.any(wavelengths_um <= 0.0):
        raise ValueError(f"{source}: wavelength_um samples must be finite and positive.")
    if wavelengths_um.size > 1 and np.any(np.diff(wavelengths_um) <= 0.0):
        raise ValueError(f"{source}: wavelength_um samples must be strictly increasing.")
    if contrast.shape != (separations_mas.size, wavelengths_um.size):
        raise ValueError(
            f"{source}: contrast surface shape {contrast.shape} must equal "
            f"(n_separation, n_wavelength)=({separations_mas.size}, "
            f"{wavelengths_um.size})."
        )
    if not np.all(np.isfinite(contrast)) or np.any(contrast < 0.0):
        raise ValueError(f"{source}: contrast surface must be finite and non-negative.")


def _residual_starlight_wavelength_weights(
    state: SimulationState,
    wavelength_grid_um: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return normalized spectral weights for band-averaging residual contrast."""

    wavelengths = np.asarray(wavelength_grid_um, dtype=np.float64)
    if wavelengths.ndim != 1 or wavelengths.size == 0:
        raise ValueError("residual starlight wavelength grid must be non-empty and 1-D.")
    weights = _wavelength_bin_widths_um(wavelengths)
    transmission = state.throughput.transmission_fraction
    if transmission and len(transmission) == wavelengths.size:
        transmission_arr = np.asarray(transmission, dtype=np.float64)
        finite = np.isfinite(transmission_arr) & (transmission_arr >= 0.0)
        if np.any(finite):
            weights = weights * np.where(finite, transmission_arr, 0.0)
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        weights = np.ones(wavelengths.size, dtype=np.float64)
        total = float(weights.size)
    return weights / total


def _wavelength_bin_widths_um(wavelength_grid_um: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return positive bin widths for a wavelength grid in microns."""

    wavelengths = np.asarray(wavelength_grid_um, dtype=np.float64)
    if wavelengths.size == 1:
        return np.ones(1, dtype=np.float64)
    widths = np.gradient(wavelengths)
    widths = np.abs(np.asarray(widths, dtype=np.float64))
    if not np.all(np.isfinite(widths)) or np.any(widths <= 0.0):
        return np.ones(wavelengths.size, dtype=np.float64)
    return widths


def _apply_residual_starlight_to_effective_null(
    *,
    base_effective_null: float,
    residual_profile: NDArray[np.float64],
    combine_mode: Literal["max", "add", "replace"],
) -> NDArray[np.float64]:
    """Combine chip/disk leakage with an external residual-starlight profile."""

    base_profile = np.full_like(
        residual_profile,
        float(base_effective_null),
        dtype=np.float64,
    )
    if combine_mode == "max":
        return np.maximum(base_profile, residual_profile)
    if combine_mode == "add":
        return base_profile + residual_profile
    if combine_mode == "replace":
        return residual_profile.astype(np.float64, copy=True)
    raise ValueError(f"Unsupported residual_starlight_combine_mode: {combine_mode!r}")


def _opd_leakage_fraction(opd_rms_nm: float, wavelength_m: float) -> float:
    """Small-phase null leakage charged for dark-port trim residuals.

    Photon-counting focal-plane control heritage (e.g. MEC/SCExAO speckle
    nulling) motivates a slow science-port setpoint trim. Its residual bias
    and deliberate dither are known OPD terms, so their leakage is charged
    directly. They add no variance of their own, only the bias cross term
    with the random piston (see the null-instability block in ``apply``).
    """

    if opd_rms_nm < 0.0 or not math.isfinite(float(opd_rms_nm)):
        raise ValueError("opd_rms_nm must be finite and non-negative.")
    if wavelength_m <= 0.0 or not math.isfinite(float(wavelength_m)):
        raise ValueError("wavelength_m must be finite and positive.")
    phase_rad = 2.0 * math.pi * float(opd_rms_nm) * 1.0e-9 / float(wavelength_m)
    return float((phase_rad * phase_rad) / 4.0)


def _effective_null_scalar_from_curve(
    *,
    effective_null_curve: NDArray[np.float64],
    separations_mas: NDArray[np.float64],
    scene_planet_separation_mas: float | None,
) -> tuple[float, str]:
    """Return the scene-appropriate scalar null for legacy consumers."""

    if effective_null_curve.size == 0:
        raise ValueError("effective_null_curve must be non-empty.")
    if scene_planet_separation_mas is None:
        return (
            float(np.max(effective_null_curve)),
            "max(effective_null_with_disk_by_separation)",
        )
    return (
        float(
            np.interp(
                float(scene_planet_separation_mas),
                separations_mas,
                effective_null_curve,
            )
        ),
        "interpolated at scene.planet_separation_mas",
    )


def _read_residual_starlight_table(
    table_path: Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Read a residual-starlight contrast table from CSV."""

    try:
        with table_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(
                    f"residual starlight table {table_path} has no header row."
                )
            column_lookup = {
                name.strip().lower(): name for name in reader.fieldnames
            }
            separation_column = _first_present_column(
                column_lookup,
                _RESIDUAL_SEPARATION_COLUMNS,
                table_path,
            )
            contrast_column = _first_present_column(
                column_lookup,
                _RESIDUAL_CONTRAST_COLUMNS,
                table_path,
            )
            wavelength_column = _optional_present_column(
                column_lookup,
                _RESIDUAL_WAVELENGTH_COLUMNS,
            )
            rows = []
            for row in reader:
                separation = float(row[separation_column])
                contrast = float(row[contrast_column])
                if wavelength_column is None:
                    rows.append((separation, contrast))
                else:
                    rows.append((separation, float(row[wavelength_column]), contrast))
    except OSError as exc:
        raise OSError(
            f"Could not read residual starlight table {table_path}."
        ) from exc
    except ValueError as exc:
        raise ValueError(
            f"Invalid residual starlight table {table_path}: {exc}"
        ) from exc

    if not rows:
        raise ValueError(f"residual starlight table {table_path} contains no rows.")
    if len(rows[0]) == 3:
        return _residual_starlight_surface_from_rows(table_path, rows)

    ordered_rows = sorted(rows, key=lambda item: item[0])
    separations = np.asarray(
        [separation for separation, _contrast in ordered_rows],
        dtype=np.float64,
    )
    contrasts = np.asarray(
        [contrast for _separation, contrast in ordered_rows],
        dtype=np.float64,
    )
    _validate_residual_starlight_samples(
        separations_mas=separations,
        contrast=contrasts,
        source=f"residual starlight table {table_path}",
        allow_constant_without_separation=False,
    )
    return separations, np.array((), dtype=np.float64), contrasts


def _residual_starlight_surface_from_rows(
    table_path: Path,
    rows: list[tuple[float, float, float]],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return sorted separation/wavelength grids and contrast surface."""

    separations = np.asarray(sorted({row[0] for row in rows}), dtype=np.float64)
    wavelengths = np.asarray(sorted({row[1] for row in rows}), dtype=np.float64)
    contrast = np.full(
        (separations.size, wavelengths.size),
        np.nan,
        dtype=np.float64,
    )
    separation_index = {float(value): index for index, value in enumerate(separations)}
    wavelength_index = {float(value): index for index, value in enumerate(wavelengths)}
    for separation, wavelength, value in rows:
        i_sep = separation_index[float(separation)]
        i_wavelength = wavelength_index[float(wavelength)]
        if np.isfinite(contrast[i_sep, i_wavelength]):
            raise ValueError(
                "duplicate residual starlight table row for "
                f"separation_mas={separation} and wavelength_um={wavelength}."
            )
        contrast[i_sep, i_wavelength] = float(value)
    if np.any(~np.isfinite(contrast)):
        raise ValueError(
            "wavelength-resolved residual starlight tables must contain a "
            "complete separation_mas × wavelength_um grid."
        )
    _validate_residual_starlight_surface(
        separations_mas=separations,
        wavelengths_um=wavelengths,
        contrast=contrast,
        source=f"residual starlight table {table_path}",
    )
    return separations, wavelengths, contrast


def _first_present_column(
    column_lookup: dict[str, str],
    candidates: tuple[str, ...],
    table_path: Path,
) -> str:
    """Return the first supported CSV column present in a table."""

    for candidate in candidates:
        if candidate in column_lookup:
            return column_lookup[candidate]
    raise ValueError(
        f"{table_path} must include one of columns {', '.join(candidates)}."
    )


def _optional_present_column(
    column_lookup: dict[str, str],
    candidates: tuple[str, ...],
) -> str | None:
    """Return the first supported CSV column present, if any."""

    for candidate in candidates:
        if candidate in column_lookup:
            return column_lookup[candidate]
    return None


def _resolve_residual_starlight_table_path(
    path_str: str,
    *,
    config_dir: Path | None = None,
) -> Path:
    """Resolve a residual-starlight CSV path from config, cwd, or package roots."""

    candidate = Path(path_str).expanduser()
    if candidate.is_absolute():
        return candidate
    if config_dir is not None:
        config_relative = (config_dir / candidate).resolve()
        if config_relative.exists():
            return config_relative
    if candidate.exists():
        return candidate
    package_root = Path(__file__).resolve().parents[2]
    project_root = package_root.parent
    for base in (project_root, package_root):
        resolved = base / candidate
        if resolved.exists():
            return resolved
    return candidate


def _config_dir_from_context(context: Any) -> Path | None:
    source_path = getattr(context, "source_path", None)
    if source_path is None:
        return None
    return Path(source_path).expanduser().resolve().parent


def _ideal_realized_null_for_stack(
    *,
    u_stack: NDArray[np.complex128],
    stellar_field: NDArray[np.complex128],
    dark_indices: NDArray[np.intp],
    wavelength_weights: NDArray[np.float64],
    bright_indices: NDArray[np.intp] | None = None,
    return_per_port_power: bool = False,
) -> RealizedNullResult:
    """Chip-only realized-null summary for one deployed arm stack."""

    from nullsim.physics.realized_null import (  # noqa: WPS433
        _chip_bright_kilo_denom as _cn_bright_denom,
        _chip_null_depth as _cn,
        _chip_null_depth_kilo as _cn_kilo,
    )

    n_modes = u_stack.shape[1]
    n_wl = u_stack.shape[2]
    field = np.asarray(stellar_field, dtype=np.complex128)
    if field.ndim == 1:
        if field.shape != (n_modes,):
            raise ValueError(
                "sensitivity.detection_curve: stellar_field shape "
                f"{field.shape} must equal (M,) = ({n_modes},)."
            )
        fields_per_az_wl = np.broadcast_to(
            field[np.newaxis, np.newaxis, :],
            (1, n_wl, n_modes),
        )
    elif field.ndim == 2:
        if field.shape[1] != n_modes:
            raise ValueError(
                "sensitivity.detection_curve: stellar_field shape "
                f"{field.shape} must end in M = {n_modes}."
            )
        fields_per_az_wl = np.broadcast_to(
            field[:, np.newaxis, :],
            (field.shape[0], n_wl, n_modes),
        )
    elif field.ndim == 3:
        if field.shape[1:] != (n_wl, n_modes):
            raise ValueError(
                "sensitivity.detection_curve: stellar_field shape "
                f"{field.shape} must be (n_az, n_wl, M) with "
                f"(n_wl, M)=({n_wl}, {n_modes})."
            )
        fields_per_az_wl = field
    else:
        raise ValueError(
            "sensitivity.detection_curve: stellar_field must be 1-D, 2-D, or 3-D."
        )
    n_az = int(fields_per_az_wl.shape[0])
    ideal_per_wl_az = np.array(
        [
            [
                _cn(u_stack[:, :, k], fields_per_az_wl[az_idx, k], dark_indices)
                for az_idx in range(n_az)
            ]
            for k in range(n_wl)
        ],
        dtype=np.float64,
    )
    ideal_bright_per_wl_az = np.array(
        [
            [
                _cn_bright_denom(
                    u_stack[:, :, k],
                    fields_per_az_wl[az_idx, k],
                    dark_indices,
                    bright_indices=bright_indices,
                )
                for az_idx in range(n_az)
            ]
            for k in range(n_wl)
        ],
        dtype=np.float64,
    )
    ideal_per_wl_az.setflags(write=False)
    ideal_bright_per_wl_az.setflags(write=False)
    ideal = float(wavelength_weights @ np.mean(ideal_per_wl_az, axis=1))
    ideal_kilo = float(wavelength_weights @ np.array([
        np.mean([
            _cn_kilo(
                u_stack[:, :, k],
                fields_per_az_wl[az_idx, k],
                dark_indices,
                bright_indices=bright_indices,
            )
            for az_idx in range(n_az)
        ])
        for k in range(n_wl)
    ]))
    static_per_port_wl: NDArray[np.float64] | None = None
    bias_dark_response: NDArray[np.complex128] | None = None
    if return_per_port_power:
        static_per_port_wl = np.zeros((len(dark_indices), n_wl), dtype=np.float64)
        bias_dark_response = np.zeros(
            (n_az, n_wl, len(dark_indices), n_modes), dtype=np.complex128
        )
        for k in range(n_wl):
            u_dk = u_stack[dark_indices, :, k]
            for az_idx in range(n_az):
                field_az = fields_per_az_wl[az_idx, k]
                out_s = u_stack[:, :, k] @ field_az
                pwr_s = np.abs(out_s) ** 2
                tot_s = float(np.sum(pwr_s))
                if tot_s > 0.0:
                    static_per_port_wl[:, k] += pwr_s[dark_indices] / tot_s
                    bias_dark_response[az_idx, k] = (
                        u_dk * field_az[np.newaxis, :] / math.sqrt(tot_s)
                    )
            static_per_port_wl[:, k] /= max(n_az, 1)
        static_per_port_wl.setflags(write=False)
        bias_dark_response.setflags(write=False)
    return RealizedNullResult(
        mean_null_depth=ideal,
        median_null_depth=ideal,
        std_null_depth=0.0,
        null_instability=0.0,
        ideal_null_depth=ideal,
        ideal_null_depth_kilo=ideal_kilo,
        mean_null_depth_kilo=ideal_kilo,
        n_samples=0,
        n_azimuths=n_az,
        n_realizations_per_azimuth=0,
        ideal_by_wavelength=ideal_per_wl_az,
        ideal_bright_by_wavelength=ideal_bright_per_wl_az,
        bias_dark_response=bias_dark_response,
        mean_dark_power_by_port_wl=static_per_port_wl,
    )


def _combine_realized_null_results(
    results: Sequence[RealizedNullResult],
    weights: NDArray[np.float64],
    wavelength_weights: NDArray[np.float64],
    arm_wl_weights: NDArray[np.float64] | None = None,
) -> RealizedNullResult:
    """Incoherently combine per-arm realized-null distributions.

    Arm dark power adds (flux-weighted samples, paired by draw), then the
    band statistics follow :func:`band_leakage_statistics`. When per-(arm, wl)
    joint photon weights ``arm_wl_weights`` are supplied, each wavelength bin
    combines arms with that bin's exact polarization share before integrating
    over wavelength.
    """

    if len(results) == 1:
        return results[0]
    weights_arr = np.asarray(weights, dtype=np.float64)
    n_arms = len(results)
    use_joint = (
        arm_wl_weights is not None
        and np.asarray(arm_wl_weights, dtype=np.float64).shape[0] == n_arms
    )
    if use_joint:
        aw = np.asarray(arm_wl_weights, dtype=np.float64)
        eff_wl_weights = np.sum(aw, axis=0)
        wl_tot_sum = float(np.sum(eff_wl_weights))
        if wl_tot_sum > 0.0:
            eff_wl_weights = eff_wl_weights / wl_tot_sum
        else:
            eff_wl_weights = np.asarray(wavelength_weights, dtype=np.float64)
        arm_tot = np.sum(aw, axis=1)
        arm_tot_sum = float(np.sum(arm_tot))
        eff_arm_weights = arm_tot / arm_tot_sum if arm_tot_sum > 0.0 else weights_arr
        wl_denom = np.sum(aw, axis=0, keepdims=True)
        arm_share_aw = np.where(
            wl_denom > 0.0,
            aw / np.where(wl_denom > 0.0, wl_denom, 1.0),
            eff_arm_weights[:, np.newaxis],
        )
    else:
        eff_wl_weights = np.asarray(wavelength_weights, dtype=np.float64)
        eff_arm_weights = weights_arr
        arm_share_aw = None

    def weighted(attr: str) -> float:
        return float(sum(
            float(weight) * float(getattr(result, attr))
            for weight, result in zip(eff_arm_weights, results, strict=True)
        ))

    def _combine_ideal_per_wl() -> tuple[
        float,
        float,
        NDArray[np.float64] | None,
        NDArray[np.float64] | None,
    ]:
        ideal_wls = [r.ideal_by_wavelength for r in results]
        if all(arr is not None for arr in ideal_wls):
            ideal_arrs = [
                np.asarray(arr, dtype=np.float64)
                for arr in ideal_wls
                if arr is not None
            ]
            wl_shape = ideal_arrs[0].shape
            if len(wl_shape) in (1, 2) and all(a.shape == wl_shape for a in ideal_arrs):
                n_wl_ideal = wl_shape[0]
                is_2d = len(wl_shape) == 2
                if arm_share_aw is not None and arm_share_aw.shape[1] == n_wl_ideal:
                    comb_ideal = sum(
                        (arm_share_aw[arm_idx, :, np.newaxis] if is_2d else arm_share_aw[arm_idx])
                        * arr
                        for arm_idx, arr in enumerate(ideal_arrs)
                    )
                else:
                    comb_ideal = sum(
                        float(w) * arr
                        for w, arr in zip(eff_arm_weights, ideal_arrs, strict=True)
                    )
                w_band = (
                    eff_wl_weights
                    if eff_wl_weights.size == n_wl_ideal
                    else np.full(n_wl_ideal, 1.0 / max(n_wl_ideal, 1), dtype=np.float64)
                )
                ideal_per_wl_mean = np.mean(comb_ideal, axis=1) if is_2d else comb_ideal
                ideal_scalar = float(w_band @ ideal_per_wl_mean)
                ideal_brights = [r.ideal_bright_by_wavelength for r in results]
                if all(arr is not None for arr in ideal_brights):
                    bright_arrs = [
                        np.asarray(arr, dtype=np.float64)
                        for arr in ideal_brights
                        if arr is not None
                    ]
                    if all(a.shape == wl_shape for a in bright_arrs):
                        if arm_share_aw is not None and arm_share_aw.shape[1] == n_wl_ideal:
                            comb_bright = sum(
                                (
                                    arm_share_aw[arm_idx, :, np.newaxis]
                                    if is_2d
                                    else arm_share_aw[arm_idx]
                                )
                                * arr
                                for arm_idx, arr in enumerate(bright_arrs)
                            )
                        else:
                            comb_bright = sum(
                                float(w) * arr
                                for w, arr in zip(eff_arm_weights, bright_arrs, strict=True)
                            )
                        kilo_arr = np.where(
                            comb_bright > 0.0,
                            comb_ideal / np.where(comb_bright > 0.0, comb_bright, 1.0),
                            0.0,
                        )
                        kilo_per_wl_mean = np.mean(kilo_arr, axis=1) if is_2d else kilo_arr
                        ideal_kilo_scalar = float(w_band @ kilo_per_wl_mean)
                        comb_ideal = np.asarray(comb_ideal, dtype=np.float64)
                        comb_bright = np.asarray(comb_bright, dtype=np.float64)
                        comb_ideal.setflags(write=False)
                        comb_bright.setflags(write=False)
                        return ideal_scalar, ideal_kilo_scalar, comb_ideal, comb_bright
                comb_ideal = np.asarray(comb_ideal, dtype=np.float64)
                comb_ideal.setflags(write=False)
                if all(
                    float(r.ideal_null_depth) > 0.0 and float(r.ideal_null_depth_kilo) > 0.0
                    for r in results
                ):
                    bright_ideal_comb = float(sum(
                        float(w) * float(r.ideal_null_depth) / float(r.ideal_null_depth_kilo)
                        for w, r in zip(eff_arm_weights, results, strict=True)
                    ))
                    ideal_kilo_scalar = (
                        ideal_scalar / bright_ideal_comb if bright_ideal_comb > 0.0 else 0.0
                    )
                else:
                    ideal_kilo_scalar = weighted("ideal_null_depth_kilo")
                return ideal_scalar, ideal_kilo_scalar, comb_ideal, None
        ideal_scalar = weighted("ideal_null_depth")
        if all(
            float(r.ideal_null_depth) > 0.0 and float(r.ideal_null_depth_kilo) > 0.0
            for r in results
        ):
            bright_ideal_comb = float(sum(
                float(w) * float(r.ideal_null_depth) / float(r.ideal_null_depth_kilo)
                for w, r in zip(eff_arm_weights, results, strict=True)
            ))
            ideal_kilo_scalar = (
                ideal_scalar / bright_ideal_comb if bright_ideal_comb > 0.0 else 0.0
            )
        else:
            ideal_kilo_scalar = weighted("ideal_null_depth_kilo")
        return ideal_scalar, ideal_kilo_scalar, None, None

    ideal_null_comb, ideal_kilo_comb, comb_ideal_wl, comb_ideal_bright_wl = (
        _combine_ideal_per_wl()
    )

    samples = [result.samples_by_wavelength for result in results]
    if all(sample is not None for sample in samples):
        sample_arrays = [
            np.asarray(sample, dtype=np.float64)
            for sample in samples
            if sample is not None
        ]
        first_shape = sample_arrays[0].shape
        if all(sample.shape == first_shape for sample in sample_arrays):
            combined_samples = np.zeros(first_shape, dtype=np.float64)
            for arm_idx, (weight, sample) in enumerate(
                zip(eff_arm_weights, sample_arrays, strict=True)
            ):
                if arm_share_aw is not None and arm_share_aw.shape[1] == first_shape[0]:
                    combined_samples += arm_share_aw[arm_idx, :, np.newaxis] * sample
                else:
                    combined_samples += float(weight) * sample
            n_azimuths = max(result.n_azimuths for result in results)
            band_mean, band_rms = band_leakage_statistics(
                combined_samples, eff_wl_weights, n_azimuths,
            )
            all_samples = combined_samples.reshape(-1)

            bright_samples = [result.samples_by_wavelength_bright for result in results]
            kilo_samples = [result.samples_by_wavelength_kilo for result in results]
            if all(b is not None for b in bright_samples) and all(
                np.asarray(b, dtype=np.float64).shape == first_shape
                for b in bright_samples
                if b is not None
            ):
                combined_bright = np.zeros(first_shape, dtype=np.float64)
                for arm_idx, (weight, b_raw) in enumerate(
                    zip(eff_arm_weights, bright_samples, strict=True)
                ):
                    b_arr = np.asarray(b_raw, dtype=np.float64)
                    if arm_share_aw is not None and arm_share_aw.shape[1] == first_shape[0]:
                        combined_bright += arm_share_aw[arm_idx, :, np.newaxis] * b_arr
                    else:
                        combined_bright += float(weight) * b_arr
                combined_kilo = np.where(
                    combined_bright > 0.0,
                    combined_samples
                    / np.where(combined_bright > 0.0, combined_bright, 1.0),
                    0.0,
                )
                mean_kilo = float(eff_wl_weights @ np.mean(combined_kilo, axis=1))
            elif all(sample is not None for sample in kilo_samples):
                kilo_arrays = [
                    np.asarray(sample, dtype=np.float64)
                    for sample in kilo_samples
                    if sample is not None
                ]
                if all(sample.shape == first_shape for sample in kilo_arrays):
                    # Legacy fallback for synthetic fixtures without explicit
                    # bright-power denominators.
                    if all(
                        bool(np.all((s > 0.0) & (k > 0.0)))
                        for s, k in zip(sample_arrays, kilo_arrays, strict=True)
                    ):
                        combined_bright = np.zeros(first_shape, dtype=np.float64)
                        for arm_idx, (weight, s_arr, k_arr) in enumerate(
                            zip(eff_arm_weights, sample_arrays, kilo_arrays, strict=True)
                        ):
                            bright_proxy = s_arr / k_arr
                            if arm_share_aw is not None and arm_share_aw.shape[1] == first_shape[0]:
                                combined_bright += arm_share_aw[arm_idx, :, np.newaxis] * bright_proxy
                            else:
                                combined_bright += float(weight) * bright_proxy
                        combined_kilo = np.where(
                            combined_bright > 0.0,
                            combined_samples / np.where(combined_bright > 0.0, combined_bright, 1.0),
                            0.0,
                        )
                    else:
                        combined_kilo = np.zeros(first_shape, dtype=np.float64)
                        for arm_idx, (weight, sample) in enumerate(
                            zip(eff_arm_weights, kilo_arrays, strict=True)
                        ):
                            if arm_share_aw is not None and arm_share_aw.shape[1] == first_shape[0]:
                                combined_kilo += arm_share_aw[arm_idx, :, np.newaxis] * sample
                            else:
                                combined_kilo += float(weight) * sample
                    mean_kilo = float(
                        eff_wl_weights @ np.mean(combined_kilo, axis=1)
                    )
                else:
                    mean_kilo = weighted("mean_null_depth_kilo")
            else:
                mean_kilo = weighted("mean_null_depth_kilo")

            port_powers = [r.mean_dark_power_by_port_wl for r in results]
            if all(p is not None for p in port_powers):
                p_arrs = [np.asarray(p, dtype=np.float64) for p in port_powers]
                if arm_share_aw is not None and all(
                    p.ndim == 2 and p.shape[1] == arm_share_aw.shape[1] for p in p_arrs
                ):
                    combined_port_power = sum(
                        arm_share_aw[arm_idx, np.newaxis, :] * p
                        for arm_idx, p in enumerate(p_arrs)
                    )
                else:
                    combined_port_power = sum(
                        float(w) * p
                        for w, p in zip(eff_arm_weights, p_arrs, strict=True)
                    )
            else:
                combined_port_power = None
            return RealizedNullResult(
                mean_null_depth=band_mean,
                median_null_depth=float(np.median(all_samples)),
                std_null_depth=float(np.std(all_samples)),
                null_instability=band_rms / band_mean if band_mean > 0.0 else 0.0,
                null_fluctuation_rms=band_rms,
                ideal_null_depth=ideal_null_comb,
                ideal_null_depth_kilo=ideal_kilo_comb,
                mean_null_depth_kilo=mean_kilo,
                n_samples=int(all_samples.size),
                n_azimuths=n_azimuths,
                n_realizations_per_azimuth=max(
                    result.n_realizations_per_azimuth for result in results
                ),
                ideal_by_wavelength=comb_ideal_wl,
                ideal_bright_by_wavelength=comb_ideal_bright_wl,
                mean_dark_power_by_port_wl=combined_port_power,
            )

    # Zero-MC / unpaired fallback (no stored samples): arms treated as fully
    # correlated, which bounds the combined RMS from above.
    is_zero_mc = all(r.n_samples == 0 for r in results) and comb_ideal_wl is not None
    mean = ideal_null_comb if is_zero_mc else weighted("mean_null_depth")
    median_fb = ideal_null_comb if is_zero_mc else weighted("median_null_depth")
    rms = weighted("null_fluctuation_rms")
    port_powers_fallback = [r.mean_dark_power_by_port_wl for r in results]
    if all(p is not None for p in port_powers_fallback):
        p_fb_arrs = [np.asarray(p, dtype=np.float64) for p in port_powers_fallback]
        if arm_share_aw is not None and all(
            p.ndim == 2 and p.shape[1] == arm_share_aw.shape[1] for p in p_fb_arrs
        ):
            combined_port_power_fallback = sum(
                arm_share_aw[arm_idx, np.newaxis, :] * p
                for arm_idx, p in enumerate(p_fb_arrs)
            )
        else:
            combined_port_power_fallback = sum(
                float(w) * p
                for w, p in zip(eff_arm_weights, p_fb_arrs, strict=True)
            )
    else:
        combined_port_power_fallback = None
    if is_zero_mc:
        mean_kilo_fb = ideal_kilo_comb
    elif all(
        float(r.mean_null_depth) > 0.0 and float(r.mean_null_depth_kilo) > 0.0
        for r in results
    ):
        bright_fb = float(sum(
            float(w) * float(r.mean_null_depth) / float(r.mean_null_depth_kilo)
            for w, r in zip(eff_arm_weights, results, strict=True)
        ))
        mean_kilo_fb = mean / bright_fb if bright_fb > 0.0 else 0.0
    else:
        mean_kilo_fb = weighted("mean_null_depth_kilo")
    return RealizedNullResult(
        mean_null_depth=mean,
        median_null_depth=median_fb,
        std_null_depth=weighted("std_null_depth"),
        null_instability=0.0 if mean <= 0.0 else rms / mean,
        null_fluctuation_rms=rms,
        ideal_null_depth=ideal_null_comb,
        ideal_null_depth_kilo=ideal_kilo_comb,
        mean_null_depth_kilo=mean_kilo_fb,
        n_samples=max(result.n_samples for result in results),
        n_azimuths=max(result.n_azimuths for result in results),
        n_realizations_per_azimuth=max(
            result.n_realizations_per_azimuth for result in results
        ),
        ideal_by_wavelength=comb_ideal_wl,
        ideal_bright_by_wavelength=comb_ideal_bright_wl,
        mean_dark_power_by_port_wl=combined_port_power_fallback,
    )


def _find_ao_piston_rms_per_sub_m(state: SimulationState) -> float:
    """Return a scalar per-sub-aperture AO piston OPD RMS in meters.

    KILO's ``compute_servo_corrected_piston`` (fringe_tracking.py:473)
    USES the bright-port photon rate to feed a piston servo that
    subtracts the temporal-lag component of the AO piston. The result
    is a per-sub corrected piston ≈ irreducible (fitting+WFS noise
    piston-filtered) + lag-reduced temporal + photon shot noise. This
    corrected value REPLACES the raw AO piston for the realized-null
    MC; it is not summed with it.

    Tier 2.4 added the FT residual to the AO piston in quadrature,
    which is wrong: the FT residual is the corrected AO piston, not an
    additional independent noise term. Quadrature with AO at ~10 nm
    and FT residual at ~1 nm gives ~10 nm — same as raw AO — and so
    σ_OPD ends up 8-20× over KILO and realized null 100-400× over.

    Resolution policy now matches KILO:
      1. If fringe-tracking closed-loop residual is present, USE IT
         directly as the per-sub piston (the servo-corrected output).
      2. Otherwise fall back to the raw AO piston (space pipelines
         with no FT stage).
    """

    ao_piston_nm: float = 0.0
    ao_component = state.wavefront.components.get("ao_residual")
    if isinstance(ao_component, dict):
        piston_opd_nm = ao_component.get("piston_opd_nm", {})
        if isinstance(piston_opd_nm, dict):
            total = piston_opd_nm.get("total")
            if total is not None:
                arr = np.atleast_1d(np.asarray(total, dtype=np.float64))
                if arr.size > 0:
                    ao_piston_nm = float(np.mean(arr))

    ft_piston_nm: float = 0.0
    ft_prefix = "fringe_tracking.closed_loop_residual"
    # Newest wins, matching _find_fringe_tracking_common_split_nm.
    for name, component in reversed(tuple(state.opd_budget.components.items())):
        if name.startswith(ft_prefix):
            rms_nm = getattr(component, "rms_opd_nm", None)
            if rms_nm is not None and float(rms_nm) > 0.0:
                ft_piston_nm = float(rms_nm)
                break

    if ft_piston_nm > 0.0:
        return ft_piston_nm * 1e-9  # nm -> m, servo-corrected piston
    if ao_piston_nm > 0.0:
        return ao_piston_nm * 1e-9  # nm -> m, raw AO piston (no FT)
    return 0.0


def _find_fringe_tracking_common_split_nm(
    state: SimulationState,
) -> tuple[float, float] | None:
    """Return ``(iid_per_mode_nm, common_differential_nm)`` from the FT stage.

    The fringe tracker (``fringe_tracking.closed_loop``) publishes a per-mode
    IID residual and a common differential (inter-telescope piston + vibration)
    residual. The differential term does not average down across modes, so the
    realized-null MC must drive it through a rank-1 covariance rather than the
    scalar per-sub piston. Returns ``None`` when no FT results component carries
    the split.
    """

    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("fringe_tracking.closed_loop"):
            continue
        if not isinstance(payload, dict):
            continue
        common_raw = payload.get("residual_common_differential_nm")
        iid_raw = payload.get("residual_iid_per_mode_nm")
        if common_raw is None or iid_raw is None:
            continue
        try:
            common_nm = float(common_raw)
            iid_nm = float(iid_raw)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(common_nm) and math.isfinite(iid_nm)):
            continue
        return iid_nm, common_nm
    return None


def _telescope_signs_for_modes(
    state: SimulationState,
    n_physical_modes: int,
) -> NDArray[np.float64]:
    """Build a +/-1 telescope-sign vector across the physical chip modes.

    Modes are ordered as contiguous equal blocks of ``n_modes / n_apertures``
    per aperture (the convention used by ``_split_apertures_to_modes`` and the
    fringe-observability covariance path). The two telescopes of a differential
    common mode are the first and second halves of the aperture list; apertures
    are mapped to ``+1`` / ``-1`` by their position relative to the midpoint.
    """

    n_apertures = int(state.geometry.n_apertures or 1)
    if n_apertures < 2:
        raise ValueError(
            "sensitivity.detection_curve: inter-telescope common-mode "
            "covariance requires at least two apertures; geometry.n_apertures "
            f"= {state.geometry.n_apertures!r}."
        )
    if n_physical_modes % n_apertures != 0:
        raise ValueError(
            "sensitivity.detection_curve: physical mode count "
            f"({n_physical_modes}) must be a multiple of n_apertures "
            f"({n_apertures}) for the common-mode sign vector."
        )
    modes_per_aperture = n_physical_modes // n_apertures
    midpoint = n_apertures / 2.0
    signs = np.empty(n_physical_modes, dtype=np.float64)
    for aperture_index in range(n_apertures):
        sign = 1.0 if aperture_index < midpoint else -1.0
        start = aperture_index * modes_per_aperture
        signs[start : start + modes_per_aperture] = sign
    return signs


def _inter_telescope_common_mode_covariance_m2(
    *,
    state: SimulationState,
    n_chip_modes: int,
    sigma_iid_m: float,
    sigma_common_m: float,
    stage_name: str,
) -> NDArray[np.float64] | None:
    """Build the rank-1 inter-telescope piston covariance for the realized null.

    The covariance is sized to the *physical* modes (pre-split) so the MC's
    splitter handling — driven by ``splitter_physical_indices`` at the call
    site, the same ``mode_group_indices`` the fringe-observability covariance
    path uses — expands it onto the duplicated chip inputs. Returns ``None``
    when the chip has a single physical mode (no inter-telescope baseline).
    """

    split = splitter_physical_indices(state, int(n_chip_modes))
    if split is None:
        n_physical_modes = int(n_chip_modes)
    else:
        mode_group_indices, _source = split
        n_physical_modes = int(mode_group_indices.max()) + 1
    if float(sigma_common_m) <= 0.0:
        if n_physical_modes < 1:
            return None
        return (float(sigma_iid_m) ** 2) * np.eye(n_physical_modes, dtype=np.float64)
    if n_physical_modes < 2:
        return None
    signs = _telescope_signs_for_modes(state, n_physical_modes)
    covariance = piston_covariance_with_common_mode_m2(
        sigma_iid_m=float(sigma_iid_m),
        sigma_diff_m=float(sigma_common_m),
        telescope_signs=signs,
    )
    if covariance.shape != (n_physical_modes, n_physical_modes):
        raise ValueError(
            f"{stage_name}: inter-telescope covariance shape "
            f"{covariance.shape} does not match {n_physical_modes} physical "
            "modes."
        )
    return covariance


@dataclass(frozen=True)
class _PistonCovariances:
    """The realized-null MC's piston OPD covariances (m^2), assembled from the
    fringe tracker's payload: the total, its split into the part the
    polarization arms share and their own fiber legs, and the common
    inter-telescope mode alone."""

    sigma_opd_m: float
    diagnostics: dict[str, Any]
    fiber_leg: tuple[float, float] | None
    fiber_in_covariance: bool
    shared: NDArray[np.float64] | None
    arm_local: NDArray[np.float64] | None
    arm_local_per_arm: tuple[NDArray[np.float64] | None, ...]
    arm_local_joint: NDArray[np.float64] | None
    total_joint: NDArray[np.float64] | None
    total_per_arm: tuple[NDArray[np.float64] | None, ...]
    total_per_arm_mean: NDArray[np.float64] | None
    common_only: NDArray[np.float64] | None


def _assemble_piston_covariances(
    *,
    state: SimulationState,
    sigma_opd_m: float,
    piston_covariance_m2: NDArray[np.float64] | None,
    piston_residual_diagnostics: dict[str, Any],
    ao_piston_scale: float,
    n_pol_arms: int,
    arms_share_chip: bool,
    n_chip_modes: int,
    stage_name: str,
) -> _PistonCovariances:
    """Split the resolved piston covariance into the realized-null MC's legs.

    The characterization stages call this on their retuned mesh's tracker
    payload, so both modes assemble the covariances one way.
    """

    # Split upstream shared AO/atmospheric piston covariance from post-PBS
    # arm-local fiber covariance so PBS arms share atmospheric piston while
    # drawing independent (and possibly arm-specific anisotropic) fiber realizations.
    fiber_leg = _ft_fiber_per_mode_leg(state)
    fiber_in_covariance = (
        fiber_leg is not None
        and piston_covariance_m2 is not None
        and "opd_budget_iid_per_mode_rms_m" in piston_residual_diagnostics
    )
    shared_piston_covariance_m2: NDArray[np.float64] | None = piston_covariance_m2
    arm_local_fiber_covariance_m2: NDArray[np.float64] | None = None
    arm_local_fiber_cov_per_arm: tuple[NDArray[np.float64] | None, ...] = (
        (None,) * n_pol_arms
    )
    arm_local_fiber_cov_joint: NDArray[np.float64] | None = None
    total_piston_opd_cov_joint: NDArray[np.float64] | None = None
    total_per_arm_piston_covariance_m2: NDArray[np.float64] | None = piston_covariance_m2
    total_piston_cov_per_arm: tuple[NDArray[np.float64] | None, ...] = (
        (piston_covariance_m2,) * n_pol_arms
    )
    if fiber_in_covariance and piston_covariance_m2 is not None and fiber_leg is not None:
        scale_sq = float(ao_piston_scale) ** 2
        fiber_iid_diag_m2 = (fiber_leg[0] ** 2) * scale_sq * np.eye(
            piston_covariance_m2.shape[0], dtype=np.float64,
        )
        shared_piston_covariance_m2 = piston_covariance_m2 - fiber_iid_diag_m2
        if np.allclose(shared_piston_covariance_m2, 0.0, atol=1.0e-30):
            shared_piston_covariance_m2 = np.zeros_like(shared_piston_covariance_m2)
        else:
            # Guard tiny negative diagonal rounding when sigma_ao == 0.
            diag_idx = np.diag_indices_from(shared_piston_covariance_m2)
            shared_piston_covariance_m2[diag_idx] = np.maximum(
                shared_piston_covariance_m2[diag_idx], 0.0
            )
        published_joint = _ft_arm_local_fiber_covariance_m2_joint(
            state, n_pol_arms, piston_covariance_m2.shape[0],
        )
        if published_joint is not None:
            arm_local_fiber_cov_joint = published_joint * scale_sq
        published_cross = _ft_common_local_fiber_cross_covariance_m2_joint(
            state, n_pol_arms, piston_covariance_m2.shape[0],
        )
        if (
            published_cross is not None
            and arm_local_fiber_cov_joint is not None
        ):
            tot_j = (
                np.tile(shared_piston_covariance_m2, (n_pol_arms, n_pol_arms))
                + arm_local_fiber_cov_joint
                + published_cross * scale_sq
            )
            total_piston_opd_cov_joint = 0.5 * (tot_j + tot_j.T)
        published_per_arm = _ft_arm_local_fiber_covariance_m2_per_arm(
            state, n_pol_arms,
        )
        if (
            published_per_arm is not None
            and all(c.shape == piston_covariance_m2.shape for c in published_per_arm)
        ):
            arm_local_fiber_cov_per_arm = tuple(
                c * scale_sq for c in published_per_arm
            )
            arm_local_fiber_covariance_m2 = np.mean(
                np.stack(arm_local_fiber_cov_per_arm, axis=0), axis=0,
            )
        else:
            published_fiber_cov = _ft_arm_local_fiber_covariance_m2(state)
            if (
                published_fiber_cov is not None
                and published_fiber_cov.shape == piston_covariance_m2.shape
            ):
                arm_local_fiber_covariance_m2 = published_fiber_cov * scale_sq
            else:
                arm_local_fiber_covariance_m2 = fiber_iid_diag_m2
            arm_local_fiber_cov_per_arm = (
                (arm_local_fiber_covariance_m2,) * n_pol_arms
            )
        if arms_share_chip and (
            published_joint is not None
            or published_cross is not None
            or any(
                not np.array_equal(cov, arm_local_fiber_cov_per_arm[0])
                for cov in arm_local_fiber_cov_per_arm
            )
        ):
            # A shared chip rides one fiber set, but these payloads describe
            # per-arm fibers (joint or unequal arm covariances, or a
            # common-to-local cross term). No single shared-fiber model
            # follows from them, so refuse rather than mix three.
            raise ValueError(
                "sensitivity.detection_curve: chip deployment_mode='shared' "
                "carries every polarization on one fiber set, but the "
                "fringe tracker published per-arm fiber covariances (joint, "
                "unequal per arm, or common-to-local cross). Use "
                "deployment_mode='per_pol_arm', or a fringe-tracking fiber "
                "model with one arm-independent covariance."
            )
        if total_piston_opd_cov_joint is not None:
            n_p_blk = piston_covariance_m2.shape[0]
            total_piston_cov_per_arm = tuple(
                0.5
                * (
                    total_piston_opd_cov_joint[
                        a * n_p_blk : (a + 1) * n_p_blk,
                        a * n_p_blk : (a + 1) * n_p_blk,
                    ]
                    + total_piston_opd_cov_joint[
                        a * n_p_blk : (a + 1) * n_p_blk,
                        a * n_p_blk : (a + 1) * n_p_blk,
                    ].T
                )
                for a in range(n_pol_arms)
            )
            total_per_arm_piston_covariance_m2 = np.mean(
                np.stack(total_piston_cov_per_arm, axis=0), axis=0,
            )
        else:
            total_piston_cov_per_arm = tuple(
                shared_piston_covariance_m2 + arm_cov
                for arm_cov in arm_local_fiber_cov_per_arm
                if arm_cov is not None
            )
            total_per_arm_piston_covariance_m2 = (
                shared_piston_covariance_m2 + arm_local_fiber_covariance_m2
            )
    common_only_piston_cov_m2: NDArray[np.float64] | None = None
    if (
        shared_piston_covariance_m2 is not None
        and "opd_budget_common_differential_rms_m" in piston_residual_diagnostics
    ):
        common_rms_diag = float(
            piston_residual_diagnostics["opd_budget_common_differential_rms_m"]
        )
        if common_rms_diag > 0.0:
            common_only_piston_cov_m2 = _inter_telescope_common_mode_covariance_m2(
                state=state,
                n_chip_modes=int(n_chip_modes),
                sigma_iid_m=0.0,
                sigma_common_m=common_rms_diag,
                stage_name=stage_name,
            )
        else:
            common_only_piston_cov_m2 = np.zeros_like(shared_piston_covariance_m2)
    return _PistonCovariances(
        sigma_opd_m=float(sigma_opd_m),
        diagnostics=piston_residual_diagnostics,
        fiber_leg=fiber_leg,
        fiber_in_covariance=bool(fiber_in_covariance),
        shared=shared_piston_covariance_m2,
        arm_local=arm_local_fiber_covariance_m2,
        arm_local_per_arm=arm_local_fiber_cov_per_arm,
        arm_local_joint=arm_local_fiber_cov_joint,
        total_joint=total_piston_opd_cov_joint,
        total_per_arm=total_piston_cov_per_arm,
        total_per_arm_mean=total_per_arm_piston_covariance_m2,
        common_only=common_only_piston_cov_m2,
    )


def _piston_covariance_payload(piston: _PistonCovariances) -> dict[str, Any]:
    """The payload keys the characterization stages' MCs read the covariances from."""

    def copy(cov: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
        return None if cov is None else cov.astype(np.float64, copy=True)

    return {
        "ao_piston_opd_rms_per_sub_m": float(piston.sigma_opd_m),
        "ao_piston_opd_covariance_m2": copy(piston.total_per_arm_mean),
        "shared_piston_opd_covariance_m2": copy(piston.shared),
        "common_piston_opd_covariance_m2": copy(piston.common_only),
        "arm_local_fiber_opd_covariance_m2": copy(piston.arm_local),
        "arm_local_fiber_opd_covariance_m2_per_arm": (
            None
            if any(c is None for c in piston.arm_local_per_arm)
            else np.stack(
                [c.astype(np.float64, copy=True) for c in piston.arm_local_per_arm if c is not None],
                axis=0,
            )
        ),
        "arm_local_fiber_opd_covariance_m2_joint": copy(piston.arm_local_joint),
        "total_piston_opd_covariance_m2_joint": copy(piston.total_joint),
    }


def _find_raw_ao_piston_rms_per_sub_m(state: SimulationState) -> float:
    """Return upstream AO residual piston before fringe-tracker replacement."""

    ao_component = state.wavefront.components.get("ao_residual")
    if not isinstance(ao_component, dict):
        return 0.0
    piston_opd_nm = ao_component.get("piston_opd_nm", {})
    if not isinstance(piston_opd_nm, dict):
        return 0.0
    total = piston_opd_nm.get("total")
    if total is None:
        return 0.0
    arr = np.atleast_1d(np.asarray(total, dtype=np.float64))
    finite = arr[np.isfinite(arr) & (arr > 0.0)]
    if finite.size == 0:
        return 0.0
    return float(np.mean(finite)) * 1.0e-9


def _find_ao_piston_subaperture_diameter_m(
    state: SimulationState,
) -> tuple[float | None, str | None]:
    """Return the AO-published physical piston sub-aperture diameter."""

    ao_component = state.wavefront.components.get("ao_residual")
    if not isinstance(ao_component, dict):
        return None, None
    raw = ao_component.get("piston_subaperture_diameter_m")
    if raw is None:
        return None, None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(value) or value <= 0.0:
        return None, None
    return value, "wavefront.ao_residual.piston_subaperture_diameter_m"


def _piston_temporal_subaperture_diameter_m(
    *,
    state: SimulationState,
    fallback_subaperture_diameter_m: float,
) -> tuple[float, str]:
    """Resolve the diameter used by the piston temporal-correlation model."""

    ao_value, ao_source = _find_ao_piston_subaperture_diameter_m(state)
    if ao_value is not None and ao_source is not None:
        return ao_value, ao_source
    return (
        float(fallback_subaperture_diameter_m),
        "sensitivity.geometry.mode_diameter_m",
    )


def _opd_budget_piston_residual(
    *,
    state: SimulationState,
    ao_piston_scale: float,
    n_chip_modes: int,
    stage_name: str,
) -> tuple[float, NDArray[np.float64] | None, dict[str, Any]]:
    """The piston residual of ``ao_piston_residual_source = "opd_budget"``: the
    newest fringe tracker's per-mode and common split as a covariance, else
    the closed-loop OPD budget residual as a scalar."""

    closed_loop_m = _find_ao_piston_rms_per_sub_m(state)
    diagnostics: dict[str, Any] = {
        "source": "opd_budget",
        "closed_loop_opd_budget_rms_m": float(closed_loop_m),
        "ao_piston_scale": ao_piston_scale,
    }
    split = _find_fringe_tracking_common_split_nm(state)
    if split is not None and (
        split[1] > 0.0 or _ft_fiber_per_mode_leg(state) is not None
    ):
        iid_nm, common_nm = split
        sigma_iid_m = iid_nm * 1.0e-9 * ao_piston_scale
        sigma_common_m = common_nm * 1.0e-9 * ao_piston_scale
        covariance = _inter_telescope_common_mode_covariance_m2(
            state=state,
            n_chip_modes=int(n_chip_modes),
            sigma_iid_m=sigma_iid_m,
            sigma_common_m=sigma_common_m,
            stage_name=stage_name,
        )
        if covariance is not None:
            resolved_rms_m = _piston_covariance_rms_nm(covariance) * 1.0e-9
            diagnostics.update(
                {
                    "opd_budget_iid_per_mode_rms_m": float(sigma_iid_m),
                    "opd_budget_common_differential_rms_m": float(sigma_common_m),
                    "opd_budget_covariance_resolved_rms_m": float(resolved_rms_m),
                    "opd_budget_common_mode_model": (
                        "Inter-telescope piston + vibration residual is a "
                        "rank-1 common differential mode that does not "
                        "average down across modes; routed through the "
                        "realized-null covariance MC. The per-mode IID AO "
                        "residual is the covariance diagonal."
                    ),
                }
            )
            return float(resolved_rms_m), covariance, diagnostics
    return closed_loop_m * ao_piston_scale, None, diagnostics


def _resolve_piston_rms_per_sub_m(
    *,
    state: SimulationState,
    params: Any,
    stage_name: str,
    n_chip_modes: int,
    subaperture_diameter_m: float | None = None,
) -> tuple[float, NDArray[np.float64] | None, dict[str, Any]]:
    """Resolve the piston residual model used by the realized-null Monte Carlo."""

    source = str(params.ao_piston_residual_source)
    if source == "opd_budget":
        return _opd_budget_piston_residual(
            state=state,
            ao_piston_scale=float(params.ao_piston_scale),
            n_chip_modes=n_chip_modes,
            stage_name=stage_name,
        )
    closed_loop_m = _find_ao_piston_rms_per_sub_m(state)
    diagnostics: dict[str, Any] = {
        "source": source,
        "closed_loop_opd_budget_rms_m": float(closed_loop_m),
        "ao_piston_scale": float(params.ao_piston_scale),
    }
    if source != "fringe_observability":
        raise ValueError(
            f"{stage_name}: unknown ao_piston_residual_source={source!r}."
        )

    component_name, payload = _find_fringe_observability_payload(state, stage_name)
    raw_nm, metric_label = _fringe_observability_piston_metric_nm(
        payload,
        metric=str(params.fringe_observability_piston_metric),
        stage_name=stage_name,
    )
    predictive_gain = float(params.fringe_observability_predictive_gain_variance)
    floor_nm = float(params.fringe_observability_piston_floor_nm)
    filtered_nm = raw_nm / math.sqrt(predictive_gain)
    resolved_nm = max(filtered_nm, floor_nm)
    raw_ao_m = _find_raw_ao_piston_rms_per_sub_m(state)
    covariance_m2, covariance_diagnostics = _fringe_observability_piston_covariance_m2(
        payload,
        mode=str(params.fringe_observability_piston_covariance),
        predictive_model=str(params.fringe_observability_predictive_model),
        predictive_gain_variance=predictive_gain,
        floor_nm=floor_nm,
        ao_piston_scale=float(params.ao_piston_scale),
        raw_ao_piston_rms_m=raw_ao_m,
        closed_loop_piston_rms_m=closed_loop_m,
        temporal_prior_rms_nm=params.fringe_observability_temporal_prior_rms_nm,
        temporal_residual_kind=str(
            params.fringe_observability_temporal_residual_kind
        ),
        temporal_wind_speed_m_s=float(
            params.fringe_observability_temporal_wind_speed_m_s
        ),
        temporal_sample_time_s=params.fringe_observability_temporal_sample_time_s,
        subaperture_diameter_m=subaperture_diameter_m,
        stage_name=stage_name,
        state=state,
    )
    if covariance_m2 is not None:
        resolved_nm = _piston_covariance_rms_nm(covariance_m2)
    diagnostics.update(
        {
            "fringe_observability_component": component_name,
            "fringe_observability_metric": metric_label,
            "fringe_observability_raw_rms_nm": float(raw_nm),
            "fringe_observability_predictive_gain_variance": predictive_gain,
            "fringe_observability_predictive_scalar_model": (
                "RMS is divided by sqrt(gain) to model a predictive/Kalman "
                "servo that averages temporally correlated piston estimates. "
                "gain=1 uses the instantaneous diagnostic residual."
            ),
            "fringe_observability_filtered_rms_nm": float(filtered_nm),
            "fringe_observability_floor_nm": floor_nm,
            "fringe_observability_resolved_rms_nm": float(resolved_nm),
            **covariance_diagnostics,
        }
    )
    if covariance_m2 is not None:
        return resolved_nm * 1.0e-9, covariance_m2, diagnostics
    return resolved_nm * 1.0e-9 * float(params.ao_piston_scale), None, diagnostics


def _find_fringe_observability_payload(
    state: SimulationState,
    stage_name: str,
) -> tuple[str, dict[str, Any]]:
    """The last ``diagnostics.fringe_observability`` payload: found by its
    ``stage_type`` marker, else (payloads from before the marker) by an
    instance-ID or type prefix."""

    payloads = [
        (name, payload)
        for name, payload in state.results.components.items()
        if isinstance(payload, dict) and "n_differential_piston_modes" in payload
    ]
    candidates = [
        (name, payload)
        for name, payload in payloads
        if payload.get("stage_type") == "diagnostics.fringe_observability"
    ] or [
        (name, payload)
        for name, payload in payloads
        if name.startswith(_FRINGE_OBSERVABILITY_PREFIXES)
    ]
    if not candidates:
        raise ValueError(
            f"{stage_name}: ao_piston_residual_source='fringe_observability' "
            "requires an upstream diagnostics.fringe_observability stage. "
            "Insert a diagnostic before sensitivity.detection_curve or use "
            "ao_piston_residual_source='opd_budget'."
        )
    return candidates[-1]


def _fringe_observability_piston_metric_nm(
    payload: dict[str, Any],
    *,
    metric: str,
    stage_name: str,
) -> tuple[float, str]:
    if metric == "auto":
        paths = _FRINGE_OBSERVABILITY_AUTO_PISTON_METRICS
    else:
        try:
            paths = _FRINGE_OBSERVABILITY_PISTON_METRICS[metric]
        except KeyError as exc:
            valid = tuple(sorted(_FRINGE_OBSERVABILITY_PISTON_METRICS)) + ("auto",)
            raise ValueError(
                f"{stage_name}: unknown fringe_observability_piston_metric="
                f"{metric!r}; expected one of {valid}."
            ) from exc
    for path in paths:
        value = _nested_payload_value(payload, path)
        if value is None:
            continue
        scalar = _positive_finite_float_or_none(value)
        if scalar is not None:
            return scalar, ".".join(path)
    raise ValueError(
        f"{stage_name}: fringe_observability payload does not contain a finite "
        f"positive piston metric for {metric!r}."
    )


def _nested_payload_value(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = payload
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _positive_finite_float_or_none(value: Any) -> float | None:
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            return None
        value = value.item()
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(scalar) or scalar <= 0.0:
        return None
    return scalar


def _fringe_observability_piston_covariance_m2(
    payload: dict[str, Any],
    *,
    mode: str,
    predictive_model: str,
    predictive_gain_variance: float,
    floor_nm: float,
    ao_piston_scale: float,
    raw_ao_piston_rms_m: float,
    closed_loop_piston_rms_m: float,
    temporal_prior_rms_nm: float | None,
    temporal_residual_kind: str,
    temporal_wind_speed_m_s: float,
    temporal_sample_time_s: float | None,
    subaperture_diameter_m: float | None,
    stage_name: str,
    state: SimulationState | None = None,
) -> tuple[NDArray[np.float64] | None, dict[str, Any]]:
    if mode == "disabled":
        return None, {
            "fringe_observability_piston_covariance": "disabled",
            "fringe_observability_estimator_bypassed": True,
        }
    if mode not in {"auto", "crlb"}:
        raise ValueError(
            f"{stage_name}: unknown fringe_observability_piston_covariance="
            f"{mode!r}; expected 'auto', 'crlb', or 'disabled'."
        )
    finite = bool(payload.get("piston_crlb_covariance_finite", False))
    raw = payload.get("piston_crlb_covariance_m2")
    if raw is None or not finite:
        if mode == "crlb":
            raise ValueError(
                f"{stage_name}: fringe_observability_piston_covariance='crlb' "
                "requires a full-rank upstream piston_crlb_covariance_m2."
            )
        # A rank-deficient tracker (a blind differential direction) has no
        # finite covariance: the scalar diagnostic RMS then stands in for
        # every direction and the selected predictive model (temporal_kalman
        # or causal_wiener) and its bandwidth are not applied. The flag below
        # makes that visible in every run's ao_piston_residual payload.
        return None, {
            "fringe_observability_piston_covariance": "unavailable_scalar_fallback",
            "fringe_observability_estimator_bypassed": True,
        }

    covariance = np.asarray(raw, dtype=np.float64)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError(
            f"{stage_name}: piston_crlb_covariance_m2 must be a square matrix; "
            f"got {covariance.shape}."
        )
    if not np.all(np.isfinite(covariance)):
        raise ValueError(f"{stage_name}: piston_crlb_covariance_m2 must be finite.")
    if not np.allclose(covariance, covariance.T, rtol=1.0e-10, atol=1.0e-30):
        raise ValueError(f"{stage_name}: piston_crlb_covariance_m2 must be symmetric.")
    covariance = 0.5 * (covariance + covariance.T)

    raw_rms_nm = _piston_covariance_rms_nm(covariance)
    temporal_diagnostics: dict[str, Any] = {}
    if predictive_model == "scalar_gain":
        filtered = covariance / float(predictive_gain_variance)
        magnitude_model = (
            "full-rank bright-port CRLB covariance divided by predictive_gain, "
            "optionally rescaled to the RMS floor, then multiplied by "
            "ao_piston_scale^2; temporal lag, vibration, and estimator "
            "inefficiency are not included unless represented by the floor "
            "or scale"
        )
    elif predictive_model == "temporal_kalman":
        filtered, temporal_diagnostics = _temporal_kalman_covariance_m2(
            payload=payload,
            covariance_m2=covariance,
            raw_ao_piston_rms_m=float(raw_ao_piston_rms_m),
            closed_loop_piston_rms_m=float(closed_loop_piston_rms_m),
            temporal_prior_rms_nm=temporal_prior_rms_nm,
            temporal_residual_kind=temporal_residual_kind,
            temporal_wind_speed_m_s=temporal_wind_speed_m_s,
            temporal_sample_time_s=temporal_sample_time_s,
            subaperture_diameter_m=subaperture_diameter_m,
            stage_name=stage_name,
        )
        magnitude_model = (
            "full-rank bright-port CRLB covariance passed through an AR(1) "
            "temporal Kalman surrogate using a Conan/Di Folco piston-PSD "
            "correlation frequency, optionally rescaled to the RMS floor, "
            "then multiplied by ao_piston_scale^2"
        )
    elif predictive_model == "causal_wiener":
        filtered, temporal_diagnostics = _causal_wiener_covariance_m2(
            state=state,
            payload=payload,
            covariance_m2=covariance,
            temporal_sample_time_s=temporal_sample_time_s,
            stage_name=stage_name,
        )
        magnitude_model = (
            "steady-state causal (Yovits-Jackson) estimation error of the AO "
            "residual piston, whose temporal spectrum comes from the AO "
            "stage's per-term spatial PSDs, observed in the bright-port CRLB "
            "noise density; optionally rescaled to the RMS floor, then "
            "multiplied by ao_piston_scale^2"
        )
    else:
        raise ValueError(
            f"{stage_name}: unknown fringe_observability_predictive_model="
            f"{predictive_model!r}; expected 'scalar_gain', 'temporal_kalman', "
            "or 'causal_wiener'."
        )
    filtered, floor_scale = _floor_piston_covariance_m2(filtered, floor_nm)
    filtered_rms_nm = _piston_covariance_rms_nm(filtered)

    resolved = filtered * (float(ao_piston_scale) ** 2)
    resolved_rms_nm = _piston_covariance_rms_nm(resolved)
    return resolved.astype(np.float64, copy=True), {
        "fringe_observability_piston_covariance": "crlb",
        "fringe_observability_estimator_bypassed": False,
        "fringe_observability_covariance_raw_rms_nm": float(raw_rms_nm),
        "fringe_observability_covariance_filtered_rms_nm": float(filtered_rms_nm),
        "fringe_observability_covariance_floor_scale": float(floor_scale),
        "fringe_observability_covariance_resolved_rms_nm": float(resolved_rms_nm),
        "fringe_observability_predictive_model": predictive_model,
        "fringe_observability_covariance_magnitude_model": magnitude_model,
        **temporal_diagnostics,
    }


def _floor_piston_covariance_m2(
    covariance_m2: NDArray[np.float64], floor_nm: float
) -> tuple[NDArray[np.float64], float]:
    """Raise a piston covariance to an RMS floor (``floor_nm`` per mode).

    A covariance below the floor is scaled up to it (a zero one becomes
    ``floor^2 I``); returns the floored covariance and the scale applied
    (1.0 when the floor does not bind)."""

    rms_nm = _piston_covariance_rms_nm(covariance_m2)
    if floor_nm <= 0.0 or rms_nm >= float(floor_nm):
        return covariance_m2, 1.0
    if rms_nm <= 0.0:
        n = covariance_m2.shape[0]
        return np.eye(n, dtype=np.float64) * (float(floor_nm) * 1.0e-9) ** 2, 1.0
    scale = (float(floor_nm) / rms_nm) ** 2
    return covariance_m2 * scale, scale


def _piston_covariance_rms_nm(covariance_m2: NDArray[np.float64]) -> float:
    covariance = np.asarray(covariance_m2, dtype=np.float64)
    trace = float(np.trace(covariance))
    return float(math.sqrt(max(trace, 0.0) / float(covariance.shape[0])) * 1.0e9)


def _temporal_kalman_covariance_m2(
    *,
    payload: dict[str, Any],
    covariance_m2: NDArray[np.float64],
    raw_ao_piston_rms_m: float,
    closed_loop_piston_rms_m: float,
    temporal_prior_rms_nm: float | None,
    temporal_residual_kind: str,
    temporal_wind_speed_m_s: float,
    temporal_sample_time_s: float | None,
    subaperture_diameter_m: float | None,
    stage_name: str,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    positions = _fringe_observability_positions_m(payload, stage_name=stage_name)
    sample_time_s = _fringe_observability_sample_time_s(
        payload,
        temporal_sample_time_s=temporal_sample_time_s,
        stage_name=stage_name,
    )
    diameter_m = _fringe_observability_subaperture_diameter_m(
        subaperture_diameter_m,
        stage_name=stage_name,
    )
    prior_m, prior_source = _temporal_prior_rms_m(
        temporal_prior_rms_nm=temporal_prior_rms_nm,
        raw_ao_piston_rms_m=raw_ao_piston_rms_m,
        closed_loop_piston_rms_m=closed_loop_piston_rms_m,
        covariance_m2=covariance_m2,
    )
    result = temporal_kalman_piston_covariance(
        measurement_covariance_m2=covariance_m2,
        positions_m=positions,
        prior_rms_m=prior_m,
        sample_time_s=sample_time_s,
        wind_speed_m_s=float(temporal_wind_speed_m_s),
        subaperture_diameter_m=diameter_m,
        residual_kind=temporal_residual_kind,
    )
    selected_rms_nm = _piston_covariance_rms_nm(result.selected_covariance_m2)
    return result.selected_covariance_m2, {
        "fringe_observability_temporal_prior_rms_nm": float(prior_m * 1.0e9),
        "fringe_observability_temporal_prior_source": prior_source,
        "fringe_observability_temporal_sample_time_s": float(sample_time_s),
        "fringe_observability_temporal_wind_speed_m_s": float(
            temporal_wind_speed_m_s
        ),
        "fringe_observability_temporal_subaperture_diameter_m": float(diameter_m),
        "fringe_observability_temporal_residual_kind": result.residual_kind,
        "fringe_observability_temporal_selected_rms_nm": float(selected_rms_nm),
        "fringe_observability_temporal_mode_baseline_m": (
            result.mode_baseline_m.astype(np.float64, copy=True)
        ),
        "fringe_observability_temporal_mode_correlation_hz": (
            result.mode_correlation_hz.astype(np.float64, copy=True)
        ),
        "fringe_observability_temporal_mode_ar1_rho": (
            result.mode_ar1_rho.astype(np.float64, copy=True)
        ),
        "fringe_observability_temporal_mode_measurement_std_nm": (
            np.sqrt(result.mode_measurement_variance_m2) * 1.0e9
        ).astype(np.float64, copy=True),
        "fringe_observability_temporal_mode_posterior_std_nm": (
            np.sqrt(result.mode_posterior_variance_m2) * 1.0e9
        ).astype(np.float64, copy=True),
        "fringe_observability_temporal_mode_prediction_std_nm": (
            np.sqrt(result.mode_prediction_variance_m2) * 1.0e9
        ).astype(np.float64, copy=True),
        "fringe_observability_temporal_model_note": result.model_note,
        "fringe_observability_temporal_literature": (
            "Conan, Rousset & Madec 1995 JOSA A 12, 1559; "
            "Di Folco et al. 2002 SPIE 4838; "
            "Menu et al. 2012 A&A 541, A81; "
            "Lacour et al. 2019 A&A 624, A99"
        ),
    }


# Frequency grid for the AO-residual piston spectrum. The servo-lag term
# rises as f^(-2/3) at low frequency, so the grid starts low enough that the
# share below it is negligible; the frozen-flow terms
# end near k_high V (about 2 kHz), WFS noise at the AO servo bandwidth.
_PISTON_PSD_FREQUENCY_HZ = np.geomspace(1.0e-8, 1.0e5, 2000)


def ao_residual_piston_psd_m2_per_hz(
    model: dict[str, Any], frequency_hz: NDArray[np.float64]
) -> dict[str, NDArray[np.float64]]:
    """One-sided piston PSD per AO term (and ``total``) from the AO stage's
    ``piston_temporal_model``: frozen flow for fitting and servo lag, white
    to the AO servo bandwidth for WFS noise. Each term integrates to the
    piston variance the AO stage publishes."""

    spectra: dict[str, NDArray[np.float64]] = {}
    for term, spec in model["terms"].items():
        if spec["temporal_model"] == "white":
            bandwidth = float(model["wfs_noise_bandwidth_hz"])
            spectra[term] = np.where(
                frequency_hz <= bandwidth,
                float(spec["piston_opd_variance_m2"]) / bandwidth,
                0.0,
            )
        else:
            spectra[term] = float(spec["unfiltered_opd_variance_m2"]) * (
                frozen_flow_piston_psd(
                    frequency_hz,
                    diameter_m=float(model["subaperture_diameter_m"]),
                    wind_speed_m_s=float(model["wind_speed_m_s"]),
                    psd_exponent=float(spec["psd_exponent"]),
                    k_low_m_inv=float(spec["k_low_m_inv"]),
                    k_high_m_inv=float(spec["k_high_m_inv"]),
                )
            )
    spectra["total"] = np.sum(list(spectra.values()), axis=0)
    return spectra


def _causal_wiener_covariance_m2(
    *,
    state: SimulationState | None,
    payload: dict[str, Any],
    covariance_m2: NDArray[np.float64],
    temporal_sample_time_s: float | None,
    stage_name: str,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Causal-estimator residual from the bright-port CRLB and the AO piston PSD.

    The CRLB covariance ``C`` holds for photons counted over the
    observability frame ``T``, so the tracker's one-sided white-noise
    density is ``N = 2 C T``, independent of the frame chosen. The loop
    latency published by the fringe tracker adds the piston's structure
    function over it.
    """

    if temporal_sample_time_s is not None:
        raise ValueError(
            f"{stage_name}: fringe_observability_temporal_sample_time_s does not "
            "apply to causal_wiener. The noise density is 2 C T with T the "
            "exposure that produced the CRLB C (the observability frame), so "
            "any other time would rescale it wrongly; remove the override."
        )
    ao = None if state is None else state.wavefront.components.get("ao_residual")
    model = ao.get("piston_temporal_model") if isinstance(ao, dict) else None
    if not isinstance(model, dict):
        raise ValueError(
            f"{stage_name}: fringe_observability_predictive_model='causal_wiener' "
            "needs the piston_temporal_model an upstream ao.pyramid_wfs publishes "
            "when it resolves a piston sub-aperture diameter."
        )
    frame_s = _fringe_observability_sample_time_s(
        payload, temporal_sample_time_s=None, stage_name=stage_name
    )
    latency_s = 0.0
    for name, ft in reversed(tuple(state.results.components.items())):
        if name.startswith("fringe_tracking.") and isinstance(ft, dict):
            latency_s = float(ft.get("loop_latency_s", 0.0) or 0.0)
            break
    spectra = ao_residual_piston_psd_m2_per_hz(model, _PISTON_PSD_FREQUENCY_HZ)
    result = causal_wiener_piston_covariance(
        noise_density_m2_per_hz=2.0 * covariance_m2 * frame_s,
        differential_basis=differential_piston_basis(covariance_m2.shape[0]),
        frequency_hz=_PISTON_PSD_FREQUENCY_HZ,
        psd_m2_per_hz=spectra["total"],
        latency_s=latency_s,
    )
    prior_m2 = {
        term: spectrum_variance(_PISTON_PSD_FREQUENCY_HZ, psd)
        for term, psd in spectra.items()
    }
    return result.covariance_m2, {
        "fringe_observability_causal_wiener_prior_rms_nm": float(
            math.sqrt(result.prior_variance_m2) * 1.0e9
        ),
        "fringe_observability_causal_wiener_prior_rms_nm_by_term": {
            term: float(math.sqrt(max(v, 0.0)) * 1.0e9) for term, v in prior_m2.items()
        },
        "fringe_observability_causal_wiener_half_variance_frequency_hz": (
            half_variance_frequency_hz(_PISTON_PSD_FREQUENCY_HZ, spectra["total"])
        ),
        "fringe_observability_causal_wiener_noise_frame_s": float(frame_s),
        "fringe_observability_causal_wiener_latency_s": float(latency_s),
        "fringe_observability_causal_wiener_latency_rms_nm": float(
            math.sqrt(result.latency_variance_m2) * 1.0e9
        ),
        "fringe_observability_causal_wiener_mode_rms_nm": (
            np.sqrt(result.mode_mmse_m2) * 1.0e9
        ).astype(np.float64, copy=True),
        "fringe_observability_causal_wiener_bandwidth_hz": float(
            result.effective_bandwidth_hz
        ),
        "fringe_observability_causal_wiener_model_note": (
            "Pistons independent and identical across sub-apertures (no "
            "spatial correlation between neighbours); per noise eigenmode "
            "MMSE = N int ln(1 + S/N) df (Yovits & Jackson 1955); common "
            "piston zero; latency adds the structure function."
        ),
    }


def _fringe_observability_positions_m(
    payload: dict[str, Any],
    *,
    stage_name: str,
) -> NDArray[np.float64]:
    raw = payload.get("positions_pupil_m")
    if raw is None:
        raise ValueError(
            f"{stage_name}: fringe_observability_predictive_model="
            "'temporal_kalman' requires positions_pupil_m in the upstream "
            "diagnostics.fringe_observability payload."
        )
    positions = np.asarray(raw, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] not in {2, 3}:
        raise ValueError(
            f"{stage_name}: positions_pupil_m must have shape (n_modes, 2) "
            f"or (n_modes, 3); got {positions.shape}."
        )
    if not np.all(np.isfinite(positions)):
        raise ValueError(f"{stage_name}: positions_pupil_m must be finite.")
    return positions.astype(np.float64, copy=True)


def _fringe_observability_sample_time_s(
    payload: dict[str, Any],
    *,
    temporal_sample_time_s: float | None,
    stage_name: str,
) -> float:
    if temporal_sample_time_s is not None:
        return float(temporal_sample_time_s)
    raw = payload.get("frame_time_s")
    if raw is None:
        raise ValueError(
            f"{stage_name}: temporal_kalman piston covariance requires "
            "fringe_observability frame_time_s or "
            "fringe_observability_temporal_sample_time_s."
        )
    value = float(raw)
    if value <= 0.0 or not math.isfinite(value):
        raise ValueError(f"{stage_name}: fringe_observability frame_time_s invalid.")
    return value


def _fringe_observability_subaperture_diameter_m(
    subaperture_diameter_m: float | None,
    *,
    stage_name: str,
) -> float:
    if subaperture_diameter_m is None:
        raise ValueError(
            f"{stage_name}: temporal_kalman piston covariance requires "
            "subaperture_diameter_m from the sensitivity geometry path."
        )
    value = float(subaperture_diameter_m)
    if value <= 0.0 or not math.isfinite(value):
        raise ValueError(f"{stage_name}: subaperture_diameter_m must be positive.")
    return value


def _temporal_prior_rms_m(
    *,
    temporal_prior_rms_nm: float | None,
    raw_ao_piston_rms_m: float,
    closed_loop_piston_rms_m: float,
    covariance_m2: NDArray[np.float64],
) -> tuple[float, str]:
    if temporal_prior_rms_nm is not None:
        return float(temporal_prior_rms_nm) * 1.0e-9, (
            "params.fringe_observability_temporal_prior_rms_nm"
        )
    if raw_ao_piston_rms_m > 0.0:
        return float(raw_ao_piston_rms_m), "wavefront.ao_residual.piston_opd_nm.total"
    if closed_loop_piston_rms_m > 0.0:
        return float(closed_loop_piston_rms_m), (
            "opd_budget.fringe_tracking.closed_loop_residual"
        )
    return _piston_covariance_rms_nm(covariance_m2) * 1.0e-9, (
        "fringe_observability.piston_crlb_covariance_rms"
    )


def _resolve_scintillation_index(
    *,
    state: SimulationState,
    params: Any,
    wavelength_m: float,
    sub_diameter_m: float,
) -> tuple[float, dict[str, Any] | None]:
    """Resolve σ_I per sub-aperture for the realized-null MC.

    Returns ``(sigma_I, diagnostics)``. When
    ``params.auto_amplitude_servo_residual`` is False, starts from the manual
    ``params.scintillation_index_per_sub`` scalar. When True, derives σ_I from
    :func:`nullsim.physics.scintillation.amplitude_servo_residual_sigma_i`
    using the ``auto_*`` params. In both cases, any upstream
    ``wavefront.amplitude_jitter_fraction`` is treated as an independent
    fractional-intensity RMS and combined in quadrature so space-residual
    amplitude jitter is not a silent no-op.

    KILO_PARITY_PLAN §2.1: when ``auto_amp_servo_bandwidth_hz`` is
    ``None``, the bandwidth is set per-target by
    :func:`nullsim.physics.scintillation.optimize_amplitude_servo_bandwidth`
    (closed-form photon-limited optimum, ~4 kHz at J=4 / ~380 Hz at
    J=8). KILO_PARITY_PLAN §2.2: when
    ``auto_amp_servo_photon_rate_per_sub_hz`` is ``None``, the per-sub
    WFS photon rate is read from the upstream ``ao_residual`` component
    (``wfs_photons_per_subap_per_frame × loop_frequency_hz``).
    """

    wavefront_sigma_i, wavefront_payload = _wavefront_amplitude_jitter_payload(state)

    if not params.auto_amplitude_servo_residual:
        manual_sigma_i = float(params.scintillation_index_per_sub)
        injected_sigma_i = float(math.hypot(manual_sigma_i, wavefront_sigma_i))
        diagnostics = None
        if wavefront_sigma_i > 0.0:
            diagnostics = {
                "mode": "manual",
                "sigma_I_manual": manual_sigma_i,
                "sigma_I_injected_before_wavefront": manual_sigma_i,
                "sigma_I_injected": injected_sigma_i,
                "sigma_I_injected_source": (
                    "manual_scintillation_plus_wavefront_amplitude_jitter"
                ),
                **wavefront_payload,
            }
        return injected_sigma_i, diagnostics

    photon_rate_per_sub_hz = _resolve_amp_servo_photon_rate_hz(state, params)
    airmass = _resolve_scene_airmass(state)
    servo_bandwidth_hz = _resolve_amp_servo_bandwidth_hz(
        params=params,
        wavelength_m=wavelength_m,
        sub_diameter_m=sub_diameter_m,
        photon_rate_per_sub_hz=photon_rate_per_sub_hz,
        airmass=airmass,
    )

    residual: AmplitudeServoResidual = amplitude_servo_residual_sigma_i(
        wavelength_m=wavelength_m,
        sub_diameter_m=sub_diameter_m,
        servo_bandwidth_hz=servo_bandwidth_hz,
        photon_rate_per_sub_hz=photon_rate_per_sub_hz,
        scintillation_index_h5m_zenith=float(
            params.auto_scintillation_anchor_h5m_zenith
        ),
        scintillation_height_km=float(params.auto_scintillation_height_km),
        airmass=airmass,
        predictive_gain_variance=float(params.auto_amp_predictive_gain_variance),
        high_altitude_wind_ms=float(params.auto_high_altitude_wind_ms),
    )
    open_loop_bandwidth_hz = 0.5 / float(residual.tau_scint_s)
    mode = str(getattr(params, "auto_amplitude_servo_mode", "closed_loop"))
    # amplitude_servo_residual_sigma_i caps the closed-loop residual at the
    # open-loop scintillation (the servo can always do nothing). A capped
    # residual is open-loop scintillation, so it carries the open-loop
    # bandwidth 0.5/tau_scint, not the servo bandwidth.
    capped = residual.sigma_I_residual >= residual.sigma_I_open
    if mode == "closed_loop" and not capped:
        injected_sigma_I = float(residual.sigma_I_residual)
        injected_source = "closed_loop_residual"
        injected_bandwidth_hz = float(residual.servo_bandwidth_hz)
    elif mode == "closed_loop":
        injected_sigma_I = float(residual.sigma_I_open)
        injected_source = "closed_loop_capped_at_open_loop"
        injected_bandwidth_hz = float(open_loop_bandwidth_hz)
    elif mode == "open_loop":
        injected_sigma_I = float(residual.sigma_I_open)
        injected_source = "open_loop_scintillation"
        injected_bandwidth_hz = float(open_loop_bandwidth_hz)
    else:
        raise ValueError(
            "sensitivity.detection_curve: auto_amplitude_servo_mode must be "
            "'closed_loop' or 'open_loop'."
        )

    combined_sigma_I = float(math.hypot(injected_sigma_I, wavefront_sigma_i))
    combined_source = (
        injected_source
        if wavefront_sigma_i == 0.0
        else f"{injected_source}_plus_wavefront_amplitude_jitter"
    )
    diagnostics = {
        "sigma_I_residual": float(residual.sigma_I_residual),
        "sigma_I_open": float(residual.sigma_I_open),
        "sigma_I_injected_before_wavefront": float(injected_sigma_I),
        "sigma_I_injected": combined_sigma_I,
        "sigma_I_injected_source": combined_source,
        "sigma_I_temporal": float(residual.sigma_I_temporal),
        "sigma_I_photon": float(residual.sigma_I_photon),
        "tau_loop_s": float(residual.tau_loop_s),
        "tau_scint_s": float(residual.tau_scint_s),
        "open_loop_scintillation_bandwidth_hz": float(open_loop_bandwidth_hz),
        "injected_amplitude_bandwidth_hz": float(injected_bandwidth_hz),
        "n_photons_per_sample": float(residual.n_photons_per_sample),
        "predictive_gain_variance": float(residual.predictive_gain_variance),
        "servo_bandwidth_hz": float(residual.servo_bandwidth_hz),
        "photon_rate_per_sub_hz": float(photon_rate_per_sub_hz),
        "airmass": float(airmass),
        "mode": mode,
        **wavefront_payload,
    }
    return combined_sigma_I, diagnostics


def _resolve_scene_airmass(state: SimulationState) -> float:
    """Return the scene airmass used by scintillation calculations."""

    altitude_deg = state.scene.altitude_deg
    if altitude_deg is None:
        return 1.0
    altitude = float(altitude_deg)
    if not math.isfinite(altitude) or altitude <= 0.0 or altitude > 90.0:
        raise ValueError(
            "sensitivity.detection_curve could not derive airmass from "
            f"scene.altitude_deg={altitude_deg!r}; expected 0 < altitude_deg <= 90."
        )
    return max(1.0, 1.0 / math.sin(math.radians(altitude)))


def _wavefront_amplitude_jitter_payload(
    state: SimulationState,
) -> tuple[float, dict[str, Any]]:
    """Return scalarized upstream wavefront amplitude jitter diagnostics."""

    raw = state.wavefront.amplitude_jitter_fraction
    if len(raw) == 0:
        return 0.0, {
            "wavefront_amplitude_jitter_fraction_rms": 0.0,
            "wavefront_amplitude_jitter_fraction_max": 0.0,
            "wavefront_amplitude_jitter_model": "none",
        }
    jitter = np.asarray(raw, dtype=np.float64)
    if jitter.ndim != 1:
        raise ValueError(
            "sensitivity.detection_curve: wavefront.amplitude_jitter_fraction "
            f"must be 1-D; got shape {jitter.shape}."
        )
    if not np.all(np.isfinite(jitter)):
        raise ValueError(
            "sensitivity.detection_curve: wavefront.amplitude_jitter_fraction "
            "must be finite."
        )
    if np.any(jitter < 0.0):
        raise ValueError(
            "sensitivity.detection_curve: wavefront.amplitude_jitter_fraction "
            "must be non-negative."
        )
    rms = float(np.sqrt(np.mean(jitter * jitter))) if jitter.size else 0.0
    return rms, {
        "wavefront_amplitude_jitter_fraction_rms": rms,
        "wavefront_amplitude_jitter_fraction_max": (
            float(np.max(jitter)) if jitter.size else 0.0
        ),
        "wavefront_amplitude_jitter_fraction_by_wavelength": tuple(
            float(value) for value in jitter
        ),
        "wavefront_amplitude_jitter_model": (
            "band-RMS scalarized independent fractional-intensity jitter; "
            "combined in quadrature with scintillation_index_per_sub before "
            "realized_null_depth_mc"
            if rms > 0.0
            else "none"
        ),
    }


def _central_obstruction_ratio(state: SimulationState, default: float = 0.0) -> float:
    """Resolve the linear central-obstruction ratio epsilon = d_obs / D.

    Phase 4 (KILO unifies the obscuration through the stellar + planet
    coupling paths): the canonical source is the upstream telescope
    stage's diagnostic component (e.g. ``telescope.fixed_aperture``),
    which publishes ``central_obstruction_ratio``. Falls back to
    ``default`` when no telescope diagnostic is present (atmosphere-only
    smoke tests).
    """

    for payload in reversed(tuple(state.geometry.components.values())):
        if not isinstance(payload, dict):
            continue
        value = payload.get("central_obstruction_ratio")
        if value is None:
            continue
        try:
            ratio = float(value)
        except (TypeError, ValueError):
            continue
        if 0.0 <= ratio < 1.0:
            return ratio
    return float(default)


def _coupling_per_sub_from_state(
    state: SimulationState,
    params: Any,
    n_modes: int,
    obstruction_ratio: float,
) -> tuple[NDArray[np.float64], str]:
    """Return the deployed per-subaperture injection coupling.

    The injection stages carry SMF coupling in field amplitudes rather
    than top-level throughput so detectors do not double-count it. The
    sensitivity stage, however, reconstructs its own stellar input field
    for the AO-realized-null calculation, so it must read the
    injection-stage diagnostic directly when one exists.
    """

    upstream = _find_injection_coupling(state)
    if upstream is not None:
        coupling, source = upstream
        return np.full(n_modes, coupling, dtype=np.float64), source

    if params.apply_strehl_coupling:
        mean_strehl = _band_mean_strehl(state)
        eta_geom = float(
            coupling_efficiency(
                mean_strehl,
                obstruction_ratio,
                apply_fresnel_loss=params.apply_fresnel_injection_loss,
            )
        )
        source = "wavefront.strehl_ratio+geometry.central_obstruction_ratio"
    elif params.apply_fresnel_injection_loss:
        eta_geom = 1.0 - 0.035
        source = "params.apply_fresnel_injection_loss"
    else:
        eta_geom = 1.0
        source = "unity"
    return np.full(n_modes, eta_geom, dtype=np.float64), source


def _find_injection_coupling(state: SimulationState) -> tuple[float, str] | None:
    """Find a band-mean injection coupling published by upstream stages."""

    budgets = (
        ("throughput", state.throughput.components),
        ("wavefront", state.wavefront.components),
    )
    for budget_name, components in budgets:
        for component_name, payload in reversed(tuple(components.items())):
            if not component_name.startswith(_INJECTION_COMPONENT_PREFIXES):
                continue
            coupling = _coupling_from_component_payload(payload)
            if coupling is not None:
                field_name, value = coupling
                return value, f"{budget_name}:{component_name}.{field_name}"
    return None


def _coupling_from_component_payload(payload: Any) -> tuple[str, float] | None:
    if not isinstance(payload, dict):
        return None
    for field_name in ("coupling_efficiency", "transmission_fraction"):
        if field_name not in payload:
            continue
        raw_values = payload[field_name]
        if raw_values is None:
            continue
        try:
            values = np.asarray(raw_values, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        finite = values[np.isfinite(values) & (values >= 0.0)]
        if finite.size:
            return field_name, float(np.mean(finite))
    return None


def _chip_input_stellar_rate_hz(state: SimulationState, params: Any) -> float:
    """Total chip-input stellar photon rate in counts/s.

    Phase 3 (KILO ``natural_design.py`` L797): the photon budget feeding
    the amplitude WFS is the science flux at the chip input,

        ref_rate_at_chip = stellar_photon_rate(jmag, lambda, dlambda, area)
                            * throughput_to_chip

    summed over the wavelength grid. nullsim assembles this from
    ``state.scene.star_jmag``, ``state.field.wavelength_grid_um`` (with
    Delta-lambda per bin), ``state.geometry.area_m2`` or
    ``geometry.effective_collecting_area_m2``, and
    ``state.throughput.transmission_fraction`` (per-wavelength upstream
    throughput).
    """

    from nullsim.physics.photometry import photon_rate_per_m2_per_bin

    if state.scene.star_jmag is None:
        raise ValueError(
            "sensitivity.detection_curve (chip-input amp-servo rate): "
            "scene.star_jmag must be populated by a scene stage."
        )
    wavelength_grid_um = state.field.wavelength_grid_um
    if not wavelength_grid_um:
        raise ValueError(
            "sensitivity.detection_curve (chip-input amp-servo rate): "
            "field.wavelength_grid_um is empty."
        )
    area_m2 = (
        state.geometry.effective_collecting_area_m2
        if state.geometry.effective_collecting_area_m2 is not None
        else state.geometry.area_m2
    )
    if area_m2 is None or float(area_m2) <= 0.0:
        raise ValueError(
            "sensitivity.detection_curve (chip-input amp-servo rate): "
            "geometry.area_m2 (or effective_collecting_area_m2) must be "
            "populated by a telescope stage."
        )

    wl = np.asarray(wavelength_grid_um, dtype=np.float64)
    if wl.size == 1:
        # Mirror the MKID/SNSPD single-bin convention (mkid.py:275,
        # snspd.py:214): use ``wl[0]`` itself as a 100% fractional-
        # bandwidth stand-in. The previous zero-bandwidth path drove the
        # chip-input rate to 0 and then raised in
        # ``_resolve_amp_servo_photon_rate_hz``, hard-failing degenerate
        # single-wavelength sanity configs where the detectors would
        # have run cleanly.
        deltas = np.array([wl[0]], dtype=np.float64)
    else:
        diffs = np.diff(wl)
        deltas = np.concatenate(
            [[diffs[0]], (diffs[:-1] + diffs[1:]) / 2.0, [diffs[-1]]]
        )

    transmission_arr = _throughput_before_detector_qe(state, wl.size)
    field_loss_arr = _amp_servo_field_applied_transmission(state, wl.size)

    # The run's own band by the pooled-band rule: a custom band containing
    # the grid center sets the zero point, else the nearest letter.
    current_band = active_zero_point_band(
        wavelength_grid_um,
        tuple(getattr(params, "simultaneous_science_band_specs", ()) or ()),
    )
    magnitude = band_magnitude(
        float(state.scene.star_jmag), current_band, state.scene.star_band_magnitudes
    )
    rate_per_m2 = np.array(
        [
            photon_rate_per_m2_per_bin(
                magnitude,
                float(w),
                float(b),
                band=current_band,
            )
            for w, b in zip(wl, deltas)
        ],
        dtype=np.float64,
    )
    chip_input_per_m2_hz = float(
        np.sum(rate_per_m2 * transmission_arr * field_loss_arr)
    )
    scale = _simultaneous_science_band_scale(
        state=state,
        params=params,
        current_wavelength_grid_um=wavelength_grid_um,
    )
    return chip_input_per_m2_hz * float(area_m2) * scale


def _throughput_before_detector_qe(
    state: SimulationState,
    n_wavelength_bins: int,
) -> NDArray[np.float64]:
    if state.throughput.transmission_fraction:
        transmission = np.asarray(
            state.throughput.transmission_fraction,
            dtype=np.float64,
        )
        if transmission.shape != (n_wavelength_bins,):
            raise ValueError(
                "sensitivity.detection_curve (chip-input amp-servo rate): "
                "throughput.transmission_fraction length does not match "
                "field.wavelength_grid_um."
            )
    else:
        transmission = np.ones(n_wavelength_bins, dtype=np.float64)

    for name, payload in state.throughput.components.items():
        if not name.startswith(("detector.mkid_qe", "detector.snspd_qe")):
            continue
        if not isinstance(payload, Mapping):
            continue
        detector_qe = _component_transmission_array(
            payload,
            n_wavelength_bins,
            source=f"sensitivity.detection_curve detector QE component {name!r}",
        )
        if np.any(detector_qe <= 0.0):
            raise ValueError(
                "sensitivity.detection_curve detector QE throughput entries "
                "must be positive when deriving the pre-detector amp-servo rate."
            )
        transmission = transmission / detector_qe
    return transmission


def _amp_servo_field_applied_transmission(
    state: SimulationState,
    n_wavelength_bins: int,
) -> NDArray[np.float64]:
    factor = np.ones(n_wavelength_bins, dtype=np.float64)
    for name, payload in state.throughput.components.items():
        if name.startswith(("transport.photometric_pickoff", "chip.", "detector.")):
            break
        if not isinstance(payload, Mapping) or not _is_field_applied_throughput(payload):
            continue
        factor *= _component_transmission_array(
            payload,
            n_wavelength_bins,
            source=f"sensitivity.detection_curve field-applied component {name!r}",
        )
    return factor


def _is_field_applied_throughput(payload: Mapping[str, Any]) -> bool:
    for key in (
        "field_amplitude_applied",
        "field_applied_loss",
        "per_mode_field_amplitude_applied",
    ):
        if payload.get(key) is True:
            return True
    source_model = str(payload.get("source_model", "")).lower()
    return "applied to field" in source_model or "field amplitudes" in source_model


def _component_transmission_array(
    payload: Mapping[str, Any],
    n_wavelength_bins: int,
    *,
    source: str,
) -> NDArray[np.float64]:
    component_fraction = payload.get("transmission_fraction")
    if component_fraction is None and payload.get("qe") is not None:
        component_fraction = payload.get("qe")
    if component_fraction is None:
        return np.ones(n_wavelength_bins, dtype=np.float64)
    component = np.asarray(component_fraction, dtype=np.float64)
    if component.shape == ():
        component = np.full(n_wavelength_bins, float(component), dtype=np.float64)
    if component.shape != (n_wavelength_bins,):
        raise ValueError(
            f"{source} length {component.size} does not match wavelength grid "
            f"length {n_wavelength_bins}."
        )
    return component


def _simultaneous_science_band_scale(
    *,
    state: SimulationState,
    params: Any,
    current_wavelength_grid_um: tuple[float, ...],
) -> float:
    bands = tuple(getattr(params, "simultaneous_science_bands", ()) or ())
    custom_bands = tuple(getattr(params, "simultaneous_science_band_specs", ()) or ())
    if not bands and not custom_bands:
        return 1.0
    if state.scene.star_jmag is None:
        raise ValueError(
            "sensitivity.detection_curve: simultaneous_science_bands requires "
            "scene.star_jmag so the extra band photon budget can be computed."
        )

    transmissions = tuple(
        getattr(params, "simultaneous_science_band_transmissions", ()) or ()
    )
    scale, _bands, _current_band = simultaneous_band_rate_scale(
        magnitude=float(state.scene.star_jmag),
        current_wavelength_grid_um=current_wavelength_grid_um,
        science_bands=bands,
        band_transmissions=transmissions,
        stage_name="sensitivity.detection_curve",
        custom_bands=custom_bands,
        band_magnitudes=state.scene.star_band_magnitudes,
    )

    return float(scale)


def _find_photometric_pickoff_payload(state: SimulationState) -> dict[str, Any] | None:
    """Return the physical amplitude-tap payload when one is upstream."""

    for name, payload in reversed(tuple(state.throughput.components.items())):
        if not name.startswith("transport.photometric_pickoff"):
            continue
        if isinstance(payload, dict):
            return payload
    return None


def _resolve_amp_servo_n_modes(
    state: SimulationState,
    params: Any,
    *,
    pickoff_payload: dict[str, Any] | None = None,
) -> int:
    """Pick the mode count that divides chip-input rate per amp WFS sub."""

    if pickoff_payload is not None:
        n_input_modes = pickoff_payload.get("n_input_modes")
        if n_input_modes is not None and int(n_input_modes) > 0:
            return int(n_input_modes)
    chip_payload = None
    for name, payload in reversed(state.results.components.items()):
        if name.startswith("chip.kernel_mzi_mesh") and isinstance(payload, dict):
            chip_payload = payload
            break
    if chip_payload is not None:
        n_modes_chip = chip_payload.get("n_modes")
        if n_modes_chip is not None and int(n_modes_chip) > 0:
            return int(n_modes_chip)
    n_bright = int(params.n_bright_ports)
    n_dark = int(params.n_dark_ports)
    n_spectro = int(getattr(params, "n_spectro_ports", 0))
    return n_bright + n_dark + n_spectro


def _resolve_amp_servo_photon_rate_hz(state: SimulationState, params: Any) -> float:
    """Return the per-sub photon rate driving the amplitude servo.

    Phase 3 (KILO ``natural_design.py`` L897): the amplitude WFS sees
    the full chip-input science flux, not the AO WFS photon budget.
    Priority:
      1. Explicit ``params.auto_amp_servo_photon_rate_per_sub_hz`` if
         positive.
      2. A physical ``transport.photometric_pickoff`` tap, when present.
         The tap fraction and pre-split physical mode count come from that
         stage so the amplitude WFS rate is not diluted by duplicated
         quadrature inputs.
      3. Chip-input rate ``ref_rate_at_chip`` (computed by
         :func:`_chip_input_stellar_rate_hz` from scene + geometry +
         throughput) multiplied by ``params.amp_wfs_pickoff_fraction``
         and divided by the chip mode count ``n_modes``.

    The pre-Phase-3 fallback read ``wfs_photons_per_subap_per_frame``
    from the AO ``ao_residual`` component; that is the GUIDE-star
    photon budget at the AO bench, not the science photons hitting the
    chip. Using it underestimates the amplitude-WFS rate by orders of
    magnitude on bright targets.
    """

    explicit = params.auto_amp_servo_photon_rate_per_sub_hz
    if explicit is not None:
        if explicit <= 0:
            raise ValueError(
                "sensitivity.detection_curve: "
                "auto_amp_servo_photon_rate_per_sub_hz must be > 0 "
                f"(got {explicit})."
            )
        return float(explicit)

    pickoff_payload = _find_photometric_pickoff_payload(state)
    pickoff = (
        float(pickoff_payload["tap_fraction"])
        if pickoff_payload is not None and "tap_fraction" in pickoff_payload
        else float(getattr(params, "amp_wfs_pickoff_fraction", 1.0))
    )
    if pickoff <= 0.0 or pickoff > 1.0:
        raise ValueError(
            "sensitivity.detection_curve: amplitude WFS pickoff fraction must "
            f"lie in (0, 1] (got {pickoff})."
        )

    chip_input_hz = _chip_input_stellar_rate_hz(state, params)
    n_modes = _resolve_amp_servo_n_modes(
        state,
        params,
        pickoff_payload=pickoff_payload,
    )
    rate_hz = pickoff * chip_input_hz / max(int(n_modes), 1)
    if rate_hz <= 0.0:
        raise ValueError(
            "sensitivity.detection_curve: chip-input amp-servo rate "
            f"resolved to {rate_hz} (must be > 0). Check scene.star_jmag, "
            "geometry.area_m2, and the upstream throughput chain."
        )
    return rate_hz


def _resolve_amp_servo_bandwidth_hz(
    *,
    params: Any,
    wavelength_m: float,
    sub_diameter_m: float,
    photon_rate_per_sub_hz: float,
    airmass: float,
) -> float:
    """Return the amplitude-servo bandwidth (fixed param or photon-optimum)."""

    explicit = params.auto_amp_servo_bandwidth_hz
    if explicit is not None:
        return float(explicit)
    return optimize_amplitude_servo_bandwidth(
        wavelength_m=wavelength_m,
        sub_diameter_m=sub_diameter_m,
        photon_rate_per_sub_hz=photon_rate_per_sub_hz,
        scintillation_index_h5m_zenith=float(
            params.auto_scintillation_anchor_h5m_zenith
        ),
        scintillation_height_km=float(params.auto_scintillation_height_km),
        airmass=float(airmass),
        predictive_gain_variance=float(params.auto_amp_predictive_gain_variance),
        high_altitude_wind_ms=float(params.auto_high_altitude_wind_ms),
        bandwidth_min_hz=float(params.auto_amp_servo_bandwidth_min_hz),
        bandwidth_max_hz=float(params.auto_amp_servo_bandwidth_max_hz),
    )


def _staged_background_rate_hz_per_dark_port(state: SimulationState) -> float:
    """Latest background.* component's per-dark-port rate, else 0.0."""

    for name in reversed(tuple(state.results.components)):
        if not name.startswith("background."):
            continue
        payload = state.results.components[name]
        if not isinstance(payload, dict):
            continue
        value = payload.get("background_rate_hz_per_dark_port")
        if (
            isinstance(value, (int, float))
            and math.isfinite(float(value))
            and float(value) >= 0.0
        ):
            return float(value)
    return 0.0


def _ft_published_f_3db_hz(state: SimulationState) -> float | None:
    """Return the closed-loop piston bandwidth the FT stage actually ran.

    Mirrors ``performance.standard._resolve_servo_bw``'s component lookup.
    Used as the piston leg of the f_eff variance blend: pre-fix the blend
    used the static ``auto_f_piston_hz`` default (100 Hz) while the real
    photon-Kalman loop runs at kHz-scale f_3db — inflating or deflating
    the systematic-noise term by up to ~10x across the J sweep (review
    2026-06-10 Issue 2).
    """

    # Newest first, like the residual lookup: a later fringe-tracking stage
    # supersedes an earlier one. Never fall through an explicit 0 Hz open-loop
    # tracker to an older stage or the 100 Hz default.
    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("fringe_tracking."):
            continue
        if not isinstance(payload, dict):
            continue
        for key in ("f_3db_hz", "servo_bandwidth_hz"):
            value = payload.get(key)
            if (
                isinstance(value, (int, float))
                and math.isfinite(float(value))
                and float(value) > 0.0
            ):
                return float(value)
        eff_open = payload.get("effective_common_bandwidth_hz")
        if (
            isinstance(eff_open, (int, float))
            and math.isfinite(float(eff_open))
            and float(eff_open) > 0.0
        ):
            return float(eff_open)
        if any(
            k in payload
            for k in ("f_3db_hz", "servo_bandwidth_hz", "effective_common_bandwidth_hz")
        ):
            return 0.0
        return None
    return None


def _ft_published_common_bw_split(
    state: SimulationState,
) -> tuple[float | None, float | None, float]:
    """Return ``(effective_bw_hz, fast_bw_hz, opd_static_variance_fraction)`` for common piston.

    When a rank-deficient open-loop tracker carries both a 0 Hz DC vibration
    line and fast atmospheric/broadband/fiber disturbances, the harmonic
    ``effective_common_bandwidth_hz`` is 0 while ``effective_common_fast_bandwidth_hz``
    and ``effective_common_opd_static_variance_fraction`` separate the static and
    fast OPD shares.
    """

    f_eff = _ft_published_f_3db_hz(state)
    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("fringe_tracking.") or not isinstance(payload, dict):
            continue
        raw_fast = payload.get("effective_common_fast_bandwidth_hz")
        raw_static = payload.get("effective_common_opd_static_variance_fraction")
        if raw_static is None:
            # Older payloads carry only the leakage-variance share, which
            # closed_loop defines as the square of the OPD share.
            legacy = payload.get("effective_common_static_variance_fraction")
            if isinstance(legacy, (int, float)) and math.isfinite(float(legacy)):
                raw_static = math.sqrt(min(max(float(legacy), 0.0), 1.0))
        fast_bw = (
            float(raw_fast)
            if isinstance(raw_fast, (int, float))
            and math.isfinite(float(raw_fast))
            and float(raw_fast) >= 0.0
            else f_eff
        )
        static_frac = (
            min(max(float(raw_static), 0.0), 1.0)
            if isinstance(raw_static, (int, float)) and math.isfinite(float(raw_static))
            else (1.0 if f_eff is not None and f_eff <= 0.0 else 0.0)
        )
        return f_eff, fast_bw, static_frac
    return f_eff, f_eff, 0.0


def _ft_fiber_per_mode_leg(state: SimulationState) -> tuple[float, float] | None:
    """Return ``(rms_m, bandwidth_hz)`` of the FT per-mode fiber drift residual.

    ``fringe_tracking.closed_loop`` books the tracked per-fiber OPD drift into
    its per-mode IID residual but tracks it with its own photon-limited loop,
    whose bandwidth differs from the common loop's ``f_3db_hz``. ``None`` when
    the newest FT component carries no fiber term.
    """

    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("fringe_tracking.") or not isinstance(payload, dict):
            continue
        rms_nm = payload.get("fiber_per_mode_residual_nm")
        bandwidth_hz = payload.get("fiber_per_mode_bandwidth_hz")
        if rms_nm is None or bandwidth_hz is None or float(rms_nm) <= 0.0:
            return None
        return float(rms_nm) * 1.0e-9, float(bandwidth_hz)
    return None


def _ft_arm_local_fiber_covariance_m2(state: SimulationState) -> NDArray[np.float64] | None:
    """Return optional arm-local fiber OPD covariance published by fringe tracking."""

    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("fringe_tracking.") or not isinstance(payload, dict):
            continue
        cov = payload.get("arm_local_fiber_covariance_m2")
        if cov is None:
            return None
        arr = np.asarray(cov, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
            return arr
        return None
    return None


def _ft_arm_local_fiber_covariance_m2_per_arm(
    state: SimulationState,
    n_arms: int,
) -> tuple[NDArray[np.float64], ...] | None:
    """Return optional per-arm fiber OPD covariances published by fringe tracking."""

    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("fringe_tracking.") or not isinstance(payload, dict):
            continue
        covs = payload.get("arm_local_fiber_covariance_m2_per_arm")
        if covs is None:
            return None
        arr = np.asarray(covs, dtype=np.float64)
        if (
            arr.ndim == 3
            and arr.shape[0] == int(n_arms)
            and arr.shape[1] == arr.shape[2]
        ):
            return tuple(np.asarray(arr[a], dtype=np.float64) for a in range(int(n_arms)))
        return None
    return None


def _ft_arm_local_fiber_covariance_m2_joint(
    state: SimulationState,
    n_arms: int,
    n_phys: int,
) -> NDArray[np.float64] | None:
    """Return optional joint multi-arm fiber OPD covariance published by fringe tracking."""

    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("fringe_tracking.") or not isinstance(payload, dict):
            continue
        cov = payload.get("arm_local_fiber_covariance_m2_joint")
        if cov is None:
            return None
        arr = np.asarray(cov, dtype=np.float64)
        expected = int(n_arms) * int(n_phys)
        if arr.ndim == 2 and arr.shape == (expected, expected):
            return arr
        return None
    return None


def _ft_common_local_fiber_cross_covariance_m2_joint(
    state: SimulationState,
    n_arms: int,
    n_phys: int,
) -> NDArray[np.float64] | None:
    """Return optional common-to-local OPD cross-covariance published by fringe tracking."""

    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("fringe_tracking.") or not isinstance(payload, dict):
            continue
        cov = payload.get("common_local_fiber_cross_covariance_m2_joint")
        if cov is None:
            return None
        arr = np.asarray(cov, dtype=np.float64)
        expected = int(n_arms) * int(n_phys)
        if arr.ndim == 2 and arr.shape == (expected, expected):
            return arr
        return None
    return None


def _piston_dc_leakage_static_fraction(
    *,
    opd_static_fraction: float,
    unitary_stacks: NDArray[np.complex128],
    unitary_arm_weights: NDArray[np.float64],
    stellar_fields_per_arm: Sequence[NDArray[np.complex128]],
    dark_indices: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    wavelength_weights: NDArray[np.float64],
    arm_wl_weights: NDArray[np.float64] | None,
    mode_group_indices: NDArray[np.intp] | None,
    bias_leakage_per_arm: Sequence[float],
    mc_per_arm: Sequence[RealizedNullResult],
    shared_piston_covariance_m2: NDArray[np.float64] | None,
    common_piston_covariance_m2: NDArray[np.float64] | None = None,
    trim_shared_arms: bool = False,
) -> float:
    """Convert common-piston OPD static fraction to exact leakage static fraction.

    For ``p(t) = S + F(t)`` with independent Gaussian static ``S ~ N(0, C_static)``
    and fast ``F(t) ~ N(0, C_tot - C_static)``, where ``C_static = s_opd * C_common``
    contains only the static part of the inter-telescope common mode (never the
    fast IID AO diagonal), the linear and quadratic static leakage variance
    shares are ``a^T C_static a`` and ``2 tr(B C_static B C_static)`` relative to
    the corresponding totals under ``C_tot``. The trim-bias beat term adds per
    arm with squared weights for independent trims; a shared trim actuator
    applies one bias vector, so the arms' bias responses add before the
    covariance contraction, as in the main MC's shared-trim cross term.
    """

    s_opd = min(max(float(opd_static_fraction), 0.0), 1.0)
    if s_opd <= 0.0:
        return 0.0
    if s_opd >= 1.0 and common_piston_covariance_m2 is None:
        return 1.0
    if shared_piston_covariance_m2 is None:
        return s_opd * s_opd
    n_arms = int(unitary_stacks.shape[0])
    n_modes = int(unitary_stacks.shape[2])
    n_wl = int(wavelengths_m.size)

    def _expand_cov(mat: NDArray[np.float64]) -> NDArray[np.float64] | None:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.shape == (n_modes, n_modes):
            out = arr
        elif (
            mode_group_indices is not None
            and arr.ndim == 2
            and arr.shape[0] == arr.shape[1]
            and int(np.max(mode_group_indices)) < arr.shape[0]
        ):
            out = arr[np.ix_(mode_group_indices, mode_group_indices)]
        else:
            return None
        return 0.5 * (out + out.T)

    c_chip = _expand_cov(shared_piston_covariance_m2)
    if c_chip is None:
        return s_opd * s_opd
    if common_piston_covariance_m2 is not None:
        c_common = _expand_cov(common_piston_covariance_m2)
        c_static = s_opd * (c_common if c_common is not None else c_chip)
    else:
        c_static = s_opd * c_chip
    k_vec = 2.0 * math.pi / wavelengths_m
    fields_list: list[NDArray[np.complex128]] = []
    arm_tot_ws: list[float] = []
    arm_w_wls: list[NDArray[np.float64]] = []
    beta_sqs: list[float] = []
    for arm_idx in range(n_arms):
        raw_f = np.asarray(stellar_fields_per_arm[arm_idx], dtype=np.complex128)
        if raw_f.ndim == 1:
            f_az = np.broadcast_to(raw_f[np.newaxis, np.newaxis, :], (1, n_wl, n_modes))
        elif raw_f.ndim == 2:
            f_az = np.broadcast_to(raw_f[:, np.newaxis, :], (raw_f.shape[0], n_wl, n_modes))
        else:
            f_az = raw_f
        fields_list.append(f_az)
        w_wl_a = wavelength_weights
        tot_w_a = float(unitary_arm_weights[arm_idx])
        if arm_wl_weights is not None and arm_wl_weights.shape == (n_arms, n_wl):
            aw_row = np.asarray(arm_wl_weights[arm_idx], dtype=np.float64)
            aw_sum = float(np.sum(aw_row))
            tot_w_a = aw_sum
            if aw_sum > 0.0:
                w_wl_a = aw_row / aw_sum
        arm_tot_ws.append(tot_w_a)
        arm_w_wls.append(w_wl_a)
        bias_a = max(float(bias_leakage_per_arm[arm_idx]), 0.0)
        b_sq = 0.0
        if bias_a > 0.0 and mc_per_arm[arm_idx].bias_dark_response is not None:
            resp_a = np.asarray(
                mc_per_arm[arm_idx].bias_dark_response, dtype=np.complex128
            )
            d_mom = float(np.mean(np.einsum("w,awdm->a", w_wl_a, np.abs(resp_a) ** 2)))
            if d_mom > 0.0:
                b_sq = bias_a / d_mom
        beta_sqs.append(b_sq)
    n_az = max(int(f.shape[0]) for f in fields_list)
    v_lin_tot = 0.0
    v_lin_stat = 0.0
    v_quad_tot = 0.0
    v_quad_stat = 0.0
    for az_idx in range(n_az):
        a_tot = np.zeros(n_modes, dtype=np.float64)
        b_tot = np.zeros((n_modes, n_modes), dtype=np.float64)
        bias_lin_tot = 0.0
        bias_lin_stat = 0.0
        g_shared = np.zeros((n_modes, n_modes), dtype=np.float64)
        for arm_idx in range(n_arms):
            f_az = fields_list[arm_idx]
            f_wl = f_az[min(az_idx, f_az.shape[0] - 1)]
            norms = np.sqrt(np.sum(np.abs(f_wl) ** 2, axis=1, keepdims=True))
            e_wl = np.where(norms > 0.0, f_wl / np.where(norms > 0.0, norms, 1.0), 0.0)
            u_d = unitary_stacks[arm_idx, dark_indices, :, :]
            w_a = arm_tot_ws[arm_idx]
            w_wl_a = arm_w_wls[arm_idx]
            d0 = np.einsum("dmw,wm->wd", u_d, e_wl)
            d1_p = 1j * np.transpose(u_d, (1, 2, 0)) * e_wl.T[:, :, np.newaxis]
            a_w = 2.0 * k_vec[np.newaxis, :] * np.sum(
                (d0[np.newaxis, :, :].conj() * d1_p).real, axis=2
            )
            a_tot += w_a * (a_w @ w_wl_a)
            if beta_sqs[arm_idx] > 0.0:
                c_conj = (np.transpose(u_d, (2, 0, 1)) * e_wl[:, np.newaxis, :]).conj()
                g_pm = np.einsum("w,wdm,pwd->pm", w_wl_a * k_vec, c_conj, d1_p).imag
                if trim_shared_arms:
                    g_shared += w_a * math.sqrt(beta_sqs[arm_idx]) * g_pm
                else:
                    coeff = (w_a * w_a) * 4.0 * beta_sqs[arm_idx]
                    bias_lin_tot += coeff * float(
                        np.einsum("pm,pq,qm->", g_pm, c_chip, g_pm)
                    )
                    bias_lin_stat += coeff * float(
                        np.einsum("pm,pq,qm->", g_pm, c_static, g_pm)
                    )
            wk2 = w_wl_a * (k_vec * k_vec)
            b_d1 = np.einsum("w,mwd,nwd->mn", wk2, d1_p.conj(), d1_p).real
            u_h_d0 = np.einsum("dmw,wd->wm", u_d.conj(), d0)
            m_band = wk2 @ (-(u_h_d0.conj() * e_wl).real)
            b_tot += w_a * (b_d1 + np.diag(m_band))
        if trim_shared_arms:
            bias_lin_tot = 4.0 * float(np.einsum("pm,pq,qm->", g_shared, c_chip, g_shared))
            bias_lin_stat = 4.0 * float(
                np.einsum("pm,pq,qm->", g_shared, c_static, g_shared)
            )
        v_lin_tot += max(float(a_tot @ c_chip @ a_tot) + bias_lin_tot, 0.0)
        v_lin_stat += max(float(a_tot @ c_static @ a_tot) + bias_lin_stat, 0.0)
        bc_tot = b_tot @ c_chip
        bc_stat = b_tot @ c_static
        v_quad_tot += max(2.0 * float(np.sum(bc_tot * bc_tot.T)), 0.0)
        v_quad_stat += max(2.0 * float(np.sum(bc_stat * bc_stat.T)), 0.0)
    v_tot = v_lin_tot + v_quad_tot
    if v_tot <= 0.0:
        return 0.0 if common_piston_covariance_m2 is not None else s_opd * s_opd
    return float(min(max((v_lin_stat + v_quad_stat) / v_tot, 0.0), 1.0))


def _staged_detector_dark_rate_hz_per_port(state: SimulationState) -> float:
    """Latest detector.* (or upstream performance.*) per-port dark count rate, else 0.0.

    Inspects only the newest ``detector.*`` component so a superseded SNSPD's
    dark rate never bleeds into a newer MKID stage without a dark-rate key (#8).
    """

    for prefix in ("detector.", "performance."):
        for name, payload in reversed(tuple(state.results.components.items())):
            if not name.startswith(prefix) or not isinstance(payload, dict):
                continue
            for key in ("dark_rate_hz_per_port", "snspd_dark_rate_hz"):
                value = payload.get(key)
                if (
                    isinstance(value, (int, float))
                    and math.isfinite(float(value))
                    and float(value) >= 0.0
                ):
                    return float(value)
            if prefix == "detector.":
                return 0.0
    return 0.0


def _staged_sky_rate_hz_per_dark_port_wl(
    state: SimulationState,
    dark_indices: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    *,
    n_arms: int = 1,
) -> NDArray[np.float64]:
    """Per-(arm, dark_port, wavelength) sky/zodi/thermal background rate in Hz.

    Uses the latest ``background.*`` stage's per-bin spectrum (``sky_rate_hz_per_bin``
    or HWO ``zodi_rate_hz_per_bin``) and per-arm/per-port routing matrices when
    present so structured near-IR sky, space zodi, and unequal PBS arm routing
    enter matched-filter whitening intact. Falls back to the scalar per-dark-port
    rate distributed by wavelength bin width.
    """

    n_dark = int(dark_indices.size)
    n_wl = int(wavelengths_m.size)
    n_arms_eff = max(int(n_arms), 1)
    if n_wl > 1:
        edges = np.empty(n_wl + 1, dtype=np.float64)
        edges[1:-1] = 0.5 * (wavelengths_m[:-1] + wavelengths_m[1:])
        edges[0] = wavelengths_m[0] - 0.5 * (wavelengths_m[1] - wavelengths_m[0])
        edges[-1] = wavelengths_m[-1] + 0.5 * (wavelengths_m[-1] - wavelengths_m[-2])
        dl_w = np.maximum(np.diff(edges), 0.0)
        dl_sum = float(np.sum(dl_w))
        dl_w = dl_w / dl_sum if dl_sum > 0.0 else np.full(n_wl, 1.0 / n_wl, dtype=np.float64)
    else:
        dl_w = np.ones(1, dtype=np.float64)

    for name in reversed(tuple(state.results.components)):
        if not name.startswith("background."):
            continue
        payload = state.results.components[name]
        if not isinstance(payload, dict):
            continue
        zodi_per_port_wl = payload.get("zodi_rate_hz_per_dark_port_wl")
        if zodi_per_port_wl is not None:
            z_arr = np.asarray(zodi_per_port_wl, dtype=np.float64)
            zodi_idx = payload.get("zodi_dark_port_indices")
            if zodi_idx is not None:
                idx_list = [
                    int(p) for p in np.asarray(zodi_idx, dtype=np.intp).reshape(-1)
                ]
                pos_by_port = {p: i for i, p in enumerate(idx_list)}
                if all(int(d) in pos_by_port for d in dark_indices):
                    sel = np.asarray(
                        [pos_by_port[int(d)] for d in dark_indices], dtype=np.intp
                    )
                    n_zodi_ports = len(idx_list)
                    if z_arr.shape == (n_arms_eff, n_zodi_ports, n_wl):
                        return np.maximum(z_arr[:, sel, :], 0.0).copy()
                    if z_arr.shape == (n_zodi_ports, n_wl):
                        return np.broadcast_to(
                            np.maximum(z_arr[sel, :], 0.0)[np.newaxis, :, :],
                            (n_arms_eff, n_dark, n_wl),
                        ).copy()
            else:
                if z_arr.shape == (n_arms_eff, n_dark, n_wl):
                    return np.maximum(z_arr, 0.0).copy()
                if z_arr.shape == (n_dark, n_wl):
                    return np.broadcast_to(
                        np.maximum(z_arr, 0.0)[np.newaxis, :, :],
                        (n_arms_eff, n_dark, n_wl),
                    ).copy()
        routing = payload.get("sky_routing_fraction_per_port")
        routing_per_arm = payload.get("sky_routing_fraction_per_arm_port")
        sky_per_bin = payload.get("sky_rate_hz_per_bin")
        if sky_per_bin is None:
            sky_per_bin = payload.get("zodi_rate_hz_per_bin")
        if routing is not None and sky_per_bin is not None:
            r_arr = np.asarray(routing, dtype=np.float64)
            s_arr = np.asarray(sky_per_bin, dtype=np.float64)
            if (
                r_arr.ndim == 2
                and r_arr.shape[1] == n_wl
                and s_arr.shape == (n_wl,)
                and n_dark > 0
                and int(np.max(dark_indices)) < r_arr.shape[0]
            ):
                ref_dark = payload.get("sky_routing_dark_port_indices")
                ref_idx = (
                    np.asarray(ref_dark, dtype=np.intp)
                    if ref_dark is not None
                    else dark_indices
                )
                if ref_idx.size > 0 and int(np.max(ref_idx)) < r_arr.shape[0]:
                    mean_r = np.mean(r_arr[ref_idx, :], axis=0)
                    safe_r = np.where(mean_r > 0.0, mean_r, 1.0)
                    rate_in = np.where(mean_r > 0.0, np.maximum(s_arr, 0.0) / safe_r, 0.0)
                    r_arm_arr = (
                        np.asarray(routing_per_arm, dtype=np.float64)
                        if routing_per_arm is not None
                        else None
                    )
                    if (
                        r_arm_arr is not None
                        and r_arm_arr.ndim == 3
                        and r_arm_arr.shape[0] == n_arms_eff
                        and r_arm_arr.shape[2] == n_wl
                        and int(np.max(dark_indices)) < r_arm_arr.shape[1]
                    ):
                        sky_apw = np.maximum(
                            r_arm_arr[:, dark_indices, :] * rate_in[np.newaxis, np.newaxis, :],
                            0.0,
                        )
                    else:
                        sky_pw = np.maximum(
                            r_arr[dark_indices, :] * rate_in[np.newaxis, :], 0.0
                        )
                        sky_apw = np.broadcast_to(
                            sky_pw[np.newaxis, :, :], (n_arms_eff, n_dark, n_wl)
                        ).copy()
                    additive = 0.0
                    for key in ("thermal_background_hz_per_port", "exozodi_background_hz_per_port"):
                        val = payload.get(key)
                        if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0.0:
                            additive += float(val)
                    if additive > 0.0:
                        sky_apw = sky_apw + additive * dl_w[np.newaxis, np.newaxis, :]
                    return sky_apw
        elif sky_per_bin is not None:
            s_arr = np.asarray(sky_per_bin, dtype=np.float64)
            if s_arr.shape == (n_wl,):
                sky_apw = np.broadcast_to(
                    np.maximum(s_arr, 0.0)[np.newaxis, np.newaxis, :],
                    (n_arms_eff, n_dark, n_wl),
                ).copy()
                additive = 0.0
                for key in ("thermal_background_hz_per_port", "exozodi_background_hz_per_port"):
                    val = payload.get(key)
                    if isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0.0:
                        additive += float(val)
                if additive > 0.0:
                    sky_apw = sky_apw + additive * dl_w[np.newaxis, np.newaxis, :]
                return sky_apw
        scalar_rate = payload.get("background_rate_hz_per_dark_port")
        if (
            isinstance(scalar_rate, (int, float))
            and math.isfinite(float(scalar_rate))
            and float(scalar_rate) >= 0.0
        ):
            return np.broadcast_to(
                float(scalar_rate) * dl_w[np.newaxis, np.newaxis, :],
                (n_arms_eff, n_dark, n_wl),
            ).copy()
    return np.zeros((n_arms_eff, n_dark, n_wl), dtype=np.float64)


def _fiber_effective_bandwidths_from_chip(
    *,
    state: SimulationState,
    unitary_stacks: NDArray[np.complex128],
    unitary_arm_weights: NDArray[np.float64],
    stellar_fields_per_arm: Sequence[NDArray[np.complex128]],
    dark_indices: NDArray[np.intp],
    wavelengths_m: NDArray[np.float64],
    wavelength_weights: NDArray[np.float64],
    mode_group_indices: NDArray[np.intp] | None,
    bias_leakage_per_arm: Sequence[float],
    mc_per_arm: Sequence[RealizedNullResult],
    variance_scale: float = 1.0,
    f_piston_hz: float | None = None,
    shared_piston_covariance_m2: NDArray[np.float64] | None = None,
    static_piston_covariance_m2: NDArray[np.float64] | None = None,
    arm_wl_weights: NDArray[np.float64] | None = None,
    fibers_common_across_arms: bool = False,
    trim_shared_arms: bool = False,
) -> tuple[float | None, float | None]:
    """Dark-port leakage-variance-weighted fiber and piston-fiber cross bandwidths.

    Evaluates the exact leading-order Gaussian Isserlis/Wick band-leakage
    autocovariance integral across all independent OU fiber eigenmodes
    (scaled by ``variance_scale = ao_piston_scale**2``):
    - linear static/bias beating for mode ``j`` averages at bandwidth ``f_j``,
    - quadratic fiber leakage pair ``(j, k)`` averages at bandwidth
      ``bw_pair[j, k]`` (``2 f_j`` on the diagonal for pure OU, or exact
      delayed-OU quadratic bandwidth when Kalman-Bucy parameters are present),
    - mixed piston-fiber bilinear term ``2 p^T B_pq q`` for fiber eigenmode
      ``k`` is linear in ``q_k`` (autocorrelation ``rho_p * rho_{q_k}``), so it
      averages at ``f_piston_hz + f_k`` weighted by each mode's cross variance
      ``4 (B_pq[:, k]^T C_shared B_pq[:, k]) Var(q_k)``.
    With ``trim_shared_arms`` one trim bias vector serves every arm, so for
    joint fiber modes the arms' bias responses add before squaring. Modes
    local to one arm see each arm's bias independently either way.
    Returns ``(f_fiber_leak_hz, f_cross_hz)``, with ``None`` entries when
    per-arm eigenmodes were not published or the corresponding variance is zero.
    """

    from nullsim.physics.fringe_tracking import (
        delayed_ou_exponential_cross_bandwidth_hz,
        delayed_ou_quadratic_bandwidth_matrix_hz,
    )

    eigenmodes_joint = None
    eigenmodes_per_arm = None
    for name, payload in reversed(tuple(state.results.components.items())):
        if name.startswith("fringe_tracking.") and isinstance(payload, dict):
            eigenmodes_joint = payload.get("arm_local_fiber_eigenmodes_joint")
            eigenmodes_per_arm = payload.get("arm_local_fiber_eigenmodes_per_arm")
            break
    n_arms = int(unitary_stacks.shape[0])
    if fibers_common_across_arms and n_arms > 1:
        # One fiber set feeds every arm: each fiber mode moves all arms
        # together, so treat the first arm's modes as joint modes with the
        # same basis in every arm (leakage terms then add coherently).
        eigenmodes_joint = None
        first = (
            eigenmodes_per_arm[0]
            if isinstance(eigenmodes_per_arm, (list, tuple)) and eigenmodes_per_arm
            else None
        )
        if isinstance(first, dict):
            basis0 = np.asarray(first.get("basis", ()), dtype=np.float64)
            if basis0.ndim == 2:
                eigenmodes_joint = {
                    **first,
                    "basis": np.broadcast_to(basis0, (n_arms, *basis0.shape)),
                }
    n_modes = int(unitary_stacks.shape[2])
    n_wl = int(wavelengths_m.size)
    var_scale = max(float(variance_scale), 0.0)
    if var_scale <= 0.0:
        return None, None

    def _expand_piston_cov(
        mat: NDArray[np.float64] | None,
    ) -> NDArray[np.float64] | None:
        if mat is None:
            return None
        cov_raw = np.asarray(mat, dtype=np.float64)
        if cov_raw.shape == (n_modes, n_modes):
            out = cov_raw
        elif (
            mode_group_indices is not None
            and cov_raw.ndim == 2
            and cov_raw.shape[0] == cov_raw.shape[1]
            and int(np.max(mode_group_indices)) < cov_raw.shape[0]
        ):
            out = cov_raw[np.ix_(mode_group_indices, mode_group_indices)]
        else:
            return None
        return 0.5 * (out + out.T)

    shared_cov_chip = _expand_piston_cov(shared_piston_covariance_m2)
    static_cov_chip = _expand_piston_cov(static_piston_covariance_m2)
    fast_cov_chip: NDArray[np.float64] | None = None
    if shared_cov_chip is not None and static_cov_chip is not None:
        diff_cov = shared_cov_chip - static_cov_chip
        fast_cov_chip = 0.5 * (diff_cov + diff_cov.T)

    f_piston_val = (
        max(float(f_piston_hz), 0.0)
        if (f_piston_hz is not None and math.isfinite(float(f_piston_hz)))
        else None
    )

    k_vec = 2.0 * math.pi / wavelengths_m
    if isinstance(eigenmodes_joint, dict):
        variances_j = (
            np.asarray(eigenmodes_joint.get("variances_m2", ()), dtype=np.float64)
            * var_scale
        )
        bandwidths_j = np.asarray(
            eigenmodes_joint.get("bandwidths_hz", ()), dtype=np.float64
        )
        basis_j = np.asarray(eigenmodes_joint.get("basis", ()), dtype=np.float64)
        if (
            variances_j.ndim == 1
            and bandwidths_j.shape == variances_j.shape
            and basis_j.ndim == 3
            and basis_j.shape[0] == n_arms
            and basis_j.shape[2] == variances_j.size
        ):
            active_vars_j: list[float] = []
            active_bws_j: list[float] = []
            active_vecs_j: list[list[NDArray[np.float64]]] = [[] for _ in range(n_arms)]
            active_indices_j: list[int] = []
            valid_joint = True
            for k_i in range(variances_j.size):
                var_k = float(variances_j[k_i])
                f_k = float(bandwidths_j[k_i])
                if (
                    var_k <= 0.0
                    or f_k <= 0.0
                    or not math.isfinite(var_k)
                    or not math.isfinite(f_k)
                ):
                    continue
                arm_vecs_k: list[NDArray[np.float64]] = []
                for arm_idx in range(n_arms):
                    v_phys = basis_j[arm_idx, :, k_i]
                    if mode_group_indices is not None:
                        if int(np.max(mode_group_indices)) >= v_phys.size:
                            valid_joint = False
                            break
                        v_chip = v_phys[mode_group_indices]
                    elif v_phys.size == n_modes:
                        v_chip = v_phys
                    else:
                        valid_joint = False
                        break
                    arm_vecs_k.append(np.asarray(v_chip, dtype=np.float64))
                if not valid_joint:
                    break
                active_vars_j.append(var_k)
                active_bws_j.append(f_k)
                active_indices_j.append(k_i)
                for arm_idx in range(n_arms):
                    active_vecs_j[arm_idx].append(arm_vecs_k[arm_idx])
            if valid_joint and active_indices_j:
                k_act = len(active_indices_j)
                vars_j_arr = np.asarray(active_vars_j, dtype=np.float64)
                bws_j_arr = np.asarray(active_bws_j, dtype=np.float64)
                vecs_j_per_arm = [
                    np.stack(active_vecs_j[a], axis=0) for a in range(n_arms)
                ]
                ou_keys = ("sigma2_m2", "p0_m2", "a_s_inv", "a_cl_s_inv", "latency_s")
                if all(k in eigenmodes_joint for k in ou_keys):
                    idx_arr = np.asarray(active_indices_j, dtype=np.intp)
                    s2_j = np.asarray(eigenmodes_joint["sigma2_m2"], dtype=np.float64)[idx_arr]
                    p0_j = np.asarray(eigenmodes_joint["p0_m2"], dtype=np.float64)[idx_arr]
                    a_j = np.asarray(eigenmodes_joint["a_s_inv"], dtype=np.float64)[idx_arr]
                    a_cl_j = np.asarray(eigenmodes_joint["a_cl_s_inv"], dtype=np.float64)[idx_arr]
                    lat_j = np.asarray(eigenmodes_joint["latency_s"], dtype=np.float64)[idx_arr]
                    bw_pair_j = delayed_ou_quadratic_bandwidth_matrix_hz(
                        sigma2_m2=s2_j,
                        p0_m2=p0_j,
                        a_s_inv=a_j,
                        a_cl_s_inv=a_cl_j,
                        latency_s=lat_j,
                    )
                    bw_cross_j = (
                        bws_j_arr
                        if f_piston_val is None
                        else delayed_ou_exponential_cross_bandwidth_hz(
                            sigma2_m2=s2_j,
                            p0_m2=p0_j,
                            a_s_inv=a_j,
                            a_cl_s_inv=a_cl_j,
                            latency_s=lat_j,
                            f_exp_hz=f_piston_val,
                        )
                    )
                else:
                    bw_pair_j = bws_j_arr[:, np.newaxis] + bws_j_arr[np.newaxis, :]
                    bw_cross_j = (
                        bws_j_arr if f_piston_val is None else (f_piston_val + bws_j_arr)
                    )

                fields_list: list[NDArray[np.complex128]] = []
                arm_tot_ws: list[float] = []
                arm_w_wls: list[NDArray[np.float64]] = []
                beta_sqs: list[float] = []
                for arm_idx in range(n_arms):
                    raw_f = np.asarray(stellar_fields_per_arm[arm_idx], dtype=np.complex128)
                    if raw_f.ndim == 1:
                        f_az = np.broadcast_to(raw_f[np.newaxis, np.newaxis, :], (1, n_wl, n_modes))
                    elif raw_f.ndim == 2:
                        f_az = np.broadcast_to(raw_f[:, np.newaxis, :], (raw_f.shape[0], n_wl, n_modes))
                    else:
                        f_az = raw_f
                    fields_list.append(f_az)
                    w_wl_a = wavelength_weights
                    tot_w_a = float(unitary_arm_weights[arm_idx])
                    if arm_wl_weights is not None and arm_wl_weights.shape == (n_arms, n_wl):
                        aw_row = np.asarray(arm_wl_weights[arm_idx], dtype=np.float64)
                        aw_sum = float(np.sum(aw_row))
                        tot_w_a = aw_sum
                        if aw_sum > 0.0:
                            w_wl_a = aw_row / aw_sum
                    arm_tot_ws.append(tot_w_a)
                    arm_w_wls.append(w_wl_a)
                    bias_a = max(float(bias_leakage_per_arm[arm_idx]), 0.0)
                    b_sq = 0.0
                    if bias_a > 0.0 and mc_per_arm[arm_idx].bias_dark_response is not None:
                        resp_a = np.asarray(
                            mc_per_arm[arm_idx].bias_dark_response, dtype=np.complex128
                        )
                        d_mom = float(
                            np.mean(np.einsum("w,awdm->a", w_wl_a, np.abs(resp_a) ** 2))
                        )
                        if d_mom > 0.0:
                            b_sq = bias_a / d_mom
                    beta_sqs.append(b_sq)

                n_az_j = max(int(f.shape[0]) for f in fields_list)
                num_j = 0.0
                den_j = 0.0
                c_num_j = 0.0
                c_den_j = 0.0
                for az_idx in range(n_az_j):
                    a_band_tot = np.zeros(k_act, dtype=np.float64)
                    a_bias_sq_tot = np.zeros(k_act, dtype=np.float64)
                    g_shared_km: NDArray[np.float64] | None = None
                    b_mat_tot = np.zeros((k_act, k_act), dtype=np.float64)
                    b_pq_tot = np.zeros((n_modes, k_act), dtype=np.float64)
                    for arm_idx in range(n_arms):
                        f_az = fields_list[arm_idx]
                        f_wl = f_az[min(az_idx, f_az.shape[0] - 1)]
                        norms = np.sqrt(np.sum(np.abs(f_wl) ** 2, axis=1, keepdims=True))
                        e_wl = np.where(
                            norms > 0.0, f_wl / np.where(norms > 0.0, norms, 1.0), 0.0
                        )
                        u_d = unitary_stacks[arm_idx, dark_indices, :, :]
                        vecs_a = vecs_j_per_arm[arm_idx]
                        w_a = arm_tot_ws[arm_idx]
                        w_wl_a = arm_w_wls[arm_idx]
                        d0 = np.einsum("dmw,wm->wd", u_d, e_wl)
                        d1_all = np.einsum("dmw,km,wm->kwd", u_d, vecs_a, 1j * e_wl)
                        a_w = 2.0 * k_vec[np.newaxis, :] * np.sum(
                            (d0[np.newaxis, :, :].conj() * d1_all).real, axis=2
                        )
                        a_band_tot += w_a * (a_w @ w_wl_a)
                        if beta_sqs[arm_idx] > 0.0:
                            c_conj = (
                                np.transpose(u_d, (2, 0, 1)) * e_wl[:, np.newaxis, :]
                            ).conj()
                            g_km = np.einsum(
                                "w,wdm,kwd->km", w_wl_a * k_vec, c_conj, d1_all
                            ).imag
                            if trim_shared_arms:
                                # One bias vector beats with every arm, and
                                # each joint mode moves every arm: add first.
                                g_arm = w_a * math.sqrt(beta_sqs[arm_idx]) * g_km
                                g_shared_km = (
                                    g_arm if g_shared_km is None else g_shared_km + g_arm
                                )
                            else:
                                a_bias_sq_tot += (
                                    (w_a * w_a) * 4.0 * beta_sqs[arm_idx]
                                    * np.sum(g_km * g_km, axis=1)
                                )
                        wk2 = w_wl_a * (k_vec * k_vec)
                        b_d1 = np.einsum("w,jwd,kwd->jk", wk2, d1_all.conj(), d1_all).real
                        u_h_d0 = np.einsum("dmw,wd->wm", u_d.conj(), d0)
                        m_w = -(u_h_d0.conj() * e_wl).real
                        m_band = wk2 @ m_w
                        b_d2 = (vecs_a * m_band[np.newaxis, :]) @ vecs_a.T
                        b_mat_tot += w_a * (b_d1 + b_d2)
                        d1_p = 1j * np.transpose(u_d, (1, 2, 0)) * e_wl.T[:, :, np.newaxis]
                        b_pq_a = (
                            np.einsum("w,mwd,kwd->mk", wk2, d1_p.conj(), d1_all).real
                            + m_band[:, np.newaxis] * vecs_a.T
                        )
                        b_pq_tot += w_a * b_pq_a

                    if g_shared_km is not None:
                        a_bias_sq_tot = 4.0 * np.sum(g_shared_km * g_shared_km, axis=1)
                    lin_v = (a_band_tot * a_band_tot + a_bias_sq_tot) * vars_j_arr
                    num_j += float(np.sum(lin_v))
                    den_j += float(np.sum(lin_v / bws_j_arr))
                    quad_v = 2.0 * (b_mat_tot * b_mat_tot) * np.outer(vars_j_arr, vars_j_arr)
                    num_j += float(np.sum(quad_v))
                    den_j += float(np.sum(quad_v / bw_pair_j))
                    if static_cov_chip is not None and fast_cov_chip is not None:
                        c_stat_q = np.einsum("mk,mn,nk->k", b_pq_tot, static_cov_chip, b_pq_tot)
                        c_fast_q = np.einsum("mk,mn,nk->k", b_pq_tot, fast_cov_chip, b_pq_tot)
                        c_stat_v = np.maximum(4.0 * c_stat_q * vars_j_arr, 0.0)
                        c_fast_v = np.maximum(4.0 * c_fast_q * vars_j_arr, 0.0)
                        c_num_j += float(np.sum(c_stat_v + c_fast_v))
                        c_den_j += float(
                            np.sum(c_stat_v / bws_j_arr) + np.sum(c_fast_v / bw_cross_j)
                        )
                    else:
                        if shared_cov_chip is not None:
                            c_quad = np.einsum("mk,mn,nk->k", b_pq_tot, shared_cov_chip, b_pq_tot)
                        else:
                            c_quad = np.sum(b_pq_tot * b_pq_tot, axis=0)
                        c_var = np.maximum(4.0 * c_quad * vars_j_arr, 0.0)
                        c_num_j += float(np.sum(c_var))
                        c_den_j += float(np.sum(c_var / bw_cross_j))

                f_leak_j = float(num_j / den_j) if (num_j > 0.0 and den_j > 0.0) else None
                f_cross_j = (
                    float(c_num_j / c_den_j) if (c_num_j > 0.0 and c_den_j > 0.0) else None
                )
                return f_leak_j, f_cross_j

    if (
        not isinstance(eigenmodes_per_arm, (list, tuple))
        or len(eigenmodes_per_arm) != n_arms
    ):
        return None, None
    num = 0.0
    den = 0.0
    cross_num = 0.0
    cross_den = 0.0
    for arm_idx in range(n_arms):
        entry = eigenmodes_per_arm[arm_idx]
        if not isinstance(entry, dict):
            return None, None
        variances = np.asarray(entry.get("variances_m2", ()), dtype=np.float64) * var_scale
        bandwidths = np.asarray(entry.get("bandwidths_hz", ()), dtype=np.float64)
        basis = np.asarray(entry.get("basis", ()), dtype=np.float64)
        if (
            variances.ndim != 1
            or bandwidths.shape != variances.shape
            or basis.ndim != 2
            or basis.shape[1] != variances.size
        ):
            return None, None

        active_vars: list[float] = []
        active_bws: list[float] = []
        active_vecs: list[NDArray[np.float64]] = []
        active_indices: list[int] = []
        for k_i in range(variances.size):
            var_k = float(variances[k_i])
            f_k = float(bandwidths[k_i])
            if var_k <= 0.0 or f_k <= 0.0 or not math.isfinite(var_k) or not math.isfinite(f_k):
                continue
            v_phys = basis[:, k_i]
            if mode_group_indices is not None:
                if int(np.max(mode_group_indices)) >= v_phys.size:
                    return None, None
                v_chip = v_phys[mode_group_indices]
            elif v_phys.size == n_modes:
                v_chip = v_phys
            else:
                return None, None
            active_vars.append(var_k)
            active_bws.append(f_k)
            active_vecs.append(np.asarray(v_chip, dtype=np.float64))
            active_indices.append(k_i)
        if not active_vecs:
            continue
        k_active = len(active_vecs)
        vars_arr = np.asarray(active_vars, dtype=np.float64)
        bws_arr = np.asarray(active_bws, dtype=np.float64)
        vecs_mat = np.stack(active_vecs, axis=0)  # (K, n_modes)
        ou_keys = ("sigma2_m2", "p0_m2", "a_s_inv", "a_cl_s_inv", "latency_s")
        if all(k in entry for k in ou_keys):
            idx_arr = np.asarray(active_indices, dtype=np.intp)
            s2_arm = np.asarray(entry["sigma2_m2"], dtype=np.float64)[idx_arr]
            p0_arm = np.asarray(entry["p0_m2"], dtype=np.float64)[idx_arr]
            a_arm = np.asarray(entry["a_s_inv"], dtype=np.float64)[idx_arr]
            a_cl_arm = np.asarray(entry["a_cl_s_inv"], dtype=np.float64)[idx_arr]
            lat_arm = np.asarray(entry["latency_s"], dtype=np.float64)[idx_arr]
            bw_pair_arm = delayed_ou_quadratic_bandwidth_matrix_hz(
                sigma2_m2=s2_arm,
                p0_m2=p0_arm,
                a_s_inv=a_arm,
                a_cl_s_inv=a_cl_arm,
                latency_s=lat_arm,
            )
            bw_cross_arr = (
                bws_arr
                if f_piston_val is None
                else delayed_ou_exponential_cross_bandwidth_hz(
                    sigma2_m2=s2_arm,
                    p0_m2=p0_arm,
                    a_s_inv=a_arm,
                    a_cl_s_inv=a_cl_arm,
                    latency_s=lat_arm,
                    f_exp_hz=f_piston_val,
                )
            )
        else:
            bw_pair_arm = bws_arr[:, np.newaxis] + bws_arr[np.newaxis, :]
            bw_cross_arr = bws_arr if f_piston_val is None else (f_piston_val + bws_arr)

        raw_field = np.asarray(stellar_fields_per_arm[arm_idx], dtype=np.complex128)
        if raw_field.ndim == 1:
            fields_az_wl = np.broadcast_to(raw_field[np.newaxis, np.newaxis, :], (1, n_wl, n_modes))
        elif raw_field.ndim == 2:
            fields_az_wl = np.broadcast_to(raw_field[:, np.newaxis, :], (raw_field.shape[0], n_wl, n_modes))
        else:
            fields_az_wl = raw_field
        n_az = int(fields_az_wl.shape[0])
        u_d = unitary_stacks[arm_idx, dark_indices, :, :]  # (n_dark, n_modes, n_wl)

        arm_w_wl = wavelength_weights
        arm_tot_w = float(unitary_arm_weights[arm_idx])
        if (
            arm_wl_weights is not None
            and arm_wl_weights.shape == (n_arms, n_wl)
        ):
            aw_row = np.asarray(arm_wl_weights[arm_idx], dtype=np.float64)
            aw_row_sum = float(np.sum(aw_row))
            arm_tot_w = aw_row_sum
            if aw_row_sum > 0.0:
                arm_w_wl = aw_row / aw_row_sum

        bias_a = max(float(bias_leakage_per_arm[arm_idx]), 0.0)
        beta_sq = 0.0
        if bias_a > 0.0 and mc_per_arm[arm_idx].bias_dark_response is not None:
            resp_a = np.asarray(mc_per_arm[arm_idx].bias_dark_response, dtype=np.complex128)
            d_moment = float(np.mean(np.einsum("w,awdm->a", arm_w_wl, np.abs(resp_a) ** 2)))
            if d_moment > 0.0:
                beta_sq = bias_a / d_moment

        arm_w_sq = arm_tot_w ** 2
        arm_num = 0.0
        arm_den = 0.0
        arm_cross_num = 0.0
        arm_cross_den = 0.0
        for az_idx in range(n_az):
            f_wl = fields_az_wl[az_idx]  # (n_wl, n_modes)
            norms = np.sqrt(np.sum(np.abs(f_wl) ** 2, axis=1, keepdims=True))
            e_wl = np.where(norms > 0.0, f_wl / np.where(norms > 0.0, norms, 1.0), 0.0)
            d0 = np.einsum("dmw,wm->wd", u_d, e_wl)  # (n_wl, n_dark)
            # Linear dark fields for all K modes: (K, n_wl, n_dark)
            d1_all = np.einsum(
                "dmw,km,wm->kwd", u_d, vecs_mat, 1j * e_wl
            )
            a_w_all = 2.0 * k_vec[np.newaxis, :] * np.sum(
                (d0[np.newaxis, :, :].conj() * d1_all).real, axis=2
            )  # (K, n_wl)
            a_band = a_w_all @ arm_w_wl  # (K,)
            a_bias_sq = np.zeros(k_active, dtype=np.float64)
            if beta_sq > 0.0:
                c_conj = (np.transpose(u_d, (2, 0, 1)) * e_wl[:, np.newaxis, :]).conj()
                g_km = np.einsum(
                    "w,wdm,kwd->km", arm_w_wl * k_vec, c_conj, d1_all
                ).imag
                a_bias_sq = 4.0 * beta_sq * np.sum(g_km * g_km, axis=1)

            lin_var = (a_band * a_band + a_bias_sq) * vars_arr
            arm_num += float(np.sum(lin_var))
            arm_den += float(np.sum(lin_var / bws_arr))

            # Full symmetric quadratic Hessian B_jk (K, K):
            #   L_quad = sum_{j,k} B_jk q_j q_k
            #   B_jk = sum_w w_w k_w^2 Re(d1_j^H d1_k + d0^H d2_jk)
            # where d2_jk = -U_d (v_j v_k e), so d0^H d2_jk = -sum_m (U_d^H d0)_m^* e_m v_jm v_km.
            wk2 = arm_w_wl * (k_vec * k_vec)
            b_d1 = np.einsum("w,jwd,kwd->jk", wk2, d1_all.conj(), d1_all).real
            u_h_d0 = np.einsum("dmw,wd->wm", u_d.conj(), d0)  # (n_wl, n_modes)
            m_w = -(u_h_d0.conj() * e_wl).real  # (n_wl, n_modes)
            m_band = wk2 @ m_w  # (n_modes,)
            b_d2 = (vecs_mat * m_band[np.newaxis, :]) @ vecs_mat.T
            b_mat = b_d1 + b_d2  # (K, K) symmetric
            quad_var = 2.0 * (b_mat * b_mat) * np.outer(vars_arr, vars_arr)
            arm_num += float(np.sum(quad_var))
            arm_den += float(np.sum(quad_var / bw_pair_arm))

            # Mixed piston-fiber cross Hessian B_pq (n_modes, K) for
            # L_cross = 2 p^T B_pq q: each independent fiber mode k enters
            # linearly in q_k with autocorrelation rho_p * rho_{q_k}, so its
            # effective bandwidth is f_piston_hz + f_k.
            d1_p = 1j * np.transpose(u_d, (1, 2, 0)) * e_wl.T[:, :, np.newaxis]
            b_pq = (
                np.einsum("w,mwd,kwd->mk", wk2, d1_p.conj(), d1_all).real
                + m_band[:, np.newaxis] * vecs_mat.T
            )
            if static_cov_chip is not None and fast_cov_chip is not None:
                c_stat_q = np.einsum("mk,mn,nk->k", b_pq, static_cov_chip, b_pq)
                c_fast_q = np.einsum("mk,mn,nk->k", b_pq, fast_cov_chip, b_pq)
                c_stat_v = np.maximum(4.0 * c_stat_q * vars_arr, 0.0)
                c_fast_v = np.maximum(4.0 * c_fast_q * vars_arr, 0.0)
                arm_cross_num += float(np.sum(c_stat_v + c_fast_v))
                arm_cross_den += float(
                    np.sum(c_stat_v / bws_arr) + np.sum(c_fast_v / bw_cross_arr)
                )
            else:
                if shared_cov_chip is not None:
                    cross_quad = np.einsum("mk,mn,nk->k", b_pq, shared_cov_chip, b_pq)
                else:
                    cross_quad = np.sum(b_pq * b_pq, axis=0)
                cross_var = np.maximum(4.0 * cross_quad * vars_arr, 0.0)
                arm_cross_num += float(np.sum(cross_var))
                arm_cross_den += float(np.sum(cross_var / bw_cross_arr))

        num += arm_w_sq * (arm_num / max(n_az, 1))
        den += arm_w_sq * (arm_den / max(n_az, 1))
        cross_num += arm_w_sq * (arm_cross_num / max(n_az, 1))
        cross_den += arm_w_sq * (arm_cross_den / max(n_az, 1))

    f_leak_out = float(num / den) if (num > 0.0 and den > 0.0) else None
    f_cross_out = float(cross_num / cross_den) if (cross_num > 0.0 and cross_den > 0.0) else None
    return f_leak_out, f_cross_out


def _solve_trim_fixed_point(
    *,
    stellar_rate_hz: float,
    base_floor_null: float,
    bg_trim_hz: float,
    n_trim_modes: int,
    trim_loop_bandwidth_hz: float,
    wavelength_center_m: float,
) -> Any:
    """Solve the self-consistent 1f lock-in setpoint trim fixed point."""

    background_null_equiv = (
        float(bg_trim_hz) * float(n_trim_modes) / float(stellar_rate_hz)
    )
    lockin_floor_null = float(base_floor_null) + background_null_equiv
    trim_budget = photon_limited_setpoint_trim(
        stellar_rate_hz=float(stellar_rate_hz),
        dark_floor_null=lockin_floor_null,
        trim_loop_bandwidth_hz=float(trim_loop_bandwidth_hz),
        n_trim_modes=int(n_trim_modes),
        wavelength_m=float(wavelength_center_m),
    )
    for _ in range(8):
        converged_floor = (
            float(base_floor_null)
            + background_null_equiv
            + float(trim_budget.total_leakage)
        )
        next_budget = photon_limited_setpoint_trim(
            stellar_rate_hz=float(stellar_rate_hz),
            dark_floor_null=converged_floor,
            trim_loop_bandwidth_hz=float(trim_loop_bandwidth_hz),
            n_trim_modes=int(n_trim_modes),
            wavelength_m=float(wavelength_center_m),
        )
        delta = abs(
            float(next_budget.total_leakage) - float(trim_budget.total_leakage)
        )
        trim_budget = next_budget
        if delta <= 1.0e-3 * max(float(next_budget.total_leakage), 1e-30):
            break
    return trim_budget


def _resolve_arm_wl_weights(
    state: SimulationState,
    wavelength_weights: NDArray[np.float64],
    unitary_arm_weights: NDArray[np.float64],
    n_arms: int,
) -> NDArray[np.float64]:
    """Per-(arm, wl) normalized photon weights summing to 1 over (arm, wl)."""

    n_wl = int(wavelength_weights.size)
    arm_wl_weights = (
        np.asarray(unitary_arm_weights, dtype=np.float64)[:, np.newaxis]
        * np.asarray(wavelength_weights, dtype=np.float64)[np.newaxis, :]
    )
    if n_arms > 1:
        arm_rates_wl: NDArray[np.float64] | None = None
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
                    arm_rates_wl = np.stack(
                        [
                            np.sum(np.maximum(arr[a::n_arms, :], 0.0), axis=0)
                            for a in range(n_arms)
                        ],
                        axis=0,
                    )
            break
        if arm_rates_wl is None and state.field.amplitudes is not None:
            f_arr = np.asarray(state.field.amplitudes, dtype=np.complex128)
            if f_arr.ndim == 3 and f_arr.shape[1] == n_wl and f_arr.shape[2] == n_arms:
                pol_p = np.sum(np.abs(f_arr) ** 2, axis=0).T  # (n_arms, n_wl)
                pol_sum = np.sum(pol_p, axis=0, keepdims=True)
                arm_frac_wl = np.where(
                    pol_sum > 0.0,
                    pol_p / np.where(pol_sum > 0.0, pol_sum, 1.0),
                    np.asarray(unitary_arm_weights, dtype=np.float64)[:, np.newaxis],
                )
                arm_rates_wl = arm_frac_wl * np.asarray(wavelength_weights, dtype=np.float64)[np.newaxis, :]
        if arm_rates_wl is not None:
            tot_aw = float(np.sum(arm_rates_wl))
            if tot_aw > 0.0:
                arm_wl_weights = arm_rates_wl / tot_aw
    tot_all = float(np.sum(arm_wl_weights))
    if tot_all > 0.0:
        arm_wl_weights = arm_wl_weights / tot_all
    return arm_wl_weights


def _mkid_response_and_rec_flat(
    state: SimulationState,
    wavelengths_m: NDArray[np.float64],
    *,
    n_arms: int,
    dark_indices: NDArray[np.intp],
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64], bool]:
    """Return ``(det_resp, rec_flat, is_mkid_binned)`` from the newest detector.

    - ``detector.mkid`` supplies the MKID energy-response matrix (when
      ``resolving_power_ref`` and ``lambda_ref_um`` are present) and per-port
      recorded fractions matched by physical chip index ``dark_indices``.
    - ``detector.snspd`` collapses all optical wavelengths into a single
      broadband measurement bin per port (``np.ones((1, n_wl))``) and supplies
      per-port SNSPD saturation fractions matched by ``dark_indices``.
    """

    from nullsim.physics.mkid import energy_response_matrix

    n_dark = int(dark_indices.size)
    n_wl = int(wavelengths_m.size)
    wl_um = wavelengths_m * 1.0e6
    det_resp: NDArray[np.float64] | None = None
    is_mkid_binned = False
    rec_frac_arms = np.ones((n_arms, n_dark), dtype=np.float64)
    for name, payload in reversed(tuple(state.results.components.items())):
        if not name.startswith("detector.") or not isinstance(payload, Mapping):
            continue
        if name.startswith("detector.mkid"):
            r_ref = payload.get("resolving_power_ref")
            lam_ref = payload.get("lambda_ref_um")
            if r_ref is not None and lam_ref is not None and float(r_ref) > 0.0:
                det_resp = energy_response_matrix(
                    wl_um, wl_um, float(r_ref), float(lam_ref),
                )
                is_mkid_binned = True
        elif name.startswith("detector.snspd"):
            # SNSPDs are undispersed broadband photon counters: all optical
            # wavelength bins collapse to a single count stream per port.
            det_resp = np.ones((1, n_wl), dtype=np.float64)
            is_mkid_binned = False
        labels = payload.get("port_labels")
        capped = payload.get("port_rates")
        uncapped = payload.get("uncapped_port_rates")
        if (
            labels is not None
            and capped is not None
            and uncapped is not None
            and n_dark > 0
        ):
            cap_arr = np.asarray(capped, dtype=np.float64).reshape(-1)
            unc_arr = np.asarray(uncapped, dtype=np.float64).reshape(-1)
            n_det_pol = max(int(payload.get("n_pol_arms") or 1), 1)
            if cap_arr.size == unc_arr.size and cap_arr.size % n_det_pol == 0:
                n_ports_det = cap_arr.size // n_det_pol
                cap_2d = cap_arr.reshape(n_ports_det, n_det_pol)
                unc_2d = unc_arr.reshape(n_ports_det, n_det_pol)
                has_bright = any(str(lbl).startswith("bright") for lbl in labels)
                sel_indices: NDArray[np.intp] | None = None
                if has_bright:
                    if (
                        int(np.min(dark_indices)) >= 0
                        and int(np.max(dark_indices)) < n_ports_det
                    ):
                        sel_indices = dark_indices
                else:
                    n_bright_raw = payload.get("n_bright_ports")
                    offset = int(n_bright_raw) if n_bright_raw is not None else 0
                    shifted = dark_indices - offset
                    if (
                        int(np.min(shifted)) >= 0
                        and int(np.max(shifted)) < n_ports_det
                    ):
                        sel_indices = shifted
                if sel_indices is not None:
                    sel_cap = cap_2d[sel_indices, :]
                    sel_unc = unc_2d[sel_indices, :]
                    ratios = np.where(
                        sel_unc > 0.0,
                        np.clip(sel_cap / np.maximum(sel_unc, 1.0e-30), 0.0, 1.0),
                        1.0,
                    )
                    by_arm_port = ratios.T
                    if n_det_pol == n_arms:
                        rec_frac_arms = by_arm_port
                    elif n_det_pol == 1:
                        rec_frac_arms = np.broadcast_to(
                            by_arm_port, (n_arms, n_dark)
                        ).copy()
        break
    return det_resp, rec_frac_arms.reshape(n_arms * n_dark, 1), is_mkid_binned


def _assemble_stellar_leakage_per_sep(
    *,
    mc_pw_apw: NDArray[np.float64],
    disk_excess_apw: NDArray[np.float64],
    bias_leakage_per_arm: Sequence[float],
    bias_resp_apw: NDArray[np.float64] | None,
    arm_wl_weights: NDArray[np.float64],
    separations_mas: Sequence[float],
    effective_null_override: float | None = None,
    min_effective_null_floor: float | None = None,
    residual_starlight_applied: bool = False,
    residual_starlight_combine_mode: str = "max",
    residual_starlight_separations_mas: NDArray[np.float64] | None = None,
    residual_starlight_profile: NDArray[np.float64] | None = None,
    residual_starlight_surface: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """Build base and per-separation optical stellar leakage templates from
    unweighted optical components for a given ``arm_wl_weights`` matrix."""

    n_arms, n_dark, n_wl = mc_pw_apw.shape
    arm_totals = np.sum(arm_wl_weights, axis=1)
    b_opt_arms = (mc_pw_apw + disk_excess_apw) * arm_wl_weights[:, np.newaxis, :]
    for arm_idx in range(n_arms):
        arm_w = float(arm_totals[arm_idx])
        b_leak_arm = max(float(bias_leakage_per_arm[arm_idx]), 0.0)
        if b_leak_arm > 0.0:
            if bias_resp_apw is not None:
                w_bias = (
                    bias_resp_apw[arm_idx] * arm_wl_weights[arm_idx, :][np.newaxis, :]
                )
                w_sum = float(np.sum(w_bias))
                if w_sum > 0.0:
                    b_opt_arms[arm_idx] += arm_w * b_leak_arm * (w_bias / w_sum)
                elif arm_w > 0.0:
                    b_opt_arms[arm_idx] += (
                        (b_leak_arm / max(n_dark, 1))
                        * arm_wl_weights[arm_idx, :][np.newaxis, :]
                    )
            elif arm_w > 0.0:
                b_opt_arms[arm_idx] += (
                    (b_leak_arm / max(n_dark, 1))
                    * arm_wl_weights[arm_idx, :][np.newaxis, :]
                )

    b_stellar_opt_arms = np.maximum(b_opt_arms, 0.0)
    if effective_null_override is not None:
        bias_tot = float(
            sum(
                float(w) * max(float(b_a), 0.0)
                for w, b_a in zip(arm_totals, bias_leakage_per_arm, strict=True)
            )
        )
        target_stellar = max(float(effective_null_override) + bias_tot, 0.0)
        cur_stellar = float(np.sum(b_stellar_opt_arms))
        if cur_stellar > 0.0:
            b_stellar_opt_arms = b_stellar_opt_arms * (target_stellar / cur_stellar)
        elif target_stellar > 0.0:
            for arm_idx in range(n_arms):
                b_stellar_opt_arms[arm_idx] = (
                    (target_stellar / max(n_dark, 1))
                    * arm_wl_weights[arm_idx, :][np.newaxis, :]
                )

    base_stellar_sum = float(np.sum(b_stellar_opt_arms))
    wl_sum_arms = np.sum(arm_wl_weights, axis=0)
    uniform_stellar_shape = np.broadcast_to(
        (arm_wl_weights / max(n_dark, 1))[:, np.newaxis, :],
        (n_arms, n_dark, n_wl),
    ).copy()
    arm_port_wl_frac = np.where(
        wl_sum_arms[np.newaxis, np.newaxis, :] > 0.0,
        uniform_stellar_shape
        / np.where(
            wl_sum_arms[np.newaxis, np.newaxis, :] > 0.0,
            wl_sum_arms[np.newaxis, np.newaxis, :],
            1.0,
        ),
        1.0 / max(n_arms * n_dark, 1),
    )

    sep_order = (
        np.argsort(residual_starlight_separations_mas)
        if residual_starlight_separations_mas is not None
        and residual_starlight_separations_mas.size > 0
        else None
    )
    seps_sorted = (
        residual_starlight_separations_mas[sep_order]
        if sep_order is not None and residual_starlight_separations_mas is not None
        else None
    )
    surf_sorted = (
        residual_starlight_surface[sep_order]
        if sep_order is not None
        and residual_starlight_surface is not None
        and residual_starlight_surface.shape
        == (residual_starlight_separations_mas.size, n_wl)
        else None
    )
    prof_sorted = (
        residual_starlight_profile[sep_order]
        if sep_order is not None and residual_starlight_profile is not None
        else None
    )

    per_sep_list: list[NDArray[np.float64]] = []
    for sep_mas in separations_mas:
        sep_stellar_cur = b_stellar_opt_arms
        if (
            residual_starlight_applied
            and seps_sorted is not None
            and (surf_sorted is not None or prof_sorted is not None)
        ):
            if surf_sorted is not None:
                res_wl = np.array(
                    [
                        max(
                            float(
                                np.interp(
                                    float(sep_mas),
                                    seps_sorted,
                                    surf_sorted[:, w],
                                )
                            ),
                            0.0,
                        )
                        for w in range(n_wl)
                    ],
                    dtype=np.float64,
                )
                res_weighted = res_wl * wl_sum_arms
                res_band = float(np.sum(res_weighted))
                if residual_starlight_combine_mode == "replace":
                    sep_stellar_cur = (
                        arm_port_wl_frac * res_weighted[np.newaxis, np.newaxis, :]
                    )
                elif residual_starlight_combine_mode == "add":
                    if res_band > 0.0:
                        sep_stellar_cur = b_stellar_opt_arms + (
                            arm_port_wl_frac * res_weighted[np.newaxis, np.newaxis, :]
                        )
                elif res_band > base_stellar_sum and res_band > 0.0:
                    excess = res_band - base_stellar_sum
                    res_wl_norm = res_weighted / res_band
                    sep_stellar_cur = b_stellar_opt_arms + (
                        excess
                        * arm_port_wl_frac
                        * res_wl_norm[np.newaxis, np.newaxis, :]
                    )
            elif prof_sorted is not None:
                res_val = max(
                    float(
                        np.interp(
                            float(sep_mas),
                            seps_sorted,
                            prof_sorted,
                        )
                    ),
                    0.0,
                )
                if residual_starlight_combine_mode == "replace":
                    sep_stellar_cur = res_val * uniform_stellar_shape
                elif residual_starlight_combine_mode == "add":
                    if res_val > 0.0:
                        sep_stellar_cur = b_stellar_opt_arms + res_val * uniform_stellar_shape
                elif res_val > base_stellar_sum:
                    sep_stellar_cur = (
                        b_stellar_opt_arms
                        + (res_val - base_stellar_sum) * uniform_stellar_shape
                    )
        if min_effective_null_floor is not None and float(min_effective_null_floor) > 0.0:
            floor_target = float(min_effective_null_floor)
            cur_sum = float(np.sum(sep_stellar_cur))
            if cur_sum < floor_target:
                if cur_sum > 0.0:
                    sep_stellar_cur = sep_stellar_cur * (floor_target / cur_sum)
                else:
                    sep_stellar_cur = floor_target * uniform_stellar_shape
        per_sep_list.append(sep_stellar_cur)
    return b_stellar_opt_arms, per_sep_list


def _matched_filter_diagnostics(
    *,
    state: SimulationState,
    unitary_stacks: NDArray[np.complex128],
    unitary_arm_weights: NDArray[np.float64],
    planet_scales_per_arm: Sequence[NDArray[np.complex128] | None],
    piston_covariances_per_arm: Sequence[NDArray[np.float64] | None],
    fiber_phase_noise_rms_rad: float = 0.0,
    mode_group_indices: NDArray[np.intp] | None = None,
    pointing_jitter_rms_mas: float = 0.0,
    dark_rate_hz_override: float | None = None,
    positions_m: NDArray[np.float64],
    dark_indices: NDArray[np.intp],
    coupling_per_sub: NDArray[np.float64],
    sub_areas_m2: NDArray[np.float64],
    sub_diameters_m: NDArray[np.float64] | None,
    subaperture_shape: Literal["circle", "sector"],
    sector_bisector_angles_rad: NDArray[np.float64] | None,
    sector_design_wavelength_m: float | None = None,
    wavelengths_m: NDArray[np.float64],
    wavelength_weights: NDArray[np.float64],
    mc_per_arm: Sequence[RealizedNullResult],
    stellar_diameter_rad: float,
    disk_floor: float,
    bias_leakage_per_arm: Sequence[float],
    total_stellar_rate_hz: float | None,
    n_pa_samples: int,
    separations_mas: tuple[float, ...],
    effective_null_override: float | None = None,
    residual_starlight_applied: bool = False,
    residual_starlight_combine_mode: str = "max",
    residual_starlight_separations_mas: NDArray[np.float64] | None = None,
    residual_starlight_profile: NDArray[np.float64] | None = None,
    residual_starlight_surface: NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Per-(arm, dark_port) x MKID-response matched-filter and Rank1DC diagnostics."""

    from nullsim.physics.matched_filter import matched_filter_snr_gain
    from nullsim.physics.planet_throughput import _default_sector_bisectors
    from nullsim.physics.pupil_geometry import keck_sector_angular_coupling_amplitude
    from nullsim.physics.ruilier_cassaing import angular_coupling_amplitude

    if any(r.mean_dark_power_by_port_wl is None for r in mc_per_arm):
        return {}
    n_arms = len(mc_per_arm)
    first_pw = np.asarray(mc_per_arm[0].mean_dark_power_by_port_wl, dtype=np.float64)
    if first_pw.size == 0:
        return {}
    n_dark, n_wl = first_pw.shape
    n_modes = int(unitary_stacks.shape[2])
    mkid_resp, rec_flat, is_mkid_binned = _mkid_response_and_rec_flat(
        state, wavelengths_m, n_arms=n_arms, dark_indices=dark_indices,
    )
    n_meas = int(mkid_resp.shape[0]) if mkid_resp is not None else n_wl

    base_amplitudes = np.sqrt(coupling_per_sub * sub_areas_m2)
    base_power = base_amplitudes * base_amplitudes
    sector_bisectors = (
        _default_sector_bisectors(positions_m.shape[0], sector_bisector_angles_rad)
        if (sub_diameters_m is not None and subaperture_shape == "sector")
        else None
    )
    baseline_max_m = float(np.max(np.linalg.norm(
        positions_m[:, np.newaxis, :] - positions_m[np.newaxis, :, :], axis=-1,
    )))
    wl_min_m = float(np.min(wavelengths_m))

    fiber_phase_struct: NDArray[np.float64] | None = None
    if float(fiber_phase_noise_rms_rad) > 0.0:
        sigma_f2 = float(fiber_phase_noise_rms_rad) ** 2
        if mode_group_indices is not None:
            same_group = mode_group_indices[:, np.newaxis] == mode_group_indices[np.newaxis, :]
            fiber_phase_struct = np.where(same_group, 0.0, 2.0 * sigma_f2)
        else:
            fiber_phase_struct = 2.0 * sigma_f2 * (1.0 - np.eye(n_modes, dtype=np.float64))

    # Precompute per-arm transport states and piston structure matrices.
    transport_per_arm: list[NDArray[np.complex128]] = []
    star_power_per_arm: list[NDArray[np.float64]] = []
    structure_per_arm: list[NDArray[np.float64] | None] = []
    for arm_idx in range(n_arms):
        scales = planet_scales_per_arm[arm_idx]
        t_arm = (
            np.ones((1, n_wl, n_modes), dtype=np.complex128)
            if scales is None
            else np.asarray(scales, dtype=np.complex128)
        )
        transport_per_arm.append(t_arm)
        sp_arm = np.sum(
            base_power[np.newaxis, np.newaxis, :] * (np.abs(t_arm) ** 2),
            axis=2,
        )  # (n_states, n_wl)
        star_power_per_arm.append(np.maximum(sp_arm, 1.0e-30))
        cov_arm = piston_covariances_per_arm[arm_idx]
        if cov_arm is None:
            structure_per_arm.append(None)
        else:
            cov_arr = np.asarray(cov_arm, dtype=np.float64)
            var_diag = np.diag(cov_arr)
            structure_per_arm.append(
                var_diag[:, np.newaxis] + var_diag[np.newaxis, :] - 2.0 * cov_arr
            )

    # Exact 2-D isotropic Gaussian pointing-jitter OPD structure matrix and
    # Gauss-Hermite nodes for joint angular-coupling + baseline-phase averaging:
    # - When sub_diameters_m is None, analytic jitter_struct_m2 is exact for all
    #   baselines with zero aliasing.
    # - When sub_diameters_m is provided, direct 3x3 / 5x5 GH integrates both
    #   angular coupling a_m(theta + delta) and baseline phase on short baselines
    #   (k B sigma <= 1.5, including single apertures, HWO, and intra-Keck pairs),
    #   while long baselines (k B sigma > 1.5, e.g. 85 m Keck) factor the
    #   GH-averaged envelope against the exact analytic Gaussian fringe damping.
    jitter_mas_val = max(float(pointing_jitter_rms_mas), 0.0)
    jitter_rad = jitter_mas_val * _RAD_PER_MAS
    jitter_struct_m2: NDArray[np.float64] | None = None
    baseline_mat_m: NDArray[np.float64] | None = None
    gh_cache: dict[int, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = {}
    if jitter_mas_val > 0.0:
        dx_pos = positions_m[:, 0:1] - positions_m[:, 0:1].T
        dy_pos = positions_m[:, 1:2] - positions_m[:, 1:2].T
        baseline_mat_m = np.hypot(dx_pos, dy_pos)
        jitter_struct_m2 = (jitter_rad * jitter_rad) * (dx_pos * dx_pos + dy_pos * dy_pos)
        for n_gh in (3, 5):
            gx, gw = np.polynomial.hermite.hermgauss(n_gh)
            dx_q = math.sqrt(2.0) * jitter_rad * np.repeat(gx, n_gh)
            dy_q = math.sqrt(2.0) * jitter_rad * np.tile(gx, n_gh)
            w_q = np.outer(gw, gw).ravel() / math.pi
            gh_cache[n_gh] = (dx_q, dy_q, w_q)

    unique_bis_mf: NDArray[np.float64] | None = None
    inv_bis_mf: NDArray[np.intp] | None = None
    if sector_bisectors is not None:
        unique_bis_mf, inv_bis_mf = np.unique(sector_bisectors, return_inverse=True)
    acceptance = mode_acceptance_from_state(state)

    def _eval_ang_amp(
        seps_1d: NDArray[np.float64],
        pas_1d: NDArray[np.float64],
        wl: float,
    ) -> NDArray[np.complex128] | NDArray[np.float64]:
        if sub_diameters_m is not None and subaperture_shape == "sector":
            assert unique_bis_mf is not None and inv_bis_mf is not None
            sec_u = np.asarray(
                keck_sector_angular_coupling_amplitude(
                    seps_1d[:, np.newaxis],
                    wl,
                    position_angle_rad=pas_1d[:, np.newaxis],
                    bisector_angle_rad=unique_bis_mf[np.newaxis, :],
                    return_complex=True,
                    design_wavelength_m=sector_design_wavelength_m,
                ),
                dtype=np.complex128,
            )
            return sec_u[:, inv_bis_mf]
        assert sub_diameters_m is not None
        if acceptance is not None:
            return acceptance.relative_amplitude(0.0, seps_1d, sub_diameters_m, wl).real
        return np.asarray(
            angular_coupling_amplitude(
                seps_1d[:, np.newaxis],
                sub_diameters_m[np.newaxis, :],
                wl,
            ),
            dtype=np.float64,
        )

    def _per_port_planet_power_arm_sky(
        arm_idx: int,
        alpha_rad: NDArray[np.float64],
        beta_rad: NDArray[np.float64],
        sample_weights: NDArray[np.float64],
        *,
        include_jitter: bool = True,
    ) -> NDArray[np.float64]:
        """Exact weighted per-(dark_port, wl) throughput over sky points ``(alpha, beta)``."""

        u_arm = unitary_stacks[arm_idx]
        t_arm = transport_per_arm[arm_idx]
        sp_arm = star_power_per_arm[arm_idx]
        struct_arm = structure_per_arm[arm_idx]
        use_jitter_gh = (
            include_jitter and jitter_mas_val > 0.0 and sub_diameters_m is not None
        )
        eff_struct_no_gh: NDArray[np.float64] | None = struct_arm
        if include_jitter and not use_jitter_gh and jitter_struct_m2 is not None:
            eff_struct_no_gh = (
                jitter_struct_m2
                if eff_struct_no_gh is None
                else (eff_struct_no_gh + jitter_struct_m2)
            )
        has_pf_cov = struct_arm is not None or fiber_phase_struct is not None
        has_cov_no_gh = eff_struct_no_gh is not None or fiber_phase_struct is not None
        seps_pts = np.hypot(alpha_rad, beta_rad)
        pas_pts = np.arctan2(alpha_rad, beta_rad)
        opd = (
            np.outer(alpha_rad, positions_m[:, 0])
            + np.outer(beta_rad, positions_m[:, 1])
        )
        w_pts = np.asarray(sample_weights, dtype=np.float64)
        out_pw = np.zeros((n_dark, n_wl), dtype=np.float64)
        for k in range(n_wl):
            wl = float(wavelengths_m[k])
            k_wave = 2.0 * math.pi / wl
            u_dk = u_arm[dark_indices, :, k]
            if use_jitter_gh:
                assert baseline_mat_m is not None and jitter_struct_m2 is not None
                kbs_max = k_wave * baseline_max_m * jitter_rad
                n_gh = 3 if kbs_max <= 0.35 else 5
                dx_q, dy_q, w_q = gh_cache[n_gh]
                a_grid = (alpha_rad[:, np.newaxis] + dx_q[np.newaxis, :]).ravel()
                b_grid = (beta_rad[:, np.newaxis] + dy_q[np.newaxis, :]).ravel()
                w_grid = (w_pts[:, np.newaxis] * w_q[np.newaxis, :]).ravel()
                ang_grid = _eval_ang_amp(
                    np.hypot(a_grid, b_grid), np.arctan2(a_grid, b_grid), wl,
                )
                env_grid = base_amplitudes[np.newaxis, :] * ang_grid  # (P*Q, M)
                if kbs_max <= 1.5:
                    opd_grid = (
                        np.outer(a_grid, positions_m[:, 0])
                        + np.outer(b_grid, positions_m[:, 1])
                    )
                    pa_fields = env_grid * np.exp(1j * k_wave * opd_grid)
                    planet_fields = (
                        pa_fields[np.newaxis, :, :] * t_arm[:, k, :][:, np.newaxis, :]
                    )
                    if not has_pf_cov:
                        outputs = np.einsum("dm,spm->spd", u_dk, planet_fields)
                        dark_sd = np.einsum("p,spd->sd", w_grid, np.abs(outputs) ** 2)
                    else:
                        phase_struct = (
                            k_wave * k_wave * struct_arm
                            if struct_arm is not None
                            else np.zeros((n_modes, n_modes), dtype=np.float64)
                        )
                        if fiber_phase_struct is not None:
                            phase_struct = phase_struct + fiber_phase_struct
                        g_pf = np.exp(-0.5 * phase_struct)
                        rho_s = np.einsum(
                            "p,spm,spn->smn", w_grid, planet_fields.conj(), planet_fields,
                        )
                        dark_sd = np.einsum(
                            "dm,smn,dn->sd", u_dk.conj(), rho_s * g_pf[np.newaxis, :, :], u_dk,
                        ).real
                else:
                    short_mask = (k_wave * baseline_mat_m * jitter_rad) <= 1.5
                    opd_grid = (
                        np.outer(a_grid, positions_m[:, 0])
                        + np.outer(b_grid, positions_m[:, 1])
                    )
                    full_fields = (
                        (env_grid * np.exp(1j * k_wave * opd_grid))[np.newaxis, :, :]
                        * t_arm[:, k, :][:, np.newaxis, :]
                    )
                    rho_direct = np.einsum(
                        "p,spm,spn->smn", w_grid, full_fields.conj(), full_fields,
                    )
                    nom_phase = np.repeat(
                        np.exp(1j * k_wave * opd), dx_q.size, axis=0,
                    )
                    nom_fields = (
                        (env_grid * nom_phase)[np.newaxis, :, :]
                        * t_arm[:, k, :][:, np.newaxis, :]
                    )
                    g_jitter = np.exp(-0.5 * k_wave * k_wave * jitter_struct_m2)
                    rho_long = (
                        np.einsum("p,spm,spn->smn", w_grid, nom_fields.conj(), nom_fields)
                        * g_jitter[np.newaxis, :, :]
                    )
                    rho_s = np.where(short_mask[np.newaxis, :, :], rho_direct, rho_long)
                    if has_pf_cov:
                        phase_struct = (
                            k_wave * k_wave * struct_arm
                            if struct_arm is not None
                            else np.zeros((n_modes, n_modes), dtype=np.float64)
                        )
                        if fiber_phase_struct is not None:
                            phase_struct = phase_struct + fiber_phase_struct
                        rho_s = rho_s * np.exp(-0.5 * phase_struct)[np.newaxis, :, :]
                    dark_sd = np.einsum("dm,smn,dn->sd", u_dk.conj(), rho_s, u_dk).real
            else:
                planet_phase = np.exp(1j * k_wave * opd)
                if sub_diameters_m is not None:
                    pa_fields = (
                        base_amplitudes[np.newaxis, :]
                        * _eval_ang_amp(seps_pts, pas_pts, wl)
                        * planet_phase
                    )
                else:
                    pa_fields = base_amplitudes[np.newaxis, :] * planet_phase
                planet_fields = (
                    pa_fields[np.newaxis, :, :] * t_arm[:, k, :][:, np.newaxis, :]
                )  # (n_states, n_pts, M)
                if not has_cov_no_gh:
                    outputs = np.einsum("dm,spm->spd", u_dk, planet_fields)
                    dark_sd = np.einsum("p,spd->sd", w_pts, np.abs(outputs) ** 2)
                else:
                    phase_struct = (
                        k_wave * k_wave * eff_struct_no_gh
                        if eff_struct_no_gh is not None
                        else np.zeros((n_modes, n_modes), dtype=np.float64)
                    )
                    if fiber_phase_struct is not None:
                        phase_struct = phase_struct + fiber_phase_struct
                    g_mat = np.exp(-0.5 * phase_struct)
                    rho_s = np.einsum(
                        "p,spm,spn->smn", w_pts, planet_fields.conj(), planet_fields,
                    )
                    rho_s_g = rho_s * g_mat[np.newaxis, :, :]
                    dark_sd = np.einsum("dm,smn,dn->sd", u_dk.conj(), rho_s_g, u_dk).real
            per_state = dark_sd / sp_arm[:, k][:, np.newaxis]
            out_pw[:, k] = np.maximum(np.mean(per_state, axis=0), 0.0)
        return out_pw

    def _per_port_planet_power_arm(
        arm_idx: int,
        sep_rad: float,
        pa_grid: NDArray[np.float64],
        *,
        include_jitter: bool = True,
    ) -> NDArray[np.float64]:
        """Exact per-(dark_port, wl) fractional throughput for one arm."""

        alpha = float(sep_rad) * np.sin(pa_grid)
        beta = float(sep_rad) * np.cos(pa_grid)
        w = np.full(pa_grid.size, 1.0 / max(int(pa_grid.size), 1), dtype=np.float64)
        return _per_port_planet_power_arm_sky(
            arm_idx, alpha, beta, w, include_jitter=include_jitter,
        )

    def _per_port_pa_avg_jittered_arm(
        arm_idx: int,
        sep_mas: float,
    ) -> NDArray[np.float64]:
        """PA-averaged per-(dark_port, wl) profile with exact 2-D jitter damping."""

        sep_rad = float(sep_mas) * _RAD_PER_MAS
        n_pa_sep = max(
            int(n_pa_samples),
            min(
                int(math.ceil(4.0 * math.pi * baseline_max_m * abs(sep_rad) / wl_min_m)),
                4096,
            ),
        )
        pas = np.linspace(0.0, 2.0 * math.pi, n_pa_sep, endpoint=False)
        return _per_port_planet_power_arm(arm_idx, sep_rad, pas, include_jitter=True)

    arm_wl_weights = _resolve_arm_wl_weights(
        state, wavelength_weights, unitary_arm_weights, n_arms,
    )

    # Assemble unweighted optical stellar components (MC, bias response, disk
    # excess) so downstream recomputation can rebuild stellar templates exactly
    # under new detector photon weights or performance-stage floors.
    mc_pw_apw = np.stack(
        [
            np.asarray(mc_per_arm[a].mean_dark_power_by_port_wl, dtype=np.float64)
            for a in range(n_arms)
        ],
        axis=0,
    )
    has_bias_resp = all(mc_per_arm[a].bias_dark_response is not None for a in range(n_arms))
    bias_resp_apw: NDArray[np.float64] | None = (
        np.stack(
            [
                np.mean(
                    np.sum(
                        np.abs(
                            np.asarray(mc_per_arm[a].bias_dark_response, dtype=np.complex128)
                        ) ** 2,
                        axis=3,
                    ),
                    axis=0,
                ).T
                for a in range(n_arms)
            ],
            axis=0,
        )
        if has_bias_resp
        else None
    )
    disk_excess_apw = np.zeros((n_arms, n_dark, n_wl), dtype=np.float64)
    if disk_floor != 0.0 or stellar_diameter_rad > 0.0 or jitter_mas_val > 0.0:
        if stellar_diameter_rad > 0.0 or jitter_mas_val > 0.0:
            if stellar_diameter_rad > 0.0:
                diff_pos = positions_m[:, np.newaxis, :] - positions_m[np.newaxis, :, :]
                max_baseline_m = float(
                    np.max(np.hypot(diff_pos[:, :, 0], diff_pos[:, :, 1]))
                )
                min_wl_m = float(np.min(wavelengths_m))
                x_max = (
                    math.pi * max_baseline_m * float(stellar_diameter_rad) / min_wl_m
                    if min_wl_m > 0.0
                    else 0.0
                )
                n_r_disk = max(16, int(math.ceil(1.5 * x_max / math.pi)) + 4)
                n_pa_disk = max(
                    int(n_pa_samples), 16, 2 * int(math.ceil(2.5 * x_max)) + 12
                )
                r_nodes, r_weights = disk_radial_quadrature(
                    stellar_diameter_rad, n_r_disk
                )
                pa_disk = np.linspace(0.0, 2.0 * math.pi, n_pa_disk, endpoint=False)
            else:
                r_nodes = np.zeros(1, dtype=np.float64)
                r_weights = np.ones(1, dtype=np.float64)
                pa_disk = np.zeros(1, dtype=np.float64)
            for arm_idx in range(n_arms):
                t0 = _per_port_planet_power_arm(
                    arm_idx, 0.0, np.zeros(1, dtype=np.float64), include_jitter=False,
                )
                t_disk = np.zeros_like(t0)
                for r_val, r_w in zip(r_nodes, r_weights, strict=True):
                    t_disk += float(r_w) * _per_port_planet_power_arm(
                        arm_idx, float(r_val), pa_disk, include_jitter=True,
                    )
                disk_excess_apw[arm_idx] = t_disk - t0
        else:
            disk_excess_apw.fill(float(disk_floor) / max(n_dark, 1))

    seps_out = [float(s) for s in separations_mas]
    b_stellar_opt_arms, sep_stellar_list = _assemble_stellar_leakage_per_sep(
        mc_pw_apw=mc_pw_apw,
        disk_excess_apw=disk_excess_apw,
        bias_leakage_per_arm=bias_leakage_per_arm,
        bias_resp_apw=bias_resp_apw,
        arm_wl_weights=arm_wl_weights,
        separations_mas=seps_out,
        effective_null_override=effective_null_override,
        residual_starlight_applied=residual_starlight_applied,
        residual_starlight_combine_mode=residual_starlight_combine_mode,
        residual_starlight_separations_mas=residual_starlight_separations_mas,
        residual_starlight_profile=residual_starlight_profile,
        residual_starlight_surface=residual_starlight_surface,
    )

    # Precompute per-(arm, dark_port, wl) routed optical sky and detector dark.
    bg_component_name: str | None = None
    det_component_name: str | None = None
    for name, payload in reversed(tuple(state.results.components.items())):
        if bg_component_name is None and name.startswith("background.") and isinstance(payload, dict):
            bg_component_name = name
        if det_component_name is None and name.startswith("detector.") and isinstance(payload, Mapping):
            det_component_name = name
        if bg_component_name is not None and det_component_name is not None:
            break
    has_stellar_norm = (
        total_stellar_rate_hz is not None and float(total_stellar_rate_hz) > 0.0
    )
    b_sky_opt_arms = np.zeros((n_arms, n_dark, n_wl), dtype=np.float64)
    b_dark_flat = 0.0
    if has_stellar_norm:
        assert total_stellar_rate_hz is not None
        if bg_component_name is None:
            warnings.warn(
                "sensitivity.detection_curve: compute_matched_filter_metrics=True "
                "ran with no upstream background.* stage; sky/zodiacal background "
                "is omitted from sensitivity matched-filter gains. Place "
                "background.* before sensitivity.detection_curve or use "
                "performance.standard's recomputed matched_filter_* metrics.",
                UserWarning,
                stacklevel=3,
            )
            bg_source_label = "none (no upstream background stage)"
        else:
            bg_source_label = bg_component_name
        sky_apw_hz = _staged_sky_rate_hz_per_dark_port_wl(
            state, dark_indices, wavelengths_m, n_arms=n_arms,
        )
        if np.any(sky_apw_hz > 0.0):
            b_sky_opt_arms = sky_apw_hz / float(total_stellar_rate_hz)
        dark_per_port_hz = (
            float(dark_rate_hz_override)
            if dark_rate_hz_override is not None
            else _staged_detector_dark_rate_hz_per_port(state)
        )
        if dark_per_port_hz > 0.0:
            b_dark_flat = (dark_per_port_hz / float(n_meas)) / float(total_stellar_rate_hz)
    else:
        warnings.warn(
            "sensitivity.detection_curve: compute_matched_filter_metrics=True "
            "ran without a positive upstream detector stellar rate; sky and "
            "detector dark backgrounds were skipped in sensitivity matched-filter "
            "gains and will be recomputed by performance.standard.",
            UserWarning,
            stacklevel=3,
        )
        bg_source_label = "none (no upstream detector stellar rate)"

    def _bg_and_nuisance_for_stellar(
        stellar_arms: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        st_2d = stellar_arms.reshape(n_arms * n_dark, n_wl)
        st_meas = (
            st_2d @ mkid_resp.T if mkid_resp is not None else st_2d.copy()
        ) * rec_flat
        tot_2d = (stellar_arms + b_sky_opt_arms).reshape(n_arms * n_dark, n_wl)
        tot_meas = (
            (tot_2d @ mkid_resp.T if mkid_resp is not None else tot_2d.copy()) * rec_flat
        ) + b_dark_flat
        return tot_meas, st_meas.reshape(-1, 1)

    mf_known: list[float] = []
    r1_known: list[float] = []
    mf_avg: list[float] = []
    r1_avg: list[float] = []
    recompute_s_pa0_opt: list[NDArray[np.float64]] = []
    recompute_s_avg_opt: list[NDArray[np.float64]] = []

    for sep_mas, sep_stellar_cur in zip(seps_out, sep_stellar_list, strict=True):
        sep_rad = sep_mas * _RAD_PER_MAS
        b_meas_2d, stellar_nuisance = _bg_and_nuisance_for_stellar(sep_stellar_cur)

        s_raw_pa0 = np.zeros((n_arms, n_dark, n_wl), dtype=np.float64)
        s_raw_avg = np.zeros((n_arms, n_dark, n_wl), dtype=np.float64)
        for arm_idx in range(n_arms):
            s_raw_pa0[arm_idx] = _per_port_planet_power_arm(
                arm_idx, sep_rad, np.zeros(1, dtype=np.float64), include_jitter=True,
            )
            s_raw_avg[arm_idx] = _per_port_pa_avg_jittered_arm(arm_idx, sep_mas)
        s_arms_pa0 = s_raw_pa0 * arm_wl_weights[:, np.newaxis, :]
        s_arms_avg = s_raw_avg * arm_wl_weights[:, np.newaxis, :]

        s_pa0_opt_2d = s_arms_pa0.reshape(n_arms * n_dark, n_wl)
        s_avg_opt_2d = s_arms_avg.reshape(n_arms * n_dark, n_wl)
        recompute_s_pa0_opt.append(s_raw_pa0)
        recompute_s_avg_opt.append(s_raw_avg)

        s_pa0_2d = (
            s_pa0_opt_2d @ mkid_resp.T if mkid_resp is not None else s_pa0_opt_2d.copy()
        ) * rec_flat
        s_avg_2d = (
            s_avg_opt_2d @ mkid_resp.T if mkid_resp is not None else s_avg_opt_2d.copy()
        ) * rec_flat

        res0 = matched_filter_snr_gain(
            s_pa0_2d,
            b_meas_2d,
            nuisance_basis=stellar_nuisance,
            mkid_response_matrix=None,
        )
        res_a = matched_filter_snr_gain(
            s_avg_2d,
            b_meas_2d,
            nuisance_basis=stellar_nuisance,
            mkid_response_matrix=None,
        )
        mf_known.append(res0.matched_filter_gain)
        r1_known.append(res0.nuisance_projected_gain)
        mf_avg.append(res_a.matched_filter_gain)
        r1_avg.append(res_a.nuisance_projected_gain)

    out: dict[str, Any] = {
        "matched_filter_separations_mas": tuple(seps_out),
        "matched_filter_mkid_binned": is_mkid_binned,
        "matched_filter_background_source": bg_source_label,
        "matched_filter_gain_known_pa0": tuple(mf_known),
        "matched_filter_rank1dc_gain_known_pa0": tuple(r1_known),
        "matched_filter_gain_pa_averaged": tuple(mf_avg),
        "matched_filter_rank1dc_gain_pa_averaged": tuple(r1_avg),
    }
    if seps_out:
        out["_matched_filter_recompute_inputs"] = {
            "separations_mas": tuple(seps_out),
            "background_source_at_sensitivity": bg_source_label,
            "had_upstream_background": bg_component_name is not None,
            "had_upstream_detector": has_stellar_norm,
            "upstream_background_name": bg_component_name,
            "upstream_detector_name": det_component_name,
            "dark_indices": np.asarray(dark_indices, dtype=np.intp).copy(),
            "wavelengths_m": np.asarray(wavelengths_m, dtype=np.float64).copy(),
            "n_arms": int(n_arms),
            "unitary_arm_weights": np.asarray(unitary_arm_weights, dtype=np.float64).copy(),
            "arm_wl_weights": arm_wl_weights.copy(),
            "total_stellar_rate_hz": (
                float(total_stellar_rate_hz) if has_stellar_norm else None  # type: ignore[arg-type]
            ),
            "dark_rate_hz_override": dark_rate_hz_override,
            "s_pa0_unweighted_apw": np.stack(recompute_s_pa0_opt, axis=0),
            "s_avg_unweighted_apw": np.stack(recompute_s_avg_opt, axis=0),
            "mc_pw_apw": mc_pw_apw.copy(),
            "disk_excess_apw": disk_excess_apw.copy(),
            "bias_leakage_per_arm": tuple(float(b) for b in bias_leakage_per_arm),
            "bias_resp_apw": None if bias_resp_apw is None else bias_resp_apw.copy(),
            "effective_null_override": effective_null_override,
            "residual_starlight_applied": bool(residual_starlight_applied),
            "residual_starlight_combine_mode": str(residual_starlight_combine_mode),
            "residual_starlight_separations_mas": (
                None
                if residual_starlight_separations_mas is None
                else np.asarray(residual_starlight_separations_mas, dtype=np.float64).copy()
            ),
            "residual_starlight_profile": (
                None
                if residual_starlight_profile is None
                else np.asarray(residual_starlight_profile, dtype=np.float64).copy()
            ),
            "residual_starlight_surface": (
                None
                if residual_starlight_surface is None
                else np.asarray(residual_starlight_surface, dtype=np.float64).copy()
            ),
            "min_sep_stellar_sum": float(
                min(float(np.sum(st_cur)) for st_cur in sep_stellar_list)
            ),
        }
    return out


def _recompute_matched_filter_with_background(
    state: SimulationState,
    recompute_inputs: Mapping[str, Any],
    *,
    dark_rate_hz_per_port: float | None = None,
    dark_rate_source: str | None = None,
    sky_rate_hz_per_port: float | None = None,
    sky_rate_source: str | None = None,
    total_stellar_rate_hz: float | None = None,
    min_effective_null_floor: float | None = None,
) -> dict[str, Any] | None:
    """Recompute matched-filter gains once downstream/replacement detector,
    background, binding null floor, or performance-stage overrides resolve."""

    bg_name: str | None = None
    det_name: str | None = None
    for name, payload in reversed(tuple(state.results.components.items())):
        if bg_name is None and name.startswith("background.") and isinstance(payload, dict):
            bg_name = name
        if det_name is None and name.startswith("detector.") and isinstance(payload, Mapping):
            det_name = name
        if bg_name is not None and det_name is not None:
            break
    use_sky_override = (
        sky_rate_source == "params.n_sky_background_hz"
        and sky_rate_hz_per_port is not None
        and float(sky_rate_hz_per_port) > 0.0
    )
    override_dark_sens = recompute_inputs.get("dark_rate_hz_override")
    use_dark_override = (
        dark_rate_source == "params.n_dark_count_hz"
        and dark_rate_hz_per_port is not None
        and float(dark_rate_hz_per_port) > 0.0
    )
    had_bg = bool(recompute_inputs.get("had_upstream_background", False))
    had_det = bool(recompute_inputs.get("had_upstream_detector", False))
    upstream_bg_name = recompute_inputs.get("upstream_background_name")
    upstream_det_name = recompute_inputs.get("upstream_detector_name")
    det_changed = (not had_det and det_name is not None) or (
        det_name is not None and det_name != upstream_det_name
    )
    bg_changed = (not had_bg and bg_name is not None) or (
        bg_name is not None and bg_name != upstream_bg_name
    )
    min_sep_sum = recompute_inputs.get("min_sep_stellar_sum")
    floor_binds = (
        min_effective_null_floor is not None
        and math.isfinite(float(min_effective_null_floor))
        and float(min_effective_null_floor) > 0.0
        and (min_sep_sum is None or float(min_effective_null_floor) > float(min_sep_sum))
    )
    needs_recompute = (
        (not had_det)
        or det_changed
        or bg_changed
        or use_sky_override
        or use_dark_override
        or floor_binds
    )
    if not needs_recompute:
        return None
    stored_stellar = recompute_inputs.get("total_stellar_rate_hz")
    if det_changed and total_stellar_rate_hz is not None and float(total_stellar_rate_hz) > 0.0:
        eff_stellar_hz = float(total_stellar_rate_hz)
    elif stored_stellar is not None and float(stored_stellar) > 0.0:
        eff_stellar_hz = float(stored_stellar)
    elif total_stellar_rate_hz is not None and float(total_stellar_rate_hz) > 0.0:
        eff_stellar_hz = float(total_stellar_rate_hz)
    else:
        eff_stellar_hz = 0.0
    if eff_stellar_hz <= 0.0:
        return None
    from nullsim.physics.matched_filter import matched_filter_snr_gain

    dark_indices = np.asarray(recompute_inputs["dark_indices"], dtype=np.intp)
    wavelengths_m = np.asarray(recompute_inputs["wavelengths_m"], dtype=np.float64)
    n_arms = int(recompute_inputs["n_arms"])
    n_dark = int(dark_indices.size)
    n_wl = int(wavelengths_m.size)
    mkid_resp, rec_flat, is_mkid_binned = _mkid_response_and_rec_flat(
        state, wavelengths_m, n_arms=n_arms, dark_indices=dark_indices,
    )
    n_meas = int(mkid_resp.shape[0]) if mkid_resp is not None else n_wl
    saved_arm_wl_w = np.asarray(recompute_inputs["arm_wl_weights"], dtype=np.float64)
    if det_changed:
        u_arm_w = np.asarray(
            recompute_inputs["unitary_arm_weights"], dtype=np.float64
        )
        new_wl_w, _ = _photon_wavelength_weights(state, wavelengths_m * 1.0e6)
        cur_arm_wl_w = _resolve_arm_wl_weights(state, new_wl_w, u_arm_w, n_arms)
    else:
        cur_arm_wl_w = saved_arm_wl_w

    if use_sky_override:
        assert sky_rate_hz_per_port is not None
        if n_wl > 1:
            edges = np.empty(n_wl + 1, dtype=np.float64)
            edges[1:-1] = 0.5 * (wavelengths_m[:-1] + wavelengths_m[1:])
            edges[0] = wavelengths_m[0] - 0.5 * (wavelengths_m[1] - wavelengths_m[0])
            edges[-1] = wavelengths_m[-1] + 0.5 * (wavelengths_m[-1] - wavelengths_m[-2])
            dl_w = np.maximum(np.diff(edges), 0.0)
            dl_sum = float(np.sum(dl_w))
            dl_w = dl_w / dl_sum if dl_sum > 0.0 else np.full(n_wl, 1.0 / n_wl, dtype=np.float64)
        else:
            dl_w = np.ones(1, dtype=np.float64)
        sky_apw_hz = np.broadcast_to(
            float(sky_rate_hz_per_port) * dl_w[np.newaxis, np.newaxis, :],
            (n_arms, n_dark, n_wl),
        ).copy()
        sky_2d = (sky_apw_hz / eff_stellar_hz).reshape(n_arms * n_dark, n_wl)
        # Explicit performance.standard per-port sky override enters unscaled by
        # detector saturation, matching performance.standard._compute_snr.
        sky_meas_2d = sky_2d @ mkid_resp.T if mkid_resp is not None else sky_2d.copy()
        resolved_bg_source = str(sky_rate_source)
    elif bg_name is not None:
        sky_apw_hz = _staged_sky_rate_hz_per_dark_port_wl(
            state, dark_indices, wavelengths_m, n_arms=n_arms,
        )
        sky_2d = (sky_apw_hz / eff_stellar_hz).reshape(n_arms * n_dark, n_wl)
        sky_meas_2d = (
            (sky_2d @ mkid_resp.T if mkid_resp is not None else sky_2d.copy()) * rec_flat
        )
        resolved_bg_source = bg_name
    else:
        sky_meas_2d = np.zeros((n_arms * n_dark, n_meas), dtype=np.float64)
        resolved_bg_source = "none (detector dark only)"

    if use_dark_override:
        assert dark_rate_hz_per_port is not None
        dark_hz = float(dark_rate_hz_per_port)
    elif override_dark_sens is not None:
        dark_hz = float(override_dark_sens)
    elif dark_rate_hz_per_port is not None:
        dark_hz = float(dark_rate_hz_per_port)
    else:
        dark_hz = _staged_detector_dark_rate_hz_per_port(state)
    b_dark_flat = (
        (dark_hz / float(n_meas)) / eff_stellar_hz if dark_hz > 0.0 else 0.0
    )

    seps_recomp = tuple(float(s) for s in recompute_inputs["separations_mas"])
    _, sep_stellar_list = _assemble_stellar_leakage_per_sep(
        mc_pw_apw=np.asarray(recompute_inputs["mc_pw_apw"], dtype=np.float64),
        disk_excess_apw=np.asarray(recompute_inputs["disk_excess_apw"], dtype=np.float64),
        bias_leakage_per_arm=recompute_inputs["bias_leakage_per_arm"],
        bias_resp_apw=recompute_inputs.get("bias_resp_apw"),
        arm_wl_weights=cur_arm_wl_w,
        separations_mas=seps_recomp,
        effective_null_override=recompute_inputs.get("effective_null_override"),
        min_effective_null_floor=min_effective_null_floor,
        residual_starlight_applied=bool(
            recompute_inputs.get("residual_starlight_applied", False)
        ),
        residual_starlight_combine_mode=str(
            recompute_inputs.get("residual_starlight_combine_mode", "max")
        ),
        residual_starlight_separations_mas=recompute_inputs.get(
            "residual_starlight_separations_mas"
        ),
        residual_starlight_profile=recompute_inputs.get("residual_starlight_profile"),
        residual_starlight_surface=recompute_inputs.get("residual_starlight_surface"),
    )

    s_pa0_raw_all = np.asarray(recompute_inputs["s_pa0_unweighted_apw"], dtype=np.float64)
    s_avg_raw_all = np.asarray(recompute_inputs["s_avg_unweighted_apw"], dtype=np.float64)
    mf_known: list[float] = []
    r1_known: list[float] = []
    mf_avg: list[float] = []
    r1_avg: list[float] = []
    for idx in range(s_pa0_raw_all.shape[0]):
        s_pa0_opt_2d = (s_pa0_raw_all[idx] * cur_arm_wl_w[:, np.newaxis, :]).reshape(
            n_arms * n_dark, n_wl
        )
        s_avg_opt_2d = (s_avg_raw_all[idx] * cur_arm_wl_w[:, np.newaxis, :]).reshape(
            n_arms * n_dark, n_wl
        )
        st_opt_2d = sep_stellar_list[idx].reshape(n_arms * n_dark, n_wl)
        s_pa0_m = (
            s_pa0_opt_2d @ mkid_resp.T
            if mkid_resp is not None
            else s_pa0_opt_2d.copy()
        ) * rec_flat
        s_avg_m = (
            s_avg_opt_2d @ mkid_resp.T
            if mkid_resp is not None
            else s_avg_opt_2d.copy()
        ) * rec_flat
        st_meas = (
            st_opt_2d @ mkid_resp.T
            if mkid_resp is not None
            else st_opt_2d.copy()
        ) * rec_flat
        b_meas = st_meas + sky_meas_2d + b_dark_flat
        nuis = st_meas.reshape(-1, 1)
        res0 = matched_filter_snr_gain(
            s_pa0_m, b_meas, nuisance_basis=nuis, mkid_response_matrix=None,
        )
        res_a = matched_filter_snr_gain(
            s_avg_m, b_meas, nuisance_basis=nuis, mkid_response_matrix=None,
        )
        mf_known.append(res0.matched_filter_gain)
        r1_known.append(res0.nuisance_projected_gain)
        mf_avg.append(res_a.matched_filter_gain)
        r1_avg.append(res_a.nuisance_projected_gain)
    return {
        "matched_filter_separations_mas": seps_recomp,
        "matched_filter_mkid_binned": is_mkid_binned,
        "matched_filter_background_source": resolved_bg_source,
        "matched_filter_gain_known_pa0": tuple(mf_known),
        "matched_filter_rank1dc_gain_known_pa0": tuple(r1_known),
        "matched_filter_gain_pa_averaged": tuple(mf_avg),
        "matched_filter_rank1dc_gain_pa_averaged": tuple(r1_avg),
    }


def _piston_only_fast_bandwidth_hz(
    f_piston_fast_hz: float | None, piston_opd_static_fraction: float
) -> float | None:
    """The published fast bandwidth without a leakage-variance blend: the
    tracker's fast common-piston bandwidth when part of the piston is static."""

    if (
        f_piston_fast_hz is not None
        and math.isfinite(float(f_piston_fast_hz))
        and float(f_piston_fast_hz) > 0.0
        and piston_opd_static_fraction > 0.0
    ):
        return float(f_piston_fast_hz)
    return None


def _resolve_effective_bandwidth_split(
    *,
    params: Any,
    piston_leakage_variance: float,
    amplitude_leakage_variance: float,
    resolved_amp_servo_bandwidth_hz: float | None = None,
    resolved_f_piston_hz: float | None = None,
    piston_static_variance_fraction: float = 0.0,
    piston_fast_bandwidth_hz: float | None = None,
    fiber_leakage_variance: float = 0.0,
    f_fiber_hz: float = 0.0,
    cross_leakage_variance: float = 0.0,
    f_cross_hz: float = 0.0,
) -> SystematicBandwidthSplit | None:
    """Resolve the systematic bandwidth split propagated to ``StandardPerformance``.

    Precedence:

    1. ``params.effective_systematic_bandwidth_hz_override`` (explicit).
    2. The leakage-variance-weighted split
       (:func:`split_systematic_bandwidth_hz`) when
       ``params.auto_amplitude_servo_residual=True`` (Tier 2.5b).
    3. ``None`` — performance stage uses its own default.
    """

    if params.effective_systematic_bandwidth_hz_override is not None:
        bw = float(params.effective_systematic_bandwidth_hz_override)
        return SystematicBandwidthSplit(
            effective_bandwidth_hz=bw,
            fast_bandwidth_hz=bw if bw > 0.0 else 0.0,
            static_variance_fraction=0.0 if bw > 0.0 else 1.0,
        )
    if not params.auto_amplitude_servo_residual:
        return None
    if resolved_amp_servo_bandwidth_hz is not None:
        f_amp_hz = float(resolved_amp_servo_bandwidth_hz)
    elif params.auto_amp_servo_bandwidth_hz is not None:
        f_amp_hz = float(params.auto_amp_servo_bandwidth_hz)
    else:
        raise ValueError(
            "sensitivity.detection_curve: cannot resolve f_eff blend — "
            "auto_amp_servo_bandwidth_hz is None (photon-optimized) but "
            "the resolved bandwidth was not provided. This is a wiring "
            "bug in detection_curve; see KILO_PARITY_PLAN §2.4."
        )
    f_piston_hz = (
        float(resolved_f_piston_hz)
        if resolved_f_piston_hz is not None
        else float(params.auto_f_piston_hz)
    )
    return split_systematic_bandwidth_hz(
        piston_leakage_variance=piston_leakage_variance,
        amplitude_leakage_variance=amplitude_leakage_variance,
        f_piston_hz=f_piston_hz,
        f_amp_hz=f_amp_hz,
        fiber_leakage_variance=fiber_leakage_variance,
        f_fiber_hz=f_fiber_hz,
        cross_leakage_variance=cross_leakage_variance,
        f_cross_hz=f_cross_hz,
        piston_static_variance_fraction=piston_static_variance_fraction,
        piston_fast_bandwidth_hz=piston_fast_bandwidth_hz,
    )


def _effective_bandwidth_diagnostics(
    *,
    params: Any,
    sigma_phi_piston_rad: float,
    sigma_I_residual: float,
    piston_leakage_variance: float,
    amplitude_leakage_variance: float,
    piston_covariance_m2: NDArray[np.float64] | None,
    resolved_amp_servo_bandwidth_hz: float | None,
    effective_bandwidth_hz: float | None,
    resolved_f_piston_hz: float | None = None,
    f_piston_source: str | None = None,
) -> dict[str, Any]:
    """Return provenance for the scalar systematic-bandwidth bridge."""

    if params.effective_systematic_bandwidth_hz_override is not None:
        source = "params.effective_systematic_bandwidth_hz_override"
    elif params.auto_amplitude_servo_residual:
        source = "leakage_variance_weighted_piston_scintillation_blend"
    else:
        source = "performance.default_servo_bw_hz"
    piston_model = (
        "covariance_trace_rms_scalarized"
        if piston_covariance_m2 is not None
        else "scalar_rms"
    )
    return {
        "source": source,
        "effective_systematic_bandwidth_hz": (
            None if effective_bandwidth_hz is None else float(effective_bandwidth_hz)
        ),
        "sigma_phi_piston_rad": float(sigma_phi_piston_rad),
        "sigma_I_residual": float(sigma_I_residual),
        "piston_leakage_variance": float(piston_leakage_variance),
        "amplitude_leakage_variance": float(amplitude_leakage_variance),
        "piston_rms_model": piston_model,
        "piston_covariance_used_in_realized_null_mc": piston_covariance_m2 is not None,
        "piston_covariance_directionality_used_in_f_eff": (
            piston_covariance_m2 is not None and piston_leakage_variance > 0.0
        ),
        "resolved_amp_servo_bandwidth_hz": (
            None
            if resolved_amp_servo_bandwidth_hz is None
            else float(resolved_amp_servo_bandwidth_hz)
        ),
        "f_piston_hz": (
            float(resolved_f_piston_hz)
            if resolved_f_piston_hz is not None
            else float(params.auto_f_piston_hz)
        ),
        "f_piston_source": f_piston_source or (
            "fringe_tracking results f_3db_hz"
            if resolved_f_piston_hz is not None
            else "params.auto_f_piston_hz (fallback)"
        ),
        "model": (
            "Leakage-variance legs from realized-null MC runs with one "
            "perturbation each (same seeds): piston (split into a static 0 Hz "
            "part and a fast part), amplitude, arm-local fiber, and the "
            "piston-fiber cross term. Legs with f <= 0 never average down; "
            "the fast legs combine as 1/f_fast = sum_i w_i/f_i with w_i the "
            "share of the fast leg variance. sigma_phi_piston_rad and "
            "sigma_I_residual are provenance only."
        ),
    }


def _split_apertures_to_modes(
    n_apertures: int,
    n_modes: int,
    full_aperture_area_m2: float,
    full_aperture_diameter_m: float,
    pupil_template: str | None = None,
    mode_diameter_m: float | NDArray[np.float64] | None = None,
    mode_area_m2: float | NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Distribute pupil area / diameter across sub-aperture modes.

    For the angular-coupling factor (Ruilier rolloff at large
    separations), the sub-aperture diameter matters a lot: a naive
    ``D_full / sqrt(n_sub_per_telescope)`` is the maximum
    *area-equivalent* diameter, but a real obstructed pupil packs
    smaller sub-apertures with gaps. KILO's keck_only_config uses
    ``optimize_subaperture_positions`` to pack 12 sub-apertures inside
    the hexagonal Keck primary avoiding the 2.4 m central obstruction;
    that gives d_sub ~ 1.93 m vs the naive 2.89 m. The 50% larger
    naive value would over-attenuate the planet field at 300 mas by
    ``exp(-(2.27)^2) / exp(-(3.4)^2) ~ 1e3``, sending the contrast
    curve to nonsense at that separation.

    When ``pupil_template`` resolves to a packed sub-aperture diameter,
    the per-sub *area* also uses ``π·(d_sub/2)²`` rather than the
    full-pupil ``A_full / n_sub`` share: KILO Keck packs ~44.7% of the
    obstructed primary into 12 d_sub circles, so the area-equivalent
    overcount is ~2.24× per mode (KILO_PARITY_PLAN §1.1).

    Returns (areas_m2 [M], diameters_m [M]).
    """

    if n_apertures <= 0:
        raise ValueError(
            f"sensitivity.detection_curve: n_apertures must be > 0 (got {n_apertures})."
        )
    if n_modes % n_apertures != 0:
        raise ValueError(
            "sensitivity.detection_curve: n_modes must be a multiple of "
            f"n_apertures (got {n_modes} % {n_apertures} != 0)."
        )
    n_sub_per_tel = n_modes // n_apertures

    mode_areas_array = _optional_mode_vector(
        mode_area_m2,
        n_modes=n_modes,
        name="mode_area_m2",
    )
    mode_diameters_array = _optional_mode_vector(
        mode_diameter_m,
        n_modes=n_modes,
        name="mode_diameter_m",
    )
    if mode_areas_array is not None:
        if mode_diameters_array is None:
            mode_diameters_array = np.sqrt(4.0 * mode_areas_array / math.pi)
        return mode_areas_array, mode_diameters_array

    sub_diameter: float | None = (
        float(mode_diameter_m) if mode_diameter_m is not None else None
    )
    sub_diameter_is_packed = mode_diameter_m is not None
    if sub_diameter is None and pupil_template is not None:
        try:
            from nullsim.physics.pupil_geometry import (
                eelt_pupil,
                keck_pupil,
                optimize_subaperture_positions,
            )
            if pupil_template == "keck":
                pupil = keck_pupil()
            elif pupil_template == "eelt":
                pupil = eelt_pupil()
            else:
                pupil = None
            _, d_sub_packed = optimize_subaperture_positions(
                n_sub_per_tel, full_aperture_diameter_m, pupil,
            )
            sub_diameter = float(d_sub_packed)
            sub_diameter_is_packed = True
        except (ValueError, RuntimeError) as exc:
            # Surface the degradation loudly: the naive D/sqrt(N) diameter
            # is ~1.5x off the packed value, worth ~1e3 in angular-coupling
            # attenuation at 300 mas (review 2026-06-10 — previously a
            # silent bare-except fallback).
            logging.warning(
                "sensitivity.detection_curve: sub-aperture packing failed "
                "(%s: %s); falling back to naive D/sqrt(N) diameter. "
                "Angular-coupling rolloff will be inaccurate.",
                type(exc).__name__,
                exc,
            )
            sub_diameter = None
    if sub_diameter is None:
        sub_diameter = full_aperture_diameter_m / math.sqrt(n_sub_per_tel)
    if mode_area_m2 is not None:
        sub_area = float(mode_area_m2)
    elif sub_diameter_is_packed:
        sub_area = math.pi * (sub_diameter / 2.0) ** 2
    else:
        sub_area = full_aperture_area_m2 / n_sub_per_tel

    areas = np.full(n_modes, sub_area, dtype=np.float64)
    diameters = np.full(n_modes, sub_diameter, dtype=np.float64)
    return areas, diameters


def _optional_mode_vector(
    value: float | NDArray[np.float64] | None,
    *,
    n_modes: int,
    name: str,
) -> NDArray[np.float64] | None:
    if value is None or np.isscalar(value):
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (n_modes,):
        raise ValueError(
            f"sensitivity.detection_curve: {name} must have shape "
            f"({n_modes},), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(
            f"sensitivity.detection_curve: {name} must be positive and finite."
        )
    return arr.astype(np.float64, copy=True)


def _pupil_modes_mode_area_and_diameter_m(
    state: SimulationState,
) -> tuple[float | NDArray[np.float64] | None, float | NDArray[np.float64] | None]:
    n_modes = _current_mode_count(state)
    if n_modes is not None:
        area_component = component_mode_areas_m2(state, n_modes)
        diameter_component = component_mode_diameters_m(state, n_modes)
        area_array = None if area_component is None else area_component[0]
        diameter_array = None if diameter_component is None else diameter_component[0]
        if area_array is not None or diameter_array is not None:
            return area_array, diameter_array

    # Newest first: the oldest component is the telescope primary, which a
    # later pupil_modes or AO stage subdivides (review 2026-11-07 Issue 1).
    for payload in reversed(tuple(state.geometry.components.values())):
        if not isinstance(payload, dict):
            continue
        area_m2 = _positive_finite_payload_float(payload, "mode_area_m2")
        diameter_m = _positive_finite_payload_float(payload, "mode_diameter_m")
        if area_m2 is not None or diameter_m is not None:
            return area_m2, diameter_m
    return None, None


def _current_mode_count(state: SimulationState) -> int | None:
    if state.field.amplitudes is not None:
        return int(np.asarray(state.field.amplitudes).shape[0])
    if state.geometry.aperture_positions_pupil_m is not None:
        return int(np.asarray(state.geometry.aperture_positions_pupil_m).shape[0])
    return None


def _positive_finite_payload_float(
    payload: dict[str, Any],
    key: str,
) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return None
    if math.isfinite(scalar) and scalar > 0.0:
        return scalar
    return None


def _pupil_modes_mode_diameter_m(state: SimulationState) -> float | None:
    _, diameter_m = _pupil_modes_mode_area_and_diameter_m(state)
    return diameter_m


def _band_mean_strehl(state: SimulationState) -> float:
    """Mean Strehl across the wavelength grid (clipped to [0, 1])."""

    strehls = np.asarray(state.wavefront.strehl_ratio, dtype=np.float64)
    if strehls.size == 0:
        return 1.0
    return float(np.clip(np.mean(strehls), 0.0, 1.0))


def _per_azimuth_stellar_fields(
    *,
    state: SimulationState,
    base_field: NDArray[np.complex128],
    n_azimuths: int,
    n_apertures: int,
    design_index: int | None = None,
) -> NDArray[np.complex128]:
    """Build per-azimuth stellar fields for the realized-null MC.

    KILO ``azimuth_averaged_realized_null_depth`` (transport.py L1739)
    samples ``n_azimuths`` uniformly in [0, 360°) and reapplies delay-line
    transport to the chip-input field at each one. When the upstream
    ``delay_lines.geometric`` diagnostics are present, we recover the geometry
    inputs from them and rebuild per-aperture transmissions and, when enabled,
    residual chromatic phase.

    Args:
        state: The current SimulationState.
        base_field: The chip-input stellar field BEFORE delay-line
            losses, shape ``(M,)``.
        n_azimuths: Number of uniformly-spaced azimuths in [0, 360°).
        n_apertures: Number of physical apertures (telescopes); the
            field has ``M = n_apertures * modes_per_aperture`` entries.

    Returns:
        Per-azimuth chip-input fields, shape ``(n_azimuths, M)`` when the
        delay-line field is wavelength independent, or ``(n_azimuths, n_wl, M)``
        when chromatic delay-line phase is present.
    """

    from nullsim.stages.delay_lines.geometric import (
        per_aperture_chromatic_phase_rad,
        per_aperture_transmission,
    )

    delay_diags = _delay_line_diagnostic_payloads(state)

    field = np.asarray(base_field, dtype=np.complex128)
    if field.ndim != 1:
        raise ValueError(
            f"_per_azimuth_stellar_fields: base_field must be 1-D; "
            f"got shape {field.shape}."
        )

    if not delay_diags or state.geometry.aperture_positions_enu_m is None:
        # No delay-line diagnostic upstream — fall back to broadcasting
        # the on-axis stellar field across azimuths (no transport-loss
        # azimuthal variation). This is the no-AO / no-delay-line case
        # (e.g. HWO space pipelines) and is the documented contract.
        return np.broadcast_to(field, (n_azimuths, field.size)).copy()

    aperture_positions = np.asarray(
        state.geometry.aperture_positions_enu_m, dtype=np.float64,
    )
    wavelength_grid_um = tuple(float(value) for value in state.throughput.wavelength_grid_um)
    if not wavelength_grid_um:
        raise ValueError(
            "sensitivity.detection_curve: delay_line_loss diagnostic requires "
            "a non-empty throughput wavelength grid."
        )

    parsed_diags: list[dict[str, Any]] = []
    has_chromatic_phase = False
    for delay_diag in delay_diags:
        fiber_lengths_m = np.asarray(
            delay_diag.get("fiber_lengths_m", ()), dtype=np.float64,
        )
        if fiber_lengths_m.size != n_apertures:
            # Delay-line diagnostic is present but its fiber-length array
            # doesn't match the geometry's aperture count — a real config
            # mismatch (the delay-lines stage emitted N fibers, geometry
            # has M apertures). Earlier this silently returned the
            # no-transport broadcast, losing the azimuth-averaging physics.
            raise ValueError(
                "sensitivity.detection_curve: delay_line_loss diagnostic "
                f"reports {fiber_lengths_m.size} fiber lengths but geometry "
                f"has {n_apertures} apertures. Upstream stage misconfiguration."
            )
        n_eff = float(delay_diag.get("n_eff", 1.4682))
        phase_index_ref = float(delay_diag.get("phase_index_ref", n_eff))
        group_index_ref = float(delay_diag.get("group_index_ref", phase_index_ref))
        dispersion_ps_nm_km = float(delay_diag.get("dispersion_ps_nm_km", 0.0))
        chromatic_control = str(delay_diag.get("chromatic_control", "none"))
        if chromatic_control != "none":
            has_chromatic_phase = True
        reference_wavelength_um = float(
            delay_diag.get("reference_wavelength_um", np.median(wavelength_grid_um))
        )
        attenuation_db_per_m = float(delay_diag.get("attenuation_db_per_m", 0.0))
        altitude_deg = float(
            delay_diag.get("altitude_deg", state.scene.altitude_deg or 90.0)
        )
        azimuth_deg = float(
            delay_diag.get("azimuth_deg", state.scene.azimuth_deg or 0.0)
        )
        fixed_loss_db = delay_diag.get("fixed_delay_line_loss_db_per_telescope")
        if fixed_loss_db is not None:
            fixed_loss_db = tuple(
                None if v is None else float(v) for v in fixed_loss_db
            )
        fixed_loss_mode = str(delay_diag.get("fixed_delay_line_loss_mode", "replace_delay"))
        parsed_diags.append({
            "fiber_lengths_m": fiber_lengths_m,
            "phase_index_ref": phase_index_ref,
            "group_index_ref": group_index_ref,
            "dispersion_ps_nm_km": dispersion_ps_nm_km,
            "chromatic_control": chromatic_control,
            "reference_wavelength_um": reference_wavelength_um,
            "attenuation_db_per_m": attenuation_db_per_m,
            "altitude_deg": altitude_deg,
            "azimuth_deg": azimuth_deg,
            "chromatic_phase_rad": delay_diag.get("chromatic_phase_rad"),
            "fixed_loss_db": fixed_loss_db,
            "fixed_loss_mode": fixed_loss_mode,
        })

    n_modes = field.size
    from nullsim.stages._mode_splitter import aperture_indices_for_chip_modes

    ap_indices = aperture_indices_for_chip_modes(state, n_modes, n_apertures)
    if ap_indices is None:
        raise ValueError(
            "sensitivity.detection_curve: field has "
            f"{n_modes} modes but geometry has {n_apertures} apertures "
            "(cannot map chip modes onto apertures for per-aperture "
            "transport broadcasting)."
        )

    # When per-pol input_phase_correction was removed from the deployed stack
    # at design_index, subtract the deployed pointing's combined delay chromatic
    # phase at design_index so the rebuilt field stays in the chip's phase frame.
    deployed_design_phase: NDArray[np.float64] | None = None
    if (
        has_chromatic_phase
        and design_index is not None
        and 0 <= int(design_index) < len(wavelength_grid_um)
    ):
        d_idx = int(design_index)
        deployed_design_phase = np.zeros(n_modes, dtype=np.float64)
        for diag in parsed_diags:
            if diag["chromatic_control"] == "none":
                continue
            raw_phase = diag.get("chromatic_phase_rad")
            phase_dep: NDArray[np.float64] | None = None
            if raw_phase is not None:
                cand = np.asarray(raw_phase, dtype=np.float64)
                if cand.shape == (n_apertures, len(wavelength_grid_um)) and np.all(
                    np.isfinite(cand)
                ):
                    phase_dep = cand
            if phase_dep is None:
                phase_dep = per_aperture_chromatic_phase_rad(
                    aperture_positions_enu_m=aperture_positions,
                    fiber_lengths_m=diag["fiber_lengths_m"],
                    phase_index_ref=diag["phase_index_ref"],
                    group_index_ref=diag["group_index_ref"],
                    dispersion_ps_nm_km=diag["dispersion_ps_nm_km"],
                    chromatic_control=diag["chromatic_control"],
                    reference_wavelength_um=diag["reference_wavelength_um"],
                    wavelength_grid_um=wavelength_grid_um,
                    altitude_deg=diag["altitude_deg"],
                    azimuth_deg=diag["azimuth_deg"],
                    fixed_loss_db=diag["fixed_loss_db"],
                    fixed_loss_mode=diag["fixed_loss_mode"],
                )
            deployed_design_phase += phase_dep[ap_indices, d_idx]

    azimuths_deg = np.linspace(0.0, 360.0, n_azimuths, endpoint=False)
    if has_chromatic_phase:
        fields_per_az_wl = np.empty(
            (n_azimuths, len(wavelength_grid_um), n_modes),
            dtype=np.complex128,
        )
    else:
        fields_per_az = np.empty((n_azimuths, n_modes), dtype=np.complex128)
    for az_idx, az in enumerate(azimuths_deg):
        per_mode_scale = np.ones(n_modes, dtype=np.float64)
        per_mode_phase = (
            np.zeros((len(wavelength_grid_um), n_modes), dtype=np.float64)
            if has_chromatic_phase
            else None
        )
        for diag in parsed_diags:
            transmission = per_aperture_transmission(
                aperture_positions_enu_m=aperture_positions,
                fiber_lengths_m=diag["fiber_lengths_m"],
                n_eff=diag["phase_index_ref"],
                attenuation_db_per_m=diag["attenuation_db_per_m"],
                altitude_deg=diag["altitude_deg"],
                azimuth_deg=float(az),
                fixed_loss_db=diag["fixed_loss_db"],
                fixed_loss_mode=diag["fixed_loss_mode"],
            )
            per_mode_scale *= np.sqrt(transmission[ap_indices])
            if per_mode_phase is not None and diag["chromatic_control"] != "none":
                phase = per_aperture_chromatic_phase_rad(
                    aperture_positions_enu_m=aperture_positions,
                    fiber_lengths_m=diag["fiber_lengths_m"],
                    phase_index_ref=diag["phase_index_ref"],
                    group_index_ref=diag["group_index_ref"],
                    dispersion_ps_nm_km=diag["dispersion_ps_nm_km"],
                    chromatic_control=diag["chromatic_control"],
                    reference_wavelength_um=diag["reference_wavelength_um"],
                    wavelength_grid_um=wavelength_grid_um,
                    altitude_deg=diag["altitude_deg"],
                    azimuth_deg=float(az),
                    fixed_loss_db=diag["fixed_loss_db"],
                    fixed_loss_mode=diag["fixed_loss_mode"],
                )
                per_mode_phase += phase[ap_indices, :].T
        if per_mode_phase is not None:
            if deployed_design_phase is not None:
                per_mode_phase = per_mode_phase - deployed_design_phase[np.newaxis, :]
            fields_per_az_wl[az_idx] = (
                field[np.newaxis, :]
                * per_mode_scale[np.newaxis, :].astype(field.dtype)
                * np.exp(1j * per_mode_phase)
            )
        else:
            fields_per_az[az_idx] = field * per_mode_scale.astype(field.dtype)

    return fields_per_az_wl if has_chromatic_phase else fields_per_az


def _planet_input_transport_scales(
    *,
    state: SimulationState,
    n_azimuths: int,
    n_modes: int,
    n_wl: int,
    n_apertures: int,
    design_index: int | None = None,
) -> NDArray[np.complex128] | None:
    """Return delay-line transport scales for planet-throughput fields."""

    if (
        _delay_line_diagnostic_payload(state) is None
        or state.geometry.aperture_positions_enu_m is None
    ):
        return None
    unit_field = np.ones(n_modes, dtype=np.complex128)
    transported = _per_azimuth_stellar_fields(
        state=state,
        base_field=unit_field,
        n_azimuths=n_azimuths,
        n_apertures=n_apertures,
        design_index=design_index,
    )
    if transported.ndim == 2:
        return np.broadcast_to(
            transported[:, np.newaxis, :],
            (transported.shape[0], n_wl, transported.shape[1]),
        ).copy()
    if transported.ndim == 3:
        return transported
    raise ValueError(
        "sensitivity.detection_curve: delay-line planet transport scales "
        f"must be 2-D or 3-D; got {transported.shape}."
    )


def _photon_wavelength_weights(
    state: SimulationState,
    wavelength_grid_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], str]:
    """Detected stellar photon rate per wavelength bin, normalized to one.

    Reads the upstream detector's per-port, per-bin rates (the same rates
    whose port sums give the band totals that multiply the null), summed
    over ports, before saturation and MKID energy redistribution. Falls
    back to bin width times upstream transmission without a detector.
    """

    n_wl = int(np.asarray(wavelength_grid_um).size)
    detector = _find_detector_component(state)
    if detector is not None:
        for key in (
            "pre_energy_response_port_rate_hz_per_wavelength",
            "uncapped_port_rate_hz_per_wavelength",
        ):
            rates = detector.get(key)
            if rates is None:
                continue
            rates_arr = np.asarray(rates, dtype=np.float64)
            if rates_arr.ndim != 2 or rates_arr.shape[1] != n_wl:
                continue
            per_bin = np.sum(rates_arr, axis=0)
            if np.all(np.isfinite(per_bin)) and np.sum(per_bin) > 0.0:
                return per_bin / float(np.sum(per_bin)), f"detector:{key}"
    return (
        _residual_starlight_wavelength_weights(state, wavelength_grid_um),
        "bin_width_times_transmission",
    )


def _mode_piston_covariance_m2(
    *,
    sigma_opd_m: float,
    covariance_m2: NDArray[np.float64] | None,
    mode_group_indices: NDArray[np.intp] | None,
    n_modes: int,
) -> NDArray[np.float64] | None:
    """Per-chip-mode piston covariance matching the realized-null MC draws."""

    groups = (
        np.arange(n_modes, dtype=np.intp)
        if mode_group_indices is None
        else np.asarray(mode_group_indices, dtype=np.intp)
    )
    if covariance_m2 is not None:
        cov = np.asarray(covariance_m2, dtype=np.float64)
        if cov.shape == (n_modes, n_modes):
            return cov
        return cov[np.ix_(groups, groups)]
    if sigma_opd_m <= 0.0:
        return None
    same_group = groups[:, np.newaxis] == groups[np.newaxis, :]
    return float(sigma_opd_m) ** 2 * same_group.astype(np.float64)


def _detector_stellar_and_static_leakage_rates_hz(
    state: SimulationState,
) -> tuple[float | None, float | None]:
    """Resolve stellar normalization and static-chip leakage from the detector.

    Mirrors ``performance.standard``'s rate bookkeeping so the sensitivity
    stage can publish a realized leakage rate on the same normalization the
    SNR pipeline uses. Returns ``(total_stellar_rate_hz, static_chip_leakage_hz)``
    where ``total_stellar_rate_hz`` is the bright + dark + spectro port total
    of the detector's uncapped rates (``port_rates`` only for detectors that
    publish no uncapped rates, which do not saturate)
    and ``static_chip_leakage_hz`` is the detector dark-port total (the static
    chip null seen by the detector stage, before the AO / disk / setpoint
    realization the sensitivity MC adds).

    Returns ``(None, None)`` when no upstream ``detector.*`` component with
    port rates is present (sensitivity can run standalone in smoke tests).
    """

    detector = _find_detector_component(state)
    if detector is None:
        return None, None
    return _detector_payload_stellar_and_static_leakage_rates_hz(detector)


def _detector_payload_stellar_and_static_leakage_rates_hz(
    detector: Mapping[str, Any],
) -> tuple[float | None, float | None]:
    """``_detector_stellar_and_static_leakage_rates_hz`` of one detector payload."""

    # Physical (pre-saturation) rates: saturation is a readout limit, not a
    # statement about the stellar flux (review 2026-11-07 Issue 9).
    port_rates_hz = np.asarray(
        detector.get("uncapped_port_rates", detector["port_rates"]),
        dtype=np.float64,
    )
    port_labels = tuple(str(label) for label in detector["port_labels"])
    if port_rates_hz.shape != (len(port_labels),):
        return None, None
    bright_mask = np.array(
        [label.startswith("bright") for label in port_labels], dtype=bool
    )
    dark_mask = np.array(
        [label.startswith("dark") for label in port_labels], dtype=bool
    )
    spectro_mask = np.array(
        [label.startswith("spectro_") for label in port_labels], dtype=bool
    )
    static_chip_leakage_hz = float(port_rates_hz[dark_mask].sum())
    total_stellar_rate_hz = float(
        port_rates_hz[bright_mask].sum()
        + static_chip_leakage_hz
        + port_rates_hz[spectro_mask].sum()
    )
    return total_stellar_rate_hz, static_chip_leakage_hz


def _find_detector_component(state: SimulationState) -> Mapping[str, Any] | None:
    """Return the newest ``detector.*`` results component with port rates."""

    for name, value in reversed(state.results.components.items()):
        if not name.startswith("detector."):
            continue
        if not isinstance(value, Mapping):
            continue
        if {"port_rates", "port_labels"}.issubset(value.keys()):
            return value
    return None


@register_stage
class DetectionCurve(BaseStage):
    """Planet throughput vs separation + stellar-disk null floor + realized null."""

    type_name = "sensitivity.detection_curve"
    family = "sensitivity"
    consumes = frozenset({
        "results",
        "geometry",
        "wavefront",
        "scene",
        "field",
        "throughput",
    })
    produces = frozenset({"results"})
    cache_key_extras = frozenset({"opd_budget"})
    # mc_seed = None draws the MC seed from context.rng, so the RNG identity
    # enters the cache key (pipeline contract: a stage that reads context.rng
    # declares it).
    uses_rng = True

    class Params(BaseModel):
        """Validated params for the per-separation sensitivity stage."""

        model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

        n_bright_ports: int = PydanticField(default=2, ge=1)
        n_dark_ports: int = PydanticField(default=22, ge=1)
        n_spectro_ports: int = PydanticField(default=0, ge=0)

        separations_mas: tuple[float, ...] = (
            # 70 log-spaced separations matching KILO detection_space_cache.
            0.2, 0.2224, 0.2472, 0.2749, 0.3056, 0.3398, 0.3778, 0.4200,
            0.4670, 0.5192, 0.5772, 0.6417, 0.7135, 0.7933, 0.8820, 0.9806,
            1.0902, 1.2121, 1.3476, 1.4983, 1.6659, 1.8521, 2.0592, 2.2894,
            2.5454, 2.8300, 3.1464, 3.4982, 3.8894, 4.3242, 4.8077, 5.3453,
            5.9429, 6.6074, 7.3462, 8.1675, 9.0807, 10.0960, 11.2249, 12.4799,
            13.8753, 15.4267, 17.1515, 19.0692, 21.2014, 23.5719, 26.2074,
            29.1376, 32.3955, 36.0176, 40.0447, 44.5221, 49.5001, 55.0347,
            61.1881, 68.0294, 75.6358, 84.0926, 93.4949, 103.9485, 115.5709,
            128.4928, 142.8595, 158.8325, 176.5915, 196.3360, 218.2882,
            242.6949, 269.8304, 300.0,
        )
        n_pa_samples: int = PydanticField(default=36, ge=4)
        include_angular_coupling: bool = True
        # RMS line-of-sight pointing/vibration jitter. This applies a simple
        # Gaussian convolution to radial separation-dependent throughput and
        # residual-starlight profiles before performance/background stages
        # consume them. It is a 1-D radial surrogate, not a full image-plane
        # jitter propagation.
        pointing_jitter_rms_mas: float | None = PydanticField(default=None, ge=0.0)

        # Realized-null Monte Carlo. KILO paperv3 uses n_realizations=200
        # across all studies (natural_design.py L1050, sensitivity.py L176,
        # n_optimization.py L195, piston_servo.py L176, wavelength.py L189,
        # verification.py L1580). MC noise drops as sqrt(N): 2000 gives
        # only ~3× tighter CV than 200 at 10× the cost.
        n_mc_realizations: int = PydanticField(default=200, ge=0)
        # Phase 1: KILO ``azimuth_averaged_realized_null_depth`` defaults
        # to 6 azimuths x 200 realizations each (transport.py L1739).
        # Azimuth marginalization pulls in the delay-line-loss imbalance
        # the source sweeps through during an Earth-rotation track.
        n_azimuths: int = PydanticField(default=6, ge=1)
        # When None, falls back to ``n_mc_realizations`` for back-compat.
        # Set explicitly (paperv3 default: 200) to make the per-azimuth
        # realization budget independent of the legacy single-azimuth path.
        # ``0`` is the explicit "skip the MC pass" toggle; negative values
        # used to silently produce an optimistic ideal/no-instability result.
        n_realizations_per_azimuth: int | None = PydanticField(default=None, ge=0)
        mc_seed: int | None = PydanticField(default=0)
        # Scaling factor applied to the per-sub-aperture AO piston RMS
        # before it is passed to ``realized_null_depth_mc``. When the
        # pyramid_wfs piston is overestimated (e.g. the temporal-error
        # Conan formula gives ~10 nm at J=4 Keck where KILO's tuned
        # servo achieves ~4 nm), use 0.4 to scale into KILO's regime.
        # Default 1.0 (no scaling) preserves existing behaviour. Tier 2
        # closed_loop.py fixes drop the σ²_atmos multiplier from the Conan
        # lag; with the corrected upstream AO piston this scale should
        # fall toward 1.0 after Tier 2.4 (servo-corrected per-sub
        # piston) lands.
        ao_piston_scale: float = PydanticField(default=1.0, gt=0.0)
        # Piston residual source for the realized-null MC. ``opd_budget`` uses
        # the upstream fringe_tracking.closed_loop scalar. ``fringe_observability``
        # uses an upstream diagnostics.fringe_observability payload, useful for
        # quadrature-mesh tests where the actual bright-port reconstruction
        # should set the piston floor.
        ao_piston_residual_source: Literal[
            "opd_budget",
            "fringe_observability",
        ] = "opd_budget"
        # Which diagnostics.fringe_observability piston residual to use when
        # ``ao_piston_residual_source='fringe_observability'``. ``auto`` prefers
        # the science-unitary linear Monte Carlo median, then CRLB metrics, then
        # the dedicated cophasing handoff median if present.
        fringe_observability_piston_metric: Literal[
            "auto",
            "linear_monte_carlo_median",
            "linear_monte_carlo_p95",
            "crlb",
            "crlb_truncated",
            "cophasing_handoff_science_median",
            "cophasing_handoff_science_p95",
        ] = "auto"
        # When available, inject the full physical-mode CRLB covariance from
        # diagnostics.fringe_observability rather than an IID scalar piston RMS.
        fringe_observability_piston_covariance: Literal[
            "auto",
            "crlb",
            "disabled",
        ] = "auto"
        # Magnitude model applied to the upstream bright-port covariance.
        # ``scalar_gain`` is the legacy path: divide every mode's variance by
        # ``fringe_observability_predictive_gain_variance``. ``temporal_kalman``
        # uses a one-pole AR(1) Kalman surrogate whose correlation frequency
        # is derived from the Conan/Di Folco differential-piston PSD breaks and
        # whose measurement noise is the bright-port CRLB covariance.
        fringe_observability_predictive_model: Literal[
            "scalar_gain",
            "temporal_kalman",
            "causal_wiener",
        ] = "scalar_gain"
        # Predictive/Kalman servo assumption applied to the diagnostic residual:
        # variance is divided by this gain, so RMS is divided by sqrt(gain).
        # 1.0 uses the instantaneous diagnostic residual as-is.
        fringe_observability_predictive_gain_variance: float = PydanticField(
            default=1.0,
            ge=1.0,
        )
        # Optional RMS floor after predictive filtering, in nm.
        fringe_observability_piston_floor_nm: float = PydanticField(
            default=0.0,
            ge=0.0,
        )
        # Temporal-Kalman options. By default the prior RMS comes from the
        # upstream raw AO piston residual, the sample time comes from the
        # fringe-observability frame_time_s, and the sub-aperture diameter comes
        # from the sensitivity geometry path.
        fringe_observability_temporal_residual_kind: Literal[
            "posterior",
            "one_step_prediction",
        ] = "posterior"
        fringe_observability_temporal_prior_rms_nm: float | None = PydanticField(
            default=None,
            gt=0.0,
        )
        fringe_observability_temporal_sample_time_s: float | None = PydanticField(
            default=None,
            gt=0.0,
        )
        fringe_observability_temporal_wind_speed_m_s: float = PydanticField(
            default=10.0,
            gt=0.0,
        )
        # Scintillation index σ_I residual after the amp servo, per
        # sub-aperture. Passed to realized_null_depth_mc as
        # ``scintillation_index_per_sub`` (KILO transport L1639). Default
        # 0.0 means no amplitude jitter (back-compat). Auto-derived from
        # physics when ``auto_amplitude_servo_residual=True`` (see below);
        # the payload records both open-loop and injected residual values.
        scintillation_index_per_sub: float = PydanticField(default=0.0, ge=0.0)

        # Tier 4.4: IID per-mode residual fiber phase noise (KILO
        # ``FiberConfig.phase_noise_rms_rad`` convention; typical 0.01
        # rad for SMF28 + thermal drift). Passed through to
        # ``realized_null_depth_mc`` as ``fiber_phase_noise_rms_rad``.
        # Default 0.0 keeps the pre-Tier-4 behavior (no fiber noise).
        fiber_phase_noise_rms_rad: float = PydanticField(default=0.0, ge=0.0)

        # When True, derive both ``scintillation_index_per_sub`` AND the
        # variance-weighted f_eff blend from physics, ignoring the
        # manual ``scintillation_index_per_sub`` scalar. σ_I comes from
        # ``nullsim.physics.scintillation.amplitude_servo_residual_sigma_i``;
        # f_eff comes from
        # ``nullsim.physics.systematic_bandwidth.effective_systematic_bandwidth_hz``
        # (the variance-weighted KILO blend) and propagates as
        # ``effective_systematic_bandwidth_hz`` in the payload only if
        # ``effective_systematic_bandwidth_hz_override`` is None.
        # Disabled by default for back-compat; set to True in
        # examples/kilo_keck.toml to replace the manual override stack
        # with KILO physics.
        auto_amplitude_servo_residual: bool = False
        # Select which amplitude term the sensitivity MC injects when
        # ``auto_amplitude_servo_residual=True``. ``closed_loop`` uses the
        # predictive amplitude-servo residual. ``open_loop`` keeps the
        # same Roddier scintillation calculation and photon provenance but
        # injects the uncontrolled sub-aperture σ_I instead, with an
        # effective bandwidth set by the scintillation timescale.
        auto_amplitude_servo_mode: Literal["closed_loop", "open_loop"] = (
            "closed_loop"
        )

        # Maunakea defaults (KILO AtmosphereConfig).
        # ``auto_amp_servo_photon_rate_per_sub_hz`` is the per-sub-
        # aperture photon rate available to the amp WFS measurement.
        # When None and ``auto_amplitude_servo_residual=True``, derive
        # from the detector's bright-port rate divided by n_modes (the
        # bright_rate already includes all upstream throughput losses).
        # Kornilov et al. (2012) Q1 Maunakea measurement: S_2^2 = 0.77e-4
        # m^(7/3) -> sigma_I(5 m, zenith) = 1.3e-3, achromatic (2026-07-13
        # audit; the old 0.041 was ~30x the measured value).
        auto_scintillation_anchor_h5m_zenith: float = PydanticField(
            default=0.0013, gt=0.0,
        )
        auto_scintillation_height_km: float = PydanticField(default=10.0, gt=0.0)
        auto_high_altitude_wind_ms: float = PydanticField(default=35.0, gt=0.0)
        # ``None`` triggers the closed-form photon-limited optimum
        # ``optimize_amplitude_servo_bandwidth`` (KILO_PARITY_PLAN §2.1):
        # f_opt = ((5/3)·P·R)^(3/8), so the right bandwidth ~4 kHz at
        # J=4 and ~380 Hz at J=8 instead of the legacy fixed 5 kHz
        # default that over-runs faint hosts and lifts the residual.
        # Set explicitly for a fixed bandwidth (e.g. legacy 5000.0
        # behavior).
        auto_amp_servo_bandwidth_hz: float | None = PydanticField(
            default=None, gt=0.0,
        )
        auto_amp_predictive_gain_variance: float = PydanticField(default=20.0, ge=1.0)
        auto_amp_servo_bandwidth_min_hz: float = PydanticField(
            default=200.0, gt=0.0,
        )
        auto_amp_servo_bandwidth_max_hz: float = PydanticField(
            default=10_000.0, gt=0.0,
        )
        auto_amp_servo_photon_rate_per_sub_hz: float | None = PydanticField(
            default=None, gt=0.0,
        )
        # Phase 3: KILO ``natural_design.py`` L897 says the amplitude WFS
        # sees the science flux (chip-input rate / n_modes), optionally
        # attenuated by a pickoff fraction. When a physical
        # ``transport.photometric_pickoff`` stage is upstream, that stage
        # supplies both the fraction and the pre-split physical mode count;
        # this scalar remains the fallback for configs that do not carry an
        # explicit field debit.
        amp_wfs_pickoff_fraction: float = PydanticField(default=1.0, gt=0.0, le=1.0)
        # Instruments such as NAYRA can sense amplitude jitter with the
        # simultaneous science-band photon stream, even though this run's
        # science grid covers one primary band. When set, the amp-servo
        # photon rate scales from the current grid to the summed bandpasses.
        simultaneous_science_bands: tuple[str, ...] = ()
        simultaneous_science_band_transmissions: tuple[float, ...] = ()
        # Bands outside the letter table (center, width, zero-point band,
        # relative transmission); pooled with the letters above.
        simultaneous_science_band_specs: tuple[ScienceBandSpec, ...] = ()
        # FALLBACK piston servo bandwidth for the variance-weighted f_eff
        # blend, used only when no upstream fringe_tracking results
        # component publishes f_3db_hz/servo_bandwidth_hz (review
        # 2026-06-10 Issue 2: the blend now reads the FT-published
        # closed-loop bandwidth first).
        auto_f_piston_hz: float = PydanticField(default=100.0, gt=0.0)

        # When True, fold per-band Strehl into the coupling estimate used
        # for the planet field amplitude. The chip-input field already
        # accounts for atmospheric throughput, so this is the *injection*
        # coupling alone.
        apply_strehl_coupling: bool = True

        # When True, apply the 3.5% uncoated-fiber-tip Fresnel reflection
        # loss to the coupling efficiency (KILO ``injection.py:25,72``
        # ``FRESNEL_LOSS = 0.035`` convention). Default False preserves
        # the geometric-overlap-only convention; set True when that physical
        # loss should be included.
        apply_fresnel_injection_loss: bool = False

        # When set, overrides ``effective_null_with_disk`` with a fixed
        # value. Matches KILO's detection_space model where the dark-port
        # null is the calibration-limited floor (kilo/studies/sensitivity.py
        # L155 + L207) and not derived from the chip's own optimized null.
        # The leakage fluctuation ``null_fluctuation_rms`` (null-depth units)
        # comes from the MC and the trim bias regardless of this override;
        # ``null_instability`` is that RMS divided by the effective null in
        # force, so effective null x null_instability is the RMS either way.
        effective_null_override: float | None = PydanticField(default=None, gt=0.0)
        # Residual static OPD bias left by a slow dark-port trim loop. The loop
        # licenses a small bounded value; the leakage cost is charged directly
        # and enters the fluctuation only through its cross term with the
        # random piston.
        null_setpoint_residual_nm: float = PydanticField(default=0.0, ge=0.0)
        # RMS deliberate dark-port trim dither. This is a known modulation, so
        # its leakage is charged to the effective null and enters the
        # fluctuation only through its cross term with the random piston.
        setpoint_dither_rms_nm: float = PydanticField(default=0.0, ge=0.0)
        # Photon-limited auto mode: derive the trim dither amplitude and the
        # held setpoint jointly from this run's detected stellar rate and
        # dark-port floor (physics.fringe_tracking.photon_limited_setpoint_trim:
        # the 1f lock-in signal is ~ A*delta, so delta ~ 1/A and the total
        # leakage has a real optimum). Overrides the two fixed terms above and
        # makes the faint-end trim budget degrade honestly with flux.
        auto_setpoint_trim: bool = False
        trim_loop_bandwidth_hz: float = PydanticField(default=1.0, gt=0.0)
        # Trim DOFs sensed sequentially; None -> n_dark_ports + n_spectro_ports.
        n_trim_modes: int | None = PydanticField(default=None, ge=1)
        # True: one trim actuator set serves both polarization arms and its
        # lock-in pools their photons. False: each arm's chip has its own trim
        # and sees only its own photons. None follows the chip deployment:
        # shared (one chip for every polarization) -> True, per_pol_arm -> False.
        trim_shared_arms: bool | None = None
        # Log-spaced stellar-diameter grid for disk_null_floor_vs_diameter
        # (plus 0 and the scene diameter), read by the survey for other hosts.
        disk_floor_diameter_min_mas: float = PydanticField(default=0.1, gt=0.0)
        disk_floor_diameter_max_mas: float = PydanticField(default=50.0, gt=0.0)
        n_disk_floor_diameters: int = PydanticField(default=24, ge=2)
        # Optional per-port x MKID matched-filter and Rank1DC diagnostics.
        compute_matched_filter_metrics: bool = False
        matched_filter_dark_rate_hz_per_port: float | None = PydanticField(
            default=None, ge=0.0
        )
        matched_filter_separations_mas: tuple[float, ...] = (
            5.9,
            10.0,
            15.0,
            20.0,
            31.0,
            36.9,
        )

        # Optional EXOSIMS-style residual-starlight contrast profile.
        # This represents coronagraph/nuller residual stellar leakage as a
        # radial contrast floor. A single contrast value is a flat floor;
        # multiple values require matching, strictly increasing
        # separations in mas. Table CSVs need a separation_mas-like column
        # and a contrast-like column; edits to table bytes enter the cache
        # key through external_dependencies().
        residual_starlight_separations_mas: tuple[float, ...] = ()
        residual_starlight_contrast: tuple[float, ...] = ()
        residual_starlight_table_path: str | None = None
        residual_starlight_combine_mode: Literal["max", "add", "replace"] = "max"

        # When set, propagates as the f_eff used by the performance
        # stage's systematic-noise term (eps² × leak² × t / (2 f_eff)).
        # When None and ``auto_amplitude_servo_residual=True``, f_eff is
        # computed via the variance-weighted blend from physics. When
        # None and ``auto_amplitude_servo_residual=False``, the
        # performance stage falls back to its own default_servo_bw_hz.
        # KILO's natural_design pipeline computes this via
        # _effective_systematic_bandwidth_hz from σ_φ_piston, σ_I_residual,
        # and the per-J piston/amp servo bandwidths; typical Keck
        # values are 1223 Hz at J=4 and 206 Hz at J=8.
        effective_systematic_bandwidth_hz_override: float | None = PydanticField(
            default=None, gt=0.0,
        )

        @model_validator(mode="after")
        def _validate_residual_starlight_profile(self) -> "DetectionCurve.Params":
            _validate_residual_starlight_inline_params(self)
            if self.disk_floor_diameter_max_mas <= self.disk_floor_diameter_min_mas:
                raise ValueError(
                    "disk_floor_diameter_max_mas must exceed disk_floor_diameter_min_mas."
                )
            if (
                self.fringe_observability_predictive_model == "causal_wiener"
                and self.fringe_observability_temporal_sample_time_s is not None
            ):
                raise ValueError(
                    "fringe_observability_temporal_sample_time_s does not apply to "
                    "causal_wiener: its noise density uses the exposure that "
                    "produced the CRLB. Remove the override."
                )
            return self

    def external_dependencies(self) -> list[ExternalDependency]:
        """Declare residual-starlight profile tables for cache/run hashes."""

        path_str = self.params_model.residual_starlight_table_path
        if path_str is None:
            return []
        path = _resolve_residual_starlight_table_path(
            path_str,
            config_dir=_config_dir_from_context(self.context),
        )
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return [
                ExternalDependency(
                    source="sensitivity.residual_starlight_table",
                    path=path,
                )
            ]
        return [
            ExternalDependency(
                source="sensitivity.residual_starlight_table",
                path=path,
                content_hash=digest,
            )
        ]

    def apply(self, state: SimulationState) -> SimulationState:
        params = self.params_model

        chip_name, chip_payload = _find_chip_unitary_component(state)
        u_stack = np.asarray(chip_payload["u_stack"], dtype=np.complex128)
        chip_wavelengths_um = tuple(float(v) for v in chip_payload["wavelength_grid_um"])
        n_modes = int(chip_payload.get("n_input_modes", chip_payload["n_modes"]))
        n_output_ports = int(chip_payload.get("n_output_ports", u_stack.shape[0]))

        if u_stack.shape[0] != n_output_ports or u_stack.shape[1] != n_modes:
            raise ValueError(
                "sensitivity.detection_curve: chip transfer shape "
                f"{u_stack.shape} does not match n_output_ports="
                f"{n_output_ports}, n_input_modes={n_modes}."
            )
        (
            unitary_stacks,
            unitary_labels,
            unitary_arm_weights,
            chip_deployment_mode,
            input_phase_correction_applied,
        ) = _unitary_stacks_for_detection(
            state=state,
            chip_payload=chip_payload,
            u_stack=u_stack,
        )
        if unitary_stacks.shape[1:] != u_stack.shape:
            raise ValueError(
                "sensitivity.detection_curve: deployed unitary stack shape "
                f"{unitary_stacks.shape[1:]} does not match shared u_stack "
                f"shape {u_stack.shape}."
            )
        # A shared deployment carries every polarization through one chip and
        # one set of fibers: one trim actuator set, and fiber OPD common to the
        # arms. per_pol_arm deploys a separate chip and fiber run per arm.
        arms_share_chip = (
            int(unitary_stacks.shape[0]) > 1 and chip_deployment_mode != "per_pol_arm"
        )
        trim_shared_arms = (
            arms_share_chip
            if params.trim_shared_arms is None
            else bool(params.trim_shared_arms)
        )
        # Every arm must see the same seed so physically common disturbances
        # (atmospheric piston, scintillation) are common draws; with
        # mc_seed = None draw that seed once from the stage-local RNG.
        mc_seed = (
            int(params.mc_seed)
            if params.mc_seed is not None
            else int(self.context.rng.integers(0, 2**32))
        )
        wavelengths_m = np.asarray(chip_wavelengths_um, dtype=np.float64) * 1.0e-6
        n_ports = (
            int(params.n_bright_ports)
            + int(params.n_dark_ports)
            + int(params.n_spectro_ports)
        )
        if n_ports != n_output_ports:
            raise ValueError(
                "sensitivity.detection_curve requires "
                "n_bright_ports + n_dark_ports + n_spectro_ports == chip output ports "
                f"(got {params.n_bright_ports} + {params.n_dark_ports} + "
                f"{params.n_spectro_ports} != {n_output_ports})."
            )

        if state.geometry.area_m2 is None or state.geometry.diameter_m is None:
            raise ValueError(
                "sensitivity.detection_curve: geometry.area_m2 and "
                "geometry.diameter_m are required."
            )
        n_apertures = state.geometry.n_apertures or 1
        # Pull pupil_template from the upstream pyramid_wfs component so
        # the packed-d_sub matches what the chip optimizer used. Falls
        # back to None (and the naive D/sqrt(n_sub) formula) when no AO
        # stage ran (e.g. space configs).
        pupil_template: str | None = None
        ao_payload = state.wavefront.components.get("ao_residual")
        if isinstance(ao_payload, dict):
            pupil_template_raw = ao_payload.get("pupil_template")
            if isinstance(pupil_template_raw, str):
                pupil_template = pupil_template_raw
        pupil_modes_mode_area_m2, pupil_modes_mode_diameter_m = (
            _pupil_modes_mode_area_and_diameter_m(state)
        )
        sub_areas_m2, sub_diameters_m = _split_apertures_to_modes(
            n_apertures=n_apertures,
            n_modes=n_modes,
            full_aperture_area_m2=float(state.geometry.area_m2),
            full_aperture_diameter_m=float(state.geometry.diameter_m),
            pupil_template=pupil_template,
            mode_diameter_m=pupil_modes_mode_diameter_m,
            mode_area_m2=pupil_modes_mode_area_m2,
        )

        positions = state.geometry.aperture_positions_pupil_m
        if positions is None:
            raise ValueError(
                "sensitivity.detection_curve: geometry.aperture_positions_pupil_m "
                "is required (the chip kernel-null needs per-mode positions)."
            )
        positions_m = np.asarray(positions, dtype=np.float64)
        if positions_m.shape != (n_modes, 2):
            raise ValueError(
                "sensitivity.detection_curve: aperture_positions_pupil_m has "
                f"shape {positions_m.shape}; expected ({n_modes}, 2)."
            )
        # Project onto the sky plane for off-zenith pointing so the planet
        # phase rows (2*pi/lambda * (x*alpha + y*beta)) foreshorten
        # correctly. With published per-mode origins only the
        # inter-telescope baseline foreshortens; pupil-mounted sub-aperture
        # offsets track the target (review 2026-06-10 Issue 20).
        positions_m = project_aperture_positions_for_pointing(
            positions_m,
            altitude_deg=state.scene.altitude_deg,
            azimuth_deg=state.scene.azimuth_deg,
            aperture_origins_m=mode_origin_positions_m(state.geometry, n_modes),
        )

        # Phase 4: read the central obstruction from the upstream
        # telescope diagnostic so the planet-leg coupling matches the
        # stellar-leg coupling that injection.ideal already applies
        # (KILO unifies these). Pre-Phase-4 this was hardcoded 0.0,
        # which made the planet coupling inconsistent with the stellar
        # one for any obstructed primary (Keck epsilon = 0.24).
        obstruction_ratio = _central_obstruction_ratio(state, default=0.0)
        coupling_per_sub, coupling_source = _coupling_per_sub_from_state(
            state=state,
            params=params,
            n_modes=n_modes,
            obstruction_ratio=obstruction_ratio,
        )

        dark_indices = np.arange(
            params.n_bright_ports,
            params.n_bright_ports + params.n_dark_ports,
            dtype=np.intp,
        )

        separations_mas = np.asarray(params.separations_mas, dtype=np.float64)
        separations_rad = separations_mas * _RAD_PER_MAS
        pointing_jitter_rms_mas, pointing_jitter_source = (
            _resolve_pointing_jitter_rms_mas(
                state=state,
                params=params,
            )
        )
        phase_ref_design_index = (
            int(chip_payload.get(
                "phase_reference_wavelength_index",
                np.argmin(np.abs(wavelengths_m - float(chip_payload["wl_design_um"]) * 1e-6)),
            ))
            if input_phase_correction_applied
            else None
        )
        n_delay_apertures = int(state.geometry.aperture_positions_enu_m.shape[0]) if (
            state.geometry.aperture_positions_enu_m is not None
        ) else n_modes
        planet_transport_scales = _planet_input_transport_scales(
            state=state,
            n_azimuths=int(params.n_azimuths),
            n_modes=n_modes,
            n_wl=len(wavelengths_m),
            n_apertures=n_delay_apertures,
            design_index=phase_ref_design_index,
        )
        # One set of photon weights for every band average: realized null,
        # its fluctuation, planet throughput, disk floor, residual starlight.
        wavelength_weights, wavelength_weights_source = _photon_wavelength_weights(
            state,
            np.asarray(chip_wavelengths_um, dtype=np.float64),
        )
        (
            piston_temporal_subaperture_diameter_m,
            piston_temporal_subaperture_diameter_source,
        ) = _piston_temporal_subaperture_diameter_m(
            state=state,
            fallback_subaperture_diameter_m=float(sub_diameters_m[0]),
        )

        # AO-realized null Monte Carlo on the chip
        (
            sigma_OPD_m,
            piston_covariance_m2,
            piston_residual_diagnostics,
        ) = _resolve_piston_rms_per_sub_m(
            state=state,
            params=params,
            stage_name=self.type_name,
            n_chip_modes=int(unitary_stacks[0].shape[1]),
            subaperture_diameter_m=piston_temporal_subaperture_diameter_m,
        )
        if "fringe_observability_temporal_subaperture_diameter_m" in (
            piston_residual_diagnostics
        ):
            piston_residual_diagnostics[
                "fringe_observability_temporal_subaperture_diameter_source"
            ] = piston_temporal_subaperture_diameter_source
        mode_group_indices: NDArray[np.intp] | None = None
        mode_group_source: str | None = None
        split_indices = splitter_physical_indices(state, unitary_stacks[0].shape[1])
        if split_indices is not None:
            mode_group_indices, mode_group_source = split_indices
        static_field_factors, static_field_factor_sources = _static_field_factors(
            state=state,
            n_arms=int(unitary_stacks.shape[0]),
            n_wl=len(wavelengths_m),
            n_chip_modes=n_modes,
            mode_group_indices=mode_group_indices,
            design_index=phase_ref_design_index,
        )
        # Grating coupler alignment jitter (injection.grating_coupler): a
        # log-field basis per arm on the chip inputs, drawn in the realized
        # null MC and replayed by the characterization stages.
        grating_jitter = _field_jitter_basis(
            state=state,
            n_arms=int(unitary_stacks.shape[0]),
            n_wl=len(wavelengths_m),
            n_chip_modes=n_modes,
            mode_group_indices=mode_group_indices,
        )
        if static_field_factors is None:
            planet_scales_per_arm: tuple[NDArray[np.complex128] | None, ...] = (
                (planet_transport_scales,) * int(unitary_stacks.shape[0])
            )
        else:
            delay_scales = (
                np.ones((1, len(wavelengths_m), n_modes), dtype=np.complex128)
                if planet_transport_scales is None
                else planet_transport_scales
            )
            planet_scales_per_arm = tuple(
                delay_scales * arm_factor[np.newaxis] for arm_factor in static_field_factors
            )
        subaperture_shape = subaperture_shape_from_state(state)
        sector_bisector_angles_rad = sector_bisector_angles_from_state(state, n_modes)
        n_pol_arms = int(unitary_stacks.shape[0])
        piston = _assemble_piston_covariances(
            state=state,
            sigma_opd_m=sigma_OPD_m,
            piston_covariance_m2=piston_covariance_m2,
            piston_residual_diagnostics=piston_residual_diagnostics,
            ao_piston_scale=float(params.ao_piston_scale),
            n_pol_arms=n_pol_arms,
            arms_share_chip=arms_share_chip,
            n_chip_modes=n_modes,
            stage_name=self.type_name,
        )
        fiber_leg = piston.fiber_leg
        fiber_in_covariance = piston.fiber_in_covariance
        shared_piston_covariance_m2 = piston.shared
        arm_local_fiber_covariance_m2 = piston.arm_local
        arm_local_fiber_cov_per_arm = piston.arm_local_per_arm
        arm_local_fiber_cov_joint = piston.arm_local_joint
        total_piston_opd_cov_joint = piston.total_joint
        total_piston_cov_per_arm = piston.total_per_arm
        total_per_arm_piston_covariance_m2 = piston.total_per_arm_mean

        # The planet sees the same piston as the star (review 2026-11-07
        # row 36): average its dark power over each arm's piston covariance.
        mode_piston_covariance_m2_per_arm = tuple(
            _mode_piston_covariance_m2(
                sigma_opd_m=sigma_OPD_m,
                covariance_m2=arm_total_cov,
                mode_group_indices=mode_group_indices,
                n_modes=n_modes,
            )
            for arm_total_cov in total_piston_cov_per_arm
        )
        mode_piston_covariance_m2 = mode_piston_covariance_m2_per_arm[0]

        sector_design_wavelength_m = sector_coupling_design_wavelength_m(state)
        arm_wl_weights_det = _resolve_arm_wl_weights(
            state, wavelength_weights, unitary_arm_weights, n_pol_arms,
        )
        arm_weight_totals = np.sum(arm_wl_weights_det, axis=1)
        arm_cond_wl_weights = tuple(
            (
                arm_wl_weights_det[a] / float(arm_weight_totals[a])
                if float(arm_weight_totals[a]) > 0.0
                else wavelength_weights
            )
            for a in range(n_pol_arms)
        )

        def planet_throughput_per_arm(seps_rad: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.stack(
                [
                    compute_planet_throughput_vs_separation(
                        u_stack=arm_stack,
                        wavelengths_m=wavelengths_m,
                        positions_m=positions_m,
                        dark_indices=dark_indices,
                        coupling_per_sub=coupling_per_sub,
                        sub_areas_m2=sub_areas_m2,
                        sub_diameters_m=(
                            sub_diameters_m if params.include_angular_coupling else None
                        ),
                        separations_rad=seps_rad,
                        n_pa_samples=params.n_pa_samples,
                        input_transport_scales=arm_scales,
                        wavelength_weights=arm_w_wl,
                        piston_covariance_m2=arm_mode_cov,
                        fiber_phase_noise_rms_rad=float(params.fiber_phase_noise_rms_rad),
                        mode_group_indices=mode_group_indices,
                        subaperture_shape=subaperture_shape,
                        sector_bisector_angles_rad=sector_bisector_angles_rad,
                        sector_design_wavelength_m=sector_design_wavelength_m,
                        acceptance=mode_acceptance_from_state(state),
                    )
                    for arm_stack, arm_scales, arm_mode_cov, arm_w_wl in zip(
                        unitary_stacks,
                        planet_scales_per_arm,
                        mode_piston_covariance_m2_per_arm,
                        arm_cond_wl_weights,
                        strict=True,
                    )
                ],
                axis=0,
            )

        throughput_per_arm_before_pointing_jitter = planet_throughput_per_arm(
            separations_rad
        )
        throughput_per_arm = _angular_jitter_convolve_profile(
            throughput_per_arm_before_pointing_jitter,
            separations_mas=separations_mas,
            sigma_mas=pointing_jitter_rms_mas,
        )
        throughputs = np.average(
            throughput_per_arm,
            axis=0,
            weights=arm_weight_totals,
        )

        # Tier 2.3b/2.5b: optionally derive σ_I and f_eff from physics
        # instead of using the manual scalar / override.
        sigma_I_per_sub, amp_servo_diagnostics = _resolve_scintillation_index(
            state=state,
            params=params,
            wavelength_m=float(wavelengths_m[len(wavelengths_m) // 2]),
            sub_diameter_m=float(sub_diameters_m[0]),
        )
        stellar_field = stellar_input_field(coupling_per_sub, sub_areas_m2)
        per_az_field = _per_azimuth_stellar_fields(
            state=state,
            base_field=stellar_field,
            n_azimuths=int(params.n_azimuths),
            n_apertures=n_delay_apertures,
            design_index=phase_ref_design_index,
        )
        if static_field_factors is None:
            stellar_fields_per_arm = (per_az_field,) * int(unitary_stacks.shape[0])
        else:
            per_az_field_wl = (
                per_az_field
                if per_az_field.ndim == 3
                else np.broadcast_to(
                    per_az_field[:, np.newaxis, :],
                    (per_az_field.shape[0], len(wavelengths_m), n_modes),
                )
            )
            stellar_fields_per_arm = tuple(
                per_az_field_wl * arm_factor[np.newaxis] for arm_factor in static_field_factors
            )
        # Phase 1 (KILO transport.py L1739): n_realizations_per_azimuth
        # is the per-azimuth budget; if unset, the back-compat alias
        # n_mc_realizations is divided across the n_azimuths slots so
        # the total sample count stays comparable to the pre-Phase-1
        # single-azimuth result.
        if params.n_realizations_per_azimuth is not None:
            n_per_az = int(params.n_realizations_per_azimuth)
        else:
            n_per_az = max(
                int(params.n_mc_realizations) // int(params.n_azimuths), 1
            )
        bright_indices = np.arange(int(params.n_bright_ports), dtype=np.intp)
        has_mc_perturbation = (
            sigma_OPD_m > 0.0
            or total_per_arm_piston_covariance_m2 is not None
            or np.any(np.asarray(sigma_I_per_sub, dtype=np.float64) > 0.0)
            or float(params.fiber_phase_noise_rms_rad) > 0.0
            or grating_jitter is not None
        )
        # One jitter stream for every arm: both PBS arms sit behind the same
        # sub-aperture, so they see the same sky tilt.
        grating_jitter_seed = mc_seed + 3_000_017
        mc_kwargs: dict[str, Any] = {
            "dark_indices": dark_indices,
            "bright_indices": bright_indices,
            "ao_piston_opd_rms_per_sub_m": sigma_OPD_m,
            "ao_piston_opd_covariance_m2": shared_piston_covariance_m2,
            "arm_local_piston_covariance_m2": arm_local_fiber_covariance_m2,
            "wavelengths_m": wavelengths_m,
            "n_realizations_per_azimuth": n_per_az,
            "seed": mc_seed,
            "scintillation_index_per_sub": sigma_I_per_sub,
            "mode_group_indices": mode_group_indices,
            "fiber_phase_noise_rms_rad": float(params.fiber_phase_noise_rms_rad),
            "wavelength_weights": wavelength_weights,
            "return_dark_fields": True,
            "return_per_port_power": bool(params.compute_matched_filter_metrics),
        }
        if grating_jitter is not None:
            mc_kwargs["field_jitter_seed"] = grating_jitter_seed

        # Arm-local streams: one per physical fiber set (a shared chip's arms
        # ride one set; per-arm chips have their own). Shared draws (piston,
        # scintillation) use mc_seed in every arm; joint multi-arm OPD draws
        # use mc_joint_seed. Published so downstream stages can reproduce them.
        mc_arm_local_seeds = tuple(
            mc_seed + 1_000_003 * ((0 if arms_share_chip else arm_idx) + 1)
            for arm_idx in range(int(unitary_stacks.shape[0]))
        )
        # Prime offset distinct from the arm-local streams.
        mc_joint_seed = mc_seed + 7_919_003

        def run_mc(**overrides: Any) -> tuple[tuple[RealizedNullResult, ...], RealizedNullResult]:
            n_arms_mc = int(unitary_stacks.shape[0])
            per_arm_list: list[RealizedNullResult] = []
            has_explicit_shared = (
                "ao_piston_opd_covariance_m2" in overrides
                or "ao_piston_opd_rms_per_sub_m" in overrides
            )
            has_explicit_arm_cov = (
                "arm_local_piston_covariance_m2" in overrides
                or "arm_local_piston_draws_m" in overrides
            )
            n_per_az_mc = int(overrides.get("n_realizations_per_azimuth", n_per_az))
            include_common_local_cross = bool(
                overrides.pop("include_common_local_cross", True)
            )
            use_total_joint = (
                include_common_local_cross
                and not has_explicit_shared
                and not has_explicit_arm_cov
                and total_piston_opd_cov_joint is not None
                and n_per_az_mc > 0
            )
            joint_arm_draws: NDArray[np.float64] | None = None
            n_phys_joint = 0
            if use_total_joint and total_piston_opd_cov_joint is not None:
                f0_mc = np.asarray(stellar_fields_per_arm[0])
                n_az_mc = int(f0_mc.shape[0]) if f0_mc.ndim in (2, 3) else 1
                n_phys_joint = int(total_piston_opd_cov_joint.shape[0]) // n_arms_mc
                joint_seed = mc_joint_seed
                joint_arm_draws = draw_correlated_opd_realizations(
                    total_piston_opd_cov_joint,
                    n_azimuths=n_az_mc,
                    n_per_az=n_per_az_mc,
                    seed=joint_seed,
                )
            elif (
                not has_explicit_arm_cov
                and arm_local_fiber_cov_joint is not None
                and n_arms_mc > 1
                and n_per_az_mc > 0
            ):
                f0_mc = np.asarray(stellar_fields_per_arm[0])
                n_az_mc = int(f0_mc.shape[0]) if f0_mc.ndim in (2, 3) else 1
                n_phys_joint = int(arm_local_fiber_cov_joint.shape[0]) // n_arms_mc
                joint_seed = mc_joint_seed
                joint_arm_draws = draw_correlated_opd_realizations(
                    arm_local_fiber_cov_joint,
                    n_azimuths=n_az_mc,
                    n_per_az=n_per_az_mc,
                    seed=joint_seed,
                )
            for arm_idx, (arm_stack, arm_field) in enumerate(
                zip(unitary_stacks, stellar_fields_per_arm, strict=True)
            ):
                call_kwargs = {**mc_kwargs, **overrides}
                if grating_jitter is not None and "field_jitter_log_basis" not in overrides:
                    call_kwargs["field_jitter_log_basis"] = grating_jitter[0][arm_idx]
                    call_kwargs["field_jitter_log_hessian"] = grating_jitter[1][arm_idx]
                if "wavelength_weights" not in overrides:
                    call_kwargs["wavelength_weights"] = arm_cond_wl_weights[arm_idx]
                if not has_explicit_arm_cov:
                    if joint_arm_draws is not None:
                        if use_total_joint:
                            call_kwargs["ao_piston_opd_covariance_m2"] = None
                            call_kwargs["ao_piston_opd_rms_per_sub_m"] = 0.0
                        call_kwargs["arm_local_piston_covariance_m2"] = None
                        call_kwargs["arm_local_piston_draws_m"] = joint_arm_draws[
                            :,
                            :,
                            arm_idx * n_phys_joint : (arm_idx + 1) * n_phys_joint,
                        ]
                    else:
                        call_kwargs["arm_local_piston_covariance_m2"] = (
                            arm_local_fiber_cov_per_arm[arm_idx]
                        )
                if (
                    n_arms_mc > 1
                    or call_kwargs.get("arm_local_piston_covariance_m2") is not None
                ):
                    call_kwargs["arm_local_seed"] = mc_arm_local_seeds[arm_idx]
                per_arm_list.append(
                    realized_null_depth_mc(
                        u_stack=arm_stack,
                        stellar_field=arm_field,
                        **call_kwargs,
                    )
                )
            per_arm = tuple(per_arm_list)
            return per_arm, _combine_realized_null_results(
                per_arm,
                arm_weight_totals,
                wavelength_weights,
                arm_wl_weights=(
                    None if "wavelength_weights" in overrides else arm_wl_weights_det
                ),
            )

        run_realized_mc = n_per_az > 0 and has_mc_perturbation
        if run_realized_mc:
            mc_per_arm, mc = run_mc()
        else:
            mc_per_arm = tuple(
                _ideal_realized_null_for_stack(
                    u_stack=arm_stack,
                    stellar_field=arm_field,
                    dark_indices=dark_indices,
                    bright_indices=bright_indices,
                    wavelength_weights=arm_w_wl,
                    return_per_port_power=bool(params.compute_matched_filter_metrics),
                )
                for arm_stack, arm_field, arm_w_wl in zip(
                    unitary_stacks,
                    stellar_fields_per_arm,
                    arm_cond_wl_weights,
                    strict=True,
                )
            )
            mc = _combine_realized_null_results(
                mc_per_arm,
                arm_weight_totals,
                wavelength_weights,
                arm_wl_weights=arm_wl_weights_det,
            )

        # Grating coupler jitter as its own budget line: the first-order mean
        # dark-port leak, photon weighted over arms and bins, and the realized
        # null with the jitter switched off.
        grating_jitter_payload: dict[str, Any] = {}
        if grating_jitter is not None:
            jitter_leak_arm_wl = np.stack(
                [
                    field_jitter_first_order_leak(
                        u_stack=arm_stack,
                        stellar_field=arm_field,
                        dark_indices=dark_indices,
                        field_jitter_log_basis=grating_jitter[0][arm_idx],
                        mode_group_indices=mode_group_indices,
                    ).sum(axis=0)
                    for arm_idx, (arm_stack, arm_field) in enumerate(
                        zip(unitary_stacks, stellar_fields_per_arm, strict=True)
                    )
                ]
            )
            joint_w = np.asarray(arm_wl_weights_det, dtype=np.float64)
            grating_jitter_payload = {
                "grating_jitter_log_basis_per_arm": grating_jitter[0],
                "grating_jitter_log_hessian_per_arm": grating_jitter[1],
                "grating_jitter_seed": int(grating_jitter_seed),
                "grating_jitter_source": grating_jitter[2],
                "grating_jitter_null_first_order": float(
                    np.sum(joint_w * jitter_leak_arm_wl) / np.sum(joint_w)
                ),
                "grating_jitter_null_first_order_per_arm_wavelength": jitter_leak_arm_wl,
                "realized_null_depth_without_grating_jitter": (
                    float(run_mc(field_jitter_log_basis=None)[1].mean_null_depth)
                    if run_realized_mc
                    else float(mc.mean_null_depth)
                ),
            }

        # Stellar disk: the realized null already holds the on-axis T(0), so
        # only the resolved-disk excess <T(r) - T(0)> is added (review
        # 2026-11-07 Issue 17). T is evaluated on its own quadrature nodes
        # inside the stellar radius. With pointing jitter the disk sees the
        # smoothed T, while T(0) stays the unsmoothed value the MC contains,
        # so the jitter leakage of the star is kept.
        stellar_diameter_rad = 0.0
        if state.scene.star_angular_diameter_mas is not None:
            stellar_diameter_rad = float(state.scene.star_angular_diameter_mas) * _RAD_PER_MAS
        if pointing_jitter_rms_mas > 0.0:
            jitter_mas = float(pointing_jitter_rms_mas)

            def disk_throughput_per_arm(r_rad: NDArray[np.float64]) -> NDArray[np.float64]:
                r_mas = np.asarray(r_rad, dtype=np.float64) / _RAD_PER_MAS
                grid_mas = np.unique(np.concatenate([
                    r_mas,
                    np.arange(0.0, float(np.max(r_mas)) + 6.0 * jitter_mas, jitter_mas / 8.0),
                ]))
                raw_per_arm = planet_throughput_per_arm(grid_mas * _RAD_PER_MAS)
                smoothed_per_arm = _angular_jitter_convolve_profile(
                    raw_per_arm,
                    separations_mas=grid_mas,
                    sigma_mas=jitter_mas,
                )
                return np.stack(
                    [
                        np.interp(r_mas, grid_mas, smoothed_per_arm[arm_i])
                        for arm_i in range(raw_per_arm.shape[0])
                    ],
                    axis=0,
                )

            on_axis_per_arm: NDArray[np.float64] | None = planet_throughput_per_arm(
                np.zeros(1, dtype=np.float64)
            )[:, 0]
        else:
            disk_throughput_per_arm = planet_throughput_per_arm
            on_axis_per_arm = None

        disk_baseline_max_m = float(np.max(np.hypot(
            positions_m[:, np.newaxis, 0] - positions_m[np.newaxis, :, 0],
            positions_m[:, np.newaxis, 1] - positions_m[np.newaxis, :, 1],
        )))
        disk_wavelength_min_m = float(np.min(wavelengths_m))

        def disk_nodes(
            diameter_rad: float,
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            if diameter_rad <= 0.0:
                return np.zeros(1, dtype=np.float64), np.ones(1, dtype=np.float64)
            # 16 Gauss-Legendre nodes until the disk spans several fringe
            # periods of the longest baseline, then about three nodes per
            # radial period (the matched-filter disk rule). On the KILO
            # geometry 16 nodes err by 2e-3 at 50 mas and this rule by 1e-11;
            # the rule leaves 16 below ~23 mas there. PA sampling is already
            # Nyquist-adaptive in compute_planet_throughput_vs_separation.
            x_max = math.pi * disk_baseline_max_m * diameter_rad / disk_wavelength_min_m
            n_nodes = max(16, int(math.ceil(1.5 * x_max / math.pi)) + 4)
            return disk_radial_quadrature(diameter_rad, n_nodes)

        def disk_floors_per_arm(
            diameters_rad: Sequence[float],
        ) -> list[NDArray[np.float64]]:
            """Per-arm disk excess <T(r)> - T(0) for each stellar diameter.

            Without jitter T is pointwise in r, so all diameters share one
            throughput evaluation. With jitter the smoothing grid depends on
            the largest radius, so each diameter gets its own evaluation, the
            one the stage would run for a star of that diameter.
            """

            nodes = [disk_nodes(float(d)) for d in diameters_rad]
            if on_axis_per_arm is None:
                t_all = disk_throughput_per_arm(
                    np.concatenate([[0.0], *(r for r, _ in nodes)])
                )
                t_segments: list[NDArray[np.float64]] = []
                start = 1
                for r_nodes, _ in nodes:
                    t_segments.append(t_all[:, start : start + r_nodes.size])
                    start += r_nodes.size
                t0 = t_all[:, 0]
            else:
                t_segments = [
                    disk_throughput_per_arm(np.concatenate(([0.0], r_nodes)))[:, 1:]
                    for r_nodes, _ in nodes
                ]
                t0 = on_axis_per_arm
            return [
                np.array([
                    float(w_nodes @ t_seg[arm_i]) - float(t0[arm_i])
                    for arm_i in range(t_seg.shape[0])
                ])
                for t_seg, (_, w_nodes) in zip(t_segments, nodes, strict=True)
            ]

        disk_floor_per_arm = tuple(
            float(v) for v in disk_floors_per_arm([stellar_diameter_rad])[0]
        )
        disk_floor = float(
            np.sum(arm_weight_totals * np.asarray(disk_floor_per_arm, dtype=np.float64))
        )
        # The same floor for other stellar diameters, on this deployed chip
        # (tuned for the scene star; the retune is not repeated per diameter).
        scene_diameter_mas = (
            float(state.scene.star_angular_diameter_mas)
            if state.scene.star_angular_diameter_mas is not None
            else 0.0
        )
        disk_floor_diameters_mas = np.unique(np.concatenate([
            [0.0, scene_diameter_mas],
            np.logspace(
                math.log10(params.disk_floor_diameter_min_mas),
                math.log10(params.disk_floor_diameter_max_mas),
                params.n_disk_floor_diameters,
            ),
        ]))
        scene_diameter_index = int(
            np.flatnonzero(disk_floor_diameters_mas == scene_diameter_mas)[0]
        )
        other_diameters = np.delete(disk_floor_diameters_mas, scene_diameter_index)
        disk_null_floor_vs_diameter = np.insert(
            np.array([
                float(np.sum(arm_weight_totals * per_arm))
                for per_arm in disk_floors_per_arm(other_diameters * _RAD_PER_MAS)
            ]),
            scene_diameter_index,
            disk_floor,
        )
        wavelength_center_m = float(wavelengths_m[len(wavelengths_m) // 2])
        base_effective_null = float(mc.mean_null_depth) + float(disk_floor)

        # When ``effective_null_override`` is set, replace only the AO-MC +
        # disk-floor base null with the supplied calibration-limited floor.
        # Residual-starlight profiles are applied below on top of this base
        # using their configured combine mode.
        if params.effective_null_override is not None:
            base_effective_null = float(params.effective_null_override)
            effective_null_scalar_source = "effective_null_override"
        else:
            effective_null_scalar_source = "chip_disk_scalar"

        n_pol_trim_arms = max(int(unitary_stacks.shape[0]), 1)
        if params.auto_setpoint_trim:
            trim_stellar_rate_hz, _ = _detector_stellar_and_static_leakage_rates_hz(
                state
            )
            if trim_stellar_rate_hz is None or trim_stellar_rate_hz <= 0.0:
                raise ValueError(
                    "sensitivity.detection_curve auto_setpoint_trim needs an "
                    "upstream detector.* component for the stellar rate; add a "
                    "detector stage or set auto_setpoint_trim = false."
                )
            n_trim_modes = (
                int(params.n_trim_modes)
                if params.n_trim_modes is not None
                else int(params.n_dark_ports) + int(params.n_spectro_ports)
            )
            # The 1f lock-in fights shot noise from EVERYTHING on the dark
            # ports: the pre-trim stellar floor, the sky background, and
            # the trim's own added leakage. For independent dual-pol chip
            # trims solve each arm with its own stellar flux weight and
            # arm leakage floor; for shared actuators pool photons across arms.
            bg_per_dark_arm_hz = _staged_background_rate_hz_per_dark_port(state)
            if trim_shared_arms or n_pol_trim_arms == 1:
                trim_budget = _solve_trim_fixed_point(
                    stellar_rate_hz=float(trim_stellar_rate_hz),
                    base_floor_null=float(base_effective_null),
                    bg_trim_hz=bg_per_dark_arm_hz * float(n_pol_trim_arms),
                    n_trim_modes=n_trim_modes,
                    trim_loop_bandwidth_hz=float(params.trim_loop_bandwidth_hz),
                    wavelength_center_m=wavelength_center_m,
                )
                null_setpoint_leakage = float(trim_budget.bias_leakage)
                setpoint_dither_leakage = float(trim_budget.dither_leakage)
                bias_tot_shared = null_setpoint_leakage + setpoint_dither_leakage
                if n_pol_trim_arms > 1 and all(
                    r.bias_dark_response is not None for r in mc_per_arm
                ):
                    d_arms = [
                        float(
                            np.mean(
                                np.einsum(
                                    "w,awdm->a",
                                    arm_w_wl,
                                    np.abs(np.asarray(r.bias_dark_response, dtype=np.complex128)) ** 2,
                                )
                            )
                        )
                        for r, arm_w_wl in zip(mc_per_arm, arm_cond_wl_weights, strict=True)
                    ]
                    d_weighted = float(
                        sum(
                            float(w) * d_a
                            for w, d_a in zip(arm_weight_totals, d_arms, strict=True)
                        )
                    )
                    if d_weighted > 0.0:
                        bias_leakage_per_arm = tuple(
                            bias_tot_shared * d_a / d_weighted for d_a in d_arms
                        )
                    else:
                        bias_leakage_per_arm = (bias_tot_shared,) * n_pol_trim_arms
                else:
                    bias_leakage_per_arm = (bias_tot_shared,) * n_pol_trim_arms
                setpoint_residual_nm_out = float(
                    math.sqrt(n_trim_modes) * trim_budget.setpoint_residual_nm_per_mode
                )
                setpoint_dither_rms_nm_out = float(trim_budget.dither_rms_nm)
            else:
                arm_trim_budgets = []
                for arm_idx in range(n_pol_trim_arms):
                    arm_w = float(arm_weight_totals[arm_idx])
                    arm_rate_hz = max(float(trim_stellar_rate_hz) * arm_w, 1.0e-30)
                    arm_floor = (
                        float(params.effective_null_override)
                        if params.effective_null_override is not None
                        else float(mc_per_arm[arm_idx].mean_null_depth)
                        + float(disk_floor_per_arm[arm_idx])
                    )
                    arm_trim_budgets.append(
                        _solve_trim_fixed_point(
                            stellar_rate_hz=arm_rate_hz,
                            base_floor_null=arm_floor,
                            bg_trim_hz=bg_per_dark_arm_hz,
                            n_trim_modes=n_trim_modes,
                            trim_loop_bandwidth_hz=float(params.trim_loop_bandwidth_hz),
                            wavelength_center_m=wavelength_center_m,
                        )
                    )
                null_setpoint_leakage = float(sum(
                    float(w) * float(b.bias_leakage)
                    for w, b in zip(arm_weight_totals, arm_trim_budgets, strict=True)
                ))
                setpoint_dither_leakage = float(sum(
                    float(w) * float(b.dither_leakage)
                    for w, b in zip(arm_weight_totals, arm_trim_budgets, strict=True)
                ))
                bias_leakage_per_arm = tuple(
                    float(b.bias_leakage) + float(b.dither_leakage)
                    for b in arm_trim_budgets
                )
                setpoint_residual_nm_out = math.sqrt(sum(
                    float(w) * (math.sqrt(n_trim_modes) * float(b.setpoint_residual_nm_per_mode)) ** 2
                    for w, b in zip(arm_weight_totals, arm_trim_budgets, strict=True)
                ))
                setpoint_dither_rms_nm_out = math.sqrt(sum(
                    float(w) * float(b.dither_rms_nm) ** 2
                    for w, b in zip(arm_weight_totals, arm_trim_budgets, strict=True)
                ))
        else:
            n_trim_modes = None
            null_setpoint_leakage = _opd_leakage_fraction(
                float(params.null_setpoint_residual_nm),
                wavelength_center_m,
            )
            setpoint_dither_leakage = _opd_leakage_fraction(
                float(params.setpoint_dither_rms_nm),
                wavelength_center_m,
            )
            bias_leakage_per_arm = (
                (float(null_setpoint_leakage) + float(setpoint_dither_leakage),)
                * n_pol_trim_arms
            )
            setpoint_residual_nm_out = float(params.null_setpoint_residual_nm)
            setpoint_dither_rms_nm_out = float(params.setpoint_dither_rms_nm)

        effective_null = (
            base_effective_null
            + null_setpoint_leakage
            + setpoint_dither_leakage
        )
        effective_null_before_residual_starlight = float(effective_null)
        (
            residual_starlight_profile_before_pointing_jitter,
            residual_starlight_diagnostics,
        ) = _residual_starlight_profile_for_grid(
            params=params,
            separations_mas=separations_mas,
            wavelength_grid_um=np.asarray(chip_wavelengths_um, dtype=np.float64),
            wavelength_weights=wavelength_weights,
            config_dir=_config_dir_from_context(self.context),
        )
        residual_starlight_profile = _angular_jitter_convolve_profile(
            residual_starlight_profile_before_pointing_jitter,
            separations_mas=separations_mas,
            sigma_mas=pointing_jitter_rms_mas,
        )
        residual_surface_before_pointing_jitter = (
            residual_starlight_diagnostics.get("contrast_by_wavelength")
        )
        if residual_surface_before_pointing_jitter is None:
            residual_surface = None
        else:
            surface_before = np.asarray(
                residual_surface_before_pointing_jitter,
                dtype=np.float64,
            )
            residual_surface = _angular_jitter_convolve_profile(
                surface_before.T,
                separations_mas=separations_mas,
                sigma_mas=pointing_jitter_rms_mas,
            ).T
        # The effective floor the setpoint trim and dither are not in, under
        # the same residual-starlight rule: what the characterization stages
        # remove when the spectrograph port solves a trim of its own.
        effective_null_without_setpoint_trim = float(base_effective_null)
        if residual_starlight_diagnostics["applied"]:
            effective_null_by_separation = _apply_residual_starlight_to_effective_null(
                base_effective_null=effective_null_before_residual_starlight,
                residual_profile=residual_starlight_profile,
                combine_mode=params.residual_starlight_combine_mode,
            )
            effective_null, effective_null_scalar_source = (
                _effective_null_scalar_from_curve(
                    effective_null_curve=effective_null_by_separation,
                    separations_mas=separations_mas,
                    scene_planet_separation_mas=state.scene.planet_separation_mas,
                )
            )
            effective_null_without_setpoint_trim, _ = _effective_null_scalar_from_curve(
                effective_null_curve=_apply_residual_starlight_to_effective_null(
                    base_effective_null=float(base_effective_null),
                    residual_profile=residual_starlight_profile,
                    combine_mode=params.residual_starlight_combine_mode,
                ),
                separations_mas=separations_mas,
                scene_planet_separation_mas=state.scene.planet_separation_mas,
            )
        else:
            effective_null_by_separation = np.full_like(
                separations_mas,
                effective_null_before_residual_starlight,
                dtype=np.float64,
            )

        # Null fluctuation (review 2026-11-07 Issue 19). The MC gives the
        # random part sigma_MC of the band leakage. The setpoint residual and
        # dither are modeled as a static phase offset, i.i.d. across chip
        # input modes, whose dark field beats linearly with each draw's
        # static-subtracted dark field (phase and amplitude, as the output
        # rows couple them); see bias_cross_moments. Pol arms are separate
        # chips with independent trim offsets, so their cross terms add with
        # squared flux weights. The disk floor is incoherent with the on-axis
        # star and adds no variance.
        bias_leakage = float(null_setpoint_leakage) + float(setpoint_dither_leakage)
        null_instability_mc = float(mc.null_instability)

        def arm_bias_cross(per_arm: Sequence[RealizedNullResult]) -> float:
            moments = [
                bias_cross_moments(r, arm_w_wl)
                for r, arm_w_wl in zip(per_arm, arm_cond_wl_weights, strict=True)
            ]
            if trim_shared_arms and len(per_arm) > 1:
                # Shared actuator: one bias vector b_k beats with the paired
                # weighted sum g_comb(x) = sum_a sum_l w_{a,l} g_{a,l}(x).
                d_moment = sum(
                    float(w) * m[1]
                    for w, m in zip(arm_weight_totals, moments, strict=True)
                )
                if d_moment <= 0.0:
                    return 0.0
                if all(
                    r.dark_field_deviations is not None
                    and r.bias_dark_response is not None
                    for r in per_arm
                ):
                    g_arms = []
                    for arm_idx, r in enumerate(per_arm):
                        dev = r.dark_field_deviations
                        resp = r.bias_dark_response
                        assert dev is not None and resp is not None
                        n_az_r = int(r.n_azimuths)
                        n_wl_r, n_samp_r, n_dk_r = dev.shape
                        per_az_r = dev.reshape(
                            n_wl_r, n_az_r, n_samp_r // n_az_r, n_dk_r,
                        )
                        g_arms.append(
                            np.einsum(
                                "l,aldk,lard->ark",
                                arm_wl_weights_det[arm_idx],
                                resp.conj(),
                                per_az_r,
                            ).imag
                        )
                    g_comb = sum(g_arms)
                    s_comb = float(np.mean(np.sum(np.var(g_comb, axis=1), axis=1)))
                else:
                    s_comb = float(sum(
                        float(w) * math.sqrt(max(m[0], 0.0))
                        for w, m in zip(arm_weight_totals, moments, strict=True)
                    )) ** 2
                return 4.0 * bias_leakage * s_comb / d_moment
            # Independent per-arm trim actuators: cross variances add with
            # squared arm flux weights using each arm's own bias leakage.
            return float(sum(
                (float(w) ** 2) * (4.0 * float(b_a) * m[0] / m[1] if m[1] > 0.0 else 0.0)
                for w, b_a, m in zip(
                    arm_weight_totals, bias_leakage_per_arm, moments, strict=True,
                )
            ))

        bias_active = run_realized_mc and bias_leakage > 0.0
        bias_cross = arm_bias_cross(mc_per_arm) if bias_active else 0.0
        null_fluctuation_rms = math.sqrt(
            float(mc.null_fluctuation_rms) ** 2 + bias_cross
        )
        null_instability_out = (
            null_fluctuation_rms / float(effective_null) if effective_null > 0.0 else 0.0
        )

        # Resolve the f_eff for the performance stage's systematic-noise
        # term. Precedence:
        #   (1) explicit effective_systematic_bandwidth_hz_override,
        #   (2) leakage-variance-weighted blend when
        #       auto_amplitude_servo_residual is enabled (Tier 2.5b); the leg
        #       variances come from MC reruns with one perturbation each
        #       (same seeds, so the draws are those of the full MC); the bias
        #       cross term is split the same way, each part computed from its
        #       own leg's draws and averaging at that leg's bandwidth,
        #   (3) None (performance stage uses its own default).
        piston_leakage_variance = 0.0
        amplitude_leakage_variance = 0.0
        fiber_leakage_variance = 0.0
        piston_fiber_cross_variance = 0.0
        fiber_split_off = fiber_in_covariance and arm_local_fiber_covariance_m2 is not None

        def run_piston_only_mc() -> tuple[tuple[RealizedNullResult, ...], RealizedNullResult]:
            # Shared atmospheric/AO piston alone: no amplitude, no fiber phase,
            # and no arm-local fiber residual when that sits in its own leg.
            fiber_off: dict[str, Any] = (
                {
                    "ao_piston_opd_covariance_m2": shared_piston_covariance_m2,
                    "arm_local_piston_covariance_m2": None,
                }
                if fiber_split_off
                else {}
            )
            return run_mc(
                **fiber_off,
                scintillation_index_per_sub=0.0,
                fiber_phase_noise_rms_rad=0.0,
                field_jitter_log_basis=None,
                return_per_port_power=False,
            )

        if (
            run_realized_mc
            and params.effective_systematic_bandwidth_hz_override is None
            and params.auto_amplitude_servo_residual
        ):
            if fiber_split_off:
                # Separate arm-local fiber residual leg from upstream shared
                # atmospheric/AO piston leg using their exact covariance blocks,
                # and measure the joint piston+fiber variance so the quadratic
                # cross-coupling term (2 p f) averages at f_piston + f_fiber.
                fiber_arms, fiber_only = run_mc(
                    ao_piston_opd_rms_per_sub_m=0.0,
                    ao_piston_opd_covariance_m2=None,
                    scintillation_index_per_sub=0.0,
                    fiber_phase_noise_rms_rad=0.0,
                    field_jitter_log_basis=None,
                    return_per_port_power=False,
                )
                fiber_leakage_variance = float(fiber_only.null_fluctuation_rms) ** 2 + (
                    arm_bias_cross(fiber_arms) if bias_active else 0.0
                )
                piston_arms, piston_only = run_piston_only_mc()
                if (
                    total_piston_opd_cov_joint is None
                    and not np.any(np.asarray(sigma_I_per_sub, dtype=np.float64) > 0.0)
                    and float(params.fiber_phase_noise_rms_rad) == 0.0
                    and grating_jitter is None
                ):
                    piston_plus_fiber_variance = float(null_fluctuation_rms) ** 2
                else:
                    pf_arms, pf_only = run_mc(
                        scintillation_index_per_sub=0.0,
                        fiber_phase_noise_rms_rad=0.0,
                        field_jitter_log_basis=None,
                        include_common_local_cross=False,
                        return_per_port_power=False,
                    )
                    piston_plus_fiber_variance = float(pf_only.null_fluctuation_rms) ** 2 + (
                        arm_bias_cross(pf_arms) if bias_active else 0.0
                    )
            else:
                piston_arms, piston_only = run_piston_only_mc()
                piston_plus_fiber_variance = 0.0
            # The amplitude leg also carries the grating coupler jitter, so it
            # is booked at this leg's bandwidth (the amplitude servo's, or the
            # open-loop scintillation bandwidth). Both are per-sub-aperture
            # residuals the fringe tracker does not see, but this ties the
            # grating jitter's averaging to the amplitude servo settings even
            # though an intensity tap cannot sense its phase term. The
            # piston-grating beat in the full MC has no bandwidth of its own:
            # the blend weights only the isolated legs. Model limitations.
            amplitude_arms, amplitude_only = run_mc(
                ao_piston_opd_rms_per_sub_m=0.0,
                ao_piston_opd_covariance_m2=None,
                arm_local_piston_covariance_m2=None,
                fiber_phase_noise_rms_rad=0.0,
                return_per_port_power=False,
            )
            piston_leakage_variance = float(piston_only.null_fluctuation_rms) ** 2 + (
                arm_bias_cross(piston_arms) if bias_active else 0.0
            )
            amplitude_leakage_variance = float(
                amplitude_only.null_fluctuation_rms
            ) ** 2 + (arm_bias_cross(amplitude_arms) if bias_active else 0.0)
            if fiber_split_off:
                piston_fiber_cross_variance = max(
                    piston_plus_fiber_variance
                    - piston_leakage_variance
                    - fiber_leakage_variance,
                    0.0,
                )
        resolved_amp_bw_hz = (
            None
            if amp_servo_diagnostics is None
            else _positive_finite_float_or_none(
                amp_servo_diagnostics.get("injected_amplitude_bandwidth_hz")
            )
        )
        sigma_phi_piston_rad = (
            sigma_OPD_m * (2.0 * math.pi)
            / float(wavelengths_m[len(wavelengths_m) // 2])
        )
        (
            resolved_f_piston_hz,
            resolved_f_piston_fast_hz,
            resolved_piston_opd_static_frac,
        ) = _ft_published_common_bw_split(state)
        causal_bandwidth_hz = piston_residual_diagnostics.get(
            "fringe_observability_causal_wiener_bandwidth_hz"
        )
        f_piston_source: str | None = None
        if causal_bandwidth_hz is not None and causal_bandwidth_hz > 0.0:
            # The residual's own noise-equivalent bandwidth, not the servo's.
            resolved_f_piston_hz = resolved_f_piston_fast_hz = float(causal_bandwidth_hz)
            f_piston_source = (
                "causal_wiener residual noise-equivalent bandwidth "
                "(fringe_observability_causal_wiener_bandwidth_hz)"
            )
        common_only_piston_cov_m2 = piston.common_only
        static_piston_cov_m2: NDArray[np.float64] | None = None
        s_opd_clamped = min(max(float(resolved_piston_opd_static_frac), 0.0), 1.0)
        if s_opd_clamped > 0.0 and shared_piston_covariance_m2 is not None:
            static_base_cov = (
                common_only_piston_cov_m2
                if common_only_piston_cov_m2 is not None
                else shared_piston_covariance_m2
            )
            static_piston_cov_m2 = s_opd_clamped * static_base_cov
        resolved_piston_static_frac = _piston_dc_leakage_static_fraction(
            opd_static_fraction=resolved_piston_opd_static_frac,
            unitary_stacks=unitary_stacks,
            unitary_arm_weights=arm_weight_totals,
            stellar_fields_per_arm=stellar_fields_per_arm,
            dark_indices=dark_indices,
            wavelengths_m=wavelengths_m,
            wavelength_weights=wavelength_weights,
            arm_wl_weights=arm_wl_weights_det,
            mode_group_indices=mode_group_indices,
            bias_leakage_per_arm=bias_leakage_per_arm,
            mc_per_arm=mc_per_arm,
            shared_piston_covariance_m2=shared_piston_covariance_m2,
            common_piston_covariance_m2=common_only_piston_cov_m2,
            trim_shared_arms=trim_shared_arms,
        )
        f_piston_for_cross = (
            float(resolved_f_piston_fast_hz)
            if (
                resolved_f_piston_fast_hz is not None
                and resolved_f_piston_fast_hz > 0.0
            )
            else (
                float(resolved_f_piston_hz)
                if resolved_f_piston_hz is not None
                else float(params.auto_f_piston_hz)
            )
        )
        chip_f_fiber_hz, chip_f_cross_hz = (
            _fiber_effective_bandwidths_from_chip(
                state=state,
                unitary_stacks=unitary_stacks,
                unitary_arm_weights=arm_weight_totals,
                stellar_fields_per_arm=stellar_fields_per_arm,
                dark_indices=dark_indices,
                wavelengths_m=wavelengths_m,
                wavelength_weights=wavelength_weights,
                arm_wl_weights=arm_wl_weights_det,
                mode_group_indices=mode_group_indices,
                bias_leakage_per_arm=bias_leakage_per_arm,
                mc_per_arm=mc_per_arm,
                variance_scale=float(params.ao_piston_scale) ** 2,
                f_piston_hz=f_piston_for_cross,
                shared_piston_covariance_m2=shared_piston_covariance_m2,
                static_piston_covariance_m2=static_piston_cov_m2,
                fibers_common_across_arms=arms_share_chip,
                trim_shared_arms=trim_shared_arms,
            )
            if (fiber_leakage_variance > 0.0 or piston_fiber_cross_variance > 0.0)
            else (None, None)
        )
        resolved_f_fiber_hz = (
            float(chip_f_fiber_hz)
            if chip_f_fiber_hz is not None
            else (fiber_leg[1] if fiber_leg is not None else 0.0)
        )
        if piston_fiber_cross_variance > 0.0:
            if chip_f_cross_hz is not None:
                f_piston_fiber_cross_hz = float(chip_f_cross_hz)
            else:
                f_fiber_lin_hz = float(fiber_leg[1]) if fiber_leg is not None else float(resolved_f_fiber_hz)
                f_cross_fast_hz = max(f_piston_for_cross, 0.0) + max(f_fiber_lin_hz, 0.0)
                if 0.0 < s_opd_clamped < 1.0 and f_fiber_lin_hz > 0.0 and f_cross_fast_hz > 0.0:
                    f_piston_fiber_cross_hz = float(
                        1.0
                        / (
                            s_opd_clamped / f_fiber_lin_hz
                            + (1.0 - s_opd_clamped) / f_cross_fast_hz
                        )
                    )
                elif s_opd_clamped >= 1.0 and f_fiber_lin_hz > 0.0:
                    f_piston_fiber_cross_hz = float(f_fiber_lin_hz)
                else:
                    f_piston_fiber_cross_hz = float(f_cross_fast_hz)
        else:
            f_piston_fiber_cross_hz = 0.0
        effective_bandwidth_split = _resolve_effective_bandwidth_split(
            params=params,
            piston_leakage_variance=piston_leakage_variance,
            amplitude_leakage_variance=amplitude_leakage_variance,
            resolved_amp_servo_bandwidth_hz=resolved_amp_bw_hz,
            resolved_f_piston_hz=resolved_f_piston_hz,
            piston_static_variance_fraction=resolved_piston_static_frac,
            piston_fast_bandwidth_hz=resolved_f_piston_fast_hz,
            fiber_leakage_variance=fiber_leakage_variance,
            f_fiber_hz=resolved_f_fiber_hz,
            cross_leakage_variance=piston_fiber_cross_variance,
            f_cross_hz=f_piston_fiber_cross_hz,
        )
        effective_bandwidth_hz = (
            None
            if effective_bandwidth_split is None
            else float(effective_bandwidth_split.effective_bandwidth_hz)
        )
        # Published static fraction: the never-averaging share of the whole
        # null-instability variance null_fluctuation_rms^2, which is the
        # variance performance.standard applies it to. The split's own
        # fraction is relative to its leg sum, and without the split only the
        # piston leg is known, so both convert to the share of the total.
        # isolated_piston_leakage_variance is the piston-only MC variance the
        # static piston share multiplies (0 when no piston-only run was made).
        isolated_piston_leakage_variance = float(piston_leakage_variance)
        static_leakage_variance = 0.0
        if (
            effective_bandwidth_split is not None
            and params.effective_systematic_bandwidth_hz_override is not None
        ):
            static_variance_fraction_of_total = float(
                effective_bandwidth_split.static_variance_fraction
            )
        else:
            if effective_bandwidth_split is not None:
                static_leakage_variance = float(
                    effective_bandwidth_split.static_variance_fraction
                ) * (
                    piston_leakage_variance
                    + amplitude_leakage_variance
                    + fiber_leakage_variance
                    + piston_fiber_cross_variance
                )
            elif run_realized_mc and s_opd_clamped > 0.0:
                piston_arms_s, piston_only_s = run_piston_only_mc()
                isolated_piston_leakage_variance = (
                    float(piston_only_s.null_fluctuation_rms) ** 2
                    + (arm_bias_cross(piston_arms_s) if bias_active else 0.0)
                )
                static_leakage_variance = (
                    float(resolved_piston_static_frac) * isolated_piston_leakage_variance
                )
            total_systematic_variance = float(null_fluctuation_rms) ** 2
            static_variance_fraction_of_total = (
                min(static_leakage_variance / total_systematic_variance, 1.0)
                if total_systematic_variance > 0.0
                else 0.0
            )
        effective_bandwidth_diagnostics = _effective_bandwidth_diagnostics(
            params=params,
            sigma_phi_piston_rad=sigma_phi_piston_rad,
            sigma_I_residual=sigma_I_per_sub,
            piston_leakage_variance=piston_leakage_variance,
            amplitude_leakage_variance=amplitude_leakage_variance,
            piston_covariance_m2=piston_covariance_m2,
            resolved_amp_servo_bandwidth_hz=resolved_amp_bw_hz,
            effective_bandwidth_hz=effective_bandwidth_hz,
            resolved_f_piston_hz=resolved_f_piston_hz,
            f_piston_source=f_piston_source,
        )
        if effective_bandwidth_split is not None:
            effective_bandwidth_diagnostics.update(
                {
                    "fast_bandwidth_hz": float(effective_bandwidth_split.fast_bandwidth_hz),
                    "static_variance_fraction": float(
                        effective_bandwidth_split.static_variance_fraction
                    ),
                    "piston_fast_bandwidth_hz": (
                        None
                        if resolved_f_piston_fast_hz is None
                        else float(resolved_f_piston_fast_hz)
                    ),
                    "piston_opd_static_variance_fraction": float(
                        resolved_piston_opd_static_frac
                    ),
                    "piston_static_variance_fraction": float(
                        resolved_piston_static_frac
                    ),
                }
            )
        # On every path, including the manual-amplitude one without the split.
        effective_bandwidth_diagnostics.update(
            {
                "static_variance_fraction_of_total": float(
                    static_variance_fraction_of_total
                ),
                "static_leakage_variance": float(static_leakage_variance),
                "isolated_piston_leakage_variance": float(
                    isolated_piston_leakage_variance
                ),
                "piston_static_variance_fraction_of_piston_leg": float(
                    resolved_piston_static_frac
                ),
            }
        )
        if fiber_leakage_variance > 0.0 or piston_fiber_cross_variance > 0.0:
            effective_bandwidth_diagnostics.update(
                {
                    "fiber_leakage_variance": fiber_leakage_variance,
                    "f_fiber_hz": resolved_f_fiber_hz,
                    "piston_fiber_cross_variance": piston_fiber_cross_variance,
                    "f_piston_fiber_cross_hz": f_piston_fiber_cross_hz,
                    "fiber_leg_model": (
                        "chip dark-port leakage-variance-weighted harmonic mean "
                        "of arm-local fiber eigenmode bandwidths"
                        if chip_f_fiber_hz is not None
                        else (
                            "per-mode FT fiber drift residual split off the piston "
                            "covariance diagonal; third leg of the harmonic blend"
                        )
                    ),
                }
            )
        elif fiber_leg is not None:
            effective_bandwidth_diagnostics["fiber_leg_model"] = (
                "none: the piston covariance is not the FT residual split "
                f"(source {params.ao_piston_residual_source!r}), so it holds no "
                "FT fiber term to give its own bandwidth"
            )

        # Publish the realized leakage rate (effective null x total stellar
        # rate, the normalization performance.standard uses) alongside the
        # static-chip dark-port total the detector stage reported. The two
        # are different physical truths: the detector total is the static
        # chip null; the effective rate carries the AO / disk / setpoint
        # realization. SNR uses the effective value.
        (
            total_stellar_rate_hz_for_leakage,
            static_chip_leakage_hz,
        ) = _detector_stellar_and_static_leakage_rates_hz(state)
        if total_stellar_rate_hz_for_leakage is None:
            leakage_rate_hz_effective: float | None = None
        else:
            leakage_rate_hz_effective = float(
                effective_null * total_stellar_rate_hz_for_leakage
            )
        if (
            leakage_rate_hz_effective is None
            or static_chip_leakage_hz is None
            or static_chip_leakage_hz <= 0.0
        ):
            effective_to_static_leakage_ratio: float | None = None
        else:
            effective_to_static_leakage_ratio = float(
                leakage_rate_hz_effective / static_chip_leakage_hz
            )

        component_name = unique_component_name(
            self.type_name, state.results.components, self.context.instance_id,
        )
        payload: dict[str, Any] = {
            "separations_mas": tuple(float(s) for s in separations_mas),
            "planet_throughputs": throughputs.astype(np.float64, copy=True),
            "planet_throughputs_per_arm": throughput_per_arm.astype(
                np.float64, copy=True,
            ),
            "planet_throughputs_before_pointing_jitter": (
                np.average(
                    throughput_per_arm_before_pointing_jitter,
                    axis=0,
                    weights=arm_weight_totals,
                ).astype(np.float64, copy=True)
            ),
            "planet_throughputs_per_arm_before_pointing_jitter": (
                throughput_per_arm_before_pointing_jitter.astype(
                    np.float64,
                    copy=True,
                )
            ),
            "planet_delay_transport_applied": planet_transport_scales is not None,
            "static_field_factor_sources": static_field_factor_sources,
            # (n_arms, n_wl, n_modes) factors applied above, in the chip
            # arms' phase frame, or None; characterization reuses them.
            "static_field_factors": static_field_factors,
            "wavelengths_m": tuple(float(w) for w in wavelengths_m),
            "photon_wavelength_weights": tuple(float(w) for w in wavelength_weights),
            "photon_wavelength_weights_source": wavelength_weights_source,
            "planet_throughput_piston_averaged": mode_piston_covariance_m2 is not None,
            "n_pa_samples": int(params.n_pa_samples),
            "include_angular_coupling": bool(params.include_angular_coupling),
            "pointing_jitter_rms_mas": float(pointing_jitter_rms_mas),
            "pointing_jitter_source": pointing_jitter_source,
            "pointing_jitter_applied": bool(pointing_jitter_rms_mas > 0.0),
            "coupling_per_sub": coupling_per_sub.astype(np.float64, copy=True),
            "coupling_source": coupling_source,
            "sub_areas_m2": sub_areas_m2.astype(np.float64, copy=True),
            "sub_diameters_m": sub_diameters_m.astype(np.float64, copy=True),
            "dark_indices": dark_indices.astype(np.intp, copy=True),
            "chip_n_input_modes": int(n_modes),
            "chip_n_output_ports": int(n_output_ports),
            "n_bright_ports": int(params.n_bright_ports),
            "n_dark_ports": int(params.n_dark_ports),
            "n_spectro_ports": int(params.n_spectro_ports),
            **_piston_covariance_payload(piston),
            "planet_transport_scales": (
                None
                if planet_transport_scales is None
                else np.asarray(planet_transport_scales, dtype=np.complex128).copy()
            ),
            "mode_transport_amplitude_scale": (
                None
                if planet_transport_scales is None
                else np.mean(np.abs(planet_transport_scales), axis=(0, 1)).astype(
                    np.float64, copy=True,
                )
            ),
            "subaperture_shape": subaperture_shape,
            **(
                _matched_filter_diagnostics(
                    state=state,
                    unitary_stacks=unitary_stacks,
                    unitary_arm_weights=unitary_arm_weights,
                    planet_scales_per_arm=planet_scales_per_arm,
                    piston_covariances_per_arm=mode_piston_covariance_m2_per_arm,
                    fiber_phase_noise_rms_rad=float(params.fiber_phase_noise_rms_rad),
                    mode_group_indices=mode_group_indices,
                    pointing_jitter_rms_mas=float(pointing_jitter_rms_mas),
                    dark_rate_hz_override=params.matched_filter_dark_rate_hz_per_port,
                    positions_m=positions_m,
                    dark_indices=dark_indices,
                    coupling_per_sub=coupling_per_sub,
                    sub_areas_m2=sub_areas_m2,
                    sub_diameters_m=(
                        sub_diameters_m if params.include_angular_coupling else None
                    ),
                    subaperture_shape=subaperture_shape,
                    sector_bisector_angles_rad=sector_bisector_angles_rad,
                    sector_design_wavelength_m=sector_design_wavelength_m,
                    wavelengths_m=wavelengths_m,
                    wavelength_weights=wavelength_weights,
                    mc_per_arm=mc_per_arm,
                    stellar_diameter_rad=stellar_diameter_rad,
                    disk_floor=float(disk_floor),
                    bias_leakage_per_arm=bias_leakage_per_arm,
                    total_stellar_rate_hz=total_stellar_rate_hz_for_leakage,
                    n_pa_samples=int(params.n_pa_samples),
                    separations_mas=params.matched_filter_separations_mas,
                    effective_null_override=params.effective_null_override,
                    residual_starlight_applied=bool(
                        residual_starlight_diagnostics["applied"]
                    ),
                    residual_starlight_combine_mode=str(
                        params.residual_starlight_combine_mode
                    ),
                    residual_starlight_separations_mas=separations_mas,
                    residual_starlight_profile=residual_starlight_profile,
                    residual_starlight_surface=residual_surface,
                )
                if params.compute_matched_filter_metrics
                else {}
            ),
            "ao_piston_residual": piston_residual_diagnostics,
            "stellar_diameter_mas": (
                None if state.scene.star_angular_diameter_mas is None
                else float(state.scene.star_angular_diameter_mas)
            ),
            "disk_null_floor": float(disk_floor),
            "disk_null_floor_per_arm": tuple(float(v) for v in disk_floor_per_arm),
            # disk_null_floor for other stellar diameters on this deployed chip
            # (tuned for the scene star; not retuned per diameter). The 0 entry
            # is the point-source convention: zero, or the jitter leak of an
            # unresolved star when pointing jitter is on. The scene diameter's
            # entry is disk_null_floor.
            "disk_floor_diameters_mas": disk_floor_diameters_mas.astype(
                np.float64, copy=True
            ),
            "disk_null_floor_vs_diameter": disk_null_floor_vs_diameter.astype(
                np.float64, copy=True
            ),
            # Realized leakage rate (effective null x total stellar rate)
            # vs the static-chip dark-port total from the detector stage.
            "leakage_rate_hz_effective": leakage_rate_hz_effective,
            "leakage_rate_hz_static_chip": static_chip_leakage_hz,
            "effective_to_static_leakage_ratio": effective_to_static_leakage_ratio,
            "null_setpoint_leakage": float(null_setpoint_leakage),
            "setpoint_dither_leakage": float(setpoint_dither_leakage),
            "bias_leakage_per_arm": tuple(float(v) for v in bias_leakage_per_arm),
            "trim_shared_arms": bool(trim_shared_arms),
            "setpoint_trim_lockin_floor_model": (
                "fixed-point: base null + staged background + own trim "
                "leakage feed the 1f lock-in shot noise"
            ),
            "null_setpoint_residual_nm": float(setpoint_residual_nm_out),
            "setpoint_dither_rms_nm": float(setpoint_dither_rms_nm_out),
            "auto_setpoint_trim": bool(params.auto_setpoint_trim),
            "trim_loop_bandwidth_hz": float(params.trim_loop_bandwidth_hz),
            "n_trim_modes": None if n_trim_modes is None else int(n_trim_modes),
            "realized_null_depth": float(mc.mean_null_depth),
            **grating_jitter_payload,
            "realized_null_depth_per_arm": tuple(
                float(arm_result.mean_null_depth) for arm_result in mc_per_arm
            ),
            "realized_null_median": float(mc.median_null_depth),
            "realized_null_std": float(mc.std_null_depth),
            "null_instability": null_instability_out,
            "null_instability_mc": null_instability_mc,
            "null_fluctuation_rms": float(null_fluctuation_rms),
            "null_fluctuation_rms_mc": float(mc.null_fluctuation_rms),
            "null_fluctuation_bias_leakage": float(bias_leakage),
            "null_fluctuation_bias_cross_variance": float(bias_cross),
            "ideal_chip_null_depth": float(mc.ideal_null_depth),
            "ideal_chip_null_depth_per_arm": tuple(
                float(arm_result.ideal_null_depth) for arm_result in mc_per_arm
            ),
            # KILO-convention chip-only null (mean(dark)/mean(bright)) —
            # directly comparable to KILO ``multiband.J.null_depth_dark``
            # and to MKID's ``null_depth_raw``. ``ideal_chip_null_depth``
            # above is the dark-power-fraction convention the downstream
            # contrast pipeline ingests; the two differ by ~n_dark/n_bright
            # (~3x on Keck) for a deep null.
            "ideal_chip_null_depth_kilo": float(mc.ideal_null_depth_kilo),
            # AO-realized null in KILO convention. Comparable to KILO's
            # paperv3 ``null_depth_dark`` reference and to KILO's
            # ``null_val_dark`` cached at ``warm_start_keck_only_j.npz``
            # (~9e-5 at J=4 Keck).
            "realized_null_depth_kilo": float(mc.mean_null_depth_kilo),
            "effective_null_with_disk": float(effective_null),
            "effective_null_with_disk_without_setpoint_trim": float(
                effective_null_without_setpoint_trim
            ),
            "effective_null_before_residual_starlight": (
                float(effective_null_before_residual_starlight)
            ),
            "effective_null_with_disk_by_separation": (
                effective_null_by_separation.astype(np.float64, copy=True)
            ),
            "effective_null_scalar_source": effective_null_scalar_source,
            # The survey tables re-apply the override after changing the disk term.
            "effective_null_override": (
                None
                if params.effective_null_override is None
                else float(params.effective_null_override)
            ),
            "residual_starlight_applied": bool(
                residual_starlight_diagnostics["applied"]
            ),
            "residual_starlight_contrast": residual_starlight_profile.astype(
                np.float64,
                copy=True,
            ),
            "residual_starlight_contrast_before_pointing_jitter": (
                residual_starlight_profile_before_pointing_jitter.astype(
                    np.float64,
                    copy=True,
                )
            ),
            "residual_starlight_wavelengths_um": residual_starlight_diagnostics[
                "wavelengths_um"
            ],
            "residual_starlight_wavelength_weights": residual_starlight_diagnostics[
                "wavelength_weights"
            ],
            "residual_starlight_contrast_by_wavelength": (
                None if residual_surface is None
                else residual_surface.astype(np.float64, copy=True)
            ),
            "residual_starlight_contrast_by_wavelength_before_pointing_jitter": (
                None if residual_surface_before_pointing_jitter is None
                else np.asarray(
                    residual_surface_before_pointing_jitter,
                    dtype=np.float64,
                ).copy()
            ),
            "residual_starlight_profile_source": residual_starlight_diagnostics[
                "source"
            ],
            "residual_starlight_table_path": residual_starlight_diagnostics[
                "table_path"
            ],
            "residual_starlight_combine_mode": residual_starlight_diagnostics[
                "combine_mode"
            ],
            "residual_starlight_interpolation": residual_starlight_diagnostics.get(
                "interpolation",
            ),
            "scintillation_index_per_sub": float(sigma_I_per_sub),
            "realized_null_mode_group_source": mode_group_source,
            "realized_null_mode_group_count": (
                None if mode_group_indices is None
                else int(np.unique(mode_group_indices).size)
            ),
            "realized_null_mode_group_indices": (
                None
                if mode_group_indices is None
                else mode_group_indices.astype(np.intp, copy=True)
            ),
            "amplitude_servo_residual": amp_servo_diagnostics,
            "n_azimuths": int(mc.n_azimuths),
            "n_realizations_per_azimuth": int(mc.n_realizations_per_azimuth),
            "mc_seed": None if params.mc_seed is None else int(params.mc_seed),
            "mc_seed_resolved": int(mc_seed),
            # Deployment-aware MC draw identity: arm-local seeds (used when
            # there is more than one arm or an arm-local covariance), the
            # joint multi-arm OPD seed, and whether the arms share fibers.
            "mc_arm_local_seeds": tuple(int(v) for v in mc_arm_local_seeds),
            "mc_joint_seed": int(mc_joint_seed),
            "arm_local_fibers_common": bool(arms_share_chip),
            "fiber_phase_noise_rms_rad": float(params.fiber_phase_noise_rms_rad),
            # f_eff for the performance stage's systematic-noise term.
            # None preserves the performance stage's own default.
            "effective_systematic_bandwidth_hz": (
                None if effective_bandwidth_hz is None else float(effective_bandwidth_hz)
            ),
            "systematic_fast_bandwidth_hz": (
                float(effective_bandwidth_split.fast_bandwidth_hz)
                if effective_bandwidth_split is not None
                else _piston_only_fast_bandwidth_hz(
                    resolved_f_piston_fast_hz, s_opd_clamped
                )
            ),
            "systematic_static_variance_fraction": float(
                static_variance_fraction_of_total
            ),
            "effective_systematic_bandwidth_diagnostics": (
                effective_bandwidth_diagnostics
            ),
            "n_mc_samples": int(mc.n_samples),
            "chip_component": chip_name,
            "chip_deployment_mode": chip_deployment_mode,
            "input_phase_correction_applied": bool(input_phase_correction_applied),
            "chip_channel_labels": unitary_labels,
            "unitary_arm_weights": unitary_arm_weights.astype(
                np.float64, copy=True,
            ),
            "source_model": (
                "Port of KILO performance.compute_planet_throughput_vs_separation "
                "(lines 1010-1128) and azimuth_averaged_realized_null_depth "
                "(transport.py lines 1739-1883), with photon-weighted band "
                "statistics. The finite-star term follows the Guyon et al. "
                "(2013) nuller model: each sky point is propagated coherently "
                "through U, and intensities are integrated incoherently over "
                "the stellar disk; only the excess over the on-axis leakage "
                "is added to the realized null."
            ),
        }
        results = state.results.add_component(component_name, payload)
        return replace(state, results=results)
