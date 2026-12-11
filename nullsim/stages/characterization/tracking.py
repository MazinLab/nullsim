"""Fringe tracking and the setpoint trim on the characterization mesh.

Detection mode tracks fringes on the detection chip: its bright outputs feed
``fringe_tracking.closed_loop``, and ``sensitivity.detection_curve`` assembles
the realized-null MC's piston covariances from the tracker's residuals. The
characterization retune deploys another mesh, which shares the starlight
differently among the bright outputs (and the 1e8 counts/s channel cap) and
changes the chip-Fisher bounds on the resolved star.

``tracking_mesh = "characterization"`` runs the upstream tracker itself, from
the params it publishes, on a view of the state with the retuned mesh deployed
(:func:`deployed_state`), and rebuilds sensitivity's covariances from that
payload with sensitivity's own assembly (:func:`mesh_tracking`). Only the mesh
changes: the disturbances, the tracker settings, the photometric amplitude
servo (fed ahead of the mesh), and sensitivity's MC draws are the detection
run's. Sensitivity's detection trim and the bandwidth diagnostics it measured
on the detection chip are kept; the characterization stages measure their own
bandwidths on the retuned ports.

``spectro_setpoint_trim`` gives the spectrograph port its own 1f setpoint trim
and dither (sensitivity's fixed point, ``_solve_trim_fixed_point``) in place of
the detection trim's share that the characterization floor otherwise carries.
The lock-in counts the port's photons behind the spectrograph: its stellar and
sky rates carry the spectrograph throughput. The trim is a static offset: no
dither waveform, no time variation of the held setpoint, and no planet shot
noise in the lock-in budget.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, model_validator
from pydantic import Field as PydanticField

from nullsim.pipeline import SimulationState
from nullsim.pipeline.context import RunContext
from nullsim.stages.chip.kernel_mzi_mesh import _per_arm_unitary_stack
from nullsim.stages.fringe_tracking.closed_loop import (
    TRUE_RATE_KEYS,
    ClosedLoopFringeTracker,
    reads_true_rates,
)
from nullsim.stages.sensitivity.detection_curve import (
    _assemble_piston_covariances,
    _detector_stellar_and_static_leakage_rates_hz,
    _ft_published_common_bw_split,
    _opd_budget_piston_residual,
    _piston_covariance_payload,
    _solve_trim_fixed_point,
)

TRACKER_PREFIX = "fringe_tracking.closed_loop"
# What the tracker reads beyond the characterization stages' own consumes.
MESH_TRACKING_CONSUMES = frozenset({"photon_rates", "opd_budget", "wavefront"})
# Set on a stage-local copy of the sensitivity payload: the spectro port's own
# trim leak per arm, read by spectro._spectro_bias_leakage and
# spectro._spectro_override_extra in place of the detection trim's share.
SPECTRO_TRIM_KEY = "spectro_trim_leakage_per_arm"
# The tracker's residuals and bounds, as published beside each mesh.
TRACKER_SUMMARY_KEYS = (
    "residual_iid_per_mode_nm",
    "fiber_per_mode_residual_nm",
    "residual_common_differential_nm",
    "f_3db_hz",
    "fiber_per_mode_bandwidth_hz",
    "crlb_m_sqrt_s",
    "fiber_crlb_m_sqrt_s",
    "tracker_rate_per_port_hz",
    "tracker_rate_clipped",
)


class MeshTrackingParams(BaseModel):
    """The options of this module, on both characterization stages.

    ``tracking_mesh = "characterization"`` tracks fringes on the retuned mesh
    (each anchor's own on the curve stage). ``spectro_setpoint_trim`` gives the
    spectrograph port its own trim; ``spectro_n_trim_modes`` and
    ``spectro_trim_loop_bandwidth_hz`` default to sensitivity's ``n_trim_modes``
    and ``trim_loop_bandwidth_hz``.
    """

    tracking_mesh: Literal["detection", "characterization"] = "detection"
    spectro_setpoint_trim: bool = False
    spectro_n_trim_modes: int | None = PydanticField(default=None, ge=1)
    spectro_trim_loop_bandwidth_hz: float | None = PydanticField(default=None, gt=0.0)

    @model_validator(mode="after")
    def _check_spectro_trim(self) -> Self:
        if not self.spectro_setpoint_trim and (
            self.spectro_n_trim_modes is not None
            or self.spectro_trim_loop_bandwidth_hz is not None
        ):
            raise ValueError(
                "spectro_n_trim_modes and spectro_trim_loop_bandwidth_hz set the "
                "spectrograph port's trim; turn on spectro_setpoint_trim or leave "
                "them unset."
            )
        return self


@dataclass(frozen=True)
class MeshTracking:
    """Tracking on one deployed mesh.

    ``state`` is the run state with this mesh's tracker payload in place of the
    detection one (for the stages' tracker readers); ``sensitivity`` is the
    sensitivity payload with this mesh's piston covariances and tracker
    bandwidths; ``summary`` holds the tracker's residuals and bounds.
    """

    state: SimulationState
    sensitivity: dict[str, Any]
    summary: dict[str, Any]


@dataclass(frozen=True)
class SpectroTrim:
    """The spectrograph port's setpoint trim and dither leak, per chip arm."""

    leakage_per_arm: tuple[float, ...]
    detection_share: float
    n_trim_modes: int
    loop_bandwidth_hz: float
    throughput: float


def _newest(state: SimulationState, prefix: str, stage_name: str) -> tuple[str, dict[str, Any]]:
    for name, payload in reversed(tuple(state.results.components.items())):
        if name.startswith(prefix) and isinstance(payload, dict):
            return name, payload
    raise ValueError(f"{stage_name}: tracking on the retuned mesh needs an upstream {prefix}*.")


def tracker_summary(tracker: Mapping[str, Any], sensitivity: Mapping[str, Any]) -> dict[str, Any]:
    """A tracker payload's residuals and bounds, with the piston RMS per mode
    sensitivity's MC draws from them."""

    return {
        **{key: tracker.get(key) for key in TRACKER_SUMMARY_KEYS},
        "piston_rms_per_mode_m": float(sensitivity["ao_piston_opd_rms_per_sub_m"]),
    }


def deployed_state(
    state: SimulationState, u_stack: NDArray[np.complex128], stage_name: str
) -> SimulationState:
    """The state as the fringe tracker sees it with ``u_stack`` deployed.

    The chip payload carries the new stack (each arm with the chip's own input
    phase trim), the field is the new mesh's output, ``U_new U_old^H E_out``
    (the chip's input field and insertion loss unchanged), and the detector's
    true-wavelength rates are those outputs through its count model. The
    tracker reads nothing else that depends on the mesh.
    """

    chip_name, chip = next(
        (name, payload)
        for name, payload in reversed(tuple(state.results.components.items()))
        if name.startswith("chip.") and isinstance(payload, dict) and "u_stack" in payload
    )
    detector_name, detector = _newest(state, "detector.", stage_name)
    if "port_rate_hz_per_unit_power" not in detector:
        raise ValueError(
            f"{stage_name}: the detector publishes no count model "
            "(port_rate_hz_per_unit_power), so the retuned mesh's tracker "
            "rates cannot be formed."
        )
    field = np.asarray(state.field.amplitudes, dtype=np.complex128)  # (P, W, arms)
    n_arms = field.shape[2]
    u_stack = np.asarray(u_stack, dtype=np.complex128)
    if "u_stack_per_arm" in chip:
        old = np.asarray(chip["u_stack_per_arm"], dtype=np.complex128)
        new = _per_arm_unitary_stack(u_stack, np.asarray(chip["input_phase_correction"]))
        new_chip = {**chip, "u_stack": u_stack, "u_stack_per_arm": new}
    else:
        old = np.broadcast_to(np.asarray(chip["u_stack"], dtype=np.complex128), (n_arms, *u_stack.shape))
        new = np.broadcast_to(u_stack, (n_arms, *u_stack.shape))
        new_chip = {**chip, "u_stack": u_stack}
    out = np.stack(
        [
            np.einsum("pmw,qmw,qw->pw", new[a], old[a].conj(), field[:, :, a])
            for a in range(n_arms)
        ],
        axis=-1,
    )
    # Physical ports mode-major with the arms interleaved, as the detectors lay them out.
    power = np.transpose(np.abs(out) ** 2, (0, 2, 1)).reshape(-1, out.shape[1])
    rates = power * np.asarray(detector["port_rate_hz_per_unit_power"], dtype=np.float64)
    rate_key = next(key for key in TRUE_RATE_KEYS if key in detector)
    components = dict(state.results.components)
    components[chip_name] = new_chip
    components[detector_name] = {**detector, rate_key: rates}
    return replace(
        state,
        field=replace(state.field, amplitudes=out),
        results=replace(state.results, components=components),
    )


def mesh_tracking(
    state: SimulationState,
    sensitivity: Mapping[str, Any],
    u_stack: NDArray[np.complex128],
    *,
    arms_share_chip: bool,
    context: RunContext,
    stage_name: str,
) -> MeshTracking:
    """Run the upstream tracker with ``u_stack`` deployed and rebuild the
    sensitivity covariances and tracker bandwidths the characterization MC
    reads from its payload."""

    tracker_name, tracker = _newest(state, TRACKER_PREFIX, stage_name)
    if "tracker_params" not in tracker:
        raise ValueError(f"{stage_name}: {tracker_name} publishes no tracker_params.")
    stage = ClosedLoopFringeTracker(tracker["tracker_params"], context)
    if not reads_true_rates(stage.params_model):
        raise ValueError(
            f"{stage_name}: tracking on the retuned mesh needs a tracker that counts "
            "the detector's true-wavelength rates (control_model = 'photon_kalman' "
            "or tracker_qe set); this one reads the science detector's capped rates."
        )
    piston_diagnostics = sensitivity["ao_piston_residual"]
    if piston_diagnostics.get("source") != "opd_budget":
        raise ValueError(
            f"{stage_name}: tracking on the retuned mesh rebuilds the piston from the "
            "fringe tracker's payload, which needs sensitivity's "
            "ao_piston_residual_source = 'opd_budget'."
        )
    tracked = stage.apply(deployed_state(state, u_stack, stage_name))
    _, new_tracker = _newest(tracked, TRACKER_PREFIX, stage_name)

    n_chip_modes = int(np.asarray(u_stack).shape[1])
    sigma_opd_m, covariance_m2, diagnostics = _opd_budget_piston_residual(
        state=tracked,
        ao_piston_scale=float(piston_diagnostics["ao_piston_scale"]),
        n_chip_modes=n_chip_modes,
        stage_name=stage_name,
    )
    piston = _assemble_piston_covariances(
        state=tracked,
        sigma_opd_m=sigma_opd_m,
        piston_covariance_m2=covariance_m2,
        piston_residual_diagnostics=diagnostics,
        ao_piston_scale=float(piston_diagnostics["ao_piston_scale"]),
        n_pol_arms=len(sensitivity["unitary_arm_weights"]),
        arms_share_chip=arms_share_chip,
        n_chip_modes=n_chip_modes,
        stage_name=stage_name,
    )
    # The common-piston bandwidths sensitivity copies from the tracker; the
    # rest of its diagnostics were measured on the detection chip.
    f_piston_hz, f_piston_fast_hz, piston_opd_static_fraction = _ft_published_common_bw_split(tracked)
    bandwidths = dict(sensitivity["effective_systematic_bandwidth_diagnostics"])
    if f_piston_hz is not None:
        bandwidths["f_piston_hz"] = float(f_piston_hz)
    if "piston_fast_bandwidth_hz" in bandwidths:
        bandwidths["piston_fast_bandwidth_hz"] = (
            None if f_piston_fast_hz is None else float(f_piston_fast_hz)
        )
    if "piston_opd_static_variance_fraction" in bandwidths:
        bandwidths["piston_opd_static_variance_fraction"] = float(piston_opd_static_fraction)
    mesh_sensitivity = {
        **sensitivity,
        **_piston_covariance_payload(piston),
        "ao_piston_residual": diagnostics,
        "effective_systematic_bandwidth_diagnostics": bandwidths,
    }
    components = dict(state.results.components)
    components[tracker_name] = new_tracker
    return MeshTracking(
        state=replace(state, results=replace(state.results, components=components)),
        sensitivity=mesh_sensitivity,
        summary=tracker_summary(new_tracker, mesh_sensitivity),
    )


def spectro_trim(
    *,
    state: SimulationState,
    sensitivity: Mapping[str, Any],
    floor_per_arm: Sequence[float],
    detection_share: float,
    sky_rate_hz_per_spectro_arm: float,
    n_spectro_ports: int,
    throughput: float,
    n_trim_modes: int | None,
    loop_bandwidth_hz: float | None,
    stage_name: str,
) -> SpectroTrim:
    """The spectrograph port's trim and dither leak per arm.

    ``floor_per_arm`` is each arm's static plus dynamic spectro leak with the
    detection trim's share (``detection_share``) still in it; the lock-in sees
    the leak without any trim and the fixed point adds its own. Each arm is
    solved with its share of the stellar rate, as sensitivity solves
    independent arm trims; the sky of the sensed ports enters as
    sensitivity's background term. ``n_trim_modes`` and ``loop_bandwidth_hz``
    default to sensitivity's.
    """

    weights = np.asarray(sensitivity["unitary_arm_weights"], dtype=np.float64)
    if weights.size > 1 and bool(sensitivity.get("trim_shared_arms", False)):
        raise ValueError(
            f"{stage_name}: spectro_setpoint_trim solves one trim per chip arm; "
            "sensitivity pools the arms' trim photons (trim_shared_arms), which "
            "the spectrograph trim does not model."
        )
    n = n_trim_modes if n_trim_modes is not None else sensitivity.get("n_trim_modes")
    if n is None:
        raise ValueError(
            f"{stage_name}: spectro_setpoint_trim needs spectro_n_trim_modes, as "
            "sensitivity solved no trim to take it from."
        )
    f_hz = float(loop_bandwidth_hz if loop_bandwidth_hz is not None else sensitivity["trim_loop_bandwidth_hz"])
    stellar_rate_hz, _ = _detector_stellar_and_static_leakage_rates_hz(state)
    if stellar_rate_hz is None or stellar_rate_hz <= 0.0:
        raise ValueError(f"{stage_name}: spectro_setpoint_trim needs the detector's stellar rate.")
    wavelengths_m = np.asarray(sensitivity["wavelengths_m"], dtype=np.float64)
    leakage = []
    for weight, floor in zip(weights, floor_per_arm, strict=True):
        budget = _solve_trim_fixed_point(
            stellar_rate_hz=stellar_rate_hz * throughput * float(weight),
            base_floor_null=float(floor) - detection_share,
            bg_trim_hz=throughput * sky_rate_hz_per_spectro_arm * n_spectro_ports / int(n),
            n_trim_modes=int(n),
            trim_loop_bandwidth_hz=f_hz,
            # Sensitivity's; it sets only the nm conversion, not the leak.
            wavelength_center_m=float(wavelengths_m[wavelengths_m.size // 2]),
        )
        leakage.append(float(budget.bias_leakage) + float(budget.dither_leakage))
    return SpectroTrim(
        leakage_per_arm=tuple(leakage),
        detection_share=float(detection_share),
        n_trim_modes=int(n),
        loop_bandwidth_hz=f_hz,
        throughput=float(throughput),
    )
