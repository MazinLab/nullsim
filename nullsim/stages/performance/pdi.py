"""Polarimetric differential imaging (PDI) performance stage.

KILO_PARITY_PLAN §5.2. Companion to ``performance.standard`` that
computes the SNR for detecting a polarized planet via the SPHERE-IRDIS
/ GPI / ZIMPOL 4-angle Mueller modulation, calling
:func:`nullsim.physics.pdi.signal_to_noise_pdi` with the upstream
detector totals.

The stage assumes the detector port_rates already aggregate over the
two PBS arms (``planet_rate_total_hz`` =
``planet_dark_throughput`` × ``bright_rate_hz`` × ``contrast_target``,
``stellar_leakage_rate_total_hz`` = sum over dark-port rates). Run
alongside ``performance.standard`` when the user wants both the
single-arm contrast curve and the PDI SNR on the same simulation.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field as PydanticField

from nullsim.physics.pdi import signal_to_noise_pdi
from nullsim.pipeline import (
    BaseStage,
    SimulationState,
    register_stage,
)
from nullsim.stages._utils import unique_component_name
from nullsim.stages.performance.standard import (
    _resolve_background_rate_hz_per_port,
    _resolve_dark_rate_hz_per_port,
)


_DETECTOR_PREFIX = "detector."


@register_stage
class PdiPerformance(BaseStage):
    """Polarimetric differential imaging SNR from upstream detector totals.

    Reads the same ``detector.*`` component that
    ``performance.standard`` consumes (port_rates, port_labels,
    integration_time_s) and writes a ``performance.pdi`` results
    component carrying the PDI SNR and its breakdown for any planet
    contrast in ``contrasts``.
    """

    type_name = "performance.pdi"
    family = "performance"
    consumes = frozenset({"results"})
    produces = frozenset({"results"})

    def required_consumes(self) -> frozenset[str]:
        if self.params_model.use_upstream_budget:
            return self.consumes | frozenset({"scene"})
        return self.consumes

    class Params(BaseModel):
        """Validated params for the PDI performance stage."""

        model_config = ConfigDict(
            extra="forbid",
            frozen=True,
            allow_inf_nan=False,
        )

        pol_fraction: float = PydanticField(default=0.01, gt=0.0, le=1.0)
        contrasts: tuple[float, ...] = PydanticField(
            default=(1.0e-6, 1.0e-7, 1.0e-8),
        )
        planet_dark_throughput: float = PydanticField(default=0.5, gt=0.0, le=1.0)
        n_dark_ports_per_arm: int = PydanticField(default=1, ge=1)

        # Imperfection budget (KILO PBSConfig / HWPConfig defaults).
        pbs_axis_offset_rad: float = PydanticField(default=0.0, ge=0.0)
        hwp_retardance_error_rad: float = PydanticField(default=0.0, ge=0.0)
        hwp_rotation_jitter_rad: float = PydanticField(default=0.0, ge=0.0)
        pbs_extinction_db: float = PydanticField(default=30.0, gt=0.0)
        modulation_period_s: float = PydanticField(default=0.0, ge=0.0)
        cmrr_db: float = PydanticField(default=30.0, ge=0.0)
        recover_both_qu: bool = True

        # Background per arm (same defaults as performance.standard).
        n_sky_background_hz_per_dark_port_per_arm: float = PydanticField(
            default=0.0, ge=0.0,
        )
        n_dark_count_hz_per_port_per_arm: float = PydanticField(
            default=0.0, ge=0.0,
        )
        # Opt-in: consume realized leakage, planet throughput, port counts,
        # and per-arm backgrounds from upstream performance.standard /
        # sensitivity.detection_curve so the PDI stage matches the realized
        # noise budget instead of static detector ports and default 0.5 throughput.
        use_upstream_budget: bool = False

    def apply(self, state: SimulationState) -> SimulationState:
        params = self.params_model

        detector_name, detector_component = _find_detector_component(state)
        port_rates_hz = np.asarray(
            detector_component["port_rates"], dtype=np.float64
        )
        port_labels = tuple(detector_component["port_labels"])
        integration_time_s = float(detector_component["integration_time_s"])

        bright_rate_hz, leakage_rate_hz_total = _partition_bright_dark(
            port_rates_hz, port_labels
        )
        stellar_rate_for_planet_hz = bright_rate_hz
        planet_dark_throughput = float(params.planet_dark_throughput)
        n_dark_ports_per_arm = int(params.n_dark_ports_per_arm)
        sky_rate_hz_per_arm = float(params.n_sky_background_hz_per_dark_port_per_arm)
        dark_rate_hz_per_arm = float(params.n_dark_count_hz_per_port_per_arm)
        budget_source = "detector_static_defaults"

        if params.use_upstream_budget:
            perf = _find_latest_component(state, "performance.standard")
            sens = _find_latest_component(state, "sensitivity.detection_curve")
            if perf is not None:
                dark_det_frac = float(perf.get("dark_detected_fraction", 1.0))
                if perf.get("planet_rate_base_hz") is not None:
                    stellar_rate_for_planet_hz = float(perf["planet_rate_base_hz"])
                elif (
                    sens is not None
                    and sens.get("planet_throughputs") is not None
                    and perf.get("stellar_rate_hz_total") is not None
                ):
                    stellar_rate_for_planet_hz = (
                        float(perf["stellar_rate_hz_total"]) * dark_det_frac
                    )
                elif perf.get("bright_rate_hz") is not None:
                    stellar_rate_for_planet_hz = (
                        float(perf["bright_rate_hz"]) * dark_det_frac
                    )
                if perf.get("leakage_rate_hz") is not None:
                    leakage_rate_hz_total = float(perf["leakage_rate_hz"])
                if (
                    perf.get("planet_dark_throughput_used") is not None
                    and float(perf["planet_dark_throughput_used"]) >= 0.0
                ):
                    planet_dark_throughput = float(perf["planet_dark_throughput_used"])
                if perf.get("sky_rate_hz_per_port") is not None:
                    sky_rate_hz_per_arm = float(perf["sky_rate_hz_per_port"])
                if perf.get("dark_rate_hz_per_port") is not None:
                    dark_rate_hz_per_arm = float(perf["dark_rate_hz_per_port"])
                if perf.get("n_dark_ports") is not None:
                    n_pol_arms = max(int(detector_component.get("n_pol_arms") or 1), 1)
                    n_dark_ports_per_arm = max(int(perf["n_dark_ports"]) // n_pol_arms, 1)
                budget_source = "upstream_performance_standard"
            elif sens is not None and sens.get("leakage_rate_hz_effective") is not None:
                uncapped_raw = detector_component.get("uncapped_port_rates")
                uncapped_rates = (
                    np.asarray(uncapped_raw, dtype=np.float64).reshape(-1)
                    if uncapped_raw is not None
                    and np.asarray(uncapped_raw).size == port_rates_hz.size
                    else port_rates_hz
                )
                dark_mask = np.asarray(
                    [str(lbl).startswith("dark") for lbl in port_labels],
                    dtype=bool,
                )
                dark_unc = float(np.sum(uncapped_rates[dark_mask])) if np.any(dark_mask) else 0.0
                dark_cap = float(np.sum(port_rates_hz[dark_mask])) if np.any(dark_mask) else 0.0
                dark_det_frac = (
                    min(max(dark_cap / dark_unc, 0.0), 1.0) if dark_unc > 0.0 else 1.0
                )
                leakage_rate_hz_total = (
                    float(sens["leakage_rate_hz_effective"]) * dark_det_frac
                )
                stellar_rate_for_planet_hz = float(np.sum(uncapped_rates)) * dark_det_frac
                seps = sens.get("separations_mas")
                tps = sens.get("planet_throughputs")
                scene_sep = state.scene.planet_separation_mas
                if seps is not None and tps is not None and scene_sep is not None:
                    sep_arr = np.asarray(seps, dtype=np.float64)
                    tp_arr = np.asarray(tps, dtype=np.float64)
                    if sep_arr.size > 0 and sep_arr.shape == tp_arr.shape:
                        order = np.argsort(sep_arr)
                        planet_dark_throughput = float(
                            np.interp(float(scene_sep), sep_arr[order], tp_arr[order])
                        )
                sky_rate_hz_per_arm, _ = _resolve_background_rate_hz_per_port(
                    state=state,
                    configured_rate_hz_per_port=params.n_sky_background_hz_per_dark_port_per_arm,
                    port_kind="dark",
                )
                dark_rate_hz_per_arm, _ = _resolve_dark_rate_hz_per_port(
                    detector_component,
                    params.n_dark_count_hz_per_port_per_arm,
                )
                budget_source = "upstream_sensitivity"
            if sens is not None and sens.get("n_dark_ports") is not None:
                n_dark_ports_per_arm = int(sens["n_dark_ports"])

        snr_curve: list[dict[str, float]] = []
        for contrast in params.contrasts:
            planet_rate_total_hz = (
                stellar_rate_for_planet_hz
                * float(contrast)
                * planet_dark_throughput
            )
            snr = signal_to_noise_pdi(
                planet_rate_total_hz=planet_rate_total_hz,
                stellar_leakage_rate_total_hz=leakage_rate_hz_total,
                integration_time_s=integration_time_s,
                pol_fraction=float(params.pol_fraction),
                n_dark_ports_per_arm=n_dark_ports_per_arm,
                pbs_axis_offset_rad=float(params.pbs_axis_offset_rad),
                hwp_retardance_error_rad=float(params.hwp_retardance_error_rad),
                hwp_rotation_jitter_rad=float(params.hwp_rotation_jitter_rad),
                pbs_extinction_db=float(params.pbs_extinction_db),
                modulation_period_s=float(params.modulation_period_s),
                cmrr_db=float(params.cmrr_db),
                recover_both_qu=bool(params.recover_both_qu),
                dark_rate_hz_per_port_per_arm=dark_rate_hz_per_arm,
                sky_rate_hz_per_dark_port_per_arm=sky_rate_hz_per_arm,
            )
            snr_curve.append(
                {
                    "contrast": float(contrast),
                    "snr": float(snr),
                    "planet_rate_total_hz": float(planet_rate_total_hz),
                }
            )

        component_name = unique_component_name(
            self.type_name, state.results.components, self.context.instance_id,
        )
        payload: dict[str, Any] = {
            "snr_curve": tuple(snr_curve),
            "pol_fraction": float(params.pol_fraction),
            "planet_dark_throughput": planet_dark_throughput,
            "n_dark_ports_per_arm": n_dark_ports_per_arm,
            "integration_time_s": float(integration_time_s),
            "bright_rate_hz": float(bright_rate_hz),
            "stellar_rate_for_planet_hz": float(stellar_rate_for_planet_hz),
            "leakage_rate_hz_total": float(leakage_rate_hz_total),
            "sky_rate_hz_per_dark_port_per_arm": sky_rate_hz_per_arm,
            "dark_rate_hz_per_port_per_arm": dark_rate_hz_per_arm,
            "budget_source": budget_source,
            "upstream_detector_component": detector_name,
            "imperfection_budget": {
                "pbs_axis_offset_rad": float(params.pbs_axis_offset_rad),
                "hwp_retardance_error_rad": float(params.hwp_retardance_error_rad),
                "hwp_rotation_jitter_rad": float(params.hwp_rotation_jitter_rad),
                "pbs_extinction_db": float(params.pbs_extinction_db),
                "modulation_period_s": float(params.modulation_period_s),
                "cmrr_db": float(params.cmrr_db),
                "recover_both_qu": bool(params.recover_both_qu),
            },
            "source_model": (
                "nullsim.physics.pdi.signal_to_noise_pdi "
                "(KILO port; kilo/performance.py:412-648)."
            ),
        }
        results = state.results.add_component(component_name, payload)
        return replace(state, results=results)


def _find_latest_component(
    state: SimulationState,
    prefix: str,
) -> dict[str, Any] | None:
    """Return the newest dict component whose name starts with ``prefix``."""

    for name, value in reversed(state.results.components.items()):
        if name.startswith(prefix) and isinstance(value, dict):
            return value
    return None


def _find_detector_component(state: SimulationState) -> tuple[str, Any]:
    """Return the newest ``detector.*`` component with port_rates+port_labels."""

    for name, value in reversed(state.results.components.items()):
        if not name.startswith(_DETECTOR_PREFIX):
            continue
        if not isinstance(value, dict):
            continue
        if {"port_rates", "port_labels", "integration_time_s"}.issubset(value.keys()):
            return name, value
    raise ValueError(
        "performance.pdi requires an upstream detector stage that wrote a "
        "'detector.*' component with port_rates, port_labels, and "
        "integration_time_s. See performance.standard for the same contract."
    )


def _partition_bright_dark(
    port_rates_hz: np.ndarray, port_labels: tuple[str, ...]
) -> tuple[float, float]:
    """Return ``(bright_total_hz, dark_total_hz)`` from labeled port rates."""

    if port_rates_hz.shape != (len(port_labels),):
        raise ValueError(
            f"performance.pdi: port_rates shape {port_rates_hz.shape} "
            f"does not match {len(port_labels)} port labels."
        )
    bright_mask = np.array(
        [label.startswith("bright") for label in port_labels], dtype=bool
    )
    dark_mask = np.array(
        [label.startswith("dark") for label in port_labels], dtype=bool
    )
    bright = float(port_rates_hz[bright_mask].sum())
    dark = float(port_rates_hz[dark_mask].sum())
    return bright, dark
