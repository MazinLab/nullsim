"""Dichroic tree feeding one science band: a flat per-surface throughput."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from pydantic import BaseModel, ConfigDict, Field as PydanticField

from nullsim.pipeline import BaseStage, SimulationState, register_stage
from nullsim.stages._utils import unique_component_name


@register_stage
class DichroicTree(BaseStage):
    """Debit ``R^n_reflections T^n_transmissions`` from the field.

    The surfaces are flat across the band; dichroic edges are assumed to sit
    outside it. A true transmission loss, so diffuse backgrounds see it too.
    """

    type_name = "transport.dichroic_tree"
    family = "transport"
    consumes = frozenset({"field", "throughput"})
    produces = frozenset({"field", "throughput"})

    class Params(BaseModel):
        """Per-surface efficiencies and surface counts on this band's path."""

        model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

        reflection_efficiency: float = PydanticField(gt=0.0, le=1.0)
        transmission_efficiency: float = PydanticField(gt=0.0, le=1.0)
        n_reflections: int = PydanticField(ge=0)
        n_transmissions: int = PydanticField(ge=0)

    def apply(self, state: SimulationState) -> SimulationState:
        p = self.params_model
        field = state.field.amplitudes
        grid = state.field.wavelength_grid_um or state.throughput.wavelength_grid_um
        if field is None or field.ndim != 3 or not grid or field.shape[1] != len(grid):
            raise ValueError(
                "transport.dichroic_tree requires field amplitudes "
                "(n_modes, n_wl, n_pol) on the wavelength grid."
            )
        transmission = (
            p.reflection_efficiency**p.n_reflections
            * p.transmission_efficiency**p.n_transmissions
        )
        grid_um = tuple(float(v) for v in grid)
        out_field = replace(
            state.field, amplitudes=np.asarray(field, dtype=np.complex128) * np.sqrt(transmission)
        )
        throughput = state.throughput.add_component(
            unique_component_name(
                self.type_name, state.throughput.components, self.context.instance_id
            ),
            {
                "wavelength_grid_um": grid_um,
                "transmission_fraction": (float(transmission),) * len(grid_um),
                "reflection_efficiency": float(p.reflection_efficiency),
                "transmission_efficiency": float(p.transmission_efficiency),
                "n_reflections": int(p.n_reflections),
                "n_transmissions": int(p.n_transmissions),
                "field_amplitude_applied": True,
                "source_model": (
                    "Dichroic tree throughput R^n_r T^n_t applied to field "
                    "amplitudes; top-level transmission_fraction is unchanged."
                ),
            },
        )
        return replace(state, field=out_field, throughput=throughput)


__all__ = ["DichroicTree"]
