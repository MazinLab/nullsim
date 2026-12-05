"""Free-space lenslet injection into surface grating couplers, one per mode and arm.

Sits after ``polarization.pbs_split``: each grating coupler sees one band and
one linear polarization, so the field's polarization axis indexes physical
couplers. ``injection.ideal`` upstream supplies Strehl times the Gaussian mode
overlap; this stage adds the coupler's peak efficiency, its Gaussian passband,
and the static per-coupler errors (center wavelength scatter, alignment tilt
and decenter), all from ``nullsim.physics.grating_coupler``. The fluctuating
alignment term (sky tilt jitter, by default the AO stage's sub-aperture tilt
residual, and pupil shear jitter) is published as a log-field basis, which
the sensitivity and characterization Monte Carlo draw; it is not applied
here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field as PydanticField, model_validator

from nullsim.physics import grating_coupler as gc
from nullsim.physics.ruilier_cassaing import pupil_mode_overlap, pupil_mode_overlap_derivatives
from nullsim.pipeline import BaseStage, SimulationState, register_stage
from nullsim.stages._utils import mode_acceptance_from_state, unique_component_name

JITTER_TERMS = ("sky_tilt_decenter", "pupil_shear_tilt")


@register_stage
class GratingCoupler(BaseStage):
    """Grating coupler passband, peak efficiency, and static alignment errors."""

    type_name = "injection.grating_coupler"
    family = "injection"
    consumes = frozenset({"field", "throughput"})
    produces = frozenset({"field", "throughput"})
    # The sky tilt jitter defaults to ao.pyramid_wfs's published sub-aperture
    # tilt residual when one exists; configs without AO keep zero jitter.
    # An optional AO iris stop is read from geometry.ao_iris.
    cache_key_extras = frozenset({"wavefront", "geometry"})
    uses_rng = True

    class Params(BaseModel):
        """Grating coupler parameters.

        The passband comes from ``one_db_bandwidth_um`` when given, otherwise
        from ``mode_field_radius_um``, ``group_index``, and
        ``incidence_angle_deg``. Tilts are in units of the beam divergence
        ``lambda_c / (pi w cos theta)`` and decenters in units of the mode
        field radius ``w``, so every chromatic term follows from the passband
        alone.
        """

        model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

        peak_efficiency: float = PydanticField(gt=0.0, le=1.0)
        center_wavelength_um: float | None = PydanticField(default=None, gt=0.0)
        one_db_bandwidth_um: float | None = PydanticField(default=None, gt=0.0)
        mode_field_radius_um: float | None = PydanticField(default=None, gt=0.0)
        group_index: float | None = PydanticField(default=None, gt=1.0)
        incidence_angle_deg: float | None = PydanticField(default=None, ge=0.0, lt=90.0)
        center_wavelength_scatter_rms_nm: float = PydanticField(default=0.0, ge=0.0)
        static_tilt_rms_divergences: float = PydanticField(default=0.0, ge=0.0)
        static_decenter_rms_mode_radii: float = PydanticField(default=0.0, ge=0.0)
        # None: the AO stage's single-axis sub-aperture tilt residual, else 0.
        sky_tilt_jitter_rms_lambda_over_d: float | None = PydanticField(default=None, ge=0.0)
        pupil_shear_jitter_rms_d_sub: float = PydanticField(default=0.0, ge=0.0)
        # Seeds the static fabrication and alignment draws alone, so every
        # sweep cell and every config sharing it sees the same hardware.
        # None draws them from the stage RNG, which changes per sweep cell.
        fabrication_seed: int | None = PydanticField(default=None, ge=0)

        @model_validator(mode="after")
        def _passband_source(self) -> GratingCoupler.Params:
            physical = (self.mode_field_radius_um, self.group_index, self.incidence_angle_deg)
            if self.one_db_bandwidth_um is None and None in physical:
                raise ValueError(
                    "injection.grating_coupler needs one_db_bandwidth_um, or "
                    "mode_field_radius_um, group_index, and incidence_angle_deg."
                )
            return self

    def apply(self, state: SimulationState) -> SimulationState:
        p = self.params_model
        field = state.field.amplitudes
        grid = state.field.wavelength_grid_um or state.throughput.wavelength_grid_um
        if field is None or field.ndim != 3 or not grid or field.shape[1] != len(grid):
            raise ValueError(
                "injection.grating_coupler requires field amplitudes "
                "(n_modes, n_wl, n_pol) on the wavelength grid."
            )
        field = np.asarray(field, dtype=np.complex128)
        n_modes, n_wl, n_pol = field.shape
        wl = np.asarray(grid, dtype=np.float64)
        center_um = (
            float(p.center_wavelength_um)
            if p.center_wavelength_um is not None
            else 0.5 * float(wl.min() + wl.max())
        )
        length_um = _passband_length_um(p, center_um)

        # Draw all three unit-normal sets every time, so changing one RMS
        # never changes the other errors' realization.
        rng = (
            self.context.rng
            if p.fabrication_seed is None
            else np.random.default_rng(p.fabrication_seed)
        )
        z_fab, z_tilt, z_dec = rng.standard_normal((3, n_modes, n_pol))
        centers = center_um + 1.0e-3 * p.center_wavelength_scatter_rms_nm * z_fab
        tilt = p.static_tilt_rms_divergences * z_tilt
        decenter = p.static_decenter_rms_mode_radii * z_dec

        wl3 = wl[np.newaxis, :, np.newaxis]
        c3 = centers[:, np.newaxis, :]
        t3 = tilt[:, np.newaxis, :]
        d3 = decenter[:, np.newaxis, :]
        u = gc.mismatch(wl3, c3, length_um, t3)  # (n_modes, n_wl, n_pol)
        sky_tilt, sky_tilt_source = _sky_tilt_jitter(state, p, center_um)
        sigma_dec = float(gc.sky_tilt_to_decenter(sky_tilt))
        sigma_tilt = float(gc.pupil_shear_to_tilt(p.pupil_shear_jitter_rms_d_sub))
        # Per coupler: the tilt enters as (lambda_c / lambda) with each
        # coupler's own fabricated center.
        scale = np.broadcast_to(c3 / wl3, u.shape)
        iris = mode_acceptance_from_state(state)
        if iris is None:
            factor = gc.coupler_field_factor(
                wl3,
                center_wavelength_um=c3,
                passband_length=length_um,
                peak_efficiency=p.peak_efficiency,
                tilt=t3,
                decenter=d3,
            )
            jitter_basis = np.stack(
                [
                    sigma_dec * gc.decenter_log_derivative(u, d3),
                    sigma_tilt * gc.tilt_log_derivative(wl3, c3, u, d3),
                ]
            )
            jitter_hessian = np.empty((2, 2, *u.shape), dtype=np.complex128)
            jitter_hessian[0, 0] = -(sigma_dec**2)
            jitter_hessian[0, 1] = jitter_hessian[1, 0] = 1j * sigma_dec * sigma_tilt * scale
            jitter_hessian[1, 1] = -((sigma_tilt * scale) ** 2)
            diffuse_ratio = gc.diffuse_acceptance_ratio(u)
        else:
            factor, jitter_basis, jitter_hessian = _stopped_overlap_terms(
                u, d3, scale, iris.iris_fraction, p.peak_efficiency, sky_tilt, sigma_tilt
            )
            diffuse_ratio = gc.diffuse_acceptance_ratio(u, iris_fraction=iris.iris_fraction)

        new_field = field * factor
        power_in = np.sum(np.abs(field) ** 2, axis=(0, 2))
        # A dark bin (blocked, or an extinguished arm) takes the couplers' mean.
        power_ratio = np.where(
            power_in > 0.0,
            np.sum(np.abs(new_field) ** 2, axis=(0, 2)) / np.where(power_in > 0.0, power_in, 1.0),
            np.mean(np.abs(factor) ** 2, axis=(0, 2)),
        )
        diffuse = p.peak_efficiency * np.mean(diffuse_ratio, axis=(0, 2))
        diagnostics = _diagnostics(
            p, factor, wl, center_um, length_um, jitter_basis, sigma_dec, sigma_tilt
        )
        grid_um = tuple(float(v) for v in wl)

        field_name = unique_component_name(
            self.type_name, state.field.components, self.context.instance_id
        )
        out_field = replace(state.field, amplitudes=new_field).add_component(
            field_name,
            {
                "wavelength_grid_um": grid_um,
                "static_field_factor": factor,
                "jitter_log_field_basis": jitter_basis,
                "jitter_log_field_hessian": jitter_hessian,
                "jitter_terms": JITTER_TERMS,
                "sky_tilt_jitter_rms_lambda_over_d": sky_tilt,
                "sky_tilt_jitter_source": sky_tilt_source,
                "coupler_center_wavelength_um": centers,
                "coupler_static_tilt_divergences": tilt,
                "coupler_static_decenter_mode_radii": decenter,
                **diagnostics,
                "source_model": (
                    "Gaussian beam on an apodized (Gaussian-mode) grating, 1D "
                    "along the dispersion axis: f = sqrt(eta_peak) "
                    "exp(-(u^2 + xi^2)/2 + i u xi) per mode, wavelength, and arm, "
                    "with u the phase mismatch and xi the decenter. Applied to "
                    "field amplitudes; static_field_factor is the full f. "
                    "Jitter is not applied here; sensitivity.detection_curve's "
                    "realized-null MC draws z ~ N(0, 1) per (term, mode), "
                    "shared by the polarization arms, and multiplies mode k by "
                    "exp(sum_t z_t B[t, k] + 0.5 sum_ts z_t z_s H[t, s, k]), "
                    "B = jitter_log_field_basis, H = jitter_log_field_hessian; "
                    "ln f is quadratic in tilt and decenter, so this is exact. "
                    "Behind an iris (ao.pyramid_wfs iris_fraction) f is instead "
                    "the stopped pupil's overlap with the walked-off grating mode, "
                    "pupil_mode_overlap(s, x, u) / pupil_mode_overlap(0, x, 0), "
                    "with the decenter as a sky offset s along the dispersion "
                    "axis, and B, H are its log derivatives to second order."
                ),
            },
        )
        throughput_name = unique_component_name(
            self.type_name, state.throughput.components, self.context.instance_id
        )
        throughput = state.throughput.add_component(
            throughput_name,
            {
                "wavelength_grid_um": grid_um,
                "transmission_fraction": tuple(float(v) for v in power_ratio),
                "field_amplitude_applied": True,
                "point_source_coupling_only": True,
                "diffuse_transmission_fraction": tuple(float(v) for v in diffuse),
                "peak_efficiency": float(p.peak_efficiency),
                "source_model": (
                    "Grating coupler efficiency and passband applied to field "
                    "amplitudes; transmission_fraction is the mean power ratio "
                    "over modes and arms, top-level transmission is unchanged. "
                    "Diffuse light loses eta_peak and only the sub-aperture "
                    "stop's cut of the walked-off grating mode."
                ),
            },
        )
        return replace(state, field=out_field, throughput=throughput)


def _stopped_overlap_terms(
    u: NDArray[np.float64],
    decenter: NDArray[np.float64],
    tilt_scale: NDArray[np.float64],
    iris_fraction: float,
    peak_efficiency: float,
    sky_tilt_lambda_over_d: float,
    sigma_tilt: float,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    """Coupler factor and jitter log derivatives behind an iris.

    The focused spot of the stopped pupil is no longer the Gaussian the 1D
    model assumes, so the factor is the joint overlap ``c(s; x, u)`` of
    ``ruilier_cassaing.pupil_mode_overlap`` (mode at the Ruilier optimum for
    the full sub-aperture), over ``c(0; x, 0)``, which ``injection.ideal``
    already applied. A spot decenter ``xi`` is a sky offset ``s = xi / k``
    along the dispersion axis, ``k = gc.sky_tilt_to_decenter(1)``; a beam tilt
    ``tau`` moves the mismatch by ``tilt_scale tau``. The basis is
    ``(sigma_s d ln c / d s_x, sigma_tau tilt_scale d ln c / d u)`` and the
    Hessian the matching second derivatives (``u`` by central differences).
    """

    k = float(gc.sky_tilt_to_decenter(1.0))
    offset = np.stack(np.broadcast_arrays(decenter / k, np.zeros_like(decenter)), axis=-1)
    offset = np.broadcast_to(offset, (*u.shape, 2))
    h = 1.0e-4

    def log_terms(du: float):
        c, grad, hess = pupil_mode_overlap_derivatives(
            offset, iris_fraction=iris_fraction, grating_mismatch=u + du
        )
        g = grad[..., 0] / c
        return c, np.log(c), g, hess[..., 0, 0] / c - g * g

    c, ln_c, g_s, h_ss = log_terms(0.0)
    _, ln_up, g_up, _ = log_terms(h)
    _, ln_dn, g_dn, _ = log_terms(-h)
    d_u = (ln_up - ln_dn) / (2.0 * h)
    h_uu = (ln_up - 2.0 * ln_c + ln_dn) / (h * h)
    h_su = (g_up - g_dn) / (2.0 * h)
    c0 = complex(pupil_mode_overlap((0.0, 0.0), iris_fraction=iris_fraction))
    sigma_s, sigma_u = float(sky_tilt_lambda_over_d), sigma_tilt * tilt_scale
    factor = math.sqrt(peak_efficiency) * c / c0
    basis = np.stack([sigma_s * g_s, sigma_u * d_u])
    hessian = np.empty((2, 2, *u.shape), dtype=np.complex128)
    hessian[0, 0] = sigma_s**2 * h_ss
    hessian[0, 1] = hessian[1, 0] = sigma_s * sigma_u * h_su
    hessian[1, 1] = sigma_u**2 * h_uu
    return factor, basis, hessian


def _sky_tilt_jitter(
    state: SimulationState, p: GratingCoupler.Params, center_um: float
) -> tuple[float, str]:
    """Single-axis sky tilt RMS in ``lambda_c / d_sub`` and where it came from.

    An explicit parameter wins. Otherwise the AO stage's edge-to-edge tilt
    OPD over the sub-aperture is rescaled to the coupler center wavelength.
    The AO model holds atmospheric residuals only, not telescope vibration.
    """

    if p.sky_tilt_jitter_rms_lambda_over_d is not None:
        return float(p.sky_tilt_jitter_rms_lambda_over_d), "params"
    ao = state.wavefront.components.get("ao_residual")
    if not isinstance(ao, Mapping):
        return 0.0, "none (no AO residual upstream)"
    opd_nm = ao.get("subaperture_tilt_rms_edge_opd_nm")
    if opd_nm is None:
        raise ValueError(
            "injection.grating_coupler: the AO residual publishes no "
            "sub-aperture tilt (no photonic sub-aperture diameter); set "
            "sky_tilt_jitter_rms_lambda_over_d explicitly."
        )
    return (
        float(np.mean(opd_nm)) * 1.0e-3 / center_um,
        "wavefront.ao_residual.subaperture_tilt_rms_edge_opd_nm",
    )


def _passband_length_um(p: GratingCoupler.Params, center_um: float) -> float:
    if p.one_db_bandwidth_um is not None:
        return gc.passband_length_from_bandwidth_um(float(p.one_db_bandwidth_um), center_um)
    return gc.passband_length_um(
        center_um,
        float(p.mode_field_radius_um),
        float(p.group_index),
        math.radians(float(p.incidence_angle_deg)),
    )


def _diagnostics(
    p: GratingCoupler.Params,
    factor: NDArray[np.complex128],
    wl: NDArray[np.float64],
    center_um: float,
    length_um: float,
    jitter_basis: NDArray[np.complex128],
    sigma_dec: float,
    sigma_tilt: float,
) -> dict[str, object]:
    """Band-averaged efficiency, passband scales, and static coupler mismatch.

    Mismatch statistics are spreads across modes at each wavelength and arm,
    RMS over wavelengths and arms. The chromatic ones divide each coupler's
    factor by its value in the bin nearest the passband center, which a
    per-mode trim would remove.
    """

    nominal = p.peak_efficiency * np.exp(-gc.mismatch(wl, center_um, length_um) ** 2)
    amplitude = np.abs(factor)
    relative = factor / factor[:, [int(np.argmin(np.abs(wl - center_um)))], :]
    chromatic_log_amp = np.log(np.abs(relative))
    chromatic_phase = np.angle(relative)

    def spread(x: NDArray[np.float64]) -> float:
        return float(np.sqrt(np.mean(np.var(x, axis=0))))

    shift_nm_per_deg = None
    if p.group_index is not None and p.incidence_angle_deg is not None:
        shift_nm_per_deg = 1.0e3 * math.radians(1.0) * gc.passband_shift_per_tilt_um_per_rad(
            center_um, float(p.group_index), math.radians(float(p.incidence_angle_deg))
        )
    return {
        "center_wavelength_um": float(center_um),
        "passband_length_um": float(length_um),
        "one_db_bandwidth_um": float(gc.one_db_bandwidth_um(length_um, center_um)),
        "bandwidth_source": (
            "one_db_bandwidth_um" if p.one_db_bandwidth_um is not None else "physical"
        ),
        "band_averaged_efficiency": float(np.mean(amplitude**2)),
        "band_averaged_efficiency_nominal": float(np.mean(nominal)),
        "passband_shift_um_per_divergence": float(length_um),
        "passband_shift_nm_per_deg": shift_nm_per_deg,
        "static_amplitude_mismatch_rms": spread(amplitude / np.mean(amplitude, axis=0)),
        "static_chromatic_amplitude_mismatch_rms": spread(chromatic_log_amp),
        "static_chromatic_phase_mismatch_rms_rad": spread(chromatic_phase),
        "jitter_decenter_rms_mode_radii": sigma_dec,
        "jitter_tilt_rms_divergences": sigma_tilt,
        "jitter_basis_rms": tuple(
            float(np.sqrt(np.mean(np.abs(b) ** 2))) for b in jitter_basis
        ),
    }


__all__ = ["GratingCoupler", "JITTER_TERMS"]
