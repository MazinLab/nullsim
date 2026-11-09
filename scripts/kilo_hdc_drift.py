"""KILO characterization mode under slow leakage drift: broadband versus HDC.

For each headline target (HD 219134 b and c, GJ 338 B b, Wolf 1061 c) this
runs the kilo_keck_6 pipeline once, in characterization mode with the AWG at
R = 1e4 and ``characterization.hdc_ccf`` appended
(``examples/test/kilo_keck_6_hdc_targets.toml``), and then evaluates the 4 h
spectro port SNR three ways as a function of the leakage drift fraction eps_d:

- broadband, no drift: the integrated spectro port SNR of the submitted paper;
- broadband with drift: ``performance.standard._compute_snr`` with eps_d;
- matched filter cross correlation with the same drift, Earth and gray albedo.

The drift only enters the last accounting step, so it is applied to the
finished state rather than by rerunning (or sweeping) the pipeline: a sweep
reseeds every upstream stage and would mix run to run scatter into the
comparison. Both drift terms come from the published payloads through the
same ``leakage_drift_variance`` the stages call, so the numbers are what the
stages would report with those params set. The gray template, the telluric
and velocity variants, and the RV dependence come from reapplying the
``characterization.hdc_ccf`` stage to the finished state with changed params.

Target parameters follow the paper survey table (``outputs/paper.py``):
separation a/d and the orbit-averaged Lambert contrast at geometric albedo 0.3
from the packaged catalog via ``load_planets``. The catalog has no periods,
inclinations, or stellar diameters, so those are the literature values in
``TARGETS``. The planet is placed at quadrature (projected separation a, phase
angle 90 deg, Lambert phase 1/pi, equal to the orbit average used for the
contrast to 1e-4), where its radial velocity relative to the star is the full
v_orb sin i.

Usage::

    uv run python scripts/kilo_hdc_drift.py            # all four targets
    uv run python scripts/kilo_hdc_drift.py --targets "HD 219134 b"
    uv run python scripts/kilo_hdc_drift.py --replot results/kilo_hdc_drift/<ts>/kilo_hdc_drift.json

Writes ``kilo_hdc_drift.json`` and ``kilo_hdc_drift.pdf`` under
``results/kilo_hdc_drift/<timestamp>/`` (or ``--out``), with the generated
per-target configs beside them. Each target is one pipeline run; the detection
chip and spectro retune optimizations dominate it, and they rerun per target
because the scene enters every cache key. ``--quick`` cuts both to one
restart for a first pass on a loaded machine. On a shared machine set
``OMP_NUM_THREADS=1``: the optimizers work on 24-mode matrices, and a full
OpenMP pool spends its time in barriers when the cores are oversubscribed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nullsim.config import load_config
from nullsim.outputs.plots._kilo_planet_overlay import load_planets
from nullsim.outputs.plots.detection_space import _BUNDLED_PLANET_CATALOG
from nullsim.physics.hdc import continuum_filter
from nullsim.physics.spectra import constant_r_grid
from nullsim.physics.systematic_bandwidth import leakage_drift_variance
from nullsim.pipeline.runner import build_stage_instances, run
from nullsim.stages.characterization.hdc_ccf import HdcCcfStage

REPO = Path(__file__).resolve().parent.parent
BASE_CONFIG = REPO / "examples" / "test" / "kilo_keck_6_hdc_targets.toml"

AU_KM = 1.495978707e8
DAY_S = 86400.0
R_SUN_M = 6.957e8
PC_M = 3.0856775814913673e16
RAD_TO_MAS = 180.0 / math.pi * 3600.0e3

DRIFT_FRACTIONS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
DRIFT_TAUS_S = (600.0, 3600.0)
RV_SCAN_KMS = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0)
# Drift level at which the RV dependence is quoted: the gray-template CCF only
# feels the drift near this level.
REFERENCE_DRIFT = 1e-1


@dataclass(frozen=True)
class Target:
    """Literature parameters the packaged catalog does not carry."""

    name: str
    star_template: str
    spectral_type: str
    period_d: float
    # None: inclination unknown (RV only); sin i = pi/4, the isotropic mean.
    inclination_deg: float | None
    # Limb-darkened angular diameter, measured or 2 R_star / d.
    angular_diameter_mas: float
    reference: str


def _diameter_mas(radius_rsun: float, distance_pc: float) -> float:
    return 2.0 * radius_rsun * R_SUN_M / (distance_pc * PC_M) * RAD_TO_MAS


TARGETS = (
    Target(
        "HD 219134 b", "K", "K3V", 3.092926, 85.05, 1.106,
        "P, i: Gillon et al. 2017 (NatAs 1, 0056); theta_LD: Boyajian et al. "
        "2012 (ApJ 757, 112)",
    ),
    Target(
        "HD 219134 c", "K", "K3V", 6.76458, 87.28, 1.106,
        "P, i: Gillon et al. 2017; theta_LD: Boyajian et al. 2012",
    ),
    Target(
        "GJ 338 B b", "M", "M0V", 24.45, None, _diameter_mas(0.58, 6.33256),
        "P: Gonzalez-Alvarez et al. 2020 (A&A 637, A93); theta from R = 0.58 "
        "R_sun",
    ),
    Target(
        "Wolf 1061 c", "M", "M3V", 17.867, None, _diameter_mas(0.307, 4.30592),
        "P: Wright et al. 2016 (ApJL 817, L20); theta from R = 0.307 R_sun",
    ),
)


def target_scene(target: Target) -> dict[str, Any]:
    """Host and planet parameters, catalog-consistent with the paper tables."""

    planets = {p.name: p for p in load_planets(_BUNDLED_PLANET_CATALOG)}
    planet = planets[target.name]
    catalog = pd.read_csv(_BUNDLED_PLANET_CATALOG, comment="#")
    row = catalog.loc[catalog["pl_name"] == target.name].iloc[0]
    sma_au = float(row["pl_orbsmax"])
    v_orb_kms = 2.0 * math.pi * sma_au * AU_KM / (target.period_d * DAY_S)
    sin_i = (
        math.pi / 4.0
        if target.inclination_deg is None
        else math.sin(math.radians(target.inclination_deg))
    )
    return {
        "name": target.name,
        "host_jmag": float(row["sy_jmag"]),
        "distance_pc": float(row["sy_dist"]),
        "angular_diameter_mas": target.angular_diameter_mas,
        "spectral_type": target.spectral_type,
        "star_template": target.star_template,
        "sma_au": sma_au,
        "period_d": target.period_d,
        "inclination_deg": target.inclination_deg,
        "sin_i": sin_i,
        "radius_rearth": float(planet.radius_rearth),
        "separation_mas": float(planet.separation_mas),
        "contrast": float(planet.contrast),
        "orbital_velocity_kms": v_orb_kms,
        "radial_velocity_kms": v_orb_kms * sin_i,
        "reference": target.reference,
    }


def write_config(scene: dict[str, Any], out_dir: Path, quick: bool) -> Path:
    slug = scene["name"].lower().replace(" ", "_")
    path = out_dir / "configs" / f"{slug}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    # --quick: one restart for the detection chip (five in the paper config)
    # and for the spectro retune (three), so each step fits a loaded machine.
    # Numbers from it are a first pass; the leak of a one-restart retune can
    # only be worse than the paper config's best of three.
    quick_block = (
        '\n[[pipeline.stages]]\nid = "chip_opt"\nn_restarts = 1\n'
        '\n[[pipeline.stages]]\nid = "characterization"\nn_restarts = 1\n'
        if quick
        else ""
    )
    path.write_text(
        f'extends = "{BASE_CONFIG}"\n\n'
        f'[run]\nname = "kilo_keck_6_hdc_{slug}"\n\n'
        "[scene.star]\n"
        f"jmag = {scene['host_jmag']!r}\n"
        f"distance_pc = {scene['distance_pc']!r}\n"
        f"angular_diameter_mas = {scene['angular_diameter_mas']!r}\n"
        f'spectral_type = "{scene["spectral_type"]}"\n'
        f'target = "{scene["name"][:-2]}"\n\n'
        "[scene.planet]\n"
        f"contrast = {scene['contrast']!r}\n"
        f"separation_mas = {scene['separation_mas']!r}\n"
        "position_angle_deg = 0.0\n"
        f"radial_velocity_kms = {scene['radial_velocity_kms']!r}\n"
        + quick_block
    )
    return path


def write_gray_template(out_dir: Path) -> Path:
    """A featureless albedo on the packaged templates' grid (J band only).

    A gray planet still carries the Doppler-shifted stellar lines, which is
    the signal that survives without any planetary absorption feature.
    """

    path = out_dir / "gray_albedo.csv"
    grid = constant_r_grid(1.0, 1.5, 90_000.0)
    lines = [
        "# kind: albedo",
        "# source: featureless (gray) albedo written by scripts/kilo_hdc_drift.py",
        "# lsf_resolving_power: 30000",
        "# sampling_resolving_power: 90000",
        "wavelength_um,value",
    ]
    lines += [f"{w:.10f},1.0" for w in grid]
    path.write_text("\n".join(lines) + "\n")
    return path


def _component(state: Any, prefix: str, index: int = -1) -> dict[str, Any]:
    names = [n for n in state.results.components if n.startswith(prefix)]
    return state.results.components[names[index]]


def _snr(signal: float, variance: float) -> float:
    return signal / math.sqrt(variance) if variance > 0.0 and signal > 0.0 else 0.0


def broadband_snr(spectro: dict[str, Any], eps_d: float, tau_s: float) -> float:
    """``performance.standard._compute_snr`` for the published spectro budget."""

    t = spectro["S"] / spectro["planet_signal_rate_hz"]
    base = (
        spectro["S"] + spectro["B"] + spectro["D"] + spectro["Sky"]
        + spectro["systematic_var"]
    )
    drift = leakage_drift_variance(
        drift_fraction=eps_d,
        leakage_rate_hz=spectro["leakage_rate_hz"],
        integration_time_s=t,
        correlation_time_s=tau_s,
    )
    return _snr(spectro["S"], base + drift)


def ccf_snr(hdc: dict[str, Any], eps_d: float, tau_s: float) -> float:
    """``matched_filter_ccf`` SNR for the published budget at drift eps_d."""

    drift = leakage_drift_variance(
        drift_fraction=eps_d,
        leakage_rate_hz=abs(hdc["systematic_ccf_leakage"]),
        integration_time_s=hdc["integration_time_s"],
        correlation_time_s=tau_s,
    )
    return _snr(
        hdc["ccf_signal_counts"],
        hdc["ccf_photon_var_counts"] + hdc["ccf_systematic_var_counts"] + drift,
    )


def smooth_leak_projection(hdc: dict[str, Any]) -> float:
    """B_w with the leak replaced by its line-free chromatic shape.

    The coarse leak (stellar rate x leak fraction, no photospheric or telluric
    lines) is laid on the channel grid, scaled to the same band total as the
    channelized leak, filtered on the same admitted islands, and projected on
    the same weights. What it leaves is the share of B_w that the smooth
    chromatic shape of the leak sets; the rest comes from lines.
    """

    edges = hdc["ccf_channel_edges_um"]
    centers = hdc["ccf_channel_centers_um"]
    coarse = hdc["coarse_stellar_rate_hz"] * hdc["coarse_leak_fraction"]
    density = np.interp(centers, hdc["coarse_wavelength_um"], coarse / hdc["coarse_bin_width_um"])
    leak = density * np.diff(edges)
    leak *= hdc["ccf_leak_rate_hz_per_channel"].sum() / leak.sum()
    admitted = np.flatnonzero(hdc["ccf_admitted_mask_per_channel"])
    width = hdc["continuum_filter_width_res_elements"]
    filtered = np.zeros_like(leak)
    for island in np.split(admitted, np.flatnonzero(np.diff(admitted) != 1) + 1):
        filtered[island] = continuum_filter(leak[island], width)
    return float(np.dot(hdc["template_weights_per_channel"], filtered))


class TargetRun:
    """One finished pipeline state and a way to reapply the HDC stage to it."""

    def __init__(self, config_path: Path) -> None:
        resolved = load_config(config_path)
        result = run(resolved)
        self.state = result.state
        self.timings = {t.instance_id: t.elapsed_s for t in result.timings}
        self.cache_hits = result.cache_hit_count
        hdc = next(i for i in build_stage_instances(resolved) if isinstance(i, HdcCcfStage))
        self._hdc_params = hdc.params_model.model_dump()
        self._hdc_context = hdc.context

    def hdc(self, rv_kms: float | None = None, **overrides: Any) -> dict[str, Any]:
        """Reapply characterization.hdc_ccf with changed params or planet RV."""

        state = self.state
        if rv_kms is not None:
            state = replace(state, scene=replace(state.scene, planet_radial_velocity_kms=rv_kms))
        params = {**self._hdc_params, "snr_vs_r_points": 0, "rv_scan_points": 0, **overrides}
        return _component(HdcCcfStage(params, self._hdc_context).apply(state), "characterization.hdc_ccf")


def _ccf_summary(hdc: dict[str, Any], spectro: dict[str, Any]) -> dict[str, Any]:
    t = hdc["integration_time_s"]
    b_w = abs(hdc["systematic_ccf_leakage"])
    # Drift-limited SNR ceilings (t << tau): S / (eps_d x leak projection).
    broadband_ceiling = spectro["planet_signal_rate_hz"] / spectro["leakage_rate_hz"]
    ccf_ceiling = hdc["ccf_signal_counts"] / (b_w * t)
    return {
        "ccf_snr_no_drift": hdc["ccf_snr"],
        "ccf_snr_photon_limited": hdc["ccf_snr_photon_limited"],
        "ccf_systematic_rejection": hdc["ccf_systematic_rejection"],
        "systematic_ccf_leakage_hz": hdc["systematic_ccf_leakage"],
        "ccf_signal_counts": hdc["ccf_signal_counts"],
        # The mean leak's template projection in units of the planet signal:
        # a static leak-model error of fraction delta biases the statistic by
        # delta times this, in planet-signal units.
        "leak_projection_over_signal": b_w * t / hdc["ccf_signal_counts"],
        "drift_ceiling_gain_over_broadband": ccf_ceiling / broadband_ceiling,
        "self_subtraction_factor": hdc["self_subtraction_factor"],
        "n_channels_used": hdc["n_channels_used"],
        "telluric_masked_fraction": hdc["telluric_masked_fraction"],
        "detected_planet_rate_hz": hdc["detected_planet_rate_hz"],
        "detected_leak_rate_hz": hdc["detected_leak_rate_hz"],
        "rv_scan_localization_grade": hdc.get("rv_scan_localization_grade_modeled_leak"),
    }


def analyze_target(target: Target, out_dir: Path, quick: bool) -> dict[str, Any]:
    scene = target_scene(target)
    config_path = write_config(scene, out_dir, quick)
    print(f"[{target.name}] running {config_path.name}", flush=True)
    target_run = TargetRun(config_path)
    spectro = _component(target_run.state, "characterization.spectro")
    earth = _component(target_run.state, "characterization.hdc_ccf")
    gray_path = out_dir / "gray_albedo.csv"
    gray = target_run.hdc(planet_template=str(gray_path))
    gray_no_telluric = target_run.hdc(planet_template=str(gray_path), telluric_template=None)

    t_bb = spectro["S"] / spectro["planet_signal_rate_hz"]
    assert math.isclose(broadband_snr(spectro, 0.0, 600.0), spectro["snr"], rel_tol=1e-12)
    assert math.isclose(ccf_snr(earth, 0.0, 600.0), earth["ccf_snr"], rel_tol=1e-12)

    drift = []
    for tau in DRIFT_TAUS_S:
        for eps_d in DRIFT_FRACTIONS:
            drift.append(
                {
                    "eps_d": eps_d,
                    "tau_s": tau,
                    "broadband_snr": broadband_snr(spectro, eps_d, tau),
                    "ccf_snr_earth": ccf_snr(earth, eps_d, tau),
                    "ccf_snr_gray": ccf_snr(gray, eps_d, tau),
                }
            )

    rv_scan = []
    for rv in RV_SCAN_KMS:
        variant = target_run.hdc(rv_kms=rv, planet_template=str(gray_path))
        summary = _ccf_summary(variant, spectro)
        rv_scan.append(
            {
                "rv_kms": rv,
                "ccf_snr_no_drift": variant["ccf_snr"],
                "ccf_snr_ref_drift": ccf_snr(variant, REFERENCE_DRIFT, DRIFT_TAUS_S[0]),
                "ccf_systematic_rejection": variant["ccf_systematic_rejection"],
                "leak_projection_over_signal": summary["leak_projection_over_signal"],
                "drift_ceiling_gain_over_broadband": summary["drift_ceiling_gain_over_broadband"],
            }
        )

    b_w = abs(gray["systematic_ccf_leakage"])
    return {
        "target": scene,
        "config": str(config_path),
        "integration_time_s": t_bb,
        "broadband": {
            "snr_no_drift": spectro["snr"],
            "planet_signal_rate_hz": spectro["planet_signal_rate_hz"],
            "leakage_rate_hz": spectro["leakage_rate_hz"],
            "photon_noise_over_leak": 1.0 / math.sqrt(spectro["B"]),
            "spectro_leak_fraction": spectro["spectro_leak_fraction"],
            "spectro_throughput": spectro["spectro_throughput"],
            "eps_systematic": spectro["eps_systematic"],
            "awg_total_planet_rate_hz": spectro["awg_total_planet_rate_hz"],
        },
        "ccf_earth": _ccf_summary(earth, spectro),
        "ccf_gray": _ccf_summary(gray, spectro),
        "ccf_gray_no_telluric": _ccf_summary(gray_no_telluric, spectro),
        # Share of the gray-template |B_w| that the line-free chromatic leak
        # shape alone produces; the remainder is line overlap (stellar lines in
        # the leak at zero velocity, and tellurics common to leak and planet).
        "gray_smooth_leak_share_of_b_w": abs(smooth_leak_projection(gray)) / b_w,
        "drift": drift,
        "rv_scan_gray": rv_scan,
        "stage_timings_s": target_run.timings,
        "stage_cache_hits": target_run.cache_hits,
    }


def plot(results: list[dict[str, Any]], path: Path, tau_s: float = DRIFT_TAUS_S[0]) -> None:
    import matplotlib.pyplot as plt

    from nullsim.outputs.styles import apply_publication_style

    apply_publication_style()
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
        }
    )
    colors = ("#2b6cb0", "#6aa5e0", "#b02060", "#2f9e44")
    fig, ax = plt.subplots(figsize=(3.4, 3.2), constrained_layout=True)
    floor = 1e-5  # where eps_d = 0 is drawn on the log axis
    for result, color in zip(results, colors, strict=False):
        rows = [r for r in result["drift"] if r["tau_s"] == tau_s]
        eps = np.array([max(r["eps_d"], floor) for r in rows])
        name = result["target"]["name"]
        ax.plot(eps, [r["broadband_snr"] for r in rows], "-o", color=color, ms=2.5, lw=1.1, label=name)
        ax.plot(eps, [r["ccf_snr_earth"] for r in rows], ":", color=color, lw=1.1)
        ax.plot(eps, [r["ccf_snr_gray"] for r in rows], "--", color=color, lw=1.1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Leakage drift fraction $\epsilon_d$")
    ax.set_ylabel("4 h SNR")
    ticks = [floor, 1e-4, 1e-3, 1e-2, 1e-1]
    ax.set_xticks(ticks, ["0", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])
    ax.minorticks_off()
    ax.axhline(5.0, color="0.6", lw=0.6, ls=":")
    handles, labels = ax.get_legend_handles_labels()
    style = [
        plt.Line2D([], [], color="0.3", ls="-", marker="o", ms=2.5, lw=1.1),
        plt.Line2D([], [], color="0.3", ls=":", lw=1.1),
        plt.Line2D([], [], color="0.3", ls="--", lw=1.1),
    ]
    ax.legend(
        handles + style,
        labels + ["broadband", "CCF, Earth albedo", "CCF, gray albedo"],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        ncol=2,
        handlelength=2.2,
        columnspacing=0.8,
    )
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", nargs="*", default=[t.name for t in TARGETS])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--replot", type=Path, default=None, help="redraw the figure from a JSON")
    parser.add_argument("--quick", action="store_true", help="one restart for chip_opt and the spectro retune (first pass under load)")
    args = parser.parse_args()

    if args.replot is not None:
        results = json.loads(args.replot.read_text())["targets"]
        plot(results, args.replot.with_suffix(".pdf"))
        return

    out_dir = args.out or REPO / "results" / "kilo_hdc_drift" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_gray_template(out_dir)
    chosen = [t for t in TARGETS if t.name in args.targets]
    results = [analyze_target(t, out_dir, args.quick) for t in chosen]
    payload = {
        "base_config": str(BASE_CONFIG),
        "quick_one_restart_chip_opt_and_retune": args.quick,
        "drift_fractions": DRIFT_FRACTIONS,
        "drift_correlation_times_s": DRIFT_TAUS_S,
        "reference_drift_fraction": REFERENCE_DRIFT,
        "assumptions": (
            "Planet at quadrature: projected separation a, phase angle 90 deg, "
            "RV = 2 pi a / P x sin i (sin i = pi/4 when unknown). Contrast is "
            "the paper-table orbit-averaged Lambert value at A_g = 0.3."
        ),
        "targets": results,
    }
    json_path = out_dir / "kilo_hdc_drift.json"
    json_path.write_text(json.dumps(payload, indent=2, default=float))
    plot(results, out_dir / "kilo_hdc_drift.pdf")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
