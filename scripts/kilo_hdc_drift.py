"""KILO characterization mode under slow leakage drift: broadband versus HDC.

For each known planet of the paper's target table this runs the upgraded KILO
pipeline once, in characterization mode with the AWG at R = 1e4 and
``characterization.hdc_ccf`` appended
(``examples/test/kilo_keck_6_upgraded_hdc_targets.toml``). Each run is tuned
for its own target: host J, distance, and spectral type, the host's angular
diameter (corrected catalog radius and distance, as the paper survey prices
it), the chip objective weights of the survey's cell at or above that diameter
(``survey_weights``), and the planet at
its separation a/d and quadrature contrast. It then evaluates the 4 h spectro
port SNR three ways as a function of the leakage drift fraction eps_d:

- broadband, no drift: the integrated spectro port SNR, behind the AWG's
  throughput like the CCF (``broadband_through_awg``; the submitted paper's
  broadband numbers were before it);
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

Target parameters follow the paper survey table (``outputs/paper.py``,
``examples/kilo_keck_6_upgraded_survey.toml``): the corrected catalog of
``kilo_keck_6_upgraded.toml``, separation a/d, and the Lambert contrast at
geometric albedo 0.3 with the planet at quadrature (phase angle 90 deg, phase
factor 1/pi), where its radial velocity relative to the star is the full
v_orb sin i. v_orb = sqrt(G M_star / a) with the catalog's st_mass. The
catalog has no inclinations, so ``TARGETS`` carries the measured ones of
transiting planets; the rest take sin i = pi/4, the isotropic mean. The
planet sits at position angle 0, as the survey's characterization curve does.

The detection mode chain runs in the same pipeline, so each target's result
also records ``performance.standard`` (detection SNR at the planet's
separation, throughput averaged over position angle) and ``performance.pdi``.

``characterization_variants`` repeats the spectro budget and both CCFs for
the tracking and trim cases of ``CASES``, the configured one included. Each
case reapplies ``characterization.spectro`` with changed params to the state
it saw in the run, then ``characterization.hdc_ccf`` to the result. These
options do not enter the retune, so the stage retunes the same chip, which is
asserted; the cost is one more retune per case.

Usage::

    uv run python scripts/kilo_hdc_drift.py            # all targets
    uv run python scripts/kilo_hdc_drift.py --targets "HD 219134 b"
    uv run python scripts/kilo_hdc_drift.py --replot results/paper_v2/hdc/<ts>/kilo_hdc_drift.json

Writes ``kilo_hdc_drift.json`` and ``kilo_hdc_drift.pdf`` under
``results/paper_v2/hdc/<timestamp>/`` (or ``--out``), with the generated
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
import time
import tomllib
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nullsim.catalogs import load_catalog
from nullsim.catalogs.exoplanets import host_angular_diameter_mas, host_stars
from nullsim.config import load_config
from nullsim.config.catalog import parse_catalog_block
from nullsim.outputs.plots._kilo_planet_overlay import planets_from_catalog
from nullsim.physics.hdc import continuum_filter
from nullsim.physics.spectra import constant_r_grid
from nullsim.physics.systematic_bandwidth import leakage_drift_variance
from nullsim.pipeline.runner import build_stage_instances, run
from nullsim.stages.characterization.hdc_ccf import HdcCcfStage
from nullsim.stages.characterization.spectro import SpectroCharacterization

REPO = Path(__file__).resolve().parent.parent
BASE_CONFIG = REPO / "examples" / "test" / "kilo_keck_6_upgraded_hdc_targets.toml"
# Source of the diameter-dependent chip objective weights (its zip axes).
SURVEY_CONFIG = REPO / "examples" / "kilo_keck_6_upgraded_survey.toml"
SPECTRA = REPO / "nullsim" / "data" / "spectra"

AU_M = 1.495978707e11
GM_SUN_M3_S2 = 1.32712440018e20

DRIFT_FRACTIONS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
DRIFT_TAUS_S = (600.0, 3600.0)
RV_SCAN_KMS = (0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0)
# Drift level at which the RV dependence is quoted: the gray-template CCF only
# feels the drift near this level.
REFERENCE_DRIFT = 1e-1

# Tracking and trim cases of the spectro port, as overrides of the configured
# characterization stage (tracking on the retuned mesh, setpoint trim on).
_NO_TRIM = {
    "spectro_setpoint_trim": False,
    "spectro_n_trim_modes": None,
    "spectro_trim_loop_bandwidth_hz": None,
}
CASES = {
    "configured": ({}, "the config as it is: fringe tracking rerun on the retuned "
                   "mesh and the spectrograph port's own setpoint trim with the "
                   "detection loop's setpoint count (12 for KILO); equals the "
                   "target's top-level broadband, ccf_earth, ccf_gray, and drift"),
    "one_setpoint": ({"spectro_n_trim_modes": 1}, "configured, with one trim setpoint"),
    "tracking_only": (_NO_TRIM, "tracking on the retuned mesh, no spectrograph setpoint trim"),
    "detection_tracking": (
        {"tracking_mesh": "detection", **_NO_TRIM},
        "the detection mesh's tracker residuals and no spectrograph trim (the "
        "assumption before 2026-12-10), on the same retuned mesh",
    ),
}
# Spectro payload keys of the tracking and trim recorded per case.
TRACKING_KEYS = (
    "tracking_mesh", "spectro_setpoint_trim", "spectro_n_trim_modes",
    "spectro_leak_fraction", "spectro_static_leak_fraction",
    "spectro_leak_fraction_without_trim", "spectro_trim_leakage",
    "spectro_trim_leakage_per_arm", "tracker_detection_mesh",
    "tracker_characterization_mesh", "tracker_rate_clipped",
    "planet_signal_rate_hz", "spectro_throughput",
)


@dataclass(frozen=True)
class Target:
    """A table planet, and its inclination when one is measured."""

    name: str
    # None: inclination unknown (RV only); sin i = pi/4, the isotropic mean.
    inclination_deg: float | None = None
    reference: str = "sin i = pi/4 (inclination unknown)"
    # Stellar template CSV for a host whose class the stage cannot resolve by name (F).
    star_template: Path | None = None


TARGETS = (
    # The table's four giants, for the gray template: reflected stellar lines at the planet's velocity.
    Target("51 Peg b"),
    Target("ups And b", star_template=SPECTRA / "stellar_f8v.csv"),
    Target("55 Cnc b"),
    Target("GJ 876 c"),
    Target("GJ 411 b"),
    Target("Barnard d"),
    Target("Barnard b"),
    Target("Barnard c"),
    Target("Gl 725 A b"),
    Target("GJ 15 A b"),
    Target("HD 219134 b", 85.05, "i: Gillon et al. 2017 (NatAs 1, 0056)"),
    Target("HD 219134 c", 87.28, "i: Gillon et al. 2017"),
    Target("GJ 338 B b"),
)


def survey_weights(diameter_mas: float) -> dict[str, float]:
    """Chip objective weights for retuning on this star: those of the survey's
    smallest cell diameter at or above it (the largest cell's beyond the grid).

    The survey zips four ``chip_opt`` weights with the stellar diameter. It
    prices a host between two cell diameters on both chips and keeps the
    better (``outputs/paper.py``), so for such a host detection may use the
    smaller chip while this retune uses the upper diameter's weights: a
    direct-retune convention, not the survey's choice. Every current target is
    below 2 mas, where the weights are the same on every cell.
    """

    axes = {
        a["param"]: a["values"]
        for a in tomllib.loads(SURVEY_CONFIG.read_text())["sweep"]
        if a.get("mode") == "zip"
    }
    diameters = axes.pop("scene.star.angular_diameter_mas")
    above = [i for i, d in enumerate(diameters) if d >= diameter_mas]
    i = min(above, key=lambda k: diameters[k]) if above else int(np.argmax(diameters))
    prefix = "pipeline.stages.chip_opt."
    return {p.removeprefix(prefix): v[i] for p, v in axes.items() if p.startswith(prefix)}


def target_scene(target: Target) -> dict[str, Any]:
    """Host and planet parameters as the paper survey derives them."""

    catalog_cfg = parse_catalog_block(load_config(BASE_CONFIG).catalog.exoplanets)
    planets = {
        p.name: p
        for p in planets_from_catalog(
            load_catalog(catalog_cfg),
            rule_version=catalog_cfg.classification_rule_version,
            min_altitude_deg=None,
            max_distance_pc=None,
            phase_convention="quadrature",
        )
    }
    planet = planets[target.name]
    catalog = pd.read_csv(catalog_cfg.snapshot_path, comment="#")
    row = catalog.loc[catalog["pl_name"] == target.name].iloc[0]
    host = host_stars(catalog.to_dict("records"))[row["hostname"]]
    diameter_mas, diameter_source = host_angular_diameter_mas(host)
    sma_au = float(row["pl_orbsmax"])
    v_orb_kms = math.sqrt(GM_SUN_M3_S2 * host.mass_msun / (sma_au * AU_M)) / 1e3
    sin_i = (
        math.pi / 4.0
        if target.inclination_deg is None
        else math.sin(math.radians(target.inclination_deg))
    )
    return {
        "name": target.name,
        "hostname": str(row["hostname"]),
        "host_jmag": float(row["sy_jmag"]),
        "distance_pc": float(row["sy_dist"]),
        "angular_diameter_mas": float(diameter_mas),
        "angular_diameter_source": diameter_source,
        "host_radius_rsun": host.radius_rsun,
        "host_mass_msun": host.mass_msun,
        "spectral_type": str(row["st_spectype"]),
        "sma_au": sma_au,
        "inclination_deg": target.inclination_deg,
        "sin_i": sin_i,
        "radius_rearth": float(planet.radius_rearth),
        "separation_mas": float(planet.separation_mas),
        "contrast": float(planet.contrast),
        "lambert_phase_convention": "quadrature",
        "orbital_velocity_kms": v_orb_kms,
        "radial_velocity_kms": v_orb_kms * sin_i,
        "chip_opt_weights": survey_weights(float(diameter_mas)),
        "reference": target.reference,
        "star_template": target.star_template and str(target.star_template),
    }


def write_config(scene: dict[str, Any], out_dir: Path, quick: bool) -> Path:
    slug = scene["name"].lower().replace(" ", "_")
    path = out_dir / "configs" / f"{slug}.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    # --quick: one restart for the detection chip (five in the paper config)
    # and for the spectro retune (three), so each step fits a loaded machine.
    # Numbers from it are a first pass; the leak of a one-restart retune can
    # only be worse than the paper config's best of three.
    chip_opt = {**scene["chip_opt_weights"], **({"n_restarts": 1} if quick else {})}
    quick_block = (
        '\n[[pipeline.stages]]\nid = "characterization"\nn_restarts = 1\n' if quick else ""
    )
    path.write_text(
        f'extends = "{BASE_CONFIG}"\n\n'
        f'[run]\nname = "kilo_keck_6_upgraded_hdc_{slug}"\n\n'
        "[scene.star]\n"
        f"jmag = {scene['host_jmag']!r}\n"
        f"distance_pc = {scene['distance_pc']!r}\n"
        f"angular_diameter_mas = {scene['angular_diameter_mas']!r}\n"
        f'spectral_type = "{scene["spectral_type"]}"\n'
        f'target = "{scene["hostname"]}"\n\n'
        "[scene.planet]\n"
        f"contrast = {scene['contrast']!r}\n"
        f"separation_mas = {scene['separation_mas']!r}\n"
        "position_angle_deg = 0.0\n"
        f"radial_velocity_kms = {scene['radial_velocity_kms']!r}\n"
        '\n[[pipeline.stages]]\nid = "chip_opt"\n'
        + "".join(f"{k} = {v!r}\n" for k, v in chip_opt.items())
        + quick_block
        + (f'\n[[pipeline.stages]]\nid = "hdc"\nstar_template = "{scene["star_template"]}"\n'
           if scene["star_template"] else "")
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


def optical_throughput(spectro: dict[str, Any]) -> float:
    """The throughput the spectro stage charged to its counts (1 before it
    published one)."""

    return float(spectro.get("broadband_optical_throughput", 1.0))


def exposure_s(spectro: dict[str, Any]) -> float:
    """The spectro integration time; before the stage published it, the
    counts carried no throughput and S over the planet rate recovers it."""

    t = spectro.get("integration_time_s")
    return float(t) if t is not None else spectro["S"] / spectro["planet_signal_rate_hz"]


def broadband_snr(spectro: dict[str, Any], eps_d: float, tau_s: float) -> float:
    """``performance.standard._compute_snr`` for the published spectro budget.

    The counts carry the AWG throughput when the stage ran with
    ``broadband_through_awg``; the published rates are before it.
    """

    base = (
        spectro["S"] + spectro["B"] + spectro["D"] + spectro["Sky"]
        + spectro["systematic_var"]
    )
    drift = leakage_drift_variance(
        drift_fraction=eps_d,
        leakage_rate_hz=optical_throughput(spectro) * spectro["leakage_rate_hz"],
        integration_time_s=exposure_s(spectro),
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
    """One finished pipeline state and a way to reapply the spectro and HDC
    stages to it."""

    def __init__(self, config_path: Path) -> None:
        resolved = load_config(config_path)
        result = run(resolved)
        self.state = result.state
        self.timings = {t.instance_id: t.elapsed_s for t in result.timings}
        self.cache_hits = result.cache_hit_count
        instances = build_stage_instances(resolved)
        hdc = next(i for i in instances if isinstance(i, HdcCcfStage))
        spectro = next(i for i in instances if isinstance(i, SpectroCharacterization))
        self._hdc_params = hdc.params_model.model_dump()
        self._hdc_context = hdc.context
        self._spectro_params = spectro.params_model.model_dump()
        self._spectro_context = spectro.context

    def hdc(
        self, rv_kms: float | None = None, state: Any = None, scans: bool = False, **overrides: Any
    ) -> dict[str, Any]:
        """Reapply characterization.hdc_ccf with changed params or planet RV,
        to the run's state or ``state``; ``scans`` keeps the configured SNR vs
        R and RV scans."""

        state = self.state if state is None else state
        if rv_kms is not None:
            state = replace(state, scene=replace(state.scene, planet_radial_velocity_kms=rv_kms))
        params = {**self._hdc_params, **overrides}
        if not scans:
            params |= {"snr_vs_r_points": 0, "rv_scan_points": 0}
        return _component(HdcCcfStage(params, self._hdc_context).apply(state), "characterization.hdc_ccf")

    def spectro(self, **overrides: Any) -> Any:
        """Reapply characterization.spectro with changed params to the state
        it saw in the run: the finished state up to its own result (the
        stages after it add only results components)."""

        names = list(self.state.results.components)
        first = next(i for i, n in enumerate(names) if n.startswith("characterization.spectro"))
        before = {n: self.state.results.components[n] for n in names[:first]}
        state = replace(self.state, results=replace(self.state.results, components=before))
        stage = SpectroCharacterization({**self._spectro_params, **overrides}, self._spectro_context)
        return stage.apply(state)


def _ccf_summary(hdc: dict[str, Any], spectro: dict[str, Any]) -> dict[str, Any]:
    t = hdc["integration_time_s"]
    b_w = abs(hdc["systematic_ccf_leakage"])
    # Drift-limited SNR ceilings (t << tau): S / (eps_d x leak projection).
    # The spectrograph throughput is common to S and B and cancels here.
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


def _broadband_summary(spectro: dict[str, Any]) -> dict[str, Any]:
    return {
        "snr_no_drift": spectro["snr"],
        # Rates before the spectrograph; S, B, Sky, systematic_var, and
        # the SNRs carry this throughput on every optical term.
        "broadband_optical_throughput": optical_throughput(spectro),
        "planet_signal_rate_hz": spectro["planet_signal_rate_hz"],
        "leakage_rate_hz": spectro["leakage_rate_hz"],
        "photon_noise_over_leak": 1.0 / math.sqrt(spectro["B"]),
        "spectro_leak_fraction": spectro["spectro_leak_fraction"],
        "spectro_throughput": spectro["spectro_throughput"],
        "eps_systematic": spectro["eps_systematic"],
        "awg_total_planet_rate_hz": spectro["awg_total_planet_rate_hz"],
        "S": spectro["S"],
        "B": spectro["B"],
        "D": spectro["D"],
        "Sky": spectro["Sky"],
        "systematic_var": spectro["systematic_var"],
        "spectro_disk_leak": spectro.get("spectro_disk_leak"),
        "optimization_success": spectro.get("optimization_success"),
        "candidate_valid": spectro.get("spectro_candidate_valid"),
    }


def _drift_rows(
    spectro: dict[str, Any], earth: dict[str, Any], gray: dict[str, Any]
) -> list[dict[str, Any]]:
    return [
        {
            "eps_d": eps_d,
            "tau_s": tau,
            "broadband_snr": broadband_snr(spectro, eps_d, tau),
            "ccf_snr_earth": ccf_snr(earth, eps_d, tau),
            "ccf_snr_gray": ccf_snr(gray, eps_d, tau),
        }
        for tau in DRIFT_TAUS_S
        for eps_d in DRIFT_FRACTIONS
    ]


def _case_summary(
    spectro: dict[str, Any], earth: dict[str, Any], gray: dict[str, Any]
) -> dict[str, Any]:
    """One tracking and trim case: the target's top-level budgets plus the
    spectro payload's tracking and trim keys."""

    return {
        "broadband": _broadband_summary(spectro),
        "ccf_earth": _ccf_summary(earth, spectro),
        "ccf_gray": _ccf_summary(gray, spectro),
        "drift": _drift_rows(spectro, earth, gray),
        "spectro": {key: spectro.get(key) for key in TRACKING_KEYS},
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

    t_bb = exposure_s(spectro)
    assert math.isclose(broadband_snr(spectro, 0.0, 600.0), spectro["snr"], rel_tol=1e-12)
    assert math.isclose(ccf_snr(earth, 0.0, 600.0), earth["ccf_snr"], rel_tol=1e-12)

    configured = _case_summary(spectro, earth, gray)
    variants = {"configured": configured}
    start = time.perf_counter()
    for case, (overrides, _) in CASES.items():
        if case == "configured":
            continue
        print(f"[{target.name}] case {case}", flush=True)
        state = target_run.spectro(**overrides)
        case_spectro = _component(state, "characterization.spectro")
        assert case_spectro["optimal_chip_params"] == spectro["optimal_chip_params"], (
            f"{case}: the retune differs from the configured run's"
        )
        variants[case] = _case_summary(
            case_spectro,
            target_run.hdc(state=state, scans=True),
            target_run.hdc(state=state, planet_template=str(gray_path)),
        )
    variants_time_s = time.perf_counter() - start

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
    perf = _component(target_run.state, "performance.standard")
    sens = _component(target_run.state, "sensitivity.detection_curve")
    pdi = _component(target_run.state, "performance.pdi")
    return {
        "target": scene,
        "config": str(config_path),
        "integration_time_s": t_bb,
        # Detection mode on the same chip, planet at the scene separation with
        # the dark-port throughput averaged over position angle.
        "detection": {
            key: perf[key]
            for key in (
                "snr", "S", "B", "D", "Sky", "systematic_var", "planet_rate_hz",
                "leakage_rate_hz", "planet_dark_throughput_used", "null_depth_effective",
                "n_dark_ports", "integration_time_s",
            )
            if key in perf
        }
        | {
            "ideal_chip_null_depth": sens.get("ideal_chip_null_depth"),
            "realized_null_depth": sens.get("realized_null_depth"),
            "disk_null_floor": sens.get("disk_null_floor"),
        },
        "pdi_stage": {k: v for k, v in pdi.items() if k != "source_model"},
        "broadband": configured["broadband"],
        "ccf_earth": configured["ccf_earth"],
        "ccf_gray": configured["ccf_gray"],
        "ccf_gray_no_telluric": _ccf_summary(gray_no_telluric, spectro),
        # Share of the gray-template |B_w| that the line-free chromatic leak
        # shape alone produces; the remainder is line overlap (stellar lines in
        # the leak at zero velocity, and tellurics common to leak and planet).
        "gray_smooth_leak_share_of_b_w": abs(smooth_leak_projection(gray)) / b_w,
        "drift": configured["drift"],
        "rv_scan_gray": rv_scan,
        "characterization_variants": variants,
        "stage_timings_s": target_run.timings,
        "stage_cache_hits": target_run.cache_hits,
        "characterization_variants_time_s": variants_time_s,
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
    colors = plt.get_cmap("tab10").colors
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

    out_dir = args.out or REPO / "results" / "paper_v2" / "hdc" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_gray_template(out_dir)
    known = {t.name for t in TARGETS}
    unknown = sorted(set(args.targets) - known)
    if unknown:
        parser.error(f"unknown targets {unknown}; known: {sorted(known)}")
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
            "position angle 0, RV = sqrt(G M_star / a) x sin i (sin i = pi/4 "
            "when unknown). Contrast is the survey's Lambert value at A_g = 0.3 "
            "and phase factor 1/pi. Star at its catalog angular diameter, chip "
            "objective weights by the survey's diameter rule."
        ),
        # Every case retunes the same chip (asserted) and differs only in the
        # tracking and trim its leak is priced with.
        "characterization_variants": {case: text for case, (_, text) in CASES.items()},
        "targets": results,
    }
    json_path = out_dir / "kilo_hdc_drift.json"
    # Arrays (per-arm trims, tracker residuals) as lists, numpy scalars as numbers.
    json_path.write_text(json.dumps(payload, indent=2, default=lambda o: o.tolist()))
    plot(results, out_dir / "kilo_hdc_drift.pdf")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
