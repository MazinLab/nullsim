"""Proxima b O2 A band: O2 detection significance over velocity and resolving power.

Drives ``characterization.hdc_ccf`` on the native-content O2 templates over

* planet-star velocity over the physical range of Proxima b's orbit (star at
  its systemic velocity) x spectrograph resolving power, and
* observing epoch (barycentric correction) x orbital phase at the two
  quadratures x inclination, in observable terms, at R = 30000 and 120000.

Two velocities enter separately: the star relative to the telluric frame
(``star_telluric_rv_kms`` = systemic - barycentric correction) moves the
stellar lines of the leak and of the reflected light, and the planet relative
to the star (``scene.planet.radial_velocity_kms``) moves the planet's own
lines.

Modes:

``--config PATH``  run the config once (upstream stages come from the cache)
    and re-run only the HDC stage at each grid point on the final state, with
    that stage's own templates and exposure from the config.
``--synthetic``    no chip: a fixed, stated photon budget (below) on a flat
    coarse band, for exercising the HDC physics directly. SNRs are per unit
    planet coupling: the planet rate is far below the leak, so the SNR scales
    linearly with the planet's single-mode coupling factor.

Two numbers per point, both from the stage:

``o2_snr``   ``species_detection_snr`` with ``earth_o2_no_o2`` as the planet
    without the species: the matched filter for Earth's albedo against the
    same PSG atmosphere with O2 removed, at one intrinsic normalization,
    through the production continuum filter, telluric mask, and noise model.
    The significance of the O2 lines alone.
``ccf_snr``  the whole-planet detection statistic, which also counts the
    reflected stellar lines and the telluric imprint on the planet's light.

The continuum filter is held at a fixed 0.77 nm (30 elements at R = 30000):
a width fixed in resolution elements narrows with R and starts eating the
O2 lines themselves above R ~ 60000.

Usage::

    uv run python scripts/nayra_o2_hdc_study.py --synthetic
    uv run python scripts/nayra_o2_hdc_study.py --config examples/nayra_eelt_o2_proxima.toml
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nullsim.physics.photometry import photon_rate_per_m2_per_bin  # noqa: E402
from nullsim.pipeline import RunContext, Scene, SimulationState  # noqa: E402
from nullsim.stages.characterization.hdc_ccf import HdcCcfStage  # noqa: E402

# Proxima b (Anglada-Escude et al. 2016; Faria et al. 2022) and Proxima
# (systemic RV, Kervella et al. 2017). Orbital speed 2 pi a / P.
SYSTEMIC_RV_KMS = -22.204
SEMI_MAJOR_AXIS_AU = 0.04856
PERIOD_D = 11.1868
ORBITAL_SPEED_KMS = 2.0 * math.pi * SEMI_MAJOR_AXIS_AU * 1.495978707e8 / (PERIOD_D * 86400.0)
# Earth's orbital speed projected on Proxima's line of sight, ecliptic latitude
# -44.8 deg: the barycentric correction spans about +-21 km/s over a year.
BARYCENTRIC_AMPLITUDE_KMS = 29.78 * math.cos(math.radians(44.8))

# R = 240000 is left out: the stage documents that range as template limited.
R_VALUES = (30_000.0, 60_000.0, 120_000.0)
EPOCH_R_VALUES = (30_000.0, 120_000.0)
# Planet-star velocities: a grid inside the orbital speed plus +-v_orb, and the
# config's own planet velocity is added at run time.
PLANET_STAR_GRID_KMS = (-40.0, -35.0, -30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0,
                        5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0)
BERV_KMS = (-21.0, -10.0, 0.0, 10.0, 21.0)
INCLINATIONS_DEG = (90.0, 60.0, 30.0)

# P branch of the O2 A band (762.5-771.2 nm in the telluric frame) with room
# for +-90 km/s of planet shift, and the P+R window the Proxima config uses.
P_WINDOW_UM = (0.7620, 0.7716)
PR_WINDOW_UM = (0.7590, 0.7716)

# ---- synthetic budget (stated assumptions, not pipeline outputs) ----------
SYN_BAND_UM = (0.745, 0.780)
SYN_N_BINS = 20
SYN_IC_MAG = 7.41
SYN_AREA_M2 = 18 * math.pi * (7.13 / 2.0) ** 2
SYN_THROUGHPUT_TO_SPECTROGRAPH = 0.1  # sky to spectro port entrance, pre-null
SYN_SPECTROGRAPH_THROUGHPUT = 0.5
# Spectro-port stellar leak as a fraction of the star at full planet coupling:
# the AO halo floor with the O2 chip pointed at the planet.
SYN_LEAK_FRACTION = 5.0e-6
SYN_PLANET_CONTRAST = 8.9e-8  # Proxima b at quadrature, Earth-like albedo
SYN_PLANET_THROUGHPUT = 1.0  # unit planet coupling; SNRs scale linearly with it
SYN_INTEGRATION_S = 8 * 3600.0

PLANET_TEMPLATE = "earth_o2"
PLANET_WITHOUT_O2 = "earth_o2_no_o2"
STAR_TEMPLATE = "m55v_o2"
TELLURIC_TEMPLATE = "armazones_o2"
FILTER_RES_ELEMENTS_AT_30000 = 30


def _context(tmp: Path, source_path: Path | None = None) -> RunContext:
    return RunContext(
        rng=np.random.default_rng(0),
        config_hash="o2-study",
        sweep_coord_tuple=(),
        instance_id="o2_study",
        run_dir=tmp,
        source_path=source_path,
    )


def _synthetic_state(window_um: tuple[float, float]) -> SimulationState:
    lo, hi = SYN_BAND_UM
    width = (hi - lo) / SYN_N_BINS
    wl = lo + width * (np.arange(SYN_N_BINS) + 0.5)
    stellar_bin = (
        photon_rate_per_m2_per_bin(SYN_IC_MAG, 0.5 * (lo + hi), width, band="I")
        * SYN_AREA_M2
        * SYN_THROUGHPUT_TO_SPECTROGRAPH
    )
    stellar = np.full(SYN_N_BINS, stellar_bin)
    total = float(stellar.sum())
    planet = SYN_PLANET_CONTRAST * total * SYN_PLANET_THROUGHPUT
    leak = SYN_LEAK_FRACTION * total
    fraction = (window_um[1] - window_um[0]) / (hi - lo)
    detected = SYN_SPECTROGRAPH_THROUGHPUT * fraction
    payload = {
        "wavelengths_m": tuple(float(w) * 1e-6 for w in wl),
        "detected_stellar_rate_by_wavelength_hz": stellar,
        "spectro_planet_throughput_per_wavelength": np.full(SYN_N_BINS, SYN_PLANET_THROUGHPUT),
        "spectro_static_leak_fraction_per_wavelength": np.full(SYN_N_BINS, SYN_LEAK_FRACTION),
        "realized_spectro_floor": 0.0,
        "planet_signal_rate_hz": planet,
        "leakage_rate_hz": leak,
        "eps_systematic": 0.0,
        "servo_bw_hz": 100.0,
        "with_fringe_tracking": True,
        "S": planet * SYN_INTEGRATION_S,
        "B": leak * SYN_INTEGRATION_S,
        "spectrograph": "awg",
        "awg_resolving_power": 120_000.0,
        "awg_total_planet_rate_hz": planet * detected,
        "awg_total_leakage_rate_hz": leak * detected,
        "awg_total_sky_rate_hz": 0.0,
        "awg": {
            "pixels_per_resolution_element": 2,
            "dark_rate_hz_per_bin_total": 0.0,
            "throughput": SYN_SPECTROGRAPH_THROUGHPUT,
            "free_spectral_range_fraction": fraction,
            "bin_edges_m": np.linspace(window_um[0] * 1e-6, window_um[1] * 1e-6, 201),
        },
    }
    state = SimulationState.empty({"wavelength_grid_um": tuple(float(w) for w in wl)})
    state = replace(
        state,
        scene=Scene(
            star_jmag=5.357,
            star_spectral_type="M5.5V",
            planet_contrast=SYN_PLANET_CONTRAST,
            planet_separation_mas=37.0,
            planet_position_angle_deg=0.0,
            planet_radial_velocity_kms=0.0,
            # The track mean altitude the telluric template was computed for
            # (airmass 1.41), so the template is used at its own airmass.
            altitude_deg=math.degrees(math.asin(1.0 / 1.41)),
        ),
    )
    return replace(state, results=state.results.add_component("characterization.spectro", payload))


class _Study:
    """One upstream state plus the HDC parameters every point shares."""

    def __init__(
        self, state: SimulationState, base_params: dict, tmp: Path, source: Path | None
    ) -> None:
        self.state = state
        self.base_params = base_params
        self.tmp = tmp
        self.source = source

    def point(
        self, resolving_power: float, star_rv_kms: float, planet_rv_kms: float
    ) -> dict:
        """The payload this point's HDC stage adds, never an earlier one."""

        params = {
            **self.base_params,
            "resolving_power": resolving_power,
            "star_telluric_rv_kms": star_rv_kms,
            "continuum_filter_width_res_elements": round(
                FILTER_RES_ELEMENTS_AT_30000 * resolving_power / 30_000.0
            ),
            "snr_vs_r_points": 0,
            "rv_scan_points": 0,
        }
        state = replace(
            self.state,
            scene=replace(self.state.scene, planet_radial_velocity_kms=planet_rv_kms),
        )
        before = set(state.results.components)
        stage = HdcCcfStage(params, _context(self.tmp, self.source))
        out = stage.apply(state).results.components
        (added,) = [name for name in out if name not in before]
        return out[added]


def _synthetic_study(window_um: tuple[float, float], tmp: Path) -> _Study:
    params = {
        "planet_template": PLANET_TEMPLATE,
        "planet_template_without_species": PLANET_WITHOUT_O2,
        "star_template": STAR_TEMPLATE,
        "telluric_template": TELLURIC_TEMPLATE,
        "integration_time_s": SYN_INTEGRATION_S,
    }
    return _Study(_synthetic_state(window_um), params, tmp, None)


def _config_study(config: Path, tmp: Path) -> _Study:
    """The configured run's final state and its own HDC stage parameters."""

    from nullsim.config import expand_sweeps, load_config
    from nullsim.pipeline import run

    cells = expand_sweeps(load_config(str(config)))
    if len(cells) != 1:
        raise SystemExit(f"{config} expands to {len(cells)} cells; give a single-cell config")
    resolved = cells[0].config
    specs = [s for s in resolved.pipeline.stages if s.type == "characterization.hdc_ccf"]
    if len(specs) != 1:
        raise SystemExit(f"{config} has {len(specs)} characterization.hdc_ccf stages; need one")
    params = {k: v for k, v in specs[0].model_dump().items() if k not in ("id", "type")}
    params.setdefault("planet_template_without_species", PLANET_WITHOUT_O2)
    result = run(resolved)
    n_stages = len(resolved.pipeline.stages)
    print(f"upstream run: {result.cache_hit_count} of {n_stages} stages from the cache")
    return _Study(result.state, params, tmp, config.resolve())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path)
    mode.add_argument("--synthetic", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("results/nayra_o2_hdc_study"))
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        studies = {name: _synthetic_study(win, args.out_dir) for name, win in (("P+R", PR_WINDOW_UM), ("P", P_WINDOW_UM))}
        base = studies["P+R"]
        print(
            f"synthetic budget: Ic={SYN_IC_MAG}, area {SYN_AREA_M2:.0f} m2, throughput to "
            f"spectrograph {SYN_THROUGHPUT_TO_SPECTROGRAPH}, spectrograph "
            f"{SYN_SPECTROGRAPH_THROUGHPUT}, leak {SYN_LEAK_FRACTION:g} of the star, contrast "
            f"{SYN_PLANET_CONTRAST:g} at unit planet coupling, "
            f"{SYN_INTEGRATION_S / 3600:.0f} h, P+R window, photon limited (eps = 0, no sky, no dark)"
        )
    else:
        base = _config_study(args.config, args.out_dir)
        studies = {"config": base}
        print(f"config {args.config}: HDC parameters {base.base_params}")

    v_star0 = SYSTEMIC_RV_KMS
    header = ("table,resolving_power,star_telluric_rv_kms,planet_star_rv_kms,planet_telluric_rv_kms,"
              "berv_kms,quadrature_sign,inclination_deg,window,o2_snr,ccf_snr,telluric_masked_fraction,flag")
    lines = [header]

    def point(study: _Study, r: float, v_star: float, v_ps: float) -> tuple[float, float, float]:
        out = study.point(r, v_star, v_ps)
        return (
            float(out["species_detection_snr"]),
            float(out["ccf_snr"]),
            float(out["telluric_masked_fraction"]),
        )

    def row(table, r, v_star, v_ps, berv="", sign="", incl="", window="", vals=(), flag=""):
        o2, full, masked = vals
        lines.append(f"{table},{r:g},{v_star:.3f},{v_ps:.3f},{v_star + v_ps:.3f},{berv},{sign},{incl},"
                     f"{window},{o2},{full},{masked},{flag}")

    print(f"\nOrbital speed {ORBITAL_SPEED_KMS:.2f} km/s; barycentric amplitude {BARYCENTRIC_AMPLITUDE_KMS:.1f} km/s")
    v_cfg = float(base.state.scene.planet_radial_velocity_kms or 0.0)
    v_ps_all = sorted({round(v, 3) for v in (*PLANET_STAR_GRID_KMS, ORBITAL_SPEED_KMS, -ORBITAL_SPEED_KMS, v_cfg)})
    print(f"\no2_snr / ccf_snr vs planet-star velocity (star at {v_star0} km/s, config planet {v_cfg} km/s)")
    print("v_ps   v_pt   " + " ".join(f"{'R=' + format(r, '.0f'):>16s}" for r in R_VALUES))
    for v_ps in v_ps_all:
        cells = []
        for r in R_VALUES:
            vals = point(base, r, v_star0, v_ps)
            cells.append(f"{vals[0]:6.2f} / {vals[1]:5.2f}")
            row("velocity", r, v_star0, v_ps, vals=vals)
        print(f"{v_ps:6.1f} {v_star0 + v_ps:6.1f} " + " ".join(f"{c:>16s}" for c in cells))

    if "P" in studies:
        print("\nWindow at R=120000, o2_snr / ccf_snr: P branch vs P+R branch")
        for v_pt in (5.0, 20.0, 41.0):
            out = []
            for name in ("P", "P+R"):
                vals = point(studies[name], 120_000.0, v_star0, v_pt - v_star0)
                out.append(f"{name}: {vals[0]:.2f} / {vals[1]:.2f} (masked {vals[2]:.2f})")
                row("window", 120_000.0, v_star0, v_pt - v_star0, window=name, vals=vals)
            print(f"  v_pt {v_pt:4.0f}: " + "   ".join(out))

    # A positive barycentric correction (BERV) is added to the observed
    # velocity to recover the barycentric one, so the star sits at
    # systemic - BERV in the telluric frame: -43.2 km/s at BERV = +21.
    for r in EPOCH_R_VALUES:
        print(f"\nObservable layout at R={r:.0f}: BERV x quadrature x inclination")
        print(" BERV  quad  incl   v_star  v_planet-telluric   o2_snr / ccf_snr   flag")
        for berv in BERV_KMS:
            for sign in (+1.0, -1.0):
                for incl in INCLINATIONS_DEG:
                    v_star = SYSTEMIC_RV_KMS - berv
                    v_ps = sign * ORBITAL_SPEED_KMS * math.sin(math.radians(incl))
                    v_pt = v_star + v_ps
                    vals = point(base, r, v_star, v_ps)
                    flag = "core" if abs(v_pt) < 3.0 else ("doublet" if 38.0 <= abs(v_pt) <= 49.0 else "")
                    print(f"{berv:+5.0f} {'+' if sign > 0 else '-':>4s} {incl:5.0f}  {v_star:7.1f}  {v_pt:17.1f}"
                          f"   {vals[0]:6.2f} / {vals[1]:5.2f}   {flag}")
                    row("epoch", r, v_star, v_ps, berv=f"{berv:g}", sign=f"{sign:+g}", incl=f"{incl:g}",
                        vals=vals, flag=flag)

    (args.out_dir / "o2_hdc_study.csv").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
