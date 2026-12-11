"""Opt-in paper artifact bundle for nullsim run outputs.

The KILO paper figure directory is broader than a single nullsim plot
request: it contains the main run diagnostics, selected sidecar tables,
and a few paper-only schematics.  This module keeps that bundle as a
thin orchestration layer over the normal output registry so the canonical
plot implementations stay in ``nullsim.outputs.plots``.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from nullsim.outputs import RunCollection, RunRecord
from nullsim.pipeline import registry

LOGGER = logging.getLogger(__name__)
_FOUR_HOURS_S = 4.0 * 3600.0
_RAD_PER_MAS = math.pi / (180.0 * 3600.0 * 1000.0)


@dataclass(frozen=True)
class _OutputProduct:
    registry_name: str
    source_name: str
    target_name: str
    formats: tuple[str, ...]
    sidecars: tuple[tuple[str, str], ...] = ()


_PLOT_PRODUCTS: tuple[_OutputProduct, ...] = (
    _OutputProduct(
        "subaperture_layout", "subaperture_layout", "subaperture_layout", ("pdf",)
    ),
    _OutputProduct(
        "uv_coverage_grid", "uv_coverage_grid", "uv_coverage_grid", ("pdf",)
    ),
    _OutputProduct(
        "chip_diagnostics", "chip_diagnostics", "chip_diagnostics", ("pdf",)
    ),
    _OutputProduct(
        "calibration_time", "calibration_time", "calibration_time_J", ("pdf",)
    ),
    _OutputProduct(
        "contrast_curves_multiband",
        "contrast_curves_multiband",
        "contrast_curves_multiband",
        ("pdf",),
    ),
    _OutputProduct(
        "detection_space",
        "detection_space",
        "detection_space",
        ("pdf",),
    ),
    _OutputProduct(
        "imaging_reconstruction",
        "imaging_reconstruction",
        "imaging_reconstruction",
        ("pdf",),
        (("tables/imaging_reconstruction.json", "imaging_results.json"),),
    ),
    _OutputProduct("loss_budget", "loss_budget", "dualpol_loss_budget", ("pdf",)),
    _OutputProduct(
        "null_transmission_map",
        "null_transmission_map",
        "null_transmission_map",
        ("pdf",),
        (("plots/null_transmission_map.npz", "null_transmission_map.npz"),),
    ),
    _OutputProduct(
        "fringe_observability", "fringe_observability", "fringe_observability", ("pdf",)
    ),
    _OutputProduct(
        "cophasing_unitary", "cophasing_unitary", "cophasing_unitary", ("pdf",)
    ),
)

_TABLE_PRODUCTS: tuple[_OutputProduct, ...] = (
    _OutputProduct(
        "performance_summary",
        "performance_summary",
        "performance_summary",
        ("json", "csv"),
    ),
    _OutputProduct(
        "characterization_summary",
        "characterization_summary",
        "characterization_summary",
        ("json", "csv"),
    ),
)

_OUT_OF_SCOPE_PRODUCTS: tuple[tuple[str, str], ...] = (
    (
        "natural_array_layout.pdf",
        "Run the four-telescope Maunakea design as a separate nullsim config.",
    ),
    (
        "natural_detection_space.pdf",
        "Run the four-telescope Maunakea design as a separate nullsim config.",
    ),
    (
        "natural_detection_space_cache.json",
        "Run the four-telescope Maunakea design as a separate nullsim config.",
    ),
    (
        "natural_subaperture_layout.pdf",
        "Run the four-telescope Maunakea design as a separate nullsim config.",
    ),
)

_POL_MODEL_CROSSOVER_REARTH = 1.5
_POL_MODEL_BLEND_HI_REARTH = 2.0
_EARTHLIKE_PEAK_POL_FRAC = 0.40
_CLOUDY_GIANT_PEAK_POL_FRAC = 0.15
_ORBIT_AVERAGED_POL_SHAPE_FACTOR = 0.5268
_DUAL_POL_THROUGHPUT_VS_SCALAR = 0.87
_PDI_HWP_ROTATION_RATE_HZ = 1000.0
_LOG_SCATTER_FLOOR = 1.0e-2


def write_paper_outputs(
    collection: RunCollection, output_dir: Path
) -> tuple[Path, ...]:
    """Write the opt-in paper artifact bundle beside ``plots/`` and ``tables/``.

    Args:
        collection: Run collection already produced by the CLI.
        output_dir: Run output directory.

    Returns:
        Paths written under ``output_dir / "paper"``.
    """

    paper_dir = output_dir / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "source": "nullsim",
        "run_name": collection.config.run.name,
        "config_hash": collection.config.config_hash,
        "run_hash": collection.config.run_hash,
        "record_count": len(collection.records),
        "generated": [],
        "skipped": [],
    }
    written: list[Path] = []

    for filename, writer in (
        ("signal_chain.pdf", _write_signal_chain),
        ("array_layout.pdf", _write_array_layout),
        ("baseline_histogram.pdf", _write_baseline_histogram),
        ("cophasing_scheme.pdf", _write_cophasing_scheme),
        ("dirty_beams.pdf", _write_dirty_beams),
        (
            "chip_diagnostics_characterization.pdf",
            _write_chip_diagnostics_characterization,
        ),
        ("planet_polarization_phase.pdf", _write_planet_polarization_phase),
        ("dualpol_optical_layout.pdf", _write_dualpol_optical_layout),
        ("signal_chain_dualpol.pdf", _write_signal_chain_dualpol),
    ):
        _run_custom_writer(
            filename=filename,
            writer=writer,
            collection=collection,
            paper_dir=paper_dir,
            manifest=manifest,
            written=written,
        )

    for product in _PLOT_PRODUCTS:
        _copy_registered_product(
            product=product,
            kind="plot",
            collection=collection,
            output_dir=output_dir,
            paper_dir=paper_dir,
            manifest=manifest,
            written=written,
        )
    for product in _TABLE_PRODUCTS:
        _copy_registered_product(
            product=product,
            kind="table",
            collection=collection,
            output_dir=output_dir,
            paper_dir=paper_dir,
            manifest=manifest,
            written=written,
        )

    for label, writer in (
        ("exoplanet_table", _write_exoplanet_survey),
        ("pdi_products", _write_pdi_products),
    ):
        _run_multi_writer(
            label=label,
            writer=writer,
            collection=collection,
            paper_dir=paper_dir,
            manifest=manifest,
            written=written,
        )

    manifest["out_of_scope"] = [
        {"file": filename, "reason": reason}
        for filename, reason in _OUT_OF_SCOPE_PRODUCTS
    ]

    _write_sidecar_summaries(collection, paper_dir, manifest, written)
    manifest_path = paper_dir / "paper_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    written.append(manifest_path)
    return tuple(written)


def _run_custom_writer(
    *,
    filename: str,
    writer: Callable[[RunCollection, Path], Path],
    collection: RunCollection,
    paper_dir: Path,
    manifest: dict[str, Any],
    written: list[Path],
) -> None:
    try:
        path = writer(collection, paper_dir)
    except Exception as exc:  # pragma: no cover - defensive manifest path
        LOGGER.warning("paper output %s failed: %s", filename, exc)
        _record_skip(manifest, filename, f"{type(exc).__name__}: {exc}")
        return
    if path.exists():
        written.append(path)
        _record_generated(manifest, path.name, "paper")
    else:
        _record_skip(manifest, filename, "writer produced no file")


def _run_multi_writer(
    *,
    label: str,
    writer: Callable[[RunCollection, Path], tuple[Path, ...]],
    collection: RunCollection,
    paper_dir: Path,
    manifest: dict[str, Any],
    written: list[Path],
) -> None:
    try:
        paths = writer(collection, paper_dir)
    except Exception as exc:  # pragma: no cover - defensive manifest path
        LOGGER.warning("paper output study %s failed: %s", label, exc)
        _record_skip(manifest, label, f"{type(exc).__name__}: {exc}")
        return
    if not paths:
        _record_skip(manifest, label, "writer produced no files")
        return
    for path in paths:
        if path.exists():
            written.append(path)
            _record_generated(manifest, path.name, "paper")
        else:
            _record_skip(manifest, path.name, "writer returned a missing file")


def _copy_registered_product(
    *,
    product: _OutputProduct,
    kind: str,
    collection: RunCollection,
    output_dir: Path,
    paper_dir: Path,
    manifest: dict[str, Any],
    written: list[Path],
) -> None:
    writer = (registry.plots if kind == "plot" else registry.tables).get(
        product.registry_name
    )
    if writer is None:
        _record_skip(
            manifest,
            f"{product.target_name}.{product.formats[0]}",
            f"{kind} {product.registry_name!r} is not registered",
        )
        return

    source_root = "plots" if kind == "plot" else "tables"
    with tempfile.TemporaryDirectory(prefix=".paper-", dir=str(output_dir)) as tmp_name:
        tmp_dir = Path(tmp_name)
        try:
            produced = tuple(
                Path(path)
                for path in writer(collection, tmp_dir, tuple(product.formats))
            )
        except Exception as exc:  # pragma: no cover - product-specific skip path
            LOGGER.warning(
                "paper output %s %s failed: %s",
                kind,
                product.registry_name,
                exc,
            )
            _record_skip(
                manifest,
                f"{product.target_name}.{product.formats[0]}",
                f"{kind} {product.registry_name!r} failed: {type(exc).__name__}: {exc}",
            )
            return

        produced_by_name = {path.name: path for path in produced}
        for file_format in product.formats:
            source_name = f"{product.source_name}.{file_format}"
            source_path = (
                produced_by_name.get(source_name) or tmp_dir / source_root / source_name
            )
            target_path = paper_dir / f"{product.target_name}.{file_format}"
            if _copy_if_exists(source_path, target_path):
                written.append(target_path)
                _record_generated(manifest, target_path.name, kind)
            else:
                _record_skip(
                    manifest,
                    target_path.name,
                    f"{kind} {product.registry_name!r} produced no {source_name}",
                )

        for source_rel, target_name in product.sidecars:
            source_path = tmp_dir / source_rel
            target_path = paper_dir / target_name
            if _copy_if_exists(source_path, target_path):
                written.append(target_path)
                _record_generated(manifest, target_path.name, f"{kind} sidecar")
            else:
                _record_skip(
                    manifest,
                    target_path.name,
                    f"{kind} {product.registry_name!r} produced no {source_rel}",
                )


def _copy_if_exists(source_path: Path, target_path: Path) -> bool:
    if not source_path.exists():
        return False
    shutil.copy2(source_path, target_path)
    return True


def _write_sidecar_summaries(
    collection: RunCollection,
    paper_dir: Path,
    manifest: dict[str, Any],
    written: list[Path],
) -> None:
    for filename, payload in (
        ("chip_diagnostics.json", _chip_payload_summary(collection)),
        ("uv_coverage_results.json", _uv_coverage_summary(collection)),
        ("keck_only_results.json", _run_payload_summary(collection)),
        ("dualpol_loss_budget.json", _loss_budget_summary(collection)),
    ):
        path = paper_dir / filename
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        written.append(path)
        _record_generated(manifest, filename, "paper sidecar")


def _write_signal_chain(collection: RunCollection, paper_dir: Path) -> Path:
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    from nullsim.outputs.styles import publication_style

    first = _first_record(collection)
    chip = _find_component(first, "chip.") if first is not None else None
    n_inputs = _int_from_payload(chip, "n_input_modes") or _int_from_payload(
        chip, "n_modes"
    )
    n_bright = _int_from_payload(chip, "n_bright_ports")
    n_dark = _int_from_payload(chip, "n_dark_ports")
    n_spectro = _int_from_payload(chip, "n_spectro_ports")
    mesh_label = (
        f"Photonic mesh\n({n_inputs} inputs)"
        if n_inputs is not None
        else "Photonic mesh"
    )

    with publication_style():
        fig, ax = plt.subplots(figsize=(14.5, 4.8))
        ax.set_xlim(0.0, 14.5)
        ax.set_ylim(0.0, 5.0)
        ax.axis("off")

        colors = {
            "telescope": "#4A90D9",
            "fiber": "#6DBB75",
            "chip": "#E5A432",
            "detector": "#C84F4F",
            "control": "#7B6FD6",
        }

        def box(x: float, y: float, w: float, h: float, label: str, color: str) -> None:
            patch = FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.12",
                facecolor=color,
                edgecolor="black",
                alpha=0.88,
                linewidth=1.0,
            )
            ax.add_patch(patch)
            ax.text(
                x + w / 2.0,
                y + h / 2.0,
                label,
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="white",
            )

        def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
            ax.add_patch(
                FancyArrowPatch(
                    (x1, y1),
                    (x2, y2),
                    arrowstyle="-|>",
                    mutation_scale=13,
                    color="0.25",
                    linewidth=1.25,
                    shrinkA=5,
                    shrinkB=5,
                )
            )

        main = [
            (0.25, "Keck\napertures", "telescope"),
            (1.65, "Adaptive\noptics", "telescope"),
            (3.05, "Sub-aperture\nfibers", "fiber"),
            (4.45, "Delay\nlines", "fiber"),
            (5.85, mesh_label, "chip"),
        ]
        for x, label, key in main:
            box(x, 2.05, 1.1, 0.9, label, colors[key])
        for left, right in zip(main[:-1], main[1:], strict=True):
            arrow(left[0] + 1.1, 2.5, right[0], 2.5)

        branch_x = main[-1][0] + 1.1
        branches = [
            (7.55, 3.65, f"Bright tracker\n{_count_label(n_bright, 'port')}", "chip"),
            (7.55, 2.05, f"Science dark\n{_count_label(n_dark, 'port')}", "chip"),
            (7.55, 0.65, f"Spectroscopy\n{_count_label(n_spectro, 'port')}", "chip"),
        ]
        for x, y, label, key in branches:
            arrow(branch_x, 2.5, x, y + 0.45)
            box(x, y, 1.35, 0.9, label, colors[key])

        box(9.55, 3.65, 1.25, 0.9, "SNSPD\ncounts", colors["detector"])
        box(9.55, 2.05, 1.25, 0.9, "MKID\nphotons", colors["detector"])
        box(9.55, 0.65, 1.25, 0.9, "MKID\nspectrum", colors["detector"])
        for _, y, _label, _key in branches:
            arrow(8.9, y + 0.45, 9.55, y + 0.45)

        box(11.65, 3.65, 1.55, 0.9, "Piston\nestimator", colors["control"])
        arrow(10.8, 4.1, 11.65, 4.1)
        arrow(12.4, 3.65, 12.4, 2.95)
        ax.text(
            12.55,
            3.28,
            "cophasing\nhandoff",
            ha="left",
            va="center",
            fontsize=9,
            color="0.3",
        )

        ax.text(
            9.6,
            4.75,
            "fringe tracking",
            ha="center",
            va="center",
            fontsize=10,
            color="0.35",
            style="italic",
        )
        ax.text(
            9.6,
            1.75,
            "planet detection and characterization",
            ha="center",
            va="center",
            fontsize=10,
            color="0.35",
            style="italic",
        )
        ax.set_title("KILO signal chain in nullsim")
        path = paper_dir / "signal_chain.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_array_layout(collection: RunCollection, paper_dir: Path) -> Path:
    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    positions = _array_positions_enu_m(collection)
    with publication_style():
        fig, ax = plt.subplots(figsize=(7.0, 7.0))
        if positions is None or positions.shape[0] < 1:
            ax.text(
                0.5,
                0.5,
                "no array positions available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
        else:
            xy = positions[:, :2]
            ax.scatter(xy[:, 0], xy[:, 1], s=180, c="C0", edgecolors="black", zorder=10)
            for idx, (east, north) in enumerate(xy):
                ax.annotate(
                    _aperture_label(idx, collection),
                    (east, north),
                    xytext=(8, 7),
                    textcoords="offset points",
                    fontsize=10,
                    ha="left",
                    va="bottom",
                )
            for i, j in combinations(range(xy.shape[0]), 2):
                dx, dy = xy[j] - xy[i]
                length = float(np.hypot(dx, dy))
                ax.plot(
                    [xy[i, 0], xy[j, 0]],
                    [xy[i, 1], xy[j, 1]],
                    color="0.15",
                    alpha=0.28,
                    linewidth=1.0,
                )
                if length > 0:
                    mid = 0.5 * (xy[i] + xy[j])
                    angle = float(np.degrees(np.arctan2(dy, dx)))
                    label_angle = angle if -90.0 <= angle <= 90.0 else angle + 180.0
                    ax.text(
                        mid[0],
                        mid[1],
                        f"{length:.0f} m",
                        fontsize=8,
                        color="0.35",
                        ha="center",
                        va="center",
                        rotation=label_angle,
                        bbox={
                            "facecolor": "white",
                            "edgecolor": "none",
                            "alpha": 0.7,
                            "pad": 1.5,
                        },
                    )
            ax.set_xlabel("East (m)")
            ax.set_ylabel("North (m)")
            ax.set_title("KILO array layout")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, alpha=0.25)
        fig.tight_layout()
        path = paper_dir / "array_layout.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_baseline_histogram(collection: RunCollection, paper_dir: Path) -> Path:
    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    input_positions = _input_mode_positions_m(collection)
    array_positions = _array_positions_enu_m(collection)
    input_lengths = _pairwise_lengths(input_positions)
    telescope_lengths = _pairwise_lengths(
        array_positions[:, :2] if array_positions is not None else None
    )

    with publication_style():
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), width_ratios=[1.15, 1.0])
        if input_lengths.size:
            axes[0].hist(
                input_lengths,
                bins=min(30, max(6, int(np.sqrt(input_lengths.size)))),
                color="C0",
                alpha=0.82,
                edgecolor="white",
            )
            axes[0].set_title(f"Input-mode baselines ({input_lengths.size})")
            axes[0].set_xlabel("Baseline length (m)")
            axes[0].set_ylabel("Count")
            axes[0].grid(True, alpha=0.3)
        else:
            axes[0].text(
                0.5,
                0.5,
                "no input-mode baselines",
                ha="center",
                va="center",
                transform=axes[0].transAxes,
            )
            axes[0].set_axis_off()

        if telescope_lengths.size:
            axes[1].hist(
                telescope_lengths,
                bins=min(20, max(4, telescope_lengths.size)),
                color="C3",
                alpha=0.82,
                edgecolor="white",
            )
            axes[1].set_title(f"Array baselines ({telescope_lengths.size})")
            axes[1].set_xlabel("Baseline length (m)")
            axes[1].set_ylabel("Count")
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].text(
                0.5,
                0.5,
                "no array baselines",
                ha="center",
                va="center",
                transform=axes[1].transAxes,
            )
            axes[1].set_axis_off()
        fig.suptitle("Baseline distribution")
        fig.tight_layout()
        path = paper_dir / "baseline_histogram.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_cophasing_scheme(collection: RunCollection, paper_dir: Path) -> Path:
    from matplotlib import pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    from nullsim.outputs.styles import publication_style

    first = _first_record(collection)
    chip = _find_component(first, "chip.") if first is not None else None
    fringe = (
        _find_component(first, "fringe_observability") if first is not None else None
    )

    n_inputs = _int_from_payload(chip, "n_input_modes") or _int_from_payload(
        chip, "n_modes"
    )
    n_physical = _int_from_payload(
        fringe, "n_physical_piston_modes"
    ) or _int_from_payload(
        first.result.state.geometry.components.get("pupil_modes") if first else None,
        "n_modes",
    )
    n_bright = _int_from_payload(chip, "n_bright_ports") or _int_from_payload(
        fringe, "n_bright_ports"
    )
    n_dark = _int_from_payload(chip, "n_dark_ports")
    rank = _int_from_payload(fringe, "rank")
    dof = _int_from_payload(fringe, "n_differential_piston_modes")
    crlb = _float_from_payload(fringe, "crlb_piston_rms_nm")
    condition = _float_from_payload(fringe, "condition_number")
    gn = _nested_payload(fringe, "gauss_newton_monte_carlo")
    gn_median = _float_from_payload(gn, "median_residual_rms_nm")
    handoff = _nested_payload(fringe, "cophasing_handoff_monte_carlo")
    handoff_science = _float_from_payload(handoff, "median_science_residual_rms_nm")
    handoff_lock = _float_from_payload(handoff, "science_lock_fraction")
    handoff_wrap = _float_from_payload(handoff, "edge_wrap_fraction")

    with publication_style():
        fig, ax = plt.subplots(figsize=(12.0, 5.8))
        ax.set_xlim(0.0, 12.0)
        ax.set_ylim(0.0, 6.0)
        ax.axis("off")

        colors = {
            "input": "#4A90D9",
            "mesh": "#E5A432",
            "tracker": "#7B6FD6",
            "science": "#6DBB75",
            "diagnostic": "#C84F4F",
        }

        def box(x: float, y: float, w: float, h: float, label: str, color: str) -> None:
            patch = FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.14",
                facecolor=color,
                edgecolor="black",
                alpha=0.88,
                linewidth=1.0,
            )
            ax.add_patch(patch)
            ax.text(
                x + w / 2.0,
                y + h / 2.0,
                label,
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="white",
            )

        def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
            ax.add_patch(
                FancyArrowPatch(
                    (x1, y1),
                    (x2, y2),
                    arrowstyle="-|>",
                    mutation_scale=13,
                    color="0.25",
                    linewidth=1.2,
                    shrinkA=5,
                    shrinkB=5,
                )
            )

        box(
            0.35,
            2.45,
            1.65,
            1.1,
            f"Aperture\npistons\n{_count_label(n_physical, 'mode')}",
            colors["input"],
        )
        box(
            2.65,
            2.45,
            1.95,
            1.1,
            f"Reference\nmesh\n{_count_label(n_inputs, 'input')}",
            colors["mesh"],
        )
        box(
            5.25,
            3.85,
            1.75,
            1.0,
            f"Bright\ntracker\n{_count_label(n_bright, 'port')}",
            colors["tracker"],
        )
        box(
            5.25,
            1.15,
            1.75,
            1.0,
            f"Dark science\n{_count_label(n_dark, 'port')}",
            colors["science"],
        )
        box(7.75, 3.85, 1.8, 1.0, "SNSPD\ncount stream", colors["diagnostic"])
        box(7.75, 2.45, 1.8, 1.0, "Response\nmatrix", colors["diagnostic"])
        box(9.95, 2.45, 1.65, 1.0, "Piston\nsolution", colors["tracker"])

        arrow(2.0, 3.0, 2.65, 3.0)
        arrow(4.6, 3.0, 5.25, 4.35)
        arrow(4.6, 3.0, 5.25, 1.65)
        arrow(7.0, 4.35, 7.75, 4.35)
        arrow(7.0, 4.35, 7.75, 2.95)
        arrow(9.55, 2.95, 9.95, 2.95)
        arrow(10.75, 2.45, 10.75, 1.35)
        ax.text(
            10.95, 1.9, "feed-forward\ncophasing", fontsize=9, color="0.3", va="center"
        )

        metric_lines = [
            f"rank: {_rank_label(rank, dof)}",
            f"condition: {_number_label(condition)}",
            f"Cramer-Rao lower bound: {_nm_label(crlb)}",
            f"Gauss-Newton median: {_nm_label(gn_median)}",
        ]
        if handoff_science is not None:
            metric_lines.append(
                f"science residual after handoff: {_nm_label(handoff_science)}"
            )
        if handoff_lock is not None:
            metric_lines.append(
                f"science lock fraction: {_percent_label(handoff_lock)}"
            )
        if handoff_wrap is not None:
            metric_lines.append(f"edge wrap fraction: {_percent_label(handoff_wrap)}")
        ax.text(
            0.45,
            0.45,
            "\n".join(metric_lines),
            ha="left",
            va="bottom",
            fontsize=10,
            family="monospace",
            bbox={
                "facecolor": "0.96",
                "edgecolor": "0.75",
                "boxstyle": "round,pad=0.35",
            },
        )
        ax.set_title("Cophasing and fringe-tracker information flow")
        path = paper_dir / "cophasing_scheme.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_dirty_beams(collection: RunCollection, paper_dir: Path) -> Path:
    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    positions = _input_mode_positions_m(collection)
    wl_center_m = float(collection.config.grid.wavelength_center_um) * 1.0e-6
    wavelengths_m = _wavelength_grid_m(collection)
    with publication_style():
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7), squeeze=False)
        axes = axes[0]
        if positions is None or positions.shape[0] < 2:
            for ax in axes:
                ax.text(
                    0.5,
                    0.5,
                    "no input-mode baselines",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
        else:
            fov_mas = _dirty_beam_fov_mas(positions, wl_center_m)
            coords_mas = np.linspace(-fov_mas, fov_mas, 241)
            design = _dirty_beam(positions, (wl_center_m,), coords_mas)
            band = _dirty_beam(positions, tuple(wavelengths_m), coords_mas)
            for ax, beam, title in (
                (axes[0], design, f"Design wavelength ({wl_center_m * 1e6:.3f} um)"),
                (axes[1], band, "Band averaged"),
            ):
                im = ax.imshow(
                    beam,
                    origin="lower",
                    extent=(-fov_mas, fov_mas, -fov_mas, fov_mas),
                    cmap="inferno",
                    vmin=0.0,
                    vmax=min(1.0, float(np.percentile(beam, 99.7))),
                )
                ax.set_title(title)
                ax.set_xlabel(r"$\Delta\alpha$ (mas; East left)")
                ax.set_ylabel(r"$\Delta\delta$ (mas)")
                ax.grid(alpha=0.15, color="white")
                fig.colorbar(
                    im, ax=ax, fraction=0.046, pad=0.04, label="Normalized response"
                )
        fig.suptitle("Dirty beam from nullsim input-mode baselines")
        fig.tight_layout()
        path = paper_dir / "dirty_beams.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_chip_diagnostics_characterization(
    collection: RunCollection,
    paper_dir: Path,
) -> Path:
    from nullsim.outputs.plots.chip_diagnostics import (
        plot_characterization_chip_diagnostics_for_record,
    )

    record = _first_record(collection)
    if record is not None:
        path = paper_dir / "chip_diagnostics_characterization.pdf"
        fig = plot_characterization_chip_diagnostics_for_record(record)
        if fig is not None:
            fig.savefig(path)
            from matplotlib import pyplot as plt

            plt.close(fig)
            return path

    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    char = _find_component(record, "characterization.spectro") if record else None
    chip = _find_component(record, "chip.") if record else None
    sensitivity = (
        _find_component(record, "sensitivity.detection_curve") if record else None
    )
    n_bright = _int_from_payload(chip, "n_bright_ports") or 0
    n_dark = _int_from_payload(chip, "n_dark_ports") or 0
    n_spectro = _int_from_payload(chip, "n_spectro_ports") or 0
    n_ports = n_bright + n_dark + n_spectro
    port_index = np.arange(n_ports, dtype=int)

    if sensitivity is not None and "planet_throughputs" in sensitivity:
        throughput = np.asarray(sensitivity["planet_throughputs"], dtype=np.float64)
        detection_planet = float(np.nanmedian(throughput)) if throughput.size else 0.0
    else:
        detection_planet = float("nan")
    detection_leak = _float_from_payload(sensitivity, "effective_null_with_disk")
    char_planet = _first_float(
        char,
        "spectro_throughput",
        "char_spectro_throughput",
        default=float("nan"),
    )
    char_leak = _first_float(
        char,
        "spectro_leak_fraction",
        "spectro_disk_leak",
        "spectro_null_depth",
        default=float("nan"),
    )

    with publication_style():
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
        ax_ports, ax_summary = axes
        if n_ports > 0:
            colors = (
                ["#e4aa2f"] * n_bright + ["#2f78b7"] * n_dark + ["#7b6fd6"] * n_spectro
            )
            values = np.full(n_ports, np.nan)
            if chip is not None and chip.get("stellar_power_per_port") is not None:
                raw = np.asarray(chip["stellar_power_per_port"], dtype=np.float64)
                values[: min(raw.size, n_ports)] = raw[: min(raw.size, n_ports)]
            else:
                values[:n_bright] = 1.0 / max(n_bright, 1)
                values[n_bright : n_bright + n_dark] = max(
                    detection_leak or 0.0, 1.0e-12
                )
                values[n_bright + n_dark :] = max(char_leak, 1.0e-12)
            ax_ports.bar(port_index, np.maximum(values, 1.0e-12), color=colors)
            ax_ports.set_yscale("log")
            ax_ports.set_xlabel("Output port index")
            ax_ports.set_ylabel("Fractional stellar power")
            ax_ports.set_title("Detection-chip port allocation")
            ax_ports.grid(axis="y", alpha=0.3)
        else:
            ax_ports.text(
                0.5,
                0.5,
                "no chip payload",
                ha="center",
                va="center",
                transform=ax_ports.transAxes,
            )
            ax_ports.set_axis_off()

        labels = [
            "Detection\nplanet",
            "Detection\nleak",
            "Spectro\nplanet",
            "Spectro\nleak",
        ]
        vals = [detection_planet, detection_leak, char_planet, char_leak]
        ax_summary.bar(
            np.arange(len(vals)),
            [
                max(float(v), 1.0e-12) if v is not None and np.isfinite(v) else np.nan
                for v in vals
            ],
            color=["#6dbb75", "#c84f4f", "#6dbb75", "#c84f4f"],
        )
        ax_summary.set_yscale("log")
        ax_summary.set_xticks(np.arange(len(vals)))
        ax_summary.set_xticklabels(labels)
        ax_summary.set_ylabel("Fraction")
        ax_summary.set_title("Detection vs characterization channels")
        ax_summary.grid(axis="y", alpha=0.3)
        if char is None:
            ax_summary.text(
                0.5,
                0.92,
                "No characterization.spectro component in this run",
                ha="center",
                va="center",
                transform=ax_summary.transAxes,
                fontsize=9,
                color="0.35",
            )
        fig.tight_layout()
        path = paper_dir / "chip_diagnostics_characterization.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_planet_polarization_phase(
    _collection: RunCollection,
    paper_dir: Path,
) -> Path:
    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    phase_deg = np.linspace(0.0, 180.0, 361)
    phase_rad = np.radians(phase_deg)
    with publication_style():
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        ax.plot(
            phase_deg,
            _planet_polarization_fraction(phase_rad, 1.0),
            color="#3377aa",
            linewidth=2,
            label=(
                rf"Earth-like ($R < {_POL_MODEL_CROSSOVER_REARTH:.1f}\,R_\oplus$, "
                rf"$|P|_\mathrm{{max}} = {_EARTHLIKE_PEAK_POL_FRAC:.2f}$)"
            ),
        )
        ax.plot(
            phase_deg,
            _planet_polarization_fraction(phase_rad, 5.0),
            color="#cc5544",
            linewidth=2,
            label=(
                rf"Cloudy giant ($R \geq {_POL_MODEL_CROSSOVER_REARTH:.1f}\,R_\oplus$, "
                rf"$|P|_\mathrm{{max}} = {_CLOUDY_GIANT_PEAK_POL_FRAC:.2f}$)"
            ),
        )
        ax.axvline(90.0, color="0.45", linestyle="--", alpha=0.6, label="quadrature")
        ax.set_xlabel("Phase angle (degrees)")
        ax.set_ylabel(r"Linear polarization fraction $|P|$")
        ax.set_xlim(0.0, 180.0)
        ax.set_ylim(0.0, 0.55)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        path = paper_dir / "planet_polarization_phase.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_dualpol_optical_layout(
    _collection: RunCollection,
    paper_dir: Path,
) -> Path:
    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    with publication_style():
        fig, ax = plt.subplots(figsize=(9.0, 5.5))
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 8)
        ax.axis("off")

        def box(x, y, w, h, label, color):
            ax.add_patch(
                plt.Rectangle(
                    (x, y), w, h, facecolor=color, edgecolor="black", linewidth=1.1
                )
            )
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9)

        def arrow(x1, y1, x2, y2, label=None):
            ax.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops={"arrowstyle": "->", "lw": 1.1},
            )
            if label:
                ax.text(
                    (x1 + x2) / 2,
                    (y1 + y2) / 2 + 0.18,
                    label,
                    ha="center",
                    fontsize=8,
                    style="italic",
                )

        box(0.2, 3.5, 1.6, 1.0, "AO-corrected\npupil", "#cce5ff")
        box(2.4, 3.5, 1.4, 1.0, "Re-imaged\npupil", "#cce5ff")
        box(4.2, 3.5, 0.8, 1.0, "HWP", "#fff2cc")
        box(5.4, 3.5, 0.8, 1.0, "PBS", "#fff2cc")
        arrow(1.8, 4.0, 2.4, 4.0)
        arrow(3.8, 4.0, 4.2, 4.0)
        arrow(5.0, 4.0, 5.4, 4.0)
        for y, arm in ((5.5, "A"), (1.5, "B")):
            box(7.0, y, 1.6, 1.0, f"PM fiber {arm}", "#ffe5cc")
            box(9.0, y, 1.6, 1.0, f"Delay line {arm}", "#ffe5cc")
            box(11.0, y, 1.8, 1.0, f"KILOPIC\nchip {arm}", "#ffe5cc")
            box(13.0, y, 0.8, 1.0, f"MKIDs\n{arm}", "#ffcccc")
            arrow(6.2, 4.5 if arm == "A" else 3.5, 7.0, y + 0.5, label=f"pol {arm}")
            arrow(8.6, y + 0.5, 9.0, y + 0.5)
            arrow(10.6, y + 0.5, 11.0, y + 0.5)
            arrow(12.8, y + 0.5, 13.0, y + 0.5)
        ax.annotate(
            "",
            xy=(13.4, 5.5),
            xytext=(13.4, 2.5),
            arrowprops={"arrowstyle": "<->", "lw": 1.0, "color": "purple"},
        )
        ax.text(
            13.7,
            4.0,
            "PDI:\nA - B\nat 4 f_HWP",
            color="purple",
            fontsize=8,
            ha="left",
            va="center",
        )
        ax.set_title("Dual-polarization optical layout")
        path = paper_dir / "dualpol_optical_layout.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_signal_chain_dualpol(
    _collection: RunCollection,
    paper_dir: Path,
) -> Path:
    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    with publication_style():
        fig, ax = plt.subplots(figsize=(11.0, 3.2))
        ax.set_xlim(0, 22)
        ax.set_ylim(0, 4)
        ax.axis("off")

        def stage(x, label, color="#cce5ff", w=2.2):
            ax.add_patch(
                plt.Rectangle(
                    (x, 1.3), w, 1.4, facecolor=color, edgecolor="black", linewidth=1.0
                )
            )
            ax.text(x + w / 2, 2.0, label, ha="center", va="center", fontsize=8.5)
            return x + w

        def arrow(x1, x2):
            ax.annotate(
                "",
                xy=(x2, 2.0),
                xytext=(x1, 2.0),
                arrowprops={"arrowstyle": "->", "lw": 1.0},
            )

        x = 0.2
        for label, color, width in (
            ("Telescope\n+ AO", "#cce5ff", 1.9),
            ("Re-imaged\npupil", "#cce5ff", 1.8),
            ("HWP", "#fff2cc", 1.2),
            ("PBS\nsplit", "#fff2cc", 1.5),
            ("PM fibers\nx2", "#ffe5cc", 1.8),
            ("Delay lines\nx2", "#ffe5cc", 1.9),
            ("Photonic\nchips x2", "#ffe5cc", 2.0),
            ("MKIDs", "#ffcccc", 1.5),
            ("PDI signal\n4 f_HWP", "#e8d5e8", 2.0),
        ):
            end = stage(x, label, color, width)
            if label != "PDI signal\n4 f_HWP":
                arrow(end, end + 0.35)
            x = end + 0.35
        ax.set_title("KILO signal chain with dual-polarization differential imaging")
        path = paper_dir / "signal_chain_dualpol.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_exoplanet_survey(
    collection: RunCollection,
    paper_dir: Path,
) -> tuple[Path, ...]:
    import csv

    from nullsim.outputs.plots.detection_space import (
        _BUNDLED_PLANET_CATALOG,
        _catalog_config,
    )

    rows = _survey_rows(collection)
    catalog_cfg = _catalog_config(collection)
    catalog_path = (
        catalog_cfg.snapshot_path
        if catalog_cfg is not None
        else _BUNDLED_PLANET_CATALOG
    )
    archive_path = paper_dir / "nasa_exoplanet_archive.csv"
    shutil.copy2(catalog_path, archive_path)

    csv_path = paper_dir / "exoplanet_table.csv"
    fieldnames = _exoplanet_table_columns()
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})

    catalog_label = (
        f"configured NASA archive snapshot ({catalog_path.name})"
        if catalog_cfg is not None
        else "bundled NASA archive"
    )
    results = {
        "config": _survey_config_summary(collection),
        "all_rows": rows,
        "top_by_category": _top_rows_by_category(rows, n=10),
        "top_by_category_char": _top_rows_by_char_snr(rows, n=10),
        "source_model": (
            f"nullsim paper survey: {catalog_label} filtered like detection_space; "
            "detection SNR is computed directly from each cell's detected photon, "
            "background, and systematic rates (falling back to target-SNR "
            "contrast-curve scaling when rate budgets are unavailable)."
        ),
    }
    json_path = paper_dir / "exoplanet_table_results.json"
    json_path.write_text(
        json.dumps(_json_safe(results), indent=2, sort_keys=True), encoding="utf-8"
    )

    tex_path = paper_dir / "exoplanet_table.tex"
    tex_path.write_text(
        _latex_exoplanet_table(results["top_by_category"]), encoding="utf-8"
    )
    char_tex_path = paper_dir / "characterization_table.tex"
    char_tex_path.write_text(
        _latex_characterization_table(results["top_by_category_char"]),
        encoding="utf-8",
    )
    return archive_path, csv_path, tex_path, char_tex_path, json_path


def _write_pdi_products(
    collection: RunCollection,
    paper_dir: Path,
) -> tuple[Path, ...]:
    import csv

    exoplanet_json = paper_dir / "exoplanet_table_results.json"
    if exoplanet_json.exists():
        data = json.loads(exoplanet_json.read_text(encoding="utf-8"))
        base_rows = list(data.get("all_rows", ()))
    else:
        base_rows = _survey_rows(collection)

    pdi_rows = [_pdi_row(row, collection) for row in base_rows]
    pdi_rows = [row for row in pdi_rows if row is not None]

    # Sort by the SNR metric the table actually displays (detection-mode PDI),
    # sinking non-finite/missing values to the bottom so they never displace
    # finite rows from the top-10 LaTeX/JSON selections. The full CSV/JSON
    # exports still retain every planet.
    pdi_rows.sort(key=_pdi_displayed_snr, reverse=True)

    record_hwp_rates = {
        float(_pdi_hwp_rotation_rate_hz(rec)) for rec in collection.records
    }
    row_hwp_rates = {
        float(row["pdi_hwp_rotation_rate_hz"])
        for row in pdi_rows
        if row.get("pdi_hwp_rotation_rate_hz") is not None
        and np.isfinite(float(row["pdi_hwp_rotation_rate_hz"]))
    }
    all_hwp_rates = sorted(record_hwp_rates | row_hwp_rates)
    if len(all_hwp_rates) == 1:
        pdi_hwp_rate_hz: float | None = all_hwp_rates[0]
    elif len(all_hwp_rates) > 1:
        pdi_hwp_rate_hz = None
    else:
        pdi_hwp_rate_hz = float(_pdi_hwp_rotation_rate_hz(collection))
    pdi_config: dict[str, Any] = {
        "integration_time_s": _integration_time_s(collection),
        "dual_pol_throughput_vs_scalar": _scalar_to_dual_pol_rate_scale(collection),
        "hwp_rotation_rate_hz": pdi_hwp_rate_hz,
        "pol_model_crossover_rearth": _POL_MODEL_CROSSOVER_REARTH,
    }
    if len(all_hwp_rates) > 1:
        pdi_config["hwp_rotation_rates_hz"] = all_hwp_rates
    json_payload = {
        "config": pdi_config,
        "all_rows": pdi_rows,
        "top_rows": pdi_rows[:10],
    }
    pdi_json = paper_dir / "pdi_exoplanet_table.json"
    pdi_json.write_text(
        json.dumps(_json_safe(json_payload), indent=2, sort_keys=True), encoding="utf-8"
    )

    pdi_csv = paper_dir / "pdi_exoplanet_table.csv"
    fieldnames = _pdi_table_columns()
    with pdi_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in pdi_rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})

    pdi_tex = paper_dir / "pdi_exoplanet_table.tex"
    pdi_tex.write_text(_latex_pdi_table(pdi_rows[:10]), encoding="utf-8")

    real_rates = paper_dir / "pdi_planet_table_real_rates.json"
    real_rates.write_text(
        json.dumps(_json_safe(pdi_rows), indent=2, sort_keys=True), encoding="utf-8"
    )

    paths = [pdi_json, pdi_csv, pdi_tex, real_rates]
    paths.append(_write_pdi_sensitivity_curves(collection, paper_dir, pdi_rows))
    paths.append(_write_hwp_rate_sweep(collection, paper_dir, pdi_rows))
    paths.append(_write_pdi_planet_table_scatter(collection, paper_dir, pdi_rows))
    return tuple(paths)


def _write_pdi_sensitivity_curves(
    collection: RunCollection,
    paper_dir: Path,
    rows: list[dict[str, Any]],
) -> Path:
    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    targets = _named_or_top_rows(rows, ("tau Boo b", "tau Cet h"), n=2)
    times_s = np.array([60.0, 600.0, 3600.0, 3.6e4, 3.6e5, 3.6e6])
    rate_scale = _scalar_to_dual_pol_rate_scale(collection)
    with publication_style():
        fig, axes = plt.subplots(
            1, max(len(targets), 1), figsize=(11.0, 4.5), squeeze=False
        )
        axes = axes[0]
        if not targets:
            axes[0].text(
                0.5,
                0.5,
                "no PDI survey rows",
                ha="center",
                va="center",
                transform=axes[0].transAxes,
            )
            axes[0].set_axis_off()
        for ax, row in zip(axes, targets, strict=False):
            row_record = _record_for_pdi_row(collection, row)
            n_dark = _pdi_n_dark_ports_for_row(row, row_record)
            recover_both_qu = (
                _coerce_bool(row["pdi_recover_both_qu"])
                if "pdi_recover_both_qu" in row
                else _pdi_recover_both_qu(row_record)
            )
            row_sens = _find_component(row_record, "sensitivity.detection_curve")
            row_perf = _find_component(row_record, "performance.standard")
            row_sep = _float_value(row, "ang_sep_mas")
            row_planet_rate = float(row.get("planet_signal_rate_dark") or 0.0)
            row_leak_rate = float(row.get("leakage_rate_dark") or 0.0)
            row_sep_valid = (
                _coerce_bool(row["separation_valid"])
                if "separation_valid" in row
                else float(row.get("snr_det_4h") or 0.0) > 0.0
            )
            row_det_valid = row_sep_valid and float(row.get("snr_det_4h") or 0.0) > 0.0
            saved_hwp_rate = _row_pdi_hwp_rotation_rate_hz(row)
            row_hwp_rate_hz = (
                saved_hwp_rate
                if saved_hwp_rate is not None
                else _pdi_hwp_rotation_rate_hz(row_record)
            )
            row_hwp_period_s = 1.0 / row_hwp_rate_hz if row_hwp_rate_hz > 0.0 else 0.0
            row_pdi_budget = _pdi_imperfection_budget_for_row(row, row_record)
            # A row blended across two J cells has no single record's noise
            # model; its stored 4 h SNR is scaled in time instead.
            has_direct_scalar = (
                row_det_valid
                and not 0.0 < float(row.get("det_jmag_weight_hi") or 0.0) < 1.0
                and row_perf is not None
                and row_perf.get("n_dark_ports") is not None
                and row_perf.get("eps_systematic_used") is not None
                and row_perf.get("servo_bw_hz") is not None
                and row_sep is not None
                and (row_planet_rate > 0.0 or row_leak_rate > 0.0)
            )
            scalar = []
            ideal = []
            continuous = []
            stepped = []
            row_host_jmag = _float_value(row, "host_jmag")
            row_record_jmag = _record_jmag(row_record)
            row_jmag_scale = (
                10.0 ** (-0.4 * (row_host_jmag - row_record_jmag))
                if row_record_jmag is not None and row_host_jmag is not None
                else 1.0
            )
            row_stellar_rate = _float_value(row, "photon_rate_at_chip")
            if row_stellar_rate is None or not (
                np.isfinite(row_stellar_rate) and row_stellar_rate > 0.0
            ):
                row_stellar_rate = _stellar_rate_hz(row_record) * row_jmag_scale
            for t in times_s:
                if not row_det_valid:
                    scalar.append(0.0)
                elif has_direct_scalar:
                    scalar.append(
                        _detection_snr_for_planet(
                            record=row_record,
                            sensitivity=row_sens,
                            reflected_contrast=1.0,
                            separation_mas=float(row_sep),
                            throughput_dark=1.0,
                            effective_null=0.0,
                            stellar_rate_hz=float(row_stellar_rate),
                            jmag_flux_scale=float(row_jmag_scale),
                            contrast_limit=None,
                            planet_rate_detected_hz=row_planet_rate,
                            leakage_rate_detected_hz=row_leak_rate,
                            integration_time_s=float(t),
                        )
                    )
                else:
                    scalar.append(_scale_snr_time(float(row["snr_det_4h"]), t, collection))
                if not row_sep_valid:
                    ideal.append(0.0)
                    continuous.append(0.0)
                    stepped.append(0.0)
                else:
                    ideal.append(
                        _pdi_snr(
                            row,
                            t,
                            modulation_period_s=0.0,
                            n_dark_ports=n_dark,
                            rate_scale=rate_scale,
                            ideal=True,
                            recover_both_qu=recover_both_qu,
                        )
                    )
                    continuous.append(
                        _pdi_snr(
                            row,
                            t,
                            modulation_period_s=row_hwp_period_s,
                            n_dark_ports=n_dark,
                            rate_scale=rate_scale,
                            recover_both_qu=recover_both_qu,
                            imperfection_budget=row_pdi_budget,
                        )
                    )
                    stepped.append(
                        _pdi_snr(
                            row,
                            t,
                            modulation_period_s=60.0,
                            n_dark_ports=n_dark,
                            rate_scale=rate_scale,
                            recover_both_qu=recover_both_qu,
                            imperfection_budget=row_pdi_budget,
                        )
                    )
            t_hr = times_s / 3600.0
            ax.plot(t_hr, scalar, "o-", color="0.35", label="scalar detection")
            ax.plot(t_hr, ideal, "s--", color="#88aa55", label="PDI ideal")
            ax.plot(t_hr, stepped, "v-", color="#cc5544", label="PDI stepped")
            cont_label = "PDI continuous" if row_hwp_period_s > 0.0 else "PDI unmodulated"
            ax.plot(t_hr, continuous, "^-", color="#3377aa", label=cont_label)
            ax.axhline(5.0, color="black", linestyle=":", alpha=0.5)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("Integration time (hours)")
            ax.set_ylabel("SNR")
            ax.set_title(
                rf"{row['name']}" "\n"
                rf"$R={float(row['radius_rearth']):.1f}\,R_\oplus$, "
                rf"$|P|={float(row['pol_fraction_orbit_avg']):.2f}$",
                fontsize=9,
            )
            ax.grid(alpha=0.3, which="both")
            ax.legend(loc="lower right", fontsize=7)
        fig.suptitle("Polarimetric differential imaging SNR vs integration time")
        fig.tight_layout()
        path = paper_dir / "pdi_sensitivity_curves.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_hwp_rate_sweep(
    collection: RunCollection,
    paper_dir: Path,
    rows: list[dict[str, Any]],
) -> Path:
    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    targets = _named_or_top_rows(rows, ("tau Boo b", "tau Cet h"), n=2)
    rates_hz = np.logspace(0.0, 4.0, 41)
    tint = _integration_time_s(collection)
    rate_scale = _scalar_to_dual_pol_rate_scale(collection)
    with publication_style():
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        if not targets:
            ax.text(
                0.5,
                0.5,
                "no PDI survey rows",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        for row, color in zip(targets, ("#cc5544", "#3377aa"), strict=False):
            row_record = _record_for_pdi_row(collection, row)
            n_dark = _pdi_n_dark_ports_for_row(row, row_record)
            row_pdi_budget = _pdi_imperfection_budget_for_row(row, row_record)
            recover_both_qu = (
                _coerce_bool(row["pdi_recover_both_qu"])
                if "pdi_recover_both_qu" in row
                else _pdi_recover_both_qu(row_record)
            )
            row_sep_valid = (
                _coerce_bool(row["separation_valid"])
                if "separation_valid" in row
                else float(row.get("snr_det_4h") or 0.0) > 0.0
            )
            if not row_sep_valid:
                snrs = [0.0 for _ in rates_hz]
                stepped_snr = 0.0
            else:
                snrs = [
                    _pdi_snr(
                        row,
                        tint,
                        modulation_period_s=1.0 / float(rate),
                        n_dark_ports=n_dark,
                        rate_scale=rate_scale,
                        recover_both_qu=recover_both_qu,
                        imperfection_budget=row_pdi_budget,
                    )
                    for rate in rates_hz
                ]
                stepped_snr = _pdi_snr(
                    row,
                    tint,
                    modulation_period_s=60.0,
                    n_dark_ports=n_dark,
                    rate_scale=rate_scale,
                    recover_both_qu=recover_both_qu,
                    imperfection_budget=row_pdi_budget,
                )
            ax.semilogx(
                rates_hz, snrs, "-", color=color, linewidth=2, label=row["name"]
            )
            ax.axhline(
                stepped_snr,
                linestyle="--",
                alpha=0.6,
                color=color,
                label=f"{row['name']} stepped",
            )
        ax.axhline(5.0, color="black", linestyle=":", alpha=0.5)
        ax.set_xlabel("HWP rotation rate (Hz)")
        ax.set_ylabel("PDI SNR")
        ax.set_title("PDI SNR vs HWP modulation rate")
        ax.grid(alpha=0.3, which="both")
        if rows:
            ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        path = paper_dir / "hwp_rate_sweep.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _write_pdi_planet_table_scatter(
    _collection: RunCollection,
    paper_dir: Path,
    rows: list[dict[str, Any]],
) -> Path:
    from matplotlib import pyplot as plt

    from nullsim.outputs.styles import publication_style

    with publication_style():
        fig, ax = plt.subplots(figsize=(7.2, 5.8))
        if rows:
            det = np.asarray(
                [float(row["snr_det_4h"]) for row in rows], dtype=np.float64
            )
            pdi = np.asarray(
                [float(row["snr_pdi_continuous_4h"]) for row in rows], dtype=np.float64
            )
            radii = np.asarray(
                [float(row["radius_rearth"]) for row in rows], dtype=np.float64
            )
            earthlike = radii < _POL_MODEL_CROSSOVER_REARTH
            ax.scatter(
                np.maximum(det[~earthlike], _LOG_SCATTER_FLOOR),
                np.maximum(pdi[~earthlike], _LOG_SCATTER_FLOOR),
                s=18,
                color="#cc5544",
                alpha=0.5,
                label=f"Cloudy giants, n={int((~earthlike).sum())}",
            )
            ax.scatter(
                np.maximum(det[earthlike], _LOG_SCATTER_FLOOR),
                np.maximum(pdi[earthlike], _LOG_SCATTER_FLOOR),
                s=26,
                color="#3377aa",
                alpha=0.7,
                label=f"Earth-like, n={int(earthlike.sum())}",
            )
            hi = max(float(np.nanmax(det)), float(np.nanmax(pdi)), 5.0) * 1.3
            ax.plot(
                [_LOG_SCATTER_FLOOR, hi],
                [_LOG_SCATTER_FLOOR, hi],
                "k--",
                alpha=0.4,
                linewidth=1,
            )
            ax.set_xlim(_LOG_SCATTER_FLOOR, hi)
            ax.set_ylim(_LOG_SCATTER_FLOOR, hi)
            ax.set_xscale("log")
            ax.set_yscale("log")
        else:
            ax.text(
                0.5,
                0.5,
                "no PDI survey rows",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.axhline(5.0, color="green", linestyle=":", alpha=0.5)
        ax.axvline(5.0, color="green", linestyle=":", alpha=0.5)
        ax.set_xlabel("Scalar detection SNR")
        if rows:
            hwp_rates = [
                float(row.get("pdi_hwp_rotation_rate_hz", 1.0)) for row in rows
            ]
            if all(r > 0.0 for r in hwp_rates):
                pdi_ylabel = "Continuous-mode PDI SNR"
            elif all(r <= 0.0 for r in hwp_rates):
                pdi_ylabel = "Unmodulated PDI SNR"
            else:
                pdi_ylabel = "PDI SNR"
        else:
            pdi_ylabel = (
                "Continuous-mode PDI SNR"
                if _pdi_hwp_rotation_rate_hz(_collection) > 0.0
                else "Unmodulated PDI SNR"
            )
        ax.set_ylabel(pdi_ylabel)
        ax.set_title("PDI survey: scalar vs polarized detection")
        ax.grid(alpha=0.3, which="both")
        if rows:
            ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        path = paper_dir / "pdi_planet_table_scatter.pdf"
        fig.savefig(path)
        plt.close(fig)
    return path


def _array_positions_enu_m(collection: RunCollection) -> np.ndarray | None:
    record = _first_record(collection)
    if record is None:
        return None
    geometry = record.result.state.geometry
    for value in geometry.components.values():
        if (
            isinstance(value, Mapping)
            and value.get("aperture_positions_enu_m") is not None
        ):
            arr = np.asarray(value["aperture_positions_enu_m"], dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] in {2, 3}:
                return _ensure_enu(arr)
    if geometry.aperture_positions_enu_m is not None:
        arr = np.asarray(geometry.aperture_positions_enu_m, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] in {2, 3}:
            return _ensure_enu(arr)
    return None


def _input_mode_positions_m(collection: RunCollection) -> np.ndarray | None:
    record = _first_record(collection)
    if record is None:
        return None
    state = record.result.state
    if state.geometry.aperture_positions_pupil_m is not None:
        arr = np.asarray(state.geometry.aperture_positions_pupil_m, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2].copy()
    if state.geometry.aperture_positions_enu_m is not None:
        arr = np.asarray(state.geometry.aperture_positions_enu_m, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, :2].copy()
    return None


def _ensure_enu(arr: np.ndarray) -> np.ndarray:
    if arr.shape[1] == 3:
        return arr.copy()
    out = np.zeros((arr.shape[0], 3), dtype=np.float64)
    out[:, :2] = arr[:, :2]
    return out


def _pairwise_lengths(positions: np.ndarray | None) -> np.ndarray:
    if positions is None or positions.shape[0] < 2:
        return np.array([], dtype=np.float64)
    lengths = [
        float(np.linalg.norm(positions[j, :2] - positions[i, :2]))
        for i, j in combinations(range(positions.shape[0]), 2)
    ]
    return np.asarray(lengths, dtype=np.float64)


def _first_record(collection: RunCollection) -> RunRecord | None:
    return collection.records[0] if collection.records else None


def _find_component(record: RunRecord | None, prefix: str) -> dict[str, Any] | None:
    """The newest component whose name starts with ``prefix``.

    Newest first, like the stages' selectors: a later stage instance
    supersedes an earlier one whether or not its name carries a suffix.
    """

    name = None if record is None else _component_name(record, prefix)
    return None if name is None else dict(record.result.state.results.components[name])


def _chip_payload_summary(collection: RunCollection) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    for record in collection.records:
        chip = _find_component(record, "chip.")
        if chip is None:
            continue
        summaries.append(
            {
                "coord": dict(record.coord_tuple),
                "component": _component_name(record, "chip."),
                "payload": _json_safe(chip),
            }
        )
    return {"records": summaries}


def _uv_coverage_summary(collection: RunCollection) -> dict[str, Any]:
    positions = _array_positions_enu_m(collection)
    input_positions = _input_mode_positions_m(collection)
    array_lengths = _pairwise_lengths(
        positions[:, :2] if positions is not None else None
    )
    input_lengths = _pairwise_lengths(input_positions)
    return {
        "array_positions_enu_m": _json_safe(positions),
        "n_array_baselines": int(array_lengths.size),
        "array_baseline_range_m": _range_or_none(array_lengths),
        "n_input_mode_baselines": int(input_lengths.size),
        "input_mode_baseline_range_m": _range_or_none(input_lengths),
    }


def _run_payload_summary(collection: RunCollection) -> dict[str, Any]:
    rows = []
    for record in collection.records:
        state = record.result.state
        rows.append(
            {
                "coord": dict(record.coord_tuple),
                "config_hash": record.config.config_hash,
                "run_hash": record.config.run_hash,
                "null_depth": state.results.null_depth,
                "snr": state.results.snr,
                "calibration_time_s": state.results.calibration_time_s,
                "cache_hit_count": record.result.cache_hit_count,
            }
        )
    return {"records": _json_safe(rows)}


def _loss_budget_summary(collection: RunCollection) -> dict[str, Any]:
    rows = []
    for record in collection.records:
        rows.append(
            {
                "coord": dict(record.coord_tuple),
                "components": _json_safe(record.result.state.throughput.components),
                "total_transmission_fraction": _json_safe(
                    record.result.state.throughput.transmission_fraction
                ),
            }
        )
    return {"records": rows}


def _survey_rows(collection: RunCollection) -> list[dict[str, Any]]:
    import pandas as pd

    from nullsim.catalogs import load_catalog
    from nullsim.catalogs.exoplanets import host_angular_diameter_mas, host_stars
    from nullsim.outputs.plots._kilo_planet_overlay import (
        GEOMETRIC_ALBEDO_DEFAULT,
        _resolve_lambertian_phase,
        chen_kipping_2017_radius,
        classify_by_radius,
        load_planets,
        planets_from_catalog,
    )
    from nullsim.outputs.plots.detection_space import (
        _BUNDLED_PLANET_CATALOG,
        _catalog_config,
        _observability_config,
    )

    if not collection.records:
        return []
    obs_cfg = _observability_config(collection)
    catalog_cfg = _catalog_config(collection)
    catalog_path = (
        catalog_cfg.snapshot_path
        if catalog_cfg is not None
        else _BUNDLED_PLANET_CATALOG
    )
    phase_convention = (
        catalog_cfg.phase_convention
        if catalog_cfg is not None
        else "orbit_averaged"
    )
    if catalog_cfg is not None:
        planets = planets_from_catalog(
            load_catalog(catalog_cfg),
            rule_version=catalog_cfg.classification_rule_version,
            latitude_deg=obs_cfg.latitude_deg,
            min_altitude_deg=obs_cfg.min_altitude_deg,
            geometric_albedo=GEOMETRIC_ALBEDO_DEFAULT,
            max_distance_pc=50.0,
            phase_convention=phase_convention,
        )
    else:
        planets = load_planets(
            catalog_path,
            latitude_deg=obs_cfg.latitude_deg,
            min_altitude_deg=obs_cfg.min_altitude_deg,
            geometric_albedo=GEOMETRIC_ALBEDO_DEFAULT,
            max_distance_pc=50.0,
            phase_convention=phase_convention,
        )
    source = pd.read_csv(catalog_path, comment="#")
    by_name = {
        str(row.get("pl_name") or "").strip(): row for _, row in source.iterrows()
    }
    rows: list[dict[str, Any]] = []
    phi = _resolve_lambertian_phase(phase_convention)
    hosts = host_stars(source.to_dict("records"))
    # Whether this run produces separation-resolved characterization curves at
    # all (some cells may be skipped via skip_jmags); used to suppress the
    # single-scene scalar char SNR fallback on cells whose curve was skipped.
    curve_expected = any(
        _find_component(cell, "characterization.detection_curve") is not None
        for cell in collection.records
    )
    sweep_jmags = [
        jmag for cell in collection.records if (jmag := _record_jmag(cell)) is not None
    ]
    multi_diameter = len({_record_scene_disk_mas(r) for r in collection.records}) > 1
    grid_disks_mas = sorted({_record_scene_disk_mas(r) for r in collection.records})
    grid_max_disk_mas = grid_disks_mas[-1] if multi_diameter else None
    retuned_disk_grid = ";".join(f"{d:g}" for d in grid_disks_mas) if multi_diameter else ""
    def price(planet: Any, raw: Any, host: Any, host_disk: Any,
              target_disk_mas: float | None, record: RunRecord) -> dict[str, Any]:
        """One planet priced on the chips of one cell."""

        sensitivity = _find_component(record, "sensitivity.detection_curve")
        performance = _find_component(record, "performance.standard")
        # The sweep simulates a discrete J-mag grid. Rescale this cell's
        # stellar photon rate to the planet's
        # actual host J mag (first-order flux scaling 10^(-0.4*dJ)) consistently
        # across photon rates, detection SNR, and characterization SNR while
        # keeping sky and detector dark counts unscaled.
        record_jmag = _record_jmag(record)
        target_jmag = _float_value(raw, "sy_jmag")
        jmag_flux_scale = (
            10.0 ** (-0.4 * (target_jmag - record_jmag))
            if record_jmag is not None and target_jmag is not None
            else 1.0
        )
        reflected_contrast = float(planet.contrast)
        limit = _contrast_limit_at(record, planet.separation_mas)
        has_sens_tp = (
            sensitivity is not None
            and sensitivity.get("separations_mas") is not None
            and sensitivity.get("planet_throughputs") is not None
        )
        donor_dark_detected_fraction = _first_float(
            performance, "dark_detected_fraction", default=1.0
        )
        dark_detected_fraction = _target_dark_detected_fraction(
            record,
            performance,
            jmag_flux_scale=float(jmag_flux_scale),
        )
        stellar_rate = _stellar_rate_hz(record) * jmag_flux_scale
        if has_sens_tp:
            throughput_dark = _interp_payload(
                sensitivity,
                "separations_mas",
                "planet_throughputs",
                planet.separation_mas,
                default=1.0,
            )
            planet_base_hz = stellar_rate * dark_detected_fraction
        elif performance is not None:
            throughput_dark = _first_float(
                performance, "planet_dark_throughput_used", default=1.0
            )
            perf_base = _first_float(
                performance, "planet_rate_base_hz", default=float("nan")
            )
            if np.isfinite(perf_base) and perf_base >= 0.0:
                sat_ratio = (
                    dark_detected_fraction / donor_dark_detected_fraction
                    if donor_dark_detected_fraction > 0.0
                    else 1.0
                )
                planet_base_hz = perf_base * jmag_flux_scale * sat_ratio
            else:
                bright_base = _first_float(
                    performance, "bright_rate_hz", default=_stellar_rate_hz(record)
                )
                planet_base_hz = bright_base * dark_detected_fraction * jmag_flux_scale
        else:
            throughput_dark = 1.0
            planet_base_hz = stellar_rate
        realized_null = _first_float(
            sensitivity,
            "realized_null_depth_kilo",
            "realized_null_depth",
            default=0.0,
        )
        effective_null = _interp_payload(
            sensitivity,
            "separations_mas",
            "effective_null_with_disk_by_separation",
            planet.separation_mas,
            default=_first_float(
                sensitivity, "effective_null_with_disk", default=realized_null
            ),
        )
        # The stages publish their disk terms against stellar diameter for the
        # chips tuned to the scene star; read them at this host's diameter.
        scene_disk_mas = _record_scene_disk_mas(record)
        # A host without a radius is assumed to be the configured scene star.
        host_disk_mas = (
            host_disk[0] if host_disk is not None
            else scene_disk_mas if target_disk_mas is None else target_disk_mas
        )
        disk_null_floor = _first_float(sensitivity, "disk_null_floor", default=0.0)
        det_disk_mas = scene_disk_mas
        if np.isclose(host_disk_mas, scene_disk_mas):
            det_status = "corrected"
            det_disk_mas = host_disk_mas
        elif not np.isfinite(effective_null):
            det_status = "separation outside the sensitivity grid"
        elif not _leakage_follows_null_curve(performance, sensitivity, effective_null):
            det_status = "no per-separation null for the leakage"
        else:
            host_null, host_floor, det_status, evaluated_mas = _detection_null_at_host(
                record, sensitivity, float(planet.separation_mas), host_disk_mas,
                float(effective_null),
            )
            if det_status.startswith("corrected"):
                effective_null, disk_null_floor = host_null, host_floor
                det_disk_mas = evaluated_mas
        planet_rate = planet_base_hz * reflected_contrast * max(throughput_dark, 0.0)
        leakage_rate = _detected_leakage_rate_for_planet(
            performance=performance,
            sensitivity=sensitivity,
            separation_mas=float(planet.separation_mas),
            stellar_rate_hz=float(stellar_rate),
            effective_null=float(effective_null),
            jmag_flux_scale=float(jmag_flux_scale),
            target_dark_detected_fraction=float(dark_detected_fraction),
        )
        snr_det = _detection_snr_for_planet(
            record=record,
            sensitivity=sensitivity,
            reflected_contrast=reflected_contrast,
            separation_mas=float(planet.separation_mas),
            throughput_dark=float(throughput_dark),
            effective_null=float(effective_null),
            stellar_rate_hz=float(stellar_rate),
            jmag_flux_scale=float(jmag_flux_scale),
            contrast_limit=limit,
            planet_rate_detected_hz=float(planet_rate),
            leakage_rate_detected_hz=float(leakage_rate),
        )
        host_char = _find_component(record, "characterization.spectro")
        char = host_char
        char_curve = _find_component(record, "characterization.detection_curve")
        char_record = record
        char_rate_scale = jmag_flux_scale
        char_floor_scaled_from_jmag = float("nan")
        char_metadata_from_donor = False
        if char_curve is None and curve_expected:
            # The nearest J-mag cell skipped its characterization curve
            # (skip_jmags); borrow the nearest curve-bearing cell's chip
            # (throughput, static leak) and rescale the stellar rate to the
            # host magnitude. The realized floor, eps, and systematic
            # bandwidth depend on J, so they come from the host's own cell.
            # A donor retuned for the same stellar diameter when one exists,
            # else the smallest diameter at or above the host's (its curve is
            # then corrected below).
            curve_records = [
                r
                for r in collection.records
                if _find_component(r, "characterization.detection_curve")
                is not None
            ]
            same_disk = [
                r for r in curve_records
                if np.isclose(_record_scene_disk_mas(r), scene_disk_mas)
            ]
            if curve_records and target_jmag is not None:
                char_record = _nearest_record(
                    same_disk or curve_records,
                    target_jmag,
                    None if same_disk else target_disk_mas,
                )
                donor_char = _find_component(char_record, "characterization.spectro")
                char_curve = _char_curve_rescaled_to_cell(
                    _find_component(char_record, "characterization.detection_curve"),
                    donor_spectro=donor_char,
                    cell_spectro=host_char,
                )
                if (
                    char_curve.get("detected_stellar_rate_hz") is None
                    and donor_char is not None
                    and donor_char.get("detected_stellar_rate_hz") is not None
                ):
                    char_curve["detected_stellar_rate_hz"] = donor_char[
                        "detected_stellar_rate_hz"
                    ]
                # Keep the host cell's own characterization.spectro metadata
                # whenever it exists; fall back to the donor only when the host
                # cell has no spectro component at all.
                if host_char is None:
                    char = donor_char
                    char_metadata_from_donor = donor_char is not None
                char_record_jmag = _record_jmag(char_record)
                if char_record_jmag is not None:
                    char_floor_scaled_from_jmag = char_record_jmag
                char_rate_scale = (
                    10.0 ** (-0.4 * (target_jmag - char_record_jmag))
                    if char_record_jmag is not None
                    else 1.0
                )
        char_meta_record = record if host_char is not None else char_record
        # A borrowed curve carries the donor cell's per-anchor disk arrays, so
        # it moves with the donor chips at the donor's scene diameter.
        char_statuses: list[str] = []
        curve_scene_mas = _record_scene_disk_mas(char_record)
        if char_curve is not None and not _same_disk_mas(host_disk_mas, curve_scene_mas):
            char_curve, status = _char_curve_at_host(
                char_curve, host_disk_mas, curve_scene_mas,
                constraint_is_physical_disk=_optimizer_constrains_physical_disk(
                    char_record, "characterization.detection_curve"
                ),
            )
            char_statuses.append(f"characterization curve: {status}")
        meta_scene_mas = _record_scene_disk_mas(char_meta_record)
        if char is not None and not _same_disk_mas(host_disk_mas, meta_scene_mas):
            char, status = _char_spectro_at_host(
                char, host_disk_mas, meta_scene_mas,
                constraint_is_physical_disk=_optimizer_constrains_physical_disk(
                    char_meta_record, "characterization.spectro"
                ),
            )
            char_statuses.append(f"characterization spectro: {status}")
        char_planet, char_leakage, char_snr, char_max_r = (
            _characterization_rates_for_planet(
            record=char_record,
            char=char,
            char_curve=char_curve,
            planet_contrast=reflected_contrast,
            planet_separation_mas=float(planet.separation_mas),
            fallback_planet_rate_hz=planet_rate,
            fallback_leakage_rate_hz=leakage_rate,
            stellar_rate_scale=char_rate_scale,
            curve_expected=curve_expected,
            host_record=record,
            char_meta_record=char_meta_record,
            host_stellar_rate_scale=jmag_flux_scale,
        ))
        char_source = char if char is not None else char_curve
        n_spectro_ports = 0 if char_source is None else _spectro_port_count(char_source)
        char_throughput = _first_float(char, "spectro_throughput", default=0.0)
        char_leak_fraction = _first_float(
            char, "spectro_band_leak_fraction", "spectro_leak_fraction", default=0.0
        )
        anchors = (
            None if char_curve is None
            else _characterization_curve_throughput_and_leak(
                char_curve, float(planet.separation_mas)
            )
        )
        if anchors is not None and anchors[2]:
            char_throughput, char_leak_fraction = float(anchors[0]), float(anchors[1])
        char_separation_valid = bool(np.isfinite(char_snr)) and bool(
            (
                np.isfinite(char_planet)
                and np.isfinite(char_leakage)
                and char_curve is not None
                and _payload_vector(char_curve, "separations_mas") is not None
                and float(np.nanmin(_payload_vector(char_curve, "separations_mas")))
                <= float(planet.separation_mas)
                <= float(np.nanmax(_payload_vector(char_curve, "separations_mas")))
            )
            if char_curve is not None
            else (
                (np.isfinite(limit) and limit > 0.0)
                if limit is not None
                else (np.isfinite(throughput_dark) and throughput_dark >= 0.0)
            )
        )
        separation_valid = bool(
            (np.isfinite(limit) and limit > 0.0)
            if limit is not None
            else (np.isfinite(throughput_dark) and throughput_dark >= 0.0)
        )

        def applied(statuses: list[str]) -> bool:
            return all(s.startswith("corrected") and "clamped" not in s for s in statuses)

        char_status_pairs = [tuple(s.split(": ", 1)) for s in char_statuses]
        # The diameter characterization's disk terms were evaluated at: the
        # host's (or a clamp's) when every correction applied, else the chip's.
        clamps = [float(s.split("clamped at ", 1)[1].split(" mas")[0])
                  for _, s in char_status_pairs if "clamped at " in s]
        char_disk_evaluated = (
            (clamps[0] if clamps else host_disk_mas)
            if all(s.startswith("corrected") for _, s in char_status_pairs)
            else curve_scene_mas
        )
        donor_jmag = _record_jmag(char_record)
        char_donor = (
            f"curve from J {'unknown' if donor_jmag is None else f'{donor_jmag:g}'}, "
            f"{_record_scene_disk_mas(char_record):g} mas"
            if char_record is not record and char_curve is not None
            else ""
        )
        radius = float(planet.radius_rearth)
        if not np.isfinite(radius) and raw is not None:
            mass = _float_value(raw, "pl_bmasse")
            radius = (
                chen_kipping_2017_radius(mass) if mass and mass > 0 else float("nan")
            )
        row = {
            "name": planet.name,
            "hostname": "" if raw is None else str(raw.get("hostname") or ""),
            "category": planet.planet_type
            if np.isfinite(radius)
            else classify_by_radius(radius),
            "dist_pc": _float_value(raw, "sy_dist"),
            "host_jmag": _float_value(raw, "sy_jmag"),
            "spectral_type": (
                raw.get("st_spectype")
                if raw is not None and isinstance(raw.get("st_spectype"), str)
                else ""
            ),
            # The diameter the detection disk term was evaluated at (the
            # grid's largest diameter when the host is clamped there, the
            # scene star when uncorrected); host_disk_mas is the requested one.
            "assumed_star_disk_mas": float(det_disk_mas),
            "star_disk_source": _star_disk_source(
                host_disk,
                [("detection", det_status)],
                cell_disk_mas=scene_disk_mas if multi_diameter else None,
                grid_max_disk_mas=grid_max_disk_mas,
            ),
            "char_star_disk_source": _star_disk_source(
                host_disk,
                char_status_pairs,
                cell_disk_mas=scene_disk_mas if multi_diameter else None,
                grid_max_disk_mas=grid_max_disk_mas,
            ),
            # Scene diameter of the cell whose chips the row uses, and of the
            # cell its characterization curve came from (a donor if borrowed).
            "cell_disk_mas": float(scene_disk_mas),
            "cell_jmag": float("nan") if record_jmag is None else float(record_jmag),
            "retuned_disk_grid_mas": retuned_disk_grid,
            "char_chip_disk_mas": float(scene_disk_mas),
            "char_assumed_star_disk_mas": float(char_disk_evaluated),
            "char_cell_disk_mas": (
                float(_record_scene_disk_mas(char_record))
                if char_curve is not None
                else float(scene_disk_mas)
            ),
            "host_disk_mas": float(host_disk_mas) if host_disk is not None else float("nan"),
            "host_archive_radii_rsun": (
                "" if host is None
                else ";".join(f"{r:g}" for r in host.archive_radii_rsun)
            ),
            "disk_null_floor": float(disk_null_floor),
            "radius_rearth": radius,
            "radius_is_estimated": int(bool(planet.radius_is_estimated)),
            "sma_au": _float_value(raw, "pl_orbsmax"),
            "ang_sep_mas": float(planet.separation_mas),
            "reflected_contrast": reflected_contrast,
            "throughput_dark": float(throughput_dark),
            "realized_null": float(realized_null),
            "effective_null": float(effective_null),
            "photon_rate_at_chip": float(stellar_rate),
            "leakage_rate_dark": float(leakage_rate),
            "planet_signal_rate_dark": float(planet_rate),
            "snr_det_4h": float(snr_det),
            # CV of the leak fluctuation against this row's effective null;
            # the scene cell's CV when sensitivity publishes no absolute RMS.
            "null_instability": _row_null_instability(sensitivity, effective_null),
            "ft_servo_bandwidth_hz": _frame_rate_hz(record),
            "sky_rate_per_dark_port": _sky_rate_per_dark_port_at(
                record, float(planet.separation_mas)
            ),
            "dark_rate_per_dark_port": _first_float(
                _find_component(record, "performance.standard"),
                "dark_rate_hz_per_port",
                default=0.0,
            ),
            # Hosts beyond the simulated J range take the edge cell's floor,
            # eps, and bandwidth without extrapolation.
            "host_jmag_outside_sweep": int(
                target_jmag is not None
                and bool(sweep_jmags)
                and not min(sweep_jmags) <= target_jmag <= max(sweep_jmags)
            ),
            "char_floor_scaled_from_jmag": float(char_floor_scaled_from_jmag),
            # The donor had no realized floor: every anchor took the host
            # cell's scene floor.
            "char_floor_from_host_scene": int(
                bool(char_curve is not None and char_curve.get("floor_from_host_scene"))
            ),
            "char_metadata_from_donor": int(char_metadata_from_donor),
            # At the planet's separation on the curve anchors when the curve
            # priced the SNR, else the scalar retune's values.
            "char_spectro_throughput": char_throughput,
            "char_spectro_null_depth": _first_float(
                char, "spectro_band_on_axis_null_depth", "spectro_null_depth",
                default=0.0,
            ),
            "char_spectro_design_null_depth": _first_float(
                char, "spectro_null_depth", default=0.0
            ),
            "char_dark_null_depth": _first_float(char, "dark_null_depth", default=0.0),
            # Rates before the spectrograph; the SNR and the characterization
            # PDI charge char_broadband_throughput to every optical term.
            "char_planet_signal_rate": float(char_planet),
            "char_leakage_rate": float(char_leakage),
            "char_broadband_throughput": _broadband_throughput(char_curve, char),
            # At the host's diameter when star_disk_source says so.
            "char_disk_leak": _first_float(
                char, "spectro_band_disk_leak", "spectro_disk_leak", default=0.0
            ),
            "char_design_disk_leak": _first_float(
                char, "spectro_disk_leak", default=0.0
            ),
            "char_spectro_leak_fraction": char_leak_fraction,
            "char_snr_4h": float(char_snr),
            # Spectro-port background for the characterization PDI: sky is the
            # arm total per logical port, dark the per-port rate in the
            # stage's D budget.
            "char_n_spectro_ports": n_spectro_ports,
            "char_sky_rate_per_spectro_port": _curve_value_at_separation(
                char_curve,
                "sky_rate_hz_per_spectro_port",
                float(planet.separation_mas),
                default=_first_float(char, "sky_rate_hz_per_spectro_port", default=0.0),
            ),
            "char_dark_rate_per_spectro_port": (
                _char_dark_rate_hz_per_port(
                    char,
                    integration_time_s=_integration_time_s_for_record(char_meta_record),
                    n_spectro_ports=n_spectro_ports,
                )
                if char is not None
                else 0.0
            ),
            # Largest R with per-bin SNR >= 3, computed per planet from its
            # characterization rates (previously this column copied the
            # scene-level max_spectral_resolution, identical for every row).
            # A row blended across two J cells carries the nearer contributing
            # cell's value, not one recomputed from the blended rates, so it
            # can exceed what the row's blended SNR supports.
            "char_max_R": float(char_max_r),
            "lambert_phase_convention": str(phase_convention),
            "lambert_phase_factor": float(phi),
            # Retained under legacy column name for downstream paper scripts.
            "orbit_averaged_lambert_phase": float(phi),
            "separation_valid": separation_valid,
            # False when the characterization SNR could not be priced.
            "char_separation_valid": char_separation_valid,
            "pdi_recover_both_qu": _pdi_recover_both_qu(record),
            "pdi_hwp_rotation_rate_hz": _pdi_hwp_rotation_rate_hz(record),
            "pdi_imperfection_budget": _pdi_imperfection_budget(record),
            "pdi_n_dark_ports_per_arm": _n_dark_ports_per_arm(record),
            # Private, for _combine_cell_rows: per-mode validity, whether the
            # disk correction to the host's diameter was applied, the donor.
            "_det_valid": separation_valid and float(snr_det) > 0.0,
            "_char_valid": char_separation_valid and float(char_snr) > 0.0,
            "_det_corrected": applied([det_status]),
            "_char_corrected": applied([status for _, status in char_status_pairs]),
            "_has_char": char_source is not None,
            "_char_donor": char_donor,
        }
        return row

    for planet in planets:
        raw = by_name.get(planet.name)
        host = hosts.get(str(raw.get("hostname") or "").strip()) if raw is not None else None
        host_disk = None if host is None else host_angular_diameter_mas(host)
        # Price the planet on the cells bracketing its host in J and, among
        # cells retuned for a grid of stellar diameters, on the chips tuned
        # just below and just above the host's diameter (the configured scene
        # star for a host without a radius); see _bracketing_cells.
        target_disk_mas = (
            host_disk[0] if host_disk is not None else _scene_star_disk_config_mas(collection)
        )
        levels = _bracketing_cells(
            collection.records, _float_value(raw, "sy_jmag"), target_disk_mas
        )
        rows.append(_combine_cell_rows([
            (weight, [price(planet, raw, host, host_disk, target_disk_mas, rec) for rec in cands])
            for weight, cands in levels
        ]))
    rows.sort(key=lambda item: float(item.get("snr_det_4h") or 0.0), reverse=True)
    return rows


def _survey_config_summary(collection: RunCollection) -> dict[str, Any]:
    from nullsim.outputs.plots.detection_space import (
        _BUNDLED_PLANET_CATALOG,
        _catalog_config,
    )

    catalog_cfg = _catalog_config(collection)
    catalog_path = (
        catalog_cfg.snapshot_path
        if catalog_cfg is not None
        else _BUNDLED_PLANET_CATALOG
    )
    phase_convention = (
        catalog_cfg.phase_convention
        if catalog_cfg is not None
        else "orbit_averaged"
    )
    return {
        "wavelength_m": float(collection.config.grid.wavelength_center_um) * 1.0e-6,
        "bandwidth_m": float(collection.config.grid.wavelength_bandwidth_um) * 1.0e-6,
        "integration_time_s": _integration_time_s(collection),
        "top_n": 10,
        "run_name": collection.config.run.name,
        "config_hash": collection.config.config_hash,
        "planet_catalog": catalog_path.name,
        "planet_catalog_retrieval_date": (
            None if catalog_cfg is None else catalog_cfg.retrieval_date.isoformat()
        ),
        # "file_date": the pull date was not recorded; the date is the file's.
        "planet_catalog_retrieval_date_basis": (
            None if catalog_cfg is None else catalog_cfg.retrieval_date_basis
        ),
        "planet_catalog_amendments": (
            []
            if catalog_cfg is None
            else [a.model_dump(mode="json") for a in catalog_cfg.amendments]
        ),
        "star_disk_model": (
            "One radius per host (median archive st_rad over its planets), else a "
            "main-sequence radius from st_mass inside its domain (Demircan & "
            "Kahraman 1991), else the cell's scene star. Disk terms are read from "
            "the stages' published disk-vs-diameter arrays (a local power law in "
            "diameter) for the chips of each cell the host is priced on. Hosts "
            "between two simulated J take both cells where both are valid "
            "(cell_jmag_lo/hi; weights on the upper det_jmag_weight_hi and "
            "char_jmag_weight_hi); when the sweep retunes chips on a "
            "grid of stellar diameters, each J level offers the chips tuned just "
            "below and just above the host's diameter and each mode keeps the "
            "better (det_chip_choice, char_chip_choice); star_disk_source says "
            "which terms used the host diameter."
        ),
        "lambert_phase_convention": phase_convention,
        "snr_model": (
            "host-flux-consistent performance.standard._compute_snr on each "
            "bracketing cell, log SNR interpolated linearly in host J "
            "(fallback when rate metadata absent: "
            "target_snr * planet_contrast / contrast_curve_limit * sqrt(jmag_flux_scale))"
        ),
    }


def _exoplanet_table_columns() -> list[str]:
    return [
        "name",
        "hostname",
        "category",
        "dist_pc",
        "host_jmag",
        "spectral_type",
        "assumed_star_disk_mas",
        "star_disk_source",
        "cell_disk_mas",
        "char_cell_disk_mas",
        "char_star_disk_source",
        "char_assumed_star_disk_mas",
        "char_chip_disk_mas",
        "retuned_disk_grid_mas",
        "cell_jmag",
        "char_cell_jmag",
        "cell_jmag_lo",
        "cell_jmag_hi",
        "det_jmag_weight_hi",
        "char_jmag_weight_hi",
        "det_chip_choice",
        "char_chip_choice",
        "host_disk_mas",
        "host_archive_radii_rsun",
        "disk_null_floor",
        "radius_rearth",
        "radius_is_estimated",
        "sma_au",
        "ang_sep_mas",
        "separation_valid",
        "reflected_contrast",
        "throughput_dark",
        "realized_null",
        "effective_null",
        "photon_rate_at_chip",
        "leakage_rate_dark",
        "planet_signal_rate_dark",
        "snr_det_4h",
        "null_instability",
        "ft_servo_bandwidth_hz",
        "sky_rate_per_dark_port",
        "dark_rate_per_dark_port",
        "host_jmag_outside_sweep",
        "char_floor_scaled_from_jmag",
        "char_floor_from_host_scene",
        "char_metadata_from_donor",
        "char_spectro_throughput",
        "char_spectro_null_depth",
        "char_spectro_design_null_depth",
        "char_dark_null_depth",
        "char_planet_signal_rate",
        "char_leakage_rate",
        "char_broadband_throughput",
        "char_disk_leak",
        "char_design_disk_leak",
        "char_spectro_leak_fraction",
        "char_snr_4h",
        "char_separation_valid",
        "char_max_R",
        "char_n_spectro_ports",
        "char_sky_rate_per_spectro_port",
        "char_dark_rate_per_spectro_port",
    ]


def _pdi_table_columns() -> list[str]:
    return [
        "name",
        "hostname",
        "category",
        "dist_pc",
        "host_jmag",
        "spectral_type",
        "radius_rearth",
        "radius_is_estimated",
        "sma_au",
        "ang_sep_mas",
        "separation_valid",
        "pol_fraction",
        "pol_phase_convention",
        "pol_fraction_orbit_avg",
        "pdi_recover_both_qu",
        "pdi_hwp_rotation_rate_hz",
        "cell_jmag",
        "cell_disk_mas",
        "char_cell_jmag",
        "char_chip_disk_mas",
        "det_jmag_weight_hi",
        "char_jmag_weight_hi",
        "leakage_rate_dark",
        "planet_signal_rate_dark",
        "sky_rate_per_dark_port",
        "dark_rate_per_dark_port",
        "char_planet_signal_rate_pdi",
        "char_leakage_rate_pdi",
        "char_broadband_throughput",
        "snr_det_4h",
        "snr_pdi_continuous_4h",
        "snr_char_pdi_continuous_4h",
        "pdi_advantage_4h",
        "t5sigma_pdi_continuous_h",
        "t5sigma_char_pdi_continuous_h",
    ]


def _top_rows_by_category(
    rows: list[dict[str, Any]], *, n: int
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(str(row.get("category") or "Other"), []).append(row)
    for category, category_rows in out.items():
        out[category] = sorted(
            category_rows,
            key=lambda item: float(item.get("snr_det_4h") or 0.0),
            reverse=True,
        )[:n]
    return out


# Display labels for the LaTeX survey tables. The catalog classifier keeps its
# versioned internal names; the paper prose says "Super Earth" / "Ice Giant".
_CATEGORY_DISPLAY_LABELS = {
    "Super-Earth": "Super Earth",
    "Neptune-like": "Ice Giant",
}


def _display_category(category: str) -> str:
    return _CATEGORY_DISPLAY_LABELS.get(category, category)


def _jmag_caption(rows: Iterable[Mapping[str, Any]], weight_key: str) -> str:
    """Caption sentence when a row's mode was priced on two simulated magnitudes."""

    if not any(0.0 < float(row.get(weight_key) or 0.0) < 1.0 for row in rows):
        return ""
    return (
        r" A host between two simulated $J$ magnitudes is priced on both cells, "
        r"each scaled to the host's flux, and its SNR interpolated linearly in "
        r"$J$ in log SNR where both are valid; otherwise the valid cell alone "
        r"prices it."
    )


def _disk_floor_caption(
    rows: Iterable[Mapping[str, Any]],
    source_key: str = "star_disk_source",
    disk_key: str = "assumed_star_disk_mas",
) -> str:
    """Caption sentences saying which stellar diameter set one mode's disk floors.

    ``source_key`` and ``disk_key`` are the mode's disk-source and evaluated
    diameter columns. Empty when no selected row records a diameter, so no
    star is invented.
    """

    rows = [row for row in rows if row.get(disk_key) is not None]
    if not rows:
        return ""
    sources = [str(row.get(source_key) or "scene_star") for row in rows]
    if all(src.startswith("scene_star") for src in sources):
        diameters = sorted({float(row[disk_key]) for row in rows})
        listed = ", ".join(f"{d:g}" for d in diameters)
        return (
            f" Stellar disk leakage assumes the simulated {listed}\\,mas star "
            "for every host."
        )
    note = (
        " Stellar disk leakage is evaluated per host, at each host's own angular "
        "diameter (archive stellar radius"
    )
    if any(src.startswith("main_sequence_mass_estimate") for src in sources):
        note += ", or a main sequence radius from the stellar mass"
    grid = next((str(row["retuned_disk_grid_mas"]) for row in rows
                 if row.get("retuned_disk_grid_mas")), "")
    if grid:
        note += (
            "). Chips are retuned on a grid of stellar diameters ("
            + ", ".join(grid.split(";"))
            + "\\,mas). A host between two grid diameters is priced on the chips "
            "tuned just below and just above it, each corrected to the host's "
            "diameter with its own response, and the better valid chip is kept; "
            "a host on a grid diameter or beyond the grid uses one chip."
        )
    else:
        note += (
            "), on the chips tuned for the simulated star; the chips are not "
            "retuned per host."
        )
    if any(src.startswith("scene_star") or "at scene star" in src for src in sources):
        note += (
            " Rows whose host radius or stage disk response is unavailable use "
            "the simulated star's disk."
        )
    if any("clamped at" in src for src in sources):
        note += (
            " Hosts larger than the stage's largest tabulated diameter are "
            "evaluated at that diameter (the disk response is not monotonic "
            "in diameter, so this is neither a lower nor an upper bound)."
        )
    return note


def _latex_exoplanet_table(top_by_category: Mapping[str, list[dict[str, Any]]]) -> str:
    rows = [
        row
        for category in sorted(top_by_category)
        for row in top_by_category[category][:3]
    ]
    lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Detection mode ranking of confirmed exoplanets within "
        r"50\,pc visible from Maunakea. Columns give the planet class, host "
        r"$J$ magnitude, angular separation, assumed reflected light "
        r"contrast ($A_g = 0.3$), and the predicted KILO detection SNR in a "
        r"4\,h integration." + _jmag_caption(rows, "det_jmag_weight_hi")
        + _disk_floor_caption(rows) + "}",
        r"\label{tab:exoplanet_survey}",
        r"\begin{tabular}{llrrrr}",
        r"\hline",
        r"Planet & Class & $J$ & Sep. (mas) & Contrast & SNR$_{4h}$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{_tex_escape(row['name'])} & "
            f"{_tex_escape(_display_category(row['category']))} & "
            f"{float(row.get('host_jmag') or 0):.2f} & "
            f"{float(row.get('ang_sep_mas') or 0):.1f} & "
            f"{float(row.get('reflected_contrast') or 0):.1e} & "
            f"{float(row.get('snr_det_4h') or 0):.2f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _top_rows_by_char_snr(
    rows: list[dict[str, Any]],
    n: int,
) -> dict[str, list[dict[str, Any]]]:
    """Top-n rows per category ranked by finite characterization SNR."""

    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        snr = float(row.get("char_snr_4h") or 0.0)
        if not np.isfinite(snr) or snr <= 0.0:
            continue
        out.setdefault(str(row.get("category") or "Unknown"), []).append(row)
    return {
        category: sorted(
            category_rows,
            key=lambda item: float(item.get("char_snr_4h") or 0.0),
            reverse=True,
        )[:n]
        for category, category_rows in out.items()
    }


def _format_char_max_r(value: float) -> str:
    if not np.isfinite(value) or value <= 0.0:
        return "--"
    if value >= 9999.5:
        return r"$\geq 10^4$"
    return f"{value:.0f}"


def _latex_characterization_table(
    top_by_category: Mapping[str, list[dict[str, Any]]],
) -> str:
    rows = [
        row
        for category in sorted(top_by_category)
        for row in top_by_category[category]
    ]
    notes = ""
    if any(_float_value(row, "char_floor_scaled_from_jmag") is not None for row in rows):
        notes += (
            r" A simulated $J$ cell that a host is priced on and that has no "
            r"characterization curve uses the chip throughput and static leak "
            r"of the nearest cell that has one, with its realized leakage floor scaled by "
            r"the ratio of the two cells' retuned spectro floors, and with "
            r"the systematic $\epsilon$ and bandwidth of the host's own "
            r"retuned spectro port."
        )
    if any(row.get("host_jmag_outside_sweep") for row in rows):
        notes += (
            r" Hosts outside the simulated $J$ range use the nearest cell "
            r"without extrapolation."
        )
    notes += _jmag_caption(rows, "char_jmag_weight_hi") + _disk_floor_caption(
        rows, "char_star_disk_source", "char_assumed_star_disk_mas"
    )
    lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Characterization mode ranking of confirmed exoplanets "
        r"within 50\,pc visible from Maunakea: the ten highest "
        r"characterization SNR planets of each class. SNR$_{\rm char}$ is "
        r"the integrated one spectro port characterization SNR in a 4\,h "
        r"integration; $R_{\rm SNR \geq 3}$ is the largest spectral "
        r"resolving power at which each Nyquist sampled bin retains "
        r"SNR $\geq 3$, capped at the $R = 10^4$ AWG design limit." + notes + "}",
        r"\label{tab:characterization_survey}",
        r"\begin{tabular}{llrrrrr}",
        r"\hline",
        r"Planet & Class & $J$ & Sep. (mas) & Contrast & "
        r"SNR$_{\rm char}$ & $R_{\rm SNR \geq 3}$ \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{_tex_escape(row['name'])} & "
            f"{_tex_escape(_display_category(row['category']))} & "
            f"{float(row.get('host_jmag') or 0):.2f} & "
            f"{float(row.get('ang_sep_mas') or 0):.1f} & "
            f"{float(row.get('reflected_contrast') or 0):.1e} & "
            f"{float(row.get('char_snr_4h') or 0):.1f} & "
            f"{_format_char_max_r(float(row.get('char_max_R') or 0))} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _latex_pdi_table(rows: list[dict[str, Any]]) -> str:
    phase_conv = (
        str(rows[0].get("pol_phase_convention") or "orbit_averaged")
        if rows
        else "orbit_averaged"
    )
    pol_desc = (
        r"quadrature peak $|P|$"
        if phase_conv == "quadrature"
        else r"orbit averaged $|P|$"
    )
    lines = [
        r"\begin{table*}",
        r"\centering",
        r"\caption{Polarimetric differential imaging survey: top catalogued "
        rf"planets ranked by 4\,h detection PDI SNR ({pol_desc}). "
        r"Columns give the angular separation, "
        r"polarization fraction, detection mode SNR, detection PDI SNR at "
        r"4\,h, and the integration time at which the PDI channel crosses "
        r"$5\sigma$.}",
        r"\label{tab:pdi_survey}",
        r"\begin{tabular}{lrrrrr}",
        r"\hline",
        r"Planet & Sep. (mas) & $|P|$ & SNR$_{\rm det}$ & SNR$_{\rm PDI}$ & t$_{5\sigma}$ (h) \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{_tex_escape(row['name'])} & "
            f"{float(row.get('ang_sep_mas') or 0):.1f} & "
            f"{float(row.get('pol_fraction_orbit_avg') or 0):.2f} & "
            f"{float(row.get('snr_det_4h') or 0):.2f} & "
            f"{float(row.get('snr_pdi_continuous_4h') or 0):.2f} & "
            f"{float(row.get('t5sigma_pdi_continuous_h') or 0):.2f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _pdi_row(row: dict[str, Any], collection: RunCollection) -> dict[str, Any] | None:
    radius = float(row.get("radius_rearth") or 0.0)
    if radius <= 0.0:
        return None
    phase_convention = str(row.get("lambert_phase_convention") or "orbit_averaged")
    if phase_convention == "quadrature":
        pol = float(_blended_peak_polarization(radius))
    else:
        pol = _orbit_averaged_polarization_fraction(radius)
    tint = _FOUR_HOURS_S
    scale = _scalar_to_dual_pol_rate_scale(collection)
    planet_raw = float(row.get("planet_signal_rate_dark") or 0.0)
    leakage_raw = float(row.get("leakage_rate_dark") or 0.0)
    # ``is None`` checks: a legitimate characterization rate of 0.0 must
    # not silently fall back to the detection-mode rate (review 2026-06-10
    # nit). The fallback takes the unscaled rate so the factor applies once.
    char_planet_raw = row.get("char_planet_signal_rate")
    char_leakage_raw = row.get("char_leakage_rate")
    planet = planet_raw * scale
    leakage = leakage_raw * scale
    # The spectrograph's throughput on the characterization port, as the
    # broadband characterization SNR charged it (1 on the detection fallback).
    char_optical = (
        1.0 if char_planet_raw is None or row.get("char_broadband_throughput") is None
        else float(row["char_broadband_throughput"])
    )
    char_planet = scale * float(
        planet_raw if char_planet_raw is None else char_planet_raw
    )
    char_leakage = scale * float(
        leakage_raw if char_leakage_raw is None else char_leakage_raw
    )
    # Detected: the PDI SNR charges the throughput; the exported rates do not.
    char_planet_det, char_leakage_det = char_optical * char_planet, char_optical * char_leakage
    sky = float(row.get("sky_rate_per_dark_port") or 0.0)
    dark = float(row.get("dark_rate_per_dark_port") or 0.0)
    row_record = _record_for_pdi_row(collection, row)
    n_dark = _pdi_n_dark_ports_for_row(row, row_record)
    recover_both_qu = (
        _coerce_bool(row["pdi_recover_both_qu"])
        if "pdi_recover_both_qu" in row
        else _pdi_recover_both_qu(row_record)
    )
    saved_hwp_rate = _row_pdi_hwp_rotation_rate_hz(row)
    hwp_rate_hz = (
        saved_hwp_rate
        if saved_hwp_rate is not None
        else _pdi_hwp_rotation_rate_hz(row_record)
    )
    mod_period_s = 1.0 / hwp_rate_hz if hwp_rate_hz > 0.0 else 0.0
    pdi_budget = _pdi_imperfection_budget_for_row(row, row_record)
    sep_valid = (
        _coerce_bool(row["separation_valid"])
        if "separation_valid" in row
        else True
    )
    char_sep_valid = (
        _coerce_bool(row["char_separation_valid"])
        if "char_separation_valid" in row
        else sep_valid
    )
    if not sep_valid:
        snr_pdi = 0.0
        t5_pdi_h = float("inf")
    else:
        snr_pdi = _signal_to_noise_pdi_rates(
            planet,
            leakage,
            tint,
            pol,
            n_dark,
            sky_rate_hz=sky,
            dark_rate_hz=dark,
            recover_both_qu=recover_both_qu,
            modulation_period_s=mod_period_s,
            imperfection_budget=pdi_budget,
        )
        t5_pdi_h = _time_to_snr5_pdi_h(
            planet,
            leakage,
            pol,
            n_dark,
            snr_at_tint=snr_pdi,
            integration_time_s=tint,
            sky_rate_hz=sky,
            dark_rate_hz=dark,
            recover_both_qu=recover_both_qu,
            modulation_period_s=mod_period_s,
            imperfection_budget=pdi_budget,
        )
    # Characterization PDI runs on the characterization chip; the saved pdi_*
    # settings are the detection chip's, so a different chip uses its own.
    char_record = _record_for_pdi_row(collection, row, "char")
    char_qu, char_period_s, char_budget, char_n_dark = (
        recover_both_qu, mod_period_s, pdi_budget, n_dark
    )
    if char_record is not row_record:
        char_view = {k: v for k, v in row.items() if not k.startswith("pdi_")}
        char_qu = _pdi_recover_both_qu(char_record)
        char_hwp_rate_hz = _pdi_hwp_rotation_rate_hz(char_record)
        char_period_s = 1.0 / char_hwp_rate_hz if char_hwp_rate_hz > 0.0 else 0.0
        char_budget = _pdi_imperfection_budget_for_row(char_view, char_record)
        char_n_dark = _pdi_n_dark_ports_for_row(char_view, char_record)
    if not char_sep_valid or not (np.isfinite(char_planet) and np.isfinite(char_leakage)):
        snr_char = 0.0
        t5_char_h = float("inf")
    else:
        # Characterization rates are spectro port rates: charge the spectro
        # ports' background. The primitive sums per-arm rates over 2 arms, so the
        # arm-total sky and the per-port dark are split evenly across the arms.
        n_spectro = int(row.get("char_n_spectro_ports") or 0)
        if n_spectro > 0:
            char_sky_arm = 0.5 * char_optical * float(
                row.get("char_sky_rate_per_spectro_port") or 0.0
            )
            char_dark_arm = 0.5 * float(row.get("char_dark_rate_per_spectro_port") or 0.0)
            snr_char = _signal_to_noise_pdi_rates(
                char_planet_det,
                char_leakage_det,
                tint,
                pol,
                n_spectro,
                sky_rate_hz=char_sky_arm,
                dark_rate_hz=char_dark_arm,
                recover_both_qu=char_qu,
                modulation_period_s=char_period_s,
                imperfection_budget=char_budget,
            )
            t5_char_h = _time_to_snr5_pdi_h(
                char_planet_det,
                char_leakage_det,
                pol,
                n_spectro,
                snr_at_tint=snr_char,
                integration_time_s=tint,
                sky_rate_hz=char_sky_arm,
                dark_rate_hz=char_dark_arm,
                recover_both_qu=char_qu,
                modulation_period_s=char_period_s,
                imperfection_budget=char_budget,
            )
        else:
            snr_char = _signal_to_noise_pdi_rates(
                char_planet_det,
                char_leakage_det,
                tint,
                pol,
                char_n_dark,
                sky_rate_hz=sky,
                dark_rate_hz=dark,
                recover_both_qu=char_qu,
                modulation_period_s=char_period_s,
                imperfection_budget=char_budget,
            )
            t5_char_h = _time_to_snr5_pdi_h(
                char_planet_det,
                char_leakage_det,
                pol,
                char_n_dark,
                snr_at_tint=snr_char,
                integration_time_s=tint,
                sky_rate_hz=sky,
                dark_rate_hz=dark,
                recover_both_qu=char_qu,
                modulation_period_s=char_period_s,
                imperfection_budget=char_budget,
            )
    det = float(row.get("snr_det_4h") or 0.0)
    return {
        "name": row.get("name"),
        "hostname": row.get("hostname"),
        "category": row.get("category"),
        "dist_pc": row.get("dist_pc"),
        "host_jmag": row.get("host_jmag"),
        "spectral_type": row.get("spectral_type"),
        "radius_rearth": radius,
        "radius_is_estimated": row.get("radius_is_estimated"),
        "sma_au": row.get("sma_au"),
        "ang_sep_mas": row.get("ang_sep_mas"),
        "separation_valid": bool(sep_valid),
        "pol_fraction": float(pol),
        "pol_phase_convention": phase_convention,
        # Retained under legacy column name for downstream paper scripts.
        "pol_fraction_orbit_avg": float(pol),
        # The chip that priced each mode, so later lookups find that record.
        **{
            key: row.get(key)
            for key in (
                "cell_jmag", "cell_disk_mas", "char_cell_jmag", "char_chip_disk_mas",
                "det_jmag_weight_hi", "char_jmag_weight_hi",
            )
            if key in row
        },
        "pdi_recover_both_qu": bool(recover_both_qu),
        "pdi_hwp_rotation_rate_hz": float(hwp_rate_hz),
        "pdi_imperfection_budget": dict(pdi_budget),
        "pdi_n_dark_ports_per_arm": int(n_dark),
        "leakage_rate_dark": leakage_raw,
        "planet_signal_rate_dark": planet_raw,
        "sky_rate_per_dark_port": sky,
        "dark_rate_per_dark_port": dark,
        # Before the spectrograph, like every survey rate; the
        # characterization PDI SNR charged char_broadband_throughput to them.
        "char_planet_signal_rate_pdi": float(char_planet),
        "char_leakage_rate_pdi": float(char_leakage),
        "char_broadband_throughput": float(char_optical),
        "snr_det_4h": float(det),
        "snr_pdi_continuous_4h": float(snr_pdi),
        "snr_char_pdi_continuous_4h": float(snr_char),
        "pdi_advantage_4h": (
            float(snr_pdi / det)
            if det > 0
            else (float("inf") if snr_pdi > 0 else 0.0)
        ),
        "t5sigma_pdi_continuous_h": t5_pdi_h,
        "t5sigma_char_pdi_continuous_h": t5_char_h,
    }


def _pdi_displayed_snr(row: Mapping[str, Any]) -> float:
    """Sort key for the PDI survey table: the displayed detection-mode PDI SNR.

    The published table displays ``snr_pdi_continuous_4h``; sorting by it keeps
    the top-of-table LaTeX/JSON selections consistent with what is shown.
    Non-finite or missing values are mapped to ``-inf`` so they sort last and
    never displace finite rows from the top.
    """

    try:
        value = float(row["snr_pdi_continuous_4h"])
    except (TypeError, ValueError, KeyError):
        return float("-inf")
    return value if np.isfinite(value) else float("-inf")


def _scalar_to_dual_pol_rate_scale(collection: RunCollection) -> float:
    """Factor converting the survey's detector rates to dual polarization.

    ``_DUAL_POL_THROUGHPUT_VS_SCALAR`` stands in for the HWP, PBS, and PM
    fiber losses of a scalar pipeline. A pipeline with polarization stages
    already carries those losses in its detector rates, so the factor is 1.
    """

    has_polarization_stages = any(
        stage.type.startswith("polarization.")
        for stage in collection.config.pipeline.stages
    )
    return 1.0 if has_polarization_stages else _DUAL_POL_THROUGHPUT_VS_SCALAR


def _coerce_bool(value: Any, *, default: bool = True) -> bool:
    """Coerce booleans and TOML/YAML-style string literals safely."""

    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"false", "0", "no", "off", ""}:
            return False
        if text in {"true", "1", "yes", "on"}:
            return True
    return bool(value)


def _pdi_recover_both_qu(source: RunCollection | RunRecord | None) -> bool:
    """Return ``recover_both_qu`` for a record or collection (default True).

    Prefers the executed ``performance.pdi`` component payload on a record so
    sweeps varying ``recover_both_qu`` across cells stay per-cell consistent;
    falls back to the stage list with strict boolean coercion.
    """

    if source is None:
        return True
    if hasattr(source, "result"):
        pdi_comp = _find_component(source, "performance.pdi")
        if isinstance(pdi_comp, Mapping):
            budget = pdi_comp.get("imperfection_budget")
            if isinstance(budget, Mapping) and "recover_both_qu" in budget:
                return _coerce_bool(budget["recover_both_qu"], default=True)
        cfg = getattr(source, "config", None)
    else:
        first_rec = _first_record(source)
        if first_rec is not None:
            return _pdi_recover_both_qu(first_rec)
        cfg = getattr(source, "config", None)
    recover = True
    pipeline = None if cfg is None else getattr(cfg, "pipeline", None)
    for stage in getattr(pipeline, "stages", ()):
        if getattr(stage, "type", None) != "performance.pdi":
            continue
        raw = getattr(stage, "recover_both_qu", None)
        if raw is not None:
            recover = _coerce_bool(raw, default=True)
    return recover


def _pdi_hwp_rotation_rate_hz(source: RunCollection | RunRecord | None) -> float:
    """Return HWP modulation frequency (1 / modulation_period_s) for PDI tables.

    Returns ``0.0`` when ``performance.pdi`` configures ``modulation_period_s = 0.0``
    or omits ``modulation_period_s`` (matching ``PdiPerformance.Params``'s default
    of ``0.0`` for unmodulated PDI). Falls back to ``_PDI_HWP_ROTATION_RATE_HZ``
    only when no ``performance.pdi`` stage is present.
    """

    if source is None:
        return float(_PDI_HWP_ROTATION_RATE_HZ)
    if hasattr(source, "result"):
        pdi_comp = _find_component(source, "performance.pdi")
        if isinstance(pdi_comp, Mapping):
            budget = pdi_comp.get("imperfection_budget")
            raw_period = (
                budget.get("modulation_period_s")
                if isinstance(budget, Mapping) and "modulation_period_s" in budget
                else pdi_comp.get("modulation_period_s")
            )
            if raw_period is not None:
                period = float(raw_period)
                if np.isfinite(period) and period >= 0.0:
                    return 1.0 / period if period > 0.0 else 0.0
        cfg = getattr(source, "config", None)
    else:
        first_rec = _first_record(source)
        if first_rec is not None:
            return _pdi_hwp_rotation_rate_hz(first_rec)
        cfg = getattr(source, "config", None)
    rate_hz = float(_PDI_HWP_ROTATION_RATE_HZ)
    pipeline = None if cfg is None else getattr(cfg, "pipeline", None)
    for stage in getattr(pipeline, "stages", ()):
        if getattr(stage, "type", None) != "performance.pdi":
            continue
        raw = getattr(stage, "modulation_period_s", None)
        if raw is None:
            # Match PdiPerformance.Params default (modulation_period_s = 0.0).
            rate_hz = 0.0
        elif np.isfinite(float(raw)) and float(raw) >= 0.0:
            rate_hz = 1.0 / float(raw) if float(raw) > 0.0 else 0.0
    return rate_hz


_DEFAULT_PDI_IMPERFECTION_BUDGET: dict[str, float] = {
    "pbs_axis_offset_rad": 1.0e-3,
    "hwp_retardance_error_rad": 0.02,
    "hwp_rotation_jitter_rad": 1.0e-4,
    "pbs_extinction_db": 30.0,
    "cmrr_db": 30.0,
}

# Defaults of performance.pdi.PdiPerformance.Params when a stage is configured
# in pipeline.stages with any optical imperfection fields omitted.
_STAGE_PDI_IMPERFECTION_DEFAULTS: dict[str, float] = {
    "pbs_axis_offset_rad": 0.0,
    "hwp_retardance_error_rad": 0.0,
    "hwp_rotation_jitter_rad": 0.0,
    "pbs_extinction_db": 30.0,
    "cmrr_db": 30.0,
}


def _row_pdi_hwp_rotation_rate_hz(row: Mapping[str, Any]) -> float | None:
    """Return a saved non-negative finite HWP modulation rate from a row, if any."""

    raw = row.get("pdi_hwp_rotation_rate_hz")
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value) or value < 0.0:
        return None
    return value


def _apply_pdi_budget_mapping(
    budget: dict[str, float],
    raw_map: Mapping[str, Any],
) -> None:
    for key in _DEFAULT_PDI_IMPERFECTION_BUDGET:
        val = raw_map.get(key)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if math.isnan(fval) or fval < 0.0:
            continue
        if key not in ("pbs_extinction_db", "cmrr_db") and not math.isfinite(fval):
            continue
        budget[key] = fval


def _row_saved_pdi_budget_overrides(row: Mapping[str, Any]) -> dict[str, float]:
    """Extract explicit PDI imperfection budget fields saved on a row."""

    overrides: dict[str, float] = {}
    raw_budget = row.get("pdi_imperfection_budget")
    if isinstance(raw_budget, Mapping):
        _apply_pdi_budget_mapping(overrides, raw_budget)
    scalar_map = {
        key: row.get(f"pdi_{key}")
        for key in _DEFAULT_PDI_IMPERFECTION_BUDGET
        if f"pdi_{key}" in row
    }
    if scalar_map:
        _apply_pdi_budget_mapping(overrides, scalar_map)
    return overrides


def _pdi_imperfection_budget_for_row(
    row: Mapping[str, Any],
    row_record: RunRecord | None,
) -> dict[str, float]:
    """Return PDI optical imperfection budget for a row, honoring saved overrides."""

    budget = _pdi_imperfection_budget(row_record)
    overrides = _row_saved_pdi_budget_overrides(row)
    if overrides:
        budget.update(overrides)
    return budget


def _pdi_imperfection_budget(
    source: RunCollection | RunRecord | None,
) -> dict[str, float]:
    """Return configured PDI optical imperfection parameters from performance.pdi."""

    budget = dict(_DEFAULT_PDI_IMPERFECTION_BUDGET)
    if source is None:
        return budget

    if hasattr(source, "result"):
        pdi_comp = _find_component(source, "performance.pdi")
        if isinstance(pdi_comp, Mapping):
            comp_budget = pdi_comp.get("imperfection_budget")
            if isinstance(comp_budget, Mapping):
                _apply_pdi_budget_mapping(budget, comp_budget)
                return budget
        cfg = getattr(source, "config", None)
    else:
        first_rec = _first_record(source)
        if first_rec is not None:
            return _pdi_imperfection_budget(first_rec)
        cfg = getattr(source, "config", None)
    pipeline = None if cfg is None else getattr(cfg, "pipeline", None)
    for stage in getattr(pipeline, "stages", ()):
        if getattr(stage, "type", None) != "performance.pdi":
            continue
        # Match PdiPerformance.Params defaults for any fields omitted from the
        # configured StageSpec rather than substituting the legacy paper defaults.
        budget = dict(_STAGE_PDI_IMPERFECTION_DEFAULTS)
        stage_vals = {
            key: getattr(stage, key, None)
            for key in _DEFAULT_PDI_IMPERFECTION_BUDGET
        }
        _apply_pdi_budget_mapping(budget, stage_vals)
    return budget


def _signal_to_noise_pdi_rates(
    planet_rate_hz: float,
    leakage_rate_hz: float,
    integration_time_s: float,
    pol_fraction: float,
    n_dark_ports: int,
    *,
    sky_rate_hz: float = 0.0,
    dark_rate_hz: float = 0.0,
    recover_both_qu: bool = True,
    modulation_period_s: float | None = None,
    imperfection_budget: Mapping[str, float] | None = None,
) -> float:
    from nullsim.physics.pdi import signal_to_noise_pdi

    period_s = (
        1.0 / _PDI_HWP_ROTATION_RATE_HZ
        if modulation_period_s is None
        else float(modulation_period_s)
    )
    budget = (
        _DEFAULT_PDI_IMPERFECTION_BUDGET
        if imperfection_budget is None
        else {**_DEFAULT_PDI_IMPERFECTION_BUDGET, **imperfection_budget}
    )
    return float(
        signal_to_noise_pdi(
            planet_rate_total_hz=planet_rate_hz,
            stellar_leakage_rate_total_hz=leakage_rate_hz,
            integration_time_s=integration_time_s,
            pol_fraction=pol_fraction,
            n_dark_ports_per_arm=n_dark_ports,
            pbs_axis_offset_rad=float(budget["pbs_axis_offset_rad"]),
            hwp_retardance_error_rad=float(budget["hwp_retardance_error_rad"]),
            hwp_rotation_jitter_rad=float(budget["hwp_rotation_jitter_rad"]),
            pbs_extinction_db=float(budget["pbs_extinction_db"]),
            modulation_period_s=period_s,
            cmrr_db=float(budget["cmrr_db"]),
            recover_both_qu=bool(recover_both_qu),
            dark_rate_hz_per_port_per_arm=dark_rate_hz,
            sky_rate_hz_per_dark_port_per_arm=sky_rate_hz,
        )
    )


def _pdi_snr(
    row: Mapping[str, Any],
    integration_time_s: float,
    *,
    modulation_period_s: float,
    n_dark_ports: int,
    rate_scale: float,
    ideal: bool = False,
    recover_both_qu: bool = True,
    imperfection_budget: Mapping[str, float] | None = None,
) -> float:
    from nullsim.physics.pdi import signal_to_noise_pdi

    budget = (
        _DEFAULT_PDI_IMPERFECTION_BUDGET
        if imperfection_budget is None
        else {**_DEFAULT_PDI_IMPERFECTION_BUDGET, **imperfection_budget}
    )
    return float(
        signal_to_noise_pdi(
            planet_rate_total_hz=float(row["planet_signal_rate_dark"]) * rate_scale,
            stellar_leakage_rate_total_hz=float(row["leakage_rate_dark"]) * rate_scale,
            dark_rate_hz_per_port_per_arm=float(row.get("dark_rate_per_dark_port") or 0.0),
            sky_rate_hz_per_dark_port_per_arm=float(
                row.get("sky_rate_per_dark_port") or 0.0
            ),
            integration_time_s=integration_time_s,
            pol_fraction=float(row["pol_fraction_orbit_avg"]),
            n_dark_ports_per_arm=n_dark_ports,
            pbs_axis_offset_rad=0.0 if ideal else float(budget["pbs_axis_offset_rad"]),
            hwp_retardance_error_rad=(
                0.0 if ideal else float(budget["hwp_retardance_error_rad"])
            ),
            hwp_rotation_jitter_rad=(
                0.0 if ideal else float(budget["hwp_rotation_jitter_rad"])
            ),
            pbs_extinction_db=(
                float("inf") if ideal else float(budget["pbs_extinction_db"])
            ),
            modulation_period_s=modulation_period_s,
            cmrr_db=float(budget["cmrr_db"]),
            recover_both_qu=bool(recover_both_qu),
        )
    )


def _named_or_top_rows(
    rows: list[dict[str, Any]],
    names: tuple[str, ...],
    *,
    n: int,
) -> list[dict[str, Any]]:
    selected = []
    for name in names:
        match = next((row for row in rows if str(row.get("name")) == name), None)
        if match is not None:
            selected.append(match)
    if len(selected) >= n:
        return selected[:n]
    for row in rows:
        if row not in selected:
            selected.append(row)
        if len(selected) >= n:
            break
    return selected


def _scale_snr_time(
    snr_reference: float, integration_time_s: float, collection: RunCollection
) -> float:
    reference = _FOUR_HOURS_S
    if reference <= 0 or integration_time_s <= 0 or snr_reference <= 0:
        return 0.0
    return float(snr_reference) * float(np.sqrt(integration_time_s / reference))


def _time_to_snr5_pdi_h(
    planet_rate_hz: float,
    leakage_rate_hz: float,
    pol_fraction: float,
    n_dark_ports: int,
    *,
    snr_at_tint: float,
    integration_time_s: float,
    sky_rate_hz: float = 0.0,
    dark_rate_hz: float = 0.0,
    recover_both_qu: bool = True,
    modulation_period_s: float | None = None,
    imperfection_budget: Mapping[str, float] | None = None,
    target_snr: float = 5.0,
) -> float:
    """Hours to reach ``target_snr`` in PDI, honoring the t^2 unmodulated ceiling."""

    period_s = (
        1.0 / _PDI_HWP_ROTATION_RATE_HZ
        if modulation_period_s is None
        else float(modulation_period_s)
    )
    if period_s > 0.0:
        if snr_at_tint <= 0.0:
            return float("inf")
        return float((float(target_snr) / snr_at_tint) ** 2 * integration_time_s / 3600.0)
    signal_rate = float(pol_fraction) * float(planet_rate_hz)
    if signal_rate <= 0.0:
        return float("inf")
    white_var_rate = (
        float(planet_rate_hz)
        + float(leakage_rate_hz)
        + 2.0 * int(n_dark_ports) * (float(dark_rate_hz) + float(sky_rate_hz))
    )
    if recover_both_qu:
        white_var_rate *= 2.0
    budget = (
        _DEFAULT_PDI_IMPERFECTION_BUDGET
        if imperfection_budget is None
        else {**_DEFAULT_PDI_IMPERFECTION_BUDGET, **imperfection_budget}
    )
    pbs_ext_db = float(budget["pbs_extinction_db"])
    pbs_leakage_power = (
        0.0 if math.isinf(pbs_ext_db) else 10.0 ** (-pbs_ext_db / 10.0)
    )
    eps_pdi = math.sqrt(
        (2.0 * float(budget["pbs_axis_offset_rad"])) ** 2
        + (0.5 * float(budget["hwp_retardance_error_rad"])) ** 2
        + (2.0 * float(budget["hwp_rotation_jitter_rad"])) ** 2
        + pbs_leakage_power
    )
    cmrr_db = float(budget["cmrr_db"])
    if cmrr_db > 0.0:
        eps_pdi *= 0.0 if math.isinf(cmrr_db) else 10.0 ** (-cmrr_db / 20.0)
    sys_quad_rate = eps_pdi * float(leakage_rate_hz)
    denom = signal_rate ** 2 - (float(target_snr) * sys_quad_rate) ** 2
    if denom <= 0.0:
        return float("inf")
    t_s = (float(target_snr) ** 2 * white_var_rate) / denom
    return float(t_s / 3600.0)


def _integration_time_s(collection: RunCollection) -> float:
    return float(
        getattr(collection.config.observation, "integration_time_s", 4.0 * 3600.0)
    )


def _n_dark_ports_per_arm(source: RunCollection | RunRecord | None) -> int:
    """Return dark-port count per PBS arm for a record or collection."""

    if source is None:
        return 18
    record = source if hasattr(source, "result") else _first_record(source)
    if record is None:
        return 18
    pdi_comp = _find_component(record, "performance.pdi")
    n_dark = _int_from_payload(pdi_comp, "n_dark_ports_per_arm")
    if n_dark is not None and n_dark > 0:
        return int(n_dark)
    sensitivity = _find_component(record, "sensitivity.detection_curve")
    n_dark = _int_from_payload(sensitivity, "n_dark_ports")
    if n_dark is not None and n_dark > 0:
        return int(n_dark)
    perf = _find_component(record, "performance.standard")
    n_dark = _int_from_payload(perf, "n_dark_ports")
    if n_dark is not None and n_dark > 0:
        from nullsim.stages._utils import detector_n_pol_arms

        n_arms = max(detector_n_pol_arms(record.result.state), 1)
        if n_arms > 1:
            return max(1, int(n_dark) // n_arms)
        return int(n_dark)
    for stage in getattr(getattr(record.config, "pipeline", None), "stages", ()):
        if getattr(stage, "type", "") == "performance.pdi":
            raw = getattr(stage, "n_dark_ports_per_arm", None)
            if raw is not None and int(raw) > 0:
                return int(raw)
        if getattr(stage, "type", "").startswith("chip_optimization."):
            raw = getattr(stage, "n_dark_ports", None)
            if raw is not None and int(raw) > 0:
                return int(raw)
    return 18


def _row_pdi_n_dark_ports(row: Mapping[str, Any]) -> int | None:
    raw = row.get("pdi_n_dark_ports_per_arm")
    if raw is None:
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


def _pdi_n_dark_ports_for_row(
    row: Mapping[str, Any],
    row_record: RunRecord | None,
) -> int:
    saved = _row_pdi_n_dark_ports(row)
    if saved is not None:
        return saved
    return _n_dark_ports_per_arm(row_record)


def _record_for_pdi_row(
    collection: RunCollection,
    row: Mapping[str, Any],
    mode: str = "det",
) -> RunRecord | None:
    """Return the record of the chip that priced a row's mode ("det" or "char").

    Matches the saved J and diameter of that mode's chip (the nearer
    contributing cell when the row is a J blend); older rows without them
    fall back to the host J, breaking ties by PDI metadata.
    """

    if not collection.records:
        return None
    jmag_key, disk_key = (
        ("cell_jmag", "cell_disk_mas") if mode == "det" else ("char_cell_jmag", "char_chip_disk_mas")
    )
    if mode == "char" and row.get("char_metadata_from_donor"):
        # The chip and spectro metadata came from the donor cell.
        jmag_key, disk_key = "char_floor_scaled_from_jmag", "char_cell_disk_mas"
    target_jmag = _float_value(row, jmag_key)
    if target_jmag is None:
        target_jmag = _float_value(row, "host_jmag")
    if target_jmag is None:
        candidates = list(collection.records)
    else:
        distances = [
            abs(
                (target_jmag if _record_jmag(rec) is None else _record_jmag(rec))
                - target_jmag
            )
            for rec in collection.records
        ]
        min_dist = min(distances)
        candidates = [
            rec
            for rec, dist in zip(collection.records, distances, strict=True)
            if abs(dist - min_dist) <= 1.0e-12
        ]
    saved_disk = _float_value(row, disk_key)
    if len(candidates) > 1 and saved_disk is not None:
        matched = [
            rec for rec in candidates
            if np.isclose(_record_scene_disk_mas(rec), saved_disk)
        ]
        if matched:
            candidates = matched
    if len(candidates) > 1:
        saved_rate = _row_pdi_hwp_rotation_rate_hz(row)
        if saved_rate is not None:
            matched = [
                rec
                for rec in candidates
                if math.isclose(
                    _pdi_hwp_rotation_rate_hz(rec),
                    saved_rate,
                    rel_tol=1.0e-9,
                    abs_tol=1.0e-12,
                )
            ]
            if matched:
                candidates = matched
    if len(candidates) > 1 and "pdi_recover_both_qu" in row:
        saved_qu = _coerce_bool(row["pdi_recover_both_qu"])
        matched = [
            rec for rec in candidates if _pdi_recover_both_qu(rec) is saved_qu
        ]
        if matched:
            candidates = matched
    if len(candidates) > 1:
        saved_budget = _row_saved_pdi_budget_overrides(row)
        if saved_budget:
            matched = []
            for rec in candidates:
                rec_budget = _pdi_imperfection_budget(rec)
                if all(
                    (math.isinf(val) and math.isinf(rec_budget[key]))
                    or math.isclose(
                        rec_budget[key], val, rel_tol=1.0e-9, abs_tol=1.0e-12
                    )
                    for key, val in saved_budget.items()
                ):
                    matched.append(rec)
            if matched:
                candidates = matched
    if len(candidates) > 1:
        saved_n_dark = _row_pdi_n_dark_ports(row)
        if saved_n_dark is not None:
            matched = [
                rec
                for rec in candidates
                if _n_dark_ports_per_arm(rec) == saved_n_dark
            ]
            if matched:
                candidates = matched
    return candidates[0]


# One tolerance for "on a cell" on both axes (J and stellar diameter).
_ON_GRID_RTOL = 1.0e-9


def _on_grid(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=_ON_GRID_RTOL, abs_tol=1.0e-12)


def _bracketing_cells(
    records: Sequence[RunRecord],
    target_jmag: float | None,
    target_disk_mas: float | None,
) -> list[tuple[float, list[RunRecord]]]:
    """The cells a host is priced on: J levels with weights, and chips per level.

    A host between two simulated magnitudes takes both levels, weighted
    linearly in J (``_combine_cell_rows`` applies the weights to log SNR); a
    host on a level or beyond the grid takes the nearest level alone. A host
    without a J takes the first record's level. Each level offers the chips of
    ``_diameter_candidates``. Collections in which some record has no J keep
    the single ``_nearest_record`` (a documented limit).
    """

    if not records:
        return []
    levels: dict[float | None, list[RunRecord]] = {}
    for record in records:
        levels.setdefault(_record_jmag(record), []).append(record)
    if None in levels:
        if target_jmag is None:
            return [(1.0, [records[0]])]
        return [(1.0, [_nearest_record(records, target_jmag, target_disk_mas)])]
    js = sorted(levels)
    if target_jmag is None:
        weighted = [(1.0, _record_jmag(records[0]))]
    elif on := [j for j in js if _on_grid(j, target_jmag)]:
        weighted = [(1.0, on[0])]
    elif (lo := [j for j in js if j < target_jmag]) and (hi := [j for j in js if j > target_jmag]):
        w = (target_jmag - lo[-1]) / (hi[0] - lo[-1])
        weighted = [(1.0 - w, lo[-1]), (w, hi[0])]
    else:
        weighted = [(1.0, min(js, key=lambda j: abs(j - target_jmag)))]
    return [(w, _diameter_candidates(levels[j], target_disk_mas)) for w, j in weighted]


def _diameter_candidates(
    level: list[RunRecord], target_disk_mas: float | None
) -> list[RunRecord]:
    """Chips of one J level that may price a host, the larger diameter first.

    A host between two of the level's diameters gets the chips tuned just
    above and just below it; a host on a diameter, below the smallest, or
    above the largest gets that one chip. Duplicate diameters (extra sweep
    axes) resolve to the first record (a documented limit).
    """

    if target_disk_mas is None or len(level) == 1:
        return [level[0]]
    ordered = sorted(level, key=_record_scene_disk_mas)
    on = [r for r in ordered if _on_grid(_record_scene_disk_mas(r), target_disk_mas)]
    if on:
        return [on[0]]
    above = [r for r in ordered if _record_scene_disk_mas(r) > target_disk_mas]
    below = [r for r in ordered if _record_scene_disk_mas(r) < target_disk_mas]
    return above[:1] + below[-1:]


# Columns built from a mode's contributing cells. Each is the weighted mean of
# the logs when both contributors are positive, the weighted mean itself when
# both are finite (zero or signed, as disk_null_floor), and NaN otherwise.
_DETECTION_BLENDED = (
    "snr_det_4h",
    "planet_signal_rate_dark",
    "leakage_rate_dark",
    "throughput_dark",
    "effective_null",
    "realized_null",
    "disk_null_floor",
    "null_instability",
    "ft_servo_bandwidth_hz",
    "photon_rate_at_chip",
    "sky_rate_per_dark_port",
    "dark_rate_per_dark_port",
    "assumed_star_disk_mas",
)
_CHARACTERIZATION_BLENDED = (
    "char_snr_4h",
    "char_planet_signal_rate",
    "char_leakage_rate",
    "char_spectro_throughput",
    "char_spectro_leak_fraction",
    "char_spectro_null_depth",
    "char_spectro_design_null_depth",
    "char_dark_null_depth",
    "char_disk_leak",
    "char_design_disk_leak",
    "char_sky_rate_per_spectro_port",
    "char_dark_rate_per_spectro_port",
)
# Detection columns carried from the nearer contributing cell; every other
# char_* column is carried the same way for characterization. char_max_R, a
# threshold on the per-bin SNR, is the nearer contributor's, not a blend.
_DETECTION_CARRIED = (
    "cell_disk_mas",
    "cell_jmag",
    "separation_valid",
    "pdi_recover_both_qu",
    "pdi_hwp_rotation_rate_hz",
    "pdi_imperfection_budget",
    "pdi_n_dark_ports_per_arm",
)


def _blend(values: list[float], weights: list[float]) -> float:
    v = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        return float("nan")
    if v.size == 1:
        return float(v[0])
    if np.all(v > 0.0):
        return float(np.exp(np.dot(weights, np.log(v))))
    return float(np.dot(weights, v))


def _combine_cell_rows(levels: list[tuple[float, list[dict[str, Any]]]]) -> dict[str, Any]:
    """One survey row from a planet priced on its bracketing cells.

    Each mode (detection, characterization) first picks one chip per J level:
    a valid price beats an invalid one, a chip whose disk correction to the
    host's diameter was applied beats one whose correction was not (missing
    or endpoint-only response arrays, or a clamp short of the host), and
    among equally eligible chips the higher 4 h SNR wins, ties to the larger
    diameter. With no characterization stage at any level, characterization
    follows detection's chips and contributing levels.
    The mode's contributors are the levels whose chosen chip is valid
    (separation in range, priced, positive SNR); every column of the mode is
    built from exactly those, with the same weights, renormalized. With no
    valid contributor the nearer level's chosen chip stands, the row stays
    invalid, and the choice names no chip.
    """

    def rank(mode: str, snr_key: str) -> Any:
        def key(row: dict[str, Any]) -> tuple[bool, bool, float]:
            snr = float(row.get(snr_key) or 0.0)
            return (
                bool(row[f"_{mode}_valid"]),
                bool(row[f"_{mode}_corrected"]),
                snr if np.isfinite(snr) else -np.inf,
            )
        return key

    det_chosen = [max(c, key=rank("det", "snr_det_4h")) for _, c in levels]
    char_chosen = [
        max(c, key=rank("char", "char_snr_4h")) if any(r["_has_char"] for r in c) else d
        for (_, c), d in zip(levels, det_chosen, strict=True)
    ]
    weights = [w for w, _ in levels]
    upper = len(levels) - 1

    def contributors(chosen: list[dict[str, Any]], mode: str) -> list[tuple[float, int]]:
        used = [(weights[k], k) for k, r in enumerate(chosen) if r[f"_{mode}_valid"]]
        if not used:
            used = [(1.0, int(np.argmax(weights)))]
        total = sum(w for w, _ in used)
        return [(w / total, k) for w, k in used]

    def nearer(used: list[tuple[float, int]]) -> int:
        return max(used, key=lambda wk: (wk[0], -wk[1]))[1]

    def choice(chosen: list[dict[str, Any]], used: list[tuple[float, int]],
               mode: str, disk_key: str) -> str:
        parts = []
        for k, ((_, cands), r) in enumerate(zip(levels, chosen, strict=True)):
            part = (
                f"J {r['cell_jmag']:g}: {r[disk_key]:g} mas chip of "
                + "/".join(f"{c[disk_key]:g}" for c in cands)
            )
            if mode == "char" and r["_char_donor"]:
                part += f" ({r['_char_donor']})"
            if not r[f"_{mode}_valid"]:
                part += " (invalid)"
            elif k not in {i for _, i in used}:
                part += " (unused)"
            parts.append(part)
        valid = any(chosen[k][f"_{mode}_valid"] for _, k in used)
        return "; ".join(parts) if valid else "none valid: " + "; ".join(parts)

    def source(chosen: list[dict[str, Any]], used: list[tuple[float, int]], key: str) -> str:
        texts = list(dict.fromkeys(chosen[k][key] for _, k in sorted(used, key=lambda u: u[1])))
        if len(texts) == 1:
            return texts[0]
        return " | ".join(f"J {chosen[k]['cell_jmag']:g}: {chosen[k][key]}" for _, k in used)

    det_used = contributors(det_chosen, "det")
    has_char = any(r["_has_char"] for _, c in levels for r in c)
    char_used = contributors(char_chosen, "char") if has_char else det_used
    det_near = det_chosen[nearer(det_used)]
    char_near = char_chosen[nearer(char_used)]

    row = dict(det_near)
    for key in _DETECTION_BLENDED:
        row[key] = _blend([det_chosen[k][key] for _, k in det_used], [w for w, _ in det_used])
    for key in _DETECTION_CARRIED:
        row[key] = det_near[key]
    row.update({k: v for k, v in char_near.items() if k.startswith("char_")})
    for key in _CHARACTERIZATION_BLENDED:
        row[key] = _blend([char_chosen[k][key] for _, k in char_used], [w for w, _ in char_used])
    # A donor curve used at either contributing level is recorded.
    donors = [char_chosen[k] for _, k in char_used]
    finite_donor = [d["char_floor_scaled_from_jmag"] for d in donors
                    if np.isfinite(d["char_floor_scaled_from_jmag"])]
    row["char_floor_scaled_from_jmag"] = finite_donor[0] if finite_donor else float("nan")
    for key in ("char_floor_from_host_scene", "char_metadata_from_donor"):
        row[key] = max(int(d[key]) for d in donors)
    row["char_cell_jmag"] = char_near["cell_jmag"]
    row["star_disk_source"] = source(det_chosen, det_used, "star_disk_source")
    row["char_star_disk_source"] = source(char_chosen, char_used, "char_star_disk_source")
    jmags = [r["cell_jmag"] for r in det_chosen]
    row["cell_jmag_lo"], row["cell_jmag_hi"] = jmags[0], jmags[-1]
    row["det_jmag_weight_hi"] = sum(w for w, k in det_used if k == upper and upper > 0)
    row["char_jmag_weight_hi"] = sum(w for w, k in char_used if k == upper and upper > 0)
    row["det_chip_choice"] = choice(det_chosen, det_used, "det", "cell_disk_mas")
    row["char_chip_choice"] = choice(char_chosen, char_used, "char", "char_chip_disk_mas")
    return {k: v for k, v in row.items() if not k.startswith("_")}


def _nearest_record(
    records: Sequence[RunRecord],
    target_jmag: float,
    target_disk_mas: float | None = None,
) -> RunRecord:
    """The record nearest ``target_jmag``; among those tied in J and differing
    in scene diameter, the smallest diameter at or above ``target_disk_mas``.

    The survey uses it for borrowed characterization curves and when some
    record has no J (``_bracketing_cells`` prices hosts otherwise). A target
    above the largest diameter takes the largest. With one scene
    diameter (or no target) this is the first record nearest in J, as before
    the diameter axis.
    """

    def jmag_distance(record: RunRecord) -> float:
        # ``is None`` rather than falsy: a legitimate jmag of 0.0 must not
        # collapse to distance 0 from every target (review 2026-06-10 nit).
        jmag = _record_jmag(record)
        return abs((target_jmag if jmag is None else jmag) - target_jmag)

    best = min(jmag_distance(r) for r in records)
    nearest = [r for r in records if abs(jmag_distance(r) - best) <= 1.0e-12]
    disks = {_record_scene_disk_mas(r) for r in nearest}
    if target_disk_mas is None or target_disk_mas < 0.0 or len(disks) < 2:
        return nearest[0]
    above = [
        r for r in nearest
        if _record_scene_disk_mas(r) >= target_disk_mas * (1.0 - 1.0e-9)
    ]
    if above:
        return min(above, key=_record_scene_disk_mas)
    return max(nearest, key=_record_scene_disk_mas)


def _scene_star_disk_config_mas(collection: RunCollection) -> float | None:
    """The configured scene star's diameter, the fallback for radius-free hosts."""

    # collection.config is the first cell's materialized config, whose scene
    # star carries that cell's sweep value; the raw config keeps the configured one.
    star = ((collection.config.raw_config or {}).get("scene") or {}).get("star") or {}
    try:
        return float(star.get("angular_diameter_mas", collection.config.scene.star.angular_diameter_mas))
    except (AttributeError, TypeError, ValueError):
        return None


def _record_jmag(record: RunRecord) -> float | None:
    for axis_name, axis_value in record.coord_tuple:
        if axis_name == "scene.star.jmag":
            try:
                value = float(axis_value)
            except (TypeError, ValueError):
                return None
            return value if np.isfinite(value) else None
    try:
        return float(record.config.scene.star.jmag)
    except (AttributeError, TypeError, ValueError):
        return None


def _sky_rate_per_dark_port_at(
    record: RunRecord | None, separation_mas: float
) -> float:
    """Separation-resolved dark-port sky rate matching detection SNR when present."""

    performance = _find_component(record, "performance.standard")
    if performance is not None:
        contrast_seps = _payload_vector(performance, "contrast_curve_mas")
        sky_curve = _payload_vector(performance, "contrast_curve_sky_rate_hz_per_port")
        if (
            contrast_seps is not None
            and sky_curve is not None
            and contrast_seps.shape == sky_curve.shape
        ):
            val = _interp_gapped(
                contrast_seps, sky_curve, np.isfinite(sky_curve), separation_mas
            )
            if np.isfinite(val):
                return float(val)
    return _sky_rate_per_dark_port(record)


def _target_dark_detected_fraction(
    record: RunRecord | None,
    performance: Mapping[str, Any] | None,
    *,
    jmag_flux_scale: float,
) -> float:
    """Re-apply dark-port detector saturation cap at the target host's flux."""

    donor_frac = _first_float(performance, "dark_detected_fraction", default=1.0)
    if (
        record is None
        or jmag_flux_scale <= 0.0
        or (performance is not None and np.isclose(jmag_flux_scale, 1.0))
    ):
        return donor_frac
    det_payload: Mapping[str, Any] | None = None
    det_type = ""
    for name, payload in reversed(tuple(record.result.state.results.components.items())):
        if name.startswith("detector.") and isinstance(payload, Mapping):
            det_payload = payload
            det_type = name
            break
    if det_payload is None:
        return donor_frac
    labels = det_payload.get("port_labels")
    uncapped = det_payload.get("uncapped_port_rates")
    if labels is None or uncapped is None:
        return donor_frac
    cap_per_port: float | None = None
    if det_type.startswith("detector.mkid"):
        cap_pix = det_payload.get("mkid_max_count_rate_hz")
        n_pix = det_payload.get("n_pixels_dark")
        if cap_pix is not None and n_pix is not None:
            cap_per_port = float(cap_pix) * float(n_pix)
    elif det_type.startswith("detector.snspd"):
        cap_raw = det_payload.get("snspd_max_count_rate_hz")
        if cap_raw is not None:
            cap_per_port = float(cap_raw)
    if cap_per_port is None or not np.isfinite(cap_per_port) or cap_per_port <= 0.0:
        return donor_frac
    unc_arr = np.asarray(uncapped, dtype=np.float64).reshape(-1)
    if unc_arr.size != len(labels):
        return donor_frac
    dark_mask = np.asarray([str(lbl).startswith("dark") for lbl in labels], dtype=bool)
    if not np.any(dark_mask):
        return donor_frac
    scaled_unc = np.maximum(unc_arr[dark_mask], 0.0) * float(jmag_flux_scale)
    tot_unc = float(np.sum(scaled_unc))
    if tot_unc <= 0.0:
        return 1.0
    tot_cap = float(np.sum(np.minimum(scaled_unc, cap_per_port)))
    return float(np.clip(tot_cap / tot_unc, 0.0, 1.0))


def _leakage_follows_null_curve(
    performance: Mapping[str, Any] | None,
    sensitivity: Mapping[str, Any] | None,
    effective_null: float,
) -> bool:
    """Whether the survey's leakage comes from the per-separation effective
    null bounded by performance's floors (and so can carry a host's disk)."""

    sep_null_vec = (
        None
        if sensitivity is None
        else _payload_vector(sensitivity, "effective_null_with_disk_by_separation")
    )
    return bool(
        performance is not None
        and sep_null_vec is not None
        and sep_null_vec.size > 0
        and np.any(np.isfinite(sep_null_vec))
        and np.isfinite(effective_null)
        and (
            "null_depth_residual_effective_fraction" in performance
            or "calibration_floor_effective_fraction" in performance
        )
    )


def _detected_leakage_rate_for_planet(
    *,
    performance: Mapping[str, Any] | None,
    sensitivity: Mapping[str, Any] | None,
    separation_mas: float,
    stellar_rate_hz: float,
    effective_null: float,
    jmag_flux_scale: float,
    target_dark_detected_fraction: float | None = None,
) -> float:
    """Detected dark-port stellar leakage rate consistent with performance.standard."""

    donor_dark_detected_fraction = _first_float(
        performance, "dark_detected_fraction", default=1.0
    )
    dark_detected_fraction = (
        donor_dark_detected_fraction
        if target_dark_detected_fraction is None
        else float(target_dark_detected_fraction)
    )
    if performance is None:
        return stellar_rate_hz * dark_detected_fraction * max(effective_null, 0.0)
    contrast_seps = _payload_vector(performance, "contrast_curve_mas")
    leak_curve = _payload_vector(performance, "contrast_curve_leakage_rate_hz")
    perf_leak_scalar = _first_float(
        performance, "leakage_rate_hz", default=float("nan")
    )
    sat_ratio = (
        dark_detected_fraction / donor_dark_detected_fraction
        if donor_dark_detected_fraction > 0.0
        else 1.0
    )
    res_floor_frac = _first_float(
        performance, "null_depth_residual_effective_fraction", default=float("nan")
    )
    cal_floor_frac = _first_float(
        performance, "calibration_floor_effective_fraction", default=float("nan")
    )
    eff_null_bounded = max(effective_null, 0.0)
    for floor_val in (res_floor_frac, cal_floor_frac):
        if np.isfinite(floor_val) and floor_val > eff_null_bounded:
            eff_null_bounded = float(floor_val)
    raw_sep_leak = stellar_rate_hz * dark_detected_fraction * eff_null_bounded
    sep_null_vec = (
        None
        if sensitivity is None
        else _payload_vector(sensitivity, "effective_null_with_disk_by_separation")
    )
    # When sensitivity supplies the raw per-separation null curve and
    # performance publishes its floor fractions, apply the floor AFTER
    # interpolating effective_null to the planet's separation so enabling
    # compute_contrast_curve does not overestimate leakage between anchors
    # where a floor crosses the null curve.
    if _leakage_follows_null_curve(performance, sensitivity, effective_null):
        return raw_sep_leak
    if (
        contrast_seps is not None
        and leak_curve is not None
        and contrast_seps.shape == leak_curve.shape
    ):
        cell_leak = _interp_gapped(
            contrast_seps, leak_curve, np.isfinite(leak_curve), separation_mas
        )
        if np.isfinite(cell_leak):
            return float(cell_leak) * jmag_flux_scale * sat_ratio
    has_varying_sep_null = (
        sep_null_vec is not None
        and sep_null_vec.size > 1
        and bool(np.any(np.isfinite(sep_null_vec)))
        and float(np.nanmax(sep_null_vec) - np.nanmin(sep_null_vec)) > 0.0
    )
    if (
        not has_varying_sep_null
        and np.isfinite(perf_leak_scalar)
        and perf_leak_scalar >= 0.0
    ):
        return float(perf_leak_scalar) * jmag_flux_scale * sat_ratio
    return raw_sep_leak


def _detection_snr_for_planet(
    *,
    record: RunRecord | None,
    sensitivity: Mapping[str, Any] | None,
    reflected_contrast: float,
    separation_mas: float,
    throughput_dark: float,
    effective_null: float,
    stellar_rate_hz: float,
    jmag_flux_scale: float,
    contrast_limit: float | None,
    planet_rate_detected_hz: float | None = None,
    leakage_rate_detected_hz: float | None = None,
    integration_time_s: float = _FOUR_HOURS_S,
) -> float:
    """Four-hour detection SNR for one catalog planet at its host magnitude.

    Uses ``performance.standard._compute_snr`` at ``_FOUR_HOURS_S`` (14,400 s)
    with host-scaled detected stellar signal and leakage rates while keeping
    sky and detector dark counts at their unscaled per-port values. Falls back
    to the contrast-limit scaling
    ``target_snr * (contrast / limit) * sqrt(jmag_flux_scale * 4h / t_curve_ref)``
    when full rate metadata are unavailable (e.g. minimal test fixtures).
    """

    # If a contrast curve IS present and explicitly marks this separation
    # invalid/out-of-range (NaN or <= 0), return 0.0. When the optional
    # contrast curve is simply absent (contrast_limit is None), still compute
    # direct SNR whenever full rate metadata are available.
    if contrast_limit is not None and (
        not np.isfinite(contrast_limit) or contrast_limit <= 0.0
    ):
        return 0.0

    performance = _find_component(record, "performance.standard")
    target_snr = _first_float(performance, "target_snr", default=5.0)
    if (
        performance is not None
        and performance.get("n_dark_ports") is not None
        and performance.get("eps_systematic_used") is not None
        and performance.get("servo_bw_hz") is not None
        and np.isfinite(throughput_dark)
        and np.isfinite(effective_null)
    ):
        from nullsim.stages.performance.standard import _compute_snr

        dark_detected_fraction = _target_dark_detected_fraction(
            record,
            performance,
            jmag_flux_scale=jmag_flux_scale,
        )
        planet_rate_detected = (
            float(planet_rate_detected_hz)
            if planet_rate_detected_hz is not None
            else (
                stellar_rate_hz
                * dark_detected_fraction
                * reflected_contrast
                * max(throughput_dark, 0.0)
            )
        )
        leakage_rate_detected = (
            float(leakage_rate_detected_hz)
            if leakage_rate_detected_hz is not None
            else _detected_leakage_rate_for_planet(
                performance=performance,
                sensitivity=sensitivity,
                separation_mas=separation_mas,
                stellar_rate_hz=stellar_rate_hz,
                effective_null=effective_null,
                jmag_flux_scale=jmag_flux_scale,
                target_dark_detected_fraction=dark_detected_fraction,
            )
        )
        contrast_seps = _payload_vector(performance, "contrast_curve_mas")
        leak_curve = _payload_vector(performance, "contrast_curve_leakage_rate_hz")
        eps_curve = _payload_vector(performance, "contrast_curve_eps_systematic")
        eps_default = _first_float(performance, "eps_systematic_used", default=0.0)
        # Whenever performance publishes null_fluctuation_rms, compute the
        # fractional systematic eps directly from the target's absolute
        # fluctuation rate and leakage rate so enabling compute_contrast_curve
        # does not distort eps between separation grid anchors by interpolating
        # fractional eps independently of leakage.
        fluct_rms = _first_float(
            performance, "null_fluctuation_rms", default=float("nan")
        )
        if (
            np.isfinite(fluct_rms)
            and fluct_rms >= 0.0
            and leakage_rate_detected > 0.0
        ):
            nsc_red = max(
                _first_float(performance, "nsc_systematic_reduction", default=1.0),
                1.0,
            )
            res_stab = _first_float(
                performance, "residual_speckle_stability_factor", default=0.0
            )
            fluct_rate_hz = (
                float(fluct_rms)
                * float(stellar_rate_hz)
                * float(dark_detected_fraction)
                / nsc_red
            )
            eps = math.hypot(fluct_rate_hz / leakage_rate_detected, res_stab)
        elif (
            contrast_seps is not None
            and eps_curve is not None
            and contrast_seps.shape == eps_curve.shape
        ):
            eps_val = _interp_gapped(
                contrast_seps, eps_curve, np.isfinite(eps_curve), separation_mas
            )
            eps = float(eps_val) if np.isfinite(eps_val) else eps_default
        else:
            eps = eps_default
        sky_curve = _payload_vector(performance, "contrast_curve_sky_rate_hz_per_port")
        sky_default = _first_float(performance, "sky_rate_hz_per_port", default=0.0)
        if (
            contrast_seps is not None
            and sky_curve is not None
            and contrast_seps.shape == sky_curve.shape
        ):
            sky_val = _interp_gapped(
                contrast_seps, sky_curve, np.isfinite(sky_curve), separation_mas
            )
            sky_per_port = float(sky_val) if np.isfinite(sky_val) else sky_default
        else:
            sky_per_port = sky_default
        dark_per_port = _first_float(performance, "dark_rate_hz_per_port", default=0.0)
        n_dark_ports = int(performance["n_dark_ports"])
        servo_bw = _first_float(performance, "servo_bw_hz", default=2000.0)
        raw_fast_bw = performance.get("systematic_fast_bandwidth_hz")
        fast_bw = (
            float(raw_fast_bw)
            if raw_fast_bw is not None and np.isfinite(float(raw_fast_bw))
            else None
        )
        raw_static_frac = _first_float(
            performance, "systematic_static_variance_fraction", default=0.0
        )
        if (
            raw_static_frac > 0.0
            and eps > 0.0
            and np.isfinite(fluct_rms)
            and fluct_rms >= 0.0
            and leakage_rate_detected > 0.0
        ):
            nsc_red_s = max(
                _first_float(performance, "nsc_systematic_reduction", default=1.0),
                1.0e-12,
            )
            eps_instab_s = (
                float(fluct_rms)
                * float(stellar_rate_hz)
                * float(dark_detected_fraction)
                / (nsc_red_s * leakage_rate_detected)
            )
            static_var_frac = min(max(raw_static_frac, 0.0), 1.0) * min(
                1.0, (eps_instab_s / eps) ** 2
            )
        else:
            static_var_frac = min(max(raw_static_frac, 0.0), 1.0)
        with_ft = bool(
            performance.get(
                "with_fringe_tracking",
                servo_bw > 0.0
                or (
                    0.0 <= static_var_frac < 1.0
                    and fast_bw is not None
                    and fast_bw > 0.0
                ),
            )
        )
        drift_fraction = _first_float(
            performance, "leakage_drift_fraction", default=0.0
        )
        drift_tau_s = _first_float(
            performance, "leakage_drift_correlation_time_s", default=600.0
        )
        if leak_curve is not None:
            drift_eps = drift_fraction
        else:
            sys_leak = _first_float(
                performance, "systematic_leakage_rate_hz", default=0.0
            )
            cell_leak_scalar = _first_float(
                performance, "leakage_rate_hz", default=0.0
            )
            drift_eps = (
                drift_fraction * sys_leak / cell_leak_scalar
                if cell_leak_scalar > 0.0
                else drift_fraction
            )
        return float(
            _compute_snr(
                planet_rate_hz=planet_rate_detected,
                leakage_rate_hz=leakage_rate_detected,
                dark_rate_hz_per_port=dark_per_port,
                sky_rate_hz_per_port=sky_per_port,
                n_dark_ports=n_dark_ports,
                integration_time_s=float(integration_time_s),
                eps=eps,
                with_fringe_tracking=with_ft,
                servo_bw_hz=servo_bw if servo_bw > 0.0 else 0.0,
                static_variance_fraction=static_var_frac,
                fast_servo_bw_hz=fast_bw,
                drift_eps=drift_eps,
                drift_correlation_time_s=drift_tau_s,
            )["snr"]
        )

    if (
        contrast_limit is None
        or not np.isfinite(contrast_limit)
        or contrast_limit <= 0.0
    ):
        return 0.0
    t_curve_ref = _first_float(
        performance, "contrast_curve_reference_time_s", default=float("nan")
    )
    if not np.isfinite(t_curve_ref) or t_curve_ref <= 0.0:
        t_curve_ref = _integration_time_s_for_record(record)
    time_scale = (
        math.sqrt(float(integration_time_s) / t_curve_ref)
        if t_curve_ref > 0.0
        else 1.0
    )
    return float(
        target_snr
        * reflected_contrast
        / contrast_limit
        * math.sqrt(max(jmag_flux_scale, 0.0))
        * time_scale
    )


def _contrast_limit_at(record: RunRecord | None, separation_mas: float) -> float | None:
    if record is None:
        return None
    curve = record.result.state.results.contrast_curve
    if curve is None or getattr(curve, "size", 0) == 0:
        return None
    sep = np.asarray(curve["separation_mas"], dtype=np.float64)
    contrast = np.asarray(curve["contrast"], dtype=np.float64)
    mask = np.isfinite(sep) & np.isfinite(contrast) & (sep > 0) & (contrast > 0)
    if not mask.any():
        return float("nan")
    return _interp_gapped(sep, contrast, mask, separation_mas)


def _interp_gapped(
    xs: np.ndarray,
    ys: np.ndarray,
    valid: np.ndarray,
    x: float,
) -> float:
    """Linear interpolation that treats invalid samples as gaps.

    Returns NaN outside the sampled range and between two samples when either
    is invalid, so a failed anchor or an infinite contrast is never bridged
    and a lone valid sample counts only at its own abscissa.
    """

    keep = np.isfinite(xs)
    order = np.argsort(xs[keep])
    xs, ys, valid = xs[keep][order], ys[keep][order], valid[keep][order]
    x = float(x)
    if xs.size == 0 or not xs[0] <= x <= xs[-1]:
        return float("nan")
    hit = xs == x
    if hit.any():
        index = np.flatnonzero(hit & valid)
        return float(ys[index[0]]) if index.size else float("nan")
    upper = int(np.searchsorted(xs, x))
    if not (valid[upper - 1] and valid[upper]):
        return float("nan")
    return float(np.interp(x, xs[upper - 1 : upper + 1], ys[upper - 1 : upper + 1]))


def _interp_payload(
    payload: Mapping[str, Any] | None,
    x_key: str,
    y_key: str,
    x: float,
    *,
    default: float,
) -> float:
    if payload is None or payload.get(x_key) is None or payload.get(y_key) is None:
        return float(default)
    xs = np.asarray(payload[x_key], dtype=np.float64)
    ys = np.asarray(payload[y_key], dtype=np.float64)
    if xs.ndim != 1 or ys.ndim != 1 or xs.size != ys.size or xs.size == 0:
        return float(default)
    return _interp_gapped(xs, ys, np.isfinite(ys), x)


def _bright_rate_hz(record: RunRecord | None) -> float:
    if record is None:
        return 1.0e8
    for payload in record.result.state.results.components.values():
        if not isinstance(payload, Mapping):
            continue
        if payload.get("port_rates") is None or payload.get("port_labels") is None:
            continue
        rates = np.asarray(payload["port_rates"], dtype=np.float64)
        labels = tuple(str(label) for label in payload["port_labels"])
        if rates.shape != (len(labels),):
            continue
        mask = np.array([label.startswith("bright") for label in labels], dtype=bool)
        if mask.any():
            return float(np.sum(rates[mask]))
    return 1.0e8


def _stellar_rate_hz(record: RunRecord | None) -> float:
    if record is None:
        return 1.0e8
    performance = _find_component(record, "performance.standard")
    rate = _first_float(performance, "stellar_rate_hz_total", default=float("nan"))
    if np.isfinite(rate) and rate > 0.0:
        return float(rate)
    for payload in reversed(tuple(record.result.state.results.components.values())):
        if not isinstance(payload, Mapping):
            continue
        raw_rates = payload.get("uncapped_port_rates")
        if raw_rates is None:
            raw_rates = payload.get("port_rates")
        if raw_rates is None or payload.get("port_labels") is None:
            continue
        rates = np.asarray(raw_rates, dtype=np.float64)
        labels = tuple(str(label) for label in payload["port_labels"])
        if rates.shape != (len(labels),):
            continue
        mask = np.array(
            [
                label.startswith(("bright", "dark", "spectro"))
                for label in labels
            ],
            dtype=bool,
        )
        if mask.any():
            return float(np.sum(rates[mask]))
    return _bright_rate_hz(record)


def _char_max_resolving_power(
    record: RunRecord | None,
    *,
    planet_rate_hz: float,
    leakage_rate_hz: float,
    dark_rate_hz_per_port: float,
    sky_rate_hz_per_port: float,
    n_spectro_ports: int,
    integration_time_s: float,
    eps_systematic: float,
    servo_bw_hz: float,
    char: Mapping[str, Any] | None,
    char_curve: Mapping[str, Any] | None = None,
) -> float:
    """Largest resolving power with per-bin SNR >= ``snr_min_per_bin``.

    Mirrors ``characterization.spectro``'s own max-R call, read back from its
    payload: the rates are pre-spectrograph, so the AWG optical throughput
    applies in AWG mode or under ``broadband_through_awg`` (``_awg_throughput``,
    which reads the curve when there is no spectro payload); sky is summed
    over the spectro ports; the detector pixels per port and the pixels per
    resolution element (1 for MKID) are the stage's. The band (``band_lambda_m``, ``band_bandwidth_m``) and the
    R interval (``snr_min_per_bin``, ``resolving_power_floor`` and
    ``_cap``) come from the curve payload when it has them, else from the
    spectro payload; the band falls back to the global grid last.
    """

    from nullsim.physics.spectroscopy import max_spectral_resolution

    if not (np.isfinite(planet_rate_hz) and planet_rate_hz > 0.0):
        return float("nan")

    def published(key: str, default: float) -> float:
        return _first_float(char_curve, key, default=_first_float(char, key, default=default))

    grid = None if record is None else getattr(record.config, "grid", None)
    band_lambda_m = published(
        "band_lambda_m",
        0.0 if grid is None else float(grid.wavelength_center_um) * 1.0e-6,
    )
    band_bandwidth_m = published(
        "band_bandwidth_m",
        0.0 if grid is None else float(grid.wavelength_bandwidth_um) * 1.0e-6,
    )
    if band_lambda_m <= 0.0 or band_bandwidth_m <= 0.0:
        return float("nan")
    n_ports = max(int(n_spectro_ports), 1)
    drift_fraction, drift_tau_s = _char_drift(char_curve, char)
    spectrograph = None if char is None else char.get("spectrograph")
    if spectrograph == "awg":
        awg = char.get("awg") or {}
        n_spectro_pixels = int(awg.get("n_detector_pixels_per_bin", n_ports)) // n_ports
        pixels_per_resolution_element = int(awg.get("pixels_per_resolution_element", 2))
    elif spectrograph == "mkid":
        n_spectro_pixels = int(char.get("mkid_n_spectro_pixels", 1))
        pixels_per_resolution_element = 1
    else:
        n_spectro_pixels, pixels_per_resolution_element = 1, 2
    return max_spectral_resolution(
        planet_rate_total_hz=float(planet_rate_hz),
        leakage_rate_total_hz=max(float(leakage_rate_hz), 0.0),
        spectro_throughput=_awg_throughput(char, char_curve),
        band_lambda_m=band_lambda_m,
        band_bandwidth_m=band_bandwidth_m,
        integration_time_s=float(integration_time_s),
        dark_rate_hz_per_pixel=max(float(dark_rate_hz_per_port), 0.0),
        n_spectro_pixels=max(n_spectro_pixels, 1),
        null_instability=max(float(eps_systematic), 0.0),
        servo_bandwidth_hz=max(float(servo_bw_hz), 0.0),
        snr_min=published("snr_min_per_bin", 3.0),
        resolving_power_cap=published("resolving_power_cap", 1.0e4),
        resolving_power_floor=published("resolving_power_floor", 1.0),
        pixels_per_resolution_element=pixels_per_resolution_element,
        sky_rate_hz_per_spectro_port=max(float(sky_rate_hz_per_port), 0.0) * n_ports,
        leakage_drift_fraction=drift_fraction,
        leakage_drift_correlation_time_s=drift_tau_s,
    )


def _char_drift(
    char_curve: Mapping[str, Any] | None,
    char: Mapping[str, Any] | None,
) -> tuple[float, float]:
    """The characterization slow-drift fraction and correlation time.

    Curve payload first, then spectro; no drift when neither publishes one.
    """

    fraction = _first_float(
        char_curve,
        "leakage_drift_fraction",
        default=_first_float(char, "leakage_drift_fraction", default=0.0),
    )
    tau_s = _first_float(
        char_curve,
        "leakage_drift_correlation_time_s",
        default=_first_float(char, "leakage_drift_correlation_time_s", default=float("inf")),
    )
    return fraction, tau_s


def _awg_throughput(
    char: Mapping[str, Any] | None,
    char_curve: Mapping[str, Any] | None = None,
) -> float:
    """Optical throughput charged to the per-bin SNR: the AWG's in AWG mode
    or under ``broadband_through_awg``, else 1. Without a
    ``characterization.spectro`` payload, the curve's broadband throughput.
    """

    if char is None:
        return _broadband_throughput(char_curve, None)
    if char.get("spectrograph") == "awg":
        return _first_float(char.get("awg"), "throughput", default=1.0)
    return _first_float(char, "broadband_optical_throughput", default=1.0)


def _broadband_throughput(
    char_curve: Mapping[str, Any] | None,
    char: Mapping[str, Any] | None,
) -> float:
    """Optical throughput the characterization stages charged to every
    optical term of their broadband SNR (``broadband_through_awg``): curve
    payload first, then spectro, 1 for payloads that predate it. The rates
    they publish are before it."""

    key = "broadband_optical_throughput"
    return _first_float(char_curve, key, default=_first_float(char, key, default=1.0))


def _characterization_rates_for_planet(
    *,
    record: RunRecord | None,
    char: Mapping[str, Any] | None,
    char_curve: Mapping[str, Any] | None = None,
    planet_contrast: float,
    planet_separation_mas: float | None = None,
    fallback_planet_rate_hz: float,
    fallback_leakage_rate_hz: float,
    stellar_rate_scale: float = 1.0,
    curve_expected: bool = False,
    host_record: RunRecord | None = None,
    char_meta_record: RunRecord | None = None,
    host_stellar_rate_scale: float | None = None,
) -> tuple[float, float, float, float]:
    """Return (planet_rate_hz, leakage_rate_hz, char_snr, char_max_R).

    The rates are before the spectrograph, as the stages publish them; the
    SNR charges ``_broadband_throughput`` to every optical term.
    """

    effective_host = record if host_record is None else host_record
    effective_char_meta = (
        effective_host if char_meta_record is None else char_meta_record
    )
    effective_host_scale = (
        float(stellar_rate_scale)
        if host_stellar_rate_scale is None
        else float(host_stellar_rate_scale)
    )
    curve_estimate = _characterization_curve_estimate_for_planet(
        record=record,
        char=char,
        char_curve=char_curve,
        planet_contrast=planet_contrast,
        planet_separation_mas=planet_separation_mas,
        stellar_rate_scale=stellar_rate_scale,
        host_record=effective_host,
        char_meta_record=effective_char_meta,
        host_stellar_rate_scale=effective_host_scale,
    )
    if curve_estimate is not None:
        return curve_estimate

    if char_curve is not None and _payload_vector(char_curve, "separations_mas") is not None:
        # A curve without usable anchors cannot price the planet, and the
        # scene retune is not valid at its separation.
        return float("nan"), float("nan"), float("nan"), float("nan")

    if curve_expected and char_curve is None:
        # A separation-resolved characterization curve is produced for other
        # cells in this run but was skipped for this one (skip_jmags). The
        # single-scene scalar retune is not valid at arbitrary planet
        # separations, so keep the detection-mode rates but report NaN for the
        # per-planet characterization SNR.
        return (
            float(fallback_planet_rate_hz),
            float(fallback_leakage_rate_hz),
            float("nan"),
            float("nan"),
        )

    if char is None:
        return (
            float(fallback_planet_rate_hz),
            float(fallback_leakage_rate_hz),
            0.0,
            float("nan"),
        )
    if not _characterization_component_converged(char):
        return float("nan"), float("nan"), float("nan"), float("nan")

    char_scale = (
        effective_host_scale
        if effective_char_meta is effective_host
        else float(stellar_rate_scale)
    )
    stellar_rate_hz = char_scale * _first_float(
        char,
        "detected_stellar_rate_hz",
        default=_stellar_rate_hz(effective_char_meta),
    )
    throughput = _first_float(char, "spectro_throughput", default=0.0)
    planet_to_star_ratio = _spectro_design_planet_to_star_ratio(char)
    leak_fraction = _first_float(
        char,
        "spectro_band_leak_fraction",
        "spectro_leak_fraction",
        default=float("nan"),
    )
    if not np.isfinite(leak_fraction):
        leak_fraction = (
            float(fallback_leakage_rate_hz) / stellar_rate_hz
            if stellar_rate_hz > 0.0
            else 0.0
        )
    planet_rate_hz = (
        stellar_rate_hz
        * float(planet_contrast)
        * max(throughput, 0.0)
        * max(planet_to_star_ratio, 0.0)
    )
    leakage_rate_hz = stellar_rate_hz * max(float(leak_fraction), 0.0)

    integration_time_s = _FOUR_HOURS_S
    char_meta_time_s = _integration_time_s_for_record(effective_char_meta)
    n_spectro_ports = _spectro_port_count(char)
    dark_rate_hz_per_port = _char_dark_rate_hz_per_port(
        char,
        integration_time_s=char_meta_time_s,
        n_spectro_ports=n_spectro_ports,
    )
    sky_rate_hz_per_port = _first_float(
        char,
        "sky_rate_hz_per_spectro_port",
        default=0.0,
    )
    null_instability = _first_float(char, "null_instability", default=0.0)
    eps_systematic = _first_float(char, "eps_systematic", default=null_instability)
    servo_bw_hz = _first_float(
        char, "servo_bw_hz", default=_frame_rate_hz(effective_host)
    )
    raw_fast_bw = char.get("systematic_fast_bandwidth_hz")
    fast_bw_hz = (
        float(raw_fast_bw)
        if raw_fast_bw is not None and np.isfinite(float(raw_fast_bw))
        else None
    )
    static_var_frac = min(
        max(_first_float(char, "systematic_static_variance_fraction", default=0.0), 0.0),
        1.0,
    )
    with_fringe_tracking = bool(
        char.get(
            "with_fringe_tracking",
            servo_bw_hz > 0.0
            or (0.0 <= static_var_frac < 1.0 and fast_bw_hz is not None and fast_bw_hz > 0.0),
        )
    )

    drift_fraction, drift_tau_s = _char_drift(None, char)
    from nullsim.physics.systematic_bandwidth import (
        equivalent_bandwidth_at_exposure_hz,
    )
    from nullsim.stages.performance.standard import _compute_snr

    optical = _broadband_throughput(None, char)
    snr = _compute_snr(
        planet_rate_hz=optical * planet_rate_hz,
        leakage_rate_hz=optical * leakage_rate_hz,
        dark_rate_hz_per_port=dark_rate_hz_per_port,
        sky_rate_hz_per_port=optical * sky_rate_hz_per_port,
        n_dark_ports=n_spectro_ports,
        integration_time_s=integration_time_s,
        eps=eps_systematic,
        with_fringe_tracking=with_fringe_tracking,
        servo_bw_hz=servo_bw_hz if servo_bw_hz > 0.0 else 0.0,
        static_variance_fraction=static_var_frac,
        fast_servo_bw_hz=fast_bw_hz,
        drift_eps=drift_fraction,
        drift_correlation_time_s=drift_tau_s,
    )["snr"]
    bw_for_r_hz = equivalent_bandwidth_at_exposure_hz(
        servo_bw_hz=servo_bw_hz,
        static_variance_fraction=static_var_frac,
        fast_bandwidth_hz=fast_bw_hz,
        integration_time_s=integration_time_s,
        with_fringe_tracking=with_fringe_tracking,
    )
    max_resolving_power = _char_max_resolving_power(
        effective_host,
        planet_rate_hz=planet_rate_hz,
        leakage_rate_hz=leakage_rate_hz,
        dark_rate_hz_per_port=dark_rate_hz_per_port,
        sky_rate_hz_per_port=sky_rate_hz_per_port,
        n_spectro_ports=n_spectro_ports,
        integration_time_s=integration_time_s,
        eps_systematic=eps_systematic,
        servo_bw_hz=bw_for_r_hz,
        char=char,
    )
    return (
        float(planet_rate_hz),
        float(leakage_rate_hz),
        float(snr),
        float(max_resolving_power),
    )


def _characterization_curve_estimate_for_planet(
    *,
    record: RunRecord | None,
    char: Mapping[str, Any] | None,
    char_curve: Mapping[str, Any] | None,
    planet_contrast: float,
    planet_separation_mas: float | None,
    stellar_rate_scale: float = 1.0,
    host_record: RunRecord | None = None,
    char_meta_record: RunRecord | None = None,
    host_stellar_rate_scale: float | None = None,
) -> tuple[float, float, float, float] | None:
    if char_curve is None or planet_separation_mas is None:
        return None
    estimate = _characterization_curve_throughput_and_leak(
        char_curve,
        float(planet_separation_mas),
    )
    if estimate is None:
        return None
    throughput, leak_fraction, is_feasible = estimate
    if not is_feasible:
        return float("nan"), float("nan"), float("nan"), float("nan")

    effective_host = record if host_record is None else host_record
    effective_char_meta = (
        effective_host if char_meta_record is None else char_meta_record
    )
    effective_host_scale = (
        float(stellar_rate_scale)
        if host_stellar_rate_scale is None
        else float(host_stellar_rate_scale)
    )
    # Match each stellar-rate source to its own cell's flux scale so a host
    # cell's rate is never multiplied by a donor cell's scale factor.
    curve_stellar = _first_float(
        char_curve, "detected_stellar_rate_hz", default=float("nan"),
    )
    char_stellar = _first_float(
        char, "detected_stellar_rate_hz", default=float("nan"),
    )
    if np.isfinite(curve_stellar) and curve_stellar > 0.0:
        stellar_rate_hz = float(stellar_rate_scale) * float(curve_stellar)
    elif np.isfinite(char_stellar) and char_stellar > 0.0:
        char_scale = (
            effective_host_scale
            if effective_char_meta is effective_host
            else float(stellar_rate_scale)
        )
        stellar_rate_hz = char_scale * float(char_stellar)
    else:
        stellar_rate_hz = effective_host_scale * _stellar_rate_hz(effective_host)

    planet_rate_hz = (
        stellar_rate_hz * float(planet_contrast) * max(float(throughput), 0.0)
    )
    leakage_rate_hz = stellar_rate_hz * max(float(leak_fraction), 0.0)

    integration_time_s = _FOUR_HOURS_S
    char_meta_time_s = _integration_time_s_for_record(effective_char_meta)
    n_spectro_ports = _spectro_port_count(char or char_curve)
    dark_rate_hz_per_port = (
        _char_dark_rate_hz_per_port(
            char,
            integration_time_s=char_meta_time_s,
            n_spectro_ports=n_spectro_ports,
        )
        if char is not None
        else 0.0
    )
    # Each anchor's retuned row routes its own sky and has its own leak CV:
    # use the values at the planet's separation, as for throughput and leak.
    sky_rate_hz_per_port = _curve_value_at_separation(
        char_curve,
        "sky_rate_hz_per_spectro_port",
        planet_separation_mas,
        default=_first_float(char, "sky_rate_hz_per_spectro_port", default=0.0),
    )
    null_instability = _first_float(
        char_curve,
        "null_instability",
        default=_first_float(char, "null_instability", default=0.0),
    )
    eps_systematic = _curve_value_at_separation(
        char_curve,
        "eps_systematic",
        planet_separation_mas,
        default=_first_float(char, "eps_systematic", default=null_instability),
    )
    servo_bw_hz = _curve_value_at_separation(
        char_curve,
        "servo_bw_hz",
        planet_separation_mas,
        default=_first_float(
            char_curve,
            "effective_systematic_bandwidth_hz",
            default=_first_float(
                char, "servo_bw_hz", default=_frame_rate_hz(effective_host),
            ),
        ),
    )
    fast_bw_default = _first_float(
        char_curve,
        "systematic_fast_bandwidth_hz",
        default=_first_float(char, "systematic_fast_bandwidth_hz", default=float("nan")),
    )
    fast_bw_val = _curve_value_at_separation(
        char_curve,
        "systematic_fast_bandwidth_hz",
        planet_separation_mas,
        default=fast_bw_default,
    )
    fast_bw_hz = float(fast_bw_val) if np.isfinite(fast_bw_val) else None
    static_var_frac = min(
        max(
            _curve_value_at_separation(
                char_curve,
                "systematic_static_variance_fraction",
                planet_separation_mas,
                default=_first_float(
                    char_curve,
                    "systematic_static_variance_fraction",
                    default=_first_float(
                        char, "systematic_static_variance_fraction", default=0.0
                    ),
                ),
            ),
            0.0,
        ),
        1.0,
    )
    with_ft_default = (
        servo_bw_hz > 0.0
        or (0.0 <= static_var_frac < 1.0 and fast_bw_hz is not None and fast_bw_hz > 0.0)
    )
    if "with_fringe_tracking" in char_curve:
        with_fringe_tracking = bool(char_curve["with_fringe_tracking"])
    elif char is not None and "with_fringe_tracking" in char:
        with_fringe_tracking = bool(char["with_fringe_tracking"])
    else:
        with_fringe_tracking = with_ft_default

    drift_fraction, drift_tau_s = _char_drift(char_curve, char)
    from nullsim.physics.systematic_bandwidth import (
        equivalent_bandwidth_at_exposure_hz,
    )
    from nullsim.stages.performance.standard import _compute_snr

    optical = _broadband_throughput(char_curve, char)
    snr = _compute_snr(
        planet_rate_hz=optical * planet_rate_hz,
        leakage_rate_hz=optical * leakage_rate_hz,
        dark_rate_hz_per_port=dark_rate_hz_per_port,
        sky_rate_hz_per_port=optical * sky_rate_hz_per_port,
        n_dark_ports=n_spectro_ports,
        integration_time_s=integration_time_s,
        eps=eps_systematic,
        with_fringe_tracking=with_fringe_tracking,
        servo_bw_hz=servo_bw_hz if servo_bw_hz > 0.0 else 0.0,
        static_variance_fraction=static_var_frac,
        fast_servo_bw_hz=fast_bw_hz,
        drift_eps=drift_fraction,
        drift_correlation_time_s=drift_tau_s,
    )["snr"]
    bw_for_r_hz = equivalent_bandwidth_at_exposure_hz(
        servo_bw_hz=servo_bw_hz,
        static_variance_fraction=static_var_frac,
        fast_bandwidth_hz=fast_bw_hz,
        integration_time_s=integration_time_s,
        with_fringe_tracking=with_fringe_tracking,
    )
    max_resolving_power = _char_max_resolving_power(
        effective_host,
        planet_rate_hz=planet_rate_hz,
        leakage_rate_hz=leakage_rate_hz,
        dark_rate_hz_per_port=dark_rate_hz_per_port,
        sky_rate_hz_per_port=sky_rate_hz_per_port,
        n_spectro_ports=n_spectro_ports,
        integration_time_s=integration_time_s,
        eps_systematic=eps_systematic,
        servo_bw_hz=bw_for_r_hz,
        char=char,
        char_curve=char_curve,
    )
    return (
        float(planet_rate_hz),
        float(leakage_rate_hz),
        float(snr),
        float(max_resolving_power),
    )


def _curve_value_at_separation(
    curve: Mapping[str, Any] | None,
    key: str,
    separation_mas: float,
    *,
    default: float,
) -> float:
    """A curve quantity at the planet's separation.

    Interpolates ``<key>_per_anchor`` with ``_interp_gapped``; falls back to
    the scalar ``key`` (an anchor median), then to ``default``.
    """

    scalar = _first_float(curve, key, default=default)
    if curve is None:
        return scalar
    per_anchor = _payload_vector(curve, f"{key}_per_anchor")
    seps = _payload_vector(curve, "separations_mas")
    if per_anchor is None or seps is None or seps.shape != per_anchor.shape:
        return scalar
    value = _interp_gapped(seps, per_anchor, np.isfinite(per_anchor), separation_mas)
    return value if np.isfinite(value) else scalar


def _char_curve_rescaled_to_cell(
    donor_curve: Mapping[str, Any],
    *,
    donor_spectro: Mapping[str, Any] | None,
    cell_spectro: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Carry a characterization curve from a donor J cell to the host's cell.

    The retuned chip's throughput and static leak transfer between cells. The
    realized floor, the leakage fluctuation, and the systematic bandwidth do
    not: they follow the fringe tracker's photon budget and the setpoint
    trim. Each cell's ``characterization.spectro`` retunes the chip at its
    own J, so:

    - floor: each anchor's floor is scaled by the ratio of the cells' spectro
      ``realized_spectro_floor``. Both zero gives ratio 1; a zero donor floor
      under a nonzero host floor puts the host's scene floor at every anchor
      and sets ``floor_from_host_scene``.
    - eps: a CV relative to each anchor's own leakage, so the fluctuation
      amplitude is what moves. The stage forms ``eps = hypot(ni / nsc, s)``
      with ``ni = leak_rms / leak``; each anchor's ``leak_rms`` (from
      ``null_instability_per_anchor`` times its leakage) is scaled by the
      ratio of the cells' spectro ``spectro_leak_rms_fraction``, the speckle
      CV ``s`` is kept (its amplitude follows the new leakage), and eps is
      recomposed over the new leakage. Without those keys, the host spectro's
      scalar eps and null instability replace the curve's.
    - bandwidth: the host cell's spectro ``servo_bw_hz`` (0 without fringe
      tracking) and ``with_fringe_tracking``.
    """

    curve = dict(donor_curve)
    if donor_spectro is None or cell_spectro is None:
        return curve
    for key in (
        "servo_bw_hz",
        "with_fringe_tracking",
        "systematic_fast_bandwidth_hz",
        "systematic_static_variance_fraction",
    ):
        if cell_spectro.get(key) is not None:
            curve[key] = cell_spectro[key]
        elif key in ("systematic_fast_bandwidth_hz", "systematic_static_variance_fraction"):
            curve.pop(key, None)
            curve.pop(f"{key}_per_anchor", None)
    bw_per_anchor = _payload_vector(curve, "servo_bw_hz_per_anchor")
    if bw_per_anchor is not None and cell_spectro.get("servo_bw_hz") is not None:
        cell_bw = float(cell_spectro["servo_bw_hz"])
        donor_bw = _first_float(donor_spectro, "servo_bw_hz", default=0.0)
        if cell_bw <= 0.0:
            if donor_bw > 0.0:
                curve["servo_bw_hz_per_anchor"] = np.zeros_like(bw_per_anchor)
        elif donor_bw > 0.0:
            curve["servo_bw_hz_per_anchor"] = bw_per_anchor * (cell_bw / donor_bw)
        else:
            curve.pop("servo_bw_hz_per_anchor", None)
    fast_bw_per_anchor = _payload_vector(curve, "systematic_fast_bandwidth_hz_per_anchor")
    if (
        fast_bw_per_anchor is not None
        and cell_spectro.get("systematic_fast_bandwidth_hz") is not None
    ):
        cell_fast_bw = float(cell_spectro["systematic_fast_bandwidth_hz"])
        donor_fast_bw = _first_float(
            donor_spectro,
            "systematic_fast_bandwidth_hz",
            default=_first_float(donor_spectro, "servo_bw_hz", default=0.0),
        )
        if not bool(cell_spectro.get("with_fringe_tracking", True)):
            curve["systematic_fast_bandwidth_hz_per_anchor"] = np.zeros_like(
                fast_bw_per_anchor
            )
        elif cell_fast_bw <= 0.0:
            if donor_fast_bw > 0.0:
                curve["systematic_fast_bandwidth_hz_per_anchor"] = np.zeros_like(
                    fast_bw_per_anchor
                )
        elif donor_fast_bw > 0.0:
            curve["systematic_fast_bandwidth_hz_per_anchor"] = fast_bw_per_anchor * (
                cell_fast_bw / donor_fast_bw
            )
        else:
            curve.pop("systematic_fast_bandwidth_hz_per_anchor", None)

    old_leak = _payload_vector(curve, "spectro_leak_fraction_per_anchor")
    new_leak = old_leak
    floor = _payload_vector(curve, "realized_spectro_floor_per_anchor")
    static = _payload_vector(curve, "spectro_static_leak_fraction_per_anchor")
    donor_floor = _first_float(donor_spectro, "realized_spectro_floor")
    cell_floor = _first_float(cell_spectro, "realized_spectro_floor")
    if floor is not None and static is not None and np.isfinite(donor_floor + cell_floor):
        if donor_floor > 0.0:
            new_floor = floor * (cell_floor / donor_floor)
        elif cell_floor == 0.0:
            new_floor = floor
        else:
            new_floor = np.full_like(floor, cell_floor)
            curve["floor_from_host_scene"] = True
        new_leak = static + new_floor
        curve["realized_spectro_floor_per_anchor"] = new_floor
        curve["spectro_leak_fraction_per_anchor"] = new_leak
        curve["realized_spectro_floor"] = float(np.nanmedian(new_floor))

    ni = _payload_vector(curve, "null_instability_per_anchor")
    eps = _payload_vector(curve, "eps_systematic_per_anchor")
    donor_rms = _first_float(donor_spectro, "spectro_leak_rms_fraction")
    cell_rms = _first_float(cell_spectro, "spectro_leak_rms_fraction")
    rms_ratio = (
        cell_rms / donor_rms
        if donor_rms > 0.0
        else (1.0 if cell_rms == 0.0 else float("nan"))
    )
    if (
        old_leak is not None
        and ni is not None
        and eps is not None
        and ni.shape == eps.shape == old_leak.shape
        and np.isfinite(rms_ratio)
    ):
        nsc = _first_float(curve, "nsc_systematic_reduction", default=1.0)
        speckle_cv = np.sqrt(np.maximum(eps**2 - (ni / nsc) ** 2, 0.0))
        leak_rms = ni * old_leak * rms_ratio
        with np.errstate(divide="ignore", invalid="ignore"):
            new_ni = np.where(new_leak > 0.0, leak_rms / new_leak, 0.0)
        new_eps = np.hypot(new_ni / nsc, speckle_cv)
        curve["null_instability_per_anchor"] = new_ni
        curve["eps_systematic_per_anchor"] = new_eps
        curve["eps_systematic"] = float(np.nanmedian(new_eps))
        if cell_spectro.get("systematic_static_variance_fraction") is not None:
            cell_static = min(
                max(float(cell_spectro["systematic_static_variance_fraction"]), 0.0),
                1.0,
            )
            donor_static_arr = _payload_vector(
                curve, "systematic_static_variance_fraction_per_anchor"
            )
            donor_static_val = _first_float(
                donor_spectro, "systematic_static_variance_fraction", default=float("nan")
            )
            if cell_static <= 0.0:
                if (
                    donor_static_arr is not None
                    and donor_static_arr.shape == new_eps.shape
                    and np.isfinite(donor_static_val)
                    and donor_static_val <= 0.0
                ):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        donor_instab_share = np.where(
                            eps > 0.0,
                            np.minimum(1.0, ((ni / nsc) / eps) ** 2),
                            0.0,
                        )
                        new_instab_share = np.where(
                            new_eps > 0.0,
                            np.minimum(1.0, ((new_ni / nsc) / new_eps) ** 2),
                            0.0,
                        )
                        donor_anchor_raw = np.where(
                            donor_instab_share > 0.0,
                            np.clip(donor_static_arr / donor_instab_share, 0.0, 1.0),
                            donor_static_arr,
                        )
                    curve["systematic_static_variance_fraction_per_anchor"] = np.clip(
                        donor_anchor_raw * new_instab_share, 0.0, 1.0
                    )
                else:
                    curve["systematic_static_variance_fraction_per_anchor"] = np.zeros_like(
                        new_eps
                    )
            else:
                def _raw_static_share(spec: Mapping[str, Any], total_s: float) -> float:
                    s_eps = _first_float(spec, "eps_systematic", default=0.0)
                    s_ni = _first_float(spec, "null_instability", default=0.0)
                    s_nsc = max(
                        _first_float(spec, "nsc_systematic_reduction", default=nsc),
                        1.0e-12,
                    )
                    if s_eps > 0.0 and s_ni > 0.0:
                        share = min(1.0, ((s_ni / s_nsc) / s_eps) ** 2)
                        return min(1.0, total_s / share) if share > 0.0 else total_s
                    return total_s

                cell_raw_static = _raw_static_share(cell_spectro, cell_static)
                with np.errstate(divide="ignore", invalid="ignore"):
                    anchor_instab_share = np.where(
                        new_eps > 0.0,
                        np.minimum(1.0, ((new_ni / nsc) / new_eps) ** 2),
                        0.0,
                    )
                if (
                    donor_static_arr is not None
                    and donor_static_arr.shape == new_eps.shape
                    and np.isfinite(donor_static_val)
                    and donor_static_val > 0.0
                ):
                    donor_raw_static = _raw_static_share(
                        donor_spectro, min(max(donor_static_val, 0.0), 1.0)
                    )
                    with np.errstate(divide="ignore", invalid="ignore"):
                        donor_instab_share = np.where(
                            eps > 0.0,
                            np.minimum(1.0, ((ni / nsc) / eps) ** 2),
                            0.0,
                        )
                        donor_anchor_raw = np.where(
                            donor_instab_share > 0.0,
                            np.clip(donor_static_arr / donor_instab_share, 0.0, 1.0),
                            np.clip(donor_static_arr, 0.0, 1.0),
                        )
                    scale_s = (
                        cell_raw_static / donor_raw_static
                        if donor_raw_static > 0.0
                        else 1.0
                    )
                    anchor_raw_static = np.clip(donor_anchor_raw * scale_s, 0.0, 1.0)
                else:
                    anchor_raw_static = np.full_like(new_eps, cell_raw_static)
                curve["systematic_static_variance_fraction_per_anchor"] = np.clip(
                    anchor_raw_static * anchor_instab_share,
                    0.0,
                    1.0,
                )
        return curve

    if cell_spectro.get("eps_systematic") is not None:
        curve["eps_systematic"] = cell_spectro["eps_systematic"]
        # Carry the instability component with it, so a later change of the
        # static leak can keep the absolute fluctuation fixed.
        if cell_spectro.get("null_instability") is not None:
            curve["null_instability"] = cell_spectro["null_instability"]
            # The reduction the scalar eps was split with.
            if cell_spectro.get("nsc_systematic_reduction") is not None:
                curve["nsc_systematic_reduction"] = cell_spectro["nsc_systematic_reduction"]
        else:
            curve.pop("null_instability", None)
    curve.pop("null_instability_per_anchor", None)
    curve.pop("eps_systematic_per_anchor", None)
    curve.pop("systematic_static_variance_fraction_per_anchor", None)
    return curve


def _characterization_curve_throughput_and_leak(
    payload: Mapping[str, Any],
    separation_mas: float,
) -> tuple[float, float, bool] | None:
    seps = _payload_vector(payload, "separations_mas")
    throughput = _payload_vector(payload, "spectro_throughput_per_anchor")
    leak = _payload_vector(payload, "spectro_leak_fraction_per_anchor")
    if seps is None or throughput is None or leak is None:
        return None
    if seps.shape != throughput.shape or seps.shape != leak.shape or seps.size == 0:
        return None

    mask = (
        np.isfinite(seps)
        & np.isfinite(throughput)
        & np.isfinite(leak)
        & (throughput >= 0.0)
        & (leak >= 0.0)
    )
    mask &= _characterization_curve_feasible_mask(payload, seps.shape)
    if not np.any(mask):
        return float("nan"), float("nan"), False

    throughput_at = _interp_gapped(seps, throughput, mask, separation_mas)
    leak_at = _interp_gapped(seps, leak, mask, separation_mas)
    if not (np.isfinite(throughput_at) and np.isfinite(leak_at)):
        return float("nan"), float("nan"), False
    return throughput_at, leak_at, True


def _characterization_curve_feasible_mask(
    payload: Mapping[str, Any],
    shape: tuple[int, ...],
) -> np.ndarray:
    mask = np.ones(shape, dtype=bool)
    success = payload.get("optimization_success_per_anchor")
    if success is not None:
        success_mask = np.asarray(success, dtype=bool)
        if success_mask.shape == shape:
            mask &= success_mask

    if bool(payload.get("enforce_null_constraint", False)):
        tolerance = _characterization_feasibility_tolerance_per_anchor(payload, shape)
        for key in (
            "optimization_constraint_margin_per_anchor",
            "full_band_constraint_margin_per_anchor",
        ):
            margins = _payload_vector(payload, key)
            if margins is not None and margins.shape == shape:
                mask &= margins >= -tolerance
    return mask


def _characterization_feasibility_tolerance_per_anchor(
    payload: Mapping[str, Any],
    shape: tuple[int, ...],
) -> np.ndarray:
    """Per-anchor feasibility tolerance gated on each anchor's realized floor."""

    null_floor = _first_float(payload, "null_floor", default=0.0)
    base_tol = 0.01 * null_floor if null_floor > 0.0 else 0.0
    per_anchor_floor = _payload_vector(payload, "realized_spectro_floor_per_anchor")
    if per_anchor_floor is not None and per_anchor_floor.shape == shape:
        tol = np.full(shape, base_tol, dtype=np.float64)
        if null_floor > 0.0:
            valid = np.isfinite(per_anchor_floor) & (per_anchor_floor > null_floor)
            tol = np.where(valid, np.maximum(tol, per_anchor_floor - null_floor), tol)
        return tol
    return np.full(
        shape, _characterization_feasibility_tolerance(payload), dtype=np.float64
    )


def _characterization_component_converged(payload: Mapping[str, Any]) -> bool:
    success = payload.get("optimization_success")
    if success is not None and not bool(success):
        return False
    if not bool(payload.get("enforce_null_constraint", False)):
        return True
    margin = _first_float(
        payload,
        "optimization_constraint_margin",
        default=float("nan"),
    )
    if not np.isfinite(margin):
        return True
    return bool(margin >= -_characterization_feasibility_tolerance(payload))


def _characterization_feasibility_tolerance(payload: Mapping[str, Any]) -> float:
    """Margin slack below which an anchor counts as infeasible.

    The optimizer's hard constraint holds the leak at ``null_floor`` on its
    own (coarse) disk quadrature; the published full-band margin re-integrates
    on a finer quadrature and can land a factor of ~1.5 above the floor while
    the deployed leakage still sits below the realized piston/scintillation
    floor, where extra static suppression buys nothing on sky. Gate
    feasibility on the realized floor when it is published: static leak
    between ``null_floor`` and the realized floor is deployable, not failed.
    """

    null_floor = _first_float(payload, "null_floor", default=0.0)
    tolerance = 0.01 * null_floor if null_floor > 0.0 else 0.0
    realized_floor = _first_float(
        payload,
        "realized_spectro_floor",
        default=float("nan"),
    )
    if np.isfinite(realized_floor) and realized_floor > null_floor > 0.0:
        tolerance = max(tolerance, realized_floor - null_floor)
    return tolerance


def _spectro_design_planet_to_star_ratio(payload: Mapping[str, Any]) -> float:
    values = _payload_vector(payload, "spectro_planet_to_star_ratio_per_wavelength")
    if values is None or values.size == 0:
        return 1.0
    index = _payload_design_wavelength_index(payload, values.size)
    value = float(values[index])
    return value if np.isfinite(value) else 1.0


def _payload_design_wavelength_index(
    payload: Mapping[str, Any],
    size: int,
) -> int:
    wavelengths = _payload_vector(payload, "wavelengths_m")
    band_lambda = _first_float(payload, "band_lambda_m", default=float("nan"))
    if wavelengths is None or wavelengths.size != size or not np.isfinite(band_lambda):
        return 0
    return int(np.argmin(np.abs(wavelengths - band_lambda)))


def _payload_vector(
    payload: Mapping[str, Any],
    key: str,
) -> np.ndarray | None:
    raw = payload.get(key)
    if raw is None:
        return None
    try:
        values = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if values.ndim != 1:
        return None
    return values


def _integration_time_s_for_record(record: RunRecord | None) -> float:
    if record is None:
        return 4.0 * 3600.0
    for payload in record.result.state.results.components.values():
        if isinstance(payload, Mapping) and payload.get("integration_time_s") is not None:
            return float(payload["integration_time_s"])
    return 4.0 * 3600.0


def _spectro_port_count(char: Mapping[str, Any]) -> int:
    if char.get("spectro_indices") is not None:
        return max(int(np.asarray(char["spectro_indices"]).size), 1)
    return 1


def _char_dark_rate_hz_per_port(
    char: Mapping[str, Any],
    *,
    integration_time_s: float,
    n_spectro_ports: int,
) -> float:
    if integration_time_s <= 0.0 or n_spectro_ports <= 0:
        return 0.0
    dark_counts = _first_float(char, "D", default=0.0)
    return max(float(dark_counts), 0.0) / (
        float(integration_time_s) * float(n_spectro_ports)
    )


def _sky_rate_per_dark_port(record: RunRecord | None) -> float:
    """Background per dark port: sky plus the thermal and exozodi additions.

    ``performance.standard`` publishes the rate its SNR charged (an explicit
    parameter, else the newest background stage's
    ``background_rate_hz_per_dark_port``, else its sky). Without it, read the
    background stages the same way, newest first.
    """

    if record is None:
        return 0.0
    rate = _first_float(
        _find_component(record, "performance.standard"),
        "sky_rate_hz_per_port",
        default=float("nan"),
    )
    if np.isfinite(rate):
        return float(rate)
    payloads = [
        payload
        for payload in reversed(record.result.state.results.components.values())
        if isinstance(payload, Mapping)
    ]
    for key in (
        "background_rate_hz_per_dark_port",
        "sky_rate_hz_per_dark_port",
        "sky_rate_per_dark_port_hz",
    ):
        for payload in payloads:
            if payload.get(key) is not None:
                return float(payload[key])
    return 0.0


def _frame_rate_hz(record: RunRecord | None) -> float:
    if record is None:
        return 0.0
    fringe = _find_component(record, "fringe_tracking.closed_loop")
    return _first_float(
        fringe, "servo_bandwidth_hz", "closed_loop_bandwidth_hz", default=0.0
    )


def _row_null_instability(
    sensitivity: Mapping[str, Any] | None, effective_null: float
) -> float:
    """CV of the leak fluctuation against the row's own effective null.

    ``rms / null`` when sensitivity publishes the absolute RMS. A zero RMS
    gives 0.0 for any null; a nonzero RMS over a zero (or non-finite) null
    has no CV and gives NaN. Without a published RMS the scene cell's CV is
    returned as metadata.
    """

    rms = _first_float(sensitivity, "null_fluctuation_rms", default=float("nan"))
    if not np.isfinite(rms):
        return _first_float(sensitivity, "null_instability", default=0.0)
    if rms == 0.0:
        return 0.0
    if np.isfinite(effective_null) and effective_null > 0.0:
        return float(rms / effective_null)
    return float("nan")


def _star_disk_source(
    host_disk: tuple[float, str] | None,
    statuses: list[tuple[str, str]],
    *,
    cell_disk_mas: float | None = None,
    grid_max_disk_mas: float | None = None,
) -> str:
    """Where one mode's stellar diameter came from and how its terms used it.

    ``statuses`` pairs a label with each disk correction's status in that
    mode. ``cell_disk_mas`` (given when the cells were retuned on a grid of
    stellar diameters) names the chip that priced the mode; a host is beyond
    the grid only when larger than ``grid_max_disk_mas``.
    """

    cell = [] if cell_disk_mas is None else [f"retuned cell {cell_disk_mas:g} mas"]
    if (
        cell and host_disk is not None and grid_max_disk_mas is not None
        and host_disk[0] > grid_max_disk_mas * (1.0 + _ON_GRID_RTOL)
    ):
        cell[0] += " (host beyond the retuned grid, corrected upward)"
    if host_disk is None:
        return "; ".join(["scene_star: host radius unknown", *cell])
    parts = [host_disk[1], *cell]
    for label, status in statuses:
        if not status.startswith("corrected"):
            parts.append(f"{label} at scene star ({status})")
        elif "; " in status:
            parts.append(f"{label} " + status.split("; ", 1)[1])
    return "; ".join(parts)


def _record_scene_disk_mas(record: RunRecord | None) -> float:
    """Diameter (mas) of the scene star a record actually executed with."""

    if record is None:
        return 0.0
    value = record.result.state.scene.star_angular_diameter_mas
    return 0.0 if value is None else float(value)


def _interp_disk_vs_diameter(
    diameters_mas: np.ndarray,
    values: np.ndarray,
    diameter_mas: float,
) -> tuple[np.ndarray, bool]:
    """Value of a stage's disk-vs-diameter array at one diameter.

    ``values`` has the diameter axis first; entry 0 is the point source
    (diameter 0.0). The excess over that entry is interpolated as a local
    power law, log excess against log diameter, between positive grid points;
    a pure power-law response is reproduced exactly and a diameter on the grid
    returns the stage's own number. Below the first positive point the local
    power law of the first interval is continued toward the point source,
    with its exponent floored at 2: a null's disk leak is at least quadratic
    in diameter, so the excess vanishes as ``d**p``, ``p >= 2``. Where the
    excess changes sign or vanishes inside an interval, the excess is
    interpolated linearly in log diameter instead. Beyond the last grid point
    the last value is returned and the flag is True.
    """

    d = float(diameter_mas)
    grid = np.asarray(diameters_mas, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    if d >= grid[-1]:
        return vals[-1], d > grid[-1]
    base = vals[0]
    excess = vals - base
    if d <= 0.0:
        return base, False
    exact = np.flatnonzero(grid == d)
    if exact.size:
        return vals[exact[0]], False
    if d < grid[1]:
        e1, e2 = excess[1], excess[2] if grid.size > 2 else excess[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = np.log(e2 / e1) / math.log(grid[2] / grid[1]) if grid.size > 2 else 2.0
        p = np.where(np.isfinite(slope) & (e1 * e2 > 0.0), np.maximum(slope, 2.0), 2.0)
        return base + e1 * (d / grid[1]) ** p, False
    upper = int(np.searchsorted(grid, d, side="right"))
    lo, hi = grid[upper - 1], grid[upper]
    e_lo, e_hi = excess[upper - 1], excess[upper]
    t = math.log(d / lo) / math.log(hi / lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        power = e_lo * np.abs(e_hi / e_lo) ** t
    linear = e_lo + t * (e_hi - e_lo)
    return base + np.where(e_lo * e_hi > 0.0, power, linear), False


def _disk_vs_diameter(
    payload: Mapping[str, Any] | None, diameters_key: str, values_key: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """A stage's published disk-vs-diameter arrays, or ``None`` if absent."""

    if payload is None or payload.get(diameters_key) is None or payload.get(values_key) is None:
        return None
    grid = np.asarray(payload[diameters_key], dtype=np.float64)
    values = np.asarray(payload[values_key], dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2 or grid[0] != 0.0 or np.any(np.diff(grid) <= 0.0):
        return None
    return grid, values


def _detection_null_at_host(
    record: RunRecord | None,
    sensitivity: Mapping[str, Any] | None,
    separation_mas: float,
    diameter_mas: float,
    scene_null: float,
) -> tuple[float, float, str, float | None]:
    """Effective null at a planet's separation for a host of ``diameter_mas``.

    Rebuilt in the sensitivity stage's order: the chip null plus the disk floor
    read from ``disk_null_floor_vs_diameter``, a signed increment over the
    on-axis leak (the setpoint trim leakage stays at its scene-star value),
    then ``effective_null_override`` (which replaces
    chip and disk, so the diameter drops out), then the residual-starlight
    profile with the stage's combine mode. Performance's floors are applied
    afterward by ``_detected_leakage_rate_for_planet``, as in the stage chain.
    Returns ``(null, disk_floor, status, evaluated_diameter_mas)``; status
    ``"corrected"`` (noting a clamp at the grid's largest diameter, which is
    then the evaluated diameter) or the reason the scene-star value
    ``scene_null`` was kept, with no evaluated diameter.
    """

    published_floor = _first_float(sensitivity, "disk_null_floor", default=0.0)
    arrays = _disk_vs_diameter(
        sensitivity, "disk_floor_diameters_mas", "disk_null_floor_vs_diameter"
    )
    before = _first_float(
        sensitivity, "effective_null_before_residual_starlight", default=float("nan")
    )
    if arrays is None or not np.isfinite(before):
        return scene_null, published_floor, "no stage disk arrays", None
    if arrays[0].size < 3:
        return scene_null, published_floor, _ENDPOINTS_ONLY, None
    host_floor, clamped = _interp_disk_vs_diameter(*arrays, diameter_mas)
    host_floor = float(host_floor)
    override = sensitivity.get("effective_null_override")
    if override is None and record is not None:
        spec = next(
            (
                s for s in record.config.pipeline.stages
                if s.type == "sensitivity.detection_curve"
            ),
            None,
        )
        override = getattr(spec, "effective_null_override", None)
    if override is None:
        # The disk term is a signed increment <T>_disk - T(0); only the
        # composed leakage is bounded.
        before = max(before - published_floor + host_floor, 0.0)
    if bool(sensitivity.get("residual_starlight_applied", False)):
        seps = _payload_vector(sensitivity, "separations_mas")
        profile = _payload_vector(sensitivity, "residual_starlight_contrast")
        mode = str(sensitivity.get("residual_starlight_combine_mode", "max"))
        if seps is None or profile is None or seps.shape != profile.shape:
            return scene_null, published_floor, "residual starlight profile missing", None
        curve = {
            "max": np.maximum(before, profile),
            "add": before + profile,
            "replace": profile,
        }[mode]
        null = _interp_gapped(seps, curve, np.isfinite(curve), separation_mas)
    else:
        null = before
    evaluated = float(arrays[0][-1]) if clamped else float(diameter_mas)
    status = "corrected" + (f"; clamped at {evaluated:g} mas" if clamped else "")
    return float(null), host_floor, status, evaluated


def _recompose_eps(
    *,
    null_instability: Any,
    eps: Any,
    static_fraction: Any,
    nsc: float,
    old_leak: Any,
    new_leak: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Move a characterization systematic budget to a new static leak.

    The stage forms ``eps = hypot(ni / nsc, s)`` with ``ni = leak_rms / leak``.
    A static disk term changes the leak but not ``leak_rms``, nor the speckle
    CV ``s``. The static variance share applies to the instability part, so
    it is reweighted by that part's new share of ``eps**2``.
    """

    ni = np.asarray(null_instability, dtype=np.float64)
    eps = np.asarray(eps, dtype=np.float64)
    old = np.asarray(old_leak, dtype=np.float64)
    new = np.asarray(new_leak, dtype=np.float64)
    speckle = np.sqrt(np.maximum(eps**2 - (ni / nsc) ** 2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        new_ni = np.where(new > 0.0, ni * old / new, 0.0)
        new_eps = np.hypot(new_ni / nsc, speckle)
        old_share = np.where(eps > 0.0, np.minimum(1.0, ((ni / nsc) / eps) ** 2), 0.0)
        new_share = np.where(
            new_eps > 0.0, np.minimum(1.0, ((new_ni / nsc) / new_eps) ** 2), 0.0
        )
    new_static = None
    if static_fraction is not None:
        frac = np.asarray(static_fraction, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = np.where(old_share > 0.0, frac / old_share, frac)
        new_static = np.clip(raw * new_share, 0.0, 1.0)
    return new_ni, new_eps, new_static


def _disk_photon_weights(payload: Mapping[str, Any], n_wl: int) -> np.ndarray | None:
    """Per-wavelength photon weights the stage used for its static leak rate."""

    for key in (
        "spectro_static_leak_wavelength_weights",
        "detected_stellar_rate_by_wavelength_hz",
    ):
        weights = _payload_vector(payload, key)
        if weights is not None and weights.size == n_wl and float(np.sum(weights)) > 0.0:
            return weights / float(np.sum(weights))
    return None


_ENDPOINTS_ONLY = "stage disk grid holds only the point source and the scene star"


def _optimizer_constrains_physical_disk(record: RunRecord | None, stage_type: str) -> bool:
    """Whether a characterization stage's null constraint was the physical disk.

    Read from the stage's validated parameters: physical disk weighting
    (explicit, or the default for ``disk_kernel_order <= 1``) with disk
    sampling on (``disk_n_rings`` and ``disk_n_azimuths`` positive). With
    sampling off the optimizer constrains the on-axis row, and with equalized
    weighting a different set of rows, so the published physical disk
    response does not move its margin. A pipeline without the stage spec
    takes the stage defaults, which constrain the physical disk.
    """

    from nullsim.pipeline.registry import stage_params_from_spec, validate_stage_params

    spec = None if record is None else next(
        (s for s in record.config.pipeline.stages if s.type == stage_type), None
    )
    if spec is None:
        return True
    params = validate_stage_params(
        registry.stages[stage_type], stage_params_from_spec(spec), spec
    )
    weighting = params.get("disk_weighting") or (
        "equalized" if int(params.get("disk_kernel_order", 0)) >= 2 else "physical"
    )
    return bool(
        weighting == "physical"
        and int(params.get("disk_n_rings", 0)) > 0
        and int(params.get("disk_n_azimuths", 0)) > 0
    )


def _host_null_verdict(
    *,
    payload: Mapping[str, Any],
    valid: Any,
    scene_success: Any,
    scene_margin: Any,
    full_band_margin: Any,
    leak_key: str,
    constraint_key: str,
    weights_key: str,
    tolerance_key: str,
    diameter_mas: float,
    scene_mas: float,
    constraint_is_physical_disk: bool,
) -> tuple[Any, Any, str]:
    """The stage's null verdict for a retune moved to the host diameter.

    With ``valid`` (the stage's candidate validity apart from the null test,
    scalar or per anchor) the verdict is the stage's rule: valid and, when
    the constraint is enforced, the host optimizer margin within the stage's
    tolerance. The optimizer margin moves with the stage's published response
    of its configured constraint (``constraint_key``: the physical disk, the
    on-axis rows when disk rows are off, or the equalized proxy). Older
    payloads without it use the physical optimizer-grid disk response when the
    configured constraint was the physical disk (falling back to the host
    full-band margin without that), and otherwise keep the scene margin, since
    the constrained quantity does not follow the physical disk.
    Without ``valid`` (older payloads) a scene failure cannot be split into
    its null and tracker parts and stays rejected; a scene success is judged
    on the host full-band margin. Returns ``(success, margin, note)``.
    """

    enforce = bool(payload.get("enforce_null_constraint", True))
    if valid is None:
        failed = not np.all(np.asarray(scene_success, dtype=bool)) if scene_success is not None else False
        note = "legacy feasibility on the host full-band margin"
        if failed:
            note += "; scene-failed retunes rejected (validity unrecoverable)"
        return scene_success, full_band_margin, note
    note = ""
    # The configured constraint's own response when published; else the
    # physical optimizer-grid disk response if that is what was constrained.
    margin = _host_optimizer_margin(
        payload, constraint_key, weights_key, scene_margin, diameter_mas, scene_mas
    )
    if margin is None and constraint_is_physical_disk:
        margin = _host_optimizer_margin(
            payload, leak_key, weights_key, scene_margin, diameter_mas, scene_mas
        )
    if margin is None and payload.get(constraint_key) is None:
        if not constraint_is_physical_disk:
            note = "optimizer margin not moved (constraint is not the physical disk)"
        elif full_band_margin is not None:
            note = "judged on the host full-band margin (no optimizer response)"
            margin = np.asarray(full_band_margin, dtype=np.float64)
    if margin is None:
        margin = None if scene_margin is None else np.asarray(scene_margin, dtype=np.float64)
    tol = _first_float(
        payload, tolerance_key,
        default=0.01 * _first_float(payload, "null_floor", default=0.0),
    )
    ok = np.asarray(valid, dtype=bool)
    if enforce and margin is not None:
        ok = ok & (margin >= -tol)
    return ok, margin, note


def _host_optimizer_margin(
    payload: Mapping[str, Any],
    leak_key: str,
    weights_key: str,
    scene_margin: Any,
    diameter_mas: float,
    scene_mas: float,
) -> np.ndarray | None:
    """The optimizer's null margin moved to the host diameter.

    The stage publishes the optimizer-grid disk leak against diameter
    (``leak_key``, diameter axis second to last) and its null weights; the
    margin is ``null_floor`` minus their weighted sum, so the host margin is
    the scene margin minus the weighted change. ``None`` if not published.
    """

    arrays = _disk_vs_diameter(payload, "disk_leak_diameters_mas", leak_key)
    weights = _payload_vector(payload, weights_key)
    if arrays is None or arrays[0].size < 3 or weights is None or scene_margin is None:
        return None
    grid, leak = arrays
    by_diameter = np.moveaxis(leak, -2, 0)
    if by_diameter.shape[-1] != weights.size:
        return None
    host, _ = _interp_disk_vs_diameter(grid, by_diameter, diameter_mas)
    scene, _ = _interp_disk_vs_diameter(grid, by_diameter, scene_mas)
    return np.asarray(scene_margin, dtype=np.float64) - (host - scene) @ weights


def _same_disk_mas(host_mas: float, scene_mas: float) -> bool:
    """Whether a host is on its cell's scene diameter: the one comparison
    the survey uses to move a characterization payload, and to gate it."""

    return bool(np.isclose(host_mas, scene_mas))


def _tracker_bound_gate(
    payload: Mapping[str, Any] | None,
    status: str,
    diameter_mas: float,
    scene_mas: float,
    *,
    per_anchor: bool,
) -> tuple[Mapping[str, Any] | None, str]:
    """A hard tracker CRLB bound on the star's disk was judged for the scene
    star only (``tracker_validity_depends_on_diameter``). For a host of any
    other diameter the stage cannot say whether the chip tracks it, so the
    verdict is unavailable and the host counts as infeasible, whatever the
    disk-leak adapter could or could not move."""

    if (
        payload is None
        or not payload.get("tracker_validity_depends_on_diameter")
        or _same_disk_mas(diameter_mas, scene_mas)
    ):
        return payload, status
    out = dict(payload)
    if per_anchor:
        shape = np.shape(
            payload.get("optimization_success_per_anchor", payload.get("snr_per_anchor", ()))
        )
        out["optimization_success_per_anchor"] = np.zeros(shape, dtype=bool)
    else:
        out["optimization_success"] = False
    return out, f"{status}; tracker bound verdict unavailable off the scene diameter"


def _char_spectro_at_host(
    char: Mapping[str, Any] | None,
    diameter_mas: float,
    scene_mas: float,
    *,
    constraint_is_physical_disk: bool = True,
) -> tuple[Mapping[str, Any] | None, str]:
    """``_char_spectro_disk_at_host``, then the tracker bound gate."""

    out, status = _char_spectro_disk_at_host(
        char, diameter_mas, scene_mas, constraint_is_physical_disk=constraint_is_physical_disk
    )
    return _tracker_bound_gate(
        char if out is None else out, status, diameter_mas, scene_mas, per_anchor=False
    )


def _char_spectro_disk_at_host(
    char: Mapping[str, Any] | None,
    diameter_mas: float,
    scene_mas: float,
    *,
    constraint_is_physical_disk: bool = True,
) -> tuple[Mapping[str, Any] | None, str]:
    """characterization.spectro payload with its disk terms at the host diameter.

    Reads ``spectro_disk_leak_per_wl_vs_diameter`` (the retuned chip, tuned for
    the scene star, evaluated at other diameters; the retune is not repeated
    per host) and reduces it the stage's three ways: the arithmetic mean over
    the full grid for ``spectro_band_disk_leak``, the optimizer-grid mean for
    ``spectro_disk_leak`` and the design static leak, and the photon-weighted
    mean for the static leak behind the rates. Each static leak moves by its
    own change, is bounded at zero, and gets the realized floor added back;
    the systematic budget is recomposed over the new leak. The full-band
    margin moves with the rate static leak; when the stage publishes
    ``spectro_candidate_valid``, the host's feasibility is that flag plus
    the host margin (``_characterization_component_converged``).
    """

    arrays = _disk_vs_diameter(
        char, "disk_leak_diameters_mas", "spectro_disk_leak_per_wl_vs_diameter"
    )
    if char is None:
        return char, "no characterization"
    if arrays is None:
        return char, "no stage disk arrays"
    if arrays[0].size < 3:
        return char, _ENDPOINTS_ONLY
    grid, per_wl = arrays
    n_wl = per_wl.shape[1]
    weights = _disk_photon_weights(char, n_wl)
    opt_idx = char.get("spectro_disk_leak_wavelength_indices")
    if weights is None or opt_idx is None:
        return char, "stage disk weights missing"
    opt_idx = np.asarray(opt_idx, dtype=np.intp)
    if not np.isfinite(_first_float(
        char, "spectro_band_static_leak_fraction", "spectro_static_leak_fraction",
        default=float("nan"),
    )):
        # The rate leak cannot move with the disk, so nothing is corrected.
        return char, "no static leak fraction for the rate leak"
    host, clamped = _interp_disk_vs_diameter(grid, per_wl, diameter_mas)
    scene, _ = _interp_disk_vs_diameter(grid, per_wl, scene_mas)
    floor = _first_float(char, "realized_spectro_floor", default=0.0)
    out = dict(char)
    notes: list[str] = []
    out["spectro_band_disk_leak"] = float(np.mean(host))
    out["spectro_disk_leak"] = float(np.mean(host[opt_idx]))
    optimizer = _disk_vs_diameter(
        char, "disk_leak_diameters_mas", "spectro_optimizer_disk_leak_vs_diameter"
    )
    if optimizer is not None:
        # At the optimizer's own wavelengths, an off-grid design bin included.
        out["spectro_disk_leak"] = float(
            np.mean(_interp_disk_vs_diameter(*optimizer, diameter_mas)[0])
        )
    static_rates = _first_float(
        char, "spectro_band_static_leak_fraction", "spectro_static_leak_fraction",
        default=float("nan"),
    )
    old_leak = _first_float(
        char, "spectro_band_leak_fraction", "spectro_leak_fraction", default=float("nan")
    )
    if np.isfinite(static_rates):
        static_h = max(static_rates + float(weights @ (host - scene)), 0.0)
        new_leak = static_h + floor
        out["spectro_band_static_leak_fraction"] = static_h
        out["spectro_static_leak_fraction"] = static_h
        margin = _first_float(char, "full_band_constraint_margin", default=float("nan"))
        if np.isfinite(margin):
            out["full_band_constraint_margin"] = margin - (static_h - static_rates)
        success, opt_margin, note = _host_null_verdict(
            payload=char,
            valid=char.get("spectro_candidate_valid"),
            scene_success=char.get("optimization_success"),
            scene_margin=char.get("optimization_constraint_margin"),
            full_band_margin=out.get("full_band_constraint_margin"),
            leak_key="spectro_optimizer_disk_leak_vs_diameter",
            constraint_key="spectro_null_constraint_leak_vs_diameter",
            weights_key="spectro_optimizer_null_weights",
            tolerance_key="spectro_null_feasibility_tolerance",
            diameter_mas=diameter_mas,
            scene_mas=scene_mas,
            constraint_is_physical_disk=constraint_is_physical_disk,
        )
        if success is not None:
            out["optimization_success"] = bool(success)
        if opt_margin is not None:
            out["optimization_constraint_margin"] = float(opt_margin)
        if note:
            notes.append(note)
        out["spectro_band_leak_fraction"] = new_leak
        out["spectro_leak_fraction"] = new_leak
        design = _first_float(char, "spectro_design_static_leak_fraction", default=float("nan"))
        design_vs_d = _disk_vs_diameter(
            char, "disk_leak_diameters_mas", "spectro_design_static_leak_vs_diameter"
        )

        def design_static(d: float) -> float:
            # Interpolate each optimizer bin, then reduce as the stage does:
            # the bin mean for a resolved star, the design-bin on-axis null
            # (the surface's diameter-0 entry) for a point source.
            if d <= 0.0 and design_vs_d is not None:
                return float(design_vs_d[1][0])
            if optimizer is not None:
                return float(np.mean(_interp_disk_vs_diameter(*optimizer, d)[0]))
            return float(np.mean(_interp_disk_vs_diameter(grid, per_wl, d)[0][opt_idx]))

        if np.isfinite(design):
            design_h = max(design + design_static(diameter_mas) - design_static(scene_mas), 0.0)
            out["spectro_design_static_leak_fraction"] = design_h
            out["spectro_design_leak_fraction"] = design_h + floor
        if np.isfinite(old_leak) and char.get("null_instability") is not None:
            ni, eps, frac = _recompose_eps(
                null_instability=char["null_instability"],
                eps=_first_float(char, "eps_systematic", default=float(char["null_instability"])),
                static_fraction=char.get("systematic_static_variance_fraction"),
                nsc=max(_first_float(char, "nsc_systematic_reduction", default=1.0), 1.0e-12),
                old_leak=old_leak,
                new_leak=new_leak,
            )
            out["null_instability"] = float(ni)
            out["eps_systematic"] = float(eps)
            if frac is not None:
                out["systematic_static_variance_fraction"] = float(frac)
    if clamped:
        notes.insert(0, f"clamped at {grid[-1]:g} mas")
    return out, "; ".join(["corrected", *notes])


def _char_curve_at_host(
    curve: Mapping[str, Any] | None,
    diameter_mas: float,
    scene_mas: float,
    *,
    constraint_is_physical_disk: bool = True,
) -> tuple[Mapping[str, Any] | None, str]:
    """``_char_curve_disk_at_host``, then the tracker bound gate."""

    out, status = _char_curve_disk_at_host(
        curve, diameter_mas, scene_mas, constraint_is_physical_disk=constraint_is_physical_disk
    )
    return _tracker_bound_gate(
        curve if out is None else out, status, diameter_mas, scene_mas, per_anchor=True
    )


def _char_curve_disk_at_host(
    curve: Mapping[str, Any] | None,
    diameter_mas: float,
    scene_mas: float,
    *,
    constraint_is_physical_disk: bool = True,
) -> tuple[Mapping[str, Any] | None, str]:
    """characterization.detection_curve payload at the host diameter.

    Each anchor's own retuned chip (``anchor_disk_leak_per_wl_vs_diameter``,
    tuned for the scene star) moves that anchor's static leak by its
    photon-weighted change, bounded at zero; the anchor's realized floor is
    added back, so realized leakage and its absolute noise survive. The
    full-band constraint margin moves with the static leak, and each anchor's
    null verdict is the stage's own at the host (``_host_null_verdict``). The
    systematic budget is recomposed over the new leak.
    """

    arrays = _disk_vs_diameter(
        curve, "disk_leak_diameters_mas", "anchor_disk_leak_per_wl_vs_diameter"
    )
    if curve is None:
        return curve, "no characterization curve"
    if arrays is None:
        return curve, "no stage disk arrays"
    if arrays[0].size < 3:
        return curve, _ENDPOINTS_ONLY
    grid, per_anchor = arrays
    static = _payload_vector(curve, "spectro_static_leak_fraction_per_anchor")
    floor = _payload_vector(curve, "realized_spectro_floor_per_anchor")
    old_leak = _payload_vector(curve, "spectro_leak_fraction_per_anchor")
    if (
        per_anchor.ndim != 3
        or static is None
        or floor is None
        or old_leak is None
        or per_anchor.shape[0] != static.size
    ):
        return curve, "stage disk arrays malformed"
    weights = _disk_photon_weights(curve, per_anchor.shape[2])
    if weights is None:
        return curve, "stage disk weights missing"
    by_diameter = np.moveaxis(per_anchor, 1, 0)  # (n_diameters, n_anchors, n_wl)
    host, clamped = _interp_disk_vs_diameter(grid, by_diameter, diameter_mas)
    scene, _ = _interp_disk_vs_diameter(grid, by_diameter, scene_mas)
    static_h = np.maximum(static + (host - scene) @ weights, 0.0)
    new_leak = static_h + floor
    out = dict(curve)
    out["spectro_static_leak_fraction_per_anchor"] = static_h
    out["spectro_leak_fraction_per_anchor"] = new_leak
    margin = _payload_vector(curve, "full_band_constraint_margin_per_anchor")
    if margin is not None and margin.shape == static.shape:
        out["full_band_constraint_margin_per_anchor"] = margin - (static_h - static)
    valid = curve.get("spectro_candidate_valid_per_anchor")
    success, opt_margin, verdict_note = _host_null_verdict(
        payload=curve,
        valid=None if valid is None or np.shape(valid) != static.shape else valid,
        scene_success=curve.get("optimization_success_per_anchor"),
        scene_margin=curve.get("optimization_constraint_margin_per_anchor"),
        full_band_margin=out.get("full_band_constraint_margin_per_anchor"),
        leak_key="anchor_optimizer_disk_leak_vs_diameter",
        constraint_key="anchor_null_constraint_leak_vs_diameter",
        weights_key="optimizer_null_weights",
        tolerance_key="null_feasibility_tolerance",
        diameter_mas=diameter_mas,
        scene_mas=scene_mas,
        constraint_is_physical_disk=constraint_is_physical_disk,
    )
    if success is not None:
        out["optimization_success_per_anchor"] = np.asarray(success, dtype=bool)
    if opt_margin is None:
        out.pop("optimization_constraint_margin_per_anchor", None)
    else:
        out["optimization_constraint_margin_per_anchor"] = np.asarray(opt_margin)
    ni = _payload_vector(curve, "null_instability_per_anchor")
    eps = _payload_vector(curve, "eps_systematic_per_anchor")
    noise_note = ""
    if ni is None or eps is None:
        # A borrowed curve on the scalar-eps fallback: rebuild per-anchor
        # arrays from the scalars, or mark the noise unavailable if eps cannot
        # be split into its instability and speckle parts.
        eps_scalar = _first_float(curve, "eps_systematic", default=float("nan"))
        ni_scalar = _first_float(curve, "null_instability", default=float("nan"))
        if np.isfinite(eps_scalar) and np.isfinite(ni_scalar):
            ni = np.full(static.shape, ni_scalar)
            eps = np.full(static.shape, eps_scalar)
        elif np.isfinite(eps_scalar) and eps_scalar > 0.0:
            # NaN in the scalar too, so the rate reader's fallback cannot
            # return a finite SNR on a fluctuation it cannot hold fixed.
            out["eps_systematic_per_anchor"] = np.full(static.shape, np.nan)
            out["eps_systematic"] = float("nan")
            noise_note = "; noise estimate unavailable"
    if ni is not None and eps is not None and ni.shape == eps.shape == static.shape:
        frac = _payload_vector(curve, "systematic_static_variance_fraction_per_anchor")
        if frac is None and curve.get("systematic_static_variance_fraction") is not None:
            frac = np.full(static.shape, float(curve["systematic_static_variance_fraction"]))
        new_ni, new_eps, new_frac = _recompose_eps(
            null_instability=ni,
            eps=eps,
            static_fraction=frac if frac is not None and frac.shape == ni.shape else None,
            nsc=max(_first_float(curve, "nsc_systematic_reduction", default=1.0), 1.0e-12),
            old_leak=old_leak,
            new_leak=new_leak,
        )
        out["null_instability_per_anchor"] = new_ni
        out["eps_systematic_per_anchor"] = new_eps
        out["eps_systematic"] = float(np.nanmedian(new_eps))
        if new_frac is not None:
            out["systematic_static_variance_fraction_per_anchor"] = new_frac
    notes = [f"clamped at {grid[-1]:g} mas"] if clamped else []
    notes += [n for n in (verdict_note, noise_note.removeprefix("; ")) if n]
    return out, "; ".join(["corrected", *notes])


def _float_value(row: Any, key: str) -> float | None:
    if row is None:
        return None
    try:
        value = float(row.get(key))
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _first_float(
    payload: Mapping[str, Any] | None,
    *keys: str,
    default: float | None = None,
) -> float:
    if payload is not None:
        for key in keys:
            if payload.get(key) is None:
                continue
            try:
                value = float(payload[key])
            except (TypeError, ValueError):
                continue
            return value
    return float("nan") if default is None else float(default)


def _wavelength_grid_m(collection: RunCollection) -> np.ndarray:
    if collection.records:
        state_grid = collection.records[0].result.state.field.wavelength_grid_um
        if state_grid:
            return np.asarray(state_grid, dtype=np.float64) * 1.0e-6
    center = float(collection.config.grid.wavelength_center_um)
    width = float(collection.config.grid.wavelength_bandwidth_um)
    n = int(collection.config.grid.n_wavelength_bins)
    if n <= 1 or width <= 0.0:
        return np.asarray([center], dtype=np.float64) * 1.0e-6
    return np.linspace(center - width / 2.0, center + width / 2.0, n) * 1.0e-6


def _dirty_beam_fov_mas(positions_m: np.ndarray, wavelength_m: float) -> float:
    baselines = _pairwise_lengths(positions_m)
    if baselines.size == 0:
        return 100.0
    max_baseline = max(float(np.max(baselines)), 1.0)
    resolution_mas = wavelength_m / max_baseline * 206265.0e3
    return float(np.clip(12.0 * resolution_mas, 20.0, 300.0))


def _dirty_beam(
    positions_m: np.ndarray,
    wavelengths_m: tuple[float, ...],
    coords_mas: np.ndarray,
) -> np.ndarray:
    xy_rad = coords_mas / 206265.0e3
    l_grid, m_grid = np.meshgrid(xy_rad, xy_rad)
    n_apertures = int(positions_m.shape[0])
    if n_apertures < 2:
        return np.ones_like(l_grid)
    beam = np.zeros_like(l_grid, dtype=np.float64)
    # Power (dirty) beam |sum_k exp(i 2*pi/lambda (x_k l + y_k m))|^2,
    # computed directly from the aperture positions. The previous
    # pair-sum version used a DC term of 1 instead of N and then squared
    # the already-power-domain pattern, shrinking half-power contours
    # (true 0.5 -> plotted ~0.21), quartically suppressing sidelobes,
    # and creating spurious bright lobes where 1 + sum(2cos) < 0
    # (review 2026-06-10 Issue 10).
    for wavelength_m in wavelengths_m:
        phase = (
            2.0
            * np.pi
            / float(wavelength_m)
            * (
                positions_m[:, 0, np.newaxis, np.newaxis] * l_grid
                + positions_m[:, 1, np.newaxis, np.newaxis] * m_grid
            )
        )
        response = np.sum(np.exp(1j * phase), axis=0)
        beam += np.abs(response) ** 2 / float(n_apertures) ** 2
    beam /= max(len(wavelengths_m), 1)
    peak = float(np.max(beam))
    return beam / peak if peak > 0.0 else beam


def _planet_polarization_fraction(
    phase_angle_rad: Any, radius_rearth: float
) -> np.ndarray:
    alpha = np.asarray(phase_angle_rad, dtype=np.float64)
    shape = np.sin(alpha) ** 2 / (1.0 + np.cos(alpha) ** 2)
    return _blended_peak_polarization(radius_rearth) * shape


def _orbit_averaged_polarization_fraction(radius_rearth: float) -> float:
    return float(
        _blended_peak_polarization(radius_rearth) * _ORBIT_AVERAGED_POL_SHAPE_FACTOR
    )


def _blended_peak_polarization(radius_rearth: float) -> float:
    radius = float(radius_rearth)
    if radius <= _POL_MODEL_CROSSOVER_REARTH:
        return _EARTHLIKE_PEAK_POL_FRAC
    if radius >= _POL_MODEL_BLEND_HI_REARTH:
        return _CLOUDY_GIANT_PEAK_POL_FRAC
    t = (radius - _POL_MODEL_CROSSOVER_REARTH) / (
        _POL_MODEL_BLEND_HI_REARTH - _POL_MODEL_CROSSOVER_REARTH
    )
    return (1.0 - t) * _EARTHLIKE_PEAK_POL_FRAC + t * _CLOUDY_GIANT_PEAK_POL_FRAC


def _tex_escape(value: Any) -> str:
    text = str(value)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ):
        text = text.replace(old, new)
    return text


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _array_summary(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            return str(value)
        return value
    return str(value)


def _array_summary(value: np.ndarray) -> Any:
    arr = np.asarray(value)
    if arr.size <= 128:
        return _json_safe(arr.tolist())
    finite = np.isfinite(np.abs(arr)) if np.iscomplexobj(arr) else np.isfinite(arr)
    magnitude = np.abs(arr) if np.iscomplexobj(arr) else arr
    summary: dict[str, Any] = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
    }
    if finite.any():
        summary["min"] = float(np.nanmin(magnitude[finite]))
        summary["max"] = float(np.nanmax(magnitude[finite]))
    return summary


def _range_or_none(values: np.ndarray) -> list[float] | None:
    if values.size == 0:
        return None
    return [float(np.min(values)), float(np.max(values))]


def _component_name(record: RunRecord, prefix: str) -> str | None:
    for name, payload in reversed(record.result.state.results.components.items()):
        if name.startswith(prefix) and isinstance(payload, Mapping):
            return name
    return None


def _int_from_payload(payload: Mapping[str, Any] | None, key: str) -> int | None:
    if payload is None or payload.get(key) is None:
        return None
    try:
        return int(payload[key])
    except (TypeError, ValueError):
        return None


def _float_from_payload(payload: Mapping[str, Any] | None, key: str) -> float | None:
    if payload is None or payload.get(key) is None:
        return None
    try:
        value = float(payload[key])
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _nested_payload(
    payload: Mapping[str, Any] | None, key: str
) -> Mapping[str, Any] | None:
    if payload is None:
        return None
    value = payload.get(key)
    return value if isinstance(value, Mapping) else None


def _count_label(count: int | None, noun: str) -> str:
    if count is None:
        return noun + "s"
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _rank_label(rank: int | None, dof: int | None) -> str:
    if rank is None and dof is None:
        return "n/a"
    if rank is None:
        return f"?/{dof}"
    if dof is None:
        return str(rank)
    return f"{rank}/{dof}"


def _number_label(value: float | None) -> str:
    if value is None:
        return "n/a"
    if not np.isfinite(value):
        if value != value:
            return "nan"
        return "inf" if value > 0 else "-inf"
    return f"{value:.3g}"


def _percent_label(value: float | None) -> str:
    if value is None:
        return "n/a"
    if not np.isfinite(value):
        return _number_label(value)
    return f"{100.0 * value:.1f}%"


def _nm_label(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3g} nm"


def _aperture_label(index: int, collection: RunCollection) -> str:
    stage_labels = _telescope_labels_from_config(collection.config)
    if index < len(stage_labels):
        return stage_labels[index]
    return f"Aperture {index}"


def _telescope_labels_from_config(config: Any) -> tuple[str, ...]:
    labels: list[str] = []
    for stage in getattr(config.pipeline, "stages", ()):
        if getattr(stage, "type", None) != "telescope.fixed_aperture":
            continue
        raw = getattr(stage, "aperture_names", None) or getattr(stage, "names", None)
        if isinstance(raw, Iterable) and not isinstance(raw, (str, bytes)):
            labels.extend(str(item) for item in raw)
    return tuple(labels)


def _record_generated(manifest: dict[str, Any], filename: str, source: str) -> None:
    manifest["generated"].append({"file": filename, "source": source})


def _record_skip(manifest: dict[str, Any], filename: str, reason: str) -> None:
    manifest["skipped"].append({"file": filename, "reason": reason})
