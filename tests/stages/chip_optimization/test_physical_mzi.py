"""chip_chromaticity_model='physical_mzi' routing through every mesh builder.

The physics primitive is pinned in tests/physics/test_physical_mzi.py; these
tests check that the torch optimizer, the scipy/kernel numpy builders, and
the characterization builders all evaluate that same cell model.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nullsim.physics.characterization import build_unitary_stack_from_params
from nullsim.physics.clements import (
    PhysicalMZIChromaticity,
    balanced_mzi_transfer,
)
from nullsim.pipeline import Field, RunContext, SimulationState, Throughput
from nullsim.stages.chip.kernel_mzi_mesh import KernelMZIMesh
from nullsim.stages.chip_optimization import (
    ChipOptimizationParams,
    _build_unitary_stack_numpy,
    _coupler_kappa_numpy,
    _phase_scale_factors_numpy,
)

torch = pytest.importorskip("torch")

from nullsim.physics.characterization_torch import _native_u_stack_numpy  # noqa: E402
from nullsim.stages.chip_optimization.torch import (  # noqa: E402
    ChipOptimizationTorch,
    _chromatic_clements_unitary_ri_batched,
    _clements_unitary_ri_batched,
)

_GRID_UM = (1.18, 1.25, 1.32)
_WL_DESIGN_UM = 1.25


def _params(n_modes: int, **chromaticity: object) -> ChipOptimizationParams:
    return ChipOptimizationParams(
        n_modes=n_modes,
        n_bright_ports=1,
        n_dark_ports=n_modes - 1,
        wl_design_um=_WL_DESIGN_UM,
        **chromaticity,
    )


def _physical(n_modes: int, a: float = 0.3, b: float = -0.4) -> ChipOptimizationParams:
    return _params(
        n_modes,
        chip_chromaticity_model="physical_mzi",
        coupler_kappa_slope_rad_per_frac=a,
        coupler_kappa_quadratic_rad_per_frac2=b,
    )


def _torch_stack(params_np: np.ndarray, chip: ChipOptimizationParams, grid=_GRID_UM):
    scales = _phase_scale_factors_numpy(
        wavelength_grid_um=grid,
        wl_design_um=chip.wl_design_um,
        chromaticity_params=chip,
        rescale_per_wavelength=True,
    )
    kappas = _coupler_kappa_numpy(
        wavelength_grid_um=grid,
        wl_design_um=chip.wl_design_um,
        chromaticity_params=chip,
        apply_chromaticity=True,
    )
    p_t = torch.as_tensor(params_np, dtype=torch.float64)
    return _chromatic_clements_unitary_ri_batched(
        p_t,
        chip.n_modes,
        phase_scales_t=torch.from_numpy(scales),
        theta_offsets_t=torch.zeros(len(grid), dtype=torch.float64),
        kappa_t=None if kappas is None else torch.from_numpy(kappas),
        torch_mod=torch,
    )


def _random_params(n_modes: int, seed: int) -> np.ndarray:
    n_params = n_modes * (n_modes - 1) + n_modes
    return np.random.default_rng(seed).uniform(-7.0, 7.0, size=n_params)


def test_torch_physical_builder_reduces_to_legacy_at_design() -> None:
    n_modes = 5
    params_t = torch.from_numpy(
        np.stack([_random_params(n_modes, seed) for seed in range(3)])
    )
    legacy_r, legacy_i = _clements_unitary_ri_batched(params_t, n_modes, torch_mod=torch)
    phys_r, phys_i = _clements_unitary_ri_batched(
        params_t,
        n_modes,
        torch_mod=torch,
        delta_scale=torch.ones(3, dtype=torch.float64),
        kappa=torch.full((3,), np.pi / 4, dtype=torch.float64),
    )
    torch.testing.assert_close(phys_r, legacy_r, atol=1e-13, rtol=0.0)
    torch.testing.assert_close(phys_i, legacy_i, atol=1e-13, rtol=0.0)


def test_torch_physical_two_mode_cell_matches_physics_primitive() -> None:
    chip = _physical(2)
    theta, phi, alpha_0, alpha_1 = 2.9, 0.7, 0.4, -1.3
    u_r, u_i = _torch_stack(np.array([theta, phi, alpha_0, alpha_1]), chip)
    u = (u_r + 1j * u_i).numpy()
    wavelengths = np.asarray(_GRID_UM)
    chroma = PhysicalMZIChromaticity(0.3, -0.4)
    for k, (s, kappa) in enumerate(
        zip(
            chroma.phase_scale(wavelengths, _WL_DESIGN_UM),
            chroma.coupler_kappa(wavelengths, _WL_DESIGN_UM),
            strict=True,
        )
    ):
        # Native torch layout: core M(delta = 2 theta) on input diag(e^{i phi}, 1).
        expected = (
            np.diag(np.exp(1j * s * np.array([alpha_0, alpha_1])))
            @ balanced_mzi_transfer(2 * theta * s, kappa)
            @ np.diag([np.exp(1j * phi * s), 1.0])
        )
        np.testing.assert_allclose(u[k], expected, atol=1e-14)


def _dark_leak(params_t, chip: ChipOptimizationParams, builder=_chromatic_clements_unitary_ri_batched):
    field = torch.full((chip.n_modes,), chip.n_modes ** -0.5, dtype=torch.float64)
    scales = _phase_scale_factors_numpy(
        wavelength_grid_um=_GRID_UM,
        wl_design_um=chip.wl_design_um,
        chromaticity_params=chip,
        rescale_per_wavelength=True,
    )
    kappas = _coupler_kappa_numpy(
        wavelength_grid_um=_GRID_UM,
        wl_design_um=chip.wl_design_um,
        chromaticity_params=chip,
        apply_chromaticity=True,
    )
    u_r, u_i = builder(
        params_t,
        chip.n_modes,
        phase_scales_t=torch.from_numpy(scales),
        theta_offsets_t=torch.zeros(len(_GRID_UM), dtype=torch.float64),
        kappa_t=torch.from_numpy(kappas),
        torch_mod=torch,
    )
    out_r, out_i = u_r @ field, u_i @ field
    return (out_r[:, 1:] ** 2 + out_i[:, 1:] ** 2).sum()


def test_torch_physical_gradient_matches_finite_difference() -> None:
    chip = _physical(4)
    x = _random_params(4, seed=21)
    p_t = torch.tensor(x, requires_grad=True)
    _dark_leak(p_t, chip).backward()
    grad = p_t.grad.numpy()
    step = 1.0e-6
    fd = np.empty_like(x)
    for j in range(x.size):
        plus, minus = x.copy(), x.copy()
        plus[j] += step
        minus[j] -= step
        fd[j] = (
            float(_dark_leak(torch.from_numpy(plus), chip))
            - float(_dark_leak(torch.from_numpy(minus), chip))
        ) / (2.0 * step)
    np.testing.assert_allclose(grad, fd, atol=1.0e-8)


def test_torch_physical_builder_compiles() -> None:
    chip = _physical(3)
    x = torch.from_numpy(_random_params(3, seed=4))

    def loss(p):
        return _dark_leak(p, chip)

    compiled = torch.compile(loss, dynamic=False)
    eager_p = x.clone().requires_grad_(True)
    compiled_p = x.clone().requires_grad_(True)
    eager = loss(eager_p)
    eager.backward()
    result = compiled(compiled_p)
    result.backward()
    torch.testing.assert_close(result, eager, atol=1e-14, rtol=0.0)
    torch.testing.assert_close(compiled_p.grad, eager_p.grad, atol=1e-12, rtol=0.0)


def test_numpy_physical_stack_matches_legacy_at_design_and_differs_off_design() -> None:
    n_modes = 5
    x = _random_params(n_modes, seed=8)
    legacy = _build_unitary_stack_numpy(
        params_vec=x,
        n_modes=n_modes,
        wavelength_grid_um=_GRID_UM,
        wl_design_um=_WL_DESIGN_UM,
        dac_bits=None,
        chromaticity_params=_params(n_modes),
    )
    physical = _build_unitary_stack_numpy(
        params_vec=x,
        n_modes=n_modes,
        wavelength_grid_um=_GRID_UM,
        wl_design_um=_WL_DESIGN_UM,
        dac_bits=None,
        chromaticity_params=_physical(n_modes),
    )
    np.testing.assert_allclose(physical[:, :, 1], legacy[:, :, 1], atol=1e-13)
    assert np.max(np.abs(physical[:, :, 0] - legacy[:, :, 0])) > 1e-2
    for k in range(len(_GRID_UM)):
        np.testing.assert_allclose(
            physical[:, :, k] @ physical[:, :, k].conj().T, np.eye(n_modes), atol=1e-13
        )


def _field_state(n_modes: int) -> SimulationState:
    base = SimulationState.empty({"wavelength_grid_um": _GRID_UM})
    return replace(
        base,
        field=Field(
            amplitudes=np.ones((n_modes, len(_GRID_UM), 1), dtype=np.complex128)
            / np.sqrt(n_modes),
            wavelength_grid_um=_GRID_UM,
        ),
        throughput=Throughput(
            wavelength_grid_um=_GRID_UM,
            transmission_fraction=(1.0,) * len(_GRID_UM),
        ),
    )


def _context(tmp_path: Path, instance_id: str) -> RunContext:
    return RunContext(
        rng=np.random.default_rng(0),
        config_hash=f"physical-mzi-{instance_id}",
        sweep_coord_tuple=(),
        instance_id=instance_id,
        run_dir=tmp_path,
    )


def test_kernel_and_characterization_builders_agree_with_optimizer_builder(
    tmp_path: Path,
) -> None:
    n_modes = 4
    x = _random_params(n_modes, seed=13)
    optimizer_stack = _build_unitary_stack_numpy(
        params_vec=x,
        n_modes=n_modes,
        wavelength_grid_um=_GRID_UM,
        wl_design_um=_WL_DESIGN_UM,
        dac_bits=None,
        chromaticity_params=_physical(n_modes),
    )
    kernel = KernelMZIMesh(
        {
            "n_modes": n_modes,
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "wl_design_um": _WL_DESIGN_UM,
            "params": tuple(x),
            "insertion_loss_db": 0.0,
            "chip_chromaticity_model": "physical_mzi",
            "coupler_kappa_slope_rad_per_frac": 0.3,
            "coupler_kappa_quadratic_rad_per_frac2": -0.4,
        },
        _context(tmp_path, "kernel"),
    )
    out = kernel.apply(_field_state(n_modes))
    kernel_stack = next(
        payload["u_stack"]
        for name, payload in out.results.components.items()
        if name.startswith("chip.kernel_mzi_mesh")
    )
    np.testing.assert_allclose(kernel_stack, optimizer_stack, atol=1e-13)

    # The characterization builder wraps no phase while the optimizer and
    # kernel wrap every phase to [0, 2 pi) before scaling; each path is
    # consistent with its own optimizer, so compare on wrapped params.
    x_char = np.mod(x, 2.0 * np.pi)
    char_stack = build_unitary_stack_from_params(
        params=x_char,
        n_modes=n_modes,
        wavelengths_m=np.asarray(_GRID_UM) * 1e-6,
        wl_design_m=_WL_DESIGN_UM * 1e-6,
        chromaticity=PhysicalMZIChromaticity(0.3, -0.4),
    )
    np.testing.assert_allclose(char_stack, optimizer_stack, atol=1e-12)


def test_characterization_torch_stack_matches_optimizer_torch_builder() -> None:
    n_modes = 4
    x = _random_params(n_modes, seed=17)
    u_r, u_i = _torch_stack(x, _physical(n_modes))
    expected = (u_r + 1j * u_i).numpy().transpose(1, 2, 0)
    char_stack = _native_u_stack_numpy(
        x,
        n_modes,
        np.asarray(_GRID_UM) * 1e-6,
        wl_design_m=_WL_DESIGN_UM * 1e-6,
        torch_mod=torch,
        chromaticity=PhysicalMZIChromaticity(0.3, -0.4),
    )
    np.testing.assert_allclose(char_stack, expected, atol=1e-14)


@pytest.mark.parametrize(
    ("model", "field", "match"),
    [
        ("legacy", "coupler_kappa_slope_rad_per_frac", "physical_mzi"),
        ("parametric", "coupler_kappa_quadratic_rad_per_frac2", "physical_mzi"),
        ("physical_mzi", "theta_chromaticity_slope_rad_per_frac", "parametric"),
    ],
)
def test_chromaticity_knobs_require_their_model(model: str, field: str, match: str) -> None:
    with pytest.raises(ValueError, match=f"chip_chromaticity_model='{match}'"):
        _params(3, chip_chromaticity_model=model, **{field: 0.1})


@pytest.mark.filterwarnings("ignore:chip_optimization.torch deployed a chip")
def test_torch_optimizer_deploys_the_physical_chip_it_trained_on(
    tmp_path: Path,
) -> None:
    n_modes = 4
    stage = ChipOptimizationTorch(
        {
            "n_modes": n_modes,
            "n_bright_ports": 1,
            "n_dark_ports": n_modes - 1,
            "wl_design_um": _WL_DESIGN_UM,
            "n_restarts": 2,
            "max_iter": 300,
            "seed": 3,
            "chip_chromaticity_model": "physical_mzi",
            "coupler_kappa_slope_rad_per_frac": 0.05,
        },
        _context(tmp_path, "chip_opt_physical"),
    )
    out = stage.apply(_field_state(n_modes))
    payload = next(
        payload
        for name, payload in out.results.components.items()
        if name.startswith("chip_optimization")
    )
    assert payload["chip_chromaticity_model"] == "physical_mzi"
    assert payload["coupler_kappa_slope_rad_per_frac"] == 0.05
    u_stack = np.asarray(payload["optimal_u_stack"])
    field = np.full(n_modes, n_modes ** -0.5)
    leak = np.sum(np.abs(np.einsum("ijw,j->iw", u_stack, field)[1:]) ** 2, axis=0)
    # The published stack reproduces the objective the optimizer minimized,
    # so the deployed chip is the chromatic chip it trained on. Starting from
    # random phases the 12% band leaks O(1); the optimum here is ~1e-2.
    assert np.mean(leak) == pytest.approx(payload["optimization_loss_final"], rel=1e-9)
    assert np.mean(leak) < 0.05
    np.testing.assert_allclose(
        np.einsum("ijw,kjw->ikw", u_stack, u_stack.conj()),
        np.broadcast_to(np.eye(n_modes)[:, :, None], (n_modes, n_modes, 3)),
        atol=1e-13,
    )
