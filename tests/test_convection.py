"""Method of Manufactured Solutions (MMS) and unit tests for 1D Convection PDE.

Every PDE in pinnbench is verified against exact analytical solutions, MMS forcing terms,
and central finite differences before being trusted inside a training loop.
"""

from __future__ import annotations

import math

import pytest
import torch

from pinnbench.physics import PDE, Convection1D, finite_difference_grad


def test_convection_is_pde_subclass_and_exposes_metadata() -> None:
    """Verify Convection1D implements the PDE interface and ICLR 2024 default bounds."""
    pde = Convection1D()
    assert isinstance(pde, PDE)
    assert pde.name == "convection_1d"
    assert pde.beta == pytest.approx(50.0)
    lb, ub = pde.domain_bounds
    assert lb == pytest.approx([0.0, 0.0])
    assert ub == pytest.approx([2.0 * math.pi, 1.0])


def test_convection_initial_condition_and_exact_solution() -> None:
    """Verify IC u(x, 0) = sin(x), periodic consistency, and 2D/3D exact_solution shapes."""
    pde = Convection1D(beta=50.0)
    x = torch.linspace(0.0, 2.0 * math.pi, 9, dtype=torch.float64).unsqueeze(1)

    ic = pde.initial_condition(x)
    assert torch.allclose(ic, torch.sin(x), atol=1e-12)

    # Exact solution u(x, t) = sin(x - beta*t) must match IC at t = 0.
    coords_t0 = torch.cat([x, torch.zeros_like(x)], dim=-1)
    assert torch.allclose(pde.exact_solution(coords_t0), ic, atol=1e-12)

    # Exact solution must satisfy periodic BCs u(0, t) == u(2*pi, t) for all t.
    t = torch.linspace(0.0, 1.0, 11, dtype=torch.float64).unsqueeze(1)
    left = torch.cat([torch.zeros_like(t), t], dim=-1)
    right = torch.cat([torch.full_like(t, 2.0 * math.pi), t], dim=-1)
    assert torch.allclose(pde.exact_solution(left), pde.exact_solution(right), atol=1e-12)

    # Works identically on 3D pseudo-sequence tensors (N, k, 2) via ellipsis indexing.
    coords_3d = torch.rand(12, 5, 2, dtype=torch.float64)
    coords_3d[..., 0] *= 2.0 * math.pi
    u_3d = pde.exact_solution(coords_3d)
    expected_3d = torch.sin(coords_3d[..., 0:1] - 50.0 * coords_3d[..., 1:2])
    assert u_3d.shape == (12, 5, 1)
    assert torch.allclose(u_3d, expected_3d, atol=1e-12)


@pytest.mark.parametrize("shape", [(64, 2), (32, 5, 2)])
def test_convection_exact_solution_has_zero_residual(shape: tuple[int, ...]) -> None:
    """Exact solution u(x, t) = sin(x - beta * t) must yield zero residual for 2D and 3D inputs."""
    pde = Convection1D(beta=50.0)
    torch.manual_seed(0)
    coords = torch.rand(*shape, dtype=torch.float64)
    coords[..., 0] *= 2.0 * math.pi

    residual = pde.residual(pde.exact_solution, coords)
    assert residual.shape == (*shape[:-1], 1)
    assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-11)


@pytest.mark.parametrize("shape", [(64, 2), (16, 5, 2)])
def test_convection_mms_manufactured_solution_exact(shape: tuple[int, ...]) -> None:
    """Method of Manufactured Solutions (MMS): catch sign or coefficient bugs in u_t + beta*u_x.

    For u(x, t) = exp(-t) * sin(x):
        u_t = -exp(-t) * sin(x),   u_x = exp(-t) * cos(x)
        => residual = exp(-t) * (-sin(x) + beta * cos(x)).
    """
    beta = 10.0
    pde = Convection1D(beta=beta)

    def u_mms(coords: torch.Tensor) -> torch.Tensor:
        x = coords[..., 0:1]
        t = coords[..., 1:2]
        return torch.exp(-t) * torch.sin(x)

    def forcing_exact(coords: torch.Tensor) -> torch.Tensor:
        x = coords[..., 0:1]
        t = coords[..., 1:2]
        return torch.exp(-t) * (-torch.sin(x) + beta * torch.cos(x))

    torch.manual_seed(1)
    coords = torch.rand(*shape, dtype=torch.float64)
    coords[..., 0] *= 2.0 * math.pi

    residual = pde.residual(u_mms, coords)
    expected = forcing_exact(coords)
    assert residual.shape == (*shape[:-1], 1)
    assert torch.allclose(residual, expected, atol=1e-12)


@pytest.mark.parametrize("shape", [(32, 2), (16, 5, 2)])
def test_convection_residual_matches_finite_difference_on_mlp(shape: tuple[int, ...]) -> None:
    """Cross-check autograd PDE residual against central finite differences on a real MLP."""
    torch.manual_seed(42)
    beta = 50.0
    pde = Convection1D(beta=beta)

    mlp = torch.nn.Sequential(
        torch.nn.Linear(2, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 1),
    ).to(torch.float64)

    coords = torch.rand(*shape, dtype=torch.float64)
    coords[..., 0] *= 2.0 * math.pi

    res_ad = pde.residual(mlp, coords).detach()
    u_x_fd = finite_difference_grad(mlp, coords, dim=0, order=1, eps=1e-5)
    u_t_fd = finite_difference_grad(mlp, coords, dim=1, order=1, eps=1e-5)
    res_fd = u_t_fd + beta * u_x_fd

    assert res_ad.shape == (*shape[:-1], 1)
    assert torch.allclose(res_ad, res_fd, atol=1e-5)


def test_convection_residual_backpropagates_to_model_parameters() -> None:
    """Ensure PDE residual loss backpropagates finite gradients to model weights.

    Note: because u_t + beta * u_x only differentiates u, the final layer's additive bias
    (``2.bias``) has identically zero derivative and drops out of the PDE graph; it gets
    trained via the IC loss instead.
    """
    torch.manual_seed(0)
    pde = Convection1D()
    mlp = torch.nn.Sequential(
        torch.nn.Linear(2, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 1),
    )

    coords = torch.rand(16, 5, 2)
    coords[..., 0] *= 2.0 * math.pi

    loss = (pde.residual(mlp, coords) ** 2).mean()
    loss.backward()

    for name, param in mlp.named_parameters():
        if name == "2.bias":
            # Pure derivative residual (u_t + beta * u_x) is invariant to additive output bias.
            assert param.grad is None
        else:
            assert param.grad is not None
            assert torch.isfinite(param.grad).all()
            assert param.grad.abs().sum().item() > 0.0


def test_convection_validation_errors() -> None:
    """Verify invalid wave speeds (beta <= 0) and bad coordinate shapes raise ValueError."""
    with pytest.raises(ValueError, match="beta"):
        Convection1D(beta=0.0)

    with pytest.raises(ValueError, match="beta"):
        Convection1D(beta=-5.0)

    pde = Convection1D()
    with pytest.raises(ValueError, match="shape"):
        pde.residual(lambda x: x[..., 0:1], torch.zeros(10, 3))

    with pytest.raises(ValueError, match="shape"):
        pde.residual(lambda x: x[..., 0:1], torch.zeros(2, 3, 4, 2))
