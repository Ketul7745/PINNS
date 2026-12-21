"""Method of Manufactured Solutions (MMS) and unit tests for PDE residuals."""

from __future__ import annotations

import math

import pytest
import torch

from pinnbench.physics import PDE, Burgers1D, finite_difference_grad


def test_burgers_is_pde_subclass_and_exposes_metadata() -> None:
    """Burgers1D satisfies the PDE(ABC) contract with Raissi's default nu and domain bounds."""
    pde = Burgers1D()
    assert isinstance(pde, PDE)
    assert pde.name == "burgers_1d"
    assert pde.nu == pytest.approx(0.01 / math.pi)
    assert pde.domain_bounds == ([-1.0, 0.0], [1.0, 1.0])


def test_burgers_initial_and_boundary_conditions() -> None:
    """Verify exact IC u(x, 0) = -sin(pi * x) and homogeneous Dirichlet BC u(+-1, t) = 0."""
    pde = Burgers1D()
    x = torch.tensor([[-1.0], [0.0], [0.5], [1.0]], dtype=torch.float64)
    t = torch.linspace(0.0, 1.0, 5, dtype=torch.float64).unsqueeze(1)

    ic = pde.initial_condition(x)
    expected_ic = -torch.sin(math.pi * x)
    assert torch.allclose(ic, expected_ic, atol=1e-12)

    bc = pde.boundary_condition(t)
    assert torch.allclose(bc, torch.zeros_like(t), atol=1e-12)


def test_burgers_mms_manufactured_solution_exact() -> None:
    """Verify Burgers' residual against a known analytical forcing term (MMS)."""
    nu = 0.1
    pde = Burgers1D(nu=nu)

    def u_exact(coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        t = coords[:, 1:2]
        return torch.exp(-t) * torch.sin(math.pi * x)

    def forcing_exact(coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        t = coords[:, 1:2]
        u = torch.exp(-t) * torch.sin(math.pi * x)
        u_t = -u
        u_x = math.pi * torch.exp(-t) * torch.cos(math.pi * x)
        u_xx = -(math.pi**2) * u
        return u_t + u * u_x - nu * u_xx

    torch.manual_seed(0)
    coords = torch.rand(64, 2, dtype=torch.float64)
    coords[:, 0] = 2.0 * coords[:, 0] - 1.0

    residual = pde.residual(u_exact, coords)
    expected = forcing_exact(coords)

    assert residual.shape == (64, 1)
    assert torch.allclose(residual, expected, atol=1e-12)


def test_burgers_exact_traveling_wave_has_zero_residual() -> None:
    """Exact viscous Burgers' traveling wave u(x,t) = c - a*tanh(a*(x - c*t)/(2*nu))."""
    nu = 0.05
    a = 0.8
    c = 0.5
    pde = Burgers1D(nu=nu)

    def u_wave(coords: torch.Tensor) -> torch.Tensor:
        x = coords[:, 0:1]
        t = coords[:, 1:2]
        return c - a * torch.tanh((a / (2.0 * nu)) * (x - c * t))

    torch.manual_seed(1)
    coords = torch.rand(64, 2, dtype=torch.float64)
    coords[:, 0] = 2.0 * coords[:, 0] - 1.0

    residual = pde.residual(u_wave, coords)
    assert torch.allclose(residual, torch.zeros_like(residual), atol=1e-12)


def test_burgers_residual_matches_finite_difference_on_mlp() -> None:
    """Cross-check autograd PDE residual against central finite differences on a real MLP."""
    torch.manual_seed(42)
    nu = 0.01 / math.pi
    pde = Burgers1D(nu=nu)

    mlp = torch.nn.Sequential(
        torch.nn.Linear(2, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 1),
    ).to(torch.float64)

    coords = torch.rand(32, 2, dtype=torch.float64)
    coords[:, 0] = 2.0 * coords[:, 0] - 1.0

    res_ad = pde.residual(mlp, coords).detach()

    with torch.no_grad():
        u = mlp(coords)
    u_x_fd = finite_difference_grad(mlp, coords, dim=0, order=1, eps=1e-5)
    u_t_fd = finite_difference_grad(mlp, coords, dim=1, order=1, eps=1e-5)
    u_xx_fd = finite_difference_grad(mlp, coords, dim=0, order=2, eps=1e-4)
    res_fd = u_t_fd + u * u_x_fd - nu * u_xx_fd

    assert torch.allclose(res_ad, res_fd, atol=1e-5)


def test_burgers_residual_backpropagates_to_model_parameters() -> None:
    """Ensure PDE residual loss produces finite non-zero gradients for every MLP weight."""
    torch.manual_seed(0)
    pde = Burgers1D()
    mlp = torch.nn.Sequential(
        torch.nn.Linear(2, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, 1),
    )

    coords = torch.rand(16, 2)
    coords[:, 0] = 2.0 * coords[:, 0] - 1.0

    loss = (pde.residual(mlp, coords) ** 2).mean()
    loss.backward()

    for param in mlp.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum().item() > 0.0


def test_burgers_validation_errors() -> None:
    """Reject non-positive viscosity (ill-posed backward diffusion) and bad coord shapes."""
    with pytest.raises(ValueError, match="nu"):
        Burgers1D(nu=0.0)

    with pytest.raises(ValueError, match="nu"):
        Burgers1D(nu=-0.1)

    pde = Burgers1D()
    bad_coords = torch.zeros(10, 3)
    with pytest.raises(ValueError, match="shape"):
        pde.residual(lambda x: x[:, 0:1], bad_coords)
