"""Unit tests for autograd differentiation helpers and finite-difference cross-checks."""

from __future__ import annotations

import math

import pytest
import torch

from pinnbench.physics import finite_difference_grad, grad


def _smooth_fn(xt: torch.Tensor) -> torch.Tensor:
    """Smooth analytical test function: u(x, t) = exp(-t) * sin(pi * x)."""
    x = xt[:, 0:1]
    t = xt[:, 1:2]
    return torch.exp(-t) * torch.sin(math.pi * x)


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.float64, 1e-12)])
def test_grad_first_and_second_derivatives_separate_inputs(dtype: torch.dtype, atol: float) -> None:
    """Verify u_x, u_t, u_xx, and mixed partial u_xt against exact calculus in fp32 & fp64."""
    torch.manual_seed(0)
    x = (2.0 * torch.rand(32, 1, dtype=dtype) - 1.0).requires_grad_(True)
    t = torch.rand(32, 1, dtype=dtype).requires_grad_(True)

    u = torch.exp(-t) * torch.sin(math.pi * x)

    u_x = grad(u, x)
    u_t = grad(u, t)
    u_xx = grad(u_x, x)
    u_xt = grad(u_x, t)

    expected_ux = math.pi * torch.exp(-t) * torch.cos(math.pi * x)
    expected_ut = -torch.exp(-t) * torch.sin(math.pi * x)
    expected_uxx = -(math.pi**2) * torch.exp(-t) * torch.sin(math.pi * x)
    expected_uxt = -math.pi * torch.exp(-t) * torch.cos(math.pi * x)

    assert u_x.shape == x.shape
    assert u_xx.shape == x.shape
    assert torch.allclose(u_x, expected_ux, atol=atol)
    assert torch.allclose(u_t, expected_ut, atol=atol)
    assert torch.allclose(u_xx, expected_uxx, atol=atol)
    assert torch.allclose(u_xt, expected_uxt, atol=atol)


def test_grad_stacked_coordinates() -> None:
    """grad(u, xt) returns [u_x, u_t] in one pass when coordinates are stacked as (N, 2)."""
    xt = torch.tensor([[0.25, 0.5], [-0.4, 0.8]], dtype=torch.float64, requires_grad=True)
    u = _smooth_fn(xt)

    du = grad(u, xt)
    assert du.shape == xt.shape

    x = xt[:, 0:1]
    t = xt[:, 1:2]
    expected_ux = math.pi * torch.exp(-t) * torch.cos(math.pi * x)
    expected_ut = -torch.exp(-t) * torch.sin(math.pi * x)

    assert torch.allclose(du[:, 0:1], expected_ux, atol=1e-12)
    assert torch.allclose(du[:, 1:2], expected_ut, atol=1e-12)


def test_grad_create_graph_enables_backprop_to_parameters() -> None:
    """create_graph=True keeps u_xx differentiable so loss.backward() updates model parameter w."""
    w = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    x = torch.linspace(-1.0, 1.0, 16, dtype=torch.float64).unsqueeze(1).requires_grad_(True)

    # u(x) = sin(w * x) -> u_xx = -w^2 * sin(w * x)
    u = torch.sin(w * x)
    u_x = grad(u, x, create_graph=True)
    u_xx = grad(u_x, x, create_graph=True)

    loss = (u_xx**2).mean()
    loss.backward()

    assert w.grad is not None
    assert torch.isfinite(w.grad)
    assert w.grad.abs().item() > 0.0


def test_grad_create_graph_false_detaches_output() -> None:
    """create_graph=False returns an exact but detached derivative (no further backprop)."""
    x = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64).unsqueeze(1).requires_grad_(True)
    u = x**3
    u_x = grad(u, x, create_graph=False)

    assert not u_x.requires_grad
    assert torch.allclose(u_x, 3.0 * (x**2), atol=1e-12)


def test_grad_raises_when_inputs_do_not_require_grad() -> None:
    """Fail loudly with a clear ValueError if caller forgot requires_grad_(True)."""
    x = torch.linspace(-1.0, 1.0, 8).unsqueeze(1)
    u = x**2

    with pytest.raises(ValueError, match="requires_grad"):
        grad(u, x)


def test_finite_difference_matches_autograd_first_and_second_order() -> None:
    """Cross-check central finite differences against autograd without mutating inputs."""
    torch.manual_seed(42)
    xt = torch.rand(24, 2, dtype=torch.float64)
    xt[:, 0] = 2.0 * xt[:, 0] - 1.0
    xt_orig = xt.clone()

    # Autograd reference
    xt_ad = xt.clone().requires_grad_(True)
    u = _smooth_fn(xt_ad)
    du = grad(u, xt_ad)
    u_x_ad = du[:, 0:1].detach()
    u_t_ad = du[:, 1:2].detach()
    u_xx_ad = grad(du[:, 0:1], xt_ad)[:, 0:1].detach()

    # Central finite differences
    u_x_fd = finite_difference_grad(_smooth_fn, xt, dim=0, order=1, eps=1e-5)
    u_t_fd = finite_difference_grad(_smooth_fn, xt, dim=1, order=1, eps=1e-5)
    u_xx_fd = finite_difference_grad(_smooth_fn, xt, dim=0, order=2, eps=1e-4)

    assert not u_x_fd.requires_grad
    assert torch.equal(xt, xt_orig)  # must not mutate input tensor in-place
    assert torch.allclose(u_x_fd, u_x_ad, atol=1e-8)
    assert torch.allclose(u_t_fd, u_t_ad, atol=1e-8)
    assert torch.allclose(u_xx_fd, u_xx_ad, atol=1e-5)


def test_finite_difference_validation_errors() -> None:
    """Reject unsupported orders, non-positive eps, and out-of-range coordinate dims."""
    xt = torch.zeros(4, 2, dtype=torch.float64)

    with pytest.raises(ValueError, match="order"):
        finite_difference_grad(_smooth_fn, xt, dim=0, order=3)

    with pytest.raises(ValueError, match="eps"):
        finite_difference_grad(_smooth_fn, xt, dim=0, order=1, eps=0.0)

    with pytest.raises(ValueError, match="eps"):
        finite_difference_grad(_smooth_fn, xt, dim=0, order=1, eps=-1e-4)

    with pytest.raises(ValueError, match="dim"):
        finite_difference_grad(_smooth_fn, xt, dim=2, order=1)

    with pytest.raises(ValueError, match="dim"):
        finite_difference_grad(_smooth_fn, xt, dim=-1, order=1)
