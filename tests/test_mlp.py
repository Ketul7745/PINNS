"""Unit tests for PINNMLP backbone."""

from __future__ import annotations

import pytest
import torch

from pinnbench.models import PINNMLP
from pinnbench.physics import Burgers1D, grad


def test_raissi_burgers_architecture_exact_param_count() -> None:
    """Raissi et al. (2019) Appendix A.1: 8 hidden layers x 20 neurons = 3,021 params."""
    model = PINNMLP(in_dim=2, out_dim=1, hidden_dim=20, num_hidden_layers=8, activation="tanh")
    num_params = sum(p.numel() for p in model.parameters())
    assert num_params == 3021


@pytest.mark.parametrize("activation", ["tanh", "silu", "mish"])
def test_mlp_smooth_activations_have_nonzero_second_derivative(activation: str) -> None:
    """Guard against ReLU-like traps: second derivative u_xx must be non-zero."""
    torch.manual_seed(0)
    model = PINNMLP(
        in_dim=2,
        out_dim=1,
        hidden_dim=16,
        num_hidden_layers=3,
        activation=activation,
    ).to(torch.float64)

    coords = torch.randn(32, 2, dtype=torch.float64, requires_grad=True)
    u = model(coords)
    assert u.shape == (32, 1)
    assert torch.isfinite(u).all()

    u_x = grad(u, coords)[:, 0:1]
    u_xx = grad(u_x, coords)[:, 0:1]
    assert u_xx.shape == (32, 1)
    assert torch.isfinite(u_xx).all()
    assert u_xx.abs().mean().item() > 1e-6


def test_mlp_rejects_piecewise_linear_and_invalid_configs() -> None:
    """Reject ReLU/LeakyReLU (zero 2nd derivative) and non-positive depth/width."""
    with pytest.raises(ValueError, match="activation"):
        PINNMLP(in_dim=2, out_dim=1, hidden_dim=16, num_hidden_layers=2, activation="relu")

    with pytest.raises(ValueError, match="activation"):
        PINNMLP(in_dim=2, out_dim=1, hidden_dim=16, num_hidden_layers=2, activation="leaky_relu")

    with pytest.raises(ValueError, match="num_hidden_layers"):
        PINNMLP(in_dim=2, out_dim=1, hidden_dim=16, num_hidden_layers=0)

    with pytest.raises(ValueError, match="hidden_dim"):
        PINNMLP(in_dim=2, out_dim=1, hidden_dim=0, num_hidden_layers=2)


def test_mlp_with_domain_scaler_and_burgers_residual() -> None:
    """End-to-end check: PINNMLP + DomainScaler -> Burgers1D.residual -> finite weight grads."""
    torch.manual_seed(42)
    pde = Burgers1D()
    lb, ub = pde.domain_bounds

    model = PINNMLP(
        in_dim=2,
        out_dim=1,
        hidden_dim=20,
        num_hidden_layers=4,
        lb=lb,
        ub=ub,
    ).to(torch.float64)

    coords = torch.rand(16, 2, dtype=torch.float64)
    coords[:, 0] = 2.0 * coords[:, 0] - 1.0

    res = pde.residual(model, coords)
    assert res.shape == (16, 1)
    assert torch.isfinite(res).all()

    loss = (res**2).mean()
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()


def test_mlp_mismatched_lb_ub_raises() -> None:
    """Providing only lb without ub (or vice versa) must raise ValueError."""
    with pytest.raises(ValueError, match="lb"):
        PINNMLP(in_dim=2, out_dim=1, hidden_dim=16, num_hidden_layers=2, lb=[-1.0, 0.0], ub=None)
