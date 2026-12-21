"""Unit tests for the PINNsFormer backbone and WaveletAct.

Verifies smooth higher-order derivatives through explicit attention, PINN hygiene
(no Dropout/BatchNorm), determinism, DomainScaler integration, and fast overfit smoke.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from pinnbench.data import make_pseudo_sequence
from pinnbench.models import PINNsFormer, WaveletAct
from pinnbench.physics import Convection1D, finite_difference_grad, grad
from pinnbench.utils import set_seed


def test_wavelet_act_values_learnable_params_and_second_derivative() -> None:
    """Verify WaveletAct = w1*sin(x) + w2*cos(x) has 2 params and exact 2nd derivative -y."""
    act = WaveletAct().to(torch.float64)
    params = list(act.parameters())
    assert sum(p.numel() for p in params) == 2

    x = torch.linspace(-2.0, 2.0, 16, dtype=torch.float64, requires_grad=True)
    y = act(x)
    # Default init w1 = 1, w2 = 1 -> sin(x) + cos(x).
    assert torch.allclose(y, torch.sin(x) + torch.cos(x), atol=1e-12)

    # d^2/dx^2 [sin(x) + cos(x)] == -(sin(x) + cos(x)), confirming C^infinity smoothness.
    dy = grad(y, x, create_graph=True)
    d2y = grad(dy, x, create_graph=False)
    assert torch.allclose(d2y, -y.detach(), atol=1e-12)


def test_pinnsformer_forward_shape_and_determinism() -> None:
    """Verify (N, k, in_dim) -> (N, k, out_dim) shape and exact seed reproducibility."""
    set_seed(42)
    m1 = PINNsFormer(
        in_dim=2, out_dim=1, d_model=16, num_heads=2, num_layers=1, d_ff=32, d_hidden=32
    )
    set_seed(42)
    m2 = PINNsFormer(
        in_dim=2, out_dim=1, d_model=16, num_heads=2, num_layers=1, d_ff=32, d_hidden=32
    )

    coords = torch.rand(10, 5, 2)
    y1 = m1(coords)
    y2 = m2(coords)

    assert y1.shape == (10, 5, 1)
    assert torch.isfinite(y1).all()
    assert torch.allclose(y1, y2, atol=1e-7)


def test_pinnsformer_has_no_dropout_or_batchnorm() -> None:
    """PINN hygiene: forbid Dropout (breaks L-BFGS/derivatives) and BatchNorm (couples batch)."""
    model = PINNsFormer(
        in_dim=2, out_dim=1, d_model=16, num_heads=2, num_layers=2, d_ff=32, d_hidden=32
    )
    forbidden = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.BatchNorm1d, nn.BatchNorm2d)
    for module in model.modules():
        assert not isinstance(module, forbidden), f"Forbidden layer found: {type(module)}"


def test_pinnsformer_higher_order_autograd_through_attention() -> None:
    """Verify 1st and 2nd derivatives propagate cleanly through attention and match finite diffs.

    Key subtlety: unlike an MLP (diagonal Jacobian), self-attention creates a dense asymmetric
    k x k Jacobian J_{j, i} = du_j / dx_i across the k sequence steps:
      - Reverse-mode ``grad(u, coords)`` computes column sums (J^T 1)_i = sum_j du_j / dx_i.
      - Simultaneous ``finite_difference_grad`` perturbs all k steps at once, computing
        row sums (J 1)_j = sum_i du_j / dx_i.
    Therefore we cross-check ``grad`` by perturbing one sequence step i at a time, and also
    verify the total Jacobian sum sum_{i,j} J_{j,i} matches both ways.
    """
    set_seed(0)
    model = PINNsFormer(
        in_dim=2, out_dim=1, d_model=16, num_heads=2, num_layers=1, d_ff=32, d_hidden=32
    ).to(torch.float64)

    coords = torch.rand(8, 5, 2, dtype=torch.float64, requires_grad=True)
    u = model(coords)
    u_x = grad(u, coords, create_graph=True)[..., 0:1]
    u_xx = grad(u_x, coords, create_graph=False)[..., 0:1]

    assert u_xx.shape == (8, 5, 1)
    assert torch.isfinite(u_xx).all()
    assert u_xx.abs().mean().item() > 1e-6

    # Cross-check reverse-mode autograd (d(sum_j u_j)/dx_i) against central finite differences
    # by perturbing each sequence step i individually.
    eps = 1e-5
    coords_det = coords.detach()
    u_x_fd_per_step = torch.zeros_like(u_x)
    with torch.no_grad():
        for i in range(coords_det.shape[1]):
            c_plus = coords_det.clone()
            c_minus = coords_det.clone()
            c_plus[:, i, 0] += eps
            c_minus[:, i, 0] -= eps
            u_x_fd_per_step[:, i, :] = (model(c_plus).sum(dim=1) - model(c_minus).sum(dim=1)) / (
                2.0 * eps
            )
    assert torch.allclose(u_x.detach(), u_x_fd_per_step, atol=1e-6)

    # Also verify total Jacobian sum matches simultaneous perturbation (J^T 1 and J 1 share sum).
    u_x_fd_simul = finite_difference_grad(model, coords_det, dim=0, order=1, eps=eps)
    assert torch.allclose(u_x.detach().sum(dim=1), u_x_fd_simul.sum(dim=1), atol=1e-5)


def test_pinnsformer_with_domain_scaler_and_convection_residual() -> None:
    """Verify DomainScaler + pseudo-sequences + Convection1D.residual backprop cleanly."""
    set_seed(7)
    pde = Convection1D(beta=50.0)
    lb, ub = pde.domain_bounds

    model = PINNsFormer(
        in_dim=2,
        out_dim=1,
        d_model=16,
        num_heads=2,
        num_layers=1,
        d_ff=32,
        d_hidden=32,
        lb=lb,
        ub=ub,
    ).to(torch.float64)

    pts = torch.rand(12, 2, dtype=torch.float64)
    pts[:, 0] *= 2.0 * math.pi
    seq = make_pseudo_sequence(pts, num_step=5, step=1e-4)

    res = pde.residual(model, seq)
    assert res.shape == (12, 5, 1)
    assert torch.isfinite(res).all()

    loss = (res**2).mean()
    loss.backward()

    grads_present = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads_present) > 0
    for g in grads_present:
        assert torch.isfinite(g).all()


def test_pinnsformer_overfits_tiny_batch_smoke() -> None:
    """Fast CI sanity check: loss decreases cleanly on a tiny batch without NaN/Inf."""
    set_seed(123)
    model = PINNsFormer(
        in_dim=2, out_dim=1, d_model=16, num_heads=2, num_layers=1, d_ff=32, d_hidden=32
    )
    pts = torch.rand(16, 2)
    seq = make_pseudo_sequence(pts, num_step=5, step=1e-3)
    target = torch.sin(seq[..., 0:1])

    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    initial_loss = ((model(seq) - target) ** 2).mean().item()

    for _ in range(25):
        opt.zero_grad()
        loss = ((model(seq) - target) ** 2).mean()
        loss.backward()
        opt.step()

    final_loss = ((model(seq) - target) ** 2).mean().item()
    assert math.isfinite(final_loss)
    assert final_loss < 0.2 * initial_loss


def test_pinnsformer_validation_errors() -> None:
    """Verify invalid head divisibility, layer counts, lb/ub mismatch, and bad input shapes."""
    with pytest.raises(ValueError, match="divisible|num_heads"):
        PINNsFormer(in_dim=2, out_dim=1, d_model=15, num_heads=2)

    with pytest.raises(ValueError, match="num_layers"):
        PINNsFormer(in_dim=2, out_dim=1, d_model=16, num_heads=2, num_layers=0)

    with pytest.raises(ValueError, match="lb"):
        PINNsFormer(in_dim=2, out_dim=1, d_model=16, num_heads=2, lb=[0.0, 0.0], ub=None)

    model = PINNsFormer(
        in_dim=2, out_dim=1, d_model=16, num_heads=2, num_layers=1, d_ff=32, d_hidden=32
    )
    with pytest.raises(ValueError, match="shape"):
        model(torch.rand(8, 2))  # 2D instead of 3D

    with pytest.raises(ValueError, match="shape"):
        model(torch.rand(8, 5, 3))  # wrong in_dim
