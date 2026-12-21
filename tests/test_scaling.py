"""Unit tests for coordinate scaling and non-dimensionalization."""

from __future__ import annotations

import pytest
import torch

from pinnbench.physics import DomainScaler


def test_normalize_maps_bounds_and_midpoint_exactly() -> None:
    """Endpoints [lb, ub] map to [-1, 1] and midpoint maps to 0 (both normalize and forward)."""
    # Burgers' domain: x in [-1, 1], t in [0, 1]
    scaler = DomainScaler(lb=[-1.0, 0.0], ub=[1.0, 1.0])

    pts = torch.tensor(
        [
            [-1.0, 0.0],  # lower bound -> [-1, -1]
            [1.0, 1.0],  # upper bound -> [ 1,  1]
            [0.0, 0.5],  # midpoint    -> [ 0,  0]
        ]
    )
    expected = torch.tensor(
        [
            [-1.0, -1.0],
            [1.0, 1.0],
            [0.0, 0.0],
        ]
    )

    assert torch.allclose(scaler.normalize(pts), expected, atol=1e-7)
    assert torch.allclose(scaler(pts), expected, atol=1e-7)


def test_normalize_denormalize_round_trip() -> None:
    """denormalize(normalize(x)) recovers physical coordinates on arbitrary (..., D) tensors."""
    scaler = DomainScaler(lb=[-5.0, 0.0, 10.0], ub=[5.0, 2.0, 50.0])

    torch.manual_seed(0)
    raw = torch.rand(16, 8, 3) * torch.tensor([10.0, 2.0, 40.0]) + torch.tensor([-5.0, 0.0, 10.0])

    recovered = scaler.denormalize(scaler.normalize(raw))
    assert torch.allclose(recovered, raw, atol=1e-5)


def test_grad_scale_matches_chain_rule_factor() -> None:
    """grad_scale equals 2 / (ub - lb) per coordinate."""
    # x in [-2, 6] (width 8 -> scale 2/8 = 0.25)
    # t in [ 0, 1] (width 1 -> scale 2/1 = 2.0)
    scaler = DomainScaler(lb=[-2.0, 0.0], ub=[6.0, 1.0])
    expected = torch.tensor([0.25, 2.0])

    assert torch.allclose(scaler.grad_scale, expected, atol=1e-7)


def test_autograd_carries_exact_first_and_second_derivatives() -> None:
    """Autograd through scaler(x) automatically applies grad_scale (1st) and grad_scale^2 (2nd)."""
    # Also verifies .to(torch.float64) casts registered lb/ub buffers cleanly
    scaler = DomainScaler(lb=[-2.0, 0.0], ub=[6.0, 1.0]).to(torch.float64)

    x = torch.tensor([[0.5, 0.25], [3.0, 0.75]], dtype=torch.float64, requires_grad=True)
    x_hat = scaler(x)

    # f(x_hat, t_hat) = x_hat^2 + t_hat^3
    u = x_hat[:, 0] ** 2 + x_hat[:, 1] ** 3

    du_dx = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    expected_first = torch.stack(
        [
            2.0 * x_hat[:, 0] * scaler.grad_scale[0],
            3.0 * (x_hat[:, 1] ** 2) * scaler.grad_scale[1],
        ],
        dim=1,
    )
    assert torch.allclose(du_dx, expected_first, atol=1e-12)

    d2u_dx2 = torch.autograd.grad(du_dx[:, 0].sum(), x, retain_graph=True)[0][:, 0]
    d2u_dt2 = torch.autograd.grad(du_dx[:, 1].sum(), x)[0][:, 1]

    expected_d2_dx2 = torch.full_like(d2u_dx2, 2.0 * (scaler.grad_scale[0] ** 2))
    expected_d2_dt2 = 6.0 * x_hat[:, 1] * (scaler.grad_scale[1] ** 2)

    assert torch.allclose(d2u_dx2, expected_d2_dx2, atol=1e-12)
    assert torch.allclose(d2u_dt2, expected_d2_dt2, atol=1e-12)


def test_invalid_bounds_raise_value_error() -> None:
    """Reject empty, mismatched-shape, equal, or inverted domain bounds."""
    with pytest.raises(ValueError, match="empty"):
        DomainScaler(lb=[], ub=[])

    with pytest.raises(ValueError, match="shape"):
        DomainScaler(lb=[0.0, 1.0], ub=[2.0])

    with pytest.raises(ValueError, match="strictly less"):
        DomainScaler(lb=[0.0, 1.0], ub=[1.0, 1.0])

    with pytest.raises(ValueError, match="strictly less"):
        DomainScaler(lb=[2.0, 0.0], ub=[1.0, 1.0])


def test_input_feature_dim_mismatch_raises_value_error() -> None:
    """Reject coordinate tensors whose trailing feature dimension != len(lb)."""
    scaler = DomainScaler(lb=[-1.0, 0.0], ub=[1.0, 1.0])
    bad_input = torch.zeros(10, 3)

    with pytest.raises(ValueError, match="dimension"):
        scaler.normalize(bad_input)

    with pytest.raises(ValueError, match="dimension"):
        scaler.denormalize(bad_input)
