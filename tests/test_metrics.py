"""Unit tests for PINN evaluation metrics."""

from __future__ import annotations

import math

import pytest
import torch

from pinnbench.eval import compute_all_metrics, l_inf, relative_l2, rmae, rrmse


def test_metrics_zero_when_prediction_matches_target() -> None:
    """Identity sanity check: exact predictions must yield 0.0 across all metrics."""
    target = torch.tensor([1.0, -2.0, 3.5, 0.5])
    pred = target.clone()

    assert relative_l2(pred, target) == pytest.approx(0.0, abs=1e-12)
    assert l_inf(pred, target) == pytest.approx(0.0, abs=1e-12)
    assert rrmse(pred, target) == pytest.approx(0.0, abs=1e-12)
    assert rmae(pred, target) == pytest.approx(0.0, abs=1e-12)


def test_relative_l2_exact_value() -> None:
    """Known-answer oracle on a 3-4-5 right triangle (||target||_2 = 5, ||diff||_2 = 1)."""
    target = torch.tensor([3.0, 4.0])
    pred = torch.tensor([4.0, 4.0])

    val = relative_l2(pred, target)
    assert isinstance(val, float)
    assert val == pytest.approx(0.2, rel=1e-6)


def test_l_inf_captures_worst_pointwise_error() -> None:
    """L_inf isolates a single localized spike (e.g. a shock error) rather than averaging it out."""
    target = torch.tensor([0.0, 1.0, 2.0, 3.0])
    pred = torch.tensor([0.01, 1.0, 2.0, 3.75])

    val = l_inf(pred, target)
    assert isinstance(val, float)
    assert val == pytest.approx(0.75, rel=1e-6)


def test_rrmse_matches_relative_l2_on_2d_grid() -> None:
    """Verify mathematical equivalence rRMSE == relative_l2 on 2D spacetime grids (Nt, Nx)."""
    torch.manual_seed(0)
    target = torch.randn(32, 64)
    pred = target + 0.05 * torch.randn(32, 64)

    assert rrmse(pred, target) == pytest.approx(relative_l2(pred, target), rel=1e-6)


def test_rmae_exact_value() -> None:
    """Known-answer oracle for L1 ratio: ||[1, 1]||_1 / ||[1, -3]||_1 = 2 / 4 = 0.5."""
    target = torch.tensor([1.0, -3.0])
    pred = torch.tensor([2.0, -2.0])

    val = rmae(pred, target)
    assert isinstance(val, float)
    assert val == pytest.approx(0.5, rel=1e-6)


def test_metrics_support_float64_and_detach_autograd() -> None:
    """Ensure float64 precision (no eps bias) and safe evaluation on requires_grad tensors."""
    target = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
    pred = (target + 0.1).requires_grad_(True)

    # Should not require no_grad() from caller and must return plain floats
    val = relative_l2(pred, target)
    expected = math.sqrt(4 * 0.01) / math.sqrt(1 + 4 + 9 + 16)
    assert isinstance(val, float)
    assert val == pytest.approx(expected, rel=1e-12)


def test_compute_all_metrics_returns_expected_keys() -> None:
    """compute_all_metrics aggregates all 4 named metrics consistently."""
    target = torch.tensor([3.0, 4.0])
    pred = torch.tensor([4.0, 4.0])

    results = compute_all_metrics(pred, target)
    assert set(results.keys()) == {"relative_l2", "l_inf", "rrmse", "rmae"}
    assert results["relative_l2"] == pytest.approx(0.2, rel=1e-6)
    assert results["l_inf"] == pytest.approx(1.0, rel=1e-6)
    assert results["rrmse"] == pytest.approx(0.2, rel=1e-6)
    assert results["rmae"] == pytest.approx(1.0 / 7.0, rel=1e-6)


@pytest.mark.parametrize("fn", [relative_l2, l_inf, rrmse, rmae, compute_all_metrics])
def test_shape_mismatch_raises_value_error(fn: object) -> None:
    """Guard against silent PyTorch broadcasting between (N, 1) MLP outputs and (N,) targets."""
    pred = torch.ones(4, 1)
    target = torch.ones(4)
    with pytest.raises(ValueError, match="shape"):
        fn(pred, target)  # type: ignore[operator]


@pytest.mark.parametrize("fn", [relative_l2, l_inf, rrmse, rmae, compute_all_metrics])
def test_empty_tensor_raises_value_error(fn: object) -> None:
    """Reject empty tensors (e.g. from an invalid split) instead of returning NaN."""
    empty = torch.tensor([])
    with pytest.raises(ValueError, match="empty"):
        fn(empty, empty)  # type: ignore[operator]


@pytest.mark.parametrize("fn", [relative_l2, rrmse, rmae])
def test_zero_norm_target_raises_value_error(fn: object) -> None:
    """Relative metrics fail loudly on zero-norm targets (l_inf is intentionally excluded)."""
    zeros = torch.zeros(5)
    pred = torch.ones(5)
    with pytest.raises(ValueError, match="zero"):
        fn(pred, zeros)  # type: ignore[operator]
