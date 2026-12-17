"""Unit tests for collocation and initial/boundary condition sampling."""

from __future__ import annotations

import pytest
import torch

from pinnbench.data import sample_domain


@pytest.mark.parametrize("method", ["uniform", "lhs", "sobol"])
def test_sample_domain_shape_bounds_and_dtype(method: str) -> None:
    lb = [-1.0, 0.0]
    ub = [1.0, 1.0]
    pts = sample_domain(64, lb, ub, method=method, seed=42, dtype=torch.float64)

    assert pts.shape == (64, 2)
    assert pts.dtype == torch.float64
    assert (pts[:, 0] >= lb[0]).all() and (pts[:, 0] <= ub[0]).all()
    assert (pts[:, 1] >= lb[1]).all() and (pts[:, 1] <= ub[1]).all()


@pytest.mark.parametrize("method", ["uniform", "lhs", "sobol"])
def test_sample_domain_is_deterministic_with_seed(method: str) -> None:
    lb = [-2.0, 0.0, 10.0]
    ub = [3.0, 5.0, 20.0]

    a = sample_domain(64, lb, ub, method=method, seed=7)
    b = sample_domain(64, lb, ub, method=method, seed=7)
    c = sample_domain(64, lb, ub, method=method, seed=99)

    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_lhs_stratification_covers_every_bin() -> None:
    """Latin Hypercube must place exactly one sample per equal-width stratum in each axis."""
    n = 50
    pts = sample_domain(n, [0.0, 0.0], [1.0, 1.0], method="lhs", seed=42)

    for dim in range(2):
        bins = torch.floor(pts[:, dim] * n).to(torch.int64).clamp(max=n - 1)
        assert torch.equal(torch.sort(bins).values, torch.arange(n))


def test_sample_domain_validation_errors() -> None:
    with pytest.raises(ValueError, match="n"):
        sample_domain(0, [-1.0], [1.0])

    with pytest.raises(ValueError, match="method"):
        sample_domain(16, [-1.0], [1.0], method="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="bound"):
        sample_domain(16, [1.0, 0.0], [1.0, 1.0])

    with pytest.raises(ValueError, match="bound"):
        sample_domain(16, [0.0, 1.0], [2.0])
