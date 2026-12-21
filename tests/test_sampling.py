"""Unit tests for collocation and initial/boundary condition sampling."""

from __future__ import annotations

import pytest
import torch

from pinnbench.data import sample_domain, sample_ic_bc_1d


@pytest.mark.parametrize("method", ["uniform", "lhs", "sobol"])
def test_sample_domain_shape_bounds_and_dtype(method: str) -> None:
    """All three samplers return (n, D) tensors of the requested dtype inside [lb, ub]."""
    lb = [-1.0, 0.0]
    ub = [1.0, 1.0]
    pts = sample_domain(64, lb, ub, method=method, seed=42, dtype=torch.float64)

    assert pts.shape == (64, 2)
    assert pts.dtype == torch.float64
    assert (pts[:, 0] >= lb[0]).all() and (pts[:, 0] <= ub[0]).all()
    assert (pts[:, 1] >= lb[1]).all() and (pts[:, 1] <= ub[1]).all()


@pytest.mark.parametrize("method", ["uniform", "lhs", "sobol"])
def test_sample_domain_is_deterministic_with_seed(method: str) -> None:
    """Explicit seed guarantees reproducibility even for SciPy QMC samplers (LHS, Sobol)."""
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
    """Reject non-positive n, unknown sampling method, equal/inverted, or mismatched bounds."""
    with pytest.raises(ValueError, match="n"):
        sample_domain(0, [-1.0], [1.0])

    with pytest.raises(ValueError, match="method"):
        sample_domain(16, [-1.0], [1.0], method="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="bound"):
        sample_domain(16, [1.0, 0.0], [1.0, 1.0])

    with pytest.raises(ValueError, match="bound"):
        sample_domain(16, [0.0, 1.0], [2.0])


def test_sample_ic_bc_1d_coordinates_and_determinism() -> None:
    """Verify IC points sit on t=t_min, BC points split evenly on x_min/x_max, and seed works."""
    ic_a, bc_a = sample_ic_bc_1d(
        n_ic=50,
        n_bc=50,
        x_bounds=(-1.0, 1.0),
        t_bounds=(0.0, 1.0),
        seed=42,
        dtype=torch.float64,
    )
    ic_b, bc_b = sample_ic_bc_1d(
        n_ic=50,
        n_bc=50,
        x_bounds=(-1.0, 1.0),
        t_bounds=(0.0, 1.0),
        seed=42,
        dtype=torch.float64,
    )

    assert ic_a.shape == (50, 2)
    assert bc_a.shape == (50, 2)
    assert ic_a.dtype == torch.float64
    assert torch.equal(ic_a, ic_b)
    assert torch.equal(bc_a, bc_b)

    # IC points lie on t = t_min with x in [x_min, x_max]
    assert torch.all(ic_a[:, 1] == 0.0)
    assert (ic_a[:, 0] >= -1.0).all() and (ic_a[:, 0] <= 1.0).all()

    # BC points lie on x = x_min or x = x_max with t in [t_min, t_max]
    on_left = bc_a[:, 0] == -1.0
    on_right = bc_a[:, 0] == 1.0
    assert (on_left | on_right).all()
    assert on_left.sum().item() == 25
    assert on_right.sum().item() == 25
    assert (bc_a[:, 1] >= 0.0).all() and (bc_a[:, 1] <= 1.0).all()


def test_sample_ic_bc_1d_validation_errors() -> None:
    """Reject non-positive n_ic or n_bc counts."""
    with pytest.raises(ValueError, match="n_ic"):
        sample_ic_bc_1d(0, 10)

    with pytest.raises(ValueError, match="n_bc"):
        sample_ic_bc_1d(10, 0)
