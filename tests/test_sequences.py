"""Unit tests for PINNsFormer pseudo-sequence generation.

Verifies exact coordinate broadcasting, spatial invariance across steps, temporal
spacing, autograd graph preservation, and input validation.
"""

from __future__ import annotations

import pytest
import torch

from pinnbench.data import make_pseudo_sequence


def test_make_pseudo_sequence_shape_and_values_1d_plus_time() -> None:
    """Verify (N, 2) -> (N, k, 2): x stays constant while t advances by j * step."""
    coords = torch.tensor([[0.5, 0.0], [1.2, 0.25], [3.1, 0.8]], dtype=torch.float64)
    seq = make_pseudo_sequence(coords, num_step=5, step=1e-3)

    assert seq.shape == (3, 5, 2)
    assert seq.dtype == coords.dtype
    assert seq.device == coords.device

    # Step 0 must match original query coordinates exactly (used at evaluation time).
    assert torch.allclose(seq[:, 0, :], coords, atol=1e-12)

    # Spatial coordinate x stays constant across all k steps.
    for j in range(5):
        assert torch.allclose(seq[:, j, 0], coords[:, 0], atol=1e-12)

    # Time coordinate increments by j * step.
    for j in range(5):
        expected_t = coords[:, 1] + j * 1e-3
        assert torch.allclose(seq[:, j, 1], expected_t, atol=1e-12)


def test_make_pseudo_sequence_works_for_2d_space_plus_time() -> None:
    """Supports (x, y, t) coordinates for future 2D Navier-Stokes."""
    coords = torch.tensor([[1.0, 2.0, 0.5], [3.0, 4.0, 0.7]], dtype=torch.float64)
    seq = make_pseudo_sequence(coords, num_step=4, step=0.01)

    assert seq.shape == (2, 4, 3)
    for j in range(4):
        assert torch.allclose(seq[:, j, :2], coords[:, :2], atol=1e-12)
        assert torch.allclose(seq[:, j, 2], coords[:, 2] + j * 0.01, atol=1e-12)


def test_make_pseudo_sequence_custom_time_dim() -> None:
    """Verify non-default time_dim shifts only the specified column."""
    coords = torch.tensor([[0.1, 2.0], [0.5, 4.0]], dtype=torch.float64)
    seq = make_pseudo_sequence(coords, num_step=3, step=0.1, time_dim=0)

    assert seq.shape == (2, 3, 2)
    for j in range(3):
        assert torch.allclose(seq[:, j, 0], coords[:, 0] + j * 0.1, atol=1e-12)
        assert torch.allclose(seq[:, j, 1], coords[:, 1], atol=1e-12)


def test_make_pseudo_sequence_preserves_autograd() -> None:
    """Gradients through the sequence must flow back to the original input coords."""
    coords = torch.tensor([[1.0, 0.2], [2.0, 0.5]], dtype=torch.float64, requires_grad=True)
    seq = make_pseudo_sequence(coords, num_step=5, step=1e-3)

    assert seq.requires_grad
    # Each entry of coords appears num_step=5 times across the sequence, so d(sum)/d(coords) == 5.
    seq.sum().backward()
    assert coords.grad is not None
    assert torch.allclose(coords.grad, torch.full_like(coords, 5.0), atol=1e-12)


def test_make_pseudo_sequence_num_step_one() -> None:
    """Edge case k=1 returns a single-step sequence identical to coords.unsqueeze(1)."""
    coords = torch.rand(8, 2)
    seq = make_pseudo_sequence(coords, num_step=1, step=1e-4)
    assert seq.shape == (8, 1, 2)
    assert torch.allclose(seq[:, 0, :], coords)


def test_make_pseudo_sequence_validation_errors() -> None:
    """Verify non-2D inputs, invalid num_step/step, and out-of-range time_dim raise ValueError."""
    coords = torch.rand(4, 2)

    with pytest.raises(ValueError, match="2D"):
        make_pseudo_sequence(torch.rand(4, 2, 1))

    with pytest.raises(ValueError, match="num_step"):
        make_pseudo_sequence(coords, num_step=0)

    with pytest.raises(ValueError, match="step"):
        make_pseudo_sequence(coords, step=-1e-3)

    with pytest.raises(ValueError, match="time_dim"):
        make_pseudo_sequence(coords, time_dim=2)

    with pytest.raises(ValueError, match="time_dim"):
        make_pseudo_sequence(coords, time_dim=-3)
