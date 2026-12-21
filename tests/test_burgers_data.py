"""Unit tests for Burgers' reference solution loader and temporal splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io
import torch

from pinnbench.data import BurgersDataset, ensure_burgers_mat, load_burgers_mat


def _write_synthetic_burgers_mat(path: Path, nx: int = 8, nt: int = 5) -> Path:
    """Create a small synthetic .mat file matching Raissi's burgers_shock.mat layout."""
    x = np.linspace(-1.0, 1.0, nx).reshape(-1, 1)
    t = np.linspace(0.0, 1.0, nt).reshape(-1, 1)
    # u(x_i, t_j) = x_i + 10 * t_j so every (x, t) entry is uniquely identifiable
    usol = x + 10.0 * t.T  # shape (nx, nt)
    scipy.io.savemat(path, {"x": x, "t": t, "usol": usol})
    return path


def test_load_burgers_mat_shapes_dtype_and_alignment(tmp_path: Path) -> None:
    """Verify .mat loading shapes, dtype casting, and indexing='ij' coords/values alignment."""
    mat_path = _write_synthetic_burgers_mat(tmp_path / "burgers.mat", nx=8, nt=5)
    ds = load_burgers_mat(mat_path, dtype=torch.float64)

    assert isinstance(ds, BurgersDataset)
    assert ds.x.shape == (8, 1)
    assert ds.t.shape == (5, 1)
    assert ds.u.shape == (8, 5)
    assert ds.u.dtype == torch.float64

    # Flattened (coords, values) must align row-for-row: u == x + 10 * t
    coords = ds.coords
    values = ds.values
    assert coords.shape == (40, 2)
    assert values.shape == (40, 1)
    expected = coords[:, 0:1] + 10.0 * coords[:, 1:2]
    assert torch.allclose(values, expected, atol=1e-12)


def test_load_burgers_mat_missing_file_or_keys(tmp_path: Path) -> None:
    """Fail loudly if the .mat file is absent or missing required key 'usol'."""
    with pytest.raises(FileNotFoundError):
        load_burgers_mat(tmp_path / "does_not_exist.mat")

    bad_mat = tmp_path / "bad.mat"
    scipy.io.savemat(bad_mat, {"x": np.zeros((4, 1)), "t": np.zeros((3, 1))})
    with pytest.raises(ValueError, match="usol"):
        load_burgers_mat(bad_mat)


def test_split_by_time_prevents_temporal_leakage(tmp_path: Path) -> None:
    """Train split holds only t <= t_cut and val split holds strictly future t > t_cut."""
    mat_path = _write_synthetic_burgers_mat(tmp_path / "burgers.mat", nx=8, nt=5)
    # t grid is [0.0, 0.25, 0.5, 0.75, 1.0]
    ds = load_burgers_mat(mat_path, dtype=torch.float64)

    (train_x, train_u), (val_x, val_u) = ds.split_by_time(t_cut=0.5)

    # t <= 0.5 -> 3 time steps * 8 x points = 24
    # t >  0.5 -> 2 time steps * 8 x points = 16
    assert train_x.shape == (24, 2)
    assert train_u.shape == (24, 1)
    assert val_x.shape == (16, 2)
    assert val_u.shape == (16, 1)

    assert (train_x[:, 1] <= 0.5).all()
    assert (val_x[:, 1] > 0.5).all()

    # Alignment preserved on both splits
    assert torch.allclose(train_u, train_x[:, 0:1] + 10.0 * train_x[:, 1:2], atol=1e-12)
    assert torch.allclose(val_u, val_x[:, 0:1] + 10.0 * val_x[:, 1:2], atol=1e-12)


def test_split_by_time_invalid_cutoff_raises(tmp_path: Path) -> None:
    """Reject endpoint cutoffs (t_min or t_max) that would produce an empty/degenerate split."""
    mat_path = _write_synthetic_burgers_mat(tmp_path / "burgers.mat", nx=8, nt=5)
    ds = load_burgers_mat(mat_path)

    with pytest.raises(ValueError, match="t_cut"):
        ds.split_by_time(t_cut=0.0)

    with pytest.raises(ValueError, match="t_cut"):
        ds.split_by_time(t_cut=1.0)


def test_ensure_burgers_mat_returns_existing_file_without_downloading(tmp_path: Path) -> None:
    """Cached .mat path returns immediately without touching the network (offline CI safe)."""
    existing = _write_synthetic_burgers_mat(tmp_path / "burgers_shock.mat")
    result = ensure_burgers_mat(existing, url="http://invalid.example/should_not_be_called")
    assert result == existing
