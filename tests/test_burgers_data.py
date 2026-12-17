"""Unit tests for Burgers' reference solution loader and temporal splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io
import torch

from pinnbench.data import BurgersDataset, load_burgers_mat


def _write_synthetic_burgers_mat(path: Path, nx: int = 8, nt: int = 5) -> Path:
    """Create a small synthetic .mat file matching Raissi's burgers_shock.mat layout."""
    x = np.linspace(-1.0, 1.0, nx).reshape(-1, 1)
    t = np.linspace(0.0, 1.0, nt).reshape(-1, 1)
    # u(x_i, t_j) = x_i + 10 * t_j so every (x, t) entry is uniquely identifiable
    usol = x + 10.0 * t.T  # shape (nx, nt)
    scipy.io.savemat(path, {"x": x, "t": t, "usol": usol})
    return path


def test_load_burgers_mat_shapes_dtype_and_alignment(tmp_path: Path) -> None:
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
    with pytest.raises(FileNotFoundError):
        load_burgers_mat(tmp_path / "does_not_exist.mat")

    bad_mat = tmp_path / "bad.mat"
    scipy.io.savemat(bad_mat, {"x": np.zeros((4, 1)), "t": np.zeros((3, 1))})
    with pytest.raises(ValueError, match="usol"):
        load_burgers_mat(bad_mat)
