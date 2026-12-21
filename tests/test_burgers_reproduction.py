"""End-to-end tests for the 1D Burgers' equation reproduction (Raissi et al., 2019)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import yaml

from pinnbench.benchmarks import run_burgers_reproduction


def _write_tiny_burgers_mat(path: Path) -> Path:
    """Create a tiny offline .mat file so the CI smoke test needs no network access."""
    x = np.linspace(-1.0, 1.0, 16).reshape(-1, 1)
    t = np.linspace(0.0, 1.0, 8).reshape(-1, 1)
    usol = -np.sin(np.pi * x) * np.exp(-t.T)
    scipy.io.savemat(path, {"x": x, "t": t, "usol": usol})
    return path


def test_burgers_reproduction_pipeline_smoke_and_csv_logging(tmp_path: Path) -> None:
    """Fast CI smoke test for the full config -> train -> eval -> CSV pipeline."""
    mat_path = _write_tiny_burgers_mat(tmp_path / "burgers_shock.mat")
    cfg_path = tmp_path / "tiny_burgers.yaml"
    csv_path = tmp_path / "results.csv"

    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {"hidden_dim": 8, "num_hidden_layers": 2, "activation": "tanh"},
                "data": {"n_ic": 16, "n_bc": 16, "n_colloc": 32, "sampling_method": "lhs"},
                "train": {
                    "adam_steps": 5,
                    "adam_lr": 0.01,
                    "lbfgs_max_iter": 2,
                    "w_pde": 1.0,
                    "w_ic": 1.0,
                    "w_bc": 1.0,
                    "lbfgs_float64": True,
                    "log_every": 5,
                    "seed": 42,
                },
            }
        ),
        encoding="utf-8",
    )

    summary = run_burgers_reproduction(
        config_path=cfg_path,
        data_path=mat_path,
        output_csv=csv_path,
    )

    for key in (
        "relative_l2",
        "l_inf",
        "rrmse",
        "rmae",
        "adam_final_loss",
        "lbfgs_final_loss",
        "wall_time_s",
    ):
        assert key in summary
        assert math.isfinite(summary[key])

    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["experiment"] == "burgers_1d"
    assert int(rows[0]["seed"]) == 42


@pytest.mark.slow
def test_burgers_reproduction_hits_raissi_target() -> None:
    """Full Raissi et al. (2019) Appendix A.1 reproduction pass/fail gate.

    Paper reports relative L2 = 6.7e-4; independent PyTorch reproductions
    typically land in the high 1e-4 to low 1e-3 band.
    """
    summary = run_burgers_reproduction(seed=42)
    assert summary["relative_l2"] < 5e-3
