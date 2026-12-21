"""End-to-end tests for the 1D Convection reproduction (PINNsFormer, ICLR 2024).

Separates fast CI smoke tests (both MLP and PINNsFormer backbones, tiny config, CSV output)
from the ``@pytest.mark.slow`` full-scale pass/fail verification gate against the paper.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
import yaml

from pinnbench.benchmarks import run_convection_reproduction


@pytest.mark.parametrize("backbone", ["mlp", "pinnsformer"])
def test_convection_reproduction_pipeline_smoke_and_csv_logging(
    tmp_path: Path, backbone: str
) -> None:
    """Fast CI smoke test for the full config -> train -> eval -> CSV pipeline.

    Runs a tiny model for a few Adam + L-BFGS steps on both ``mlp`` and ``pinnsformer``
    to ensure the unified runner, metric keys, and CSV logger stay healthy on every push.
    """
    cfg_path = tmp_path / f"tiny_convection_{backbone}.yaml"
    csv_path = tmp_path / "results.csv"

    if backbone == "mlp":
        model_cfg = {
            "backbone": "mlp",
            "hidden_dim": 8,
            "num_hidden_layers": 2,
            "activation": "tanh",
        }
    else:
        model_cfg = {
            "backbone": "pinnsformer",
            "d_model": 16,
            "num_heads": 2,
            "num_layers": 1,
            "d_ff": 32,
            "d_hidden": 32,
            "num_step": 5,
            "step": 1e-4,
        }

    cfg_path.write_text(
        yaml.safe_dump(
            {
                "pde": {"beta": 50.0},
                "model": model_cfg,
                "data": {
                    "n_ic": 16,
                    "n_bc": 16,
                    "n_colloc": 32,
                    "sampling_method": "lhs",
                    "n_eval_x": 16,
                    "n_eval_t": 16,
                },
                "train": {
                    "adam_steps": 5,
                    "adam_lr": 0.01,
                    "lbfgs_max_iter": 2,
                    "w_pde": 1.0,
                    "w_ic": 1.0,
                    "w_bc": 1.0,
                    "lbfgs_float64": False,
                    "log_every": 5,
                    "seed": 42,
                },
            }
        ),
        encoding="utf-8",
    )

    summary = run_convection_reproduction(
        config_path=cfg_path,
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
    assert rows[0]["experiment"] == "convection_1d"
    assert rows[0]["backbone"] == backbone
    assert int(rows[0]["seed"]) == 42


def test_convection_reproduction_rejects_unknown_backbone(tmp_path: Path) -> None:
    """Verify unsupported backbone names fail fast with a clear ValueError."""
    cfg_path = tmp_path / "bad_backbone.yaml"
    cfg_path.write_text(yaml.safe_dump({"model": {"backbone": "cnn"}}), encoding="utf-8")

    with pytest.raises(ValueError, match="backbone"):
        run_convection_reproduction(config_path=cfg_path)


@pytest.mark.slow
def test_convection_pinnsformer_hits_iclr2024_target() -> None:
    """Full PINNsFormer (ICLR 2024) 1D Convection reproduction pass/fail gate.

    Paper reports rRMSE = 0.027 for PINNsFormer vs. 0.840 for vanilla MLP-PINN.
    """
    summary = run_convection_reproduction(seed=42)
    assert summary["rrmse"] < 0.10
