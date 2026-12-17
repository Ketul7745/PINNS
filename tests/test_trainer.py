"""Fast unit and smoke tests for PINNTrainer and TrainConfig."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pinnbench.data import sample_domain, sample_ic_bc_1d
from pinnbench.models import PINNMLP
from pinnbench.physics import Burgers1D
from pinnbench.train import PINNTrainer, TrainConfig, TrainResult
from pinnbench.utils import set_seed


def test_train_config_defaults_and_from_yaml(tmp_path: Path) -> None:
    cfg = TrainConfig()
    assert cfg.adam_steps >= 0
    assert cfg.adam_lr > 0
    assert cfg.lbfgs_max_iter >= 0
    assert cfg.w_pde == 1.0
    assert cfg.w_ic == 1.0
    assert cfg.w_bc == 1.0

    yaml_file = tmp_path / "cfg.yaml"
    yaml_file.write_text(
        "adam_steps: 25\n"
        "adam_lr: 0.005\n"
        "lbfgs_max_iter: 10\n"
        "w_pde: 0.5\n"
        "lbfgs_float64: true\n"
        "seed: 7\n"
    )
    loaded = TrainConfig.from_yaml(yaml_file)
    assert loaded.adam_steps == 25
    assert loaded.adam_lr == pytest.approx(0.005)
    assert loaded.lbfgs_max_iter == 10
    assert loaded.w_pde == pytest.approx(0.5)
    assert loaded.lbfgs_float64 is True
    assert loaded.seed == 7


def test_train_config_validation_errors() -> None:
    with pytest.raises(ValueError, match="adam_steps"):
        TrainConfig(adam_steps=-1)

    with pytest.raises(ValueError, match="adam_lr"):
        TrainConfig(adam_lr=0.0)

    with pytest.raises(ValueError, match="lbfgs_max_iter"):
        TrainConfig(lbfgs_max_iter=-5)


def _make_tiny_burgers_problem(seed: int = 42):
    set_seed(seed)
    pde = Burgers1D()
    lb, ub = pde.domain_bounds
    model = PINNMLP(
        in_dim=2,
        out_dim=1,
        hidden_dim=12,
        num_hidden_layers=2,
        lb=lb,
        ub=ub,
    )
    colloc = sample_domain(64, lb, ub, method="lhs", seed=seed)
    ic_coords, bc_coords = sample_ic_bc_1d(16, 16, seed=seed)
    ic_targets = pde.initial_condition(ic_coords[:, 0:1])
    bc_targets = pde.boundary_condition(bc_coords[:, 1:2])
    return model, pde, colloc, ic_coords, ic_targets, bc_coords, bc_targets


def test_trainer_smoke_loss_decreases_and_is_finite() -> None:
    """Fast CI smoke test: tiny Burgers' run decreases loss with finite values."""
    model, pde, colloc, ic_coords, ic_targets, bc_coords, bc_targets = _make_tiny_burgers_problem()
    cfg = TrainConfig(
        adam_steps=20,
        adam_lr=1e-2,
        lbfgs_max_iter=10,
        lbfgs_float64=True,
        log_every=5,
        seed=42,
    )
    trainer = PINNTrainer(model=model, pde=pde, config=cfg)
    result = trainer.fit(
        collocation_coords=colloc,
        ic_coords=ic_coords,
        ic_targets=ic_targets,
        bc_coords=bc_coords,
        bc_targets=bc_targets,
    )

    assert isinstance(result, TrainResult)
    assert len(result.history) > 0
    assert {"step", "loss_total", "loss_pde", "loss_ic", "loss_bc"}.issubset(
        result.history[0].keys()
    )

    initial_loss = result.history[0]["loss_total"]
    assert math.isfinite(initial_loss)
    assert math.isfinite(result.adam_final_loss)
    assert math.isfinite(result.lbfgs_final_loss)
    assert result.wall_time_s > 0.0
    assert result.adam_final_loss < initial_loss
    assert result.lbfgs_final_loss <= result.adam_final_loss + 1e-6


def test_trainer_identical_seed_gives_identical_initial_loss() -> None:
    """Reproducibility check (§1.5.F): identical seeds must match initial loss."""
    cfg = TrainConfig(adam_steps=5, lbfgs_max_iter=0, log_every=1, seed=123)

    m1, pde1, c1, ic1, ict1, bc1, bct1 = _make_tiny_burgers_problem(seed=123)
    r1 = PINNTrainer(m1, pde1, cfg).fit(c1, ic1, ict1, bc1, bct1)

    m2, pde2, c2, ic2, ict2, bc2, bct2 = _make_tiny_burgers_problem(seed=123)
    r2 = PINNTrainer(m2, pde2, cfg).fit(c2, ic2, ict2, bc2, bct2)

    assert r1.history[0]["loss_total"] == pytest.approx(r2.history[0]["loss_total"], rel=1e-7)


def test_trainer_zero_pde_weight_ablation_mode() -> None:
    """Ablation baseline (§1.5.E): w_pde=0.0 trains purely on IC/BC data."""
    model, pde, colloc, ic_coords, ic_targets, bc_coords, bc_targets = _make_tiny_burgers_problem()
    cfg = TrainConfig(adam_steps=10, lbfgs_max_iter=0, w_pde=0.0, log_every=5, seed=42)
    result = PINNTrainer(model, pde, cfg).fit(colloc, ic_coords, ic_targets, bc_coords, bc_targets)

    assert result.history[-1]["loss_total"] < result.history[0]["loss_total"]
    assert math.isfinite(result.adam_final_loss)
