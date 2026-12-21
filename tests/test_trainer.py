"""Fast unit and smoke tests for PINNTrainer and TrainConfig."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from pinnbench.data import make_pseudo_sequence, sample_domain, sample_ic_bc_1d
from pinnbench.models import PINNMLP, PINNsFormer
from pinnbench.physics import Burgers1D, Convection1D
from pinnbench.train import PINNTrainer, TrainConfig, TrainResult
from pinnbench.utils import set_seed


def test_train_config_defaults_and_from_yaml(tmp_path: Path) -> None:
    """Verify sensible TrainConfig defaults and YAML round-trip loading."""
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
    """Reject negative step budgets and non-positive learning rates."""
    with pytest.raises(ValueError, match="adam_steps"):
        TrainConfig(adam_steps=-1)

    with pytest.raises(ValueError, match="adam_lr"):
        TrainConfig(adam_lr=0.0)

    with pytest.raises(ValueError, match="lbfgs_max_iter"):
        TrainConfig(lbfgs_max_iter=-5)


def _make_tiny_burgers_problem(seed: int = 42):
    """Build a small deterministic Burgers' setup for fast (<1s) CI trainer tests."""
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


def _make_tiny_convection_data(seed: int = 42):
    """Build a small 1D Convection dataset with paired periodic walls (x=0 and x=2*pi)."""
    pde = Convection1D(beta=50.0)
    lb, ub = pde.domain_bounds
    colloc = sample_domain(32, lb, ub, method="lhs", seed=seed)

    set_seed(seed)
    x_ic = torch.linspace(lb[0], ub[0], 16).unsqueeze(1)
    ic_coords = torch.cat([x_ic, torch.zeros_like(x_ic)], dim=-1)
    ic_targets = pde.initial_condition(x_ic)

    # Left and right boundaries share identical timestamps t_bc for periodic loss u(0,t)==u(2pi,t).
    t_bc = torch.linspace(lb[1], ub[1], 16).unsqueeze(1)
    bc_left = torch.cat([torch.full_like(t_bc, lb[0]), t_bc], dim=-1)
    bc_right = torch.cat([torch.full_like(t_bc, ub[0]), t_bc], dim=-1)
    return pde, colloc, ic_coords, ic_targets, bc_left, bc_right


def test_trainer_periodic_bc_with_mlp_on_convection() -> None:
    """PINNTrainer supports periodic BCs u(x_min, t) == u(x_max, t) on 2D MLP inputs."""
    pde, colloc, ic_coords, ic_targets, bc_left, bc_right = _make_tiny_convection_data()
    lb, ub = pde.domain_bounds
    set_seed(42)
    model = PINNMLP(in_dim=2, out_dim=1, hidden_dim=12, num_hidden_layers=2, lb=lb, ub=ub)

    cfg = TrainConfig(adam_steps=15, adam_lr=1e-2, lbfgs_max_iter=5, log_every=5, seed=42)
    result = PINNTrainer(model, pde, cfg).fit(
        collocation_coords=colloc,
        ic_coords=ic_coords,
        ic_targets=ic_targets,
        bc_coords=bc_left,
        bc_right_coords=bc_right,
    )

    assert math.isfinite(result.adam_final_loss)
    assert math.isfinite(result.lbfgs_final_loss)
    assert result.adam_final_loss < result.history[0]["loss_total"]


def test_trainer_periodic_bc_and_3d_sequences_with_pinnsformer() -> None:
    """PINNTrainer supports 3D (N, k, 2) PINNsFormer sequences with IC[:, 0, :] and periodic BCs."""
    pde, colloc, ic_coords, ic_targets, bc_left, bc_right = _make_tiny_convection_data()
    lb, ub = pde.domain_bounds
    set_seed(42)
    model = PINNsFormer(
        in_dim=2,
        out_dim=1,
        d_model=16,
        num_heads=2,
        num_layers=1,
        d_ff=32,
        d_hidden=32,
        lb=lb,
        ub=ub,
    )

    colloc_seq = make_pseudo_sequence(colloc, num_step=5, step=1e-4)
    ic_seq = make_pseudo_sequence(ic_coords, num_step=5, step=1e-4)
    bc_left_seq = make_pseudo_sequence(bc_left, num_step=5, step=1e-4)
    bc_right_seq = make_pseudo_sequence(bc_right, num_step=5, step=1e-4)

    cfg = TrainConfig(
        adam_steps=10,
        adam_lr=1e-2,
        lbfgs_max_iter=5,
        lbfgs_float64=False,
        log_every=5,
        seed=42,
    )
    result = PINNTrainer(model, pde, cfg).fit(
        collocation_coords=colloc_seq,
        ic_coords=ic_seq,
        ic_targets=ic_targets,
        bc_coords=bc_left_seq,
        bc_right_coords=bc_right_seq,
    )

    assert math.isfinite(result.adam_final_loss)
    assert math.isfinite(result.lbfgs_final_loss)
    assert result.adam_final_loss < result.history[0]["loss_total"]


def test_trainer_bc_validation_errors() -> None:
    """Exactly one of bc_targets (Dirichlet) or bc_right_coords (periodic) must be provided."""
    pde, colloc, ic_coords, ic_targets, bc_left, bc_right = _make_tiny_convection_data()
    model = PINNMLP(in_dim=2, out_dim=1, hidden_dim=8, num_hidden_layers=1)
    trainer = PINNTrainer(model, pde, TrainConfig(adam_steps=1, lbfgs_max_iter=0))

    with pytest.raises(ValueError, match="bc_targets|bc_right_coords"):
        trainer.fit(colloc, ic_coords, ic_targets, bc_left)

    with pytest.raises(ValueError, match="bc_targets|bc_right_coords"):
        trainer.fit(
            colloc,
            ic_coords,
            ic_targets,
            bc_left,
            bc_targets=torch.zeros(16, 1),
            bc_right_coords=bc_right,
        )
