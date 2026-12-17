"""Fast unit and smoke tests for PINNTrainer and TrainConfig."""

from __future__ import annotations

from pathlib import Path

import pytest

from pinnbench.train import TrainConfig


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
