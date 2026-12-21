from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
import yaml

from pinnbench.data import sample_domain, sample_ic_bc_1d
from pinnbench.eval import compute_all_metrics
from pinnbench.models import PINNMLP, pinnsformer
from pinnbench.physics import Convection1D
from pinnbench.train import PINNTrainer, TrainConfig
from pinnbench.utils import set_seed

DEFAULT_CONVECTION_CONFIG: dict[str, dict[str, Any]] = {
    "pde":{
        'beta': 50.0
    },

    "model": {
        "backbone": 'pinnsformer',
        'd_model': 32,
        'num_heads': 2,
        'num_layers': 1,
        'd_ff': 256,
        'd_hidden': 512,
        'num_step': 5,
        'step': 1e-4,
    },
    "data": {
        "n_ic": 101,
        "n_bc": 101,
        "n_colloc": 2500,
        "sampling_method": "lhs",
        'n_eval_x' : 101,
        'n_eval_t': 101,
    },
    "train": {
        "adam_steps": 500,
        "adam_lr": 1e-3,
        "lbfgs_max_iter": 1000,
        "w_pde": 1.0,
        "w_ic": 1.0,
        "w_bc": 1.0,
        "lbfgs_float64": False,
        "log_every": 100,
        "seed": 42,
    },
}

def _load_experiment_config(config_path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load YAML experiment config merged over Raissi et al. defaults."""
    cfg: dict[str, dict[str, Any]] = {
        section: dict(values) for section, values in DEFAULT_CONVECTION_CONFIG.items()
    }
    if config_path is None:
        default_yaml = Path("configs/convection_mlp.yaml")
        if default_yaml.exists():
            config_path = default_yaml
        else:
            return cfg

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}

    for section in ("pde", "model", "data", "train"):
        if section in loaded:
            cfg[section].update(loaded[section])
    return cfg

def run_convection_reproduction(
    config_path: str | Path | None = None,
    *,
    seed: int | None = None,
    device: str | None = None,
    output_csv: str |None = None,
    verbose: bool = False,
) -> dict[str, float]:
    
    cfg = _load_experiment_config(config_path)

    if seed is not None:
            cfg["train"]["seed"] = seed
    if verbose:
            cfg["train"]["verbose"] = True

    train_cfg = TrainConfig(**cfg["train"])
    set_seed(train_cfg.seed)

    if device is None:
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
            dev = torch.device(device)

    if train_cfg.verbose:
            print(
                f"Running Burgers' reproduction on device={dev}, seed={train_cfg.seed}, "
                f"N_f={cfg['data']['n_colloc']}",
                flush=True,
            )

    

    pde = Convection1D(beta = cfg['pde']['beta'])
    lb, ub = pde.domain_bounds

    colloc = sample_domain(
            int(cfg["data"]["n_colloc"]),
            lb,
            ub,
            method=str(cfg["data"]["sampling_method"]),
            seed=train_cfg.seed,
        ).to(dev)

    ic_coords, bc_coords = sample_ic_bc_1d(
            int(cfg["data"]["n_ic"]),
            int(cfg["data"]["n_bc"]),
            x_bounds=(lb[0], ub[0]),
            t_bounds=(lb[1], ub[1]),
            seed=train_cfg.seed,
        )
    ic_coords = ic_coords.to(dev)
    bc_coords = bc_coords.to(dev)
    ic_targets = pde.initial_condition(ic_coords[:, 0:1])
    bc_targets = pde.boundary_condition(bc_coords[:, 1:2])
