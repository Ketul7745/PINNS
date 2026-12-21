from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
import yaml

from pinnbench.eval import compute_all_metrics
from pinnbench.models import PINNMLP, pinnsformer
from pinnbench.physics import Burgers1D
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
