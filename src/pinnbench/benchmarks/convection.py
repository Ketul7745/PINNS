"""End-to-end 1D Convection equation reproduction runner (PINNsFormer, ICLR 2024)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
import yaml

from pinnbench.data import make_pseudo_sequence, sample_domain
from pinnbench.eval import compute_all_metrics
from pinnbench.models import PINNMLP, PINNsFormer
from pinnbench.physics import Convection1D
from pinnbench.train import PINNTrainer, TrainConfig
from pinnbench.utils import set_seed

DEFAULT_CONVECTION_CONFIG: dict[str, dict[str, Any]] = {
    "pde": {
        "beta": 50.0,
    },
    "model": {
        "backbone": "pinnsformer",
        "d_model": 32,
        "num_heads": 2,
        "num_layers": 1,
        "d_ff": 256,
        "d_hidden": 512,
        "num_step": 5,
        "step": 1e-4,
        "hidden_dim": 50,
        "num_hidden_layers": 4,
        "activation": "tanh",
    },
    "data": {
        "n_ic": 101,
        "n_bc": 101,
        "n_colloc": 2500,
        "sampling_method": "lhs",
        "n_eval_x": 101,
        "n_eval_t": 101,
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
    """Load YAML experiment config merged over PINNsFormer ICLR 2024 defaults."""
    cfg: dict[str, dict[str, Any]] = {
        section: dict(values) for section, values in DEFAULT_CONVECTION_CONFIG.items()
    }
    if config_path is None:
        default_yaml = Path("configs/convection_pinnsformer.yaml")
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


def _append_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_convection_reproduction(
    config_path: str | Path | None = None,
    *,
    seed: int | None = None,
    device: str | torch.device | None = None,
    output_csv: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, float]:
    """Run the 1D Convection reproduction (MLP or PINNsFormer) and return metrics."""
    cfg = _load_experiment_config(config_path)
    if seed is not None:
        cfg["train"]["seed"] = seed
    if verbose:
        cfg["train"]["verbose"] = True

    train_cfg = TrainConfig(**cfg["train"])
    set_seed(train_cfg.seed)

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )

    backbone = str(cfg["model"]["backbone"]).lower()
    if backbone not in ("mlp", "pinnsformer"):
        raise ValueError(f"Unsupported backbone '{backbone}'. Expected 'mlp' or 'pinnsformer'.")

    if train_cfg.verbose:
        print(
            f"Running 1D Convection reproduction (backbone={backbone}) on device={dev}, "
            f"seed={train_cfg.seed}, N_f={cfg['data']['n_colloc']}",
            flush=True,
        )

    pde = Convection1D(beta=float(cfg["pde"]["beta"]))
    lb, ub = pde.domain_bounds

    n_ic = int(cfg["data"]["n_ic"])
    n_bc = int(cfg["data"]["n_bc"])

    colloc = sample_domain(
        int(cfg["data"]["n_colloc"]),
        lb,
        ub,
        method=str(cfg["data"]["sampling_method"]),
        seed=train_cfg.seed,
    ).to(dev)

    # Build IC points along t = 0 and paired periodic BC points along x = 0 and x = 2*pi.
    # Crucially, bc_left and bc_right MUST share the exact same timestamps t_bc so the
    # periodic loss enforces u(0, t_i) == u(2*pi, t_i) at matching times.
    x_ic = torch.linspace(lb[0], ub[0], n_ic, device=dev).unsqueeze(1)
    ic_coords = torch.cat([x_ic, torch.zeros_like(x_ic)], dim=-1)
    ic_targets = pde.initial_condition(x_ic)

    t_bc = torch.linspace(lb[1], ub[1], n_bc, device=dev).unsqueeze(1)
    bc_left = torch.cat([torch.full_like(t_bc, lb[0]), t_bc], dim=-1)
    bc_right = torch.cat([torch.full_like(t_bc, ub[0]), t_bc], dim=-1)

    num_step = int(cfg["model"].get("num_step", 5))
    step = float(cfg["model"].get("step", 1e-4))

    model: torch.nn.Module
    if backbone == "mlp":
        model = PINNMLP(
            in_dim=2,
            out_dim=1,
            hidden_dim=int(cfg["model"]["hidden_dim"]),
            num_hidden_layers=int(cfg["model"]["num_hidden_layers"]),
            activation=str(cfg["model"]["activation"]),
            lb=lb,
            ub=ub,
        ).to(dev)
    else:
        model = PINNsFormer(
            in_dim=2,
            out_dim=1,
            d_model=int(cfg["model"]["d_model"]),
            num_heads=int(cfg["model"]["num_heads"]),
            num_layers=int(cfg["model"]["num_layers"]),
            d_ff=int(cfg["model"]["d_ff"]),
            d_hidden=int(cfg["model"]["d_hidden"]),
            lb=lb,
            ub=ub,
        ).to(dev)
        # Expand all training coordinate sets from (N, 2) -> (N, num_step, 2) for attention.
        colloc = make_pseudo_sequence(colloc, num_step=num_step, step=step)
        ic_coords = make_pseudo_sequence(ic_coords, num_step=num_step, step=step)
        bc_left = make_pseudo_sequence(bc_left, num_step=num_step, step=step)
        bc_right = make_pseudo_sequence(bc_right, num_step=num_step, step=step)

    trainer = PINNTrainer(model=model, pde=pde, config=train_cfg)
    result = trainer.fit(
        collocation_coords=colloc,
        ic_coords=ic_coords,
        ic_targets=ic_targets,
        bc_coords=bc_left,
        bc_right_coords=bc_right,
    )

    # Evaluate on a held-out uniform (n_eval_x x n_eval_t) meshgrid against the exact wave.
    eval_dtype = (
        torch.float64
        if (train_cfg.lbfgs_max_iter > 0 and train_cfg.lbfgs_float64)
        else torch.float32
    )
    n_eval_x = int(cfg["data"]["n_eval_x"])
    n_eval_t = int(cfg["data"]["n_eval_t"])
    x_grid = torch.linspace(lb[0], ub[0], n_eval_x, dtype=eval_dtype)
    t_grid = torch.linspace(lb[1], ub[1], n_eval_t, dtype=eval_dtype)
    xx, tt = torch.meshgrid(x_grid, t_grid, indexing="ij")
    eval_coords = torch.stack([xx.reshape(-1), tt.reshape(-1)], dim=-1)
    u_true = pde.exact_solution(eval_coords)

    model.eval()
    with torch.no_grad():
        eval_in = eval_coords.to(dev)
        if backbone == "pinnsformer":
            # Read step 0 ([:, 0, :]) because index 0 holds the exact query coordinate (x, t).
            eval_in = make_pseudo_sequence(eval_in, num_step=num_step, step=step)
            preds = model(eval_in)[:, 0, :]
        else:
            preds = model(eval_in)
    metrics = compute_all_metrics(preds.cpu(), u_true)

    summary: dict[str, float] = {
        **metrics,
        "adam_final_loss": result.adam_final_loss,
        "lbfgs_final_loss": result.lbfgs_final_loss,
        "wall_time_s": result.wall_time_s,
    }

    if output_csv is not None:
        row: dict[str, Any] = {
            "experiment": pde.name,
            "backbone": backbone,
            "seed": train_cfg.seed,
            "device": str(dev),
            "beta": pde.beta,
            "n_colloc": cfg["data"]["n_colloc"],
            "sampling_method": cfg["data"]["sampling_method"],
            "w_pde": train_cfg.w_pde,
            **summary,
        }
        _append_csv_row(Path(output_csv), row)

    return summary
