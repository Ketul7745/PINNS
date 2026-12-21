"""End-to-end 1D Burgers' equation reproduction runner (Raissi et al., 2019)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
import yaml

from pinnbench.data import ensure_burgers_mat, load_burgers_mat, sample_domain, sample_ic_bc_1d
from pinnbench.eval import compute_all_metrics
from pinnbench.models import PINNMLP
from pinnbench.physics import Burgers1D
from pinnbench.train import PINNTrainer, TrainConfig
from pinnbench.utils import set_seed

DEFAULT_BURGERS_CONFIG: dict[str, dict[str, Any]] = {
    "model": {
        "hidden_dim": 20,
        "num_hidden_layers": 8,
        "activation": "tanh",
    },
    "data": {
        "n_ic": 50,
        "n_bc": 50,
        "n_colloc": 10000,
        "sampling_method": "lhs",
    },
    "train": {
        "adam_steps": 2000,
        "adam_lr": 1e-3,
        "lbfgs_max_iter": 5000,
        "w_pde": 1.0,
        "w_ic": 1.0,
        "w_bc": 1.0,
        "lbfgs_float64": True,
        "log_every": 500,
        "seed": 42,
    },
}


def _load_experiment_config(config_path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load YAML experiment config merged over Raissi et al. defaults."""
    cfg: dict[str, dict[str, Any]] = {
        section: dict(values) for section, values in DEFAULT_BURGERS_CONFIG.items()
    }
    if config_path is None:
        default_yaml = Path("configs/burgers_mlp.yaml")
        if default_yaml.exists():
            config_path = default_yaml
        else:
            return cfg

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}

    for section in ("model", "data", "train"):
        if section in loaded:
            cfg[section].update(loaded[section])
    return cfg


def _append_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
    """Append a single benchmark run dictionary to a CSV file (creating header once)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_burgers_reproduction(
    config_path: str | Path | None = None,
    *,
    seed: int | None = None,
    device: str | torch.device | None = None,
    data_path: str | Path = "data/raw/burgers_shock.mat",
    output_csv: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, float]:
    """Run the 1D Burgers' PINN reproduction end-to-end and return held-out metrics.

    Pipeline:
        1. Load YAML config merged over Raissi et al. (2019) Appendix A.1 defaults.
        2. Seed RNGs, build ``PINNMLP`` with ``DomainScaler``, sample LHS interior
           and uniform IC/BC coordinates.
        3. Train via ``PINNTrainer`` (Adam warmup -> optional float64 L-BFGS polish).
        4. Evaluate against the full 25,600-point spectral grid in ``burgers_shock.mat``
           and optionally append a run record to ``output_csv``.

    Args:
        config_path: Optional YAML config overriding ``DEFAULT_BURGERS_CONFIG``.
        seed: Optional seed override (takes precedence over YAML).
        device: Optional torch device (auto-selects CUDA if available).
        data_path: Local cache path for ``burgers_shock.mat``.
        output_csv: Optional CSV path to append run metrics and hyperparameters.
        verbose: If True, print live Adam and L-BFGS progress.

    Returns:
        Dict containing ``relative_l2``, ``l_inf``, ``rrmse``, ``rmae``,
        ``adam_final_loss``, ``lbfgs_final_loss``, and ``wall_time_s``.
    """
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

    pde = Burgers1D()
    lb, ub = pde.domain_bounds

    model = PINNMLP(
        in_dim=2,
        out_dim=1,
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        num_hidden_layers=int(cfg["model"]["num_hidden_layers"]),
        activation=str(cfg["model"]["activation"]),
        lb=lb,
        ub=ub,
    ).to(dev)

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

    trainer = PINNTrainer(model=model, pde=pde, config=train_cfg)
    result = trainer.fit(colloc, ic_coords, ic_targets, bc_coords, bc_targets)

    # Match evaluation tensor dtype to whatever dtype the trained model finished in
    eval_dtype = (
        torch.float64
        if (train_cfg.lbfgs_max_iter > 0 and train_cfg.lbfgs_float64)
        else torch.float32
    )
    mat_path = ensure_burgers_mat(data_path)
    dataset = load_burgers_mat(mat_path, dtype=eval_dtype)

    model.eval()
    with torch.no_grad():
        preds = model(dataset.coords.to(dev))
    metrics = compute_all_metrics(preds.cpu(), dataset.values)

    summary: dict[str, float] = {
        **metrics,
        "adam_final_loss": result.adam_final_loss,
        "lbfgs_final_loss": result.lbfgs_final_loss,
        "wall_time_s": result.wall_time_s,
    }

    if output_csv is not None:
        row: dict[str, Any] = {
            "experiment": pde.name,
            "seed": train_cfg.seed,
            "device": str(dev),
            "hidden_dim": cfg["model"]["hidden_dim"],
            "num_hidden_layers": cfg["model"]["num_hidden_layers"],
            "n_colloc": cfg["data"]["n_colloc"],
            "sampling_method": cfg["data"]["sampling_method"],
            "w_pde": train_cfg.w_pde,
            **summary,
        }
        _append_csv_row(Path(output_csv), row)

    return summary
