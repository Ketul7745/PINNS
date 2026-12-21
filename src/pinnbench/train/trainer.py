from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml
from torch import nn

from pinnbench.physics.base import PDE


@dataclass
class TrainConfig:
    adam_steps: int = 1000
    adam_lr: float = 1e-3
    lbfgs_max_iter: int = 5000
    w_pde: float = 1.0
    w_ic: float = 1.0
    w_bc: float = 1.0
    lbfgs_float64: bool = True
    log_every: int = 100
    seed: int = 42
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.adam_steps < 0:
            raise ValueError("adam_steps must be non-negative.")

        if self.adam_lr <= 0:
            raise ValueError("adam_lr must be strictly positive.")

        if self.lbfgs_max_iter < 0:
            raise ValueError("lbfgs_max_iter must be non-negative.")

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"The specified file does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        return cls(**data)


@dataclass
class TrainResult:
    history: list[dict[str, float]]
    adam_final_loss: float
    lbfgs_final_loss: float
    wall_time_s: float


class PINNTrainer:
    def __init__(self, model: nn.Module, pde: PDE, config: TrainConfig | None = None) -> None:
        self.model = model
        self.pde = pde
        self.config = config if config is not None else TrainConfig()

    def _compute_losses(
        self,
        collocation_coords: torch.Tensor,
        ic_coords: torch.Tensor,
        ic_targets: torch.Tensor,
        bc_coords: torch.Tensor,
        bc_targets: torch.Tensor | None = None,
        *,
        bc_right_coords: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        u_ic = self.model(ic_coords)
        if u_ic.ndim == 3 and ic_targets.ndim == 2:
            u_ic = u_ic[:, 0, :]
        loss_ic = ((u_ic - ic_targets) ** 2).mean()

        if bc_right_coords is not None:
            loss_bc = ((self.model(bc_coords) - self.model(bc_right_coords)) ** 2).mean()
        else:
            loss_bc = ((self.model(bc_coords) - bc_targets) ** 2).mean()

        if self.config.w_pde > 0.0:
            loss_pde = (self.pde.residual(self.model, collocation_coords) ** 2).mean()
        else:
            loss_pde = torch.zeros((), dtype=loss_ic.dtype, device=loss_ic.device)

        loss_total = (
            self.config.w_pde * loss_pde + self.config.w_ic * loss_ic + self.config.w_bc * loss_bc
        )
        return loss_total, loss_pde, loss_ic, loss_bc

    def fit(
        self,
        collocation_coords: torch.Tensor,
        ic_coords: torch.Tensor,
        ic_targets: torch.Tensor,
        bc_coords: torch.Tensor,
        bc_targets: torch.Tensor | None = None,
        *,
        bc_right_coords: torch.Tensor | None = None,
    ) -> TrainResult:

        if (bc_targets is None) == (bc_right_coords is None):
            raise ValueError("Exactly one of bc_targets or bc_right_coordsmust be provided")

        start = time.perf_counter()
        history: list[dict[str, float]] = []
        adam_final_loss = float("nan")
        last_step = 0

        if self.config.adam_steps > 0:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.adam_lr)
            for step in range(self.config.adam_steps):
                optimizer.zero_grad()
                loss_total, loss_pde, loss_ic, loss_bc = self._compute_losses(
                    collocation_coords,
                    ic_coords,
                    ic_targets,
                    bc_coords,
                    bc_targets,
                    bc_right_coords=bc_right_coords,
                )
                loss_total.backward()
                optimizer.step()
                adam_final_loss = loss_total.item()
                last_step = step

                if (
                    step == 0
                    or (step + 1) % self.config.log_every == 0
                    or step == self.config.adam_steps - 1
                ):
                    history.append(
                        {
                            "step": float(step),
                            "loss_total": loss_total.item(),
                            "loss_pde": loss_pde.item(),
                            "loss_ic": loss_ic.item(),
                            "loss_bc": loss_bc.item(),
                        }
                    )
                    if self.config.verbose:
                        print(
                            f"[Adam {step + 1:>5}/{self.config.adam_steps}] "
                            f"total={loss_total.item():.3e} "
                            f"pde={loss_pde.item():.3e} "
                            f"ic={loss_ic.item():.3e} "
                            f"bc={loss_bc.item():.3e}",
                            flush=True,
                        )

        if self.config.lbfgs_max_iter > 0:
            if self.config.lbfgs_float64:
                self.model.to(torch.float64)
                collocation_coords = collocation_coords.to(torch.float64)
                ic_coords = ic_coords.to(torch.float64)
                ic_targets = ic_targets.to(torch.float64)
                bc_coords = bc_coords.to(torch.float64)
                if bc_targets is not None:
                    bc_targets = bc_targets.to(torch.float64)
                if bc_right_coords is not None:
                    bc_right_coords = bc_right_coords.to(torch.float64)

            lbfgs = torch.optim.LBFGS(
                self.model.parameters(),
                max_iter=self.config.lbfgs_max_iter,
                history_size=50,
                tolerance_grad=1e-9,
                tolerance_change=0.0,
                line_search_fn="strong_wolfe",
            )

            lbfgs_evals = 0

            def closure() -> torch.Tensor:
                nonlocal lbfgs_evals
                lbfgs.zero_grad()
                loss_total, loss_pde, loss_ic, loss_bc = self._compute_losses(
                    collocation_coords,
                    ic_coords,
                    ic_targets,
                    bc_coords,
                    bc_targets,
                    bc_right_coords=bc_right_coords,
                )
                loss_total.backward()
                lbfgs_evals += 1
                if self.config.verbose and (
                    lbfgs_evals == 1 or lbfgs_evals % self.config.log_every == 0
                ):
                    print(
                        f"[L-BFGS eval {lbfgs_evals:>5}] "
                        f"total={loss_total.item():.3e} "
                        f"pde={loss_pde.item():.3e} "
                        f"ic={loss_ic.item():.3e} "
                        f"bc={loss_bc.item():.3e}",
                        flush=True,
                    )
                return loss_total

            lbfgs.step(closure)
            loss_total, loss_pde, loss_ic, loss_bc = self._compute_losses(
                collocation_coords,
                ic_coords,
                ic_targets,
                bc_coords,
                bc_targets,
                bc_right_coords=bc_right_coords,
            )
            lbfgs_final_loss = loss_total.item()
            history.append(
                {
                    "step": float(last_step + 1),
                    "loss_total": loss_total.item(),
                    "loss_pde": loss_pde.item(),
                    "loss_ic": loss_ic.item(),
                    "loss_bc": loss_bc.item(),
                }
            )
        else:
            lbfgs_final_loss = adam_final_loss

        wall_time_s = time.perf_counter() - start
        return TrainResult(
            history=history,
            adam_final_loss=adam_final_loss,
            lbfgs_final_loss=lbfgs_final_loss,
            wall_time_s=wall_time_s,
        )
