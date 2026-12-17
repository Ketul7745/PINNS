from dataclasses import dataclass
from __future__ import annotations

import torch
from torch import nn
from pathlib import Path
import yaml
from pinnbench.physics.base import PDE
import time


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
    seed : int = 42

    def __post_init__(self) -> None:
        if self.adam_steps< 0:
            raise ValueError(f'adam_steps are negative or zero')

        if self.adam_lr < 0:
            raise ValueError(f'adam_lr is negative or zero')

        if self.lbfgs_max_iter < 0:
            raise ValueError(f'lbfgs_max_iter is negative or zero')


    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        path = Path(path)

        if not path.exists():
                raise FileNotFoundError(f"The specified file does not exist: {path}")

        with path.open( "r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        return cls(**data)


@dataclass
class TrainResult:
     history: list[dict[str, float]]
     adam_final_loss : float
     lbfgs_final_loss: float
     wall_time_s: float


class PINNTrainer:
    def __init__(self, model: nn.Module, pde: PDE, config: TrainConfig | None= None):
          self.model = model
          self.pde = pde
          self.config = config if config is not None else TrainConfig()

    def _compute_losses(self, collocation_coords, ic_coords, ic_targets, bc_coords, bc_targets):

        loss_ic = ((self.model(ic_coords) - ic_targets) **2).mean()
        loss_bc = ((self.model(bc_coords) - bc_targets) **2 ).mean()

        if self.config.w_pde > 0.0:
             loss_pde = (self.pde.residual(self.model, collocation_coords) **2 ).mean()
        else:
             torch.zeroes((), dtype= loss_ic.dtype, device = loss_ic.device)

        loss_total = self.config.w_pde*loss_pde + self.config.w_ic*loss_ic + self.config.w_bc*loss_bc

        return (loss_total, loss_pde, loss_ic, loss_bc)


    def fit(self, collocation_coords, ic_coords, ic_targets, bc_coords, bc_targets) -> TrainResult:
        start = time.perf_counter()
        history = []

        if self.config.adam_steps > 0:
              optimizer = torch.optim.Adam(self.model.parameters(), lr = self.config.adam_lr)
              for step in range(self.config.adam_steps):
                   optimizer.zero_grad()
                   loss_total , loss_pde, loss_ic, loss_bc = self._compute_losses(collocation_coords, 
                                                                                  ic_coords, ic_targets, bc_coords, bc_targets)
                   loss_total.backward()
                   optimizer.step()
                   adam_final_loss = loss_total.item()

                   if step == 0 or ((step+1)% self.config.log_every == 0):
                        history.append({'step': float(step), 'loss_total': loss_total, 'loss_pde': loss_pde, 
                                        'loss_ic': loss_ic, 'loss_bc': loss_bc})

        if self.config.lbfgs_max_iter > 0:
             # cast model and coords and targets to float64 all 6:

             lbfgs = torch.optim.LBFGS(self.model.parameters(), max_iten = self.config.lbfgs_max_iter, line_search_fn= 'strong_wolfe')

             def closure():
                  lbfgs.zero_grad()
                  loss_total , loss_pde, loss_ic, loss_bc = self._compute_losses(collocation_coords, 
                                                                                 ic_coords, ic_targets, bc_coords, bc_targets)
                  loss_total.backward()
                  return loss_total

             loss = lbfgs.step(closure)
             loss_total , loss_pde, loss_ic, loss_bc = self._compute_losses(collocation_coords,
                                                                             ic_coords, ic_targets, bc_coords, bc_targets)

             history.append({'step': float(step), 'loss_total': loss_total, 'loss_pde': loss_pde, 
                                                     'loss_ic': loss_ic, 'loss_bc': loss_bc})
             
             




              
