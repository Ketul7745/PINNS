from dataclass import dataclass

import torch
from pathlib import Path
import yaml


@dataclass 
class TrainConfig:
    adam_steps: int = 1000
    adam_lr: float = 1e-3
    lbfgs_max_iter: int = 5000
    w_pde: float = 1.0
    w_ic: float = 1.0
    w_bc = float = 1.0
    lbfgs_float64: bool = True
    log_every: int = 100
    seed : int = 42

    def __post_init__(self) -> None:
        if self.adam_steps<= 0:
            raise ValueError(f'adam_steps are negative or zero')

        if self.adam_lr <= 0:
            raise ValueError(f'adam_lr is negative or zero')

        if self.lbfgs_max_iter <= 0:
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

     def __post_init__(self) -> None:
          if not all(key in self.history for key in ["step", "loss_total", "loss_pde", "loss_ic", "loss_bc"]):
                  raise ValueError(
                      f"The history file must contain 'step', 'loss_total', loss pde, loss ic and loss bc keys. \
                      Found keys: {list(self.history.keys())}"
                  )

    