from dataclass import dataclass

import torch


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
    
