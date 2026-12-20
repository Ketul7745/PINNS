from collections.abc import Callable

import torch
import math

from .base import PDE
from .autograd import grad


class Convection1D(PDE):
    def __init__(self, beta: float = 50.0):
        if beta <= 0:
            raise ValueError('beta has to be positive when making' \
            'convection1d pde')

        super().__init__()
        self.beta = beta

    @property
    def name(self):
        return 'convection_1d'


    @property
    def domain_bounds(self):
        return ([0.0, 0.0], [2.0*math.pi, 1.0])
    

    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
            """
            Computes the initial condition u(x, 0) = sin(x)
            Args:
                x: A tensor of spatial coordinates.
    
            Returns:
                A tensor representing the initial condition at the given spatial coordinates.
            """
            return torch.sin(x)


    def exact_solution(self, coords):
        t = coords[..., 1:2]
        x = coords[..., 0:1]

        return torch.sin(x - self.beta *t)

    def residual(
            self, model: Callable[[torch.Tensor], torch.Tensor], coords: torch.Tensor
        ) -> torch.Tensor:
            """
            Computes the residual of the convection1d' equation, model and coordinates.
    
            Args:
                model: A callable that takes coordinates and returns the predicted solution.
                coords: A tensor of coordinates at which to evaluate the residual."""
    
            if coords.ndim not in (2, 3) or coords.shape[-1] != 2:
                raise ValueError(f"Input coords must be a 2D tensor shape (N, 2), got {coords.shape}.")
    
            if not coords.requires_grad:
                coords = coords.clone().detach().requires_grad_(True)
    
            u = model(coords)
            du = grad(u, coords, create_graph=True)
            u_x = du[..., 0:1]
            u_t = du[..., 1:2]
    
            return u_t + self.beta*u_x
