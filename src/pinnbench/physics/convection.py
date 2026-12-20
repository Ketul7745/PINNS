
import torch
import math

from .base import PDE


class Convection1D(PDE):
    def __init__(self, beta: float = 50.0):
        if beta < 0:
            raise ValueError('beta has to be positive when making' \
            'convection1d pde')

        super.__init__()
        self.beta = beta

    @property
    def name(self):
        return 'convection1d'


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

    

