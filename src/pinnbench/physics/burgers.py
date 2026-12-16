from .base import PDE
from collections.abc import Callable
from .autograd import grad

import torch

class Burgers1D(PDE):
    """
    Represents the 1D viscous Burgers' equation:
    u_t + u * u_x - nu*u_xx= 0
    x in [-1, 1], t in [0, 1]
    """

    def __init__(self, nu: float = 0.01 / torch.pi) -> None:
        """
        Initializes Burgers 1d equation
        
        Args:
            nu: The viscosity coefficient.
        """
        super().__init__()
        if nu <= 0:
            raise ValueError("Viscosity coefficient nu must be positive.")
        
        self.nu = nu

    @property
    def name(self):
        return 'burgers_1d'

    @property
    def domain_bounds(self):
        return ([-1.0, 0.0], [1.0, 1.0])


    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes the initial condition u(x, 0) = -sin(pi*x)

        Args:
            x: A tensor of spatial coordinates.

        Returns:
            A tensor representing the initial condition at the given spatial coordinates.
        """
        return -torch.sin(torch.pi * x)


    def boundary_condition(self, t: torch.Tensor) -> torch.Tensor:
        """
        Computes the boundary condition u(-1, t) = u(1, t) = 0

        Args:
            t: A tensor of temporal coordinates.

        Returns:
            A tensor representing the boundary condition at the given temporal coordinates.
        """
        return torch.zeros_like(t)
    

    def residual(self, model: Callable[[torch.Tensor], torch.Tensor], coords: torch.Tensor) -> torch.Tensor:
        """
        Computes the residual of the Burgers' equation given a model and coordinates.

        Args:
            model: A callable that takes coordinates and returns the predicted solution.
            coords: A tensor of coordinates at which to evaluate the residual."""

        if coords.ndim !=2 or coords.shape[1] !=2:
            raise ValueError(f"Input coords must be a 2D tensor with shape (N, 2), got {coords.shape}.")

        if not coords.requires_grad:
            coords = coords.clone().detach().requires_grad_(True)

        u = model(coords)
        du = grad(u, coords, create_graph=True)
        u_x = du[:, 0:1]
        u_t = du[:, 1:2]
        u_xx = grad(u_x, coords, create_graph=True)[:, 0:1]

        return u_t + u* u_x - self.nu * u_xx
