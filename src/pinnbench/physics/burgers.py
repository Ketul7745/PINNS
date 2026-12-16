from .base import PDE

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
        self.name = 'burger_1d'
        self.domian_bounds = ([-1.0, 0.0], [1.0, 1.0])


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
