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