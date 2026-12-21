"""1D viscous Burgers' equation (Raissi et al., 2019, Appendix A.1)."""

from collections.abc import Callable

import torch

from .autograd import grad
from .base import PDE


class Burgers1D(PDE):
    """1D viscous Burgers' equation with homogeneous Dirichlet boundaries.

    Governing PDE:
        u_t + u * u_x - nu * u_xx = 0,   x in [-1, 1], t in [0, 1]
    Initial condition:
        u(x, 0) = -sin(pi * x)
    Boundary conditions:
        u(-1, t) = u(1, t) = 0

    Develops a sharp internal shock layer around x = 0 for t > 0.4.
    """

    def __init__(self, nu: float = 0.01 / torch.pi) -> None:
        """Initialize 1D Burgers' equation.

        Args:
            nu: Kinematic viscosity (must be > 0; negative nu is ill-posed
                backward diffusion). Defaults to Raissi et al.'s 0.01 / pi.
        """
        super().__init__()
        if nu <= 0:
            raise ValueError("Viscosity coefficient nu must be positive.")

        self.nu = nu

    @property
    def name(self) -> str:
        """Benchmark identifier."""
        return "burgers_1d"

    @property
    def domain_bounds(self) -> tuple[list[float], list[float]]:
        """Physical domain bounds ``([x_min, t_min], [x_max, t_max])``."""
        return ([-1.0, 0.0], [1.0, 1.0])

    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """Exact initial condition u(x, 0) = -sin(pi * x).

        Args:
            x: Spatial coordinates of shape ``(N, 1)``.

        Returns:
            Initial values of shape ``(N, 1)``.
        """
        return -torch.sin(torch.pi * x)

    def boundary_condition(self, t: torch.Tensor) -> torch.Tensor:
        """Exact Dirichlet boundary condition u(-1, t) = u(1, t) = 0.

        Args:
            t: Temporal coordinates of shape ``(N, 1)``.

        Returns:
            Zero tensor matching ``t.shape``.
        """
        return torch.zeros_like(t)

    def residual(
        self, model: Callable[[torch.Tensor], torch.Tensor], coords: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the Burgers' PDE residual f = u_t + u * u_x - nu * u_xx.

        Args:
            model: Callable mapping ``(N, 2)`` coordinates ``[x, t]`` to ``(N, 1)`` u.
            coords: Collocation points of shape ``(N, 2)`` (col 0 = x, col 1 = t).

        Returns:
            Residual tensor of shape ``(N, 1)``.
        """
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"Input coords must be a 2D tensor shape (N, 2), got {coords.shape}.")

        # Create a clean leaf tensor with requires_grad=True without mutating caller's tensor
        if not coords.requires_grad:
            coords = coords.clone().detach().requires_grad_(True)

        u = model(coords)  # (N, 1)
        du = grad(u, coords, create_graph=True)  # (N, 2): [u_x, u_t]
        # Keep (N, 1) slices (never (N,)) to prevent silent (N, 1) * (N,) -> (N, N) broadcasting!
        u_x = du[:, 0:1]
        u_t = du[:, 1:2]
        u_xx = grad(u_x, coords, create_graph=True)[:, 0:1]

        return u_t + u * u_x - self.nu * u_xx
