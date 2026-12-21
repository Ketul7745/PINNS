"""1D Linear Convection PDE (Krishnapriyan et al., 2021; Zhao et al., ICLR 2024)."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from .autograd import grad
from .base import PDE


class Convection1D(PDE):
    """1D linear convection (advection) equation with periodic boundary conditions.

    Governing PDE:
        u_t + beta * u_x = 0,   x in [0, 2*pi],  t in [0, 1]

    Initial & boundary conditions:
        u(x, 0) = sin(x)
        u(0, t) = u(2*pi, t)    (periodic; enforced in PINNTrainer via bc_right_coords
                                 rather than a fixed Dirichlet target method)

    Exact closed-form solution:
        u(x, t) = sin(x - beta * t)

    At beta = 50, the wave wraps around the domain ~8 times (50 / 2*pi), making this a
    standard failure mode for vanilla MLP-PINNs and the headline 1D benchmark for PINNsFormer.

    Args:
        beta: Positive advection wave speed (default 50.0).
    """

    def __init__(self, beta: float = 50.0) -> None:
        if beta <= 0:
            raise ValueError(f"beta must be strictly positive, got {beta}.")

        super().__init__()
        self.beta = beta

    @property
    def name(self) -> str:
        return "convection_1d"

    @property
    def domain_bounds(self) -> tuple[list[float], list[float]]:
        """Lower and upper bounds for (x, t): [0, 2*pi] x [0, 1]."""
        return ([0.0, 0.0], [2.0 * math.pi, 1.0])

    def initial_condition(self, x: torch.Tensor) -> torch.Tensor:
        """Initial condition u(x, 0) = sin(x).

        Args:
            x: Spatial coordinate tensor of shape (N, 1) (or broadcastable).

        Returns:
            Initial field values matching the shape of ``x``.
        """
        return torch.sin(x)

    def exact_solution(self, coords: torch.Tensor) -> torch.Tensor:
        """Exact analytical solution u(x, t) = sin(x - beta * t).

        Uses ellipsis slicing (``coords[..., 0:1]``) so the same method works on both
        2D pointwise inputs ``(N, 2)`` (MLP-PINN) and 3D pseudo-sequences ``(N, k, 2)``
        (PINNsFormer).
        """
        x = coords[..., 0:1]
        t = coords[..., 1:2]
        return torch.sin(x - self.beta * t)

    def residual(
        self, model: Callable[[torch.Tensor], torch.Tensor], coords: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the PDE residual r = u_t + beta * u_x via autograd.

        Accepts either:
            - 2D tensor ``(N, 2)`` for pointwise models like ``PINNMLP``
            - 3D tensor ``(N, k, 2)`` for sequence models like ``PINNsFormer``

        Note:
            Because the residual depends only on derivatives (u_t, u_x) and not u itself,
            an additive scalar output bias has identically zero gradient from this residual
            (it receives its gradient from the IC loss instead).

        Args:
            model: Callable mapping coordinates to predicted field ``u``.
            coords: Coordinate tensor of shape ``(N, 2)`` or ``(N, k, 2)``.

        Returns:
            Residual tensor of shape ``(N, 1)`` or ``(N, k, 1)``.
        """
        # Accept both 2D (MLP) and 3D (PINNsFormer) inputs with 2 coords (x, t).
        if coords.ndim not in (2, 3) or coords.shape[-1] != 2:
            raise ValueError(
                f"Input coords must have shape (N, 2) or (N, k, 2), got {coords.shape}."
            )

        # Ensure input coords are tracked by autograd without mutating caller's tensor.
        if not coords.requires_grad:
            coords = coords.clone().detach().requires_grad_(True)

        u = model(coords)
        # create_graph=True keeps the differentiation graph alive so loss.backward()
        # can differentiate through u_x and u_t into model weights.
        du = grad(u, coords, create_graph=True)

        # Ellipsis (...) preserves leading dims whether (N,) or (N, k).
        u_x = du[..., 0:1]
        u_t = du[..., 1:2]

        return u_t + self.beta * u_x
