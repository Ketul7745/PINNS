"""Affine coordinate non-dimensionalization for PINN inputs."""

import torch


class DomainScaler(torch.nn.Module):
    """Map physical coordinates [lb, ub] <-> normalized [-1, 1] for smooth activations.

    Implemented as an ``nn.Module`` with registered buffers (not ``nn.Parameter``)
    so ``model.to(device)`` and ``model.to(torch.float64)`` automatically move and
    cast the bounds without making them trainable. Placing this inside ``forward()``
    lets PyTorch autograd apply the exact chain-rule factors (2 / (ub - lb) for
    1st derivatives, (2 / (ub - lb))**2 for 2nd derivatives) automatically.

    Attributes:
        lb: Lower bounds tensor of shape ``(D,)``.
        ub: Upper bounds tensor of shape ``(D,)``.
    """

    def __init__(self, lb: list[float], ub: list[float]) -> None:
        """Initialize the domain scaler with per-coordinate lower and upper bounds.

        Args:
            lb: 1D lower bounds for each coordinate (e.g. ``[-1.0, 0.0]`` for (x, t)).
            ub: 1D upper bounds for each coordinate (e.g. ``[1.0, 1.0]`` for (x, t)).
        """
        super().__init__()

        lb_tensor = torch.as_tensor(lb, dtype=torch.float32)
        ub_tensor = torch.as_tensor(ub, dtype=torch.float32)

        # Validate shape and ordering BEFORE register_buffer so invalid init fails cleanly
        if lb_tensor.ndim != 1 or ub_tensor.ndim != 1 or lb_tensor.shape != ub_tensor.shape:
            raise ValueError(
                f"Bounds must be 1D with matching shape, {lb_tensor.shape} and {ub_tensor.shape}."
            )

        if lb_tensor.numel() == 0:
            raise ValueError("Lower and upper bounds must not be empty.")

        if (lb_tensor >= ub_tensor).any():
            raise ValueError("Each lower bound must be strictly less than its upper bound.")

        # Registered buffers follow .to(device)/.to(dtype) without entering model.parameters()
        self.register_buffer("lb", lb_tensor)
        self.register_buffer("ub", ub_tensor)

    @property
    def grad_scale(self) -> torch.Tensor:
        """Exact chain-rule Jacobian diagonal d(x_hat) / d(x) = 2 / (ub - lb)."""
        return 2.0 / (self.ub - self.lb)

    def normalize(self, pts: torch.Tensor) -> torch.Tensor:
        """Map physical coordinates ``pts`` from [lb, ub] into [-1, 1].

        Args:
            pts: Tensor of shape ``(..., D)`` in physical units.

        Returns:
            Normalized tensor of shape ``(..., D)`` in ``[-1, 1]``.
        """
        if pts.shape[-1] != self.lb.shape[0]:
            raise ValueError(
                f"Input points must have the same number of dimensions as the bounds. "
                f"Expected {self.lb.shape[0]}, got {pts.shape[-1]}."
            )

        return 2.0 * (pts - self.lb) / (self.ub - self.lb) - 1.0

    def denormalize(self, pts: torch.Tensor) -> torch.Tensor:
        """Invert ``normalize``, mapping [-1, 1] back to physical [lb, ub].

        Args:
            pts: Normalized tensor of shape ``(..., D)``.

        Returns:
            Tensor of shape ``(..., D)`` in physical units.
        """
        if pts.shape[-1] != self.lb.shape[0]:
            raise ValueError(
                f"Input points must have the same number of dimensions as the bounds. "
                f"Expected {self.lb.shape[0]}, got {pts.shape[-1]}."
            )

        return (0.5 * (pts + 1.0) * (self.ub - self.lb)) + self.lb

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        """Normalize input coordinates (allows calling ``scaler(pts)`` in an ``nn.Module``)."""
        return self.normalize(pts)
