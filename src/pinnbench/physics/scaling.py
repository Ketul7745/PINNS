
import torch

class DomainScaler(torch.nn.Module):
    """
    A class for scaling and normalizing points in a domain defined by lower and upper bounds.

    Attributes:
        lb (torch.Tensor): Lower bounds of the domain.
        ub (torch.Tensor): Upper bounds of the domain.
        grad_scale (torch.Tensor): Scaling factors for gradients based on the domain size.
    """

    def __init__(self, lb: list[float], ub: list[float]) -> None:
        """
        Initializes the domain scaler with lower and upper bounds.
        
        Args:
            lb: A list of lower bounds for each dimension.
            ub: A list of upper bounds for each dimension.
        """
        super().__init__()

        lb_tensor = torch.as_tensor(lb, dtype=torch.float32)
        ub_tensor = torch.as_tensor(ub, dtype=torch.float32)

        self.register_buffer('lb', lb_tensor)
        self.register_buffer('ub', ub_tensor)

        if (self.lb >= self.ub).any():
                    raise ValueError("Each lower bound must be less than the corresponding upper bound.")

        if len(self.lb) == 0 or len(self.ub) == 0:
            raise ValueError("Lower and upper bounds must be non-empty lists.")

        if len(self.lb.shape) != len(self.ub.shape):
            raise ValueError("Lower and upper bounds must have the same number of dimensions.")

        if len(self.lb.shape) != 1 or len(self.ub.shape) != 1:
            raise ValueError("Lower and upper bounds must be 1D lists.")


    @property
    def grad_scale(self) -> torch.Tensor:
        """
        Computes the scaling factors for gradients based on the domain size.

        Returns:
            A tensor containing the scaling factors for each dimension.
        """
        return 2.0 / (self.ub - self.lb)


    def normalize(self, pts: torch.Tensor) -> torch.Tensor:
        """
        Normalizes points to the range [-1, 1] based on the domain bounds.

        Args:
            pts: A tensor of points to be normalized.

        Returns:
            A tensor of normalized points.
        """

        if pts.shape[-1] != self.lb.shape[0]:
            raise ValueError(
                f"Input points must have the same number of dimensions as the bounds. "
                f"Expected {self.lb.shape[0]}, got {pts.shape[-1]}."
            )
        
        return 2.0 * (pts - self.lb) / (self.ub - self.lb) - 1.0


    def denormalize(self, pts: torch.Tensor) -> torch.Tensor:
        """
        Denormalizes points from the range [-1, 1] back to the original domain.

        Args:
            pts: A tensor of normalized points.

        Returns:
            A tensor of denormalized points.
        """
        if pts.shape[-1] != self.lb.shape[0]:
            raise ValueError(
                f"Input points must have the same number of dimensions as the bounds. "
                f"Expected {self.lb.shape[0]}, got {pts.shape[-1]}."
            )
        
        return (0.5*(pts + 1.0) * (self.ub - self.lb)) + self.lb


    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the scaler, normalizing the input points.

        Args:
            pts: A tensor of points to be normalized."""

        return self.normalize(pts)