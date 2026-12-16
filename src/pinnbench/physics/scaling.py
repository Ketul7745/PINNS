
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
        self.register_buffer('lb', torch.tensor(lb))
        self.register_buffer('ub', torch.tensor(ub))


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
        return 2.0 * (pts - self.lb) / (self.ub - self.lb) - 1.0