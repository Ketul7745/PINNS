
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


    