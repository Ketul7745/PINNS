from abc import ABC, abstractmethod
from collections.abc import Callable

import torch

class PDE(ABC):
    """
    Abstract base class for defining partial differential equations
    """

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def domain_bounds(self) -> tuple[list[float], list[float]]:
        """
        Returns the lower and upper bounds of the domain as a tuple of two lists.
        Each list contains the lower and upper bounds for each dimension.
        """
        pass


    @property 
    @abstractmethod
    def residual(self, model: Callable[[torch.Tensor], torch.Tensor], coords: torch.Tensor) -> torch.Tensor:
        """
        Computes the residual of the PDE given a model and coordinates.

        Args:
            model: A callable that takes coordinates and returns the predicted solution.
            coords: A tensor of coordinates at which to evaluate the residual."""

        pass

