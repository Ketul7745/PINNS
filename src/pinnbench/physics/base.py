"""Abstract base interface shared by all PDE definitions in pinnbench."""

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch


class PDE(ABC):
    """Contract that every PDE benchmark implements so ``PINNTrainer`` stays PDE-agnostic.

    Note:
        ``residual`` accepts any ``Callable[[Tensor], Tensor]`` (not just ``nn.Module``)
        so Method of Manufactured Solutions (MMS) tests can plug in exact analytical
        Python functions directly without instantiating a neural network.
    """

    @property
    def name(self) -> str:
        """Short identifier for logging and benchmark tables (e.g. ``'burgers_1d'``)."""
        pass

    @property
    def domain_bounds(self) -> tuple[list[float], list[float]]:
        """Physical domain box ``(lb, ub)``, one entry per coordinate axis."""
        pass

    @abstractmethod
    def residual(
        self, model: Callable[[torch.Tensor], torch.Tensor], coords: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the governing PDE residual f(coords) at collocation points.

        Args:
            model: Callable mapping coordinates ``coords`` to predicted field values.
            coords: Collocation coordinate tensor, e.g. shape ``(N, D)``.

        Returns:
            PDE residual tensor (zero everywhere for an exact solution).
        """
        pass
