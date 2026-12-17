
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class BurgersDataset:
    x: torch.Tensor
    t: torch.Tensor
    u: torch.Tensor

    X, T = torch.meshgrid(self.x.squeeze(-1), self.t.squeeze(-1), indexing="ij")

    # Both X and T now have shape (Nx, Nt) — matching u[i, j] exactly!
    coords = torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)  # (Nx * Nt, 2)
    values = self.u.reshape(-1, 1)                                # (Nx * Nt, 1)

    def split_by_time(self, t_cut: float) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """
        Splits the dataset into training and validation sets based on a temporal cutoff.

        Args:
            t_cut: The time value to split the dataset. Points with t <= t_cut go to training,
                and points with t > t_cut go to validation."""

        if not (self.t.min() <= t_cut <= self.t.max()):
            raise ValueError(
                f"t_cut must be within the range of the dataset's time values: "
                f"[{self.t.min().item()}, {self.t.max().item()}], got {t_cut}."
            )

        
        train_mask = coords[:, 1] <= t_cut
        val_mask = coords[:, 1] > t_cut

        return (coords[train_mask], values[train_mask]),(coords[val_mask], 
                                                        values[val_mask])