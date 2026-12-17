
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

