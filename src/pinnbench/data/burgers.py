"""Reference dataset loader and non-leaking temporal splitter for 1D Burgers'."""

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import torch

RAISSI_BURGERS_URL = (
    "https://raw.githubusercontent.com/maziarraissi/PINNs/master/appendix/Data/burgers_shock.mat"
)


@dataclass(frozen=True)
class BurgersDataset:
    """Immutable container for the 1D Burgers' spectral reference solution.

    Attributes:
        x: Spatial grid of shape ``(Nx, 1)`` (256 points in Raissi's ``.mat``).
        t: Temporal grid of shape ``(Nt, 1)`` (100 points in Raissi's ``.mat``).
        u: Exact solution table of shape ``(Nx, Nt)`` where ``u[i, j] = u(x[i], t[j])``.
    """

    x: torch.Tensor
    t: torch.Tensor
    u: torch.Tensor

    @property
    def coords(self) -> torch.Tensor:
        """Flattened ``(Nx * Nt, 2)`` coordinate array ``[x, t]`` aligned with ``values``."""
        # indexing="ij" keeps axis 0 = x (rows) and axis 1 = t (cols) to match u[i, j];
        # default "xy" would transpose to (Nt, Nx) and silently scramble (x, t) vs u!
        X, T = torch.meshgrid(self.x.squeeze(-1), self.t.squeeze(-1), indexing="ij")
        return torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)

    @property
    def values(self) -> torch.Tensor:
        """Flattened ``(Nx * Nt, 1)`` reference solution aligned row-for-row with ``coords``."""
        return self.u.reshape(-1, 1)

    def split_by_time(
        self, t_cut: float
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        """Split into past (``t <= t_cut``) and held-out future (``t > t_cut``) windows.

        Splitting strictly by time prevents temporal leakage (randomly shuffling
        (x, t) tests easy interpolation rather than genuine physics extrapolation).

        Args:
            t_cut: Cutoff time strictly inside ``(t_min, t_max)`` so both splits are non-empty.

        Returns:
            ``((train_coords, train_u), (val_coords, val_u))``.
        """
        if not (self.t.min() < t_cut < self.t.max()):
            raise ValueError(
                f"t_cut must be within the range of the dataset's time values: "
                f"[{self.t.min().item()}, {self.t.max().item()}], got {t_cut}."
            )

        train_mask = self.coords[:, 1] <= t_cut
        val_mask = self.coords[:, 1] > t_cut

        return (self.coords[train_mask], self.values[train_mask]), (
            self.coords[val_mask],
            self.values[val_mask],
        )


def load_burgers_mat(path, *, dtype=torch.float32) -> BurgersDataset:
    """Load Raissi et al.'s ``burgers_shock.mat`` into a ``BurgersDataset``.

    Args:
        path: Path to the MATLAB ``.mat`` file containing keys ``x``, ``t``, ``usol``.
        dtype: Target PyTorch dtype (explicit cast avoids MATLAB's default float64
            causing Float/Double mismatches with float32 models).

    Returns:
        Populated ``BurgersDataset`` instance.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"The specified file does not exist: {path}")

    mat = scipy.io.loadmat(path)

    if not all(key in mat for key in ["x", "t", "usol"]):
        raise ValueError(
            f"The .mat file must contain 'x', 't', and 'usol' keys. \
            Found keys: {list(mat.keys())}"
        )

    # np.real strips occasional complex-with-0j MATLAB exports; explicit dtype avoids float64 leak
    x = torch.as_tensor(np.real(mat["x"]), dtype=dtype).reshape(-1, 1)
    t = torch.as_tensor(np.real(mat["t"]), dtype=dtype).reshape(-1, 1)
    u = torch.as_tensor(np.real(mat["usol"]), dtype=dtype)

    return BurgersDataset(x=x, t=t, u=u)


def ensure_burgers_mat(dest="data/raw/burgers_shock.mat", *, url=RAISSI_BURGERS_URL):
    """Return local path to ``burgers_shock.mat``, downloading once if not cached.

    Args:
        dest: Local cache path for the ``.mat`` file.
        url: Source URL (defaults to ``maziarraissi/PINNs`` GitHub raw file).

    Returns:
        ``Path`` pointing to the local ``burgers_shock.mat`` file.
    """
    dest_path = Path(dest)
    if not dest_path.exists():
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Burgers dataset from {url} to {dest_path}...")
        urllib.request.urlretrieve(url, dest_path)
        print("Download complete.")
        return dest_path

    else:
        print(f"Burgers dataset already exists at {dest_path}. No download needed.")
        return dest_path
