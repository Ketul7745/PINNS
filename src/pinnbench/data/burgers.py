
from dataclasses import dataclass

import numpy as np
import scipy.io
import torch
import urllib.request
from pathlib import Path

RAISSI_BURGERS_URL = (
    "https://raw.githubusercontent.com/maziarraissi/PINNs/master/appendix/Data/burgers_shock.mat"
)


@dataclass(frozen=True)
class BurgersDataset:
    x: torch.Tensor
    t: torch.Tensor
    u: torch.Tensor

    @property
    def coords(self) -> torch.Tensor:
        X, T = torch.meshgrid(self.x.squeeze(-1), self.t.squeeze(-1), indexing="ij")
        return torch.stack([X.reshape(-1), T.reshape(-1)], dim=1)

    @property
    def values(self) -> torch.Tensor:
        return self.u.reshape(-1, 1)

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

        
        train_mask = self.coords[:, 1] <= t_cut
        val_mask = self.coords[:, 1] > t_cut

        return (self.coords[train_mask], self.values[train_mask]),(self.coords[val_mask], 
                                                        self.values[val_mask])


def load_burgers_mat(path, *, dtype=torch.float32) -> BurgersDataset:
    """
    Loads a Burgers dataset from a .mat file.

    Args:
        path: The path to the .mat file.
        dtype: The data type for the tensors.

    Returns:
        A BurgersDataset instance.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"The specified file does not exist: {path}")
    
    mat = scipy.io.loadmat(path)

    if not all(key in mat for key in ['x', 't', 'u']):
        raise ValueError(
            f"The .mat file must contain 'x', 't', and 'u' keys. \
            Found keys: {list(mat.keys())}")
    
    x = (torch.as_tensor(np.real(mat['x'], dtype=dtype))).reshape(-1, 1)
    t = (torch.as_tensor(np.real(mat['t'], dtype=dtype))).reshape(-1, 1)
    u = (torch.as_tensor(np.real(mat['usol'], dtype=dtype)))

    return BurgersDataset(x=x, t=t, u=u)


def ensure_burgers_mat(dest='data/raw/burgers_shock.mat', *, url =RAISSI_BURGERS_URL):
    """
    Ensures that the Burgers dataset .mat file is present at the specified destination.
    If not, it downloads the file from the provided URL.

    Args:
        dest: The destination path for the .mat file.
        url: The URL to download the .mat file if it's not present.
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