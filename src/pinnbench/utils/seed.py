"""Random seeding utilities for reproducible PINN experiments."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Fix global RNG seeds across Python, NumPy, and PyTorch (CPU & CUDA).

    Note:
        Modern ``scipy.stats.qmc`` samplers (LHS, Sobol) use their own internal
        ``np.random.default_rng`` and ignore ``np.random.seed``; pass ``seed``
        explicitly to those samplers.

    Args:
        seed: Integer seed value.
        deterministic: If True, forces cuDNN to pick fixed-order kernels and
            disables runtime kernel auto-tuning (``cudnn.benchmark = False``)
            to prevent GPU thread-ordering rounding drift, at a small speed cost.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Covers multi-GPU setups

    if deterministic:
        # Fixed-order reductions prevent tiny (~1e-7) float32 atomicAdd drift across runs
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
