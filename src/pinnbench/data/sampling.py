import numpy as np
import torch
from scipy.stats import qmc


def sample_domain(
    n: int,
    lb: list[float],
    ub: list[float],
    method: str = "lhs",
    seed: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Samples points uniformly or randomly within a specified domain.

    Args:
        n: Number of points to sample.
        lb: Lower bounds of the domain.
        ub: Upper bounds of the domain.
        method: Sampling method to be used.
        seed: Random seed for reproducibility (only used for random sampling).
        dtype: Data type of the output tensor."""

    if n <=0:
        raise ValueError("Number of points to sample must be positive.")

    lb_tensor = torch.as_tensor(lb, dtype=dtype)
    ub_tensor = torch.as_tensor(ub, dtype=dtype)

    if lb_tensor.numel() == 0 or ub_tensor.numel() == 0:
        raise ValueError("Lower and upper bounds must not be empty.")

    if (lb_tensor > ub_tensor).any():
        raise ValueError("Each lower bound must be less than or equal to its corresponding upper bound.")

    if method not in ['uniform', 'lhs', 'sobol']:
        raise ValueError(f"Unsupported sampling method '{method}'. Supported methods are 'uniform', 'lhs', and 'sobol'.")

    if seed is None:
        seed = 42
        torch.manual_seed(seed)

    if method == 'uniform':
        return torch.as_tensor(np.random.default_rng(seed).uniform(lb, ub, size=(n, len(lb))))

    if method == 'lhs':
        sampler = qmc.LatinHypercube(d=len(lb), seed = seed)
        sample_scaled = qmc.scale(sampler.random(n), lb, ub)

        return torch.as_tensor(sample_scaled, dtype=dtype)

    if method == 'sobol':
        sampler = qmc.Sobol(d=len(lb), scramble=True, seed=seed)
        sample_scaled = qmc.scale(sampler.random(n), lb, ub)

        return torch.as_tensor(sample_scaled, dtype=dtype)

    
