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

    if n <= 0:
        raise ValueError("Number of points to sample must be positive.")

    lb_tensor = torch.as_tensor(lb, dtype=dtype)
    ub_tensor = torch.as_tensor(ub, dtype=dtype)

    if lb_tensor.numel() == 0 or ub_tensor.numel() == 0:
        raise ValueError("Lower and upper bounds must not be empty.")

    if lb_tensor.ndim != 1 or ub_tensor.ndim != 1 or lb_tensor.shape != ub_tensor.shape:
        raise ValueError(
            f"bound must be 1D with matching shape, {lb_tensor.shape} and {ub_tensor.shape}."
        )

    if (lb_tensor >= ub_tensor).any():
        raise ValueError(
            "Each lower bound must be less than or equal to its corresponding upper bound."
        )

    if method not in ["uniform", "lhs", "sobol"]:
        raise ValueError(
            f"Unsupported sampling method '{method}'"
            f"Supported methods are 'uniform', 'lhs', and 'sobol'."
        )

    if method == "uniform":
        return torch.as_tensor(
            np.random.default_rng(seed).uniform(lb, ub, size=(n, len(lb))), dtype=dtype
        )

    if method == "lhs":
        sampler = qmc.LatinHypercube(d=len(lb), seed=seed)
        sample_scaled = qmc.scale(sampler.random(n), lb, ub)

        return torch.as_tensor(sample_scaled, dtype=dtype)

    if method == "sobol":
        sampler = qmc.Sobol(d=len(lb), scramble=True, seed=seed)
        sample_scaled = qmc.scale(sampler.random(n), lb, ub)

        return torch.as_tensor(sample_scaled, dtype=dtype)


def sample_ic_bc_1d(
    n_ic: int,
    n_bc: int,
    x_bounds: tuple[float, float] = (-1.0, 1.0),
    t_bounds: tuple[float, float] = (0.0, 1.0),
    *,
    seed: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Samples initial condition (IC) and boundary condition (BC) points for a 1D domain.

    Args:
        n_ic: Number of initial condition points to sample.
        n_bc: Number of boundary condition points to sample.
        x_bounds: Tuple specifying the lower and upper bounds for the spatial dimension.
        t_bounds: Tuple specifying the lower and upper bounds for the temporal dimension.
        seed: Random seed for reproducibility.
        dtype: Data type of the output tensors."""

    if n_ic <= 0 or n_bc <= 0:
        raise ValueError("Number of n_ic and n_bc points must be positive.")

    rng = np.random.default_rng(seed)

    x = torch.as_tensor(rng.uniform(x_bounds[0], x_bounds[1], size=(n_ic, 1)), dtype=dtype)
    t = torch.full((n_ic, 1), t_bounds[0], dtype=dtype)

    ic_coords = torch.cat([x, t], dim=1)

    n_left = n_bc // 2
    n_right = n_bc - n_left

    n_left_t = torch.as_tensor(rng.uniform(t_bounds[0], t_bounds[1], size=(n_left, 1)), dtype=dtype)
    n_right_t = torch.as_tensor(
        rng.uniform(t_bounds[0], t_bounds[1], size=(n_right, 1)), dtype=dtype
    )
    n_left_x = torch.full((n_left, 1), x_bounds[0], dtype=dtype)
    n_right_x = torch.full((n_right, 1), x_bounds[1], dtype=dtype)

    n_left_bc = torch.cat([n_left_x, n_left_t], dim=1)
    n_right_bc = torch.cat([n_right_x, n_right_t], dim=1)

    bc_coords = torch.cat([n_left_bc, n_right_bc], dim=0)

    return (ic_coords, bc_coords)
