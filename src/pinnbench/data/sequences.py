"""Pseudo-sequence generation for transformer-based PINNs (PINNsFormer, ICLR 2024)."""

from __future__ import annotations

import torch


def make_pseudo_sequence(
    coords: torch.Tensor,
    num_step: int = 5,
    step: float = 1e-4,
    time_dim: int = -1,
) -> torch.Tensor:
    """Expand pointwise coordinates ``(N, d)`` into temporal pseudo-sequences ``(N, k, d)``.

    For each point ``(x, t)``, holds all spatial coordinates fixed and shifts the time
    coordinate forward by ``0, step, 2*step, ..., (num_step - 1)*step``:

        [(x, t), (x, t + step), ..., (x, t + (k - 1) * step)]

    This gives PINNsFormer's self-attention a local temporal window to attend over without
    looking up any labels from the dataset.

    Args:
        coords: 2D coordinate tensor of shape ``(N, d)`` (e.g., ``(x, t)`` or ``(x, y, t)``).
        num_step: Pseudo-sequence length ``k >= 1`` (default 5, per Zhao et al. ICLR 2024).
        step: Temporal step size ``Delta t >= 0`` between consecutive elements (default 1e-4).
        time_dim: Index of the time column in ``coords`` (default ``-1``, the last column).

    Returns:
        Tensor of shape ``(N, num_step, d)`` on the same device and dtype as ``coords``.
        Built via out-of-place broadcasting so autograd gradients flow cleanly back to
        ``coords`` if ``coords.requires_grad`` is True.
    """
    if coords.ndim != 2:
        raise ValueError(f"Expected a 2D tensor of shape (N, d), got {coords.ndim}D tensor.")

    if num_step < 1:
        raise ValueError(f"num_step cannot be less than 1, got {num_step}.")

    if step < 0:
        raise ValueError(f"step cannot be negative, got {step}.")

    d = coords.shape[1]
    if time_dim < -d or time_dim > d - 1:
        raise ValueError(f"Invalid time_dim={time_dim} for coords with {d} columns.")

    # Build a single (1, num_step, d) offset template shared across all N points:
    # spatial columns stay 0; time_dim holds [0, step, 2*step, ..., (num_step-1)*step].
    offsets = torch.zeros((1, num_step, d), dtype=coords.dtype, device=coords.device)
    offsets[0, :, time_dim] = (
        torch.arange(num_step, dtype=coords.dtype, device=coords.device) * step
    )

    # Broadcasting: (N, 1, d) + (1, num_step, d) -> (N, num_step, d).
    # Out-of-place addition avoids in-place autograd errors and stays fully vectorized on GPU.
    return coords.unsqueeze(1) + offsets
