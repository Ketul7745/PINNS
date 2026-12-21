"""Autograd differentiation helpers and finite-difference cross-check utilities."""

from collections.abc import Callable

import torch


def grad(outputs: torch.Tensor, inputs: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
    """Compute per-point derivatives d(outputs)/d(inputs) via PyTorch autograd.

    Uses ``grad_outputs=ones_like(outputs)`` to differentiate the sum across
    independent collocation points (requires no cross-point coupling like BatchNorm).

    Args:
        outputs: Scalar field tensor, typically shape ``(N, 1)`` or ``(N, k, 1)``.
        inputs: Coordinate tensor with ``requires_grad=True``, e.g. ``(N, D)``.
        create_graph: Keep the derivative in the autograd graph. Must be ``True``
            during PINN training both to compute higher-order derivatives (e.g. u_xx)
            and so ``loss.backward()`` can backpropagate through PDE terms to weights.

    Returns:
        Gradient tensor with the exact same shape as ``inputs``.
    """
    if not inputs.requires_grad:
        raise ValueError("Input tensor must have requires_grad=True.")

    # retain_graph=True allows taking multiple derivatives (e.g. u_x and u_t) from one forward pass
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=create_graph,
        retain_graph=True,
    )[0]


@torch.no_grad()
def finite_difference_grad(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    dim: int,
    *,
    order: int = 1,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Central finite-difference cross-check for 1st and 2nd partial derivatives.

    Used in unit/MMS tests to independently verify autograd PDE residuals.
    Both formulas are O(eps^2) accurate; avoid tiny eps (e.g. 1e-10 in float64)
    to prevent catastrophic floating-point cancellation when dividing by eps^2.

    Args:
        fn: Callable mapping coordinates ``(..., D)`` to outputs ``(..., C)``.
        x: Evaluation coordinates of shape ``(..., D)`` (never mutated in-place).
        dim: Coordinate index along the last axis ``0 <= dim < x.shape[-1]``.
        order: Derivative order (``1`` for first derivative, ``2`` for second).
        eps: Positive perturbation step size.

    Returns:
        Detached tensor approximating d(fn)/dx_dim or d^2(fn)/dx_dim^2.
    """
    if order not in [1, 2]:
        raise ValueError("order must be either 1 or 2")

    if eps <= 0:
        raise ValueError("epsilon (eps) must be a positive number")

    # Check against x.shape[-1] (feature count D), NOT x.ndim (number of axes)
    if dim < 0 or dim >= x.shape[-1]:
        raise ValueError(
            f"Dimension {dim} is out of bounds for input tensor with {x.shape[-1]} dimensions."
        )

    # Clone before perturbing so caller's input tensor is never mutated in-place
    x_plus = x.clone()
    x_minus = x.clone()

    x_plus[..., dim] += eps
    x_minus[..., dim] -= eps

    if order == 1:
        return (fn(x_plus) - fn(x_minus)) / (2 * eps)

    return (fn(x_plus) - 2 * fn(x) + fn(x_minus)) / (eps**2)
