from collections.abc import Callable

import torch


def grad(outputs: torch.Tensor, inputs: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
    """
    Computes the gradient of outputs with respect to inputs using PyTorch's autograd.

    Args:
        outputs: The output tensor for which gradients are computed.
        inputs: The input tensor with respect to which gradients are computed.
        create_graph: If True, constructs the graph for higher-order derivatives.

    Returns:
        A tensor containing the gradients of outputs with respect to inputs.
    """

    if not inputs.requires_grad:
        raise ValueError("Input tensor must have requires_grad=True.")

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
    """
    Computes the finite difference approximation of the gradient of a function.

    Args:
        fn: The function for which the gradient is computed.
        x: The input tensor at which the gradient is evaluated.
        dim: The dimension along which to compute the gradient.
        order: The order of the finite difference (1 for first-order, 2 for second-order).
        eps: The small perturbation used for finite differences.

    Returns:
        A tensor containing the finite difference approximation of the gradient.
    """

    if order not in [1, 2]:
        raise ValueError("order must be either 1 or 2")

    if eps <= 0:
        raise ValueError("epsilon (eps) must be a positive number")

    if dim < 0 or dim >= x.ndim:
        raise ValueError(
            f"Dimension {dim} is out of bounds for input tensor with {x.ndim} dimensions."
        )

    x_plus = x.clone()
    x_minus = x.clone()

    x_plus[..., dim] += eps
    x_minus[..., dim] -= eps

    if order == 1:
        return (fn(x_plus) - fn(x_minus)) / (2 * eps)

    if order == 2:
        return (fn(x_plus) - 2 * fn(x) + fn(x_minus)) / (eps**2)
