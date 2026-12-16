
import torch

def grad(
    outputs: torch.Tensor, inputs: torch.Tensor, create_graph: bool = False
) -> torch.Tensor:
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

    return torch.autograd.grad(outputs, inputs, grad_outputs=torch.ones_like(outputs), create_graph=create_graph, retain_graph=True)[0]


