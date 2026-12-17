from collections.abc import Sequence

import torch
from torch import nn

from pinnbench.physics.scaling import DomainScaler


class PINNMLP(nn.Module):
    """
    A simple feedforward neural network (MLP) for Physics-Informed Neural Networks (PINNs).

    Args:
        in_dim: Input dimension.
        out_dim: Output dimension.
        hidden_dim: Number of neurons in each hidden layer.
        num_hidden_layers: Number of hidden layers.
        activation: Activation function to use ('tanh', 'relu', etc.).
        lb: Lower bounds for input normalization (optional).
        ub: Upper bounds for input normalization (optional).
    """

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 1,
        hidden_dim: int = 20,
        num_hidden_layers: int = 8,
        activation: str = "tanh",
        lb: Sequence[float] | None = None,
        ub: Sequence[float] | None = None,
    ) -> None:
        super().__init__()

        if num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be at least 1.")

        if hidden_dim < 1:
            raise ValueError("hidden_dim must be at least 1.")

        # Define the activation function
        if activation == "tanh":
            self.activation_fn = nn.Tanh()

        elif activation == "relu":
            raise ValueError(
                "ReLU activation is not recommended for PINNs due to its piecewise linear nature."
            )

        elif activation == "silu":
            self.activation_fn = nn.SiLU()

        elif activation == "mish":
            self.activation_fn = nn.Mish()

        else:
            raise ValueError(f"Unsupported activation function: {activation}")

        if lb is None and ub is not None:
            raise ValueError("Both lb and ub must be provided for input normalization.")

        if lb is not None and ub is None:
            raise ValueError("Both lb and ub must be provided for input normalization.")

        self.scaler = DomainScaler(lb, ub) if lb is not None and ub is not None else None

        # Define the network architecture

        self.input_layer = nn.Linear(in_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_hidden_layers - 1)
        )
        self.output_layer = nn.Linear(hidden_dim, out_dim)
        self.act = activation

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if self.scaler is not None:
            x = self.scaler(x)
            x = self.activation_fn(self.input_layer(x))
            for layer in self.hidden_layers:
                x = self.activation_fn(layer(x))

            return self.output_layer(x)
