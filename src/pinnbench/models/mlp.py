"""Classical feedforward MLP backbone for PINNs (Raissi et al., 2019)."""

from collections.abc import Sequence

import torch
from torch import nn

from pinnbench.physics.scaling import DomainScaler


class PINNMLP(nn.Module):
    """Smooth-activation MLP for Physics-Informed Neural Networks.

    Design guards built in from PINN literature:
        - Smooth C^inf activations only (``tanh``, ``silu``, ``mish``); rejects
          piecewise-linear activations (``relu``/``leaky_relu``) whose second
          derivative is zero everywhere and silently kills diffusion terms (u_xx).
        - No ``BatchNorm`` (couples collocation points across the batch) and no
          ``Dropout`` (injects stochastic noise into PDE derivatives).
        - Linear output layer (avoids clipping unbounded fields or saturating at +/-1).
        - Xavier/Glorot uniform weight init + zero biases (tuned for deep tanh nets).

    Default ``(in_dim=2, out_dim=1, hidden_dim=20, num_hidden_layers=8)`` matches
    Raissi et al. (2019) Appendix A.1 with exactly 3,021 trainable parameters.

    Args:
        in_dim: Number of input coordinates (e.g. 2 for (x, t)).
        out_dim: Number of output field components (e.g. 1 for scalar u).
        hidden_dim: Neurons per hidden layer.
        num_hidden_layers: Total hidden layers (must be >= 1).
        activation: Smooth activation name (``"tanh"``, ``"silu"``, or ``"mish"``).
        lb: Optional lower domain bounds for built-in ``DomainScaler``.
        ub: Optional upper domain bounds for built-in ``DomainScaler``.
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

        # Restrict to C^inf-smooth activations so 2nd-order autograd terms stay non-zero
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

        # Built-in scaler keeps chain rule automatic in autograd and tracks .to(device)/.to(dtype)
        self.scaler = DomainScaler(lb, ub) if lb is not None and ub is not None else None

        # input_layer IS hidden layer #1, so hidden_layers needs (num_hidden_layers - 1) layers
        self.input_layer = nn.Linear(in_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList(
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_hidden_layers - 1)
        )
        self.output_layer = nn.Linear(hidden_dim, out_dim)
        self.act = activation

        # Xavier/Glorot init preserves activation & gradient variance across deep tanh layers
        # (PyTorch's default Kaiming/He init is tuned for ReLU instead)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass from physical coordinates ``x`` to predicted field ``u``."""
        if self.scaler is not None:
            x = self.scaler(x)
        x = self.activation_fn(self.input_layer(x))
        for layer in self.hidden_layers:
            x = self.activation_fn(layer(x))
        return self.output_layer(x)
