"""PINNsFormer backbone (Zhao, Ding & Prakash, ICLR 2024).

Implements the transformer-based PINN architecture with:
- ``WaveletAct``: smooth learnable sinusoidal activation (w1*sin(x) + w2*cos(x))
- Explicit math-backend ``_MultiHeadAttention`` (safe for 2nd/3rd-order ``create_graph=True``
  autograd, unlike PyTorch's fused Flash/Memory-Efficient SDPA kernels)
- Encoder–Decoder stack with LayerNorm + residual connections and NO Dropout/BatchNorm
- Optional embedded ``DomainScaler`` for [-1, 1] coordinate non-dimensionalization
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from pinnbench.physics import DomainScaler


class WaveletAct(nn.Module):
    """Learnable Wavelet activation: ``w1 * sin(x) + w2 * cos(x)``.

    Replaces ReLU from the 2017 Transformer because ReLU is piecewise-linear (its 2nd
    derivative is identically zero, breaking 2nd-order PDE residuals). WaveletAct is
    C^infinity-smooth and helps mitigate spectral bias on oscillatory PDEs.
    """

    def __init__(self) -> None:
        super().__init__()
        # Learnable scalar amplitudes initialized to 1.0 (matches Zhao et al., ICLR 2024).
        self.w1 = nn.Parameter(torch.ones(1))
        self.w2 = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w1 * torch.sin(x) + self.w2 * torch.cos(x)


class _MultiHeadAttention(nn.Module):
    """Explicit scaled dot-product multi-head attention without Dropout.

    Implemented explicitly via ``torch.matmul`` + ``torch.softmax`` instead of fused SDPA
    so higher-order autograd (``create_graph=True`` for u_xx, u_yy, etc.) always works on
    both CPU and GPU without kernel fallback errors.

    Args:
        d_model: Total embedding dimension (must be divisible by ``num_heads``).
        num_heads: Number of parallel attention heads.
    """

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
            )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = self.d_model // self.num_heads

        # Learned linear projections: map input features into Q (query), K (key),
        # V (value) subspaces, and w_o blends concatenated head outputs at the end.
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Compute multi-head attention over sequence length S.

        Args:
            q, k, v: Tensors of shape ``(N, S, d_model)``.
                - Self-attention (Encoder): ``(x, x, x)``
                - Cross-attention (Decoder): ``(x, enc_out, enc_out)``

        Returns:
            Attended representation of shape ``(N, S, d_model)``.
        """
        n_batch, seq_len, _ = q.shape

        # 1) Project and split d_model -> (num_heads, d_head), then transpose(1, 2) so
        #    shape becomes (N, num_heads, S, d_head). Putting (S, d_head) last ensures
        #    matmul computes an (S x S) attention matrix across time steps per head.
        q_proj = self.w_q(q).view(n_batch, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        k_proj = self.w_k(k).view(n_batch, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        v_proj = self.w_v(v).view(n_batch, seq_len, self.num_heads, self.d_head).transpose(1, 2)

        # 2) Scaled dot-product scores: (N, H, S, d_head) @ (N, H, d_head, S) -> (N, H, S, S).
        #    transpose(-2, -1) flips the last two dims (S, d_head) -> (d_head, S).
        scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = torch.softmax(scores, dim=-1)

        # 3) Weighted sum of value vectors: (N, H, S, S) @ (N, H, S, d_head) -> (N, H, S, d_head).
        out = torch.matmul(attn, v_proj)

        # 4) Recombine heads: transpose back to (N, S, H, d_head), call .contiguous() to
        #    repack transposed memory before .view() merges (H, d_head) -> d_model.
        out = out.transpose(1, 2).contiguous().view(n_batch, seq_len, self.d_model)

        # Mix information across all heads via the output projection.
        return self.w_o(out)


class _FeedForward(nn.Module):
    """Position-wise 3-layer feed-forward block using ``WaveletAct``."""

    def __init__(self, d_model: int, d_ff: int = 256) -> None:
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(d_model, d_ff),
            WaveletAct(),
            nn.Linear(d_ff, d_ff),
            WaveletAct(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _EncoderLayer(nn.Module):
    """Single PINNsFormer encoder layer: Self-Attention + FFN with Add & LayerNorm.

    Uses ``LayerNorm(d_model)`` (normalizes per-point across features, never across the
    batch like BatchNorm) and residual skips (``x + ...``) to preserve coordinate info
    and keep autograd gradients flowing cleanly back to (x, t).
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        self.self_attn = _MultiHeadAttention(d_model, num_heads)
        self.ffn = _FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.self_attn(x, x, x))
        x = self.norm2(x + self.ffn(x))
        return x


class _DecoderLayer(nn.Module):
    """Single PINNsFormer decoder layer: Cross-Attention + FFN with Add & LayerNorm.

    Unlike the 2017 NLP Transformer, there is no causal mask and no masked self-attention:
    all ``k`` time steps are predicted in one parallel pass by querying the encoder's
    spatio-temporal context (``enc_out``) with the decoder representation (``x``).
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        self.cross_attn = _MultiHeadAttention(d_model, num_heads)
        self.ffn = _FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.cross_attn(x, enc_out, enc_out))
        x = self.norm2(x + self.ffn(x))
        return x


class PINNsFormer(nn.Module):
    """Transformer-based Physics-Informed Neural Network (Zhao, Ding & Prakash, ICLR 2024).

    Operates on 3D pseudo-sequences of shape ``(N, k, in_dim)`` produced by
    :func:`pinnbench.data.make_pseudo_sequence` and predicts continuous physical fields
    of shape ``(N, k, out_dim)``.

    Args:
        in_dim: Number of input coordinates (e.g., 2 for ``(x, t)``, 3 for ``(x, y, t)``).
        out_dim: Number of predicted field components (e.g., 1 for scalar ``u``).
        d_model: Transformer embedding width (default 32, per paper).
        num_heads: Attention heads (default 2; must divide ``d_model``).
        num_layers: Number of stacked encoder and decoder layers (default 1).
        d_ff: Hidden width inside each encoder/decoder FFN (default 256).
        d_hidden: Hidden width inside the 3-layer Wavelet output head (default 512).
        lb: Optional lower domain bounds for ``DomainScaler`` (must be paired with ``ub``).
        ub: Optional upper domain bounds for ``DomainScaler`` (must be paired with ``lb``).
    """

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 1,
        d_model: int = 32,
        num_heads: int = 2,
        num_layers: int = 1,
        d_ff: int = 256,
        d_hidden: int = 512,
        lb: Sequence[float] | None = None,
        ub: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim

        if d_model % num_heads != 0 or num_layers < 1:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads}) "
                f"and num_layers ({num_layers}) must be >= 1."
            )

        if (lb is None) != (ub is None):
            raise ValueError("Both lb and ub must be provided for input normalization.")

        self.scaler = DomainScaler(lb, ub) if lb is not None and ub is not None else None

        # Spatio-Temporal Mixer: lifts continuous (x, t) coords into d_model space.
        # No separate positional encoding is needed because inputs *are* coordinates.
        self.input_proj = nn.Linear(in_dim, d_model)

        # ModuleList (not nn.Sequential) because _DecoderLayer.forward takes 2 args (d, e).
        self.encoder_layers = nn.ModuleList(
            [_EncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [_DecoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)]
        )

        # 3-layer Wavelet output head mapping d_model -> d_hidden -> d_hidden -> out_dim.
        # Linear final layer (no tanh/sigmoid) avoids clipping unbounded physical fields.
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            WaveletAct(),
            nn.Linear(d_hidden, d_hidden),
            WaveletAct(),
            nn.Linear(d_hidden, out_dim),
        )

        # Xavier uniform init on all linear weights, zeros on biases (matches paper & PINNMLP).
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on a batch of pseudo-sequences.

        Args:
            x: Coordinate sequence tensor of shape ``(N, k, in_dim)``.

        Returns:
            Predicted field tensor of shape ``(N, k, out_dim)``. At evaluation time,
            ``output[:, 0, :]`` corresponds to the query coordinate ``x[:, 0, :]``.
        """
        if x.ndim != 3 or x.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected 3D input with shape (N, k, {self.in_dim}), got {tuple(x.shape)}."
            )

        if self.scaler is not None:
            x = self.scaler(x)

        h = self.input_proj(x)

        e = h
        for layer in self.encoder_layers:
            e = layer(e)

        # Decoder queries start from the original spatio-temporal embeddings h
        # and cross-attend to the encoder's contextualized output e.
        d = h
        for layer in self.decoder_layers:
            d = layer(d, e)

        return self.output_head(d)
