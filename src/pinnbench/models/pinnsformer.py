from collections.abc import Sequence

import torch
from torch import nn
import math
from pinnbench.physics import DomainScaler


class WaveletAct(nn.Module):
    def __init__(self):
        super().__init__()

        self.w1 = nn.Parameter(torch.ones(1))
        self.w2 = nn.Parameter(torch.ones(1))

    def forward(self, x):
            return self.w1 * torch.sin(x) + self.w2 * torch.cos(x)


class _MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError('dimension of the model is not divisble by ' \
            'number of heads in the transformer')

        self.d_model = d_model
        self.num_heads = num_heads

        self.d_head = self.d_model // self.num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, q, k,v):
        N , S, _ =  q.shape

        Q = self.w_q(q).view(N, S, self.num_heads, self.d_head).transpose(1,2)
        K = self.w_k(k).view(N, S, self.num_heads, self.d_head).transpose(1,2)
        V = self.w_v(v).view(N, S, self.num_heads, self.d_head).transpose(1,2)

        scores = torch.matmul(Q , K.transpose(-2, -1))/ math.sqrt(self.d_head)
        attn = torch.softmax(scores, dim = -1)

        out = torch.matmul(attn, V)
        out = out.transpose(1,2).contiguous().view(N, S, self.d_model)

        return self.w_o(out)


class _FeedForward(nn.Module):
    def __init__(self, d_model, d_ff = 256):
        super().__init__()

        self.linear = nn.Sequential(
            nn.Linear(d_model, d_ff),
            WaveletAct(),
            nn.Linear(d_ff, d_ff),
            WaveletAct(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.linear(x)


class _EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int):
        super().__init__()
        self.self_attn = _MultiHeadAttention(d_model, num_heads)
        self.ffn = _FeedForward(d_model, d_ff)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.norm1(x + self.self_attn(x, x, x))
        x = self.norm2(x + self.ffn(x))

        return x

class _DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int):
        super().__init__()
        self.cross_attn = _MultiHeadAttention(d_model, num_heads)
        self.ffn = _FeedForward(d_model, d_ff)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, enc_out):
        x = self.norm1(x + self.cross_attn(x, enc_out, enc_out))
        x = self.norm2(x+ self.ffn(x))

        return x

class PINNsFormer(nn.Module):
    def __init__(self,
                 in_dim: int = 2,
                 out_dim: int = 1,
                 d_model: int = 32,
                 num_heads: int = 2,
                 num_layers: int = 1,
                 d_ff: int = 256, 
                 d_hidden: int = 512,
                 lb: Sequence[float] | None = None,
                 ub: Sequence[float] | None = None) -> None:

        super().__init__()
        self.in_dim = in_dim

        if d_model % num_heads != 0  or num_layers < 1:
            raise ValueError('d_models is not being divisible by num_heads or' \
            'num_layers is less than 1')

        if lb is None and ub is not None:
                    raise ValueError("Both lb and ub must be provided for input normalization.")
        
        if lb is not None and ub is None:
                    raise ValueError("Both lb and ub must be provided for input normalization.")

        self.scaler = DomainScaler(lb, ub) if lb is not None and ub is not None else None

        self.input_proj = nn.Linear(in_dim, d_model) #spatio temporal mixer

        self.encoder_layers = nn.ModuleList([_EncoderLayer(d_model, num_heads, d_ff) 
                                             for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([_DecoderLayer(d_model, num_heads, d_ff) 
                                             for _ in range(num_layers)])

        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            WaveletAct(),
            nn.Linear(d_hidden, d_hidden),
            WaveletAct(),
            nn.Linear(d_hidden, out_dim),
                                        )

        for module in self.modules():
            if isinstance(module, nn.Linear):
                        nn.init.xavier_uniform_(module.weight)
                        nn.init.zeros_(module.bias)
        

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.in_dim :
              raise ValueError(' shape of x.ndim is {x.ndim} !=3 or x.shape[-1] is ' \
              '{x.shape[-1]} != {self.in_dim}')

        if self.scaler is not None:
            x = self.scaler(x)

        h = self.input_proj(x)
        e =h 
        for layer in self.encoder_layers:
             e = layer(e)

        d = h
        for layer in self.decoder_layers:
             d = layer(d, e)

        return self.output_head(d)
    

