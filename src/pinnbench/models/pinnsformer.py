
import torch
from torch import nn


class WaveletAct(nn.Module):
    def __init__(self):
        super().__init__()

        self.w1 = nn.Parameter(torch.ones(1))
        self.w2 = nn.Parameter(torch.ones(1))

    def forward(self, x):
            self.w1 * torch.sin(x) + self.w2 * torch.cos(x)


class _MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError('dimension of the model is not divisble by ' \
            'number of heads in the transformer')

        self.d_model = d_model
        self.num_heads = num_heads

        self.d_head = self.d_model // self.num_heads

        w_q = nn.Linear(d_model, d_model)
        w_k = nn.Linear(d_model, d_model)
        w_v = nn.Linear(d_model, d_model)
        w_o = nn.Linear(d_model, d_model)

    def forward(self, q, k,v):
        N , S, _ = 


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



