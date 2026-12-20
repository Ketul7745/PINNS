
import torch
from torch import nn


class WaveletAct(nn.Module):
    def __init__(self):
        super().__init__()

        self.w1 = nn.Parameter(torch.ones(1))
        self.w2 = nn.Parameter(torch.ones(1))

        def forward(x):
            self.w1 * torch.sin(x) + self.w2 * torch.cos(x)
