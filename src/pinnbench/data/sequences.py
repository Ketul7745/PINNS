
import torch

def make_pseudo_sequence(coords: torch.Tensor, num_step: int =5,
                        step: float = 1e-4,
                        time_dim: int = -1,) -> torch.Tensor:

    if coords.ndim !=2:
        raise ValueError(" expected a two dimensional tensor but got " \
        "{coords.ndim} dimensional tensor")

    if num_step < 1:
        raise ValueError("num step cannnot be less than 1")

    if step < 0:
        raise ValueError(" step cannot be negative")

    d = coords.shape[1]

    if time_dim < -d or time_dim > d-1:
        raise ValueError("invalid time_dim")

    offsets = torch.zeros_like(input = (1, num_step, d), 
                               dtype = coords.dtype, device = coords)

    offsets[0, :, time_dim] = torch.arange(num_step, dtype = coords.dtype,
                                           device = coords.device)*step

    return coords.unsqueeze(1) + offsets
    