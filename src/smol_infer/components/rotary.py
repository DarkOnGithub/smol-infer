from __future__ import annotations

import torch
from torch import Tensor

type Rotary = tuple[Tensor, Tensor]


def rotary_embedding(
    positions: Tensor, dim: int, theta: float, dtype: torch.dtype
) -> Rotary:
    """Return cosines and sines of shape ``[tokens, 1, dim // 2]``.

    Compute them once per forward and share them between layers. Angles use
    float32 whatever ``dtype`` is, because large positions need the precision.
    """
    exponents = torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32)
    angles = positions.float()[:, None, None] * theta ** (-exponents / dim)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rotary(value: Tensor, rotary: Rotary) -> Tensor:
    """Rotate the leading features of ``[tokens, heads, dim]``; keep the rest."""
    cos, sin = rotary
    half = cos.shape[-1]
    first, second, rest = value.split((half, half, value.shape[-1] - 2 * half), dim=-1)
    return torch.cat(
        (first * cos - second * sin, second * cos + first * sin, rest), dim=-1
    )
