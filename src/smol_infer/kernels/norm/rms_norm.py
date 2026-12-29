from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


@register_kernel(name="rms_norm", variant="torch")
@profiled("rms_norm.torch")
def rms_norm(
    x: Tensor, weight: Tensor, eps: float, gate: Tensor | None = None
) -> Tensor:
    """Divide ``[..., dim]`` inputs by their root mean square and scale them.

    ``weight`` is ``[dim]``. With ``[groups, dim]``, each of ``groups * dim`` inputs'
    groups has its own mean. Norms without a scale pass ones. A ``gate`` of the shape
    of ``x`` also multiplies the result by its sigmoid.

    Computes in float32, or float64 for such inputs, and rounds once, to the dtype
    of ``x``.
    """
    wide = torch.promote_types(x.dtype, torch.float32)
    grouped = x.to(wide).unflatten(-1, (-1, weight.shape[-1]))
    scale = weight.to(wide).view(-1, weight.shape[-1])
    output = F.rms_norm(grouped, grouped.shape[-1:], eps=eps).mul_(scale).flatten(-2)
    if gate is not None:
        output *= gate.to(wide).sigmoid()
    return output.to(x.dtype)
