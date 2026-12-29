from __future__ import annotations

import torch
from torch import Tensor

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


@register_kernel(
    name="causal_convolution",
    variant="fla",
    backends={"cuda"},
    optimized_for={torch.bfloat16, torch.float16},
)
@profiled("causal_convolution.fla")
def fla_causal_convolution(history: Tensor, weight: Tensor) -> Tensor:
    """Do the same in one launch, without float32 copies of ``history``.

    Uses the Triton kernel of flash-linear-attention, which picks among compiled
    versions the first time a process sees a number of channels and taps.
    """
    # Importing FLA takes seconds; only pay for it when it is used.
    from fla.modules.causal_conv1d import causal_conv1d

    output, _ = causal_conv1d(history, weight)
    # It pads with zeros, so the outputs before the first complete one are extra.
    return output[:, weight.shape[1] - 1 :]
