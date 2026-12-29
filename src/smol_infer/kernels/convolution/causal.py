from __future__ import annotations

from torch import Tensor

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


@register_kernel(name="causal_convolution", variant="torch")
@profiled("causal_convolution.torch")
def causal_convolution(history: Tensor, weight: Tensor) -> Tensor:
    """Convolve each channel with its own taps, without padding.

    ``history`` is ``[rows, taps - 1 + time, channels]``: the inputs before the first
    output, then one per output. ``weight`` is float32 ``[channels, taps]`` with the
    current input's tap last. Returns ``[rows, time, channels]``, computed in
    float32 and rounded once to the dtype of ``history``.
    """
    taps = weight.unbind(1)
    time = history.shape[1] - len(taps) + 1
    inputs = history.float()
    output = inputs[:, :time] * taps[0]
    for index in range(1, len(taps)):
        output.addcmul_(inputs[:, index : index + time], taps[index])
    return output.to(history.dtype)
