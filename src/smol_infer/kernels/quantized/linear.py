from __future__ import annotations

from torch import Tensor
from torch.nn import functional as F

from smol_infer.kernels.quantized.weight import QuantizedWeight
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


@register_kernel(name="quantized_linear", variant="torch")
@profiled("quantized_linear.torch")
def quantized_linear(x: Tensor, weight: QuantizedWeight) -> Tensor:
    """Multiply ``[tokens, columns]`` inputs by a quantized ``[rows, columns]`` weight.

    Returns ``[tokens, rows]`` in the dtype of ``x``. This reference unpacks the
    whole matrix on every call.
    """
    return F.linear(x, weight.dequantize(x.dtype))
