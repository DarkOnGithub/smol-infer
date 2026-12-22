"""Host-to-device transfers for the inference path."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from smol_infer.telemetry import profiled


@profiled("upload")
def upload(
    values: Sequence[Any], device: torch.device, dtype: torch.dtype = torch.long
) -> Tensor:
    """Copy host values to ``device`` without waiting for queued device work.

    ``torch.tensor(values, device=...)`` blocks the host until a CUDA device
    drains its queue, so host-built indices must go through this instead.
    """
    if device.type == "cpu":
        return torch.tensor(values, dtype=dtype)
    # The pinned-memory allocator keeps the source alive until the copy ends.
    pinned = torch.tensor(values, dtype=dtype, pin_memory=True)
    return pinned.to(device, non_blocking=True)
