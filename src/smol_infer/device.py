"""Device selection, and host-to-device transfers for the inference path."""

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from smol_infer.telemetry import profiled


def default_device() -> tuple[torch.device, torch.dtype]:
    """Return the best available device and the dtype to run models in on it."""
    if not torch.cuda.is_available():
        return torch.device("cpu"), torch.float32
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.device("cuda"), dtype


@profiled("upload")
def upload(
    values: Sequence[Any],
    device: torch.device,
    dtype: torch.dtype = torch.long,
    out: Tensor | None = None,
) -> Tensor:
    """Copy host values to ``device`` without waiting for queued device work.

    With ``out``, overwrite that tensor of equal shape and return it, so that a
    recorded device graph reading it sees the new values.

    ``torch.tensor(values, device=...)`` blocks the host until a CUDA device
    drains its queue, so host-built indices must go through this instead.
    """
    # The pinned-memory allocator keeps the source alive until the copy ends.
    source = torch.tensor(values, dtype=dtype, pin_memory=device.type != "cpu")
    if out is not None:
        return out.copy_(source, non_blocking=True)
    return source.to(device, non_blocking=True)
