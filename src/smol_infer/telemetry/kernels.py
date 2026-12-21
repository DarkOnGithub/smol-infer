"""Kernel timing through ``torch.profiler``.

Kernels carry labels that are recorded only while a profiler is running::

    with torch.profiler.profile() as profiler:
        engine.step()
    kernel_records(profiler)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps

from torch.autograd import profiler as autograd_profiler
from torch.profiler import DeviceType, profile, record_function

_LABEL_PREFIX = "kernel::"
# Models call PyTorch's attention directly; the profiler already labels it.
_SDPA_LABEL = "aten::scaled_dot_product_attention"


class profiled:
    """Decorator that labels a kernel's calls in ``torch.profiler`` traces."""

    def __init__(self, name: str) -> None:
        self.label = _LABEL_PREFIX + name

    def __call__[**P, R](self, kernel: Callable[P, R]) -> Callable[P, R]:
        label = self.label

        @wraps(kernel)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            # Kernels run several times per layer, so skip record_function's
            # own overhead unless a profiler is listening.
            if not autograd_profiler._is_profiler_enabled:
                return kernel(*args, **kwargs)
            with record_function(label):
                return kernel(*args, **kwargs)

        return wrapper


@dataclass(frozen=True, slots=True)
class KernelRecord:
    """Total seconds across all calls to one kernel, including nested kernels.

    ``host_time`` is time spent launching work on an accelerator, or running it
    on CPU. ``device_time`` is accelerator time, zero for CPU execution.
    """

    name: str
    calls: int
    host_time: float
    device_time: float


def kernel_records(profiler: profile) -> tuple[KernelRecord, ...]:
    """Summarize a stopped profiler's kernels, slowest first."""
    records = [
        KernelRecord(
            name=event.key.removeprefix(_LABEL_PREFIX).removeprefix("aten::"),
            calls=event.count,
            host_time=event.cpu_time_total / 1e6,
            device_time=event.device_time_total / 1e6,
        )
        for event in profiler.key_averages()
        # Accelerators repeat each label on their own timeline; the host entry
        # already includes the device time of the work it launched.
        if event.device_type == DeviceType.CPU
        and (event.key.startswith(_LABEL_PREFIX) or event.key == _SDPA_LABEL)
    ]
    return tuple(
        sorted(records, key=lambda r: (r.device_time, r.host_time), reverse=True)
    )
