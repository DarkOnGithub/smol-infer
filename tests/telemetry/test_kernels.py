import pytest
import torch

from smol_infer.kernels import gather_paged, scatter_paged
from smol_infer.telemetry import kernel_records


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_kernel_records_cover_only_profiled_calls(device):
    cache = torch.zeros(4, 2, 8, device=device)
    entries = torch.ones(3, 8, device=device)
    slots = torch.tensor([0, 1, 4], device=device)
    blocks = torch.tensor([0, 2], device=device)

    scatter_paged(cache, entries, slots)
    with torch.profiler.profile() as profiler:
        scatter_paged(cache, entries, slots)
        gather_paged(cache, blocks, 3)
        gathered = gather_paged(cache, blocks, 3)

    torch.testing.assert_close(gathered, entries)
    records = {record.name: record for record in kernel_records(profiler)}
    assert {name: record.calls for name, record in records.items()} == {
        "scatter_paged.torch": 1,
        "gather_paged.torch": 2,
    }
    assert all(record.host_time > 0 for record in records.values())
    if device == "cuda":
        assert all(record.device_time > 0 for record in records.values())
