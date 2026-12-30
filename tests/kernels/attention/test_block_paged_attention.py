import pytest
import torch

from smol_infer.kernels import PagedAttentionSpec, use_kernel

BLOCK_SIZE = 4
DIM = 64  # FlashInfer needs a multiple of this.
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"
)
VARIANTS = [
    pytest.param(("cpu", "sdpa", torch.float32), id="cpu-sdpa"),
    pytest.param(("cuda", "sdpa", torch.float32), id="cuda-sdpa", marks=requires_cuda),
    pytest.param(
        ("cuda", "flashinfer", torch.bfloat16),
        id="cuda-flashinfer",
        marks=requires_cuda,
    ),
]
# Queries per request, and total lengths of packed requests.
PACKS = {
    "only-block": (8, [8]),
    "uneven": (8, [9, 41, 20]),
    "single": (1, [1, 30]),
    # Long enough for FlashInfer to split a history between programs.
    "long": (8, [6000, 12]),
}


def make_inputs(spec, query_len, seq_lens, num_blocks):
    """Return shuffled block tables and run's arguments. Unwritten slots are NaN."""
    generator = torch.Generator().manual_seed(len(seq_lens))
    order = torch.randperm(num_blocks, generator=generator).tolist()
    tables = [
        tuple(order.pop() for _ in range(-(-length // BLOCK_SIZE)))
        for length in seq_lens
    ]
    shape = (num_blocks, BLOCK_SIZE, spec.num_kv_heads, DIM)
    caches = [torch.full(shape, torch.nan) for _ in range(2)]
    for table, length in zip(tables, seq_lens):
        past = torch.arange(length)
        slots = torch.tensor(table)[past // BLOCK_SIZE], past % BLOCK_SIZE
        for cache in caches:
            cache[slots] = torch.randn(length, *shape[2:], generator=generator)
    query = torch.randn(
        query_len * len(seq_lens), spec.num_heads, DIM, generator=generator
    )
    return tables, [x.to(spec.device, spec.dtype) for x in (query, *caches)]


def attend_by_definition(spec, tables, query_len, seq_lens, arguments):
    query, keys, values = (x.cpu().double() for x in arguments)
    groups = spec.num_heads // spec.num_kv_heads
    outputs = []
    for block, table, length in zip(query.split(query_len), tables, seq_lens):
        # The whole block sees what its first query's window reaches, and itself.
        start = length - query_len
        first = 0 if spec.window is None else max(0, start - spec.window + 1)
        seen = torch.arange(first, length)
        slots = torch.tensor(table)[seen // BLOCK_SIZE], seen % BLOCK_SIZE
        key, value = (x[slots].repeat_interleave(groups, 1) for x in (keys, values))
        logits = torch.einsum("qhd,khd->hqk", block, key) * DIM**-0.5
        outputs.append(torch.einsum("hqk,khd->qhd", logits.softmax(-1), value))
    return torch.cat(outputs)


def assert_matches(actual, expected):
    tolerance = 1e-5 if actual.dtype == torch.float32 else 1.5e-2
    torch.testing.assert_close(
        actual.cpu().double(), expected, atol=tolerance, rtol=tolerance
    )


@pytest.mark.parametrize("window", [None, 11], ids=["full", "window"])
@pytest.mark.parametrize("pack", PACKS)
@pytest.mark.parametrize("backend", VARIANTS)
@torch.inference_mode()
def test_matches_definition(backend, pack, window):
    device, variant, dtype = backend
    query_len, seq_lens = PACKS[pack]
    spec = PagedAttentionSpec(
        6, 2, DIM, BLOCK_SIZE, dtype, torch.device(device), window=window
    )
    num_blocks = sum(seq_lens) // BLOCK_SIZE + len(seq_lens) + 3
    tables, arguments = make_inputs(spec, query_len, seq_lens, num_blocks)
    executor = use_kernel("block_paged_attention", device, variant)(spec)
    executor.plan(tables, seq_lens, [query_len] * len(seq_lens))
    actual = executor.run(*arguments)
    assert actual.dtype == dtype
    assert_matches(
        actual, attend_by_definition(spec, tables, query_len, seq_lens, arguments)
    )


@requires_cuda
@pytest.mark.parametrize("window", [None, 11], ids=["full", "window"])
@pytest.mark.parametrize(
    ("variant", "dtype"), [("sdpa", torch.float32), ("flashinfer", torch.bfloat16)]
)
@torch.inference_mode()
def test_recorded_blocks_follow_later_plans(variant, dtype, window):
    device = torch.device("cuda")
    spec = PagedAttentionSpec(6, 2, DIM, BLOCK_SIZE, dtype, device, window=window)
    base = use_kernel("block_paged_attention", "cuda", variant)(spec)
    recorded = base.fixed_decode(batch_size=2, query_len=8, max_blocks=16)
    tables, arguments = make_inputs(spec, 8, [64, 60], 40)
    recorded.plan([table[:3] for table in tables], [9, 12], [8, 8])
    recorded.run(*arguments)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = recorded.run(*arguments)
    for lengths in ([10, 57], [64, 8]):
        recorded.plan(tables, lengths, [8, 8])
        graph.replay()
        assert_matches(
            output, attend_by_definition(spec, tables, 8, lengths, arguments)
        )
